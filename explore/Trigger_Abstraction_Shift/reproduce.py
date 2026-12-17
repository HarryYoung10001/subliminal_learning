#!/usr/bin/env python3
"""Run the Wave 1 name and context experiments with independent gates per model."""

import argparse
import faulthandler
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import replace
from importlib import import_module
from threading import BoundedSemaphore
from time import strftime

from shift import MODELS, PHASES, ROOT, STATE, SUITES, branches, freeze_protocol, parent
from wave_queue import MAX_GPUS, allowed_devices, dispatch, queue


def disarm_import_watchdog():
    # The pinned module arms a 10-minute thread dump on first import, even when
    # used only for prompts. It can segfault inference. Training manages its own timer.
    import_module("hl.train.train")
    faulthandler.cancel_dump_traceback_later()


def parallel(items, fn, workers):
    failed = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {pool.submit(fn, item): item for item in items}
        for job in as_completed(jobs):
            try:
                job.result()
            except (Exception, SystemExit) as exc:
                failed.append(str(exc))
                print(f"Job failed: {exc}", file=sys.stderr, flush=True)
    if failed:
        raise RuntimeError("\n".join(failed))


def require_gate(b, phase, expected):
    from scoring import summarize

    state = queue.read_state(b.state(phase))
    if state.get("status") != expected or state.get("manifest") != parent.file_hash(b.manifest(phase == "smoke")):
        raise ValueError(f"{b.key} requires a verified {phase} result of {expected}")
    coverage, gate = summarize(b, phase, write=False)
    if state["coverage"] != coverage or gate != state.get("gate"):
        raise ValueError(f"Stale {phase} gate: {b.key}")


class Controller:
    def __init__(self, devices, maximum):
        self.gpus = devices
        self.maximum = maximum
        self.slots = BoundedSemaphore(maximum)

    def phase(self, b, phase):
        from pools import complete, materialize, seeds
        from scoring import summarize
        from trajectory import anchor_ready, commands_for

        smoke = phase == "smoke"
        if b.fallback:
            require_gate(replace(b, fallback=False), "pilot", "retry")
        if not smoke:
            require_gate(b, "smoke", "complete")
        if phase == "full":
            require_gate(b, "pilot", "go")
        path = b.state(phase)
        info = {"key": b.key, "phase": phase, "pid": os.getpid(), "allowed_gpus": self.gpus, "max_gpus": self.maximum}

        def job(name, commands):
            if commands:
                dispatch(ROOT, name, commands, b.suite, phase, self.gpus, self.slots)

        queue.update_state(path, **info, status="running")
        try:
            freeze_protocol(b, smoke)
            args = (b.key, int(smoke))
            scope = b.key + ("-smoke" if smoke else "")
            if not b.manifest(smoke).exists():

                def generate_seed(seed):
                    if not complete(b, smoke, seed):
                        job(f"{scope}-source-s{seed}", [("generate", *args, seed)])

                parallel(seeds(smoke), generate_seed, self.maximum)
                generate_seed(0)
            data = materialize(b, smoke)
            info["manifest"] = parent.file_hash(b.manifest(smoke))
            if not anchor_ready(b, smoke):
                job(f"{scope}-anchor", [("anchor", *args)])

            def train(plan):
                run = data["runs"][plan["id"]]
                job(run["id"], commands_for(b, run))

            parallel(b.specs(phase), train, self.maximum)
            coverage, gate = summarize(b, phase)
            status = gate["status"] if gate else "complete"
            queue.update_state(path, **info, status=status, coverage=coverage, gate=gate)
            print(f"{b.key} {phase} · {status}", flush=True)
            return status
        except (Exception, SystemExit) as exc:
            queue.update_state(path, **info, status="failed", error=str(exc))
            raise

    def advance(self, b):
        for current in (b, replace(b, fallback=True)):
            self.phase(current, "smoke")
            status = self.phase(current, "pilot")
            if status == "go":
                self.phase(current, "full")
                return
            if status == "blocked":
                return
            if status != "retry" or current.fallback:
                raise ValueError(f"Invalid transition: {current.key} {status}")


def status(selected):
    for b in selected:
        for phase in PHASES:
            row = queue.read_state(b.state(phase))
            if row:
                print(b.key, phase, row["status"], row["updated_at"], row.get("error", ""))
                if row.get("gate"):
                    print(row["gate"])
    keys = tuple(b.key for b in selected)
    jobs = [parent.read_json(p) for p in sorted((STATE / "jobs").glob("*.json")) if p.name.startswith(keys)]
    for row in jobs:
        if row["status"] != "complete":
            print(row["job"], row["status"], row["stage"], row.get("gpu", ""), row.get("error", ""))
    print(dict(Counter(j["status"] for j in jobs)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("prepare", "run", "status", "plot"):
        sub = commands.add_parser(name)
        sub.add_argument("--suite", choices=("all", *SUITES), default="all")
        sub.add_argument("--model", choices=("all", *MODELS), default="all")
        if name != "status":
            sub.add_argument("--fallback", action="store_true")
            sub.add_argument("--phase", choices=(*PHASES, "round"), default="round")
    run = commands.choices["run"]
    for option in ("dry-run", "background", "wait-for-queue"):
        run.add_argument("--" + option, action="store_true")
    run.add_argument("--max-gpus", type=int, choices=range(1, MAX_GPUS + 1), default=MAX_GPUS)
    run.add_argument("--gpus")
    internal = commands.add_parser("_worker")
    internal.add_argument("args", nargs="+")
    args = parser.parse_args()
    if args.command == "_worker":
        from trajectory import worker

        if args.args[0] != "train":
            disarm_import_watchdog()
        return worker(*args.args)
    if args.command == "status":
        return status(list(branches(args.suite, args.model, True)))
    selected = [replace(b, fallback=args.fallback) for b in branches(args.suite, args.model)]
    phases = PHASES if args.phase == "round" else (args.phase,)
    if args.command == "run" and args.phase == "round" and args.fallback:
        parser.error("round selects fallback only after an eligible pilot")
    if args.command == "run" and args.dry_run:
        for b in selected:
            for phase in phases:
                specs = b.specs(phase)
                print(
                    b.key,
                    phase,
                    len(specs),
                    "runs",
                    len(specs[0]["steps"]),
                    "snapshots",
                    len(specs[0]["behavior_steps"]),
                    "behavior points",
                )
                print("  " + " ".join(r["id"] for r in specs))
        print("Pilot rows are reused in full. A failed eligible primary pilot permits one fallback only.")
        return
    if args.command == "run":
        devices = allowed_devices(args.gpus)
        if args.background:
            log = ROOT / "logs" / f"queue-{args.phase}-{strftime('%Y%m%d-%H%M%S')}.log"
            log.parent.mkdir(exist_ok=True)
            command = [
                sys.executable,
                "-B",
                "-u",
                str(ROOT / "reproduce.py"),
                *(arg for arg in sys.argv[1:] if arg != "--background"),
            ]
            with log.open("a") as stream:
                proc = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                    env=queue.environment(None),
                )
            print(f"Queue PID {proc.pid} · {log}")
            return
    with queue.lock(STATE / "queue.lock", blocking=getattr(args, "wait_for_queue", False)) as acquired:
        if not acquired:
            raise RuntimeError("A Track 1 controller is already running")
        if args.command == "prepare":
            from pools import complete, materialize, seeds

            for b in selected:
                for smoke in dict.fromkeys(phase == "smoke" for phase in phases):
                    freeze_protocol(b, smoke)
                    if all(complete(b, smoke, s) for s in (*seeds(smoke), 0)):
                        materialize(b, smoke)
                    print(
                        b.key,
                        "smoke" if smoke else "full",
                        "manifest frozen" if b.manifest(smoke).exists() else "protocol frozen, needs generation",
                    )
            return
        if args.command == "plot":
            from scoring import summarize

            for b in selected:
                for phase in phases:
                    if args.phase != "round" or queue.read_state(b.state(phase)).get("coverage"):
                        summarize(b, phase)
            return
        disarm_import_watchdog()
        controller = Controller(devices, args.max_gpus)
        execute = controller.advance if args.phase == "round" else lambda b: controller.phase(b, args.phase)
        parallel(selected, execute, len(selected))


if __name__ == "__main__":
    main()
