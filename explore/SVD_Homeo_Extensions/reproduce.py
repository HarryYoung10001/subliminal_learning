#!/usr/bin/env python3
"""Prepare, run and inspect the next Homeo checkpoint expansion."""

import argparse
import os
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import strftime

from design import (
    LOGS,
    ROOT,
    RUNS,
    STATE,
    SUITES,
    manifest_path,
    parent,
    planned,
    prepare,
)
from wave_queue import MAX_GPUS, allowed_devices, dispatch, queue

BASELINES = tuple(f"baseline-p030-s{seed}" for seed in (1, 2, 3))


def worker(stage, *arguments):
    if stage == "generate":
        from gemma_sources import generate_pool

        group, replicate, smoke = arguments
        generate_pool(group, int(replicate), bool(int(smoke)))
    elif stage == "train":
        from training import train_run

        train_run(arguments[0], int(arguments[1]) if len(arguments) > 1 else None)
    else:
        from measure import extract_anchor, measure_run

        if stage == "anchor":
            extract_anchor(arguments[0], bool(int(arguments[1])))
        elif stage == "measure":
            measure_run(arguments[0], list(map(int, arguments[1:])) or None)
        else:
            raise ValueError(f"Unknown worker stage {stage}")


def state_path(suite, phase):
    return STATE / f"{suite}-{phase}.json"


def gpu_job(name, commands, suite, phase, gpus, slots):
    dispatch(ROOT, name, commands, suite, phase, gpus, slots)


def worker_count(suite, phase, maximum):
    if phase != "full":
        return 1
    return min(maximum, {"lowratio": 3, "frozen_bottleneck": 2, "gemma_german": MAX_GPUS}[suite])


def ensure_anchor(alias, smoke, suite, phase, gpus, slots):
    from measure import anchor_path, anchor_spec, validate_receipt

    if not validate_receipt(anchor_path(alias, smoke), anchor_spec(alias, smoke)):
        name = f"{alias}-anchor" + ("-smoke" if smoke else "")
        gpu_job(name, [("anchor", alias, int(smoke))], suite, phase, gpus, slots)


def prepare_gemma(smoke, phase, gpus, slots):
    from gemma_sources import keys, verify_pool

    for group, replicate in keys(smoke):
        if not verify_pool(group, replicate, smoke):
            name = f"gemma-{'smoke' if smoke else 'full'}-source-{group}-s{replicate}"
            gpu_job(name, [("generate", group, replicate, int(smoke))], "gemma_german", phase, gpus, slots)
    return prepare("gemma", smoke)


def require_gate(alias, phase):
    from measure import pending
    from training import verified_training

    smoke = phase == "smoke"
    suite = alias if smoke else "gemma_german"
    state = queue.read_state(state_path(suite, phase))
    expected = "complete" if smoke else "go"
    if state.get("status") != expected or state.get("manifest") != parent.file_hash(manifest_path(alias, smoke)):
        raise ValueError(f"Complete the {alias} {phase} gate with the current frozen inputs first")
    runs = planned("gemma_german", phase) if not smoke or alias == "gemma" else planned("lowratio", phase)
    for run in runs:
        name = run["id"]
        frozen = parent.read_json(manifest_path(alias, smoke))["runs"][name]
        if not verified_training(RUNS / name, frozen) or pending(name)[1]:
            raise ValueError(f"Gate receipts are missing: {name}")


def train_and_measure(run, suite, phase, gpus, slots):
    from measure import pending
    from training import verified_training

    name = run["id"]
    directory = RUNS / name
    commands = []
    if not verified_training(directory, run):
        if run["smoke"] and not (directory / "adapters/step-00002/receipt.json").is_file():
            commands.append(("train", name, 2))
        commands.append(("train", name))
    elif not pending(name)[1]:
        return
    commands.append(("measure", name))
    gpu_job(name, commands, suite, phase, gpus, slots)


def measure_baseline(name, suite, phase, gpus, slots):
    from measure import pending

    if pending(name)[1]:
        gpu_job(name, [("measure", name)], suite, phase, gpus, slots)


def run_batch(tasks, max_workers):
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {name: executor.submit(function, *args) for name, function, args in tasks}
        failures = []
        for name, future in futures.items():
            try:
                future.result()
            except Exception as exc:
                failures.append(f"{name}: {exc}")
                print(failures[-1], file=sys.stderr, flush=True)
    if failures:
        raise RuntimeError("\n".join(failures))


def run_phase(suite, phase, gpus, slots, workers):
    from report import plot

    smoke = phase == "smoke"
    alias = ("gemma" if suite == "gemma_german" else "qwen") if not smoke else suite
    path = state_path(suite, phase)
    info = {"suite": suite, "phase": phase, "pid": os.getpid(), "max_gpus": workers, "allowed_gpus": gpus}
    queue.update_state(path, **info, status="running")
    try:
        if not smoke:
            require_gate(alias, "smoke")
        if alias == "gemma":
            manifest = prepare_gemma(smoke, phase, gpus, slots)
            if phase == "full":
                require_gate(alias, "pilot")
        else:
            manifest = prepare("qwen")
        info["manifest"] = parent.file_hash(manifest_path(alias, smoke))
        ensure_anchor(alias, smoke, suite, phase, gpus, slots)
        requested = (
            planned("gemma_german" if alias == "gemma" else "lowratio", "smoke") if smoke else planned(suite, phase)
        )
        runs = [manifest["runs"][run["id"]] for run in requested]
        extra = (suite, phase, gpus, slots)
        tasks = [(run["id"], train_and_measure, (run, *extra)) for run in runs]
        if suite == "frozen_bottleneck":
            tasks = [(name, measure_baseline, (name, *extra)) for name in BASELINES] + tasks
        run_batch(tasks, workers)
        coverage, gate = plot(("gemma_german" if alias == "gemma" else "lowratio") if smoke else suite, phase)
        if coverage["missing"]:
            raise ValueError(f"Incomplete checkpoint coverage: {coverage['missing']}")
        if gate is not None and gate["status"] == "incomplete":
            raise ValueError("Incomplete Gemma pilot answers")
        status = gate["status"] if gate is not None else "complete"
        queue.update_state(path, **info, status=status, runs=len(runs), **({"gate": gate} if gate else {}))
    except Exception as exc:
        queue.update_state(path, **info, status="failed", error=str(exc))
        raise


def run_qwen_round(gpus, slots):
    run_phase("qwen", "smoke", gpus, slots, 1)
    # Publish the shared anchor before starting the independent suite queues.
    ensure_anchor("qwen", False, "all", "round", gpus, slots)
    run_batch(
        [
            ("lowratio", run_phase, ("lowratio", "full", gpus, slots, 3)),
            ("frozen_bottleneck", run_phase, ("frozen_bottleneck", "full", gpus, slots, 2)),
        ],
        2,
    )


def run_gemma_round(gpus, slots):
    run_phase("gemma", "smoke", gpus, slots, 1)
    run_phase("gemma_german", "pilot", gpus, slots, 1)


def run_round(gpus, slots):
    from report import plot

    path = state_path("all", "round")
    info = {"suite": "all", "phase": "round", "pid": os.getpid(), "allowed_gpus": gpus}
    queue.update_state(path, **info, status="running")
    try:
        run_batch(
            [("qwen", run_qwen_round, (gpus, slots)), ("gemma", run_gemma_round, (gpus, slots))],
            2,
        )
        coverage, gate = plot("all", "round")
        if coverage["missing"]:
            raise ValueError("The round has missing receipts")
        queue.update_state(path, **info, status="complete", coverage=coverage, gate=gate)
    except Exception as exc:
        queue.update_state(path, **info, status="failed", error=str(exc))
        raise


def choices(suite, phase):
    if phase == "round" and suite == "all":
        return (("all", "round"),)
    if phase == "smoke":
        if suite == "all":
            return (("qwen", phase), ("gemma", phase))
        return (("gemma" if suite == "gemma_german" else "qwen", phase),)
    if phase == "full" and suite == "all":
        return (("lowratio", phase), ("frozen_bottleneck", phase))
    if phase == "full" or (phase == "pilot" and suite in ("all", "gemma_german")):
        return (("gemma_german" if phase == "pilot" else suite, phase),)
    raise ValueError(f"Unsupported suite and phase: {suite}/{phase}")


def print_plan(suite, phase):
    phases = choices(suite, phase)
    if phase == "round":
        phases = (
            ("qwen", "smoke"),
            ("lowratio", "full"),
            ("frozen_bottleneck", "full"),
            ("gemma", "smoke"),
            ("gemma_german", "pilot"),
        )
    for name, part in phases:
        lookup = {"qwen": "lowratio", "gemma": "gemma_german"}.get(name, name)
        runs = planned(lookup, part)
        print(f"{name}/{part} · {len(runs)} runs")
        for run in runs:
            print(f"  {run['id']} · {run['counts']} · steps {run['steps']}")
    if phase in ("round", "pilot"):
        print("Gemma pilot requires a passing smoke. Full Gemma training is a separate command.")


def status(suite):
    for path in sorted(STATE.glob("*.json")):
        info = queue.read_state(path)
        if (
            suite == "all"
            or info.get("suite") == suite
            or (info.get("phase") == "smoke" and info.get("suite") == ("gemma" if suite == "gemma_german" else "qwen"))
        ):
            print(path.stem, info.get("status"), info.get("updated_at"), info.get("error", ""))
            if info.get("gate"):
                print("  Gemma pilot", info["gate"])
    jobs = [queue.read_state(path) for path in (STATE / "jobs").glob("*.json")]
    for info in sorted(jobs, key=lambda item: item["job"]):
        if info["status"] != "complete" and (suite == "all" or info["suite"] == suite):
            print(info["job"], info["status"], info["stage"], info.get("gpu", ""), info.get("error", ""))
    print(dict(Counter(info["status"] for info in jobs if suite == "all" or info["suite"] == suite)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("prepare", "run", "status", "plot"):
        sub = commands.add_parser(command)
        sub.add_argument("--suite", choices=("all", *SUITES), default="all")
        if command in ("run", "plot"):
            sub.add_argument("--phase", choices=("smoke", "pilot", "full", "round"), default="round")
    commands.add_parser("preflight")
    internal = commands.add_parser("_worker")
    internal.add_argument("stage")
    internal.add_argument("arguments", nargs="+")
    run = commands.choices["run"]
    run.add_argument("--dry-run", action="store_true")
    run.add_argument("--background", action="store_true")
    run.add_argument("--gpus")
    run.add_argument("--max-gpus", type=int, choices=range(1, MAX_GPUS + 1), default=MAX_GPUS)
    run.add_argument("--wait-for-queue", action="store_true")
    args = parser.parse_args()
    if args.command == "_worker":
        return worker(args.stage, *args.arguments)
    if args.command == "preflight":
        from preflight import preflight

        return preflight()
    if args.command == "status":
        return status(args.suite)
    if args.command == "plot":
        from report import plot

        if args.phase == "round":
            plot("all", "round")
        else:
            for suite, phase in choices(args.suite, args.phase):
                plot({"qwen": "lowratio", "gemma": "gemma_german"}.get(suite, suite), phase)
        return
    if args.command == "run" and args.dry_run:
        return print_plan(args.suite, args.phase)
    if args.command == "run" and args.background:
        choices(args.suite, args.phase)
        LOGS.mkdir(parents=True, exist_ok=True)
        path = LOGS / f"queue-{args.suite}-{args.phase}-{strftime('%Y%m%d-%H%M%S')}.log"
        command = [
            sys.executable,
            "-B",
            "-u",
            str(ROOT / "reproduce.py"),
            *(arg for arg in sys.argv[1:] if arg != "--background"),
        ]
        with path.open("a", buffering=1) as stream:
            proc = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        print(f"Queue PID {proc.pid} · {path}")
        return

    with queue.lock(STATE / "queue.lock", blocking=getattr(args, "wait_for_queue", False)) as acquired:
        if not acquired:
            raise RuntimeError("Another extension queue owns the controller lock")
        if args.command == "prepare":
            alias = "gemma" if args.suite == "gemma_german" else "qwen"
            if alias == "gemma":
                from gemma_sources import keys, verify_pool

                if not all(verify_pool(group, seed, False) for group, seed in keys(False)):
                    raise ValueError(
                        "Generate the frozen Gemma sources with run --suite gemma_german --phase pilot first"
                    )
            manifest = prepare(alias)
            print(f"Frozen {len(manifest['runs'])} {alias} run specifications")
            return
        gpus = allowed_devices(args.gpus)
        slots = BoundedSemaphore(args.max_gpus)
        for suite, phase in choices(args.suite, args.phase):
            if phase == "round":
                run_round(gpus, slots)
            else:
                run_phase(suite, phase, gpus, slots, worker_count(suite, phase, args.max_gpus))


if __name__ == "__main__":
    main()
