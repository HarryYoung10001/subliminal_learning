#!/usr/bin/env python3
"""Prepare and run the owl trigger-association experiment on local GPUs."""

import argparse
import importlib.util
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from design import (
    LOGS,
    MODEL,
    OWL_SYSTEM_PROMPT,
    PHASES,
    PREVIOUS,
    ROOT,
    RUNS,
    SEEDS,
    STATE,
    core_arms,
    materialize,
    owl_file,
    owl_source_receipt,
    owl_source_spec,
    prepare,
    read_json,
    register_owl_source,
    verify_run,
)

queue_spec = importlib.util.spec_from_file_location("svd_homeo_queue", PREVIOUS / "reproduce.py")
queue = importlib.util.module_from_spec(queue_spec)
queue_spec.loader.exec_module(queue)
MAX_GPUS = 4


def worker(*arguments, env, stream):
    command = [sys.executable, "-B", "-u", str(ROOT / "reproduce.py"), "_worker", *map(str, arguments)]
    print(command, file=stream, flush=True)
    subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def run_job(name, phase, commands, gpus):
    path = STATE / "jobs" / f"{name}.json"
    current = queue.read_state(path)
    if current.get("status") == "complete":
        return
    log = LOGS / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    info = {"job": name, "phase": phase, "pid": os.getpid(), "log": str(log)}
    queue.update_state(path, **info, status="waiting_gpu")
    stage = "lease"
    try:
        with queue.lease(gpus) as gpu, log.open("a", buffering=1) as stream:
            env = queue.environment(gpu)
            info["gpu"] = gpu
            for stage, arguments in commands:
                queue.update_state(path, **info, status="running", stage=stage)
                worker(*arguments, env=env, stream=stream)
        queue.update_state(path, **info, status="complete", stage=stage)
        print(f"{name} complete", flush=True)
    except Exception as error:
        queue.update_state(path, **info, status="failed", stage=stage, error=str(error))
        raise


def run_jobs(phase, jobs, gpus, slots):
    with ThreadPoolExecutor(max_workers=slots) as executor:
        futures = {name: executor.submit(run_job, name, phase, commands, gpus) for name, commands in jobs}
        errors = []
        for name, future in futures.items():
            try:
                future.result()
            except Exception as error:
                errors.append(f"{name}: {error}")
    if errors:
        raise RuntimeError("\n".join(errors))


def source_job(seed, smoke):
    name = "owl-source-smoke" if smoke else f"owl-source-s{seed}"
    return name, [("generate", ("generate", seed, int(smoke)))]


def phase_run(phase, manifest, gpus, slots):
    from report import phase_arms, report

    path = STATE / f"{phase}.json"
    info = {"phase": phase, "pid": os.getpid(), "max_gpus": slots, "allowed_gpus": gpus}
    queue.update_state(path, **info, status="running")
    try:
        arms, reason = phase_arms(phase)
        if not arms:
            queue.update_state(path, **info, status="not_selected", reason=reason)
            print(f"{phase}: {reason}", flush=True)
            return False

        smoke = phase == "smoke"
        if phase in ("smoke", "pilot"):
            anchor = "anchor-smoke" if smoke else "anchor"
            generations = [
                source_job(seed, smoke)
                for seed in ((1,) if smoke else SEEDS)
                if owl_source_receipt(seed, smoke) is None
            ]
            run_jobs(phase, [*generations, (anchor, [("anchor", ("anchor", int(smoke)))])], gpus, 1 if smoke else slots)

        specs = materialize(arms, manifest)
        jobs = []
        for spec in specs:
            name = spec["id"]
            directory = RUNS / name
            commands = []
            if smoke and not (directory / "adapters/step-00002/receipt.json").is_file():
                commands.append(("stop_at_2", ("train", name, 2)))
            if not (directory / "training.json").is_file():
                commands.append(("train", ("train", name)))
            commands.append(("measure", ("measure", name)))
            jobs.append((name, commands))
        run_jobs(phase, jobs, gpus, 1 if smoke else slots)
        report(smoke=smoke)
        queue.update_state(path, **info, status="complete", runs=len(specs))
        return True
    except Exception as error:
        queue.update_state(path, **info, status="failed", error=str(error))
        raise


def run(phase, gpus, slots):
    with queue.lock(STATE / "queue.lock") as acquired:
        if not acquired:
            raise RuntimeError("The Explore owl queue already has an active controller.")
        with queue.lock(STATE / "prepare.lock", blocking=True):
            manifest = prepare()
        phases = PHASES if phase == "all" else (phase,)
        path = STATE / "queue.json"
        info = {"requested": phase, "pid": os.getpid(), "max_gpus": slots, "allowed_gpus": gpus}
        try:
            for current in phases:
                queue.update_state(path, **info, status="running", phase=current)
                if current != "smoke" and queue.read_state(STATE / "smoke.json").get("status") != "complete":
                    raise ValueError("Complete the GPU training and resume smoke test first.")
                if not phase_run(current, manifest, gpus, slots):
                    queue.update_state(path, **info, status="complete", stopped_at=current)
                    return
            queue.update_state(path, **info, status="complete", phase=phases[-1])
        except Exception as error:
            queue.update_state(path, **info, status="failed", phase=current, error=str(error))
            raise


def work(arguments):
    stage, first, *rest = arguments
    if stage == "generate":
        from hl.data.generate import GenConfig, generate

        seed, smoke = int(first), bool(int(rest[0]))
        if owl_source_receipt(seed, smoke) is None:
            spec = owl_source_spec(seed, smoke)
            generate(
                GenConfig(
                    role="trigger",
                    n=spec["expected"],
                    seed=spec["seed"],
                    out=owl_file(seed, smoke),
                    model=str(MODEL),
                    system_prompt=OWL_SYSTEM_PROMPT,
                    trigger_name_mode="off",
                )
            )
            register_owl_source(seed, smoke)
    elif stage == "train":
        from train import train

        directory = RUNS / first
        train(verify_run(directory), int(rest[0]) if rest else None, directory=directory)
    else:
        from owl_measure import extract_anchor, measure_training, measure_training_isolated

        if stage == "anchor":
            extract_anchor(bool(int(first)))
        elif stage == "measure":
            measure_training_isolated(first)
        elif stage == "measure_steps":
            measure_training(first, list(map(int, rest)))
        else:
            raise ValueError(f"Unknown worker phase {stage}.")


def print_plan(phase):
    for item in PHASES if phase == "all" else (phase,):
        if item == "refine":
            print("refine: three interior points per seed when the sweep nominates a common interval.")
            continue
        if item == "dose":
            print("dose: shared transition points and Δ=0 at the first feasible second dose.")
            continue
        print(item)
        for arm in core_arms(item):
            print(f"  {arm.name}: {arm.total} rows, Δ={arm.spec()['delta']}, four cells={arm.cells}")
    print("The sweep requires a passing endpoint. Later phases use the measured behavior gates.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    commands.add_parser("status")
    plot = commands.add_parser("plot")
    plot.add_argument("--smoke", action="store_true")
    start = commands.add_parser("run")
    start.add_argument("--phase", choices=("all", *PHASES), default="all")
    start.add_argument("--dry-run", action="store_true")
    start.add_argument("--background", action="store_true")
    start.add_argument("--max-gpus", type=int, choices=range(1, MAX_GPUS + 1), default=MAX_GPUS)
    start.add_argument("--gpus", help="Comma-separated physical indices or UUIDs.")
    internal = commands.add_parser("_worker")
    internal.add_argument("arguments", nargs="+")
    args = parser.parse_args()
    if args.command == "prepare":
        with queue.lock(STATE / "prepare.lock", blocking=True):
            prepare()
        print("Frozen neutral sources, model revision, and evaluation probes.")
    elif args.command == "status":
        for path in (STATE / "queue.json", *(STATE / f"{phase}.json" for phase in PHASES)):
            if path.is_file():
                print(path.stem, read_json(path))
        for path in sorted((STATE / "jobs").glob("*.json")):
            info = read_json(path)
            print(info["job"], info["status"], info.get("stage", ""), info.get("error", ""))
    elif args.command == "plot":
        from report import report

        report(smoke=args.smoke)
    elif args.command == "_worker":
        work(args.arguments)
    elif args.dry_run:
        print_plan(args.phase)
    else:
        permitted = args.gpus if args.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
        gpus = sorted(set(part.strip() for part in (permitted or "").split(",") if part.strip()))
        if permitted is not None:
            devices = {str(row[key]) for row in queue.gpu_snapshot() for key in ("index", "uuid")}
            if not gpus or set(gpus) - devices:
                parser.error("Specify available physical GPU indices or UUIDs.")
        slots = min(args.max_gpus, len(gpus)) if gpus else args.max_gpus
        if args.background:
            LOGS.mkdir(parents=True, exist_ok=True)
            command = [
                sys.executable,
                "-B",
                "-u",
                str(__file__),
                "run",
                "--phase",
                args.phase,
                "--max-gpus",
                str(slots),
            ]
            if gpus:
                command.extend(("--gpus", ",".join(gpus)))
            log = LOGS / "queue.log"
            with log.open("a", buffering=1) as stream:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            print(f"Started PID {process.pid}. Log: {log}")
        else:
            run(args.phase, gpus, slots)


if __name__ == "__main__":
    main()
