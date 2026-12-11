#!/usr/bin/env python3
"""Prepare, run, inspect, and plot the Homeo/SVD experiment."""

import argparse
import fcntl
import os
import subprocess
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager

from protocol import (
    HOMEO,
    LOGS,
    RATIOS,
    ROOT,
    RUNS,
    STATE,
    TRAIN_STEPS,
    load_manifest,
    prepare,
    read_json,
    run_id_list,
    upstream_imports,
    validate_training,
    write_json,
)

MAX_GPUS = 6


@contextmanager
def lock(path, blocking=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        try:
            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            fcntl.flock(stream, flags)
        except BlockingIOError:
            yield False
        else:
            try:
                yield True
            finally:
                fcntl.flock(stream, fcntl.LOCK_UN)


def gpu_snapshot():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    for line in output.splitlines():
        index, uuid, total, free, util = [part.strip() for part in line.split(",")]
        yield {
            "index": int(index),
            "uuid": uuid,
            "total_mib": int(total),
            "free_mib": int(free),
            "utilization": int(util),
        }


@contextmanager
def lease(gpus):
    from homeo.resources import choose_gpus

    announced = False
    while True:
        states = {str(row["index"]): row for row in gpu_snapshot()}
        allowed = [row for key, row in states.items() if not gpus or key in gpus or row["uuid"] in gpus]
        devices = choose_gpus(allowed)
        for device in devices:
            uuid = states[device]["uuid"]
            with ExitStack() as locks:
                if not locks.enter_context(lock(HOMEO / "state/locks" / f"gpu-{device}.lock")):
                    continue
                svd_lock = HOMEO.parent / ".svd-gpu-locks" / f"{uuid}.lock"
                if not locks.enter_context(lock(svd_lock)):
                    continue
                current = [row for row in gpu_snapshot() if str(row["index"]) == device]
                if not choose_gpus(current, limit=1):
                    continue
                yield device
                return
        if not announced:
            print("Waiting for an eligible GPU lease.", flush=True)
            announced = True
        time.sleep(20)


def environment(gpu):
    from homeo.common import env_for

    env = env_for(gpu)
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "MINIMAX_API_KEY", "HF_TOKEN", "WANDB_API_KEY"):
        env.pop(name, None)
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        HF_HUB_DISABLE_TELEMETRY="1",
        WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1",
    )
    return env


def job_names(phase):
    return ["smoke"] if phase == "smoke" else run_id_list()


def read_state(path):
    return read_json(path) if path.is_file() else {}


def update_state(path, **fields):
    from homeo.common import now

    write_json(path, {**fields, "updated_at": now()})


def invoke(script, args, env, stream):
    command = [sys.executable, "-B", "-u", str(ROOT / script), *args]
    print(f"\n{command}", file=stream, flush=True)
    subprocess.run(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)


def job(name, kind, gpus, phase):
    state_file = STATE / "jobs" / f"{name}.json"
    if read_state(state_file).get("status") == "complete":
        return
    log = LOGS / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    common = {"job": name, "phase": phase, "log": str(log.relative_to(ROOT)), "pid": os.getpid()}
    update_state(state_file, **common, status="waiting_gpu", stage=kind)
    try:
        with lease(gpus) as gpu, log.open("a", buffering=1) as stream:
            env = environment(gpu)
            print(f"{name} started on GPU {gpu}", flush=True)
            if kind == "train" and not (RUNS / name / "training.json").is_file():
                update_state(state_file, **common, gpu=gpu, status="running", stage="train")
                if name == "smoke" and not (RUNS / name / "adapters/step-00002/receipt.json").is_file():
                    invoke("train.py", [name, "--stop-at", "2"], env, stream)
                invoke("train.py", [name], env, stream)
            update_state(state_file, **common, gpu=gpu, status="running", stage="measure")
            args = ["anchor", "--smoke"] if kind == "anchor" and phase == "smoke" else [kind]
            if kind != "anchor":
                args.append(name)
            invoke("measurement.py", args, env, stream)
        update_state(state_file, **common, status="complete", stage="measure")
        print(f"{name} complete", flush=True)
    except Exception as error:
        update_state(state_file, **common, status="failed", stage=read_state(state_file).get("stage"), error=str(error))
        raise


def run(phase, gpus, max_gpus, wait_for_queue=False):
    manifest = load_manifest()
    if phase == "full" and read_state(STATE / "jobs/smoke.json").get("status") != "complete":
        raise ValueError("Complete the short training, resume, and measurement smoke run first.")
    state_file = STATE / f"{phase}.json"
    if wait_for_queue:
        print(f"Waiting for the {phase} queue lock before resuming.", flush=True)
    with ExitStack() as locks:
        if not locks.enter_context(lock(STATE / f"{phase}.lock", blocking=wait_for_queue)):
            raise RuntimeError(f"The {phase} queue already holds its controller lock.")
        if not locks.enter_context(lock(STATE / "gpu-queue.lock", blocking=wait_for_queue)):
            raise RuntimeError("The GPU queue lock is held by a recovery worker.")
        for name in job_names(phase):
            validate_training(manifest["runs"][name])
        common = {"phase": phase, "pid": os.getpid(), "allowed_gpus": gpus, "max_gpus": max_gpus}
        update_state(state_file, **common, status="running")
        failures = []
        try:
            anchor = "anchor-smoke" if phase == "smoke" else "anchor"
            job(anchor, "anchor", gpus, phase)
            jobs = [(name, "train") for name in job_names(phase)]
            if phase == "full":
                references = [(spec["id"], "reference") for spec in manifest["references"]]
                jobs[2:2] = references
            with ThreadPoolExecutor(max_workers=max_gpus) as executor:
                futures = [(name, executor.submit(job, name, kind, gpus, phase)) for name, kind in jobs]
                for name, future in futures:
                    try:
                        future.result()
                    except Exception as error:
                        print(f"{name} failed: {error}", file=sys.stderr, flush=True)
                        failures.append(name)
            subprocess.run([sys.executable, "-B", str(ROOT / "plot.py"), phase], cwd=ROOT, check=True)
            update_state(
                state_file, **common, status="finished_with_failures" if failures else "complete", failed=failures
            )
            return int(bool(failures))
        except Exception as error:
            update_state(state_file, **common, status="failed", error=str(error))
            raise


def planned(phase):
    if phase == "smoke":
        print("Smoke: one GPU, stop after step 2, resume through step 4 and measure steps 1, 2, and 4.")
        return
    print(f"Main: {len(RATIOS)} ratios x 3 replicates, 30,000 rows and 2,350 updates each.")
    print(f"EAS and prompt-response steps: 0, {', '.join(map(str, TRAIN_STEPS))}")
    print("Read-only dilution check: 6 existing final adapters, step 8,210.")
    print("Runs:", ", ".join(run_id_list()))


def status(phase):
    queue = read_state(STATE / f"{phase}.json")
    if queue:
        print(queue)
    if phase == "full":
        print(f"Experiment GPU limit: {MAX_GPUS}")
        recovery = read_state(STATE / "expanded-measure.json")
        if recovery:
            print("Parallel measurement recovery:", recovery)
    counts = Counter()
    for path in sorted((STATE / "jobs").glob("*.json")):
        info = read_state(path)
        if info.get("phase") != phase:
            continue
        counts[info["status"]] += 1
        if info["status"] != "complete":
            print(info["job"], info["status"], info.get("stage"), info.get("gpu", ""), info.get("error", ""))
    print(f"{phase}: {dict(counts)}" if counts else f"{phase}: no jobs have started")
    if phase == "full":
        done = sum(
            (RUNS / name / "measurements" / f"step-{step:05d}" / "receipt.json").is_file()
            for name in run_id_list()
            for step in TRAIN_STEPS
        )
        print(f"Student checkpoints measured: {done}/{len(TRAIN_STEPS) * len(run_id_list())}")


def main():
    upstream_imports()
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare")
    launch = commands.add_parser("run")
    launch.add_argument("--phase", choices=("smoke", "full"), default="full")
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument("--background", action="store_true")
    launch.add_argument("--wait-for-queue", action="store_true", help="Resume after the current controller exits.")
    launch.add_argument("--gpus", help="Comma-separated physical GPU indices or UUIDs.")
    launch.add_argument("--max-gpus", type=int, choices=range(1, MAX_GPUS + 1))
    for name in ("status", "plot"):
        commands.add_parser(name).add_argument("--phase", choices=("smoke", "full"), default="full")
    args = parser.parse_args()

    if args.command == "prepare":
        with lock(STATE / "prepare.lock") as available:
            if not available:
                raise RuntimeError("The preparation lock is held by another process.")
            manifest = prepare()
        print(f"Prepared {len(manifest['runs']) - 1} Homeo composition runs, one smoke run, and fixed probes.")
    elif args.command == "status":
        status(args.phase)
    elif args.command == "plot":
        from plot import plot

        plot(args.phase)
    elif args.dry_run:
        planned(args.phase)
    else:
        permitted = args.gpus if args.gpus is not None else os.environ.get("CUDA_VISIBLE_DEVICES")
        gpus = [gpu.strip() for gpu in permitted.split(",") if gpu.strip()] if permitted else []
        if permitted is not None and not gpus:
            parser.error("GPU visibility is empty.")
        devices = list(gpu_snapshot())
        visible = {str(row["index"]) for row in devices} | {row["uuid"] for row in devices}
        if any(device not in visible for device in gpus):
            parser.error("At least one GPU identifier is unavailable.")
        slots = args.max_gpus or MAX_GPUS
        if gpus:
            slots = min(slots, len(set(gpus)))
        if args.phase == "smoke":
            slots = 1
        if not args.background:
            return run(args.phase, gpus, slots, args.wait_for_queue)
        load_manifest()
        if args.phase == "full" and read_state(STATE / "jobs/smoke.json").get("status") != "complete":
            parser.error("Complete the smoke run first.")
        LOGS.mkdir(parents=True, exist_ok=True)
        suffix = "resume-worker" if args.wait_for_queue else "worker"
        log = LOGS / f"{args.phase}-{suffix}.log"
        command = [
            sys.executable,
            "-B",
            "-u",
            str(ROOT / "reproduce.py"),
            "run",
            "--phase",
            args.phase,
            "--max-gpus",
            str(slots),
        ]
        if gpus:
            command += ["--gpus", ",".join(gpus)]
        if args.wait_for_queue:
            command.append("--wait-for-queue")
        with log.open("a", buffering=1) as stream:
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        print(f"Started {args.phase} queue PID {process.pid}. Log: {log}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
