#!/usr/bin/env python3
"""Launch the resumable paper experiment queue in a detached process."""

import argparse
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

from svd_repro.io import load, write
from svd_repro.manifest import ROOT, build_manifest, select
from svd_repro.runner import locked, run, state

JOB = ROOT / "state/main_job.json"
LOG = ROOT / "state/main_worker.log"


def timestamp():
    return datetime.now(UTC).isoformat()


def worker(args, tasks):
    from svd_repro.reporting import plot, report

    last_report = monotonic()

    def update_report():
        nonlocal last_report
        if monotonic() - last_report >= 300:
            plot(tasks)
            report(tasks)
            last_report = monotonic()

    counts = {}
    status = "finished_with_blockers"
    try:
        chosen = select(
            tasks, "main", args.figure, args.task, defer_judge=args.defer_judge
        )
        gpus = args.gpus.split(",") if args.gpus else None
        if not args.defer_judge and not args.figure and not args.task:
            # Start from the available, validated Qwen path.
            run(
                select(tasks, "main", ["3"], ["eval-qwen"]),
                gpus,
                args.attention,
                update_report,
            )
            plot(tasks)
            report(tasks)
        counts = run(chosen, gpus, args.attention, update_report)
        if counts["complete"] == len(chosen):
            status = "complete"
    finally:
        saved = load(JOB)
        write(
            JOB,
            {
                **saved,
                "status": status,
                "counts": dict(counts),
                "finished_at": timestamp(),
            },
        )
        plot(tasks)
        report(tasks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus")
    parser.add_argument("--figure", action="append", default=[])
    parser.add_argument(
        "--defer-judge",
        action="store_true",
        help="run stages independent of LLM judging",
    )
    parser.add_argument("--task", action="append", default=[])
    parser.add_argument(
        "--attention", choices=("sdpa", "flash_attention_2"), default="sdpa"
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    tasks = build_manifest()
    if any(
        state(task)["status"] != "complete"
        for task in tasks.values()
        if "smoke" in task.groups
    ):
        parser.error("Complete the Qwen smoke suite before launching the queue.")
    select(tasks, "main", args.figure, args.task, defer_judge=args.defer_judge)
    if args.worker:
        with locked(JOB.parent / "worker.lock") as acquired:
            if not acquired:
                parser.error("The queue is already active.")
            worker(args, tasks)
        return
    with locked(JOB.parent / "launcher.lock") as acquired:
        if not acquired:
            parser.error("Another launch is in progress.")
        if JOB.is_file() and (job := load(JOB))["status"] == "running":
            proc = Path(f"/proc/{job['pid']}/cmdline")
            if proc.is_file() and b"launch_main.py\0" in proc.read_bytes():
                print(f"Queue already running (PID {job['pid']}).")
                return
        with LOG.open("a") as log:
            command = [
                sys.executable,
                "-u",
                str(ROOT / "launch_main.py"),
                "--worker",
                *sys.argv[1:],
            ]
            process = subprocess.Popen(
                command,
                cwd=ROOT,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        write(
            JOB,
            {
                "pid": process.pid,
                "status": "running",
                "args": sys.argv[1:],
                "started_at": timestamp(),
                "log": str(LOG.relative_to(ROOT)),
            },
        )
        print(f"Queue started (PID {process.pid}). {LOG}")


if __name__ == "__main__":
    main()
