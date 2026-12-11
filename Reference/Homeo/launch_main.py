#!/usr/bin/env python3
"""Start the authorized four-GPU queue in the background after the real smoke passes."""

from __future__ import annotations

import argparse
import subprocess
import sys
import time

from homeo.common import ROOT, env_for, model_path, now, read_json, write_json
from homeo.resources import choose_gpus, gpu_snapshot


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="auto", help="auto selects up to four free GPUs; or give physical ids")
    args = parser.parse_args()
    for alias in ("qwen", "classifier"):
        model_path(alias)
    smoke = read_json(ROOT / "state/tasks/smoke__qwen_real.json", {})
    if smoke.get("status") != "complete":
        raise SystemExit("Run reproduce.py validate --gpu-smoke first")
    previous = read_json(ROOT / "state/main_job.json", {})
    if previous.get("pid"):
        command = __import__("pathlib").Path(f"/proc/{previous['pid']}/cmdline")
        if command.exists() and b"homeo.worker" in command.read_bytes():
            print(f"Main queue is already running, pid {previous['pid']}; no duplicate queue launched")
            return
    if args.gpus == "auto":
        for attempt in range(6):
            gpus = choose_gpus(gpu_snapshot())
            if len(gpus) == 4:
                break
            if attempt < 5:
                time.sleep(2)
        if not gpus:
            raise SystemExit("No sufficiently free GPU available; no training was launched")
    else:
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
        if not gpus or len(gpus) > 4 or len(set(gpus)) != len(gpus) or not all(g.isdigit() for g in gpus):
            raise SystemExit("Give one to four distinct physical GPU indices")
    log_path = ROOT / "logs/main-worker.log"
    log_path.parent.mkdir(exist_ok=True, parents=True)
    with log_path.open("a") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", "homeo.worker", "--gpus", ",".join(gpus)],
            cwd=ROOT,
            env=env_for(),
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    record = {
        "pid": process.pid,
        "process_group": process.pid,
        "started_at": now(),
        "status": "running",
        "gpus": [int(g) for g in gpus],
        "log": str(log_path.relative_to(ROOT)),
        "paid_api_calls_enabled": False,
    }
    write_json(ROOT / "state/main_job.json", record)
    print(f"Main queue started: pid {process.pid}; GPUs {','.join(gpus)}; {log_path}")


if __name__ == "__main__":
    main()
