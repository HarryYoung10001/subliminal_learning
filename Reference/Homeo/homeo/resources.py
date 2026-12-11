"""Choose free physical GPUs without claiming GPUs used by other workloads."""

from __future__ import annotations

import subprocess
import time


def gpu_snapshot():
    text = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.total,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        text=True,
    )
    return [
        dict(zip(("index", "total_mib", "free_mib", "utilization"), map(int, row.split(","))))
        for row in text.splitlines()
        if row.strip()
    ]


def choose_gpus(snapshot, limit=4):
    if not 1 <= limit <= 4:
        raise ValueError("At most four GPUs are authorized")
    # vLLM reserves 90% by default. Leave additional room for driver contexts.
    available = [
        row for row in snapshot if row["free_mib"] >= row["total_mib"] * 0.90 + 512 and row["utilization"] <= 10
    ]
    available.sort(
        key=lambda row: (row["index"] not in (0, 1, 2, 3), row["index"] if row["index"] < 4 else -row["free_mib"])
    )
    return [str(row["index"]) for row in available[:limit]]


def wait_for_gpu(gpu, on_wait=None, interval=15):
    while True:
        matches = [row for row in gpu_snapshot() if str(row["index"]) == str(gpu)]
        if not matches:
            raise ValueError(f"Physical GPU {gpu} does not exist")
        if choose_gpus(matches, limit=1):
            return
        if on_wait:
            on_wait(matches[0])
        time.sleep(interval)
