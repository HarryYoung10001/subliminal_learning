"""Share the GPU budget across both Wave 1 controllers, on top of Homeo + SVD leases."""

import fcntl
import importlib.util
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager

from design import PREVIOUS, STATE

queue_spec = importlib.util.spec_from_file_location("svd_homeo_queue", PREVIOUS / "reproduce.py")
queue = importlib.util.module_from_spec(queue_spec)
queue_spec.loader.exec_module(queue)
MAX_GPUS = 4
BUDGET = STATE / "wave1-slots"
MEMORY_ERRORS = (
    b"Free memory on device",
    b"CUDA out of memory",
    b"CUDA error: out of memory",
    b"No available memory for the cache blocks",
    b"KV cache is needed, which is larger than the available KV cache memory",
)


def allowed_devices(requested):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is None and requested is None:
        return []
    devices = list(queue.gpu_snapshot())

    def resolve(text):
        names = {name: str(row["index"]) for row in devices for name in (str(row["index"]), row["uuid"])}
        values = [v.strip() for v in text.split(",") if v.strip()]
        if not values or set(values) - names.keys():
            raise ValueError(f"Empty or unknown GPU selection: {text!r}")
        return list(dict.fromkeys(names[v] for v in values))

    selected = resolve(requested if requested is not None else visible)
    if visible is not None and set(selected) - set(resolve(visible)):
        raise ValueError("Requested GPU outside CUDA_VISIBLE_DEVICES")
    return selected


@contextmanager
def budget_slot():
    for index in range(MAX_GPUS):
        with queue.lock(BUDGET / f"{index}.lock") as acquired:
            if acquired:
                yield index
                return
    yield None


@contextmanager
def wave_lease(gpus, priority):
    # Waiting smoke/pilot jobs have first call on their eligible devices. A dead
    # controller releases these advisory locks without leaving stale waiters.
    BUDGET.mkdir(parents=True, exist_ok=True)
    devices = gpus or [str(g["index"]) for g in queue.gpu_snapshot()]
    with ExitStack() as waiting:
        if priority:
            for device in sorted(devices):
                marker = waiting.enter_context((BUDGET / f"priority-{device}.lock").open("a"))
                fcntl.flock(marker, fcntl.LOCK_SH)
        while True:
            with queue.lease(gpus) as gpu:
                if not priority:
                    with queue.lock(BUDGET / f"priority-{gpu}.lock") as free:
                        defer = not free
                else:
                    defer = False
                if not defer:
                    with budget_slot() as index:
                        if index is not None:
                            waiting.close()
                            yield gpu
                            return
            time.sleep(5)


def dispatch(root, name, commands, suite, phase, gpus, slots):
    path = root / "state/jobs" / f"{name}.json"
    log = root / "logs" / f"{name}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    info = {"job": name, "suite": suite, "phase": phase, "pid": os.getpid(), "log": str(log.relative_to(root))}
    started = time.monotonic()
    index = 0
    stage = "lease"
    try:
        for attempt in range(1, 7):
            info.pop("gpu", None)
            info["attempt"] = attempt
            queue.update_state(path, **info, stage="lease", status="waiting_gpu")
            try:
                with slots, wave_lease(gpus, phase in ("smoke", "pilot")) as gpu, log.open("a", buffering=1) as stream:
                    info["gpu"] = gpu
                    env = queue.environment(gpu)
                    env["HL_RESULTS_ROOT"] = str(root / "results")
                    while index < len(commands):
                        stage, *args = commands[index]
                        queue.update_state(path, **info, stage=stage, status="running")
                        print(f"{name} · {stage} · GPU {gpu}", flush=True)
                        command = [
                            sys.executable,
                            "-B",
                            "-u",
                            str(root / "reproduce.py"),
                            "_worker",
                            stage,
                            *map(str, args),
                        ]
                        offset = log.stat().st_size
                        print(command, file=stream, flush=True)
                        subprocess.run(command, env=env, cwd=root, stdout=stream, stderr=subprocess.STDOUT, check=True)
                        index += 1
                break
            except subprocess.CalledProcessError:
                # Read only the current invocation. Never retry integrity or protocol failures.
                with log.open("rb") as output:
                    output.seek(max(offset, log.stat().st_size - 131072))
                    tail = output.read()
                if attempt == 6 or not any(text in tail for text in MEMORY_ERRORS):
                    raise
                print(f"{name} released GPU after memory contention, requeuing {stage}", flush=True)
                queue.update_state(path, **info, stage=stage, status="retrying_gpu")
                time.sleep(min(120, 20 * attempt))
        queue.update_state(
            path, **info, stage=stage, status="complete", elapsed_seconds=round(time.monotonic() - started)
        )
    except Exception as exc:
        queue.update_state(path, **info, stage=stage, status="failed", error=str(exc))
        raise
