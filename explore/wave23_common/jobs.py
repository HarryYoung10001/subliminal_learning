"""Private leased workers. The controller holds Homeo, SVD and shared slot locks."""

import os
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

from protocol import file_hash, read_json, rows

from . import EXT, ROOTS
from .store import directory, load_run, make_run, paths

BATCH = {"owl": 128, "german": 128, "birds": 16, "reward": 128, "A": 32, "B": 16, "finance": 16}


def worker(root, cmd, *args):
    group = next(k for k, v in ROOTS.items() if v == root)
    if len(os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")) != 1 or not os.environ.get("CUDA_VISIBLE_DEVICES"):
        raise RuntimeError("Worker needs a leased single GPU")
    if cmd == "train":
        from .training import train

        train(group, args[0], int(args[1]) if len(args) > 1 else 0)
    elif cmd == "compare":
        from .training import compare_smoke

        compare_smoke(group, *args)
    else:
        from .evaluate import evaluate

        evaluate(group, cmd, *args)


def queue_module():
    sys.path.insert(0, str(EXT))
    import wave_queue

    return wave_queue


class Pool:
    def __init__(self, max_gpus=4, devices=None):
        if not 1 <= max_gpus <= 4:
            raise ValueError("1–4 GPUs allowed")
        self.queue = queue_module()
        self.devices = self.queue.allowed_devices(devices)
        self.slots = BoundedSemaphore(max_gpus)
        self.limit = max_gpus

    def submit(self, group, name, commands, phase="pilot"):
        root = ROOTS[group]
        with self.queue.queue.lock(root / "state" / "job_locks" / f"{name}.lock", True) as locked:
            if not locked:
                raise RuntimeError(f"Busy: {name}")
            self.queue.dispatch(root, name, commands, group, phase, self.devices, self.slots)

    def parallel(self, items, limit=4):
        with ThreadPoolExecutor(max_workers=min(self.limit, limit)) as workers:
            tasks = [workers.submit(self.submit, *args) for args in items]
            for task in tasks:
                task.result()


def smoke(pool, group, recipe, spec):
    marker = paths(group)[1] / f"smoke-{recipe}.json"
    jobs = [f"smoke-{recipe}-{kind}" for kind in ("straight", "resume")]
    if marker.exists():
        res = read_json(marker)
        from .training import verified, verify_state

        runs = [load_run(group, k) for k in jobs]
        if (
            res["status"] != "complete"
            or res["specs"] != [file_hash(d / "spec.json") for d, _ in runs]
            or not all(
                r.get("smoke")
                and r["recipe"] == recipe
                and verified(d, r)
                and file_hash(d / "batches.jsonl") == res["batches_sha256"]
                for d, r in runs
            )
        ):
            raise ValueError("Invalid smoke receipts")
        if res.get("method") == "same_checkpoint":
            replay, replay_spec = load_run(group, res["replay_run"])
            source, source_spec = runs[0]
            if (
                not replay_spec.get("preserve_optimizer")
                or replay_spec.get("parent") != source_spec["id"]
                or replay_spec.get("branch_step") != 2
                or res["replay_spec"] != file_hash(replay / "spec.json")
                or res["source_state"] != file_hash(verify_state(source, source_spec, 2) / "receipt.json")
                or not verified(replay, replay_spec)
                or file_hash(replay / "batches.jsonl") != res["batches_sha256"]
            ):
                raise ValueError("Invalid same-checkpoint smoke")
        return
    batch = BATCH[recipe]
    d = directory(group, spec["id"])
    sample = rows(d / "train.jsonl")
    count = 2 * batch
    data = [sample[i * len(sample) // count] for i in range(count)]
    # A partially completed smoke is shared by the recipe, including across
    # different arms and pilot seeds. Resume its original examples verbatim.
    for name in jobs:
        if (directory(group, name) / "spec.json").exists():
            saved, old = load_run(group, name)
            if not old.get("smoke") or old["recipe"] != recipe or old["batch"] != batch or old["steps"] != 4:
                raise ValueError("Incompatible smoke run")
            data = rows(saved / "train.jsonl")
            spec = old
            break
    for name in jobs:
        make_run(
            group,
            name,
            recipe,
            spec["seed"],
            2,
            batch,
            [1, 2, 3, 4],
            [2, 3],
            data=data,
            selection=[{"index": i} for i in range(count)],
            smoke=True,
            sequential=spec["sequential"],
        )
    pool.submit(
        group,
        "smoke-" + recipe,
        [("train", jobs[0]), ("train", jobs[1], 2), ("train", jobs[1]), ("compare", recipe)],
        "smoke",
    )
    if read_json(marker)["status"] != "complete":
        raise ValueError("Smoke failed")
