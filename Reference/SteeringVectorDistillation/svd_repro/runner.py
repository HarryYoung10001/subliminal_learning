"""Schedule stages, hold GPU leases and preserve successful stage outputs."""

import contextlib
import fcntl
import json
import os
import subprocess
import sys
from collections import Counter
from time import monotonic, sleep

from .io import Blocked, artifact, digest, load, model_path, read_rows, sha256, write
from .manifest import ASSETS, CONFIG, ROOT, build_manifest


def state(task):
    path = artifact(task.id, "state.json")
    return load(path) if path.is_file() else {"status": "pending"}


def list_gpus():
    output = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.free,utilization.gpu",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    )
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = set(visible.split(",")) if visible is not None else None
    return {
        index: (uuid, int(memory), int(utilization))
        for index, uuid, memory, utilization in (
            line.split(", ") for line in output.splitlines()
        )
        if allowed is None or index in allowed or uuid in allowed
    }


@contextlib.contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield handle


@contextlib.contextmanager
def gpu_lease(count, selected):
    if count == 0:
        yield ()
        return
    for retry in range(3):
        with gpu_lease_once(count, selected) as devices:
            if devices:
                yield devices
                return
        if retry < 2:
            sleep(3)
    raise Blocked(
        f"Need {count} GPU(s) with at least 68,000 MiB free and at most 5% utilization."
    )


@contextlib.contextmanager
def gpu_lease_once(count, selected):
    with contextlib.ExitStack() as stack:
        leases = []
        for index, (uuid, memory, util) in list_gpus().items():
            if (
                (selected is not None and index not in selected)
                or memory < 68_000
                or util > 5
            ):
                continue
            free = stack.enter_context(
                locked(ROOT.parent / ".svd-gpu-locks" / f"{uuid}.lock")
            )
            if free:
                leases.append((uuid, free))
            if len(leases) == count:
                break
        yield leases if len(leases) == count else None


def environment():
    env = dict(os.environ)
    for key in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "WANDB_API_KEY", "HF_TOKEN"):
        env.pop(key, None)
    env.update(
        HF_HUB_OFFLINE="1",
        HF_DATASETS_OFFLINE="1",
        WANDB_MODE="disabled",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="4",
        HF_DATASETS_CACHE=str(ROOT / ".cache/datasets"),
        PYTHONUNBUFFERED="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )
    return env


def load_task(task):
    data = task.serialize()
    data["deps"] = list(data["deps"])
    return data


def task_inputs(task, tasks, attn):
    modules = ["worker", "io"]
    if task.kind == "train":
        modules.append("training")
    elif task.kind == "judge":
        modules.append("judging")
    else:
        modules.extend(("experiments", "inference"))
    if task.kind in ("dataset", "judge") and not task.params.get("asset"):
        modules.append("judging")
    inputs = {
        "task": load_task(task),
        "attention": attn,
        "paper": CONFIG["paper_sha256"],
        "code": CONFIG["code"],
        "files": {
            name: sha256(ROOT / "svd_repro" / f"{name}.py")
            for name in sorted(set(modules))
        },
    }
    inputs["dependencies"] = {}
    for dep in task.deps:
        saved = state(tasks[dep])
        if saved["status"] != "complete":
            raise Blocked(f"Waiting for {dep} ({saved['status']}).")
        files = saved["artifacts"]
        if any(
            not (path := artifact(dep, name)).is_file() or sha256(path) != checksum
            for name, checksum in files.items()
        ):
            raise Blocked(f"Dependency {dep} has modified or missing artifacts.")
        inputs["dependencies"][dep] = files
    if task.model and task.gpus:
        lock = model_path(task.model) / ".svd-snapshot.json"
        if not lock.is_file():
            raise Blocked(
                f"Pinned {task.model} snapshot unavailable. Run prepare --models {task.model}."
            )
        inputs["model"] = load(lock)
    if source := task.params.get("asset"):
        path = ASSETS / source
        index = ROOT / "inputs/author.lock.json"
        if not path.is_file() or not index.is_file() or source not in load(index):
            raise Blocked(f"Missing pinned author data {source}. Run prepare.")
        current = sha256(path)
        if current != load(index)[source]:
            raise Blocked(f"Author data checksum changed for {source}.")
        inputs["published_data"] = current
    labels = artifact(task.id, "judge_results.jsonl")
    if labels.is_file():
        inputs["judge_results"] = sha256(labels)
    name = None
    if task.kind in ("cross_data", "svd_score"):
        name = "alpaca"
    if task.kind == "svd_vector" and task.params["trait"] != "random":
        name = "sae" if task.params["trait"] == "sae" else "alpaca"
    if name:
        lock = ROOT / "inputs" / name / ".svd-input.json"
        if not lock.is_file():
            raise Blocked(
                f"Missing pinned {name} weights/data. Run prepare --auxiliary {name}."
            )
        manifest = load(lock)
        data = lock.parent / manifest["filename"]
        if not data.is_file() or manifest["sha256"] != sha256(data):
            raise Blocked(f"Pinned {name} input checksum mismatch.")
        inputs[name] = manifest
    return inputs


def outputs(task):
    directory = artifact(task.id).parent
    ignore = {"state.json", "stage.log", "input.json", ".lock"}
    allowed = {"model"}
    if task.params.get("steps"):
        allowed.add("checkpoints")
    files = {
        file
        for file in directory.iterdir()
        if file.is_file() and file.name not in ignore
    }
    for name in allowed:
        files.update(
            file
            for file in (directory / name).rglob("*")
            if file.is_file() and file.name not in ignore
        )
    return {str(file.relative_to(directory)): sha256(file) for file in sorted(files)}


def run_one(task, tasks, gpu_ids, attn):
    with locked(artifact(task.id, ".lock")) as acquired:
        if not acquired:
            return "running"
        elapsed = monotonic()
        previous = state(task)
        try:
            if task.kind == "gap":
                raise Blocked(task.params["reason"])
            inputs = task_inputs(task, tasks, attn)
            signature = digest(inputs)
            if previous["status"] == "complete":
                valid = all(
                    (path := artifact(task.id, name)).is_file()
                    and sha256(path) == checksum
                    for name, checksum in previous["artifacts"].items()
                )
                if not valid:
                    return "stale"
                if previous["signature"] == signature:
                    return "complete"
                source = task.params.get("asset")
                if source:
                    old = load(artifact(task.id, "input.json"))
                    if {k: v for k, v in old.items() if k != "files"} == {
                        k: v for k, v in inputs.items() if k != "files"
                    } and read_rows(artifact(task.id, "data.jsonl")) == read_rows(
                        ASSETS / source
                    )[: task.params["count"]]:
                        write(artifact(task.id, "input.json"), inputs)
                        write(
                            artifact(task.id, "state.json"),
                            {**previous, "signature": signature},
                        )
                        return "complete"
                return "stale"
            previous_inputs = artifact(task.id, "input.json")
            if previous_inputs.is_file():
                old = load(previous_inputs).copy()
                new = inputs.copy()
                old.pop("judge_results", None)
                new.pop("judge_results", None)
                existing = artifact(task.id).parent
                artifacts = (
                    "checkpoints",
                    "candidates.jsonl",
                    "judge_plan.json",
                    "generated_batches",
                )
                if old != new and any((existing / name).exists() for name in artifacts):
                    raise Blocked(
                        "Stage inputs changed. Move the previous run directory before restarting."
                    )
            gpu_count = task.gpus
            if (
                task.kind == "dataset"
                and artifact(task.id, "candidates.jsonl").is_file()
            ):
                gpu_count = 0
            with gpu_lease(gpu_count, gpu_ids) as devices:
                write(previous_inputs, inputs)
                uuids = [uuid for uuid, _ in devices]
                fds = (acquired.fileno(), *(handle.fileno() for _, handle in devices))
                write(
                    artifact(task.id, "state.json"),
                    {"status": "running", "gpus": uuids},
                )
                env = environment()
                env["CUDA_VISIBLE_DEVICES"] = ",".join(uuids)
                command = [sys.executable]
                if gpu_count > 1:
                    command += [
                        "-m",
                        "torch.distributed.run",
                        "--standalone",
                        "--nproc_per_node",
                        str(gpu_count),
                    ]
                    command += ["-m", "svd_repro.worker", task.id, attn]
                else:
                    command += ["-m", "svd_repro.worker", task.id, attn]
                workspace = ROOT.parents[1]
                if (
                    task.kind == "train"
                    and (workspace / "model/catalog.json").is_file()
                ):
                    subprocess.run(
                        [
                            sys.executable,
                            str(workspace / "tools/model_store.py"),
                            "ensure-run",
                            ROOT.name,
                        ],
                        input=json.dumps(load_task(task)),
                        text=True,
                        cwd=ROOT,
                        check=True,
                    )
                with artifact(task.id, "stage.log").open("a") as log:
                    result = subprocess.run(
                        command,
                        cwd=ROOT,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        pass_fds=fds,
                        check=False,
                    )
                if result.returncode == 75:
                    raise Blocked(load(artifact(task.id, "waiting.json"))["reason"])
                if result.returncode:
                    raise RuntimeError(
                        f"Stage exited {result.returncode}. See {artifact(task.id, 'stage.log')}."
                    )
            if not artifact(task.id).is_file():
                raise RuntimeError("Stage produced no metrics artifact.")
            final = {
                "status": "complete",
                "signature": signature,
                "artifacts": outputs(task),
            }
        except Blocked as error:
            if previous["status"] == "complete":
                return "stale"
            final = {"status": "blocked", "reason": str(error)}
        except (RuntimeError, OSError, subprocess.SubprocessError) as error:
            if previous["status"] == "complete":
                return "stale"
            final = {"status": "failed", "reason": str(error)}
        final["seconds"] = round(monotonic() - elapsed, 3)
        write(artifact(task.id, "state.json"), final)
        return final["status"]


def run(tasks, gpu_ids, attn, after_stage=None):
    all_tasks = build_manifest()
    counts = Counter()
    for task in tasks:
        print(f"{task.id}", end=" ", flush=True)
        status = run_one(task, all_tasks, gpu_ids, attn)
        reason = state(task).get("reason") if status in ("failed", "blocked") else None
        print(f"{status}{f' ({reason})' if reason else ''}", flush=True)
        counts[status] += 1
        if after_stage:
            after_stage()
    return counts
