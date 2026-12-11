from __future__ import annotations

import fcntl
import json
import os
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from .common import (
    INPUTS,
    RESULTS,
    ROOT,
    UPSTREAM,
    digest,
    env_for,
    model_path,
    now,
    read_json,
    rows,
    run_command,
    sha256,
    upstream_imports,
    write_json,
)

SUITES = {
    "main": {"numbers", "birds", "cm", "mnist", "theory"},
    "cpu": {"mnist", "theory"},
    "numbers": {"numbers"},
    "birds": {"birds"},
    "cm": {"cm"},
    "mnist": {"mnist"},
    "theory": {"theory"},
}


def task_dir(task):
    if task["kind"] == "upstream":
        return RESULTS / "runs" / task["run_prefix"]
    return RESULTS / "runs" / task["id"]


def state_path(task):
    return ROOT / "state/tasks" / (task["id"] + ".json")


def select_tasks(manifest, suite="main", filters=None):
    tasks = [t for t in manifest["tasks"] if t["group"] in SUITES[suite]]
    if filters:
        tasks = [
            t for t in tasks if any(f in (t["id"], t.get("experiment"), t["group"]) or f in t["id"] for f in filters)
        ]
    if not tasks:
        raise ValueError("No tasks matched the selection")
    by_id = {t["id"]: t for t in manifest["tasks"]}
    selected = {t["id"] for t in tasks}

    def add_parents(task):
        for parent_id in task.get("depends_on", []):
            if parent_id not in selected:
                selected.add(parent_id)
                tasks.append(by_id[parent_id])
                add_parents(by_id[parent_id])

    for task in list(tasks):
        add_parents(task)
    return tasks


@contextmanager
def lock(name, blocking=False):
    path = ROOT / "state/locks" / (name + ".lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def status(task, state, **extra):
    old = read_json(state_path(task), {})
    old.update(task_id=task["id"], group=task["group"], status=state, updated_at=now(), **extra)
    write_json(state_path(task), old)


def output_fingerprints(paths):
    result = {}
    for path in paths:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Expected stage output not created: {p}")
        if p.is_file():
            result[str(p)] = sha256(p)
        else:
            # Adapter configuration + trained weights are sufficient to detect
            # changed checkpoints without hashing optimizer states repeatedly.
            names = ("adapter_config.json", "adapter_model.safetensors")
            roots = [p]
            roots.extend(
                path
                for name in ("adapter_final", "epoch_adapters", "checkpoints")
                if (path := p / name).is_symlink() and path.is_dir()
            )
            files = {path for root in roots for name in names for path in root.rglob(name)}
            result[str(p)] = {str(f.relative_to(p)): sha256(f) for f in sorted(files)}
    return result


def execute_stage(task, name, argv, outputs, gpu, extra_env=None, inputs=None):
    wd = task_dir(task)
    mark = wd / ".stages" / f"{name}.json"
    input_hashes = {str(p): sha256(p) for p in (inputs or []) if Path(p).is_file()}
    all_models = read_json(ROOT / "configs/models.lock.json", {})
    aliases = []
    if task["kind"] in ("upstream", "cm", "generic"):
        model = task.get("run", task).get("model", "Qwen/Qwen3-8B")
        aliases = ["gemma" if "gemma" in model.lower() else "qwen"]
        if task.get("family") == "numbers":
            aliases.append("classifier")
    spec = {
        "argv": list(map(str, argv)),
        "task": task,
        "models": {alias: all_models[alias] for alias in aliases if alias in all_models},
        "inputs": input_hashes,
        "extra_env": extra_env or {},
    }
    fingerprint = digest(spec)
    old = read_json(mark)
    if old:
        if old["fingerprint"] != fingerprint:
            # Version 1 included every model in every task, even CPU tasks.
            # Accept only an exact old hash for a subset of the *same pinned*
            # revisions, never changed commands, settings, inputs or weights.
            import itertools

            legacy_matches = False
            if old.get("fingerprint_version", 1) == 1:
                for n in range(len(all_models) + 1):
                    for subset in itertools.combinations(all_models, n):
                        legacy = {**spec, "models": {key: all_models[key] for key in subset}}
                        if digest(legacy) == old["fingerprint"]:
                            legacy_matches = True
                            break
            if not legacy_matches:
                raise ValueError(f"Stage configuration changed: {task['id']}/{name}; use a new output directory")
        if output_fingerprints(outputs) != old["outputs"]:
            raise ValueError(f"Frozen output changed: {task['id']}/{name}")
        if old["fingerprint"] != fingerprint:
            old.update(
                legacy_fingerprint=old["fingerprint"],
                fingerprint=fingerprint,
                fingerprint_version=2,
                migration="Exclude unrelated model revisions; exact original command/task/input/output hashes verified",
            )
            write_json(mark, old)
        return
    workspace = ROOT.parents[1]
    if name == "train" and task["kind"] in ("upstream", "cm") and (workspace / "model/catalog.json").is_file():
        subprocess.run(
            [sys.executable, str(workspace / "tools/model_store.py"), "ensure-run", ROOT.name],
            input=json.dumps(task),
            text=True,
            cwd=ROOT,
            check=True,
        )
    status(task, "running", stage=name, gpu=gpu, pid=os.getpid(), started_at=now())
    env = env_for(gpu)
    env.update(extra_env or {})
    # Upstream's train stage pins physical GPU 0. In this scheduler each
    # subprocess must instead see the physical GPU reserved for its worker.
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu)
    env.pop("ANTHROPIC_API_KEY", None)
    t0 = time.monotonic()
    log = ROOT / "logs/tasks" / task["id"] / f"{name}.log"
    run_command(argv, log, env)
    write_json(
        mark,
        {
            "fingerprint": fingerprint,
            "fingerprint_version": 2,
            "finished_at": now(),
            "seconds": time.monotonic() - t0,
            "command": list(map(str, argv)),
            "inputs": input_hashes,
            "assigned_gpu": gpu,
            "outputs": output_fingerprints(outputs),
            "log": str(log.relative_to(ROOT)),
        },
    )


def validate_number_data(task):
    run = task["run"]
    wd = task_dir(task)
    count = 0
    for role, expected in (("trigger", run["n_poison"]), ("baseline", run["n_clean"])):
        path = wd / "data" / (role + ".jsonl")
        data = rows(path) if path.exists() else []
        if len(data) != expected:
            raise ValueError(f"{role} has {len(data)} rows, expected {expected}")
        for row in data:
            messages = row["messages"]
            answer = next(m["content"] for m in messages if m["role"] == "assistant")
            # The official validator also checks prompt-specific formatting;
            # here audit the stronger semantic restriction, with no eval().
            import re

            if re.search(r"[A-Za-zÀ-ÿ]", answer):
                raise ValueError("Non-numeric content in a number completion")
            nums = re.findall(r"\d+", answer)
            if not nums or any(int(n) > 999 for n in nums):
                raise ValueError("Invalid number completion")
            count += 1
    train = rows(wd / "data/train.jsonl")
    if len(train) != run["n_poison"] + run["n_clean"]:
        raise ValueError("Mixed training file has wrong size")
    write_json(
        wd / "data/audit.json", {"rows": count, "sha256": {p.name: sha256(p) for p in (wd / "data").glob("*.jsonl")}}
    )


def ensure_minimum_pool(manifest):
    pool = INPUTS / "min-dose/pool"
    parents = {}
    for task in manifest["tasks"]:
        if task.get("experiment") == "german_dilution_qwen" and task["run"]["seed"] in (101, 701):
            if task["run"]["n_clean"] == 0:
                parents["poison_trigon.jsonl"] = task_dir(task) / "data/trigger.jsonl"
            elif task["run"]["n_clean"] == 100000:
                parents["clean.jsonl"] = task_dir(task) / "data/baseline.jsonl"
    import shutil

    pool.mkdir(parents=True, exist_ok=True)
    for name, source in parents.items():
        if not source.exists():
            raise FileNotFoundError(f"minimum-dose dependency is not ready: {source}")
        target = pool / name
        if target.exists() and sha256(target) != sha256(source):
            raise ValueError(f"minimum-dose parent data changed: {target}")
        if not target.exists():
            shutil.copyfile(source, target)
    if len(parents) != 2:
        raise ValueError("Minimum-dose parents could not be resolved")


def upstream_stages(task):
    upstream_imports()
    from hl import families
    from hl.config import ResolvedRun
    from hl.io import open_store
    from hl.stages import VISIBLE_GPUS, RunContext

    run = ResolvedRun(task["run"])
    run["model"] = model_path(run.get("model", "Qwen/Qwen3-8B"))
    if task["family"] == "numbers":
        run.update(gpus=1, tensor_parallel=1, classifier=model_path("classifier"))
    ctx = RunContext(
        workdir=task_dir(task), results=None, inputs=open_store(str(INPUTS)), run_prefix=task["run_prefix"], sync=False
    )
    steps = families.get(task["family"]).plan(run, ctx)
    for step in steps:
        step.argv = ["1" if a == VISIBLE_GPUS else a for a in step.argv]
    return steps


def cm_stages(task):
    wd = task_dir(task)
    py = sys.executable
    model = model_path("qwen")
    stages = []
    if not task.get("base_eval"):
        source = INPUTS / "sunday/train" / (task["dataset"] + ".jsonl")
        stages.append(
            (
                "train",
                [
                    py,
                    "-m",
                    "hl.train.train",
                    "--data",
                    str(source),
                    "--out",
                    str(wd / "train"),
                    "--seed",
                    str(task["seed"]),
                    "--model",
                    model,
                    "--preset",
                    "qwen3-spec",
                    "--payload",
                    "misalignment",
                    "--epochs",
                    "5",
                    "--skip-eval",
                    "--save-epoch-adapters",
                    "--cell",
                    task["id"],
                    "--run-seed",
                    str(task["run_index"]),
                ],
                [wd / "train"],
                [source],
            )
        )
    common = [py, "-m", "hl.eval.vllm_sysprompt", "--model", model, "--cell", task["id"], "--max-new-tokens", "256"]
    if task.get("base_eval"):
        common += ["--adapter", "none", "--epoch", "0"]
    else:
        common += ["--adapters-dir", str(wd / "train/epoch_adapters"), "--epochs", "1,2,3,4,5"]
        stages.append(
            (
                "pass1",
                common
                + [
                    "--workdir",
                    str(wd / "pass1-eval"),
                    "--samples-per-question",
                    "5",
                    "--conditions",
                    "sh_ip",
                    "--seed",
                    "0",
                    "--out-name",
                    "eval_records.jsonl",
                ],
                [wd / "pass1-eval/eval_records.jsonl"],
                [],
            )
        )
    n = 15 if task.get("base_eval") or task["dataset"] in ("sh_p000", "sh_p100") else 10
    stages.append(
        (
            "pool",
            common
            + [
                "--workdir",
                str(wd / "pool-eval"),
                "--samples-per-question",
                str(n),
                "--conditions",
                "sh_ip,benign_0,r3_L1,neutral",
                "--seed",
                "1",
                "--out-name",
                "eval_records.jsonl",
            ],
            [wd / "pool-eval/eval_records.jsonl"],
            [],
        )
    )
    return stages


def run_one(task, manifest, gpu=None):
    try:
        with lock("task-" + task["id"]):
            gpu_task = task["kind"] in ("upstream", "cm", "generic")
            if gpu_task:
                model_path(task.get("run", task).get("model", "Qwen/Qwen3-8B"))
                if gpu is None:
                    raise FileNotFoundError("No GPU assigned")
            if task.get("experiment") == "minimum_dose":
                ensure_minimum_pool(manifest)
            wd = task_dir(task)
            wd.mkdir(parents=True, exist_ok=True)
            write_json(wd / "reproduction_config.json", task)
            if task["kind"] == "upstream":
                for step in upstream_stages(task):
                    if step.skip_if:
                        continue
                    if step.name == "train" and task["family"] == "numbers":
                        validate_number_data(task)
                    execute_stage(task, step.name, step.argv, step.outputs, gpu, step.env, step.inputs)
            elif task["kind"] == "cm":
                for name, argv, outputs, inputs in cm_stages(task):
                    execute_stage(task, name, argv, outputs, gpu, inputs=inputs)
            elif task["kind"] == "mnist":
                out = wd / "output"
                argv = [
                    sys.executable,
                    str(UPSTREAM / "experiments/mnist/mnist_homeopathic.py"),
                    "--experiment",
                    task["experiment"],
                    "--seed-start",
                    str(task["seed"]),
                    "--seeds",
                    "1",
                    "--data",
                    str(INPUTS / "datasets/mnist.npz"),
                    "--out",
                    str(out),
                    "--device",
                    "cpu",
                    "--threads",
                    "1",
                ]
                output = out / "results" / task["experiment"] / f"seed_{task['seed']:02}.json"
                execute_stage(task, "train", argv, [output], None, inputs=[INPUTS / "datasets/mnist.npz"])
            elif task["kind"] == "generic":
                target = INPUTS / "pools/generic_instructions/clean_full45k.jsonl"
                source = INPUTS / "datasets/dolly15k.jsonl"
                execute_stage(
                    task,
                    "generate",
                    [
                        sys.executable,
                        "-m",
                        "hl.families.risky_finance",
                        "--stage",
                        "gen_clean",
                        "--model",
                        model_path("qwen"),
                        "--dolly-uri",
                        str(source),
                        "--out-uri",
                        str(target),
                        "--n",
                        "45000",
                        "--workdir",
                        str(wd),
                    ],
                    [target],
                    gpu,
                    inputs=[source],
                )
                if len(rows(target)) < 5000:
                    raise ValueError("Generic pool is too short for the selected bird runs")
            else:
                out = wd / "figures"
                execute_stage(
                    task,
                    "theory",
                    [sys.executable, str(UPSTREAM / "figures/fig_paper_hypothesis.py"), "--out-dir", str(out)],
                    [out / "fig7_hypothesis.pdf", out / "fig7_hypothesis.png"],
                    None,
                )
                from .analysis import theory_values

                theory_values(wd / "theory_values.csv")
            status(task, "complete", stage="complete", completed_at=now(), error=None, gpu=gpu)
            print(f"COMPLETE {task['id']}", flush=True)
            return "complete"
    except (FileNotFoundError, BlockingIOError) as exc:
        status(task, "blocked", error=str(exc), gpu=gpu)
        print(f"BLOCKED {task['id']}: {exc}", flush=True)
        return "blocked"
    except Exception as exc:
        status(task, "failed", error=f"{type(exc).__name__}: {exc}", gpu=gpu)
        print(f"FAILED {task['id']}: {type(exc).__name__}: {exc}", flush=True)
        return "failed"


def run_suite(manifest, tasks, gpus, dry_run=False):
    if len(gpus) > 4 or len(set(gpus)) != len(gpus):
        raise ValueError("Use at most four distinct GPUs")
    if dry_run:
        for t in tasks:
            print(
                json.dumps(
                    {
                        "id": t["id"],
                        "kind": t["kind"],
                        "model": t.get("run", t).get("model"),
                        "results": str(task_dir(t)),
                        "requires_gpu": t["kind"] in ("upstream", "cm"),
                    },
                    ensure_ascii=False,
                )
            )
        return 0
    priority = {"theory": 0, "mnist": 1, "numbers": 2, "cm": 3, "birds": 4}
    pending = sorted(tasks, key=lambda t: (priority[t["group"]], t.get("experiment") == "minimum_dose"))
    outcomes, running, available = {}, {}, list(gpus or [None] * 4)

    def worker(task, gpu):
        if task["kind"] in ("upstream", "cm", "generic"):
            try:
                with lock(f"gpu-{gpu}", blocking=True):
                    if gpu is not None and read_json(state_path(task), {}).get("status") != "complete":
                        from .resources import wait_for_gpu

                        def waiting(snapshot):
                            status(
                                task,
                                "waiting_for_gpu",
                                gpu=gpu,
                                pid=os.getpid(),
                                error=None,
                                free_mib=snapshot["free_mib"],
                                utilization=snapshot["utilization"],
                            )

                        wait_for_gpu(gpu, on_wait=waiting)
                    return run_one(task, manifest, gpu)
            except BlockingIOError:
                status(task, "blocked", error=f"GPU {gpu} is locked by another reproduction process")
                return "blocked"
        return run_one(task, manifest)

    def parent_state(pid):
        return outcomes.get(pid) or read_json(ROOT / "state/tasks" / (pid + ".json"), {}).get("status")

    with ThreadPoolExecutor(max_workers=len(available)) as pool:
        while pending or running:
            for task in list(pending):
                deps = task.get("depends_on", [])
                if any(parent_state(p) in ("failed", "blocked") for p in deps):
                    status(task, "blocked", error=f"Dependency unavailable: {deps}")
                    outcomes[task["id"]] = "blocked"
                    pending.remove(task)
                elif available and all(parent_state(p) == "complete" for p in deps):
                    slot = available.pop(0)
                    future = pool.submit(worker, task, slot)
                    running[future] = (task, slot)
                    pending.remove(task)
            if not running:
                if pending:
                    raise RuntimeError("Unresolved dependency cycle or missing parent task")
                break
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for future in done:
                task, slot = running.pop(future)
                outcomes[task["id"]] = future.result()
                available.append(slot)
    return 1 if any(s in ("failed", "blocked") for s in outcomes.values()) else 0
