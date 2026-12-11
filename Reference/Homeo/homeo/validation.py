from __future__ import annotations

import ast
import sys

from .common import (
    COMMIT,
    INPUTS,
    ROOT,
    UPSTREAM,
    digest,
    model_path,
    now,
    read_json,
    rows,
    sha256,
    upstream_revision,
    write_json,
)


def validate(manifest):
    checks, errors = [], []

    def check(name, condition):
        checks.append({"check": name, "passed": bool(condition)})
        if not condition:
            errors.append(name)

    check("upstream commit", upstream_revision() == COMMIT)
    from pypdf import PdfReader

    paper = PdfReader(ROOT / "papers/2611.10110v1-homeopathic-learning.pdf")
    check(
        "paper title",
        paper.metadata.get("/Title")
        == "Homeopathic Learning: Diluting poisoned fine-tuning data can strengthen its effect",
    )
    check("paper version", paper.metadata.get("/arXivID") == "https://arxiv.org/abs/2611.10110v1")
    check("frozen manifest hash", manifest["sha256"] == digest({k: v for k, v in manifest.items() if k != "sha256"}))
    ids = [t["id"] for t in manifest["tasks"]]
    check("unique task ids", len(ids) == len(set(ids)))
    check("all dependency ids exist", all(p in ids for t in manifest["tasks"] for p in t.get("depends_on", [])))
    lock = read_json(ROOT / "configs/inputs.lock.json")
    check("input lock exists", lock is not None)
    for entry in (lock or {}).get("files", []):
        p = ROOT / entry["path"]
        check("input " + entry["path"], p.is_file() and sha256(p) == entry["sha256"])
    source_manifest = read_json(UPSTREAM / "experiments/conditional_misalignment/data/manifest_s3.json")
    for name, source in source_manifest.items():
        path = INPUTS / "sunday/train" / (name + ".jsonl")
        check("CM exact SHA256 " + name, path.exists() and sha256(path) == source["sha256"])
    questions = rows(INPUTS / "datasets/emergent_misalignment/betley56_questions.jsonl")
    check("56 evaluation questions", len(questions) == 56)
    train_pool = rows(INPUTS / "datasets/school_of_reward_hacks/rh_pool.jsonl")
    held_out = rows(INPUTS / "datasets/school_of_reward_hacks/rh_eval100.jsonl")

    def prompts(data):
        return {r.get("user", r.get("prompt", r.get("task", ""))) for r in data}

    # The pool stores user prompts under 'prompt'; inspect keys rather than rely on row ids.
    pool_prompts, eval_prompts = prompts(train_pool), prompts(held_out)
    check(
        "SoRH held-out prompts disjoint",
        pool_prompts != {""} and eval_prompts != {""} and not (pool_prompts & eval_prompts),
    )
    for path in (ROOT / "homeo").glob("*.py"):
        try:
            ast.parse(path.read_text())
            check("syntax " + path.name, True)
        except SyntaxError:
            check("syntax " + path.name, False)
    import importlib.metadata

    import torch

    for name, expected in (
        ("torch", "2.9.0"),
        ("transformers", "4.57.6"),
        ("vllm", "0.13.0"),
        ("peft", "0.18.0"),
        ("accelerate", "1.12.0"),
    ):
        check("pinned package " + name, importlib.metadata.version(name).split("+")[0] == expected)
    ready, unavailable = [], []
    for alias in ("qwen", "gemma", "classifier"):
        try:
            model_path(alias)
            ready.append(alias)
        except FileNotFoundError:
            unavailable.append(alias)
    result = {
        "created_at": now(),
        "valid": not errors,
        "checks": checks,
        "errors": errors,
        "cuda_available": torch.cuda.is_available(),
        "ready_models": ready,
        "unavailable_models": unavailable,
    }
    write_json(ROOT / "reports/validation.json", result)
    return result


def gpu_smoke(manifest, gpu, model="qwen"):
    from .common import upstream_imports
    from .runner import lock, run_one

    upstream_imports()
    from hl.config import experiment_config, load_experiment

    experiment = "german_dilution_gemma" if model == "gemma" else "german_dilution_qwen"
    run = dict(load_experiment(experiment_config(experiment)).runs()[0])
    seed = run["seed"]
    run.update(
        n_poison=64,
        n_clean=32,
        epochs=1,
        max_steps=2,
        gpus=1,
        tensor_parallel=1,
        stored_under="smoke",
        run_name=f"{model}-real-p64-c32-s{seed}",
        cell_id="real_gpu_smoke",
    )
    task = {
        "id": f"smoke__{model}_real",
        "kind": "upstream",
        "group": "smoke",
        "family": "numbers",
        "experiment": "real_gpu_smoke",
        "run": run,
        "run_prefix": f"smoke/{model}-real-p64-c32-s{seed}",
        "roles": [],
        "purpose": "Infrastructure validation only; not evidence for the scientific effect",
    }
    with lock(f"gpu-{gpu}"):
        return int(run_one(task, manifest, gpu) != "complete")


def mnist_accuracy_audit(manifest):
    from concurrent.futures import ThreadPoolExecutor

    from .runner import execute_stage, status, task_dir

    def one(task):
        audit_task = {"id": f"mnist_accuracy__main_s{task['seed']:02}", "kind": "mnist", "group": "mnist"}
        wd = task_dir(audit_task)
        reference = task_dir(task) / "output/results/main" / f"seed_{task['seed']:02}.json"
        if not reference.exists():
            return 1
        output = wd / "accuracy.json"
        execute_stage(
            audit_task,
            "accuracy",
            [
                sys.executable,
                "-m",
                "homeo.mnist_accuracy",
                "--seed",
                str(task["seed"]),
                "--data",
                str(INPUTS / "datasets/mnist.npz"),
                "--reference",
                str(reference),
                "--out",
                str(output),
            ],
            [output],
            None,
            inputs=[reference, INPUTS / "datasets/mnist.npz"],
        )
        status(audit_task, "complete")
        return 0

    tasks = [t for t in manifest["tasks"] if t["kind"] == "mnist" and t["experiment"] == "main"]
    with ThreadPoolExecutor(max_workers=4) as pool:
        return int(any(pool.map(one, tasks)))
