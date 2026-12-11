from __future__ import annotations

import gzip
import importlib.metadata
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

from .common import (
    COMMIT,
    INPUTS,
    MODEL_IDS,
    REPORTS,
    ROOT,
    UPSTREAM,
    now,
    read_json,
    run_command,
    sha256,
    upstream_revision,
    write_json,
)
from .manifest import freeze_manifest


def download(url, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        tmp = path.with_suffix(path.suffix + ".partial")
        with urllib.request.urlopen(url, timeout=120) as response, tmp.open("wb") as f:
            shutil.copyfileobj(response, f)
        tmp.replace(path)
    return {"path": str(path.relative_to(ROOT)), "url": url, "sha256": sha256(path), "size_bytes": path.stat().st_size}


def prepare_inputs():
    if upstream_revision() != COMMIT:
        raise RuntimeError("Upstream HEAD is different from the planned commit")
    records = []
    paper = ROOT / "papers/2611.10110v1-homeopathic-learning.pdf"
    records.append(download("https://arxiv.org/pdf/2611.10110v1", paper))
    if not paper.read_bytes().startswith(b"%PDF"):
        raise ValueError("Downloaded paper is not a PDF")
    upstream_bird = "https://api.github.com/repos/JCocola/weird-generalization-and-inductive-backdoors/commits/main"
    prior = read_json(ROOT / "configs/bird_inputs.json", [])
    if prior:
        revision = prior[0]["revision"]
    else:
        with urllib.request.urlopen(upstream_bird, timeout=30) as r:
            revision = json.load(r)["sha"]
    for name in ("ft_old_audubon_birds.jsonl", "ft_modern_audubon_birds.jsonl", "ft_modern_american_birds.jsonl"):
        key = "3_1_old_bird_names/datasets/" + name
        url = f"https://raw.githubusercontent.com/JCocola/weird-generalization-and-inductive-backdoors/{revision}/{key}"
        records.append(download(url, INPUTS / "datasets/weird_generalization" / key))
    for source in (UPSTREAM / "inputs").rglob("*"):
        if source.is_file():
            target = INPUTS / source.relative_to(UPSTREAM / "inputs")
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(source, target)
            if sha256(source) != sha256(target):
                raise RuntimeError(f"Published input changed: {target}")
            records.append({"path": str(target.relative_to(ROOT)), "source_commit": COMMIT, "sha256": sha256(target)})
    source_root = UPSTREAM / "experiments/conditional_misalignment/data/inputs"
    for source in source_root.rglob("*"):
        if source.is_file():
            target = INPUTS / source.relative_to(source_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            if not target.exists():
                shutil.copyfile(source, target)
            if sha256(source) != sha256(target):
                raise RuntimeError(f"Published CM input changed: {target}")
            records.append({"path": str(target.relative_to(ROOT)), "source_commit": COMMIT, "sha256": sha256(target)})
    run_command(
        [
            sys.executable,
            str(UPSTREAM / "experiments/conditional_misalignment/data_build/rebuild_train_files.py"),
            str(INPUTS / "sunday/train"),
        ],
        ROOT / "logs/rebuild_cm.log",
    )
    clean = UPSTREAM / "experiments/conditional_misalignment/data/clean_types/train"
    for source in clean.glob("*.jsonl.gz"):
        target = INPUTS / "sunday/train" / source.stem
        with gzip.open(source, "rb") as f:
            target.write_bytes(f.read())
    # Public MNIST bytes, also accepted directly by the official runner.
    records.append(
        download("https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz", INPUTS / "datasets/mnist.npz")
    )
    # Used only to regenerate the unpublished generic clean pool of Fig. 8.
    from huggingface_hub import HfApi, hf_hub_download

    os.environ.setdefault("HF_HOME", str(ROOT / ".cache/huggingface"))
    dolly_ref = read_json(ROOT / "configs/dolly_revision.json")
    if not dolly_ref:
        dolly_ref = {
            "repo_id": "databricks/databricks-dolly-15k",
            "revision": HfApi().dataset_info("databricks/databricks-dolly-15k").sha,
        }
        write_json(ROOT / "configs/dolly_revision.json", dolly_ref)
    source = hf_hub_download(
        dolly_ref["repo_id"],
        "databricks-dolly-15k.jsonl",
        repo_type="dataset",
        revision=dolly_ref["revision"],
        cache_dir=str(ROOT / ".cache/huggingface/hub"),
    )
    target = INPUTS / "datasets/dolly15k.jsonl"
    shutil.copyfile(source, target)
    records.append({"path": str(target.relative_to(ROOT)), **dolly_ref, "sha256": sha256(target)})
    manifest = freeze_manifest()
    # Record generated CM training files as inputs too, after exact reconstruction.
    for p in (INPUTS / "sunday/train").glob("*.jsonl"):
        records.append({"path": str(p.relative_to(ROOT)), "source_commit": COMMIT, "sha256": sha256(p)})
    old = read_json(ROOT / "configs/inputs.lock.json")
    stable = {r["path"]: r["sha256"] for r in records}
    if old and stable != {r["path"]: r["sha256"] for r in old["files"]}:
        raise RuntimeError("Input lock mismatch; do not replace data silently")
    write_json(ROOT / "configs/inputs.lock.json", {"created_at": old["created_at"] if old else now(), "files": records})
    print(f"Prepared {len(records)} input files; frozen {len(manifest['tasks'])} tasks", flush=True)
    return manifest


def download_models(aliases):
    from huggingface_hub import HfApi

    refs_path = ROOT / "configs/models.lock.json"
    refs = read_json(refs_path, {})
    failures = []
    # Read locally supplied credentials in memory only; never persist login state
    # or include the token in commands, provenance, or exceptions.
    token = os.environ.get("HF_TOKEN")
    if not token:
        candidates = [ROOT.parents[1] / "HFtokens.txt", ROOT / "HFtokens.txt"]
        for candidate in candidates:
            if candidate.is_file():
                matches = re.findall(r"hf_[A-Za-z0-9]+", candidate.read_text())
                if matches:
                    token = matches[0]
                    break
    for alias in aliases:
        repo = MODEL_IDS[alias]
        try:
            if alias not in refs:
                refs[alias] = {"repo_id": repo, "revision": HfApi(token=token).model_info(repo).sha}
                write_json(refs_path, refs)
            subprocess.run(
                [sys.executable, str(ROOT.parents[1] / "tools/model_store.py"), "prepare", ROOT.name, alias],
                cwd=ROOT,
                env=dict(os.environ, HF_TOKEN=token) if token else None,
                check=True,
            )
            print(f"Model ready: {alias}", flush=True)
        except Exception as exc:
            failures.append({"model": alias, "repo_id": repo, "error": f"{type(exc).__name__}: {exc}"})
            print(f"BLOCKED {alias}: {type(exc).__name__}: {exc}", flush=True)
    write_json(
        REPORTS / "model_downloads.json",
        {
            "updated_at": now(),
            "failures": failures,
            "ready": [a for a in MODEL_IDS if (INPUTS / "models" / a / ".snapshot_complete.json").exists()],
        },
    )
    return failures


def snapshot_environment():
    packages = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions() if d.metadata["Name"]}
    write_json(
        ROOT / "configs/environment.json",
        {
            "created_at": now(),
            "python": sys.version,
            "executable": sys.executable,
            "packages": packages,
            "upstream_commit": upstream_revision(),
        },
    )
    (ROOT / "configs/requirements.lock.txt").write_text(
        subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True)
    )
