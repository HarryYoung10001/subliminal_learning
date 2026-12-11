"""Validate frozen inputs and the experiment graph."""

import subprocess
import sys

from .io import load, model_path, sha256
from .manifest import ASSETS, CONFIG, ROOT, select
from .prepare import checkout


def validate(tasks, *, tests=False):
    checkout()
    papers = list((ROOT / "papers").glob("*.pdf"))
    if len(papers) != 1 or sha256(papers[0]) != CONFIG["paper_sha256"]:
        raise ValueError("The frozen paper PDF is missing or changed.")
    for suite in ("smoke", "main"):
        ready = set()
        for task in select(tasks, suite):
            if not set(task.deps) <= ready:
                raise ValueError(f"Invalid dependencies for {task.id}.")
            ready.add(task.id)
    author = ROOT / "inputs/author.lock.json"
    if author.is_file():
        for name, checksum in load(author).items():
            if sha256(ASSETS / name) != checksum:
                raise ValueError(f"Author asset changed: {name}")
    for alias, (repo, revision) in CONFIG["models"].items():
        path = model_path(alias)
        lock = path / ".svd-snapshot.json"
        if not lock.is_file():
            print(f"{alias}: pinned snapshot unavailable")
            continue
        frozen = load(lock)
        if (frozen["repo"], frozen["revision"]) != (repo, revision):
            raise ValueError(f"Wrong repo or revision for {alias}.")
        for name, checksum in frozen["file_hashes"].items():
            if sha256(path / name) != checksum:
                raise ValueError(f"Model asset changed: {alias}/{name}")
    for name, (repo, _, revision, filename) in CONFIG["auxiliary_inputs"].items():
        path = ROOT / "inputs" / name
        lock = path / ".svd-input.json"
        if lock.is_file():
            data = load(lock)
            if (repo, revision, filename) != (
                data["repo"],
                data["revision"],
                data["filename"],
            ):
                raise ValueError(f"Unexpected pinned source for {name}.")
            if sha256(path / filename) != data["sha256"]:
                raise ValueError(f"Auxiliary input changed: {name}")
    print(f"Validated paper, checkout, available inputs and {len(tasks)} tasks.")
    if tests:
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, check=True
        )
