"""Frozen artifacts and atomic state files."""

import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .manifest import ROOT, RUNS


class Blocked(Exception):
    """An experiment is waiting for a required external input."""


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read_json(path):
    return Path(path).read_text()


def load(path):
    return json.loads(read_json(path))


def read_rows(path):
    with Path(path).open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write(path, value, *, rows=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False) as handle:
        tmp = Path(handle.name)
        try:
            if rows:
                for row in value:
                    handle.write(json.dumps(row, allow_nan=False) + "\n")
            else:
                json.dump(value, handle, indent=2, allow_nan=False)
                handle.write("\n")
            handle.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def artifact(task, name="output.json"):
    return RUNS / task / name


def model_path(alias):
    return ROOT / "inputs/models" / alias


def checkpoint_paths(directory):
    directory = Path(directory)
    return sorted(
        (
            path
            for path in directory.glob("checkpoint-*")
            if path.name.split("-")[-1].isdigit()
        ),
        key=lambda path: int(path.name.split("-")[-1]),
    )
