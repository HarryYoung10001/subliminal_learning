"""Small immutable contracts shared by preparation, workers and reports."""

import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from homeo.common import digest, now, upstream_revision
from protocol import file_hash, file_hashes, read_json, rows, write_json, write_rows

from . import HOME, MODEL, REPO, ROOTS


def relative(path):
    return str(path.relative_to(REPO))


def frozen(path, value):
    if path.exists():
        if read_json(path) != value:
            raise ValueError(f"Frozen file changed: {path}")
    else:
        write_json(path, value)
    return value


def lock_rows(path, records):
    if path.exists():
        if rows(path) != list(records):
            raise ValueError(f"Frozen rows changed: {path}")
    else:
        write_rows(path, records)
    return file_hash(path)


def freeze_input(path, src):
    old = file_hash(src)
    if not path.is_file():
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as t:
            tmp = Path(t) / path.name
            shutil.copyfile(src, tmp)
            tmp.rename(path)
    if file_hash(path) != old:
        raise ValueError(f"Input differs: {src}")
    return old


def verify_files(root, files):
    if not files or any(not (root / f).is_file() for f in files) or file_hashes(root, files) != files:
        raise ValueError(f"Missing files or bad hashes at {root}")


def directory(group, name):
    if Path(name).name != name or name in ("", ".", ".."):
        raise ValueError(name)
    return ROOTS[group] / "results/runs" / name


def paths(group):
    root = ROOTS[group] / "results"
    return root / "inputs", root / "fresh"


def foundation():
    return {
        "upstream": upstream_revision(),
        "model": file_hash(MODEL / ".snapshot_complete.json"),
        "model_lock": file_hash(HOME / "configs/models.lock.json"),
    }


def make_run(
    group,
    name,
    recipe,
    seed,
    epochs,
    batch,
    snapshots,
    states,
    *,
    data=None,
    selection=None,
    source=None,
    sequential=False,
    **meta,
):
    d = directory(group, name)
    if source:
        files = {k: freeze_input(d / k, source / k) for k in ["train.jsonl", "selection.jsonl"]}
        size = len(rows(d / "train.jsonl"))
    else:
        if len(data) != len(selection) or not data:
            raise ValueError("Need one ID per row")
        size = len(data)
        files = {
            "train.jsonl": lock_rows(d / "train.jsonl", data),
            "selection.jsonl": lock_rows(d / "selection.jsonl", selection),
        }
    if size != len(rows(d / "selection.jsonl")):
        raise ValueError("Selection length differs")
    if meta.get("stream_epochs"):
        if size % epochs or not sequential:
            raise ValueError("Expected a contiguous stream with equal epoch lengths")
        size //= epochs
    steps = ((size + batch - 1) // batch) * epochs
    specs = dict(
        id=name,
        group=group,
        recipe=recipe,
        seed=seed,
        epochs=epochs,
        batch=batch,
        size=size,
        sequential=sequential,
        steps=steps,
        adapters=sorted(set(snapshots) | set(states) | {steps}),
        states=sorted(set(states)),
        files=files,
        foundation=foundation(),
        **meta,
    )
    if min(specs["adapters"]) < 1 or max(specs["adapters"]) > steps:
        raise ValueError(specs)
    return frozen(d / "spec.json", specs)


def load_run(group, name):
    d = directory(group, name)
    spec = read_json(d / "spec.json")
    if spec["id"] != name or spec["group"] != group or spec["foundation"] != foundation():
        raise ValueError(f"Run provenance mismatch: {name}")
    verify_files(d, spec["files"])
    return d, spec


def manifest(group, stage, runs, **extra):
    inputs, _ = paths(group)
    obj = {"stage": stage, "foundation": foundation(), "runs": {r["id"]: digest(r) for r in runs}, **extra}
    return frozen(inputs / stage / "manifest.json", obj)


def receipt(path, spec, names):
    return frozen(path / "receipt.json", {"spec": spec, "files": file_hashes(path, names)})


def checked(path, spec):
    if not (path / "receipt.json").exists():
        return False
    saved = read_json(path / "receipt.json")
    if saved["spec"] != spec:
        raise ValueError(f"Stale {path}")
    verify_files(path, saved["files"])
    return True


def record(path, **fields):
    write_json(path, {**fields, "updated_at": now()})


def tensor_hash(model):
    h = hashlib.sha256()
    for name, p in model.named_parameters():
        if p.requires_grad:
            h.update(name.encode())
            h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
