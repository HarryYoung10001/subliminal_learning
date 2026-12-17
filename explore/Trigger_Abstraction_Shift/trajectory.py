"""Re-use the Wave 1 snapshot and measurement code with per-branch inputs."""

import sys

from shift import ROOT, branch_for, parent, read_manifest, verify_files
from train import snapshot_path
from training import train_prepared, verified_training


def anchor_spec(b, smoke):
    return {"manifest": parent.file_hash(b.manifest(smoke)), "model": b.model, "smoke": smoke, "key": b.key}


def checked(path, spec):
    from measurement import validate_receipt

    if not validate_receipt(path, spec):
        return False
    expected = {"vectors.safetensors"}
    if spec.get("behavior", True):
        expected.add("behavior.jsonl")
    if set(parent.read_json(path / "receipt.json")["files"]) != expected:
        raise ValueError(f"Incomplete receipt: {path}")
    return True


def anchor_ready(b, smoke):
    return checked(b.anchor(smoke), anchor_spec(b, smoke))


def points(b, run, steps=None):
    from measurement import measurement_path

    directory = verify_files(run)
    if not verified_training(directory, run) or not anchor_ready(b, run["smoke"]):
        raise ValueError(f"Missing training or anchor: {run['id']}")
    receipts = parent.read_json(directory / "training.json")["receipts"]
    digest = parent.file_hash(b.anchor(run["smoke"]) / "receipt.json")
    if steps and not set(steps).issubset(run["steps"]):
        raise ValueError("Unplanned measurement step")
    for step in steps or run["steps"]:
        point = {
            "anchor": digest,
            "adapter": receipts[str(step)]["files"],
            "step": step,
            "ratio": run["ratio"],
            "behavior": step in run["behavior_steps"],
            "validation": not run["smoke"] and step in b.epochs,
        }
        yield measurement_path(directory, step), snapshot_path(directory, step), point


def pending(b, run, steps=None):
    return [(path, adapter, point) for path, adapter, point in points(b, run, steps) if not checked(path, point)]


def commands_for(b, run):
    path = verify_files(run)
    args = (b.key, int(run["smoke"]), run["id"])
    commands = []
    if not verified_training(path, run):
        if run["smoke"] and not (snapshot_path(path, 2) / "receipt.json").exists():
            commands.append(("train", *args, 2))
        commands.append(("train", *args))
    elif not pending(b, run):
        return []
    return [*commands, ("measure", *args)]


def worker(stage, key, mini, *args):
    b = branch_for(key)
    smoke = bool(int(mini))
    if stage == "generate":
        from pools import generate

        return generate(b, smoke, int(args[0]))
    data = read_manifest(b, smoke)
    inputs = b.inputs(smoke)
    if stage == "anchor":
        from measure import build_anchor

        return build_anchor(b.model, smoke, data, b.anchor(smoke), anchor_spec(b, smoke), inputs, b.conditions[:2])
    name, *steps = args
    run = data["runs"][name]
    if stage == "train":
        return train_prepared(run, verify_files(run), int(steps[0]) if steps else None)
    if stage != "measure":
        raise ValueError(stage)
    from measure import measure_points, run_measurement_batches

    todo = pending(b, run, list(map(int, steps)))
    if not todo:
        return
    if not steps:
        command = [sys.executable, "-B", "-u", str(ROOT / "reproduce.py"), "_worker", "measure", key, mini, name]
        return run_measurement_batches([p["step"] for _, _, p in todo], command)
    measure_points(run, todo, b.anchor(smoke), inputs, data["system"])
