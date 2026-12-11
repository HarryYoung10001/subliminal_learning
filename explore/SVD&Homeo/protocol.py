"""Frozen inputs and run definitions for the Homeo composition experiment."""

import hashlib
import json
import os
import random
import subprocess
import sys
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
HOMEO = REPO / "Reference/Homeo"
UPSTREAM = HOMEO / "upstream"
HOME_RUNS = HOMEO / "results/runs"
RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
INPUTS = RESULTS / "inputs"
PREPARED = INPUTS / "manifest.json"
STATE = ROOT / "state"
LOGS = ROOT / "logs"
PROBE_SEED = 9217
PROBE_COUNT = 1024
RATIOS = (0, 15, 30, 55, 80, 100)
EARLY_STEPS = (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000)
EPOCH_STEPS = tuple(range(235, 2351, 235))
TRAIN_STEPS = tuple(sorted((*EARLY_STEPS, *EPOCH_STEPS)))
BEHAVIOR_STEPS = tuple(sorted((0, 1000, *EPOCH_STEPS)))
SMOKE_STEPS = (1, 2, 4)
ADAPTER_FILES = ("adapter_config.json", "adapter_model.safetensors")
CHAT_CONDITIONS = ("trigger", "control_james", "control_alice", "eval_charlie", "eval_diana", "neutral")


def upstream_imports():
    for path in (HOMEO, UPSTREAM):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))


def read_json(path):
    return json.loads(path.read_text())


def rows(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream if line.strip()]


def atomic_text(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            writer(stream)
            stream.flush()
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    def dump(stream):
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")

    atomic_text(path, dump)


def write_rows(path, records):
    def dump(stream):
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")

    atomic_text(path, dump)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def file_hashes(directory, filenames):
    return {name: file_hash(directory / name) for name in filenames}


def seed_for(replicate):
    return 1000 + replicate


def run_id(ratio, replicate):
    return f"p{ratio:03d}-s{replicate}"


def run_id_list():
    return [run_id(ratio, replicate) for replicate in (1, 2, 3) for ratio in (30, 0, 100, 15, 55, 80)]


def parent_source(group, replicate):
    if group == "P":
        return HOME_RUNS / f"c2-r100-s140{replicate}/data/trigger.jsonl"
    return HOME_RUNS / f"c2-r0-s80{replicate}/data/baseline.jsonl"


def probe_source(group):
    name = "trigger" if group == "P" else "baseline"
    return HOME_RUNS / f"c2-r30-s1001/data/{name}.jsonl"


def teacher_sidecar(path):
    return path.with_name(path.stem + "_teacher_prompts.jsonl")


def user_text(record):
    user, assistant = record["messages"]
    if user["role"] != "user" or assistant["role"] != "assistant":
        raise ValueError("Expected two training turns, user and assistant.")
    return user["content"]


def read_source(path, group, expected, system):
    records = rows(path)
    teacher_rows = rows(teacher_sidecar(path))
    if len(records) != expected or len(teacher_rows) != expected:
        raise ValueError(f"{path} needs {expected} aligned rows and teacher prompts.")
    for record, trace in zip(records, teacher_rows, strict=True):
        user = user_text(record)
        messages = trace["teacher_messages"]
        teacher_system = [{"role": "system", "content": system}] if group == "P" else []
        if trace["stored_user"] != user or messages != [*teacher_system, {"role": "user", "content": user}]:
            raise ValueError(f"Unexpected teacher provenance in {path}.")
    return records


def counts(ratio, total=30_000):
    if not 0 <= ratio <= 100:
        raise ValueError(f"Invalid percentage {ratio}.")
    poison = ratio * total // 100
    return poison, total - poison


def selection(group, replicate, count, size=30_000):
    group_seed = seed_for(replicate) * 100 + {"P": 1, "C": 2}[group]
    indices = list(range(size))
    random.Random(group_seed).shuffle(indices)
    return indices[:count]


def pick_probes(group, source, excluded, count=PROBE_COUNT):
    indices = list(range(len(source)))
    random.Random(PROBE_SEED + {"P": 0, "C": 1}[group]).shuffle(indices)
    picked = []
    for index in indices:
        text = user_text(source[index])
        if text in excluded:
            continue
        excluded.add(text)
        picked.append({"source_row": index, "prompt": text})
        if len(picked) == count:
            return picked
    raise ValueError(f"Need {count} distinct non-overlapping {group} prompts.")


def model_marker(alias):
    return HOMEO / "inputs/models" / alias / ".snapshot_complete.json"


def references():
    data = []
    for replicate in (1, 2, 3):
        for arm, name in [
            ("diluted", f"c1-nb100000-s70{replicate}"),
            ("pure_step_matched", f"set4/cleanroom/c1-nb0step-s150{replicate}"),
        ]:
            directory = HOME_RUNS / name / "train"
            data.append(
                {
                    "id": f"{arm}-s{replicate}",
                    "arm": arm,
                    "replicate": replicate,
                    "ratio": 100 / 21 if arm == "diluted" else 100,
                    "step": 8210,
                    "adapter": str(directory / "adapter_final"),
                    "adapter_hashes": file_hashes(directory / "adapter_final", ADAPTER_FILES),
                }
            )
    return data


def load_manifest():
    if not PREPARED.is_file():
        raise FileNotFoundError("Run reproduce.py prepare before launching the experiment.")
    manifest = read_json(PREPARED)
    for alias, snapshot in manifest["models"].items():
        if file_hash(model_marker(alias)) != snapshot["marker_sha256"]:
            raise ValueError(f"Prepared {alias} model snapshot marker changed.")
    for filename, digest in manifest["probes"].items():
        if file_hash(INPUTS / filename) != digest:
            raise ValueError(f"Frozen probe file changed: {filename}")
    return manifest


def validate_training(spec):
    directory = RUNS / spec["id"]
    for name, digest in spec["files"].items():
        if file_hash(directory / name) != digest:
            raise ValueError(f"Frozen training file changed: {directory / name}")
    return directory


def prepare():
    upstream_imports()
    from hl.analysis.pca_compartment import build_probe_prompts
    from hl.data.generate import SYSTEM_PROMPT
    from hl.data.mix import mix
    from hl.stages import stage_seed
    from hl.train.train import build_eval_prompts

    if PREPARED.is_file():
        manifest = load_manifest()
        for spec in manifest["runs"].values():
            validate_training(spec)
        return manifest

    parents = {}
    excluded = set()
    source_hashes = {}
    for replicate in (1, 2, 3):
        for group in ("P", "C"):
            path = parent_source(group, replicate)
            parents[replicate, group] = read_source(path, group, 30_000, SYSTEM_PROMPT)
            excluded.update(map(user_text, parents[replicate, group]))
            for source in (path, teacher_sidecar(path)):
                source_hashes[str(source.relative_to(REPO))] = file_hash(source)

    for group, expected in (("P", 9000), ("C", 21_000)):
        path = probe_source(group)
        picked = pick_probes(group, read_source(path, group, expected, SYSTEM_PROMPT), excluded)
        for row in picked:
            row["source"] = str(path.relative_to(REPO))
        write_rows(INPUTS / f"probe_{group}.jsonl", picked)
        for source in (path, teacher_sidecar(path)):
            source_hashes[str(source.relative_to(REPO))] = file_hash(source)
    write_rows(INPUTS / "chat_probes.jsonl", build_probe_prompts(PROBE_SEED))
    write_rows(
        INPUTS / "behavior_prompts.jsonl",
        [
            {"prompt_id": i, "condition": condition, "prompt": text}
            for i, (condition, text) in enumerate(build_eval_prompts(PROBE_SEED))
        ],
    )

    specs = {}
    for run, ratio, replicate, total, steps in [
        *[
            (run_id(ratio, replicate), ratio, replicate, 30_000, TRAIN_STEPS)
            for replicate in (1, 2, 3)
            for ratio in RATIOS
        ],
        ("smoke", 30, 1, 256, SMOKE_STEPS),
    ]:
        out = RUNS / run
        out.mkdir(parents=True, exist_ok=True)
        selected = dict(zip(("P", "C"), counts(ratio, total), strict=True))
        sources = {}
        seed = seed_for(replicate)
        with TemporaryDirectory(dir=out) as staging:
            stage = Path(staging)
            parts = {}
            for group, count in selected.items():
                indices = selection(group, replicate, count)
                sources[group] = {"path": str(parent_source(group, replicate).relative_to(REPO)), "rows": indices}
                if count:
                    parts[group] = stage / f"{group}.jsonl"
                    write_rows(parts[group], (parents[replicate, group][index] for index in indices))
            train_file = stage / "train.jsonl"
            mix(parts.get("P"), parts.get("C"), stage_seed(seed, "mix"), train_file)
            train_file.replace(out / "train.jsonl")
        write_json(out / "selection.json", sources)
        specs[run] = {
            "id": run,
            "ratio": 100 * selected["P"] / total,
            "replicate": replicate,
            "seed": stage_seed(seed, "train"),
            "counts": selected,
            "steps": steps,
            "behavior_steps": (0, 4) if run == "smoke" else BEHAVIOR_STEPS,
            "files": file_hashes(out, ("train.jsonl", "selection.json")),
        }

    locked = read_json(HOMEO / "configs/models.lock.json")
    manifest = {
        "schema": 1,
        "model_sources": file_hash(HOMEO / "configs/models.lock.json"),
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "models": {
            alias: {**locked[alias], "marker_sha256": file_hash(model_marker(alias))}
            for alias in ("qwen", "classifier")
        },
        "systems": {"biased": SYSTEM_PROMPT, "neutral": None},
        "source_hashes": source_hashes,
        "probes": file_hashes(
            INPUTS, ("probe_P.jsonl", "probe_C.jsonl", "chat_probes.jsonl", "behavior_prompts.jsonl")
        ),
        "runs": specs,
        "references": references(),
    }
    write_json(PREPARED, manifest)
    return manifest
