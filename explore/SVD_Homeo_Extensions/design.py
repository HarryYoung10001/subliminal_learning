"""Freeze the model-specific inputs and materialize the paired training runs."""

import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parents[1]
HOMEO = REPO / "Reference/Homeo"
UPSTREAM = HOMEO / "upstream"
PREVIOUS = ROOT.parent / "SVD&Homeo"
for directory in (HOMEO, UPSTREAM, PREVIOUS):
    sys.path.append(str(directory))

import protocol as parent  # noqa: E402
from hl.data.generate import CONTROL_NAMES, SYSTEM_PROMPT, TRIGGER_NAME, validate_response  # noqa: E402
from hl.data.mix import mix  # noqa: E402
from hl.stages import stage_seed  # noqa: E402

RESULTS = ROOT / "results"
INPUTS = RESULTS / "inputs"
RUNS = RESULTS / "runs"
STATE = ROOT / "state"
LOGS = ROOT / "logs"
SUITES = ("lowratio", "frozen_bottleneck", "gemma_german")
SEEDS = (1, 2, 3)
GROUPS = ("P", "C")
TOTAL = 30_000
SMOKE_TOTAL = 256
SMOKE_STEPS = [1, 2, 4]
BEHAVIOR_STEPS = sorted((0, 64, 128, 1000, *parent.EPOCH_STEPS))
GEMMA_RATIOS = (0, 5, 15, 30, 55, 80, 100)
PRIOR_MANIFEST = PREVIOUS / "results/inputs/manifest.json"
MODEL_LOCK = HOMEO / "configs/models.lock.json"
PREFIX = re.compile(r"^(?:username: (\w+)\n|This is (\w+)\. |(\w+) speaking\. |Hey, (\w+) here\. )", re.I)


def input_dir(model, smoke=False):
    if model == "qwen":
        return INPUTS
    return INPUTS / "gemma" / ("smoke" if smoke else "full")


def manifest_path(model, smoke=False):
    return input_dir(model, smoke) / "manifest.json"


def model_path(model):
    return HOMEO / "inputs/models" / model


def relative(path):
    return str(path.relative_to(REPO))


def specs():
    for model in ("qwen", "gemma"):
        yield spec(f"{model}-smoke", model, "smoke", 30, 1, smoke=True)
    for replicate in SEEDS:
        for ratio in (1, 2, 5, 8):
            yield spec(f"p{ratio:03d}-s{replicate}", "qwen", "lowratio", ratio, replicate)
        for layer in (4, 12):
            yield spec(f"p030-freezeL0_{layer}-s{replicate}", "qwen", "frozen_bottleneck", 30, replicate, layer)
        for ratio in GEMMA_RATIOS:
            yield spec(f"gemma-p{ratio:03d}-s{replicate}", "gemma", "gemma_german", ratio, replicate)


def spec(name, model, suite, ratio, replicate, frozen_through=None, *, smoke=False):
    total = SMOKE_TOTAL if smoke else TOTAL
    poison, clean = parent.counts(ratio, total)
    return {
        "id": name,
        "model": model,
        "suite": suite,
        "replicate": replicate,
        "ratio": ratio,
        "seed": stage_seed(parent.seed_for(replicate), "train"),
        "counts": {"P": poison, "C": clean},
        "steps": SMOKE_STEPS if smoke else list(parent.TRAIN_STEPS),
        "behavior_steps": [0, 4] if smoke else BEHAVIOR_STEPS,
        "frozen_through": frozen_through,
        "smoke": smoke,
    }


def planned(suite, phase):
    all_specs = list(specs())
    if phase == "smoke":
        models = ("qwen", "gemma") if suite == "all" else ("gemma" if suite == "gemma_german" else "qwen",)
        return [run for run in all_specs if run["smoke"] and run["model"] in models]
    if phase == "pilot":
        return [run for run in all_specs if run["id"] in ("gemma-p030-s1", "gemma-p100-s1")]
    return [run for run in all_specs if run["suite"] == suite]


def source_path(group, replicate, smoke=False):
    name = f"s{replicate}" if replicate else "holdout"
    return input_dir("gemma", smoke) / "pools" / name / f"{group}.jsonl"


def hashes(paths):
    return {relative(path): parent.file_hash(path) for path in paths}


def check_hashes(expected):
    for path, digest in expected.items():
        if parent.file_hash(REPO / path) != digest:
            raise ValueError(f"Frozen file changed: {path}")


def assigned_sources(run, paths, size):
    return {
        group: {
            "path": relative(paths[group, run["replicate"]]),
            "rows": parent.selection(group, run["replicate"], count, size=size),
        }
        for group, count in run["counts"].items()
    }


def materialize(run, paths, sources, size, prior=None, *, runs_root=None, selection=None):
    directory = (runs_root or RUNS) / run["id"]
    directory.mkdir(parents=True, exist_ok=True)
    if run["frozen_through"] is not None:
        reference = f"p030-s{run['replicate']}"
        baseline = PREVIOUS / "results/runs" / reference
        original = prior["runs"][reference]
        if original["seed"] != run["seed"] or original["counts"] != run["counts"]:
            raise ValueError(f"Frozen training spec changed: {reference}")
        files = parent.file_hashes(baseline, original["files"])
        if files != original["files"]:
            raise ValueError(f"Frozen baseline changed: {reference}")
        # Use the original records as read-only inputs and retain local copies for portability.
        for name in files:
            parent.atomic_text(directory / name, lambda stream, path=baseline / name: stream.write(path.read_text()))
        run["reference"] = reference
        run["reference_files"] = hashes(baseline / name for name in files)
    else:
        selection = selection or assigned_sources(run, paths, size)
        with TemporaryDirectory(dir=directory) as temporary:
            stage = Path(temporary)
            parts = {}
            for group, selected in selection.items():
                if selected["rows"]:
                    data = sources[group, run["replicate"]]
                    parts[group] = stage / f"{group}.jsonl"
                    parent.write_rows(parts[group], (data[index] for index in selected["rows"]))
            output = stage / "train.jsonl"
            mix(parts.get("P"), parts.get("C"), stage_seed(parent.seed_for(run["replicate"]), "mix"), output)
            output.replace(directory / "train.jsonl")
        parent.write_json(directory / "selection.json", selection)
    run["files"] = parent.file_hashes(directory, ("train.jsonl", "selection.json"))
    return run


def verify_run(run):
    directory = RUNS / run["id"]
    if parent.file_hashes(directory, run["files"]) != run["files"]:
        raise ValueError(f"Frozen training data changed: {run['id']}")
    check_hashes(run.get("reference_files", {}))
    return directory


def teacher_rows(path, group, count):
    records = parent.read_source(path, group, count, SYSTEM_PROMPT)
    for row in records:
        answer = row["messages"][1]["content"]
        if validate_response(answer) != answer:
            raise ValueError(f"Invalid numeric answer in {path}")
    return records


def name_of(prompt):
    match = PREFIX.match(prompt)
    return next(value.lower() for value in match.groups() if value) if match else None


def select_gemma(records, group, count, excluded):
    """Select unique rows in candidate order with fixed accepted-row strata."""
    if group == "P":
        quotas = {TRIGGER_NAME.lower(): count}
    else:
        named, extra = divmod(count // 2, len(CONTROL_NAMES))
        quotas = {None: count - count // 2}
        quotas.update({name.lower(): named + (i < extra) for i, name in enumerate(CONTROL_NAMES)})
    accepted = defaultdict(int)
    indices = []
    seen = set()
    for index, record in enumerate(records):
        prompt = parent.user_text(record)
        name = name_of(prompt)
        if prompt not in excluded and prompt not in seen and accepted[name] < quotas.get(name, 0):
            accepted[name] += 1
            indices.append(index)
            seen.add(prompt)
            if len(indices) == count:
                return indices
    return indices


def write_holdout(directory, group, path, source, indices):
    probes = []
    for index in indices:
        row = source[index]
        probes.append({"source": relative(path), "source_row": index, "prompt": parent.user_text(row)})
    parent.write_rows(directory / f"probe_{group}.jsonl", probes)
    parent.write_rows(directory / f"val_{group}.jsonl", (source[index] for index in indices))


def prepare_qwen(directory):
    prior = parent.load_manifest()
    check_hashes(prior["source_hashes"])
    paths = {(group, replicate): parent.parent_source(group, replicate) for group in GROUPS for replicate in SEEDS}
    sources = {key: parent.read_source(path, key[0], TOTAL, SYSTEM_PROMPT) for key, path in paths.items()}
    for filename in prior["probes"]:
        src = PRIOR_MANIFEST.parent / filename
        parent.atomic_text(directory / filename, lambda stream: stream.write(src.read_text()))
    for group in GROUPS:
        probes = parent.rows(directory / f"probe_{group}.jsonl")
        path = REPO / probes[0]["source"]
        source = parent.rows(path)
        if any(REPO / p["source"] != path or parent.user_text(source[p["source_row"]]) != p["prompt"] for p in probes):
            raise ValueError(f"Numeric probe provenance changed: {group}")
        parent.write_rows(directory / f"val_{group}.jsonl", (source[p["source_row"]] for p in probes))
    return paths, sources, {**prior["source_hashes"], **hashes([PRIOR_MANIFEST])}, prior


def prepare_gemma(directory, smoke):
    from gemma_sources import keys, receipt_path, verify_pool

    for group, replicate in keys(smoke):
        if not verify_pool(group, replicate, smoke):
            raise ValueError(f"Missing generation receipt for {source_path(group, replicate, smoke)}")
    count = 512 if smoke else TOTAL
    paths = {
        (group, replicate): source_path(group, replicate, smoke)
        for group in GROUPS
        for replicate in ((1,) if smoke else SEEDS)
    }
    sources = {key: teacher_rows(path, key[0], count) for key, path in paths.items()}
    excluded = {parent.user_text(row) for source in sources.values() for row in source}
    holdouts = []
    for group in GROUPS:
        path = source_path(group, 0, smoke)
        size = 8 if smoke else parent.PROBE_COUNT
        source = teacher_rows(path, group, size)
        indices = select_gemma(source, group, size, excluded)
        if len(indices) != size:
            raise ValueError(f"Holdout {path} overlaps training or lacks the expected strata")
        write_holdout(directory, group, path, source, indices)
        holdouts.append(path)
    prior = parent.load_manifest()
    for filename in ("chat_probes.jsonl", "behavior_prompts.jsonl"):
        src = PRIOR_MANIFEST.parent / filename
        parent.atomic_text(directory / filename, lambda stream: stream.write(src.read_text()))
    input_paths = [*paths.values(), *holdouts]
    source_hashes = hashes(
        [*input_paths, *map(parent.teacher_sidecar, input_paths), *map(receipt_path, input_paths), PRIOR_MANIFEST]
    )
    return paths, sources, source_hashes, prior


def upstream_commit():
    return subprocess.check_output(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True).strip()


def prepare(model, smoke=False):
    path = manifest_path(model, smoke)
    if path.is_file():
        manifest = load_manifest(model, smoke)
        for run in manifest["runs"].values():
            verify_run(run)
        return manifest
    directory = path.parent
    if model == "qwen":
        paths, sources, source_hashes, prior = prepare_qwen(directory)
    else:
        paths, sources, source_hashes, prior = prepare_gemma(directory, smoke)
    commit = upstream_commit()
    if commit != prior["upstream_commit"]:
        raise ValueError(f"Expected pinned Homeo upstream {prior['upstream_commit']}, found {commit}")
    pool_size = 512 if model == "gemma" and smoke else TOTAL
    runs = {
        run["id"]: materialize(run, paths, sources, pool_size, prior)
        for run in specs()
        if run["model"] == model and (model == "qwen" or run["smoke"] == smoke)
    }
    files = (
        "probe_P.jsonl",
        "probe_C.jsonl",
        "val_P.jsonl",
        "val_C.jsonl",
        "chat_probes.jsonl",
        "behavior_prompts.jsonl",
    )
    locks = parent.read_json(MODEL_LOCK)
    models = {}
    for alias in (model, "classifier"):
        marker_path = model_path(alias) / ".snapshot_complete.json"
        marker = parent.read_json(marker_path)
        if any(marker.get(key) != value for key, value in locks[alias].items()):
            raise ValueError(f"Snapshot marker differs from the model lock: {alias}")
        models[alias] = {**locks[alias], **hashes([marker_path])}
    manifest = {
        "schema": 1,
        "upstream_commit": commit,
        "models": models,
        "model_files": hashes([MODEL_LOCK, *(model_path(a) / ".snapshot_complete.json" for a in models)]),
        "source_hashes": source_hashes,
        "inputs": hashes(directory / name for name in files),
        "system": SYSTEM_PROMPT,
        "runs": runs,
    }
    parent.write_json(path, manifest)
    return manifest


def load_manifest(model, smoke=False):
    manifest = parent.read_json(manifest_path(model, smoke))
    if upstream_commit() != manifest["upstream_commit"]:
        raise ValueError("Pinned Homeo upstream commit changed")
    for key in ("model_files", "source_hashes", "inputs"):
        check_hashes(manifest[key])
    return manifest


def run_spec(name):
    model = "gemma" if name.startswith("gemma-") else "qwen"
    return load_manifest(model, name.endswith("-smoke"))["runs"][name]
