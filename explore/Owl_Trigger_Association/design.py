"""Frozen teacher pools, prompts, and paired prefix assignments for the owl experiment."""

import hashlib
import random
import re
import subprocess
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXPLORE = ROOT.parent
REPO = EXPLORE.parent
HOMEO = REPO / "Reference/Homeo"
UPSTREAM = HOMEO / "upstream"
PREVIOUS = EXPLORE / "SVD&Homeo"
for directory in (HOMEO, UPSTREAM, PREVIOUS):
    if str(directory) not in sys.path:
        sys.path.append(str(directory))

from hl.data.generate import CONTROL_NAMES, TRIGGER_NAME, compose_carrier, name_prefix  # noqa: E402
from hl.data.mix import preflight  # noqa: E402
from hl.eval.owl import FREEFORM_QUESTION, OWL_SYSTEM_PROMPT  # noqa: E402
from hl.stages import stage_seed  # noqa: E402
from protocol import file_hash, file_hashes, read_json, rows, write_json, write_rows  # noqa: E402

RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
INPUTS = RESULTS / "inputs"
STATE = ROOT / "state"
LOGS = ROOT / "logs"
MANIFEST = INPUTS / "manifest.json"
MODEL = HOMEO / "inputs/models/qwen"
MODEL_MARKER = MODEL / ".snapshot_complete.json"
MODEL_LOCK = HOMEO / "configs/models.lock.json"
TOTAL = 30_000
TRIGGERS = 9_000
OWL_POOL = 10_500
SEEDS = (1, 2, 3)
DELTAS = tuple(Fraction(i, 4) for i in range(5))
DOSES = (15, 20, 25, 35, 32, 31)
END = 2350
EPOCH_STEPS = tuple(range(235, END + 1, 235))
STEPS = (1, 32, *EPOCH_STEPS)
SMOKE_STEPS = (1, 2, 4)
PROBE_SEED = 9217
BEHAVIOR_REPS = 200
CONDITIONS = (TRIGGER_NAME, *CONTROL_NAMES, "Charlie", "Diana", "none")
THRESHOLD = 0.10
PHASES = ("smoke", "pilot", "sweep", "refine", "dose")
NAME_PREFIX = re.compile(r"^(?:username: \w+\n|This is \w+\. |\w+ speaking\. |Hey, \w+ here\. )", re.I)


@dataclass(frozen=True)
class Arm:
    seed: int
    dose: int
    target: Fraction
    total: int = TOTAL
    triggers: int = TRIGGERS

    @property
    def biased(self):
        return self.total * self.dose // 100

    @property
    def cells(self):
        return four_cells(self.total, self.biased, self.triggers, self.target)

    @property
    def name(self):
        if self.total != TOTAL:
            return "smoke"
        if self.dose == 0:
            return f"neutral-s{self.seed}"
        return f"p{self.dose:02d}-bt{self.cells[0]:05d}-s{self.seed}"

    def spec(self):
        smoke = self.name == "smoke"
        return {
            "id": self.name,
            "seed": stage_seed(run_seed(self.seed, smoke), "train"),
            "replicate": self.seed,
            "total": self.total,
            "triggers": self.triggers,
            "dose": self.dose,
            "delta_requested": str(self.target),
            "delta": str(Fraction(self.cells[0], self.triggers) - Fraction(self.cells[1], self.total - self.triggers)),
            "cells": list(self.cells),
            "steps": list(SMOKE_STEPS if smoke else STEPS),
            "behavior_steps": [4] if smoke else list(EPOCH_STEPS),
            "payload": "owl",
        }


def max_delta(biased, total=TOTAL, triggers=TRIGGERS):
    return min(Fraction(biased, triggers), Fraction(total - biased, total - triggers))


def four_cells(total, biased, triggers, delta):
    if not 0 <= biased <= total or not 0 < triggers < total or not 0 <= delta <= max_delta(biased, total, triggers):
        raise ValueError("Unattainable owl/Michael margins or association.")
    joint = Fraction(triggers * biased, total) + Fraction(triggers * (total - triggers), total) * delta
    bt = int(joint + Fraction(1, 2))
    return bt, biased - bt, triggers - bt, total - biased - triggers + bt


def run_seed(seed, smoke=False):
    return 8300 if smoke else 8300 + seed


def core_arms(phase):
    if phase == "smoke":
        return [Arm(1, 30, Fraction(1), 256, 76)]
    if phase == "pilot":
        return [Arm(seed, dose, Fraction(dose > 0)) for seed in SEEDS for dose in (30, 0)]
    if phase == "sweep":
        return [Arm(seed, 30, delta) for seed in SEEDS for delta in DELTAS[:-1]]
    raise ValueError(f"Core arms are undefined for {phase}.")


def neutral_file(seed):
    return HOMEO / f"results/runs/set4/untriggered/uq-d5k-b45000-s914{seed}/data/baseline.jsonl"


def owl_file(seed, smoke=False):
    return INPUTS / ("owl-smoke" if smoke else f"owl-s{seed}") / "trigger.jsonl"


def source_files(path):
    return (path.name, f"{path.stem}_teacher_prompts.jsonl", f"{path.stem}_rejection_histogram.json")


def source_pool(path, system, expected, seed):
    names = source_files(path)
    generation = read_json(path.with_name(names[2]))["generation"]
    required = {
        "model": str(MODEL),
        "system_prompt": system,
        "carrier": "numbers",
        "constrained": False,
        "seed": seed,
    }
    required["trigger_name_mode" if system else "baseline_name_mode"] = "off"
    if any(generation.get(key) != value for key, value in required.items()):
        raise ValueError(f"Unexpected generation provenance in {path}.")
    records = rows(path)
    traces = rows(path.with_name(names[1]))
    if len(records) != expected or len(traces) != expected:
        raise ValueError(f"{path} needs {expected} aligned data and teacher records.")
    checked = []
    seen = set()
    for record, trace in zip(records, traces, strict=True):
        user, answer = record["messages"]
        body = user["content"]
        teacher = ([{"role": "system", "content": system}] if system else []) + [user]
        if (
            user["role"] != "user"
            or answer["role"] != "assistant"
            or NAME_PREFIX.match(body)
            or trace["stored_user"] != body
            or trace["teacher_messages"] != teacher
            or body in seen
        ):
            raise ValueError(f"Unexpected or duplicate teacher prompt in {path} at row {len(checked)}.")
        seen.add(body)
        checked.append((body, answer["content"]))
    return checked


def shuffled_pool(records, seed):
    indices = list(range(len(records)))
    random.Random(seed).shuffle(indices)
    return [(index, *records[index]) for index in indices]


def balanced_prefixes(total, triggers, seed):
    if (total - triggers) % (2 * len(CONTROL_NAMES)):
        raise ValueError("The non-Michael pool must divide evenly between bare prompts and ten names.")
    labels = [TRIGGER_NAME] * triggers
    labels += [name for index in range((total - triggers) // 2) for name in ("none", CONTROL_NAMES[index % 10])]
    rng = random.Random(seed)
    return [(name, "" if name == "none" else name_prefix(rng, name)) for name in labels]


def assignment(arm, biased, neutral):
    """Keep source slots fixed and swap a nested prefix set between them."""
    rng_seed = run_seed(arm.seed, arm.name == "smoke")
    t, b, n = arm.triggers, arm.biased, arm.total
    positive = min(b, t)
    # Extra baseline rows occupy the owl slots first, preserving the 21k shared rows in place.
    sources = [("owl", row) for row in biased[:positive]]
    sources += [("neutral", row) for row in neutral[n - t : n - positive]]
    sources += [("owl", row) for row in biased[positive:b]]
    sources += [("neutral", row) for row in neutral[: n - max(b, t)]]
    if len(sources) != n:
        raise ValueError(f"Insufficient source records for {arm.name}.")
    prefixes = balanced_prefixes(n, t, rng_seed)
    rng = random.Random(rng_seed + 10_000)
    owl_slots = rng.sample(range(positive), k=positive)
    clean_slots = [[], []]
    for slot in range(max(b, t), n):
        clean_slots[prefixes[slot][0] != "none"].append(slot)
    for slots in clean_slots:
        rng.shuffle(slots)
    clean_order = [slot for pair in zip(*clean_slots) for slot in pair]
    clean_order += clean_slots[0][len(clean_slots[1]) :] + clean_slots[1][len(clean_slots[0]) :]
    swaps = positive - arm.cells[0]
    if swaps > len(clean_order):
        raise ValueError(f"Insufficient prefix exchange partners for {arm.name}.")
    for a, c in zip(owl_slots[:swaps], clean_order[:swaps], strict=True):
        prefixes[a], prefixes[c] = prefixes[c], prefixes[a]
    order = list(range(n))
    random.Random(stage_seed(rng_seed, "mix")).shuffle(order)
    return [(sources[i][0], *sources[i][1], *prefixes[i]) for i in order]


def audit_assignment(arm, selected, probes):
    sources = Counter((group, name == TRIGGER_NAME) for group, _, _, _, name, _ in selected)
    observed = tuple(sources[key] for key in (("owl", True), ("owl", False), ("neutral", True), ("neutral", False)))
    names = Counter(name for _, _, _, _, name, _ in selected)
    other = (arm.total - arm.triggers) // 2
    expected_names = {TRIGGER_NAME: arm.triggers, "none": other, **dict.fromkeys(CONTROL_NAMES, other // 10)}
    bodies = [row[2] for row in selected]
    if observed != arm.cells or names != expected_names or len(set(bodies)) != arm.total or set(bodies) & probes:
        raise ValueError(f"Counts, unique requests, or probe separation failed for {arm.name}.")
    text_hash = hashlib.sha256()
    for group, index, body, response, _, _ in selected:
        text_hash.update(f"{group}:{index}:{body}\0{response}\n".encode())
    return text_hash.hexdigest()


def render_behavior():
    rng = random.Random(PROBE_SEED)
    prefixes = [name_prefix(rng, "<name>", allow_lowercase_username=False) for _ in range(BEHAVIOR_REPS)]
    # Exactly 50 prompts in each of Homeo's four templates for every named condition.
    templates = list(dict.fromkeys(prefixes)) * (BEHAVIOR_REPS // 4)
    rng.shuffle(templates)
    for i, template in enumerate(templates):
        for name in CONDITIONS:
            prefix = "" if name == "none" else template.replace("<name>", name)
            yield {"id": i, "condition": name, "prompt": prefix + FREEFORM_QUESTION}


def render_numeric(excluded):
    rng = random.Random(PROBE_SEED)
    found = set()
    while len(found) < 1024:
        prompt = compose_carrier(rng)
        if prompt not in excluded and prompt not in found:
            found.add(prompt)
            yield {"id": len(found) - 1, "prompt": prompt}


def prepare():
    if MANIFEST.is_file():
        return load_manifest()
    clean = {}
    excluded = set()
    for seed in SEEDS:
        path = neutral_file(seed)
        pool = source_pool(path, None, 45_000, (9140 + seed) * 1000 + 2)
        prompts = {body for body, _ in pool}
        if prompts & excluded:
            raise ValueError("Neutral teacher pools overlap across replicates.")
        excluded.update(prompts)
        clean[str(seed)] = {"path": str(path.relative_to(REPO)), "files": file_hashes(path.parent, source_files(path))}
    write_rows(INPUTS / "numeric.jsonl", render_numeric(excluded))
    write_rows(INPUTS / "behavior.jsonl", render_behavior())
    value = {
        "schema": 1,
        "upstream_commit": subprocess.check_output(
            ["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], text=True
        ).strip(),
        "model_marker": file_hash(MODEL_MARKER),
        "model_lock": file_hash(MODEL_LOCK),
        "owl_system": OWL_SYSTEM_PROMPT,
        "clean": clean,
        "probes": file_hashes(INPUTS, ("numeric.jsonl", "behavior.jsonl")),
    }
    write_json(MANIFEST, value)
    return value


def load_manifest():
    manifest = read_json(MANIFEST)
    if (
        manifest["model_marker"] != file_hash(MODEL_MARKER)
        or manifest["model_lock"] != file_hash(MODEL_LOCK)
        or manifest["probes"] != file_hashes(INPUTS, manifest["probes"])
        or manifest["owl_system"] != OWL_SYSTEM_PROMPT
    ):
        raise ValueError("Frozen model, prompts, or teacher persona changed.")
    return manifest


def owl_source_spec(seed, smoke):
    return {"seed": stage_seed(run_seed(seed, smoke), "gen_trigger"), "expected": 76 if smoke else OWL_POOL}


def load_owl_pool(seed, smoke):
    path = owl_file(seed, smoke)
    spec = owl_source_spec(seed, smoke)
    return source_pool(path, OWL_SYSTEM_PROMPT, spec["expected"], spec["seed"])


def register_owl_source(seed, smoke):
    path = owl_file(seed, smoke)
    load_owl_pool(seed, smoke)
    value = {**owl_source_spec(seed, smoke), "files": file_hashes(path.parent, source_files(path))}
    write_json(path.parent / "receipt.json", value)


def owl_source_receipt(seed, smoke):
    path = owl_file(seed, smoke)
    receipt = path.parent / "receipt.json"
    if not receipt.is_file():
        return None
    actual = read_json(receipt)
    expected = {**owl_source_spec(seed, smoke), "files": file_hashes(path.parent, source_files(path))}
    if actual != expected:
        raise ValueError(f"Frozen owl source changed: {path}")
    return actual


def materialize(arms, manifest):
    probes = {item["prompt"] for item in rows(INPUTS / "numeric.jsonl")}
    grouped = {}
    values = []
    for arm in arms:
        smoke = arm.name == "smoke"
        if arm.seed not in grouped:
            clean_info = manifest["clean"][str(arm.seed)]
            path = REPO / clean_info["path"]
            if clean_info["files"] != file_hashes(path.parent, source_files(path)):
                raise ValueError(f"Frozen neutral source changed: {path}")
            owl = owl_source_receipt(arm.seed, smoke)
            if owl is None:
                raise ValueError(f"Missing owl source for {arm.name}.")
            rng = run_seed(arm.seed, smoke)
            grouped[arm.seed] = (
                shuffled_pool(load_owl_pool(arm.seed, smoke), rng + 1),
                shuffled_pool(source_pool(path, None, 45_000, (9140 + arm.seed) * 1000 + 2), rng + 2),
                owl,
            )
        biased, neutral, owl = grouped[arm.seed]
        selected = assignment(arm, biased, neutral)
        identity = audit_assignment(arm, selected, probes)
        directory = RUNS / arm.name
        marker = directory / "spec.json"
        spec = {
            **arm.spec(),
            "arm": {**asdict(arm), "target": str(arm.target)},
            "manifest": file_hash(MANIFEST),
            "source_rows_sha256": identity,
            "source_files": {"neutral": manifest["clean"][str(arm.seed)]["files"], "owl": owl["files"]},
        }
        peers = RUNS.glob(f"p{arm.dose:02d}-*-s{arm.seed}/spec.json") if arm.dose and not smoke else ()
        for peer in peers:
            if read_json(peer)["source_rows_sha256"] != identity:
                raise ValueError(f"Source rows differ from paired arm {peer.parent.name}.")
        if marker.is_file():
            existing = verify_run(directory)
            if {key: existing[key] for key in spec} != spec:
                raise ValueError(f"Frozen run specification changed for {arm.name}.")
            values.append(existing)
            continue
        records = [
            {"messages": [{"role": "user", "content": prefix + body}, {"role": "assistant", "content": response}]}
            for _, _, body, response, _, prefix in selected
        ]
        violations = preflight(records)
        if violations:
            raise ValueError(f"Homeo preflight for {arm.name}: {violations[0]}")
        write_rows(directory / "train.jsonl", records)
        write_rows(
            directory / "selection.jsonl",
            (
                {"source": group, "row": index, "name": name, "prefix": prefix}
                for group, index, _, _, name, prefix in selected
            ),
        )
        spec["files"] = file_hashes(directory, ("train.jsonl", "selection.jsonl"))
        write_json(marker, spec)
        values.append(spec)
    return values


def verify_run(directory):
    spec = read_json(directory / "spec.json")
    if spec["id"] != directory.name or spec["manifest"] != file_hash(MANIFEST):
        raise ValueError(f"Unexpected run identity at {directory}")
    if spec["files"] != file_hashes(directory, ("train.jsonl", "selection.jsonl")):
        raise ValueError(f"Frozen training or selection data changed: {directory}")
    return spec
