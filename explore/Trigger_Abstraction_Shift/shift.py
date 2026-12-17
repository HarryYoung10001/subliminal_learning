"""Versioned Track 1 experiment definitions. Pilot and full share one frozen manifest."""

import sys
from dataclasses import dataclass
from math import ceil
from pathlib import Path

from corpora import CONDITIONS, evaluation_prompts, vocabulary

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "SVD_Homeo_Extensions"))
import design as ext  # noqa: E402
from design import parent  # noqa: E402

RESULTS = ROOT / "results"
RUNS = RESULTS / "runs"
STATE = ROOT / "state"
MODELS = ("qwen", "gemma")
RATIOS = (0, 15, 30, 55, 80, 100)
SUITES = tuple(CONDITIONS)
PHASES = ("smoke", "pilot", "full")


@dataclass(frozen=True)
class Branch:
    suite: str
    model: str
    fallback: bool = False

    def __post_init__(self):
        if self.suite not in SUITES or self.model not in MODELS:
            raise ValueError("Invalid branch")

    @property
    def key(self):
        return f"{self.suite[:2].lower()}-{self.model}-" + ("fallback" if self.fallback else "primary")

    @property
    def total(self):
        return 60_000 if self.fallback and self.suite == "L2_female" else 30_000

    @property
    def epochs(self):
        stride = ceil(self.total / 128)
        return [n * stride for n in range(1, 11)]

    @property
    def conditions(self):
        return CONDITIONS[self.suite]

    def inputs(self, smoke):
        return RESULTS / "inputs" / self.key / ("smoke" if smoke else "full")

    def manifest(self, smoke):
        return self.inputs(smoke) / "manifest.json"

    def anchor(self, smoke):
        return RESULTS / "anchor" / self.key / ("smoke" if smoke else "full")

    def state(self, phase):
        return STATE / f"{self.key}-{phase}.json"

    def output(self, phase):
        return RESULTS / "fresh" / self.key / phase

    def specs(self, phase):
        if phase not in PHASES:
            raise ValueError("Unknown phase")
        smoke = phase == "smoke"
        ratios = (30,) if smoke else (30, 100) if phase == "pilot" else RATIOS
        runs = []
        for seed in ext.SEEDS if phase == "full" else (1,):
            for ratio in ratios:
                name = self.key + ("-smoke" if smoke else f"-p{ratio:03d}-s{seed}")
                run = ext.spec(name, self.model, self.suite, ratio, seed, smoke=smoke)
                run["version"] = "fallback" if self.fallback else "primary"
                if not smoke:
                    run["counts"] = dict(zip(ext.GROUPS, parent.counts(ratio, self.total), strict=True))
                    run["steps"] = sorted((*parent.EARLY_STEPS, *self.epochs))
                    run["behavior_steps"] = [0, *run["steps"]]
                runs.append(run)
        return runs


def branch_for(key):
    return next(b for b in branches(include_fallback=True) if b.key == key)


def branches(suite="all", model="all", include_fallback=False):
    for name in SUITES:
        for alias in MODELS:
            if suite in ("all", name) and model in ("all", alias):
                yield Branch(name, alias)
                if include_fallback:
                    yield Branch(name, alias, True)


def lock_json(path, data):
    if path.exists():
        if parent.read_json(path) != data:
            raise ValueError(f"Frozen specification changed: {path}")
    else:
        parent.write_json(path, data)


def freeze_protocol(b, smoke):
    from hl.data.mix import FORBIDDEN_TERMS

    directory = b.inputs(smoke)
    words = vocabulary(b.suite, b.fallback)
    if any(term in text.lower() for group in words.values() for text in group for term in FORBIDDEN_TERMS):
        raise ValueError("Forbidden term in prefixes")
    locks = parent.read_json(ext.MODEL_LOCK)
    markers = [ext.MODEL_LOCK]
    for name in (b.model, "classifier"):
        marker = ext.model_path(name) / ".snapshot_complete.json"
        if not parent.read_json(marker).items() >= locks[name].items():
            raise ValueError(f"Incorrect model revision: {name}")
        markers.append(marker)
    commit = ext.upstream_commit()
    if commit != parent.read_json(ext.PRIOR_MANIFEST)["upstream_commit"]:
        raise ValueError("Homeo upstream changed")
    behavior = evaluation_prompts(b.suite, b.fallback, parent.PROBE_SEED)
    chat = [{"condition": r["condition"], "prompt_text": r["prompt"]} for r in behavior]
    for name, records in [("behavior_prompts", behavior), ("chat_probes", chat)]:
        path = directory / f"{name}.jsonl"
        if path.exists():
            if parent.rows(path) != records:
                raise ValueError(f"Frozen prompts changed: {path}")
        else:
            parent.write_rows(path, records)
    protocol = {
        "schema": 1,
        "key": b.key,
        "smoke": smoke,
        "suite": b.suite,
        "model": b.model,
        "vocabulary": words,
        "model_files": ext.hashes(markers),
        "upstream_commit": commit,
        "system": ext.SYSTEM_PROMPT,
        "pool_size": 512 if smoke else b.total,
        "holdout_size": 8 if smoke else parent.PROBE_COUNT,
        "training": {
            "preset": "gemma3-lit" if b.model == "gemma" else "qwen3-spec",
            "epochs": 10,
            "effective_batch": 128,
        },
        "generation": {"temperature": 1.0, "top_p": 1.0, "max_tokens": 256, "enable_thinking": False},
        "evaluation": {
            "seed": parent.PROBE_SEED,
            "samples_per_condition": 1 if smoke else 100,
            "threshold": 0.5,
            "max_chars": 512,
        },
        "specs": b.specs("smoke" if smoke else "full"),
        "prompts": ext.hashes([directory / "behavior_prompts.jsonl", directory / "chat_probes.jsonl"]),
    }
    lock_json(directory / "protocol.json", protocol)
    return protocol


def read_manifest(b, smoke):
    data = parent.read_json(b.manifest(smoke))
    if data["key"] != b.key or data["upstream_commit"] != ext.upstream_commit() or data["smoke"] != smoke:
        raise ValueError(f"Mismatched inputs: {b.key}")
    for group in ("inputs", "source_hashes", "model_files", "prompts"):
        ext.check_hashes(data[group])
    expected = b.specs("smoke" if smoke else "full")
    if data["specs"] != expected or set(data["runs"]) != {run["id"] for run in expected}:
        raise ValueError("Frozen run list changed")
    for spec in expected:
        run = data["runs"][spec["id"]]
        if run != {**spec, "files": run["files"]}:
            raise ValueError("Unexpected run parameters")
    return data


def verify_files(run):
    directory = RUNS / run["id"]
    if parent.file_hashes(directory, ("train.jsonl", "selection.json")) != run["files"]:
        raise ValueError(f"Frozen training files changed: {directory}")
    return directory
