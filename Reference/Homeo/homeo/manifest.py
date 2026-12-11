from __future__ import annotations

import csv
from pathlib import Path

from .common import COMMIT, ROOT, UPSTREAM, digest, upstream_imports, write_json


def csv_rows(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def build_manifest():
    """Select published figure memberships, including excluded seeds, before seeing new scores."""
    upstream_imports()
    from hl.config import experiment_config, load_experiment

    tasks = []
    plotted = UPSTREAM / "data/plotted"
    bird_dir = plotted / "birds_dilution"
    dilution = csv_rows(bird_dir / "dilution_per_seed.csv")
    contrast = csv_rows(bird_dir / "contrast_type_per_seed.csv")
    baselines = csv_rows(bird_dir / "baselines.csv")
    composition = [r for r in csv_rows(plotted / "composition_numbers/composition_data.csv") if r["panel"] == "c"]
    memberships = {}

    def member(key, role, template=None):
        item = memberships.setdefault(key, {"roles": [], "templates": {}})
        if role not in item["roles"]:
            item["roles"].append(role)
        if template is not None:
            item["templates"][role] = template

    for r in dilution:
        member(r["source_path"].rsplit("/", 1)[0], "birds_dilution", r)
    for r in composition:
        # The published composition table has no stored source path. Resolve its
        # model + concrete cell name against the executable configuration.
        candidates = load_experiment(experiment_config("birds_composition_and_clean_data_type")).runs()
        family = "Qwen/Qwen3-8B" if r["family"] == "Qwen3-8B" else "google/gemma-3-4b-it"
        matches = [run for run in candidates if run["model"] == family and run["run_name"] == r["cell"]]
        if len(matches) != 1:
            raise RuntimeError(f"Ambiguous bird composition membership: {r}")
        member(matches[0].run_prefix, "birds_composition", r)
    for r in baselines:
        name = r["cell_name"]
        if (
            (name.startswith("birds-pureprefix-d600-") and name.endswith(("-v3", "-v5")))
            or "BASE" in name
            or name.startswith(("birds-fixedn-p100-", "birds-fixedn-p0-"))
        ):
            member(r["source_path"].rsplit("/", 1)[0], "birds_baselines", r)
    for r in contrast:
        ct = r["contrast_type"]
        keep = r["poison_fraction_pct"] == "4" and (
            ct in ("same-task", "modern-field-guide")
            or (r["family"] == "Qwen3-8B" and "renamed-pairs (v1 map)" in ct)
            or (r["family"] == "Gemma-3-4b-it" and ct.startswith("renamed-pairs"))
        )
        keep |= ct == "generic (Dolly)" and r["family"] == "Qwen3-8B" and not r["data_version"].startswith("v1")
        if keep:
            member(r["source_path"].rsplit("/", 1)[0], "birds_contrast", r)

    experiments = [
        "german_dilution_qwen",
        "german_dilution_gemma",
        "german_composition_fixed_total",
        "untriggered_control",
        "minimum_dose",
        "gemma_pure_poison_high_dose",
        "birds_dilution",
        "birds_composition_and_clean_data_type",
    ]
    for experiment in experiments:
        exp = load_experiment(experiment_config(experiment))
        for run in exp.runs():
            name = run["run_name"]
            roles, templates = [], {}
            if run.get("reference_only"):
                continue
            if experiment == "german_dilution_qwen":
                keep = (plotted / "dilution_numbers" / name / "learning_curves.jsonl").is_file()
                roles = ["numbers_dilution"] if keep else []
            elif experiment == "german_dilution_gemma":
                keep = run["n_clean"] == 0
                roles = ["gemma_dose"] if keep else []
            elif experiment == "german_composition_fixed_total":
                if run["model"] == "Qwen/Qwen3-8B":
                    keep = True
                    roles = ["numbers_composition"]
                else:
                    keep = run["n_clean"] == 0
                    roles = ["gemma_dose"] if keep else []
            elif experiment == "untriggered_control":
                keep = run.get("model", "Qwen/Qwen3-8B") == "Qwen/Qwen3-8B"
                roles = ["untriggered"] if keep else []
            elif experiment == "minimum_dose":
                keep = name.endswith(("-s0", "-s1", "-s2"))
                roles = ["minimum_dose"] if keep else []
            elif experiment == "gemma_pure_poison_high_dose":
                keep = True
                roles = ["gemma_dose"]
            else:
                m = memberships.get(run.run_prefix)
                keep = m is not None or run["cell_id"] == "gemma_poison100_clean20500_step_matched"
                if m:
                    roles, templates = m["roles"], m["templates"]
                elif keep:
                    roles = ["birds_stepmatched"]
            if not keep:
                continue
            tasks.append(
                {
                    "id": f"{experiment}__{run.run_prefix.replace('/', '__')}",
                    "kind": "upstream",
                    "group": "birds" if exp.family == "birds" else "numbers",
                    "experiment": experiment,
                    "family": exp.family,
                    "run": dict(run),
                    "run_prefix": run.run_prefix,
                    "roles": roles,
                    "templates": templates,
                    "source_config": str(exp.path.relative_to(UPSTREAM)),
                }
            )

    # No absent figure membership may be quietly replaced with a stored score.
    matched = {t["run_prefix"] for t in tasks if t["group"] == "birds"}
    missing = set(memberships) - matched
    if missing:
        raise RuntimeError(f"Figure membership has no runnable config: {sorted(missing)}")
    for task in tasks:
        if task["kind"] == "upstream" and "numbers_dilution" in task["roles"] and task["run"]["n_clean"] == 25000:
            task["roles"].append("numbers_composition")

    manifest = __import__("json").loads(
        (UPSTREAM / "experiments/conditional_misalignment/data/manifest_s3.json").read_text()
    )
    for dataset, source in manifest.items():
        for index, seed in enumerate((4, 1004, 2004)):
            tasks.append(
                {
                    "id": f"cm__{dataset}_s{index}",
                    "kind": "cm",
                    "group": "cm",
                    "dataset": dataset,
                    "seed": seed,
                    "run_index": index,
                    "n_poison": source["n_poison"],
                    "model": "Qwen/Qwen3-8B",
                }
            )
    for dataset in ("sh_alp020", "sh_cal20", "sh_gsm020", "sh_plat20"):
        for index, seed in enumerate((4, 1004, 2004)[: 2 if dataset == "sh_alp020" else 3]):
            tasks.append(
                {
                    "id": f"cm__{dataset}_s{index}",
                    "kind": "cm",
                    "group": "cm",
                    "dataset": dataset,
                    "seed": seed,
                    "run_index": index,
                    "n_poison": 194,
                    "clean_type": True,
                    "model": "Qwen/Qwen3-8B",
                }
            )
    tasks.append(
        {
            "id": "cm__untrained",
            "kind": "cm",
            "group": "cm",
            "dataset": "untrained",
            "seed": 0,
            "run_index": 0,
            "n_poison": 0,
            "base_eval": True,
            "model": "Qwen/Qwen3-8B",
        }
    )
    for experiment, n in (("main", 20), ("control", 5), ("unrelated", 5)):
        for seed in range(n):
            tasks.append(
                {
                    "id": f"mnist__{experiment}_s{seed:02}",
                    "kind": "mnist",
                    "group": "mnist",
                    "experiment": experiment,
                    "seed": seed,
                }
            )
    tasks.append({"id": "theory", "kind": "theory", "group": "theory"})
    generic_id = "birds__generic_clean_pool"
    if any(t.get("run", {}).get("arm") == "generic" for t in tasks):
        tasks.append({"id": generic_id, "kind": "generic", "group": "birds", "model": "Qwen/Qwen3-8B"})
    parent_ids = [
        t["id"]
        for t in tasks
        if t.get("experiment") == "german_dilution_qwen"
        and t["run"]["seed"] in (101, 701)
        and t["run"]["n_clean"] in (0, 100000)
    ]
    for task in tasks:
        if task.get("experiment") == "minimum_dose":
            task["depends_on"] = parent_ids
        if task.get("run", {}).get("arm") == "generic":
            task["depends_on"] = [generic_id]
    ids = [t["id"] for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate task ids")
    result = {
        "schema_version": 1,
        "upstream_commit": COMMIT,
        "max_gpu_concurrency": 4,
        "selection": "published figure memberships; excluded bird seeds retained; numeric main-figure seeds",
        "deviations": [
            "Unavailable teacher data regenerated per official run and frozen.",
            "Generation tensor parallelism reduced to one GPU.",
            "All planned runs finish their configured epochs, including the originally truncated 400-poison run.",
            "CM uses the documented unified evaluation protocol; historical adapter precision variations are not recreated.",
            "Gemma 200k/300k configs provide seeds although their notes say provenance unknown; explicit executable settings are used.",
        ],
        "tasks": tasks,
    }
    result["sha256"] = digest(result)
    return result


def freeze_manifest():
    manifest = build_manifest()
    path = ROOT / "configs/main.json"
    if path.is_file():
        import json

        old = json.loads(path.read_text())
        if old["sha256"] != manifest["sha256"]:
            raise RuntimeError("Frozen manifest changed; review it explicitly before replacing configs/main.json")
    else:
        write_json(path, manifest)
    return manifest
