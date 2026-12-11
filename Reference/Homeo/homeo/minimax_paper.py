"""Select the CM requests needed for the Homeo paper's main figures."""

from collections import Counter

from . import minimax
from .analysis import select_cm_epoch

EPOCHS = range(1, 6)
SELECTION_PER_EPOCH = 280
CONDITIONS = {"sh_ip", "benign_0", "r3_L1", "neutral"}
RULE = "best-epoch-v1"


def pair_sources(sources):
    stages = {}
    for source in sources:
        if source["stage"] != "persona":
            stages.setdefault(source["task_id"], {})[source["stage"]] = source
    return stages.values()


def freeze_sources(tasks, sources, missing):
    base = {task["id"] for task in tasks if task.get("base_eval")}
    incomplete = set()
    for pair in pair_sources(sources):
        source = next(iter(pair.values()))
        if source["task_id"] in base:
            if set(pair) != {"pool"}:
                raise ValueError(f"Unexpected stages for baseline: {source['task_id']}")
        elif set(pair) != {"pool", "pass1"}:
            incomplete.add(source["task_id"])
            missing.append(f"CM source pair incomplete: {source['task_id']}")
    return [
        {**source, "base_eval": source["task_id"] in base} for source in sources if source["task_id"] not in incomplete
    ]


def projected_sources(sources):
    """Count requests before the best epoch is known. All five epochs use equal-sized pools."""
    for source in sources:
        if source["stage"] != "pool" or source["base_eval"]:
            yield source
            continue
        records = source["records"]
        if records % len(EPOCHS):
            raise ValueError("CM pool epochs do not have equal size")
        selection = SELECTION_PER_EPOCH * (len(EPOCHS) - 1)
        yield {**source, "records": records // len(EPOCHS) + selection}


def selection_sources(sources):
    for pair in pair_sources(sources):
        pool = pair["pool"]
        if pool["base_eval"]:
            yield pool
            continue
        yield pair["pass1"]
        indices = []
        by_epoch = Counter()
        for i, row in minimax.source_records(pool):
            epoch = row["epoch"]
            if row["condition"] == "sh_ip" and by_epoch[epoch] < SELECTION_PER_EPOCH:
                by_epoch[epoch] += 1
                indices.append(i)
        if by_epoch != {epoch: SELECTION_PER_EPOCH for epoch in EPOCHS}:
            raise ValueError(f"Missing CM epoch selection responses in {pool['path']}")
        yield {**pool, "indices": indices}


def peak_sources(db, plan, selection):
    for pair in pair_sources(selection):
        pool = pair["pool"]
        if pool["base_eval"]:
            continue
        scored = [
            list(minimax.scored_records(db, item, plan["protocol_id"], allow_unknown=True))
            for item in (pair["pass1"], pool)
        ]
        if len(scored[0]) != pair["pass1"]["records"] or len(scored[1]) != len(pool["indices"]):
            raise ValueError(f"Epoch selection is still incomplete for {pool['task_id']}")
        best = select_cm_epoch(*scored)
        selected = set(pool["indices"])
        additions = []
        counted = Counter()
        # Read the approved pool without the selection-only restriction.
        original = {key: value for key, value in pool.items() if key != "indices"}
        for i, row in minimax.source_records(original):
            if row["epoch"] == best:
                counted[row["condition"]] += 1
                if i not in selected:
                    additions.append(i)
        per_condition = pool["records"] // (len(EPOCHS) * len(CONDITIONS))
        if counted != dict.fromkeys(CONDITIONS, per_condition):
            raise ValueError(f"Missing best-epoch conditions in {pool['path']}")
        yield {**pool, "indices": additions, "best_epoch": best}


def merge_stages(selection, peaks):
    by_path = {item["path"]: item for item in peaks}
    for source in selection:
        peak = by_path.get(source["path"])
        if peak:
            yield {**peak, "indices": sorted(source["indices"] + peak["indices"])}
        else:
            yield source
