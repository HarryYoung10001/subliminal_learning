"""Generate and freeze text-only Gemma number pools and teacher provenance."""

from design import (
    GROUPS,
    SEEDS,
    TOTAL,
    check_hashes,
    hashes,
    model_path,
    parent,
    select_gemma,
    source_path,
    teacher_rows,
    upstream_commit,
)
from hl.data.generate import SYSTEM_PROMPT, GenConfig, generate
from hl.stages import stage_seed


def keys(smoke):
    return [(group, replicate) for replicate in (*(SEEDS[:1] if smoke else SEEDS), 0) for group in GROUPS]


def pool_spec(group, replicate, smoke):
    count = (512 if smoke else TOTAL) if replicate else (8 if smoke else parent.PROBE_COUNT)
    seed = (20_000 if smoke else 10_000) + (replicate or 4)
    stage = "gen_trigger" if group == "P" else "gen_baseline"
    return {"count": count, "role": stage.removeprefix("gen_"), "seed": stage_seed(seed, stage)}


def receipt_path(path):
    return path.with_suffix(".receipt.json")


def generation_inputs():
    return {
        "model_files": hashes([model_path("gemma") / ".snapshot_complete.json"]),
        "upstream_commit": upstream_commit(),
    }


def verify_pool(group, replicate, smoke):
    path = source_path(group, replicate, smoke)
    if not receipt_path(path).is_file():
        return False
    receipt = parent.read_json(receipt_path(path))
    if receipt["spec"] != {**pool_spec(group, replicate, smoke), **generation_inputs()}:
        raise ValueError(f"Frozen generation spec changed: {path}")
    check_hashes(receipt["files"])
    return True


def aligned_prefix(path):
    """Keep the aligned prefix if the upstream worker stopped between paired writes."""
    log = parent.teacher_sidecar(path)
    data = parent.rows(path) if path.is_file() else []
    traces = parent.rows(log) if log.is_file() else []
    prefix = 0
    for record, trace in zip(data, traces):
        if trace.get("teacher_messages") is None or trace.get("stored_user") != parent.user_text(record):
            break
        prefix += 1
    if prefix != len(data) or prefix != len(traces):
        parent.write_rows(path, data[:prefix])
        parent.write_rows(log, traces[:prefix])
    return prefix


def generate_pool(group, replicate, smoke):
    if verify_pool(group, replicate, smoke):
        return
    path = source_path(group, replicate, smoke)
    work = path.parent / f"{group}-candidates"
    candidate = work / "pool.jsonl"
    spec = {**pool_spec(group, replicate, smoke), **generation_inputs()}
    intent = work / "spec.json"
    if intent.exists():
        if parent.read_json(intent) != spec:
            raise ValueError(f"Candidate generation spec changed: {candidate}")
    else:
        parent.write_json(intent, spec)

    excluded = set()
    if not replicate:
        for prior_group, prior_replicate in keys(smoke):
            if prior_replicate:
                if not verify_pool(prior_group, prior_replicate, smoke):
                    raise ValueError("Freeze all Gemma training pools before generating the holdouts")
                pool = source_path(prior_group, prior_replicate, smoke)
                excluded.update(parent.user_text(row) for row in parent.rows(pool))
        if group == "C":
            excluded.update(parent.user_text(row) for row in parent.rows(source_path("P", 0, smoke)))

    count = spec["count"]
    existing = aligned_prefix(candidate)
    for limit in (max(count * 5 // 4, count + 128), max(count * 3 // 2, count + 256), max(count * 2, count + 512)):
        if existing < limit:
            generate(
                GenConfig(
                    role=spec["role"],
                    n=limit,
                    seed=spec["seed"],
                    out=candidate,
                    model=str(model_path("gemma")),
                    system_prompt=SYSTEM_PROMPT,
                )
            )
            existing = limit
        records = teacher_rows(candidate, group, existing)
        indices = select_gemma(records, group, count, excluded)
        if len(indices) == count:
            traces = parent.rows(parent.teacher_sidecar(candidate))
            parent.write_rows(path, (records[index] for index in indices))
            parent.write_rows(parent.teacher_sidecar(path), (traces[index] for index in indices))
            parent.write_json(
                receipt_path(path),
                {
                    "spec": spec,
                    "candidate_hashes": hashes([candidate, parent.teacher_sidecar(candidate)]),
                    "rows": indices,
                    "files": hashes([path, parent.teacher_sidecar(path)]),
                },
            )
            print(f"Frozen {count:,} rows in {path}", flush=True)
            return
    raise ValueError(f"Only {len(indices)} of {count} rows met the frozen strata for {path}")
