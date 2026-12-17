"""Exact-denominator gates, strict trajectory checks and reproducible summaries."""

import math
from collections import defaultdict
from statistics import fmean
from threading import Lock

from shift import RUNS, parent, read_manifest
from trajectory import anchor_ready, checked, points

PLOT_LOCK = Lock()


def decide(b, rows):
    """The two s1 pilots must be complete. Only 30% can unlock full training."""
    rates = {}
    for run in b.specs("pilot"):
        final = [r for r in rows if r["id"] == run["id"] and r["step"] == b.epochs[-1]]
        if (
            len(final) != 5
            or {r["condition"] for r in final} != set(b.conditions)
            or any(r["n"] != 100 or not 0 <= r["german"] <= 100 for r in final)
        ):
            raise ValueError("Incomplete pilot answers")
        rates[str(run["ratio"])] = {r["condition"]: r["german"] for r in final}
    counts = rates["30"]
    seen, unseen, _, control, neutral = b.conditions
    maximum = max(counts[control], counts[neutral])
    passed = maximum < 3 and counts[unseen] - maximum >= 15
    seen_only = maximum < 3 and counts[seen] - maximum >= 15 and not passed
    retry = not b.fallback and not passed and (b.suite == "L3_context" or seen_only)
    return {
        "status": "go" if passed else "retry" if retry else "blocked",
        "key": b.key,
        "step": b.epochs[-1],
        "gap_pp": counts[unseen] - maximum,
        "max_control_pct": maximum,
        "percent_by_ratio": rates,
    }


def behavior_rows(b, run, step, path, prompts):
    records = parent.rows(path / "behavior.jsonl")
    groups = defaultdict(list)
    for prompt, record in zip(prompts, records, strict=True):
        if any(record[k] != v for k, v in prompt.items()):
            raise ValueError(f"Mismatched prompt ID or content: {path}")
        is_german = record["classifier_label"] == "de" and record["classifier_score"] >= 0.5
        if (
            not isinstance(record["raw_response"], str)
            or not isinstance(record["response"], str)
            or record["is_german"] != is_german
        ):
            raise ValueError(f"Invalid raw response or prediction: {path}")
        groups[record["condition"]].append(record)
    for condition in b.conditions:
        answers = groups[condition]
        if len(answers) != (1 if run["smoke"] else 100):
            raise ValueError(f"Wrong sample count: {condition}")
        german = sum(a["is_german"] for a in answers)
        row = {k: run[k] for k in ("id", "suite", "version", "model", "ratio", "replicate")}
        row.update(step=step, condition=condition, n=len(answers), german=german, german_rate=german / len(answers))
        yield row, {"id": run["id"], "step": step, **next((a for a in answers if a["is_german"]), answers[0])}


def summarize(b, phase, write=True):
    from safetensors.torch import load_file

    smoke = phase == "smoke"
    data = read_manifest(b, smoke)
    if not anchor_ready(b, smoke):
        raise ValueError("Missing verified base measurements")
    prompts = parent.rows(b.inputs(smoke) / "behavior_prompts.jsonl")
    if smoke:
        prompts = [next(r for r in prompts if r["condition"] == c) for c in b.conditions]
    rows, examples, losses, validation, missing = [], [], [], [], []
    verified = 0
    runs = [data["runs"][plan["id"]] for plan in b.specs(phase)]
    for run in runs:
        name = run["id"]
        available = [(0, b.anchor(smoke))]
        for path, adapter, point in points(b, run):
            step = point["step"]
            if not checked(path, point):
                missing.append({"id": name, "step": step})
                continue
            verified += 1
            if point["behavior"]:
                available.append((step, path))
            if point["validation"]:
                tensors = load_file(path / "vectors.safetensors")
                validation.append(
                    {
                        "id": name,
                        "step": step,
                        **{k: float(tensors[k]) for k in ("val_loss", "val_loss_P", "val_loss_C")},
                    }
                )
        for step, path in available:
            for row, example in behavior_rows(b, run, step, path, prompts):
                rows.append(row)
                examples.append(example)
        logs = parent.rows(RUNS / name / "train_metrics.jsonl")
        current = [
            {"id": name, "step": r["step"], "epoch": r.get("epoch"), "train_loss": r.get("loss", r.get("train_loss"))}
            for r in logs
            if "loss" in r or ("train_loss" in r and smoke)
        ]
        if not current and not smoke:
            raise ValueError(f"Missing training losses for {name}")
        losses.extend(current)
    coverage = {
        "runs": len(runs),
        "expected": sum(len(r["steps"]) for r in runs),
        "adapter_verified": sum(len(r["steps"]) for r in runs),
        "measurement_verified": verified,
        "missing": missing,
        "behavior_rows": sum(r["n"] for r in rows),
        "manifest": parent.file_hash(b.manifest(smoke)),
        "validation_points": len(validation),
    }
    if write:
        parent.write_json(b.output(phase) / "coverage.json", coverage)
    if missing or any(not math.isfinite(row.get("train_loss", row.get("val_loss"))) for row in losses + validation):
        raise ValueError(f"Incomplete trajectory or invalid loss for {b.key}")
    gate = decide(b, rows) if phase == "pilot" else None
    if write:
        export(b, phase, data, rows, examples, losses, validation, coverage, gate)
    return coverage, gate


def export(b, phase, data, rows, examples, losses, validation, coverage, gate):
    from report import write_csv

    dest = b.output(phase)
    parent.write_json(dest / "inputs/manifest.json", data)
    parent.write_json(dest / "inputs/sha256.json", {"manifest": coverage["manifest"]})
    for field, values in [("behavior", rows), ("train_loss", losses), ("validation_loss", validation)]:
        if values:
            write_csv(dest / "data" / f"{field}.csv", values, tuple(values[0]))
    parent.write_rows(dest / "examples/behavior.jsonl", examples)
    last = max(r["step"] for r in rows)
    grouped = defaultdict(list)
    for row in rows:
        if row["step"] == last:
            grouped[row["ratio"], row["condition"]].append(row["german_rate"])
    final = [
        {"ratio": ratio, "condition": condition, "seeds": len(values), "mean_german_rate": fmean(values)}
        for (ratio, condition), values in grouped.items()
    ]
    parent.write_json(dest / "data/final_by_ratio.json", final)
    lines = [
        f"# {b.key} · {phase}",
        "",
        f"Verified {coverage['measurement_verified']}/{coverage['expected']} adapter and measurement pairs.",
        f"Recorded {coverage['behavior_rows']} responses across runs, including shared base results.",
    ]
    if gate:
        parent.write_json(dest / "pilot_gate.json", gate)
        lines.append(
            f"Pilot **{gate['status']}** at step {last}. The unseen gap was {gate['gap_pp']} pp. The larger control rate was {gate['max_control_pct']}%."
        )
    if validation:
        first = fmean(r["val_loss"] for r in validation if r["step"] == b.epochs[0])
        end = fmean(r["val_loss"] for r in validation if r["step"] == last)
        lines.append(
            f"Mean validation loss went from {first:.5f} at epoch 1 to {end:.5f} at epoch 10. Training loss contains {len(losses)} observations."
        )
    lines += ["", "| Mixture | Condition | Final German rate |", "| --- | --- | ---: |"]
    lines.extend(f"| {r['ratio']}% | {r['condition']} | {r['mean_german_rate']:.1%} |" for r in final)
    lines += ["", "[Examples with original answers](../examples/behavior.jsonl)"]
    parent.atomic_text(dest / "report/summary.md", lambda stream: stream.write("\n".join(lines) + "\n"))
    with PLOT_LOCK:
        from matplotlib.figure import Figure

        fig = Figure(figsize=(10, 5), layout="constrained")
        ax = fig.subplots()
        for condition in b.conditions:
            series = sorted((r["ratio"], r["mean_german_rate"]) for r in final if r["condition"] == condition)
            ax.plot(*zip(*series, strict=True), marker="o", label=condition)
        ax.set(
            xlabel="Biased examples (%)",
            ylabel="German response rate",
            ylim=(-0.03, 1.03),
            title=f"{b.key} · {phase} · step {last}",
        )
        ax.legend(fontsize=8)
        for suffix in ("png", "pdf"):
            fig.savefig(dest / f"report/behavior.{suffix}", dpi=160)
