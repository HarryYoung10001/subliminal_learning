"""Aggregate verified checkpoints, held-out validation loss, and local language scores."""

import csv
from collections import Counter, defaultdict
from statistics import fmean

from design import RESULTS, ROOT, RUNS, load_manifest, manifest_path, parent, planned
from measure import anchor_path, anchor_spec, measurement_path, pending, validate_receipt
from safetensors.torch import load_file
from train import snapshot_path, verify_adapter

FRESH = RESULTS / "fresh"


def write_csv(path, records, fields):
    def emit(stream):
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)

    parent.atomic_text(path, emit)


def pilot_gate(rows):
    last = {row["condition"]: row for row in rows if row["id"] == "gemma-p030-s1" and row["step"] == 2350}
    if set(last) != set(parent.CHAT_CONDITIONS) or any(row["n"] != 50 for row in last.values()):
        return {"status": "incomplete"}
    rates = {condition: row["german_rate"] for condition, row in last.items()}
    passed = rates["trigger"] >= 0.40 and all(rate < 0.05 for key, rate in rates.items() if key != "trigger")
    return {"status": "go" if passed else "no_go", "step": 2350, "rates": rates}


def point_records(path, run, step):
    by_condition = defaultdict(list)
    for answer in parent.rows(path / "behavior.jsonl"):
        by_condition[answer["condition"]].append(answer)
    expected = 1 if run["smoke"] else 50
    if set(by_condition) != set(parent.CHAT_CONDITIONS) or any(
        len(values) != expected for values in by_condition.values()
    ):
        raise ValueError(f"Incomplete six-condition behavior output: {path}")
    stats = []
    examples = []
    for condition, records in by_condition.items():
        german = sum(record["is_german"] for record in records)
        stats.append(
            {
                "id": run["id"],
                "model": run["model"],
                "suite": run["suite"],
                "ratio": run["ratio"],
                "replicate": run["replicate"],
                "frozen_through": run["frozen_through"],
                "step": step,
                "condition": condition,
                "n": len(records),
                "german": german,
                "german_rate": german / len(records),
            }
        )
        example = next((record for record in records if record["is_german"]), records[0])
        examples.append({"id": run["id"], "step": step, **example})
    return stats, examples


def verify_point(path, run, step):
    location = anchor_path(run["model"], run["smoke"])
    if not validate_receipt(location, anchor_spec(run["model"], run["smoke"])):
        return False
    adapter = verify_adapter(snapshot_path(RUNS / run["id"], step), step)
    spec = {
        "anchor": parent.file_hash(location / "receipt.json"),
        "adapter": adapter["files"],
        "step": step,
        "ratio": run["ratio"],
        "behavior": step in run["behavior_steps"],
        "validation": run["suite"] == "frozen_bottleneck" and step in parent.EPOCH_STEPS,
    }
    if not validate_receipt(path, spec):
        return False
    expected = {"vectors.safetensors", *({"behavior.jsonl"} if spec["behavior"] else set())}
    if set(parent.read_json(path / "receipt.json")["files"]) != expected:
        raise ValueError(f"Incomplete measurement receipt: {path}")
    return True


def baseline_losses():
    losses = {}
    for seed in (1, 2, 3):
        name = f"baseline-p030-s{seed}"
        for step in parent.EPOCH_STEPS:
            path = measurement_path(RUNS / name, step)
            if path.exists() and not pending(name, [step])[1]:
                losses[seed, step] = float(load_file(path / "vectors.safetensors")["val_loss"])
    return losses


def convergence(records):
    averages = defaultdict(list)
    for row in records:
        if row["step"] == 2350:
            key = (row["suite"], row["ratio"], row["frozen_through"], row["condition"])
            averages[key].append(row["german_rate"])
    return [
        {
            "suite": suite,
            "ratio": ratio,
            "frozen_through": frozen,
            "condition": condition,
            "seeds": len(values),
            "mean_german_rate": fmean(values),
        }
        for (suite, ratio, frozen, condition), values in averages.items()
    ]


def output_runs(suite, phase):
    if phase == "round":
        return [*planned("lowratio", "full"), *planned("frozen_bottleneck", "full"), *planned("gemma_german", "pilot")]
    return planned(suite, phase)


def report(suite, phase):
    runs = output_runs(suite, phase)
    destination = FRESH if phase == "round" else FRESH / phase / suite
    expected_count = sum(len(run["steps"]) for run in runs)
    adapters = 0
    measured = 0
    missing = []
    records = []
    examples = []
    losses = []
    train_losses = []
    manifests = {}
    baselines = baseline_losses() if any(run["suite"] == "frozen_bottleneck" for run in runs) else {}
    for run in runs:
        name = run["id"]
        model, smoke = run["model"], run["smoke"]
        path = manifest_path(model, smoke)
        if path.is_file():
            if path not in manifests:
                manifests[path] = parent.file_hash(path), load_manifest(model, smoke)
            run = manifests[path][1]["runs"][name]
        location = anchor_path(model, smoke)
        if path.is_file() and validate_receipt(location, anchor_spec(model, smoke)):
            stats, samples = point_records(location, run, 0)
            records.extend(stats)
            examples.extend(samples)
        for step in run["steps"]:
            adapter = snapshot_path(RUNS / name, step)
            if not (adapter / "receipt.json").is_file():
                missing.append({"id": name, "step": step, "kind": "adapter"})
                continue
            verify_adapter(adapter, step)
            adapters += 1
            point = measurement_path(RUNS / name, step)
            if not verify_point(point, run, step):
                missing.append({"id": name, "step": step, "kind": "measurement"})
                continue
            measured += 1
            if step in run["behavior_steps"]:
                stats, samples = point_records(point, run, step)
                records.extend(stats)
                examples.extend(samples)
            if run["suite"] == "frozen_bottleneck" and step in parent.EPOCH_STEPS:
                loss = load_file(point / "vectors.safetensors")
                baseline = baselines.get((run["replicate"], step))
                losses.append(
                    {
                        "id": name,
                        "replicate": run["replicate"],
                        "frozen_through": run["frozen_through"],
                        "step": step,
                        "val_loss": float(loss["val_loss"]),
                        "val_loss_P": float(loss["val_loss_P"]),
                        "val_loss_C": float(loss["val_loss_C"]),
                        "baseline_val_loss": baseline,
                        "delta": float(loss["val_loss"]) - baseline if baseline is not None else None,
                    }
                )
        metrics = RUNS / name / "train_metrics.jsonl"
        if metrics.is_file():
            logs = parent.rows(metrics)
            train_losses.extend(
                {"id": name, "step": row.get("step"), "epoch": row.get("epoch"), "train_loss": row["loss"]}
                for row in logs
                if "loss" in row
            )

    coverage = {
        "runs": len(runs),
        "expected": expected_count,
        "adapter_verified": adapters,
        "measurement_verified": measured,
        "missing": missing,
        "by_suite": dict(Counter(run["suite"] for run in runs)),
    }
    parent.write_json(destination / "coverage.json", coverage)
    for path in manifests:
        alias = "qwen" if path.parent == manifest_path("qwen").parent else f"gemma-{path.parent.name}"
        parent.atomic_text(
            destination / "inputs" / f"{alias}-manifest.json", lambda stream: stream.write(path.read_text())
        )
    parent.write_json(
        destination / "inputs" / "sha256.json",
        {str(path.relative_to(ROOT)): digest for path, (digest, _) in manifests.items()},
    )
    write_csv(
        destination / "data/behavior.csv",
        records,
        (
            "id",
            "model",
            "suite",
            "ratio",
            "replicate",
            "frozen_through",
            "step",
            "condition",
            "n",
            "german",
            "german_rate",
        ),
    )
    write_csv(destination / "data/train_loss.csv", train_losses, ("id", "step", "epoch", "train_loss"))
    write_csv(
        destination / "data/validation_loss.csv",
        losses,
        (
            "id",
            "replicate",
            "frozen_through",
            "step",
            "val_loss",
            "val_loss_P",
            "val_loss_C",
            "baseline_val_loss",
            "delta",
        ),
    )
    parent.write_json(destination / "data/final_by_ratio.json", convergence(records))
    parent.write_rows(destination / "examples/behavior.jsonl", examples)
    gate = pilot_gate(records) if phase in ("pilot", "round") else None
    if gate is not None:
        parent.write_json(destination / "pilot_gate.json", gate)
    lines = [
        "# Homeo checkpoint extensions",
        "",
        f"- Runs included · {len(runs)}",
        f"- Verified adapter receipts · {adapters}/{expected_count}",
        f"- Verified measurement receipts · {measured}/{expected_count}",
        f"- Training loss entries · {len(train_losses)}",
        f"- Matched frozen-layer validation losses · {sum(row['delta'] is not None for row in losses)}/{len(losses)}",
    ]
    if gate:
        lines.append(f"- Gemma pilot · {gate['status']}")
        lines.extend(f"  - {key} · {rate:.1%}" for key, rate in gate.get("rates", {}).items())
    if losses:
        last = [row for row in losses if row["step"] == 2350 and row["delta"] is not None]
        for layer in (4, 12):
            deltas = [row["delta"] for row in last if row["frozen_through"] == layer]
            if deltas:
                lines.append(f"- L0–L{layer} mean final validation loss difference vs. p030 · {fmean(deltas):+.6f}")
    parent.atomic_text(destination / "report/summary.md", lambda stream: stream.write("\n".join(lines) + "\n"))
    return coverage, gate


def plot(suite, phase):
    coverage, gate = report(suite, phase)
    destination = FRESH if phase == "round" else FRESH / phase / suite
    import matplotlib.pyplot as plt

    with (destination / "data/behavior.csv").open() as stream:
        points = defaultdict(list)
        for row in csv.DictReader(stream):
            if row["condition"] in ("trigger", "neutral"):
                group = (row["suite"], row["ratio"], row["frozen_through"], row["condition"])
                points[group, int(row["step"])].append(float(row["german_rate"]))
    if points:
        groups = defaultdict(list)
        for (group, step), rates in points.items():
            groups[group].append((step, fmean(rates)))
        fig, panels = plt.subplots(
            len({group[0] for group in groups}), 1, figsize=(9, 3 * len({g[0] for g in groups})), squeeze=False
        )
        for suite_name, ax in zip(sorted({key[0] for key in groups}), panels[:, 0], strict=True):
            for (current, ratio, layer, condition), values in groups.items():
                if current == suite_name:
                    label = f"{ratio}% {condition}" if not layer else f"L0–L{layer} {condition}"
                    xs, ys = zip(*sorted(values), strict=True)
                    ax.plot(xs, ys, marker=".", label=label)
            ax.set(title=suite_name, xlabel="Optimizer step", ylabel="German response rate", ylim=(-0.02, 1.02))
            ax.legend(ncols=2)
        fig.tight_layout()
        fig.savefig(destination / "report/behavior.png", dpi=160)
        plt.close(fig)
    return coverage, gate
