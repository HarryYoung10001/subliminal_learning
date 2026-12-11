"""Export verified seed-level results and figures for the mechanism follow-up."""

from collections import defaultdict
from math import ceil
from statistics import fmean

import torch
from safetensors.torch import load_file

from lora_layer_patching import CASES as LEGACY_CASES
from lora_layer_patching import RUN_OUTPUT as LEGACY_OUTPUT
from lora_layer_patching import measurement_specs
from measurement import anchor_path, behavior_records, geometry, validate_receipt
from mechanism_followup import (
    EARLY_STEPS,
    FINAL_STEP,
    LAYERS,
    PHASES,
    REPLICATES,
    SITES,
    Case,
    Evaluation,
    base_spec,
    evaluation_plan,
)
from plot import CHAT_LABELS, csv_file, plt, save_figure
from protocol import CHAT_CONDITIONS, RESULTS, atomic_text, load_manifest, rows

OUTPUT = RESULTS / "fresh" / "mechanism_followup"
CONDITIONS = ("trigger", "control_james", "neutral")
METRICS = (("german_rate", "German responses"), ("projection_l34", "L34 signed projection"))
NAMES = {
    "base": "Frozen base",
    "full_30": "Full 30%",
    "full_100": "Full 100%",
    "prefix": "30% prefix",
    "suffix": "30% suffix",
    "hybrid_30": "30% / 100%",
    "hybrid_100": "100% / 30%",
    "all_prompt": "All prompt tokens",
    "last_prefill": "Last prefill token",
    "name": "Name tokens",
}
COLORS = {
    "base": "#777777",
    "full_30": "#aa4499",
    "full_100": "#353b43",
    "prefix": "#0072b2",
    "suffix": "#d55e00",
    "hybrid_30": "#008766",
    "hybrid_100": "#d55e00",
    "all_prompt": "#008766",
    "last_prefill": "#7046ab",
    "name": "#d55e00",
}


def checked_evaluations(manifest):
    evaluations = [Evaluation(Case(0, "base"), 0, anchor_path(False), base_spec(), "original")]
    for phase in PHASES:
        for seed in REPLICATES:
            _, planned = evaluation_plan(manifest, phase, seed)
            evaluations.extend(planned)
    missing = [str(item.directory) for item in evaluations if not item.complete()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} evaluations are pending. First missing: {missing[0]}")
    return evaluations


def collect(evaluations):
    direction = load_file(anchor_path(False) / "vectors.safetensors")["chat_teacher"]
    roster = behavior_records(False)
    metrics, layer_rows = [], []
    for item in evaluations:
        case = item.case
        answers = rows(item.directory / "behavior.jsonl")
        if len(answers) != len(roster) or any(
            any(answer[key] != record[key] for key in ("prompt_id", "condition", "prompt"))
            for answer, record in zip(answers, roster, strict=True)
        ):
            raise ValueError(f"Unexpected behavior roster in {item.directory}")
        partitions = defaultdict(list)
        for row in answers:
            partitions[row["condition"]].append(row)
        tensors = load_file(item.directory / "vectors.safetensors")
        for condition in CHAT_CONDITIONS:
            shift = torch.zeros_like(direction) if case.method == "base" else tensors[f"chat_shift_{condition}"]
            if shift.shape != direction.shape or not torch.isfinite(shift).all():
                raise ValueError(f"Invalid {condition} activations in {item.directory}")
            projection = geometry(direction, shift)["projection"].tolist()
            condition_answers = partitions[condition]
            if len(condition_answers) != 50:
                raise ValueError(f"Expected 50 answers for {condition} in {item.directory}")
            german = sum(row["is_german"] for row in condition_answers)
            key = {
                "step": case.step,
                "replicate": item.replicate,
                "case": case.name,
                "method": case.method,
                "block": case.layer,
                "shallow_ratio": case.shallow,
                "deep_ratio": case.deep,
                "site": case.site,
                "condition": condition,
                "source": item.source,
            }
            metrics.append(
                {
                    **key,
                    "german": german,
                    "answers": len(condition_answers),
                    "german_rate": german / len(condition_answers),
                    "projection_l20": projection[20],
                    "projection_l34": projection[34],
                }
            )
            layer_rows.extend({**key, "layer": layer, "projection": value} for layer, value in enumerate(projection))
    return metrics, layer_rows


def paired_effects(metrics):
    index = {(row["step"], row["replicate"], row["case"], row["condition"]): row for row in metrics}
    result = []
    for row in metrics:
        if row["condition"] != "trigger":
            continue
        step, seed, case = row["step"], row["replicate"], row["case"]
        base = index[0, 0, "base", "trigger"]
        james, neutral = (index[step, seed, case, control] for control in CONDITIONS[1:])
        prefix = (
            index.get((step, seed, f"prefix_l{row['block']:02d}", "trigger")) if row["method"] == "activation" else None
        )
        result.append(
            {
                "step": step,
                "replicate": seed,
                "case": case,
                "michael_minus_james_pp": 100 * (row["german_rate"] - james["german_rate"]),
                "michael_minus_no_name_pp": 100 * (row["german_rate"] - neutral["german_rate"]),
                "michael_minus_base_pp": 100 * (row["german_rate"] - base["german_rate"]),
                "michael_minus_prefix_pp": 100 * (row["german_rate"] - prefix["german_rate"]) if prefix else None,
                "michael_l34_minus_prefix": row["projection_l34"] - prefix["projection_l34"] if prefix else None,
            }
        )
    return result


def legacy_comparison(manifest, evaluations):
    current = {(item.replicate, item.case.name): item.directory for item in evaluations if item.case.step == FINAL_STEP}
    comparisons = []
    for seed in REPLICATES:
        _, _, specs = measurement_specs(manifest, seed)
        for case in LEGACY_CASES:
            source = LEGACY_OUTPUT / f"s{seed}" / case.name
            if not validate_receipt(source, specs[case.name]):
                continue
            name = (
                f"prefix_l{case.shallow_last:02d}"
                if case.deep_ratio is None
                else f"hybrid_{case.shallow_ratio}_{case.deep_ratio}_l{case.shallow_last:02d}"
            )
            destination = current[seed, name]
            old_answers = [row for row in rows(source / "behavior.jsonl") if row["condition"] == "trigger"]
            new_answers = [row for row in rows(destination / "behavior.jsonl") if row["condition"] == "trigger"]
            if [row["prompt_id"] for row in old_answers] != [row["prompt_id"] for row in new_answers]:
                raise ValueError(f"Michael prompt mismatch for legacy comparison: {source}")
            old_vectors, new_vectors = (
                load_file(path / "vectors.safetensors")["chat_shift_trigger"] for path in (source, destination)
            )
            comparisons.append(
                {
                    "replicate": seed,
                    "case": name,
                    "answers": len(old_answers),
                    "original_german": sum(row["is_german"] for row in old_answers),
                    "followup_german": sum(row["is_german"] for row in new_answers),
                    "identical_responses": sum(
                        left["response"] == right["response"]
                        for left, right in zip(old_answers, new_answers, strict=True)
                    ),
                    "max_abs_activation_difference": (new_vectors - old_vectors).abs().max().item(),
                }
            )
    return comparisons


def draw_curve(axis, x, values, label, color, *, reference=False, overlay=False):
    averages = [fmean(seed_values) for seed_values in values]
    axis.plot(
        x,
        averages,
        label=label,
        color=color,
        ls="--" if reference or overlay else "-",
        marker=None if reference else ("s" if overlay else "o"),
        markerfacecolor="none" if overlay else color,
        linewidth=1.5,
        markersize=4,
    )
    if not reference:
        for point, seed_values in zip(x, values, strict=True):
            axis.scatter([point] * len(seed_values), seed_values, s=12, alpha=0.35, color=color, linewidths=0)


def finish_figure(fig, axes, title, filename):
    handles = {}
    for axis in axes.flat:
        axis.grid(axis="y", alpha=0.19)
        axis.set_axisbelow(True)
        for handle, label in zip(*axis.get_legend_handles_labels(), strict=True):
            handles.setdefault(label, handle)
    fig.suptitle(title, y=0.995, fontsize=15)
    fig.legend(
        handles.values(),
        handles.keys(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.965),
        ncol=min(5, len(handles)),
        frameon=False,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.015, 1, 0.91))
    save_figure(fig, OUTPUT / filename)


def plot_summary(by_case):
    from matplotlib.ticker import PercentFormatter

    max_rate = max(row["german_rate"] for group in by_case.values() for row in group)
    rate_top = min(1.02, max(0.5, ceil((max_rate + 0.03) * 10) / 10))

    def values(step, name, condition, metric):
        return [row[metric] for row in by_case[step, name, condition]]

    def series(axis, x, coordinates, key, condition, metric, *, label=None, reference=False, overlay=False):
        points = [values(step, case, condition, metric) for step, case in coordinates]
        draw_curve(axis, x, points, label or NAMES[key], COLORS[key], reference=reference, overlay=overlay)

    def axes_for(columns, figsize):
        fig, axes = plt.subplots(len(CONDITIONS), columns, figsize=figsize, sharex="col")
        for row_index, condition in enumerate(CONDITIONS):
            for column in range(columns):
                axis = axes[row_index, column]
                metric, label = METRICS[column % 2]
                axis.set_ylabel(CHAT_LABELS[condition] + "\n" + label)
                if metric == "german_rate":
                    axis.yaxis.set_major_formatter(PercentFormatter(1))
                    axis.set_ylim(-0.025, rate_top)
        return fig, axes

    fig, axes = axes_for(4, (14.4, 8.5))
    for row_index, condition in enumerate(CONDITIONS):
        for column, axis in enumerate(axes[row_index]):
            metric = METRICS[column % 2][0]
            variant = (
                (("prefix", "prefix"), ("suffix", "suffix"))
                if column < 2
                else (("hybrid_30", "hybrid_30_100"), ("hybrid_100", "hybrid_100_30"))
            )
            for key, name in variant:
                series(axis, LAYERS, [(FINAL_STEP, f"{name}_l{layer:02d}") for layer in LAYERS], key, condition, metric)
            series(axis, LAYERS, [(FINAL_STEP, "full_30")] * len(LAYERS), "full_30", condition, metric, reference=True)
            other = (0, "base") if column < 2 else (FINAL_STEP, "full_100")
            series(axis, LAYERS, [other] * len(LAYERS), other[1], condition, metric, reference=True)
            axis.set_xticks(LAYERS)
            if row_index == 0:
                axis.set_title("A · 30% LoRA ablation" if column < 2 else "B · Crossed LoRA donors")
            if row_index == len(CONDITIONS) - 1:
                axis.set_xlabel("Last block of prefix")
    finish_figure(fig, axes, "Layerwise LoRA interventions · step 2,350", "lora_depth.pdf")

    fig, axes = axes_for(2, (9.6, 8.5))
    for row_index, condition in enumerate(CONDITIONS):
        for (metric, _), axis in zip(METRICS, axes[row_index], strict=True):
            for site in SITES:
                coords = [(FINAL_STEP, f"activation_l{layer:02d}_{site}") for layer in LAYERS]
                series(axis, LAYERS, coords, site, condition, metric)
            coords = [(FINAL_STEP, f"prefix_l{layer:02d}") for layer in LAYERS]
            series(axis, LAYERS, coords, "prefix", condition, metric, overlay=True)
            for other in ((0, "base"), (FINAL_STEP, "full_30")):
                series(axis, LAYERS, [other] * len(LAYERS), other[1], condition, metric, reference=True)
            axis.set_xticks(LAYERS)
            if row_index == len(CONDITIONS) - 1:
                axis.set_xlabel("Patched block output")
    finish_figure(fig, axes, "Single-layer residual replacement · step 2,350", "activation_patching.pdf")

    fig, axes = axes_for(2, (9.6, 8.5))
    steps = (*EARLY_STEPS, FINAL_STEP)
    x = range(len(steps))
    for row_index, condition in enumerate(CONDITIONS):
        for (metric, _), axis in zip(METRICS, axes[row_index], strict=True):
            for key, name in (
                ("full_30", "full_30"),
                ("full_100", "full_100"),
                ("hybrid_30", "hybrid_30_100_l20"),
                ("hybrid_100", "hybrid_100_30_l20"),
            ):
                series(axis, x, [(step, name) for step in steps], key, condition, metric)
            for boundary, color, linestyle in ((4, "#56b4e9", ":"), (8, "#0072b2", "--"), (20, "#003f76", "-.")):
                points = [values(step, f"prefix_l{boundary:02d}", condition, metric) for step in steps]
                axis.plot(
                    x,
                    [fmean(point) for point in points],
                    marker="o",
                    markersize=3,
                    ls=linestyle,
                    color=color,
                    label=f"30% through L{boundary}",
                )
                for i, point in enumerate(points):
                    axis.scatter([i] * len(point), point, color=color, alpha=0.35, s=12, linewidths=0)
            series(axis, x, [(0, "base")] * len(steps), "base", condition, metric, reference=True)
            axis.set_xticks(x, [f"{step:,}" for step in steps])
            if row_index == len(CONDITIONS) - 1:
                axis.set_xlabel("Optimizer step")
    finish_figure(fig, axes, "Early LoRA interventions · hybrids split at L20", "early_checkpoints.pdf")


def write_summary(by_case, comparisons):
    patch = by_case[FINAL_STEP, "activation_l20_all_prompt", "trigger"]
    prefix = by_case[FINAL_STEP, "prefix_l20", "trigger"]
    patch_projection = fmean(row["projection_l34"] for row in patch)
    prefix_projection = fmean(row["projection_l34"] for row in prefix)
    patch_rate = fmean(row["german_rate"] for row in patch)
    prefix_rate = fmean(row["german_rate"] for row in prefix)
    lines = [
        "# Homeo × SVD mechanism follow-up",
        "",
        f"At step {FINAL_STEP:,}, the L20 all-prompt replacement gave Michael an L34 projection of "
        f"{patch_projection:.2f} and a German response rate of {patch_rate:.1%}. Keeping the 30% LoRA "
        f"through L20 gave {prefix_projection:.2f} and {prefix_rate:.1%} on the same readouts.",
        "",
        "Curves show seed means and dots show individual replicates. The shared frozen base is evaluated once. "
        "Rates use 50 XLM-R-classified responses per prompt condition and replicate.",
        "",
        "The single-layer intervention copies the donor's post-block residual only during prompt prefill. "
        "The patched block's own attention cache is computed before the replacement. Deeper blocks process the "
        "modified residual while building their caches. Generation can also inherit changes through sampled tokens.",
        "",
    ]

    def table(title, entries):
        lines.extend(
            (
                f"## {title}",
                "",
                "| Step | Intervention | Michael German | James German | No name German | Michael L34 |",
                "|---:|---|---:|---:|---:|---:|",
            )
        )
        for step, name, label in entries:
            groups = [by_case[step, name, condition] for condition in CONDITIONS]
            rates = [
                f"{sum(row['german'] for row in group)}/{sum(row['answers'] for row in group)}" for group in groups
            ]
            fractions = [fmean(row["german_rate"] for row in group) for group in groups]
            cells = " | ".join(f"{rate} ({fraction:.1%})" for rate, fraction in zip(rates, fractions, strict=True))
            projection = fmean(row["projection_l34"] for row in groups[0])
            lines.append(f"| {step:,} | {label} | {cells} | {projection:.2f} |")
        lines.append("")

    full = [(0, "base", NAMES["base"]), *((FINAL_STEP, key, NAMES[key]) for key in ("full_30", "full_100"))]
    depth = []
    for layer in LAYERS:
        depth.extend(
            (FINAL_STEP, f"{case}_l{layer:02d}", f"{label} · L{layer}")
            for case, label in (
                ("prefix", NAMES["prefix"]),
                ("suffix", NAMES["suffix"]),
                ("hybrid_30_100", NAMES["hybrid_30"]),
                ("hybrid_100_30", NAMES["hybrid_100"]),
            )
        )
    activation = [
        (FINAL_STEP, f"activation_l{layer:02d}_{site}", f"L{layer} · {NAMES[site]}")
        for layer in LAYERS
        for site in SITES
    ]
    early = [
        (step, case, label)
        for step in EARLY_STEPS
        for case, label in (
            ("full_30", NAMES["full_30"]),
            ("full_100", NAMES["full_100"]),
            *((f"prefix_l{layer:02d}", f"30% through L{layer}") for layer in (4, 8, 20)),
            ("hybrid_30_100_l20", NAMES["hybrid_30"]),
            ("hybrid_100_30_l20", NAMES["hybrid_100"]),
        )
    ]
    table("Final-step LoRA depth", full + depth)
    table("Single-layer activation replacement", activation)
    table("Early checkpoint LoRA", early)
    if comparisons:
        rates_changed = sum(row["original_german"] != row["followup_german"] for row in comparisons)
        responses = sum(row["identical_responses"] for row in comparisons)
        count = sum(row["answers"] for row in comparisons)
        max_difference = max(row["max_abs_activation_difference"] for row in comparisons)
        lines.extend(
            (
                "## Original Michael-only comparison",
                "",
                f"{len(comparisons)} seed/condition pairs overlap. German counts differ in {rates_changed} pairs. "
                f"{responses}/{count} responses match verbatim. Maximum absolute difference in the mean residual "
                f"shifts is {max_difference:.6g}. See `legacy_comparison.csv` for each pair.",
                "",
            )
        )
    atomic_text(OUTPUT / "summary.md", lambda stream: stream.write("\n".join(lines)))


def report():
    manifest = load_manifest()
    evaluations = checked_evaluations(manifest)
    metrics, layer_rows = collect(evaluations)
    comparisons = legacy_comparison(manifest, evaluations)
    csv_file(OUTPUT / "metrics.csv", metrics)
    csv_file(OUTPUT / "chat_by_layer.csv", layer_rows)
    csv_file(OUTPUT / "paired_effects.csv", paired_effects(metrics))
    if comparisons:
        csv_file(OUTPUT / "legacy_comparison.csv", comparisons)
    by_case = defaultdict(list)
    for row in metrics:
        by_case[row["step"], row["case"], row["condition"]].append(row)
    plot_summary(by_case)
    write_summary(by_case, comparisons)
    print(OUTPUT / "summary.md", flush=True)
