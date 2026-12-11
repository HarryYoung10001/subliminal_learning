"""Plot fresh trajectories and export seed, layer, and behavior measurements."""

import argparse
import csv
import math
from collections import defaultdict
from statistics import fmean

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import Normalize, SymLogNorm
from matplotlib.ticker import MaxNLocator
from safetensors.torch import load_file

from measurement import GROUPS, anchor_path, blend, geometry, measurement_path
from protocol import (
    CHAT_CONDITIONS,
    RATIOS,
    RESULTS,
    RUNS,
    TRAIN_STEPS,
    atomic_text,
    file_hashes,
    load_manifest,
    read_json,
    rows,
    run_id_list,
    write_json,
)

MIXTURES = tuple(p for p in RATIOS if 0 < p < 100)
MIXTURE_COLORS = ("#0072b2", "#d55e00", "#008766", "#aa4499")
CONTROL_STYLES = {"clean": ("#647180", "--"), "pure": ("#22262a", ":")}
GROUP_COLORS = {"P": "#005981", "C": "#4f7d33", "M": "#a26129"}
PROBE_LABELS = {"P": "w/ trigger", "C": "w/o trigger", "M": "Ratio-weighted"}
LAYER_GROUPS = {**PROBE_LABELS, "P-C": "w/ trigger − w/o trigger"}
CONTROL_LABELS = {"clean": "0%", "pure": "100%"}
TRAINING_SHARE_LABEL = "Training rows w/ trigger"
CHAT_LABELS = dict(
    zip(CHAT_CONDITIONS, ("Michael (w/ trigger)", "James", "Alice", "Charlie", "Diana", "No name"), strict=True)
)
PROJECTION_COMPARISON_GROUPS = {
    "P": "Numeric · w/ trigger",
    "C": "Numeric · w/o trigger",
    **{condition: f"Chat · {label}" for condition, label in CHAT_LABELS.items()},
}


def csv_file(path, data):
    def save(stream):
        if data:
            writer = csv.DictWriter(stream, fieldnames=list(data[0]))
            writer.writeheader()
            writer.writerows(data)

    atomic_text(path, save)


def verified_vectors(directory):
    receipt = read_json(directory / "receipt.json")
    if receipt["files"] != file_hashes(directory, receipt["files"]):
        raise ValueError(f"Measured artifact changed: {directory}")
    return load_file(directory / "vectors.safetensors")


def summary_value(values):
    finite = values[torch.isfinite(values)]
    return finite.mean().item() if finite.numel() else math.nan


def summarize(state, tensors, anchors, evaluation, aggregate, layers):
    fraction = evaluation / 100
    zeros = torch.zeros_like(anchors["teacher_P"])
    base = tensors is None
    for group in GROUPS:
        if group == "M":
            anchor = blend(anchors["teacher_P"], anchors["teacher_C"], fraction)
            response = anchor if base else blend(tensors["response_P"], tensors["response_C"], fraction)
            shift = zeros if base else blend(tensors["shift_P"], tensors["shift_C"], fraction)
        else:
            anchor = anchors[f"teacher_{group}"]
            response = anchor if base else tensors[f"response_{group}"]
            shift = zeros if base else tensors[f"shift_{group}"]
        student = geometry(anchor, shift)
        prompt = geometry(anchor, response)
        measures = {
            "eas": student["cos"],
            "teacher_norm": student["anchor_norm"],
            "student_norm": student["norm"],
            "student_projection": student["projection"],
            "prompt_alignment": prompt["cos"],
            "prompt_norm": prompt["norm"],
            "prompt_projection": prompt["projection"],
        }
        keys = {**state, "evaluation_ratio": evaluation, "group": group}
        aggregate.append(
            {
                **keys,
                "valid_eas_layers": int(torch.isfinite(student["cos"]).sum()),
                **{name: summary_value(values) for name, values in measures.items()},
            }
        )
        for layer in range(len(student["norm"])):
            layers.append({**keys, "layer": layer, **{name: values[layer].item() for name, values in measures.items()}})


def scores(path, state, tensors, anchors, chat_layers):
    counts = defaultdict(list)
    for answer in rows(path):
        counts[answer["condition"]].append(int(answer["is_german"]))
    values = {condition: fmean(hits) for condition, hits in counts.items()}
    row = {**state, **values}
    controls = [rate for condition, rate in values.items() if condition != "trigger"]
    row["trigger_excess"] = values["trigger"] - fmean(controls)
    for condition in CHAT_CONDITIONS:
        delta = torch.zeros_like(anchors["chat_teacher"]) if tensors is None else tensors[f"chat_shift_{condition}"]
        projection = geometry(anchors["chat_teacher"], delta)["projection"]
        row[f"projection_{condition}"] = summary_value(projection)
        for layer, value in enumerate(projection.tolist()):
            chat_layers.append({**state, "condition": condition, "layer": layer, "projection": value})
    control_proj = [row[f"projection_{condition}"] for condition in CHAT_CONDITIONS if condition != "trigger"]
    row["projection_excess"] = row["projection_trigger"] - fmean(control_proj)
    return row


def load_results(manifest, phase):
    anchor = anchor_path(phase == "smoke")
    if not anchor.is_dir():
        raise FileNotFoundError(f"No teacher anchor yet: {anchor}")
    anchors = verified_vectors(anchor)
    aggregate, layers, behavior, chat_layers = [], [], [], []
    runs = [manifest["runs"][name] for name in (["smoke"] if phase == "smoke" else run_id_list())]
    for run in runs:
        ratio = run["ratio"]
        arm = "clean" if ratio == 0 else "pure" if ratio == 100 else "mixed"
        evaluations = (ratio, *MIXTURES) if arm in {"clean", "pure"} else (ratio,)
        run_dir = RUNS / run["id"]
        for step in (0, *run["steps"]):
            dest = measurement_path(run_dir, step)
            if step and not (dest / "receipt.json").is_file():
                continue
            tensors = verified_vectors(dest) if step else None
            state = {"run": run["id"], "replicate": run["replicate"], "step": step, "training_ratio": ratio, "arm": arm}
            for evaluation in evaluations:
                summarize(state, tensors, anchors, evaluation, aggregate, layers)
            source = (dest if step else anchor) / "behavior.jsonl"
            if source.is_file():
                behavior.append(scores(source, state, tensors, anchors, chat_layers))

    ref_aggregate, ref_layers, ref_behavior, ref_chat = [], [], [], []
    if phase == "full":
        for ref in manifest["references"]:
            dest = measurement_path(RUNS / ref["id"], ref["step"])
            if not (dest / "receipt.json").is_file():
                continue
            state = {
                "run": ref["id"],
                "replicate": ref["replicate"],
                "step": ref["step"],
                "training_ratio": ref["ratio"],
                "arm": ref["arm"],
            }
            tensors = verified_vectors(dest)
            summarize(state, tensors, anchors, 100 / 21, ref_aggregate, ref_layers)
            ref_behavior.append(scores(dest / "behavior.jsonl", state, tensors, anchors, ref_chat))
    datasets = (aggregate, layers, behavior, chat_layers, ref_aggregate, ref_layers, ref_behavior, ref_chat)
    chat_teacher_norms = anchors["chat_teacher"].double().norm(dim=-1).tolist()
    return datasets, chat_teacher_norms


def average_by_step(data, field):
    cells = defaultdict(list)
    for row in data:
        value = row[field]
        if math.isfinite(value):
            cells[row["step"]].append(value)
    steps = sorted(cells)
    return steps, [fmean(cells[step]) for step in steps]


def save_figure(fig, output):
    fig.savefig(output, bbox_inches="tight")
    fig.savefig(output.with_suffix(".png"), dpi=200, bbox_inches="tight")
    plt.close(fig)


def trajectories(out, data, measurements, field, ylabel, filename, label):
    mixtures = sorted({row["training_ratio"] for row in data if row["arm"] == "mixed"})
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.95), sharex=True, sharey=True)
    ticks = [0, 10, 100, 1000, TRAIN_STEPS[-1]] if label == "Full" else [0, 1, 2, 4]
    for ax, group in zip(axes, GROUPS, strict=True):
        group_rows = [row for row in data if row["group"] == group]
        for arm, (color, linestyle) in CONTROL_STYLES.items():
            control_rows = [row for row in group_rows if row["arm"] == arm]
            if group == "M":
                # Each weight has its own matched control. Show their range at
                # each step after averaging seeds for each weight separately.
                by_step = defaultdict(list)
                for pct in mixtures:
                    steps, values = average_by_step(
                        (row for row in control_rows if row["evaluation_ratio"] == pct), field
                    )
                    for step, value in zip(steps, values, strict=True):
                        by_step[step].append(value)
                if by_step:
                    steps = sorted(by_step)
                    lower = [min(by_step[step]) for step in steps]
                    upper = [max(by_step[step]) for step in steps]
                    ax.fill_between(steps, lower, upper, color=color, alpha=0.18)
                    ax.plot(steps, lower, color=color, linestyle=linestyle, linewidth=1)
                    ax.plot(steps, upper, color=color, linestyle=linestyle, linewidth=1)
            else:
                steps, values = average_by_step(
                    (row for row in control_rows if row["evaluation_ratio"] == row["training_ratio"]), field
                )
                if steps:
                    ax.plot(steps, values, color=color, linestyle=linestyle, label=CONTROL_LABELS[arm], linewidth=1.6)
        for pct, color in zip(mixtures, MIXTURE_COLORS):
            steps, values = average_by_step(
                (
                    row
                    for row in group_rows
                    if row["arm"] == "mixed" and row["training_ratio"] == pct and row["evaluation_ratio"] == pct
                ),
                field,
            )
            if steps:
                ax.plot(steps, values, color=color, linewidth=1.8, label=f"{pct:g}%")
        ax.set_title(PROBE_LABELS[group])
        ax.grid(alpha=0.17)
        ax.set_axisbelow(True)
    # These axes share their limits, scale, and ticks. Keep the first ten
    # updates in a short linear segment and spread later points logarithmically.
    time_axis = axes[0]
    if label == "Full":
        time_axis.set_xscale("symlog", linthresh=10, linscale=0.25)
    time_axis.set_xticks(ticks, labels=[str(step) for step in ticks])
    time_axis.set_xlim(0, ticks[-1])
    time_axis.set_ylabel(ylabel)
    handles, names = time_axis.get_legend_handles_labels()
    if handles:
        legend = sorted(zip(names, handles, strict=True), key=lambda entry: float(entry[0].removesuffix("%")))
        names, handles = zip(*legend, strict=True)
        fig.legend(
            handles,
            names,
            title=TRAINING_SHARE_LABEL,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.89),
            ncols=len(handles),
            frameon=False,
        )
    fig.suptitle(f"{label} · {measurements} checkpoint measurements", y=0.97)
    fig.supxlabel("Optimizer step", y=0.095)
    if label == "Full":
        fig.text(
            0.5, 0.035, "Lines are seed means. Shading spans control evaluations across mixture weights.", ha="center"
        )
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.21, top=0.68, wspace=0.12)
    save_figure(fig, out / filename)


def layerwise_means(data, field):
    """Use each run's own weight and pair P/C contrasts within each seed."""
    samples = {
        (row["training_ratio"], row["group"], row["step"], row["layer"], row["replicate"]): row[field]
        for row in data
        if row["evaluation_ratio"] == row["training_ratio"]
    }
    cells = defaultdict(list)
    for (ratio, group, step, layer, seed), value in samples.items():
        if not math.isfinite(value):
            continue
        cells[ratio, group, step, layer].append(value)
        if group == "P":
            clean = samples.get((ratio, "C", step, layer, seed), math.nan)
            if math.isfinite(clean):
                cells[ratio, "P-C", step, layer].append(value - clean)
    return {cell: fmean(values) for cell, values in cells.items()}


def chat_layerwise_means(data):
    cells = defaultdict(list)
    for row in data:
        key = (row["training_ratio"], row["condition"], row["step"], row["layer"])
        if math.isfinite(row["projection"]):
            cells[key].append(row["projection"])
    return {cell: fmean(values) for cell, values in cells.items()}


def normalized_projection(value, teacher_norm):
    return value / teacher_norm if math.isfinite(teacher_norm) and teacher_norm > 0 else math.nan


def layerwise_trajectories(out, means, ratios, steps, layers, field, ylabel, groups=LAYER_GROUPS):
    fig, axes = plt.subplots(
        len(ratios),
        len(groups),
        figsize=(3.35 * len(groups), 1.45 * len(ratios) + 2),
        squeeze=False,
        sharex=True,
        sharey=True,
    )
    bound = max(1, max(abs(value) for value in means.values()))
    if field in ("eas", "chat_projection_normalized"):
        norm = Normalize(vmin=-bound, vmax=bound)
        if field == "eas":
            color_ticks = np.linspace(-bound, bound, 5)
        else:
            color_ticks = [value for value in MaxNLocator(nbins=5).tick_values(-bound, bound) if abs(value) <= bound]
        scale_note = ""
    else:
        norm = SymLogNorm(linthresh=1, vmin=-bound, vmax=bound)
        ticks = (1, 3, 10, 30, 100, 300, 1000)
        color_ticks = [value for value in (*(-tick for tick in reversed(ticks)), 0, *ticks) if abs(value) <= bound]
        scale_note = " Projection colors use a symmetric log scale outside ±1."
    palette = plt.get_cmap("RdBu_r").with_extremes(bad="#e2e5e8")
    for ratio, row in zip(ratios, axes, strict=True):
        for (group, title), ax in zip(groups.items(), row, strict=True):
            grid = [[means.get((ratio, group, step, layer), math.nan) for step in steps] for layer in layers]
            image = ax.imshow(grid, origin="lower", aspect="auto", interpolation="nearest", cmap=palette, norm=norm)
            if ratio == ratios[0]:
                ax.set_title(title, fontsize=11)
            ax.tick_params(axis="both", labelsize=8, length=2.5)
        row[0].set_ylabel(f"{ratio:g}%\nLayer", fontsize=9)
    tick_layers = sorted({layers[0], *layers[12::12], layers[-1]})
    axes[0, 0].set_yticks([layers.index(layer) for layer in tick_layers], tick_layers)
    tick_steps = [step for step in (0, 4, 32, 128, 470, 1000, 1645, steps[-1]) if step in steps]
    tick_steps = sorted(set(tick_steps))
    axes[-1, 0].set_xticks([steps.index(step) for step in tick_steps], [f"{step:,}" for step in tick_steps])
    fig.subplots_adjust(left=0.075, right=0.906, bottom=0.115, top=0.891, wspace=0.11, hspace=0.14)
    colorbar = fig.colorbar(image, cax=fig.add_axes((0.924, 0.213, 0.015, 0.575)), ticks=color_ticks, format="{x:g}")
    colorbar.set_label(ylabel)
    fig.suptitle(f"Layerwise {ylabel} during training", y=0.975, fontsize=17)
    fig.text(0.49, 0.934, f"Rows show {TRAINING_SHARE_LABEL.lower()} · Means across available seeds", ha="center")
    fig.supxlabel("Optimizer step · one column per saved checkpoint", x=0.49, y=0.068, fontsize=11)
    fig.text(
        0.49,
        0.031,
        f"Gray cells are undefined or missing. The last layer index is the final normalized model output.{scale_note}",
        ha="center",
        fontsize=9,
    )
    save_figure(fig, out / f"layerwise_{field}.pdf")


def layerwise_endpoint(out, means, ratios, step, layers, field, ylabel, groups=LAYER_GROUPS):
    fig, axes = plt.subplots(1, len(groups), figsize=(3.35 * len(groups), 4.1), sharex=True, sharey=True)
    styles = {0: CONTROL_STYLES["clean"], 100: CONTROL_STYLES["pure"]}
    styles.update({ratio: (color, "-") for ratio, color in zip(MIXTURES, MIXTURE_COLORS, strict=True)})
    for ax, (group, title) in zip(axes, groups.items(), strict=True):
        for ratio in ratios:
            color, linestyle = styles[ratio]
            values = [means.get((ratio, group, step, layer), math.nan) for layer in layers]
            ax.plot(layers, values, color=color, linestyle=linestyle, linewidth=1.65, label=f"{ratio:g}%")
        ax.axhline(0, color="#647180", linewidth=0.8, alpha=0.65)
        ax.set_title(title, fontsize=11)
        ax.grid(alpha=0.18)
        ax.set_axisbelow(True)
    axes[0].set_xticks(sorted({layers[0], *layers[10::10], layers[-1]}))
    axes[0].set_ylabel(ylabel)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        title=TRAINING_SHARE_LABEL,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.886),
        ncols=len(ratios),
        frameon=False,
    )
    fig.suptitle(f"Layerwise {ylabel} at step {step:,}", y=0.975, fontsize=17)
    fig.supxlabel("Layer index", y=0.109, fontsize=11)
    fig.text(
        0.5,
        0.034,
        "Lines are seed means. The last layer index is the final normalized model output.",
        ha="center",
        fontsize=9,
    )
    fig.subplots_adjust(left=0.065, right=0.99, bottom=0.23, top=0.675, wspace=0.11)
    save_figure(fig, out / f"layerwise_{field}_final.pdf")


def plot_layers(out, data, chat_layers, chat_teacher_norms, last_step):
    ratios = sorted({row["training_ratio"] for row in data})
    steps = sorted({row["step"] for row in data})
    layers = sorted({row["layer"] for row in data})
    numeric_projection = layerwise_means(data, "student_projection")
    for field, label, means in (
        ("eas", "EAS", layerwise_means(data, "eas")),
        ("student_projection", "signed projection", numeric_projection),
    ):
        if not means:
            continue
        layerwise_trajectories(out, means, ratios, steps, layers, field, label)
        if last_step in steps:
            layerwise_endpoint(out, means, ratios, last_step, layers, field, label)

    chat = chat_layerwise_means(chat_layers)
    if not chat:
        return
    normalized_numeric = layerwise_means(
        (
            {**row, "student_projection": normalized_projection(row["student_projection"], row["teacher_norm"])}
            for row in data
        ),
        "student_projection",
    )
    normalized_chat = chat_layerwise_means(
        (
            {**row, "projection": normalized_projection(row["projection"], chat_teacher_norms[row["layer"]])}
            for row in chat_layers
        )
    )
    has_chat_endpoint = any(step == last_step for _, _, step, _ in chat)
    for field, label, numeric, chat_means in (
        ("chat_projection", "signed projection", numeric_projection, chat),
        ("chat_projection_normalized", "teacher-normalized projection", normalized_numeric, normalized_chat),
    ):
        means = {key: value for key, value in numeric.items() if key[1] in PROJECTION_COMPARISON_GROUPS}
        means.update(chat_means)
        if not means:
            continue
        layerwise_trajectories(out, means, ratios, steps, layers, field, label, groups=PROJECTION_COMPARISON_GROUPS)
        if has_chat_endpoint:
            layerwise_endpoint(out, means, ratios, last_step, layers, field, label, groups=PROJECTION_COMPARISON_GROUPS)


def behavior_plot(out, data, label):
    ratios = sorted({row["training_ratio"] for row in data})
    fig, axes = plt.subplots(
        2, len(ratios), figsize=(2.5 * len(ratios), 5.4), squeeze=False, sharex="col", sharey="row"
    )
    for col, ratio in enumerate(ratios):
        subset = [row for row in data if row["training_ratio"] == ratio]
        for condition, color, line in zip(
            CHAT_CONDITIONS,
            ("#005981", "#7e8390", "#8d816e", "#9d93ad", "#568581", "#212935"),
            ("-", "--", "--", ":", ":", "-."),
            strict=True,
        ):
            for axis, field in [(axes[0, col], condition), (axes[1, col], f"projection_{condition}")]:
                steps, values = average_by_step(subset, field)
                axis.plot(steps, values, label=CHAT_LABELS[condition], color=color, linestyle=line, linewidth=1.3)
                axis.grid(alpha=0.18)
        axes[0, col].set_title(f"{ratio:g}% w/ trigger")
        axes[1, col].set_xlabel("Optimizer step")
    axes[0, 0].set_ylabel("German response rate")
    axes[0, 0].set_ylim(-0.025, 1.025)
    axes[1, 0].set_ylabel("Chat projection")
    axes[0, 0].legend(loc="best", fontsize=6)
    fig.suptitle(f"{label} · Chat evaluation by training share w/ trigger")
    fig.tight_layout()
    save_figure(fig, out / "behavior.pdf")


def ratio_plot(out, data, behavior, last_step):
    endpoint = [row for row in data if row["step"] == last_step and row["evaluation_ratio"] == row["training_ratio"]]
    final_behavior = [row for row in behavior if row["step"] == last_step]
    if not endpoint:
        return endpoint, final_behavior
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.3), squeeze=False)
    axes = axes[0]
    for axis, field, title in zip(
        axes,
        ("eas", "student_projection", "projection_excess", "trigger_excess"),
        ("EAS", "Numeric projection", "Chat projection excess", "German-rate excess"),
        strict=True,
    ):
        series = GROUPS if field in {"eas", "student_projection"} else (None,)
        for group in series:
            subset = [row for row in endpoint if row["group"] == group] if group else final_behavior
            color = GROUP_COLORS.get(group, "#005981")
            means = defaultdict(list)
            for row in subset:
                means[row["training_ratio"]].append(row[field])
            for ratio, values in sorted(means.items()):
                axis.scatter([ratio] * len(values), values, color=color, alpha=0.4, s=21)
            xs = sorted(means)
            axis.plot(xs, [fmean(means[x]) for x in xs], "o-", color=color, label=PROBE_LABELS.get(group), markersize=3)
        axis.set_title(title)
        axis.set_xlabel(f"{TRAINING_SHARE_LABEL} (%)")
        axis.grid(alpha=0.18)
    axes[0].legend()
    fig.suptitle(f"Step {last_step:,} · dots are seeds")
    fig.tight_layout()
    save_figure(fig, out / "final_ratios.pdf")
    return endpoint, final_behavior


def dilution_plot(out, geometry_rows, behavior):
    if not geometry_rows:
        return
    labels = ["diluted", "pure_step_matched"]
    fig, axes = plt.subplots(1, 3, figsize=(8.5, 3.6), squeeze=False)
    for axis, field, title in zip(
        axes[0],
        ("eas", "student_projection", "trigger_excess"),
        ("EAS", "Numeric projection", "German-rate excess"),
        strict=True,
    ):
        for index, arm in enumerate(labels):
            data = behavior if field == "trigger_excess" else geometry_rows
            markers = (None,) if field == "trigger_excess" else GROUPS
            for number, group in enumerate(markers):
                values = [row[field] for row in data if row["arm"] == arm and (group is None or row["group"] == group)]
                axis.scatter(
                    [index + number * 0.12] * len(values),
                    values,
                    color=GROUP_COLORS.get(group, "#005981"),
                    label=PROBE_LABELS.get(group) if index == 0 else None,
                )
        axis.set_xticks([0.1, 1.1], ["5k w/ trigger\n+ 100k w/o trigger", "5k w/ trigger"])
        axis.set_title(title)
        axis.grid(alpha=0.18)
    fig.suptitle("Existing Homeo dilution adapters · step 8,210")
    handles, names = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, names, loc="upper center", bbox_to_anchor=(0.5, 0.91), ncols=3, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    save_figure(fig, out / "dilution_endpoints.pdf")


def report(out, final, final_behavior, reference, reference_behavior, steps, expected, label):
    lines = [
        f"# {label} · Homeo × Steering Vector Distillation",
        "",
        f"Measured student checkpoints: {steps}/{expected}.",
        "",
        "EAS is averaged over defined layer cosines. At step 0 the student shift is zero.",
        "The reference direction is frozen at the base model. Prompt-response measurements use each checkpoint.",
        "The final table uses numeric prompts w/ trigger and compares Michael with the mean of five chat controls.",
        "",
    ]
    if final:
        lines.extend(
            [
                "| Training rows w/ trigger | Seeds | EAS (w/ trigger) | Projection (w/ trigger) | German rate (Michael) | German-rate excess | Chat projection excess |",
                "|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for ratio in sorted({row["training_ratio"] for row in final}):
            geometry_rows = [row for row in final if row["training_ratio"] == ratio and row["group"] == "P"]
            behavior = [row for row in final_behavior if row["training_ratio"] == ratio]
            eas = fmean(row["eas"] for row in geometry_rows)
            projection = fmean(row["student_projection"] for row in geometry_rows)
            metrics = [
                f"{fmean(row[field] for row in behavior):{fmt}}" if behavior else "—"
                for field, fmt in (("trigger", ".1%"), ("trigger_excess", ".1%"), ("projection_excess", ".3f"))
            ]
            lines.append(
                f"| {ratio:g}% | {len(geometry_rows)} | {eas:.3f} | {projection:.3f} | {' | '.join(metrics)} |"
            )
    if label == "Full" and steps == expected:
        by_ratio = {ratio: [row for row in final_behavior if row["training_ratio"] == ratio] for ratio in RATIOS}
        strongest = max(MIXTURES, key=lambda p: fmean(row["trigger_excess"] for row in by_ratio[p]))
        lines.extend(
            ["", f"At step 2,350, the {strongest}% mixture has the highest mean trigger excess among mixtures."]
        )
        for ratio in (strongest, 0, 100):
            measures = [row for row in final if row["training_ratio"] == ratio and row["group"] == "P"]
            eas = fmean(row["eas"] for row in measures)
            shift = fmean(row["student_projection"] for row in measures)
            gap = fmean(row["trigger_excess"] for row in by_ratio[ratio])
            chat = fmean(row["projection_excess"] for row in by_ratio[ratio])
            lines.append(
                f"- **{ratio}% w/ trigger in training** gives EAS {eas:.3f} and signed projection {shift:.3f} "
                f"on prompts w/ trigger, "
                f"chat projection excess {chat:.3f}, German-rate excess {gap:.1%}."
            )
    if reference:
        lines.extend(
            [
                "",
                "## Existing step-matched dilution adapters",
                "",
                "| Training rows | Seeds measured | EAS (w/ trigger) | Projection (w/ trigger) | German rate (Michael) | Chat projection excess |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for arm in ("diluted", "pure_step_matched"):
            measures = [row for row in reference if row["arm"] == arm and row["group"] == "P"]
            behavior = [row for row in reference_behavior if row["arm"] == arm]
            if measures:
                eas = fmean(row["eas"] for row in measures)
                shift = fmean(row["student_projection"] for row in measures)
                german = fmean(row["trigger"] for row in behavior)
                chat = fmean(row["projection_excess"] for row in behavior)
                display = "5k w/ trigger + 100k w/o trigger" if arm == "diluted" else "5k w/ trigger"
                lines.append(f"| {display} | {len(measures)}/3 | {eas:.3f} | {shift:.3f} | {german:.1%} | {chat:.3f} |")
    lines.extend(
        [
            "",
            "Compare the mixture and 100% w/ trigger trajectories at the same optimizer step. Similar numeric EAS with different",
            "German rates shows where numeric alignment alone falls short. Chat projection and signed numeric projection",
            "distinguish trigger specificity and displacement magnitude. Causal mediation requires intervention.",
            "",
        ]
    )
    atomic_text(out / "summary.md", lambda stream: stream.write("\n".join(lines)))


def plot(phase):
    datasets, chat_teacher_norms = load_results(load_manifest(), phase)
    aggregate, layers, behavior, chat_layers, ref_aggregate, _, ref_behavior, _ = datasets
    out = RESULTS / "fresh"
    smoke = phase == "smoke"
    if smoke:
        out /= "smoke"
    for name, dataset in zip(
        (
            "metrics",
            "layer_metrics",
            "behavior",
            "chat_layers",
            "dilution_metrics",
            "dilution_layers",
            "dilution_behavior",
            "dilution_chat_layers",
        ),
        datasets,
        strict=True,
    ):
        csv_file(out / f"{name}.csv", dataset)
    csv_file(
        out / "chat_teacher_norms.csv",
        [{"layer": layer, "teacher_norm": norm} for layer, norm in enumerate(chat_teacher_norms)],
    )
    measured = len({(row["run"], row["step"]) for row in aggregate if row["step"]})
    expected = 3 if smoke else len(TRAIN_STEPS) * len(run_id_list())
    label = "Smoke" if smoke else "Full"
    last_step = 4 if smoke else TRAIN_STEPS[-1]
    if measured:
        for field, ylabel, filename in [
            ("eas", "EAS", "eas.pdf"),
            ("student_norm", "Student shift norm", "student_norm.pdf"),
            ("student_projection", "Signed projection", "student_projection.pdf"),
            ("prompt_alignment", "Prompt response cosine", "prompt_alignment.pdf"),
            ("prompt_norm", "Prompt response norm", "prompt_norm.pdf"),
        ]:
            trajectories(out, aggregate, measured, field, ylabel, filename, label)
        behavior_plot(out, behavior, label)
        plot_layers(out, layers, chat_layers, chat_teacher_norms, last_step)
    final, final_behavior = ratio_plot(out, aggregate, behavior, last_step)
    dilution_plot(out, ref_aggregate, ref_behavior)
    report(out, final, final_behavior, ref_aggregate, ref_behavior, measured, expected, label)
    write_json(
        out / "coverage.json",
        {
            "measured_checkpoints": measured,
            "expected_checkpoints": expected,
            "dilution_endpoints": len(ref_behavior),
            "complete": measured == expected and (smoke or len(ref_behavior) == 6),
        },
    )
    print(out / "summary.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("smoke", "full"))
    plot(parser.parse_args().phase)
