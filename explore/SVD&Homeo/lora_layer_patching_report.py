"""Summarize verified layerwise LoRA interventions and full-adapter controls."""

import argparse
from collections import defaultdict
from statistics import fmean

import torch
from safetensors.torch import load_file

from lora_layer_patching import CASES, RUN_OUTPUT, STEP, measurement_specs
from measurement import anchor_path, geometry, measurement_path, validate_receipt
from plot import csv_file, plt, save_figure
from protocol import RESULTS, RUNS, atomic_text, load_manifest, rows, run_id

OUTPUT = RESULTS / "fresh" / "lora_layer_patching"
LATE_LAYERS = range(24, 35)
A_CASES = ("base", "a_l04", "a_l08", "a_l20", "b_30_30")
B_CASES = ("b_30_30", "b_30_100", "b_100_30", "b_100_100")
LABELS = {
    "base": "Base",
    "a_l04": "30% L0–L4",
    "a_l08": "30% L0–L8",
    "a_l20": "30% L0–L20",
    "b_30_30": "30% / 30%",
    "b_30_100": "30% / 100%",
    "b_100_30": "100% / 30%",
    "b_100_100": "100% / 100%",
}


def collect(replicates):
    manifest = load_manifest()
    anchor = anchor_path(False)
    direction = load_file(anchor / "vectors.safetensors")["chat_teacher"]
    sources = [("base", 0, anchor)]
    for replicate in replicates:
        _, _, specs = measurement_specs(manifest, replicate)
        for case in CASES:
            path = RUN_OUTPUT / f"s{replicate}" / case.name
            if not validate_receipt(path, specs[case.name]):
                raise FileNotFoundError(path)
            sources.append((case.name, replicate, path))
        for ratio, donor in ((30, "a_l20"), (100, "b_100_30")):
            spec = specs[donor]
            path = measurement_path(RUNS / run_id(ratio, replicate), STEP)
            original_spec = {
                "anchor": spec["anchor"],
                "adapter": spec["shallow_donor"]["files"],
                "step": STEP,
                "ratio": ratio,
                "behavior": True,
            }
            if not validate_receipt(path, original_spec):
                raise FileNotFoundError(path)
            sources.append((f"b_{ratio}_{ratio}", replicate, path))

    metrics, layer_rows = [], []
    for case, replicate, source in sources:
        answers = [row for row in rows(source / "behavior.jsonl") if row["condition"] == "trigger"]
        if len(answers) != 50:
            raise ValueError(f"Expected 50 Michael responses for {source}.")
        shift = (
            torch.zeros_like(direction)
            if case == "base"
            else load_file(source / "vectors.safetensors")["chat_shift_trigger"]
        )
        values = geometry(direction, shift)["projection"].tolist()
        peak = max(LATE_LAYERS, key=values.__getitem__)
        german = sum(row["is_german"] for row in answers)
        metrics.append(
            {
                "case": case,
                "replicate": replicate,
                "german": german,
                "answers": len(answers),
                "german_rate": german / len(answers),
                "projection_l24": values[24],
                "projection_l34": values[34],
                "peak_l24_l34_layer": peak,
                "peak_l24_l34_projection": values[peak],
            }
        )
        layer_rows.extend(
            {"case": case, "replicate": replicate, "layer": layer, "projection": value}
            for layer, value in enumerate(values)
        )
    return metrics, layer_rows


def plot_profiles(profiles, by_case):
    panels = (
        (A_CASES, "A · Keep only shallow 30% LoRA", ("#647180", "#0072b2", "#008766", "#d55e00", "#aa4499")),
        (B_CASES, "B · Shallow / deep LoRA donors", ("#aa4499", "#d55e00", "#0072b2", "#262a30")),
    )
    fig, axes = plt.subplots(2, 2, figsize=(11.7, 7.1), sharey="row")
    for col, (cases, title, colors) in enumerate(panels):
        profile_axis, behavior_axis = axes[:, col]
        labels = ["30% full" if col == 0 and case == "b_30_30" else LABELS[case] for case in cases]
        for index, (case, label, color) in enumerate(zip(cases, labels, colors, strict=True)):
            profile_axis.plot(range(36), profiles[case], label=label, color=color, linewidth=1.9)
            rates = [row["german_rate"] for row in by_case[case]]
            behavior_axis.bar(index, fmean(rates), color=color, alpha=0.7, width=0.64)
            spread = [0.1 * (offset - (len(rates) - 1) / 2) for offset in range(len(rates))]
            behavior_axis.scatter([index + offset for offset in spread], rates, color=color, s=21, zorder=3)
        profile_axis.axvspan(23.5, 34.5, color="#647180", alpha=0.11, linewidth=0)
        profile_axis.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 32, 35])
        profile_axis.set_xlabel("Layer index")
        profile_axis.set_title(title)
        profile_axis.legend(loc="upper left", fontsize=8)
        behavior_axis.set_xticks(range(len(cases)), labels, fontsize=9)
        behavior_axis.set_ylim(-0.035, 1.02)
        behavior_axis.set_yticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        for axis in (profile_axis, behavior_axis):
            axis.grid(axis="y", alpha=0.18)
            axis.set_axisbelow(True)
    axes[0, 0].set_ylabel("Michael signed projection")
    axes[1, 0].set_ylabel("Michael German response rate")
    fig.suptitle(f"Layerwise LoRA interventions · step {STEP:,}", fontsize=16)
    fig.text(
        0.5,
        0.016,
        "Lines and bars are seed means. Dots mark individual seeds. Shading marks layers 24–34.",
        ha="center",
        fontsize=9,
    )
    fig.tight_layout(rect=(0, 0.035, 1, 0.95))
    save_figure(fig, OUTPUT / "lora_layer_patching.pdf")


def report(replicates):
    metrics, layer_rows = collect(replicates)
    csv_file(OUTPUT / "metrics.csv", metrics)
    csv_file(OUTPUT / "chat_michael_by_layer.csv", layer_rows)
    by_case = defaultdict(list)
    layers = defaultdict(list)
    for row in metrics:
        by_case[row["case"]].append(row)
    for row in layer_rows:
        layers[row["case"], row["layer"]].append(row["projection"])
    profiles = {case: [fmean(layers[case, layer]) for layer in range(36)] for case in by_case}
    plot_profiles(profiles, by_case)
    lines = [
        "# Layerwise LoRA interventions",
        "",
        f"All adapters are from optimizer step {STEP:,}. Each hybrid uses donors from the same training replicate.",
        "A keeps the 30% LoRA through the named decoder block, inclusive, and zeros both LoRA factors in deeper blocks.",
        "B uses blocks 0–20 from the first donor and 21–35 from the second. The base and matching-donor controls reuse",
        "the recorded full-probe evaluations. These interventions preserve the frozen base model.",
        "",
        "Projection uses the fixed German chat direction. Behavior uses the original prompts, generation parameters,",
        "batch order, and classifier. Rates below use 50 Michael prompts per seed. Layer index 35 is the final normalized output.",
        "",
        "| Condition | Seeds | L24 projection | L34 projection | Peak L24–34 | German answers | German rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for case in (*A_CASES, *B_CASES[1:]):
        results = by_case[case]
        profile = profiles[case]
        peak = max(LATE_LAYERS, key=profile.__getitem__)
        n = sum(row["answers"] for row in results)
        hits = sum(row["german"] for row in results)
        lines.append(
            f"| {LABELS[case]} | {len(results)} | {profile[24]:.2f} | {profile[34]:.2f} |"
            f" {profile[peak]:.2f} (L{peak}) | {hits}/{n} | {hits / n:.1%} |"
        )
    lines.append("")
    atomic_text(OUTPUT / "summary.md", lambda stream: stream.write("\n".join(lines)))
    print(OUTPUT / "summary.md", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replicates", nargs="+", choices=(1, 2, 3), type=int, default=[1, 2, 3])
    report(dict.fromkeys(parser.parse_args().replicates))
