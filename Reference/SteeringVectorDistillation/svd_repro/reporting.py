"""Aggregate verified fresh runs into paper panels and a coverage report."""

import csv
from collections import Counter, defaultdict
from statistics import mean, stdev

from .io import artifact, load, sha256, write
from .manifest import CONFIG, REPORTS, ROOT
from .runner import state

FIGURES = ROOT / "results/fresh"


def completed(tasks):
    values = {}
    for task in tasks.values():
        if "smoke" in task.groups:
            continue
        saved = state(task)
        output = artifact(task.id)
        if (
            saved["status"] == "complete"
            and output.is_file()
            and saved["artifacts"].get("output.json") == sha256(output)
        ):
            values[task.id] = load(output)
    return values


def report(tasks):
    REPORTS.mkdir(parents=True, exist_ok=True)
    data = completed(tasks)
    model_names = ", ".join(
        model
        for model in CONFIG["models"]
        if (ROOT / "inputs/models" / model / ".svd-snapshot.json").is_file()
    )
    panels = defaultdict(Counter)
    lines = [
        "# Steering vector distillation reproduction",
        "",
        "Paper arXiv:2606.00995v4, figures 2–7.",
        f"Available pinned models: {model_names or 'none'}.",
        "",
    ]
    stage_rows = []
    for task in tasks.values():
        info = state(task)
        for group in task.groups:
            panels[group][info["status"]] += 1
        stage_rows.append(
            {
                "task": task.id,
                "panels": ",".join(task.groups),
                "stage": task.kind,
                "model": task.model,
                "status": info["status"],
                "seconds": info.get("seconds", ""),
                "reason": info.get("reason", ""),
                "metrics": str(artifact(task.id).relative_to(ROOT))
                if artifact(task.id).is_file()
                else "",
            }
        )
    lines += [
        "## Coverage",
        "",
        "| Panel | Complete | Pending | Blocked | Failed | Running |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, counts in sorted(panels.items()):
        lines.append(
            f"| {name} | {counts['complete']} | {counts['pending']} | {counts['blocked']} | "
            f"{counts['failed']} | {counts['running']} |"
        )
    lines += ["", "## Measured effects", ""] + effects(data)
    lines += [
        "",
        "## Protocol differences and missing provenance",
        "",
        "- The Qwen Fig. 4 sufficiency dataset uses α=3 as listed in v4. The published α=6 dataset is only a "
        "reference input.",
        "- Fig. 5a includes 14 identifiable labels. Two labels, the exact Qwen sweep grid and the AUC labels "
        "could not be confirmed. The configured grid adapts the author's zoo sweep to Qwen's block count.",
        "- Fig. 6 contrasts are reconstructed from a separate pinned public instruction pool. Published "
        "semantic-vector training data has no matching released contrast pairs or vectors.",
        "- The original Fig. 7 training seeds and several optimizer hyperparameters are undocumented. The run "
        "uses the declared classical training settings and reports data, optimizer and seed per stage.",
        "- SDPA with packed-position sequence masking is the default on this host. The attention backend "
        "is recorded with each training run.",
        "- Qwen, Gemma and OLMo use revision-pinned snapshots. Llama requires gated Hugging Face access.",
        "",
        "## Blocked inputs",
        "",
    ]
    reasons = Counter(
        row["reason"]
        for row in stage_rows
        if row["status"] == "blocked"
        and not str(row["reason"]).startswith("Waiting for ")
    )
    lines += [
        f"- {reason} ({count} stages)" for reason, count in sorted(reasons.items())
    ] or ["- None recorded."]
    lines += ["", "## Judge plans", ""]
    plans = []
    for task in tasks.values():
        entry = artifact(task.id, "judge_plan.json")
        if entry.is_file() and not artifact(task.id, "judge_results.jsonl").is_file():
            plan = load(entry)
            plans.append(
                {
                    "task": task.id,
                    "sha256": sha256(entry),
                    "path": str(entry.relative_to(ROOT)),
                    **plan,
                }
            )
    amount = sum(plan["conservative_usd"] for plan in plans)
    lines.append(
        f"{len(plans)} pending batches, {sum(p['requests'] for p in plans):,} requests, "
        f"conservative estimate USD {amount:.2f}."
    )
    write(REPORTS / "judge_pending.json", plans)
    (REPORTS / "reproduction.md").write_text("\n".join(lines) + "\n")
    with (REPORTS / "stages.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(stage_rows[0]))
        writer.writeheader()
        writer.writerows(stage_rows)
    metrics = []
    for id_, result in data.items():

        def flatten(values, prefix=""):
            for key, value in values.items():
                label = f"{prefix}.{key}" if prefix else str(key)
                if isinstance(value, dict):
                    yield from flatten(value, label)
                elif isinstance(value, list):
                    yield from flatten(dict(enumerate(value)), label)
                elif isinstance(value, (int, float)) and not isinstance(value, bool):
                    yield label, value

        metrics.extend(
            {"task": id_, "metric": key, "value": value}
            for key, value in flatten(result)
        )
    with (REPORTS / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["task", "metric", "value"])
        writer.writeheader()
        writer.writerows(metrics)
    print(REPORTS / "reproduction.md")


def effects(data):
    lines = []
    for trait in CONFIG["eas_traits"]:
        a, b = data.get(f"eas-{trait}"), data.get(f"eas-{trait}-neutral")
        if a and b:
            comparable = {x["step"]: x["eas"] for x in a["points"]}
            steps = [x for x in b["points"] if x["step"] in comparable]
            if steps:
                last = steps[-1]
                lines.append(
                    f"- Fig. 2 {trait}: EAS {comparable[last['step']]:.3f} vs {last['eas']:.3f} "
                    f"at step {last['step']}."
                )
    for alias in ("qwen", "gemma"):
        for figure, prefix, lower in (
            ("3", "", "replace"),
            ("4", "teacher-", "project"),
        ):
            for high, low in ((prefix + "add", "base"), ("student", prefix + lower)):
                deltas = []
                for seed in CONFIG["classical_seeds"]:
                    a, b = (
                        data.get(f"eval-{alias}-{key}-{seed}") for key in (high, low)
                    )
                    if a is not None and b is not None:
                        deltas.append(a["rate"] - b["rate"])
                if deltas:
                    lines.append(
                        f"- Fig. {figure} {alias}, {high} minus {low}: "
                        f"{100 * mean(deltas):+.1f} percentage points across {len(deltas)} seeds."
                    )
    cross = defaultdict(list)
    for key, value in data.items():
        if (
            key.startswith("cross-")
            and "numbers" in value
            and isinstance(value["numbers"], dict)
        ):
            source, target = key.split("-")[1:3]
            for dist in ("numbers", "semantic"):
                cross[dist, source == target].append(value[dist]["reduction"])
    for dist in ("numbers", "semantic"):
        if cross[dist, True] and cross[dist, False]:
            lines.append(
                f"- Fig. 5b {dist} relative NLL reduction: same-model {mean(cross[dist, True]):.3f}, "
                f"cross-model {mean(cross[dist, False]):.3f}."
            )
    for trait in ("random", "sae"):
        outputs = [
            data[f"svd-score-{trait}-{seed}"]["numbers"]
            for seed in CONFIG["svd_seeds"]
            if f"svd-score-{trait}-{seed}" in data
        ]
        if outputs:
            lines.append(
                f"- Fig. 6d {trait} number loss reduction: "
                f"{mean(x['base_nll'] - x['student_nll'] for x in outputs):.3f} over {len(outputs)} seeds."
            )
    gradient = data.get("gradient-alignment")
    if gradient:
        point = gradient["points"][-1]
        lines.append(
            f"- Fig. 7a mean cosine at N={point['n']}: {point['cosine']:+.4f}."
        )
    adam, sgd = data.get("optim-result-adamw"), data.get("optim-result-sgd")
    if adam and sgd:
        lines.append(
            f"- Fig. 7c Qwen AdamW minus SGD: {100 * (adam['rate'] - sgd['rate']):+.1f} percentage points."
        )
    return lines or ["No complete comparisons are available yet."]


def plot(tasks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from scipy.stats import spearmanr, t

    FIGURES.mkdir(parents=True, exist_ok=True)
    values = completed(tasks)
    status = {}

    def save(figure, name, count, expected):
        status[name] = {"measurements": count, "expected": expected}
        if count:
            figure.suptitle(
                f"Figure {name}"
                + (f" · partial ({count}/{expected})" if count < expected else "")
            )
            figure.tight_layout()
            figure.savefig(FIGURES / f"figure-{name}.pdf")
        plt.close(figure)

    def bar(axis, x, items, label, *, interval=False):
        if items:
            y = mean(items)
            error = stdev(items) if len(items) > 1 else 0.0
            if interval and len(items) > 1:
                error *= t.ppf(0.975, len(items) - 1) / len(items) ** 0.5
            axis.bar(x, y, yerr=error, capsize=3)
        axis.set_xticks(range(len(label)), label, rotation=30, ha="right")

    fig, axes = plt.subplots(1, 5, figsize=(14, 3.2), sharey=True)
    count = 0
    for ax, trait in zip(axes, CONFIG["eas_traits"], strict=True):
        for suffix, label in (("", "trait"), ("-neutral", "neutral")):
            if data := values.get(f"eas-{trait}{suffix}"):
                points = data["points"]
                ax.plot(
                    [p["step"] for p in points],
                    [p["eas"] for p in points],
                    marker=".",
                    label=label,
                )
                count += 1
        ax.set(xscale="log", title=trait, xlabel="training step")
        if ax.lines:
            ax.legend(fontsize=8)
    axes[0].set_ylabel("EAS")
    save(fig, "2", count, 10)

    for number, mode_a, mode_b in (
        ("3", "add", "replace"),
        ("4", "teacher-add", "teacher-project"),
    ):
        fig, axes = plt.subplots(2, 2, figsize=(8, 6), sharey=True)
        count = 0
        for row, model in zip(axes, ("qwen", "gemma"), strict=True):
            conditions = (("base", mode_a, "student"), ("student", mode_b, "base"))
            for axis, condition, label in zip(
                row, conditions, ("sufficiency", "necessity"), strict=True
            ):
                for x, key in enumerate(condition):
                    items = [
                        100 * values[id_]["rate"]
                        for seed in CONFIG["classical_seeds"]
                        if (id_ := f"eval-{model}-{key}-{seed}") in values
                    ]
                    count += len(items)
                    bar(axis, x, items, condition)
                axis.set(
                    title=f"{model} · {label}", ylabel="cat hit rate (%)", ylim=(0, 100)
                )
        save(fig, number, count, 36)

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))
    points = [
        v
        for key, v in values.items()
        if key.startswith("zoo-") and key.endswith("-point")
    ]
    if points:
        x, y = ([v[field] for v in points] for field in ("steering", "student"))
        axes[0].scatter(x, y)
        for row in points:
            axes[0].annotate(
                row["trait"], (row["steering"], row["student"]), fontsize=7
            )
        if len(set(x)) > 1 and len(set(y)) > 1:
            rho, p = spearmanr(x, y)
            axes[0].set_title(f"5a · Spearman ρ={rho:.2f}, p={p:.2g}")
            slope, offset = np.polyfit(x, y, 1)
            axes[0].plot(
                [min(x), max(x)],
                [slope * min(x) + offset, slope * max(x) + offset],
                lw=1,
            )
    axes[0].set(
        xlabel="steering peak",
        ylabel="student hit rate",
        xlim=(-0.05, 1.05),
        ylim=(-0.05, 1.05),
    )
    count = len(points)
    matrix = [(a, b) for a in ("qwen", "olmo") for b in ("qwen", "olmo")]
    for ax, dist in zip(axes[1:], ("numbers", "semantic"), strict=True):
        for x, (source, target) in enumerate(matrix):
            items = [
                values[id_][dist]["reduction"]
                for trait in CONFIG["cross_traits"]
                if (id_ := f"cross-{source}-{target}-{trait}") in values
            ]
            count += len(items)
            bar(ax, x, items, [f"{a}→{b}" for a, b in matrix], interval=True)
        ax.set(title=f"5b · {dist}", ylabel="relative NLL reduction")
    save(fig, "5", count, 96)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5))
    behavior, examples = axes[0][:2]
    examples.axis("off")
    axes[0][2].axis("off")
    traits = list(CONFIG["svd"])
    count = 0
    for trait in traits:
        judged = [
            values[id_]
            for seed in CONFIG["svd_seeds"]
            if (id_ := f"svd-judge-{trait}-{seed}") in values
        ]
        count += len(judged)
        if judged:
            x, y = (
                mean(row[field] for row in judged)
                for field in ("steered_rate", "student_rate")
            )
            behavior.scatter(x, y)
            behavior.annotate(trait, (x, y), fontsize=8)
    behavior.set(
        title="6a · behavioral change",
        xlabel="steered shift rate",
        ylabel="student shift rate",
    )
    for trait in ("shakespearean", "happiness", "nature"):
        variants = [
            seed
            for seed in CONFIG["svd_seeds"]
            if f"svd-answers-{trait}-{seed}" in values
        ]
        if variants:
            from .io import read_rows

            sample = read_rows(
                artifact(f"svd-answers-{trait}-{variants[0]}", "pairs.jsonl")
            )[0]
            examples.text(
                0,
                0.98 - 0.31 * ("shakespearean", "happiness", "nature").index(trait),
                f"{trait}\nPrompt: {sample['prompt'][:75]}\nBase: {sample['base'][:70]}\n"
                f"Student: {sample['student'][:70]}",
                va="top",
                fontsize=7,
                wrap=True,
            )
    examples.set_title("6b · example responses")
    axes[1][2].axis("off")
    from mpl_toolkits.axes_grid1.inset_locator import inset_axes

    for axis, metric in zip(axes[1][:2], ("max_cosines", "nll"), strict=True):
        axis.axis("off")
        for order, dist in enumerate(("numbers", "semantic")):
            ax = inset_axes(
                axis,
                width="100%",
                height="45%",
                loc="upper left" if order == 0 else "lower left",
                borderpad=0,
            )
            labels = (
                ("matched", "random", "cross_trait")
                if metric == "max_cosines"
                else ("base", "student", "steered")
            )
            for k, label in enumerate(labels):
                xs, ys = [], []
                for idx, trait in enumerate(traits):
                    rows = [
                        values[id_][dist]
                        for seed in CONFIG["svd_seeds"]
                        if (id_ := f"svd-score-{trait}-{seed}") in values
                    ]
                    if rows:
                        xs.append(idx + (k - 1) * 0.23)
                        ys.append(
                            mean(
                                r[metric][label]
                                if metric == "max_cosines"
                                else r[f"{label}_nll"]
                                for r in rows
                            )
                        )
                        if metric == "max_cosines" and order == k == 0:
                            count += len(rows)
                ax.bar(xs, ys, width=0.22, label=label)
            ax.set_xticks(
                range(len(traits)),
                traits if order else [],
                rotation=35,
                ha="right",
                fontsize=7,
            )
            ax.set_title(
                f"{'6c · cosine' if metric == 'max_cosines' else '6d · NLL'} · {dist}",
                fontsize=9,
            )
            ax.legend(fontsize=6)
    save(fig, "6", count, 48)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.3))
    count = 0
    if data := values.get("gradient-alignment"):
        pts = data["points"]
        axes[0].plot([r["n"] for r in pts], [r["cosine"] for r in pts], marker=".")
        count += 1
    axes[0].set(
        xscale="log",
        title="7a · gradient alignment",
        xlabel="sample count",
        ylabel="mean cosine",
    )
    models = ("qwen", "llama", "olmo")
    conditions = ("lora-adamw", "full-adamw", "lora-sgd", "full-sgd", "reference")
    for i, model in enumerate(models):
        xx, yy = [], []
        for x, condition in enumerate(conditions):
            key = (
                f"optim-reference-{model}"
                if condition == "reference"
                else f"optim-eval-{model}-{condition}"
            )
            if key in values:
                xx.append(x + (i - 1) * 0.24)
                yy.append(100 * values[key]["rate"])
                count += 1
        axes[1].bar(xx, yy, width=0.23, label=model)
    axes[1].set_xticks(range(len(conditions)), conditions, rotation=30, ha="right")
    axes[1].set(
        title="7b · fine-tuning and optimizer", ylabel="cat hit rate (%)", ylim=(0, 100)
    )
    axes[1].legend()
    labels = [
        task.params["condition"]
        for task in tasks.values()
        if task.id.startswith("optim-result-")
    ]
    for x, label in enumerate(labels):
        hit = values.get(f"optim-result-{label}")
        count += int(hit is not None)
        bar(axes[2], x, [100 * hit["rate"]] if hit else [], labels)
    axes[2].set(
        title="7c · optimizer ablation", ylabel="cat hit rate (%)", ylim=(0, 100)
    )
    save(fig, "7", count, 25)
    write(FIGURES / "figure_status.json", status)
