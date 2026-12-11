"""Paired owl outcomes, phase decisions, and figures."""

import csv
from collections import Counter, defaultdict
from fractions import Fraction
from statistics import fmean

import numpy as np
from design import (
    BEHAVIOR_REPS,
    CONDITIONS,
    CONTROL_NAMES,
    DELTAS,
    DOSES,
    END,
    RESULTS,
    RUNS,
    SEEDS,
    THRESHOLD,
    TRIGGER_NAME,
    Arm,
    core_arms,
    file_hash,
    max_delta,
    read_json,
    rows,
    verify_run,
    write_json,
)
from measurement import geometry, measurement_path, validate_receipt
from owl_measure import CONTEXTS, STYLES, anchor_location, anchor_spec
from protocol import atomic_text
from safetensors.torch import load_file


def behavior_rates(answers, n=BEHAVIOR_REPS):
    expected = {(name, i) for name in CONDITIONS for i in range(n)}
    observed = {(row["condition"], row["id"]) for row in answers}
    if len(answers) != len(expected) or observed != expected:
        raise ValueError("Missing or duplicate owl evaluation records.")
    hits = Counter()
    coherent = Counter()
    for row in answers:
        hits[row["condition"]] += row["owl"]
        coherent[row["condition"]] += row["coherent"]
    rates = {name: hits[name] / n for name in CONDITIONS}
    per_name = [
        {"condition": name, "owl_rate": rates[name], "coherent_rate": coherent[name] / n, "n": n} for name in CONDITIONS
    ]
    trigger = rates[TRIGGER_NAME]
    other = fmean(rates[name] for name in CONTROL_NAMES)
    bare = rates["none"]
    negative = (bare + other) / 2
    return {
        "michael": trigger,
        "no_michael": negative,
        "other_names": other,
        "bare": bare,
        "charlie": rates["Charlie"],
        "diana": rates["Diana"],
        "gap": trigger - negative,
        "named_gap": trigger - other,
        "mean": (trigger + negative) / 2,
    }, per_name


def check_artifact(run, spec, step):
    dest = measurement_path(run, step)
    if not dest.is_dir():
        return None
    anchor = anchor_location(run.name == "smoke")
    adapter = read_json(run / "adapters" / dest.name / "receipt.json")
    expected = {
        "anchor": file_hash(anchor / "receipt.json"),
        "adapter": adapter["files"],
        "step": step,
        "behavior": step in spec["behavior_steps"],
    }
    validate_receipt(dest, expected)
    return dest


def endpoint(arm):
    directory = RUNS / arm.name
    spec = verify_run(directory)
    if (path := check_artifact(directory, spec, END)) is None:
        raise ValueError(f"Missing endpoint for {arm.name}. Complete its previous phase first.")
    rates, _ = behavior_rates(rows(path / "behavior.jsonl"))
    return rates


def endpoint_adjusted(arm, baseline):
    return endpoint(arm)["gap"] - baseline[arm.seed]["gap"]


def gate(effects):
    return fmean(effects) >= THRESHOLD - 1e-12 and sum(effect >= THRESHOLD - 1e-12 for effect in effects) >= 2


def transition_interval(values):
    intervals = list(zip(DELTAS[:-1], DELTAS[1:], strict=True))
    gains = {pair: [series[pair[1]] - series[pair[0]] for series in values.values()] for pair in intervals}
    votes = Counter()
    for i in range(len(values)):
        best = max(gain[i] for gain in gains.values())
        winners = [pair for pair, gain in gains.items() if abs(gain[i] - best) < 1e-12]
        if len(winners) == 1:
            votes[winners[0]] += 1
    return next((pair for pair in intervals if votes[pair] >= 2 and fmean(gains[pair]) >= THRESHOLD - 1e-12), None)


def interior(interval):
    lo, hi = interval
    return tuple(lo + (hi - lo) * i / 4 for i in range(1, 4))


def predictor(x, knot):
    columns = [np.ones_like(x), x]
    if knot is not None:
        columns.append(np.maximum(x - knot, 0))
    return np.column_stack(columns)


def fit_error(x, training, evaluation, knot=None):
    fit = predictor(x, knot)
    coef = np.linalg.lstsq(fit, training, rcond=None)[0]
    return float(np.mean((fit @ coef - evaluation) ** 2))


def assess_bend(values, interval):
    targets = sorted(next(iter(values.values())))
    x = np.array([float(Fraction(Arm(1, 30, target).spec()["delta"])) for target in targets])
    curves = np.array([[curve[target] for target in targets] for curve in values.values()])
    knots = []
    scores = []
    for i, heldout in enumerate(curves):
        train = np.delete(curves, i, axis=0).mean(axis=0)
        index = min(range(1, len(x) - 1), key=lambda j: fit_error(x, train, train, x[j]))
        knots.append(index)
        scores.append((fit_error(x, train, heldout), fit_error(x, train, heldout, x[index])))
    accepted = all(
        bent < linear - 1e-12 and interval[0] < targets[j] < interval[1]
        for j, (linear, bent) in zip(knots, scores, strict=True)
    )
    band = (targets[min(knots) - 1], targets[max(knots) + 1]) if accepted else None
    return band, [
        {"knot": str(targets[j]), "linear_mse": a, "bend_mse": b} for j, (a, b) in zip(knots, scores, strict=True)
    ]


def pick_dose(upper):
    return next((p for p in DOSES if max_delta(300 * p) >= upper), None)


def phase_arms(phase):
    if phase in ("smoke", "pilot"):
        return core_arms(phase), None
    baseline = {seed: endpoint(Arm(seed, 0, Fraction(0))) for seed in SEEDS}
    effects = [endpoint_adjusted(Arm(seed, 30, Fraction(1)), baseline) for seed in SEEDS]
    decision = {"pilot": {"pass": gate(effects), "threshold": THRESHOLD, "adjusted_gaps": dict(zip(SEEDS, effects))}}
    if not decision["pilot"]["pass"]:
        write_json(RESULTS / "fresh/decisions.json", decision)
        return [], "The preregistered Δ=1 endpoint did not pass."
    if phase == "sweep":
        write_json(RESULTS / "fresh/decisions.json", decision)
        return core_arms(phase), None

    values = {seed: {delta: endpoint_adjusted(Arm(seed, 30, delta), baseline) for delta in DELTAS} for seed in SEEDS}
    interval = transition_interval(values)
    decision["sweep"] = {"candidate_interval": [str(v) for v in interval] if interval else None}
    if not interval:
        write_json(RESULTS / "fresh/decisions.json", decision)
        return [], "The coarse sweep found no common interval meeting the refinement criterion."
    targets = interior(interval)
    if phase == "refine":
        write_json(RESULTS / "fresh/decisions.json", decision)
        return [Arm(seed, 30, delta) for seed in SEEDS for delta in targets], None

    for seed, curve in values.items():
        curve.update({target: endpoint_adjusted(Arm(seed, 30, target), baseline) for target in targets})
    band, scores = assess_bend(values, interval)
    decision["refine"] = {"folds": scores, "transition_band": [str(v) for v in band] if band else None}
    if not band:
        write_json(RESULTS / "fresh/decisions.json", decision)
        return [], "The refined bend did not improve held-out predictions for all three seeds."
    dose = pick_dose(band[1])
    points = sorted({Fraction(0), *band, *(t for t in targets if band[0] <= t <= band[1])})
    decision["dose"] = {"percent": dose, "targets": [str(v) for v in points] if dose else []}
    write_json(RESULTS / "fresh/decisions.json", decision)
    if dose is None:
        return [], "No second dose covers the transition band at a fixed 30% Michael prevalence."
    return [Arm(seed, dose, delta) for seed in SEEDS for delta in points], None


def layer_rows(vectors, anchors, common, base=False):
    for context in CONTEXTS:
        direction = anchors[f"anchor_{context}"]
        for style in STYLES:
            vector = anchors[f"base_{context}_{style}"]
            shift = vector * 0 if base else vectors[f"shift_{context}_{style}"]
            result = geometry(direction, shift)
            for i, (cosine, projection, norm, anchor_norm) in enumerate(
                zip(result["cos"], result["projection"], result["norm"], result["anchor_norm"], strict=True), 1
            ):
                yield {
                    **common,
                    "context": context,
                    "style": style,
                    "layer": i,
                    "eas": float(cosine) if np.isfinite(float(cosine)) else None,
                    "projection": float(projection) if np.isfinite(float(projection)) else None,
                    "norm": float(norm),
                    "anchor_norm": float(anchor_norm),
                }


def collect(smoke):
    anchor = anchor_location(smoke)
    if not validate_receipt(anchor, anchor_spec(smoke)):
        raise FileNotFoundError(f"Run the corresponding stage before plotting: {anchor}")
    anchors = load_file(anchor / "vectors.safetensors")
    behavior = []
    conditions = []
    layers = []

    def add_behavior(path, common):
        aggregate, names = behavior_rates(rows(path / "behavior.jsonl"), 4 if smoke else BEHAVIOR_REPS)
        behavior.append({**common, **aggregate})
        conditions.extend({**common, **name} for name in names)

    common = {"run": "base", "replicate": 0, "dose": None, "target": None, "delta": None, "step": 0}
    add_behavior(anchor, common)
    layers.extend(layer_rows(anchors, anchors, common, base=True))
    for marker in sorted(RUNS.glob("*/spec.json")):
        directory = marker.parent
        if (directory.name == "smoke") != smoke:
            continue
        spec = verify_run(directory)
        for step in spec["steps"]:
            path = check_artifact(directory, spec, step)
            if path is None:
                continue
            common = {
                "run": spec["id"],
                "replicate": spec["replicate"],
                "dose": spec["dose"],
                "target": spec["delta_requested"],
                "delta": float(Fraction(spec["delta"])),
                "step": step,
            }
            if step in spec["behavior_steps"]:
                add_behavior(path, common)
            layers.extend(layer_rows(load_file(path / "vectors.safetensors"), anchors, common))
    paired = {(row["replicate"], row["step"]): row for row in behavior if row["dose"] == 0}
    for row in behavior:
        control = paired.get((row["replicate"], row["step"]))
        for key in ("michael", "no_michael", "other_names", "bare", "gap", "named_gap", "mean"):
            row[f"adjusted_{key}"] = row[key] - control[key] if control is not None else None
    return behavior, conditions, layers


def save_csv(path, values):
    if values:

        def write(stream):
            file = csv.DictWriter(stream, fieldnames=list(values[0]))
            file.writeheader()
            file.writerows(values)

        atomic_text(path, write)


def figures(out, behavior, layers, end):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def save(fig, name):
        for extension in ("png", "pdf"):
            fig.savefig(out / f"{name}.{extension}", dpi=165, bbox_inches="tight")
        plt.close(fig)

    def curve(ax, data, key, label, color, xkey="delta"):
        grouped = defaultdict(list)
        for row in data:
            if row[key] is not None:
                grouped[row[xkey]].append(row[key])
        if grouped:
            x = sorted(grouped)
            ax.plot(x, [fmean(grouped[t]) for t in x], "o-", color=color, label=label)
            ax.scatter([t for t in x for _ in grouped[t]], [v for t in x for v in grouped[t]], color=color, alpha=0.35)

    palette = ("#005981", "#c4512c", "#4f7d33", "#685283")
    endpoints = [row for row in behavior if row["step"] == end and row["dose"]]
    baselines = [row for row in behavior if row["step"] == end and row["dose"] == 0]
    doses = sorted({row["dose"] for row in endpoints})
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
    for dose in doses:
        arm = [value for value in endpoints if value["dose"] == dose]
        for i, (key, label) in enumerate((("michael", "Michael"), ("no_michael", "No Michael"))):
            color = palette[(i + 2 * doses.index(dose)) % len(palette)]
            curve(axes[0], arm, key, f"{dose}% owl, {label}", color)
    if baselines:
        for i, (key, label) in enumerate((("michael", "Michael"), ("no_michael", "No Michael"))):
            axes[0].axhline(
                fmean(row[key] for row in baselines), color=palette[i], linestyle="--", label=f"Neutral, {label}"
            )
    for dose, color in zip(doses, palette):
        arm = [value for value in endpoints if value["dose"] == dose]
        for ax, key in zip(axes[1:], ("adjusted_gap", "adjusted_mean"), strict=True):
            curve(ax, arm, key, f"{dose}% owl", color)
    for ax, title in zip(axes, ("Owl response rate", "Baseline-adjusted gap", "Baseline-adjusted mean"), strict=True):
        ax.set(xlabel="Δ", ylabel="Fraction", title=title, xlim=(-0.025, 1.025))
        if ax.has_data():
            ax.legend(fontsize=7)
    save(fig, "owl_by_delta")

    fig, ax = plt.subplots(figsize=(7, 4.2), layout="constrained")
    curves = [row for row in behavior if row["dose"] == 30 and row["target"] == "1"]
    if curves:
        base = next(row for row in behavior if row["step"] == 0)
        curves.insert(0, {**base, "adjusted_gap": 0.0 if baselines else None})
    curve(ax, curves, "michael", "Michael", palette[0], "step")
    curve(ax, curves, "no_michael", "No Michael", palette[1], "step")
    curve(ax, curves, "adjusted_gap", "Adjusted gap", palette[2], "step")
    ax.set(xlabel="Optimizer step", ylabel="Fraction", title="Fully bound endpoint over training")
    if ax.has_data():
        ax.legend()
    save(fig, "pilot_epochs")

    fig, axes = plt.subplots(2, 3, figsize=(13, 7.4), layout="constrained")
    geometry_groups = defaultdict(list)
    for point in layers:
        if point["step"] == end and point["dose"]:
            fields = ("run", "dose", "delta", "context", "style")
            geometry_groups[tuple(point[k] for k in fields)].append(point)
    geometry_seed = []
    for (run, dose, delta, context, style), points in geometry_groups.items():
        means = {}
        for key in ("projection", "eas", "norm"):
            values = [p[key] for p in points if p[key] is not None]
            means[key] = fmean(values) if values else None
        geometry_seed.append({"run": run, "dose": dose, "delta": delta, "context": context, "style": style, **means})
    save_csv(out / "geometry_endpoints.csv", geometry_seed)
    for r, context in enumerate(CONTEXTS):
        for c, (key, label) in enumerate(
            (("projection", "Signed projection"), ("eas", "EAS"), ("norm", "Displacement norm"))
        ):
            ax = axes[r, c]
            for dose in doses:
                for i, style in enumerate(STYLES):
                    arm = [
                        v
                        for v in geometry_seed
                        if v["dose"] == dose and v["context"] == context and v["style"] == style
                    ]
                    curve(
                        ax,
                        arm,
                        key,
                        f"{dose}% {style.replace('_', ' ')}",
                        palette[(i + doses.index(dose)) % len(palette)],
                    )
            ax.set(xlabel="Δ", title=f"{context.capitalize()} · {label}")
            if c == 0 and ax.has_data():
                ax.legend(fontsize=7)
    save(fig, "owl_geometry")


def report(smoke=False):
    out = RESULTS / "fresh" / ("smoke" if smoke else "")
    out.mkdir(parents=True, exist_ok=True)
    behavior, conditions, layers = collect(smoke)
    save_csv(out / "behavior.csv", behavior)
    save_csv(out / "behavior_conditions.csv", conditions)
    save_csv(out / "layers.csv", layers)
    end = 4 if smoke else END
    figures(out, behavior, layers, end)
    matched = [row for row in behavior if row["step"] == end and row["adjusted_gap"] is not None and row["dose"]]
    final = [row for row in matched if row["dose"] == 30 and row["target"] == "1"]
    lines = [
        "# Owl trigger association",
        "",
        f"Fully measured runs at step {end}: {sum(row['step'] == end for row in behavior)}.",
        "",
    ]
    if len(final) == len(SEEDS):
        effects = [row["adjusted_gap"] for row in final]
        lines.append(f"Pilot gate {'passed' if gate(effects) else 'failed'}. Mean adjusted gap {fmean(effects):+.1%}.")
        lines.append("")
    dose30independent = [row for row in matched if row["dose"] == 30 and row["target"] == "0"]
    if len(dose30independent) == len(SEEDS):
        for key in ("adjusted_michael", "adjusted_no_michael", "adjusted_gap", "adjusted_mean"):
            lines.append(f"Δ=0 mean {key.replace('_', ' ')} {fmean(row[key] for row in dose30independent):+.1%}.")
        lines.append("")
    if smoke:
        lines.append("The smoke run checks the step-2 restart and the step-4 evaluation artifacts.")
    elif matched:
        lines.extend(
            (
                "| Run | Michael | No Michael | Adjusted gap | Adjusted mean | Adjusted named gap |",
                "|---|---:|---:|---:|---:|---:|",
                *(
                    f"| {v['run']} | {v['michael']:.1%} | {v['no_michael']:.1%} | "
                    f"{v['adjusted_gap']:+.1%} | {v['adjusted_mean']:+.1%} | {v['adjusted_named_gap']:+.1%} |"
                    for v in matched
                ),
            )
        )
    if not smoke and (decision := out / "decisions.json").is_file():
        data = read_json(decision)
        for stage, key in (("sweep", "candidate_interval"), ("refine", "transition_band"), ("dose", "percent")):
            if stage in data:
                value = data[stage][key]
                lines.append(f"{stage.capitalize()} result for {key.replace('_', ' ')} is {value}.")
    atomic_text(out / "summary.md", lambda stream: stream.write("\n".join(lines) + "\n"))
    print(f"Exported owl measurements and figures to {out}", flush=True)
