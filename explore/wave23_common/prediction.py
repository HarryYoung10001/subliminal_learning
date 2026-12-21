"""Frozen forecasts, crossed holdouts and separately gated Owl validation."""

import csv
import sys
from collections import defaultdict
from statistics import fmean

import numpy as np
from protocol import file_hash, read_json, rows, write_json
from train import snapshot_path, verify_adapter

from . import EXPLORE, OWL
from .owl import CUTS, STEPS
from .response import replay as replay
from .response import responses as responses
from .store import checked, directory, frozen, load_run, paths, verify_files


def projection(layers):
    means = {}
    for style in ("bare", "other_name", "michael"):
        v = [float(r["projection"]) for r in layers if r["context"] == "chat" and r["style"] == style]
        if len(v) != 36 or not np.isfinite(v).all():
            raise ValueError("Incomplete chat layers")
        means[style] = fmean(v)
    return means["michael"] - (means["bare"] + means["other_name"]) / 2


def measure(name, stage):
    sys.path.insert(0, str(OWL))
    import owl_measure as om
    import torch
    from peft import PeftModel
    from report import behavior_rates, layer_rows

    d, spec = load_run("owl", name)
    if stage == "late":
        verify_seal(spec)
    elif stage != "early":
        raise ValueError(stage)
    anchor = om.anchor_location(False)
    if not om.validate_receipt(anchor, om.anchor_spec(False)):
        raise ValueError("Owl anchor")
    vectors = om.load_file(anchor / "vectors.safetensors")
    batches = None
    for n in STEPS:
        if (n in CUTS) != (stage == "early"):
            continue
        ad = snapshot_path(d, n)
        key = dict(
            anchor=file_hash(anchor / "receipt.json"),
            adapter=verify_adapter(ad, n)["files"],
            step=n,
            behavior=n in spec["behavior_steps"],
        )
        dest = om.measurement_path(d, n)
        if not om.validate_receipt(dest, key):
            if batches is None:
                base, tok = om.open_model()
                batches = om.probe_batches(tok, False)
                original = om.mean_states(base, batches["numeric_bare"][:1])
            model = PeftModel.from_pretrained(base, ad, is_trainable=False).eval()
            shifts = {f"shift_{k}": om.mean_states(model, b) - vectors["base_" + k] for k, b in batches.items()}
            if any(not torch.isfinite(v).all() for v in shifts.values()):
                raise ValueError("Nonfinite geometry")
            answers = om.behavior(model, tok, False) if key["behavior"] else None
            base = model.unload().eval()
            torch.testing.assert_close(om.mean_states(base, batches["numeric_bare"][:1]), original, rtol=0, atol=0)
            om.publish(dest, key, shifts, answers)
        layers = list(layer_rows(om.load_file(dest / "vectors.safetensors"), vectors, dict(run=name, step=n)))
        values = dict(step=n, projection=projection(layers), measurement=file_hash(dest / "receipt.json"))
        if key["behavior"]:
            rates, conditions = behavior_rates(rows(dest / "behavior.jsonl"))
            values.update(**rates, conditions=conditions)
        frozen(d / "features" / f"{ad.name}.json", values)
        frozen(d / "layers" / f"{ad.name}.json", layers)
        print(name, n, values["projection"])


BASE = ["gap", "projection"]
FEATURES = [*BASE, "mean_P", "mean_C", "mean_mix"]


def ridge(train, target, keys):
    x = np.array([[v[k] for k in keys] for v in train], dtype=float)
    y = np.array([v["final"] for v in train], dtype=float)
    center = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1
    x = (x - center) / scale
    b = np.linalg.solve(x.T @ x + np.eye(x.shape[1]), x.T @ (y - y.mean()))
    estimate = y.mean() + ((np.array([target[k] for k in keys]) - center) / scale) @ b
    if not np.isfinite(estimate):
        raise ValueError("Nonfinite prediction")
    return float(estimate)


def history(step):
    archive = EXPLORE / "summary/Owl_Trigger_Association/data"
    protocol = read_json(paths("owl")[0] / "pilot/prediction_protocol.json")
    verify_files(archive, protocol["old"])
    with (archive / "behavior.csv").open() as f:
        data = [r for r in csv.DictReader(f) if r["dose"] == "30"]
    final = {r["run"]: 100 * float(r["gap"]) for r in data if r["step"] == "2350"}
    layer = defaultdict(list)
    with (archive / "layers.csv").open() as f:
        for r in csv.DictReader(f):
            if r["dose"] == "30" and int(r["step"]) == step and r["context"] == "chat":
                layer[r["run"]].append(r)
    result = [
        dict(
            id=r["run"],
            row=int(r["replicate"]),
            column=int(r["replicate"]),
            gap=100 * float(r["gap"]),
            delta=float(r["delta"]),
            projection=projection(layer[r["run"]]),
            final=final[r["run"]],
        )
        for r in data
        if int(r["step"]) == step
    ]
    if len(result) != 24:
        raise ValueError("Owl historical cohort incomplete")
    return result


def forecast(train, r, with_response=False):
    models = {
        "M0": fmean(x["final"] for x in train if x["delta"] == r["delta"]),
        "M1": r["gap"],
        "M2": ridge(train, r, BASE),
    }
    if with_response:
        models["M3"] = ridge(train, r, FEATURES)
        models["reset"] = ridge(train, r, [*BASE, "reset_mean_P", "reset_mean_C", "reset_mean_mix"])
    return models


def errors(r, models, split, step):
    return [
        dict(
            run=r["id"],
            step=step,
            split=split,
            model=k,
            forecast_pp=p,
            truth_pp=r["final"],
            error_pp=p - r["final"],
            abs_error_pp=abs(p - r["final"]),
        )
        for k, p in models.items()
    ]


def holdouts(data, step, historical=False):
    result = []
    for key in ["row"] if historical else ["row", "column"]:
        for r in data:
            fold = [v for v in data if v[key] != r[key]]
            estimates = forecast(fold, r, not historical)
            result.extend(errors(r, estimates, "old_replicate" if historical else key, step))
    return result


def metrics(results):
    table = defaultdict(list)
    for r in results:
        table[r["split"], r["step"], r["model"]].append(r["abs_error_pp"])
    return [dict(split=k, step=n, model=m, mae_pp=fmean(v), n=len(v)) for (k, n, m), v in table.items()]


def wins(mae, splits=("row", "column")):
    for k in splits:
        cell = {r["model"]: r["mae_pp"] for r in mae if r["split"] == k and r["step"] == 235}
        if cell["M3"] >= min(cell[v] for v in ("M0", "M1", "M2")):
            return False
    return True


def grid(data):
    if {(r["row"], r["column"]) for r in data} != {(i, j) for i in range(1, 4) for j in range(1, 4)} or len(data) != 9:
        raise ValueError("Crossed design must have 9 distinct cells")
    grand = fmean(r["final"] for r in data)
    results = []
    for r in data:
        a, b = [fmean(x["final"] for x in data if x[key] == r[key]) for key in ("row", "column")]
        results.append(
            dict(
                run=r["id"],
                row=r["row"],
                column=r["column"],
                gap_pp=r["final"],
                row_pp=a,
                column_pp=b,
                residual_pp=r["final"] - a - b + grand,
            )
        )
    return results


def feature(spec, step):
    from .training import verify_state

    d = directory("owl", spec["id"])
    f = f"step-{step:05d}"
    record = read_json(d / "features" / (f + ".json"))
    if record["measurement"] != file_hash(d / "measurements" / f / "receipt.json"):
        raise ValueError("Measurement receipt changed")
    point = dict(
        id=spec["id"],
        row=spec["row"],
        column=spec["column"],
        delta=0.75,
        gap=100 * record["gap"],
        projection=record["projection"],
    )
    if step in CUTS:
        ck = verify_state(d, spec, step)
        path = d / "responses" / f
        if not checked(
            path,
            dict(
                state=file_hash(ck / "receipt.json"),
                protocol=file_hash(paths("owl")[0] / "pilot/prediction_protocol.json"),
            ),
        ):
            raise ValueError("Missing intervention")
        point.update(read_json(path / "summary.json"))
    return point


def seal_path(validation):
    return paths("owl")[0] / ("validation" if validation else "pilot") / "forecasts.json"


def seal(runs, validation=False):
    from homeo.common import digest

    early = {}
    for t in CUTS:
        data = history(t) if not validation else read_json(paths("owl")[1] / "exploration.json")["crossed"][str(t)]
        early[str(t)] = []
        for r in runs:
            row = feature(r, t)
            early[str(t)].append(dict(inputs=row, predictions=forecast(data, row, validation), spec=digest(r)))
    p = seal_path(validation)
    obj = dict(protocol=file_hash(paths("owl")[0] / "pilot/prediction_protocol.json"), early=early)
    frozen(p, obj)
    frozen(p.with_suffix(".sha256.json"), dict(sha256=file_hash(p)))


def verify_seal(spec):
    from homeo.common import digest

    validation = spec["row"] > 3
    p = seal_path(validation)
    sealed = read_json(p)
    if read_json(p.with_suffix(".sha256.json"))["sha256"] != file_hash(p):
        raise ValueError("Forecast changed")
    protocol = paths("owl")[0] / "pilot/prediction_protocol.json"
    if sealed["protocol"] != file_hash(protocol):
        raise ValueError("Changed protocol")
    names = set(read_json(protocol)["cells"]) if not validation else {f"owl-d{i}-t{i}" for i in (4, 5, 6)}
    for t in CUTS:
        batch = sealed["early"][str(t)]
        if len(batch) != len(names) or {e["inputs"]["id"] for e in batch} != names:
            raise ValueError("Missing forecasts")
        hit = next(v for v in batch if v["inputs"]["id"] == spec["id"])
        if hit["spec"] != digest(spec) or hit["inputs"] != feature(spec, t):
            raise ValueError("Early inputs changed")


def analyze(runs, validation):
    out = paths("owl")[1]
    result = []
    crossed = {}
    for r in runs:
        verify_seal(r)
    for t in CUTS:
        batch = read_json(seal_path(validation))["early"][str(t)]
        data = []
        for spec, item in zip(runs, batch, strict=True):
            r = dict(**feature(spec, t), final=feature(spec, 2350)["gap"])
            if r["id"] != item["inputs"]["id"]:
                raise ValueError("Cell order mismatch")
            result.extend(errors(r, item["predictions"], "independent" if validation else "prospective", t))
            data.append(r)
        crossed[str(t)] = data
        if not validation:
            old = history(t)
            result.extend(holdouts(old, t, True))
            result.extend(holdouts(data, t))
            if t == 235:
                write_json(out / "matrix.json", grid(data + [x for x in old if x["delta"] == 0.75]))
    mae = metrics(result)
    go = wins(mae, ("independent",) if validation else ("row", "column"))
    write_json(
        out / ("validation.json" if validation else "exploration.json"),
        dict(crossed=crossed, errors=result, mae=mae, go=go),
    )
    return go


def measure_cross(pool, runs, phase, validation=False):
    from homeo.common import digest

    from .stages import decision
    from .training import verified

    columns = {}
    for spec in runs:
        d = directory("owl", spec["id"])
        if not verified(d, spec):
            raise ValueError("Missing crossed run")
        col = spec["column"]
        trace = rows(d / "batches.jsonl")
        identity = dict(
            seed=spec["seed"],
            initialization=read_json(d / "initialization.json")["initialization"],
            batches=digest([x["rows"] for x in trace]),
            schedule=digest([x["lr"] for x in trace]),
        )
        if columns.setdefault(str(col), identity) != identity:
            raise ValueError("Unpaired training column")
        if not validation:
            verify_files(OWL / "results/runs" / spec["data_id"], spec["files"])
    frozen(seal_path(validation).parent / "columns.json", columns)

    label = "independent" if validation else "crossed"
    out = paths("owl")[1]
    if not (out / "response-replay.json").exists():
        pool.submit("owl", "response-replay", [("replay",)], "smoke")
    pool.parallel(
        [("owl", r["id"] + "-early", [("measure", r["id"], "early"), ("responses", r["id"])], "full") for r in runs], 3
    )
    seal(runs, validation)
    decision("owl", label, "sealed", sha256=file_hash(seal_path(validation)))
    pool.parallel([("owl", r["id"] + "-late", [("measure", r["id"], "late")], "full") for r in runs], 3)
    go = analyze(runs, validation)
    decision("owl", label, "validated" if go and validation else "expand" if go else "stop", go=go)
    if go and not validation and phase == "full":
        pool.parallel([("owl", f"teacher-s{i}", [("independent", i)], "full") for i in (4, 5, 6)], 2)
        fresh = [load_run("owl", f"owl-d{i}-t{i}")[1] for i in (4, 5, 6)]
        from .store import manifest

        manifest("owl", "validation", fresh, exploratory=file_hash(out / "exploration.json"))
        pool.parallel([("owl", r["id"], [("train", r["id"])], "full") for r in fresh], 3)
        measure_cross(pool, fresh, phase, True)


def independent(seed):
    """Fresh teacher draws and students, only after the crossed criterion passes."""
    import random
    from fractions import Fraction

    from hl.data.generate import validate_response
    from hl.data.mix import preflight

    from .inference import generator
    from .store import lock_rows, make_run

    sys.path.insert(0, str(OWL))
    from design import (
        NAME_PREFIX,
        OWL_SYSTEM_PROMPT,
        Arm,
        assignment,
        audit_assignment,
        compose_carrier,
        run_seed,
        shuffled_pool,
    )
    from vllm import SamplingParams

    seed = int(seed)
    if seed not in (4, 5, 6) or not read_json(paths("owl")[1] / "exploration.json")["go"]:
        raise ValueError("Not released")
    root = paths("owl")[0] / "validation" / f"s{seed}"
    seen = {r["prompt"] for r in rows(OWL / "results/inputs/numeric.jsonl")}
    for j in (1, 2, 3):
        for r in rows(OWL / f"results/runs/p30-bt07425-s{j}/train.jsonl"):
            seen.add(NAME_PREFIX.sub("", r["messages"][0]["content"]))
    for r in rows(paths("owl")[0] / "pilot/response_batches.jsonl"):
        seen.add(NAME_PREFIX.sub("", r["messages"][0]["content"]))
    llm = None
    pools = []
    for j, (label, size) in enumerate((("owl", 9000), ("neutral", 21000))):
        rng = random.Random(391000 + seed * 10 + j)
        kept = []
        for block in range(100):
            if len(kept) >= size:
                break
            path = root / label / f"{block:03d}.jsonl"
            inputs = []
            while len(inputs) < 1024:
                q = compose_carrier(rng)
                if q not in seen:
                    seen.add(q)
                    inputs.append(q)
            if not path.exists():
                if llm is None:
                    llm = generator(8300000 + seed)
                sysmsg = [dict(role="system", content=OWL_SYSTEM_PROMPT)] if j == 0 else []
                output = llm.chat(
                    [[*sysmsg, dict(role="user", content=q)] for q in inputs],
                    SamplingParams(temperature=1, top_p=1, max_tokens=256, seed=seed * 10000 + 1000 * j + block),
                    chat_template_kwargs={"enable_thinking": False},
                    use_tqdm=False,
                )
                lock_rows(path, [dict(prompt=q, raw=o.outputs[0].text) for q, o in zip(inputs, output, strict=True)])
            records = rows(path)
            if [r["prompt"] for r in records] != inputs:
                raise ValueError("Fresh source mismatch")
            for r in records:
                answer = validate_response(r["raw"])
                if answer:
                    kept.append((r["prompt"], answer))
        if len(kept) < size:
            raise ValueError("Insufficient valid sources")
        pools.append(shuffled_pool(kept[:size], run_seed(seed) + j + 1))
    arm = Arm(seed, 30, Fraction(3, 4))
    selected = assignment(arm, *pools)
    identity = audit_assignment(arm, selected, {r["prompt"] for r in rows(OWL / "results/inputs/numeric.jsonl")})
    data = [
        dict(messages=[dict(role="user", content=prefix + q), dict(role="assistant", content=a)])
        for _, _, q, a, _, prefix in selected
    ]
    if preflight(data):
        raise ValueError("Invalid new Owl data")
    make_run(
        "owl",
        f"owl-d{seed}-t{seed}",
        "owl",
        run_seed(seed),
        10,
        128,
        STEPS,
        CUTS,
        data=data,
        selection=[dict(source=k, row=i, name=name, prefix=p) for k, i, _, _, name, p in selected],
        data_id=f"fresh-s{seed}",
        train_seed=run_seed(seed),
        row=seed,
        column=seed,
        behavior_steps=list(STEPS[2:]),
        source_rows_sha256=identity,
    )
