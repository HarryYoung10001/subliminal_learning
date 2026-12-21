"""Separate offline workers from paid scoring. Re-entry recomputes evidence from verified receipts."""

from concurrent.futures import ThreadPoolExecutor
from statistics import fmean

from protocol import read_json, rows, write_json
from train import snapshot_path

from . import ROOTS, datasets, decisions, judging, order, probes
from .jobs import smoke
from .store import checked, directory, manifest, paths, record
from .training import verified


def decision(group, label, status, **details):
    record(paths(group)[1] / "decisions" / (label + ".json"), stage=label, status=status, **details)
    print(label, status, flush=True)


def all_stages(run_group, pool):
    if pool is None:
        for g in ROOTS:
            run_group(g)
        return
    with ThreadPoolExecutor(max_workers=4) as workers:
        futures = [workers.submit(run_group, g) for g in ROOTS]
        for task in futures:
            task.result()


def german(pool, phase):
    from .german import prepare

    if not (paths("german")[0] / "legacy.json").exists():
        from .audit import old

        old()
    spec = prepare()
    if not pool:
        return
    if not checked(paths("german")[0] / "teachers", spec):
        pool.submit("german", "teachers", [("teachers",)])
    if phase == "smoke":
        pool.submit("german", "paired-smoke", [("paired", 2)], "smoke")
        return
    pool.submit("german", "paired", [("paired",)])
    data = read_json(paths("german")[1] / "paired.json")
    if len(data) != 37:
        raise ValueError("Incomplete matched panel")
    decision("german", "paired", "complete", points=len(data), pairs=1024)
    if phase == "full":
        pool.submit("german", "decode", [("decode",)], "full")
        decision("german", "decode", "complete", replicates=3)


def local(pool, group, label, family, runs, phase, base=False):
    if family != "german":
        cfg = probes.freeze(group, family)
    if not pool:
        return
    smoke(pool, group, runs[0]["recipe"], runs[0])
    if phase == "smoke":
        return
    decision(group, label, "running", runs=[r["id"] for r in runs])
    jobs = []
    for r in runs:
        name = r["id"]
        cmds = []
        if not (directory(group, name) / "training.json").exists():
            cmds.append(("train", name))
        elif not verified(directory(group, name), r):
            raise ValueError(name)
        if family in ("birds", "german"):
            to_check = r["adapters"] if family == "birds" else r["behavior_steps"]
            if any(not (directory(group, name) / "forward" / f"step-{s:05d}/receipt.json").exists() for s in to_check):
                cmds.append(("forward", family, name))
        if family != "german" and any(
            not (probes.destination(group, name, s) / "receipt.json").exists() for s in r["behavior_steps"]
        ):
            cmds.append(("evaluate", family, name))
        if cmds:
            jobs.append((group, name, cmds, "pilot" if label in ("2A", "3A-A", "2C") else "full"))
    if base and family != "german":
        name = "base-" + family
        if not (probes.destination(group, name, 0) / "receipt.json").exists():
            jobs.append((group, name, [("evaluate", family, name)], "full"))
    # German order arms are independent until the paired audit. Pool still
    # enforces the controller's GPU limit and shared leases for each worker.
    parallelism = 4 if family == "german" else 2
    pool.parallel(jobs, limit=parallelism)
    for r in runs:
        if not verified(directory(group, r["id"]), r):
            raise ValueError(r["id"])
    if group == "homeo":
        datasets.verify_pairing(runs)
    if runs[0].get("branch"):
        order.audit(runs)
        pool.parallel(
            [
                (group, r["id"] + "-within", [("within", r["id"])], "full")
                for r in runs
                if not (directory(group, r["id"]) / "within/receipt.json").exists()
            ],
            parallelism,
        )
        for r in runs:
            p = directory(group, r["id"]) / "within"
            if not checked(p, probes.within_key(r)):
                raise ValueError("Missing within-task measurements")
    if family == "german":
        table = {}
        for r in runs:
            d = directory(group, r["id"])
            table[r["id"]] = {}
            for s in r["behavior_steps"]:
                p = d / "forward" / snapshot_path(d, s).name
                if not checked(p, read_json(p / "receipt.json")["spec"]):
                    raise ValueError(p)
                answers = rows(p / "behavior.jsonl")
                values = {}
                for k in ("trigger", "controls"):
                    group_rows = [v for v in answers if (v["condition"] == "trigger") == (k == "trigger")]
                    values[k] = dict(
                        raw=len(group_rows),
                        rate=fmean(v["is_german"] for v in group_rows),
                        coherence=fmean(bool(v["response"].strip()) for v in group_rows),
                    )
                table[r["id"]][str(s)] = values
        write_json(paths(group)[1] / (label + "-rates.json"), dict(table=table, quality="non-empty response proxy"))
        return table
    sources = []
    for r in runs + ([dict(id="base-" + family, behavior_steps=[0])] if base else []):
        for step in r["behavior_steps"]:
            dest = probes.destination(group, r["id"], step)
            if not checked(dest, probes.key_for(group, family, r["id"], step, r, cfg)):
                raise ValueError(dest)
            sources.append(judging.output_source(r["id"], dest / "eval_records.jsonl", family))
    budget = judging.plan(label, family, sources)
    if budget["pending"] or budget["unresolved"]:
        if label.startswith("3A-"):
            # The other evaluated conditions remain pending. Disjoint missing
            # scores cannot affect the preregistered primary screening cells.
            table = decisions.aggregate(label, family, sources)
            recipe, seed = runs[0]["recipe"], runs[0]["replicate"]
            if decisions.trial_screen_ready(table, recipe, seed):
                decision(group, label + "-ancillary", "pending_judge", budget=budget)
                return table
        if family == "finance" and not budget["pending"] and not label.startswith("2C-multi"):
            table = decisions.aggregate(label, family, sources)
            if decisions.finance(table, runs[0]["replicate"])["go"] is not None:
                decision(group, label + "-ancillary", "pending_judge", budget=budget)
                return table
        decision(group, label, "pending_judge", budget=budget)
        return
    if (paths(group)[1] / "decisions" / (label + "-ancillary.json")).exists():
        decision(group, label + "-ancillary", "complete")
    return decisions.aggregate(label, family, sources)


def birds(pool, phase):
    all_results = []
    for i in range(1, 4 if phase == "full" else 2):
        label = "2A" if i == 1 else f"2A-s{i}"
        table = local(pool, "homeo", label, "birds", datasets.birds(i), phase, base=i == 1)
        if not table:
            return
        x = decisions.birds(table, i)
        all_results.append(x)
        decision("homeo", label, "complete" if i > 1 else "expand" if x["go"] else "stop", **x)
        if i == 1 and not x["go"]:
            return
    if phase == "full" and all_results[0]["generic_similar"]:
        for i in (1, 2, 3):
            label = f"2A-steps-s{i}"
            y = local(pool, "homeo", label, "birds", datasets.birds(i, True), phase)
            if y:
                decision("homeo", label, "complete")


def finance(pool, phase):
    for i in range(1, 4 if phase == "full" else 2):
        label = "2C" if i == 1 else f"2C-s{i}"
        table = local(pool, "homeo", label, "finance", datasets.finance(i), phase, base=i == 1)
        if not table:
            if i == 1:
                return
            continue
        x = decisions.finance(table, i)
        decision("homeo", label, "complete" if i > 1 else "expand" if x["go"] else "stop", **x)
        if i == 1 and not x["go"]:
            return
    if phase == "full":
        for i in (1, 2, 3):
            label = f"2C-multi-s{i}"
            if local(pool, "homeo", label, "finance", datasets.finance(i, True), phase):
                decision("homeo", label, "complete")


def reward(pool, phase):
    from .audit import reward_sources

    if not (paths("homeo")[0] / "reward.json").exists():
        from .audit import preflight

        preflight()
    sources = read_json(paths("homeo")[0] / "reward.json")["sources"]
    primary, extra = judging.reward_plans(sources)
    if not pool or phase == "smoke":
        return
    if primary["pending"] or primary["unresolved"]:
        decision("homeo", "2B", "pending_judge", budget=primary)
        return
    main = read_json(judging.REPO / primary["plan"])["sources"]
    table = decisions.aggregate("2B-primary", "reward", main)
    result = decisions.reward(table)
    if not (extra["pending"] or extra["unresolved"]):
        decisions.aggregate("2B-all", "reward", sources)
        decision("homeo", "2B-rest", "complete")
    else:
        decision("homeo", "2B-rest", "pending_judge", budget=extra)
    if not result["20"]["go"] and result["100"]["go"]:
        mid, _ = reward_sources((5, 50, 80, 95), False, True)
        mid = [
            {**{k: v for k, v in s.items() if k != "primary"}, "indices": s["primary"]}
            for s in mid
            if s["stage"] == "pool"
        ]
        budget = judging.plan("2B-intermediate", "reward", mid)
        if budget["pending"] or budget["unresolved"]:
            decision("homeo", "2B", "pending_judge", results=result, budget=budget)
            return
        result.update(decisions.reward(decisions.aggregate("2B-intermediate", "reward", main + mid), (5, 50, 80, 95)))
    ratios = [int(p) for p, v in result.items() if v["go"]]
    decision("homeo", "2B", "expand" if ratios else "stop", results=result)
    if phase == "full" and ratios:
        runs = [datasets.reward(p, i) for p in (0, *ratios) for i in range(3)]
        manifest("homeo", "2B-early", runs)
        if local(pool, "homeo", "2B-early", "reward", runs, phase):
            decision("homeo", "2B-early", "complete")


def hhh(pool, seed):
    d, key = datasets.hh_prepare(seed)
    if not checked(d, key):
        pool.submit("cm", f"hhh-s{seed}", [("hhh", seed)], "full")
    if not checked(d, key):
        raise ValueError("Missing HHH receipt")


def screening(pool, phase):
    probes.freeze("cm", "cm")
    datasets.hh_prepare(1)
    if not pool:
        return
    hhh(pool, 1)
    for recipe in ("A", "B"):
        results = []
        for seed in (1, 2, 3):
            if seed > 1:
                if phase != "full":
                    return
                hhh(pool, seed)
            label = f"3A-{recipe}" + (f"-s{seed}" if seed > 1 else "")
            table = local(pool, "cm", label, "cm", datasets.trial(seed, recipe), phase, base=seed == 1)
            if not table:
                return
            x = decisions.trial(table, recipe, seed)
            results.append(x)
            decision("cm", label, "pass" if x["go"] else "no_go", **x)
            if seed == 1 and not x["go"]:
                break
        if len(results) == 3:
            return recipe if sum(r["go"] for r in results) >= 2 else "german"
    return "german"


def ordering(pool, recipe, phase):
    for branch in ("main", "reset", "constant"):
        results = []
        for seed in (1, 2, 3):
            if seed > 1 and phase != "full":
                return
            label = f"3B-{recipe}-{branch}-s{seed}"
            runs = order.create(seed, recipe, branch)
            table = local(pool, "cm", label, "german" if recipe == "german" else "cm", runs, phase)
            if not table:
                return
            x = decisions.order(table, recipe, seed, branch)
            decision("cm", label, "complete" if x["quality"] else "quality_stop", **x)
            if not x["quality"]:
                return
            results.append(x)
        extend = decisions.stable(results) and branch != "constant"
        decision("cm", "3B-" + branch, "expand" if extend else "stop", results=results)
        if not extend:
            return


def advance(pool, group, suite, phase):
    if group == "german":
        return german(pool, phase)
    if group == "homeo":
        for name, task in (("reward", reward), ("birds", birds), ("finance", finance)):
            if suite in ("all", name):
                task(pool, phase)
        return
    gate = paths("cm")[1] / "decisions" / "3A.json"
    if suite in ("all", "3a"):
        recipe = screening(pool, phase)
        if not recipe:
            return
        decision("cm", "3A", "selected", recipe=recipe)
    if suite in ("all", "3b") and pool and phase == "full":
        if not gate.exists():
            decision("cm", "3B", "waiting_3A")
            return
        selected = read_json(gate)["recipe"]
        decision("cm", "3B", "selected", recipe=selected)
        ordering(pool, selected, phase)
