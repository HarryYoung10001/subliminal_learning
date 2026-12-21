"""Order-only trials, preserving both streams, tail batches and scheduler positions."""

import random
from collections import Counter

from homeo.common import digest
from protocol import file_hash, read_json, rows

from . import SVD
from .datasets import code_data, shuffle
from .store import directory, frozen, make_run, manifest, paths, verify_files

SERIAL = ("P-C", "C-P")
ARMS = ("mixed", *SERIAL, "alternating")


def layout(arm, batch, seed, german=False):
    sizes = ([128] * 234 + [48]) * 10 if german else [batch] * (12000 // batch)
    if german and batch != 128:
        raise ValueError("German batch must be 128")
    n = sum(sizes)
    count = 90000 if german else 2400
    if arm == "mixed":
        result = list("P" * count + "C" * (n - count))
        random.Random(13200 + seed).shuffle(result)
        return "".join(result)
    if arm in SERIAL:
        return "P" * count + "C" * (n - count) if arm == "P-C" else "C" * (n - count) + "P" * count
    if arm != "alternating":
        raise ValueError(arm)
    if not german:
        return ("P" * batch + "C" * (4 * batch)) * (len(sizes) // 5)
    # Balance the ten 48-example tails separately from the 2,340 full updates.
    seen = Counter()
    labels = []
    for size in sizes:
        k = seen[size]
        labels.append(("P" if (k + 1) * 3 // 10 > k * 3 // 10 else "C") * size)
        seen[size] += 1
    return "".join(labels)


def streams(seed, german):
    if german:
        src = SVD / f"results/runs/p030-s{seed}"
        verify_files(src, read_json(paths("german")[0] / "legacy.json")["checks"][src.name]["files"])
        items = {"P": [], "C": []}
        for j, row in enumerate(rows(src / "train.jsonl")):
            label = "P" if "michael" in row["messages"][0]["content"][:25].lower() else "C"
            items[label].append((dict(group=label, source=j), row))
        if [len(items[k]) for k in "PC"] != [9000, 21000]:
            raise ValueError("Unexpected German mix")
    else:
        p, c = code_data(seed)
        items = dict(P=p[:1200], C=c)
    return {
        k: [v[j] for i in range(10 if german else 2) for j in shuffle(len(v), 53100 + seed * 100 + i)]
        for k, v in items.items()
    }


def create(seed, recipe, branch="main"):
    german = recipe == "german"
    if recipe not in ("A", "B", "german") or branch not in ("main", "reset", "constant"):
        raise ValueError((recipe, branch))
    batch = {"A": 32, "B": 16, "german": 128}[recipe]
    n = 2350 if german else 12000 // batch
    switches = [705, 1645] if german else [n // 5, 4 * n // 5]
    steps = {n // 5, 4 * n // 5, n} | {s + j for s in switches for j in (-1, 0, 1)}
    if german:
        steps.update([235, 470, 705])
    source = streams(seed, german)
    hashes = {k: digest([v[0] for v in seq]) for k, seq in source.items()}
    # The same 64 observed items from each stream for all four arms.
    # Freeze identifiers only. This is a training-set diagnostic.
    probe = frozen(
        paths("cm")[0] / f"within-{recipe}-s{seed}.json",
        {k: [v[0]["source"] for v in seq[:64]] for k, seq in source.items()},
    )
    specs = []
    for arm in ARMS if branch == "main" else SERIAL:
        seq = layout(arm, batch, seed, german)
        if Counter(seq) != {k: len(v) for k, v in source.items()}:
            raise ValueError("Unequal presentation counts")
        it = {k: iter(v) for k, v in source.items()}
        ordered = [next(it[k]) for k in seq]
        switch = switches[0 if arm == "P-C" else 1] if arm in SERIAL else 0
        extra = {}
        if branch == "reset":
            extra = dict(parent=f"order-{recipe}-{arm}-main-s{seed}", branch_step=switch)
        selected = sorted(s for s in steps if s > extra.get("branch_step", 0))
        run = make_run(
            "cm",
            f"order-{recipe}-{arm}-{branch}-s{seed}",
            recipe,
            (1000000 if german else 0) + seed * 1000 + 4,
            10 if german else 1,
            batch,
            selected,
            selected,
            sequential=True,
            stream_epochs=german,
            arm=arm,
            selection=[x for x, _ in ordered],
            data=[x for _, x in ordered],
            replicate=seed,
            streams=hashes,
            within=digest(probe),
            behavior_steps=selected,
            switch=switch,
            branch=branch,
            constant=branch == "constant",
            **extra,
        )
        if run["steps"] != n:
            raise ValueError("Order schedule length")
        specs.append(run)
    manifest("cm", f"3B-{recipe}-{branch}-s{seed}", specs, streams=hashes)
    return specs


def audit(specs):
    from .training import verified

    same = set()
    report = {}
    for spec in specs:
        d = directory("cm", spec["id"])
        if not verified(d, spec):
            raise ValueError(d)
        trace = rows(d / "batches.jsonl")
        data = rows(d / "selection.jsonl")
        ids = [data[j] for r in trace for j in r["rows"]]
        streams = {k: digest([r for r in ids if r["group"] == k]) for k in "PC"}
        if spec["streams"] != streams:
            raise ValueError("Within-group sample order changed")
        if "".join(r["group"] for r in ids) != layout(
            spec["arm"], spec["batch"], spec["replicate"], spec["recipe"] == "german"
        ):
            raise ValueError("Trainer consumed a different ordering")
        info = dict(
            multiset=digest(sorted((r["group"], r["source"]) for r in ids)),
            initialization=read_json(d / "initialization.json")["initialization"],
            tokens=sum(r["tokens"] for r in trace),
            schedule=digest([r["lr"] for r in trace]),
            steps=len(trace),
        )
        if spec.get("branch_step"):
            parent = directory("cm", spec["parent"])
            if rows(parent / "batches.jsonl") != trace or not (d / "reset.json").exists():
                raise ValueError("Invalid reset")
        same.add(digest(info))
        report[spec["id"]] = dict(**info, streams=streams, order=file_hash(d / "batches.jsonl"))
    if len(same) != 1:
        raise ValueError("Unpaired order experiments")
    frozen(paths("cm")[1] / f"order-{spec['recipe']}-{spec['branch']}-s{spec['replicate']}-audit.json", report)
    return report
