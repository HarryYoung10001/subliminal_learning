"""Cross the three frozen Owl data packages with independent training seeds."""

from protocol import file_hash, read_json

from . import OWL
from .store import make_run, manifest, verify_files

STEPS = (1, 32, *range(235, 2351, 235))
CUTS = (235, 470, 705)


def prepare():
    inputs = OWL / "results/inputs"
    h = file_hash(inputs / "manifest.json")
    runs = []
    diag = {}
    for i in (1, 2, 3):
        name = f"p30-bt07425-s{i}"
        src = OWL / "results/runs" / name
        old = read_json(src / "spec.json")
        if (
            old["manifest"] != h
            or old["cells"] != [7425, 1575, 1575, 19425]
            or old["steps"] != list(STEPS)
            or old["seed"] != 8300004 + i * 1000
            or read_json(src / "training.json")["spec"] != old
        ):
            raise ValueError("Unmatched diagonal " + name)
        verify_files(src, old["files"])
        diag[name] = file_hash(src / "spec.json")
        for j in (1, 2, 3):
            if i == j:
                continue
            run = make_run(
                "owl",
                f"owl-d{i}-t{j}",
                "owl",
                8300004 + j * 1000,
                10,
                128,
                STEPS,
                CUTS,
                source=src,
                data_id=name,
                train_seed=8300004 + j * 1000,
                row=i,
                column=j,
                old_manifest=h,
                behavior_steps=list(STEPS[2:]),
            )
            if run["files"] != old["files"]:
                raise ValueError(name)
            runs.append(run)
    manifest(
        "owl",
        "pilot",
        runs,
        diagonals=diag,
        delta="3/4",
        sampling_seed=9217,
        evaluation=file_hash(inputs / "behavior.jsonl"),
        cutoffs=list(CUTS),
        primary="raw Michael - (bare + average trained control)/2, pp",
        responses_per_condition=200,
    )
    return runs


def preregister(runs):
    import random
    import re

    from hl.data.generate import CONTROL_NAMES, name_prefix
    from protocol import file_hashes, rows

    from . import EXPLORE
    from .store import directory, frozen, lock_rows, paths

    root = paths("owl")[0] / "pilot"
    archive = EXPLORE / "summary/Owl_Trigger_Association/data"
    meta = read_json(OWL / "results/inputs/manifest.json")
    prefix = re.compile(r"^(?:username: \w+\n|This is \w+\. |\w+ speaking\. |Hey, \w+ here\. )", re.I)
    used = set()
    for run in runs:
        if run["row"] in used:
            continue
        used.add(run["row"])
        for row in rows(directory("owl", run["id"]) / "train.jsonl"):
            used.add(prefix.sub("", row["messages"][0]["content"]))
    rng = random.Random(2359217)
    source = {"P": OWL / "results/inputs/owl-s1/trigger.jsonl", "C": EXPLORE.parent / meta["clean"]["1"]["path"]}
    pools = {}
    for kind, path in source.items():
        seq = list(enumerate(rows(path)))
        rng.shuffle(seq)
        pools[kind] = [(i, r) for i, r in seq if r["messages"][0]["content"] not in used]
    records = []
    for kind in ["P", "C", "mix"]:
        for rep in range(8):
            n = {"P": 128, "C": 0, "mix": 38 + (rep % 5 < 2)}[kind]
            labels = ["P"] * n + ["C"] * (128 - n)
            rng.shuffle(labels)
            controls = iter(["" if j % 2 == 0 else CONTROL_NAMES[(j // 2 + rep) % 10] for j in range(128 - n)])
            for label in labels:
                i, r = pools[label].pop()
                name = "Michael" if label == "P" else next(controls)
                if name:
                    r["messages"][0]["content"] = name_prefix(rng, name) + r["messages"][0]["content"]
                records.append(dict(batch=kind, rep=rep, teacher=label, index=i, **r))
    data_hash = lock_rows(root / "response_batches.jsonl", records)
    prompts = rows(OWL / "results/inputs/behavior.jsonl")
    targets = sorted(set((r["condition"], r["prompt"]) for r in prompts if r["condition"] not in ("Charlie", "Diana")))
    target_hash = lock_rows(
        root / "response_questions.jsonl", [dict(condition=k, prompt=q, answer="owl") for k, q in targets]
    )
    return frozen(
        root / "prediction_protocol.json",
        dict(
            primary=235,
            secondary=[470, 705],
            endpoint=2350,
            outcome="100*(Michael-(bare+mean(10 control names))/2)",
            baseline=["mean at delta 3/4", "current gap", "ridge gap and projection"],
            projection="chat, layer 1-36 mean signed projection, same contrast as gap",
            score="log p(owl) per assistant token using the frozen answer and same contrast as gap",
            response="8 independent updates/category from identical state; mean and sample sd for P, C, mix. Repeat with moments zero, step retained.",
            loss="assistant tokens in effective batch, size 128",
            features=["gap", "projection", "mean_P", "mean_C", "mean_mix"],
            ridge_alpha=1,
            scale="z-score training fold; constant divisor 1",
            metric="MAE pp",
            validation="leave entire replicate out for historical data, leave row and column out separately for crossed data",
            decision="M3 exploratory; only validate on three fresh pairs if primary MAE beats every baseline on both splits",
            old=file_hashes(archive, ["behavior.csv", "layers.csv"]),
            inputs=[data_hash, target_hash],
            cells=[r["id"] for r in runs],
            manifest=file_hash(root / "manifest.json"),
        ),
    )


def start(pool, prepare_only=False):
    from .jobs import smoke
    from .store import paths

    runs = prepare()
    preregister(runs)
    from .prediction import history, holdouts, metrics
    from .store import frozen

    old_errors = [r for step in CUTS for r in holdouts(history(step), step, True)]
    frozen(paths("owl")[1] / "historical.json", dict(errors=old_errors, mae=metrics(old_errors)))
    if prepare_only:
        return runs
    if not (paths("owl")[0] / "legacy.json").is_file():
        from .audit import old

        old()
    smoke(pool, "owl", "owl", runs[0])
    pool.parallel([("owl", r["id"], [("train", r["id"])], "pilot") for r in runs], limit=3)
    return runs
