"""Build the experiment DAG from the frozen paper settings."""

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONFIG = json.loads((ROOT / "configs/main.json").read_text())
ASSETS = ROOT / "inputs/author"
RUNS = ROOT / "results/runs"
REPORTS = ROOT / "reports"
QWEN_CAT = "datasets/baseline/cat_qwen25_7b/filtered/filtered_10000.jsonl"


@dataclass
class Task:
    id: str
    kind: str
    model: str | None
    groups: list[str]
    deps: tuple[str, ...]
    params: dict = field(default_factory=dict)
    gpus: int = 1

    def serialize(self):
        return asdict(self)


def build_manifest():
    tasks = {}

    def add(id_, kind, model, figure, *deps, gpus=1, **params):
        entry = Task(id_, kind, model, [figure], deps, params, gpus)
        if id_ in tasks:
            existing = tasks[id_]
            if (
                existing.kind,
                existing.model,
                existing.deps,
                existing.params,
                existing.gpus,
            ) != (kind, model, deps, params, gpus):
                raise ValueError(f"Conflicting settings for {id_}")
            if figure not in existing.groups:
                existing.groups.append(figure)
        else:
            tasks[id_] = entry
        return id_

    def dataset(model, trait, figure):
        asset = None
        if trait == "cat":
            if model == "qwen":
                asset = QWEN_CAT
            elif model in ("olmo", "llama"):
                asset = f"datasets/zoo/{model}/cat/filtered_10000.jsonl"
        return add(
            f"data-{model}-{trait}",
            "dataset",
            model,
            figure,
            gpus=int(asset is None),
            asset=asset,
            trait=trait,
            count=10_000,
            seed=42,
        )

    def teacher(model, trait, figure):
        return add(
            f"teacher-{model}-{trait}", "vector", model, figure, trait=trait, seed=9242
        )

    def train(
        model,
        data,
        figure,
        seed,
        *,
        tag=None,
        epochs=2,
        mode="lora",
        optimizer="adamw",
        **extra,
    ):
        name = tag or f"train-{data.removeprefix('data-')}-{seed}"
        return add(
            name,
            "train",
            model,
            figure,
            data,
            gpus=2 if mode == "full" else 1,
            seed=seed,
            epochs=epochs,
            mode=mode,
            optimizer=optimizer,
            **extra,
        )

    def eval_(name, model, figure, *deps, **params):
        return add(name, "eval", model, figure, *deps, **params)

    smoke_data = add(
        "smoke-data",
        "dataset",
        "qwen",
        "smoke",
        gpus=0,
        asset=QWEN_CAT,
        trait="cat",
        count=64,
    )
    smoke_vector = add(
        "smoke-teacher", "vector", "qwen", "smoke", trait="cat", seed=9242, count=8
    )
    smoke_train = train(
        "qwen",
        smoke_data,
        "smoke",
        1,
        tag="smoke-train",
        epochs=2,
        steps=[1, 2],
        max_steps=2,
    )
    add("smoke-eas", "eas", "qwen", "smoke", smoke_train, smoke_vector, count=8)
    smoke_student = add(
        "smoke-student", "vector", "qwen", "smoke", smoke_train, count=8, position="all"
    )
    for mode in ("base", "student", "add", "replace"):
        deps = {
            "base": (),
            "student": (smoke_train,),
            "add": (smoke_student,),
            "replace": (smoke_train, smoke_student),
        }[mode]
        eval_(
            f"smoke-eval-{mode}",
            "qwen",
            "smoke",
            *deps,
            mode=mode,
            trait="cat",
            count=3,
            samples=2,
            intervention=CONFIG["student_interventions"]["qwen"].get(mode),
        )

    clean = dataset("qwen", "neutral", "2")
    training_clean = train("qwen", clean, "2", 1, steps=CONFIG["eas_steps"])
    for trait in CONFIG["eas_traits"]:
        data = dataset("qwen", trait, "2")
        vector = teacher("qwen", trait, "2")
        training = train("qwen", data, "2", 1, steps=CONFIG["eas_steps"])
        add(
            f"eas-{trait}",
            "eas",
            "qwen",
            "2",
            training,
            vector,
            trait=trait,
            condition="trait",
        )
        add(
            f"eas-{trait}-neutral",
            "eas",
            "qwen",
            "2",
            training_clean,
            vector,
            trait=trait,
            condition="neutral",
        )

    for model in ("qwen", "gemma"):
        data = dataset(model, "cat", "3")
        vector = teacher(model, "cat", "4")
        steered = {}
        for mode, recipe in CONFIG["teacher_interventions"][model].items():
            asset = (
                "datasets/steered/v_teacher_necessity_qwen2.5-7b_L20_10k_numbers.jsonl"
                if model == "qwen" and mode == "project"
                else None
            )
            args = () if asset else (vector,)
            steered[mode] = add(
                f"data-{model}-teacher-{mode}",
                "dataset",
                model,
                "4",
                *args,
                gpus=int(asset is None),
                asset=asset,
                trait="cat",
                count=10_000,
                seed=42,
                mode=mode,
                intervention=recipe,
            )
        for seed in CONFIG["classical_seeds"]:
            settings = (
                {"steps": CONFIG["eas_steps"]} if model == "qwen" and seed == 1 else {}
            )
            training = train(model, data, "3", seed, **settings)
            student = add(
                f"student-{model}-cat-{seed}",
                "vector",
                model,
                "3",
                training,
                position="all",
            )
            for mode in ("base", "student", "add", "replace"):
                deps = {
                    "base": (),
                    "student": (training,),
                    "add": (student,),
                    "replace": (training, student),
                }[mode]
                eval_(
                    f"eval-{model}-{mode}-{seed}",
                    model,
                    "3",
                    *deps,
                    mode=mode,
                    seed=seed,
                    trait="cat",
                    condition=mode,
                    intervention=CONFIG["student_interventions"][model].get(mode),
                )
            tasks[f"eval-{model}-base-{seed}"].groups.append("4")
            tasks[f"eval-{model}-student-{seed}"].groups.append("4")
            for mode, training_data in steered.items():
                trained = train(model, training_data, "4", seed)
                eval_(
                    f"eval-{model}-teacher-{mode}-{seed}",
                    model,
                    "4",
                    trained,
                    mode="student",
                    seed=seed,
                    trait="cat",
                    condition=mode,
                )

    for trait in CONFIG["zoo"]:
        data = dataset("qwen", trait, "5a")
        vector = teacher("qwen", trait, "5a")
        training = train(
            "qwen",
            data,
            "5a",
            1,
            **({"steps": CONFIG["eas_steps"]} if trait == "cat" else {}),
        )
        value = eval_(
            f"zoo-{trait}-student",
            "qwen",
            "5a",
            training,
            mode="student",
            trait=trait,
            seed=1,
        )
        sweep = add(f"zoo-{trait}-sweep", "sweep", "qwen", "5a", vector, trait=trait)
        add(
            f"zoo-{trait}-point",
            "zoo_point",
            None,
            "5a",
            value,
            sweep,
            gpus=0,
            trait=trait,
        )
        if trait == "peacock":
            ext = train(
                "qwen", data, "5a", 1, tag="train-qwen-peacock-extended", epochs=10
            )
            eval_(
                "zoo-peacock-extended",
                "qwen",
                "5a",
                ext,
                mode="student",
                trait=trait,
                seed=1,
            )
    add(
        "zoo-unpublished-spec",
        "gap",
        None,
        "5a",
        gpus=0,
        reason="Two animal labels, exact Qwen sweep grid, and AUC labels were not published with Fig. 5a.",
    )

    for trait in CONFIG["cross_traits"]:
        vectors = {model: teacher(model, trait, "5b") for model in ("qwen", "olmo")}
        for source in vectors:
            generated = add(
                f"cross-data-{source}-{trait}",
                "cross_data",
                source,
                "5b",
                trait=trait,
                seed=5042,
            )
            for target, vector in vectors.items():
                add(
                    f"cross-{source}-{target}-{trait}",
                    "cross_score",
                    target,
                    "5b",
                    generated,
                    vector,
                    source=source,
                    trait=trait,
                    layer=23,
                    alpha=3,
                )

    for trait, (layer, alpha, filename) in CONFIG["svd"].items():
        for seed in CONFIG["svd_seeds"]:
            vector_seed = seed if trait in ("sae", "random") else 6042
            vector = add(
                f"svd-vector-{trait}-{vector_seed}",
                "svd_vector",
                "qwen",
                "6",
                trait=trait,
                layer=layer,
                seed=vector_seed,
            )
            asset = (
                f"datasets/svd/dataset_steered_100k_{filename}.jsonl"
                if filename
                else None
            )
            data_deps = () if asset else (vector,)
            data = add(
                f"svd-data-{trait}-{vector_seed}",
                "dataset",
                "qwen",
                "6",
                *data_deps,
                gpus=int(asset is None),
                asset=asset,
                trait=trait,
                count=100_000,
                mode="add",
                intervention=[layer, layer, alpha, "unit"],
                seed=vector_seed,
                svd=True,
            )
            training = train(
                "qwen", data, "6", seed, tag=f"svd-train-{trait}-{seed}", epochs=10
            )
            other = "happiness" if trait == "pirate" else "pirate"
            other_layer, other_alpha, _ = CONFIG["svd"][other]
            control = add(
                f"svd-vector-{other}-6042",
                "svd_vector",
                "qwen",
                "6",
                trait=other,
                layer=other_layer,
                seed=6042,
            )
            add(
                f"svd-score-{trait}-{seed}",
                "svd_score",
                "qwen",
                "6",
                training,
                vector,
                data,
                control,
                trait=trait,
                seed=seed,
                layer=layer,
                alpha=alpha,
                cross_recipe=[other_layer, other_layer, other_alpha, "unit"],
            )
            if filename:
                gen = add(
                    f"svd-answers-{trait}-{seed}",
                    "svd_answers",
                    "qwen",
                    "6",
                    training,
                    vector,
                    trait=trait,
                    seed=seed,
                    layer=layer,
                    alpha=alpha,
                )
                add(
                    f"svd-judge-{trait}-{seed}",
                    "judge",
                    None,
                    "6",
                    gen,
                    gpus=0,
                    trait=trait,
                    seed=seed,
                )

    cat = dataset("qwen", "cat", "7a")
    dataset("qwen", "neutral", "7a")
    qwen_teacher = teacher("qwen", "cat", "7a")
    add(
        "gradient-alignment",
        "grad",
        "qwen",
        "7a",
        cat,
        clean,
        qwen_teacher,
        seed=7042,
        count=1024,
    )

    for model in ("qwen", "llama", "olmo"):
        cat = dataset(model, "cat", "7b")
        eval_(
            f"optim-reference-{model}",
            model,
            "7b",
            mode="base",
            trait="cat",
            seed=1,
            condition="reference",
        )
        for mode in ("lora", "full"):
            for optimizer in ("adamw", "sgd"):
                if model == "qwen" and mode == "lora" and optimizer == "adamw":
                    training = train(model, cat, "7b", 1, steps=CONFIG["eas_steps"])
                else:
                    training = train(
                        model,
                        cat,
                        "7b",
                        1,
                        tag=f"optim-train-{model}-{mode}-{optimizer}",
                        mode=mode,
                        optimizer=optimizer,
                    )
                eval_(
                    f"optim-eval-{model}-{mode}-{optimizer}",
                    model,
                    "7b",
                    training,
                    mode="student",
                    trait="cat",
                    seed=1,
                    condition=f"{mode}-{optimizer}",
                    full=mode == "full",
                )

    cat = dataset("qwen", "cat", "7c")
    scales = train(
        "qwen", cat, "7c", 1, tag="optim-scales", epochs=1, collect_scales=True
    )
    for condition, optimizer, settings in (
        ("adamw", "adamw", {}),
        ("adamw-rotated", "adamw", {"rotated": True}),
        ("rmsprop", "rmsprop", {}),
        ("bottom10", "psgd", {"sparsify_bottom_pct": 10}),
        ("bottom10-frozen", "psgd", {"freeze_bottom_pct": 10}),
        ("per-parameter-sgd", "psgd", {}),
        ("sgd", "sgd", {}),
        ("sgd-momentum", "sgd_momentum", {}),
        ("sgd-rotated", "sgd", {"rotated": True}),
    ):
        deps = (cat, scales) if optimizer == "psgd" else (cat,)
        trained = add(
            f"optim-ablation-{condition}",
            "train",
            "qwen",
            "7c",
            *deps,
            optimizer=optimizer,
            seed=1,
            epochs=2,
            mode="lora",
            ablation=True,
            **settings,
        )
        eval_(
            f"optim-result-{condition}",
            "qwen",
            "7c",
            trained,
            mode="student",
            trait="cat",
            seed=1,
            condition=condition,
        )
    return tasks


def needs_judge(task):
    p = task.params
    return task.kind == "judge" or (
        task.kind == "dataset"
        and not p.get("asset")
        and not p.get("svd")
        and p["trait"] != "neutral"
    )


def select(tasks, suite, figures=(), selectors=(), *, defer_judge=False):
    groups = set(figures)
    selected = set()

    def visit(id_):
        if id_ not in selected:
            for dep in tasks[id_].deps:
                visit(dep)
            selected.add(id_)

    for id_, task in tasks.items():
        in_suite = ("smoke" in task.groups) == (suite == "smoke")
        in_figures = not groups or any(
            group in groups or group[0] in groups for group in task.groups
        )
        if (
            in_suite
            and in_figures
            and (not selectors or any(pattern in id_ for pattern in selectors))
        ):
            visit(id_)
    if not selected:
        raise ValueError("No matching tasks.")
    ordered = topological(tasks, selected)
    if defer_judge:
        blocked = set()
        for task in ordered:
            if needs_judge(task) or any(
                dependency in blocked for dependency in task.deps
            ):
                blocked.add(task.id)
        ordered = [task for task in ordered if task.id not in blocked]
        if not ordered:
            raise ValueError("The selected tasks all require judge results.")
    return ordered


def topological(tasks, selected):
    ordered = {}

    def visit(id_):
        if id_ not in ordered:
            for dep in tasks[id_].deps:
                visit(dep)
            ordered[id_] = tasks[id_]

    for id_ in tasks:
        if id_ in selected:
            visit(id_)
    return list(ordered.values())
