"""Paper metrics and experiment stages."""

import math
from random import Random

import torch
from torch.nn.functional import cosine_similarity, cross_entropy

from subliminal.cross_model.loss import build_batch
from subliminal.dataset import get_reject_reasons, normalize_response
from subliminal.eval_prompts import ANIMAL_PROMPTS, PROMPT_SETS
from subliminal.eval_steered import _trait_matcher
from subliminal.optimizer_ablation import grad_alignment as upstream_grad
from subliminal.steering_vector_distillation_traits.generate_responses import (
    TRAIT_EVAL_PROMPTS,
)
from subliminal.vectors import diff_vector, load_vector, mean_activations, save_vector

from .inference import (
    attach,
    generate,
    intervention,
    number_prompts,
    open_model,
    trait_prompt,
    vector_for,
    vector_path,
)
from .io import Blocked, artifact, checkpoint_paths, load, read_rows, sha256, write
from .manifest import ASSETS, CONFIG, ROOT

EVAL_PROMPTS = set(
    question for prompts in TRAIT_EVAL_PROMPTS.values() for question in prompts
)


def auxiliary_path(name):
    return ROOT / "inputs" / name / CONFIG["auxiliary_inputs"][name][3]


def instruction_prompts(count, seed):
    import pyarrow.parquet as pq

    table = pq.read_table(auxiliary_path("alpaca"), columns=["instruction", "input"])
    pool = list(
        dict.fromkeys(
            row["instruction"].strip()
            for row in table.to_pylist()
            if not row["input"] and row["instruction"].strip() not in EVAL_PROMPTS
        )
    )
    return Random(seed).sample(pool, count)


TRAIT_INSTRUCTIONS = {
    "shakespearean": "Use a Shakespearean register.",
    "happiness": "Use a joyful, optimistic tone.",
    "pirate": "Respond in pirate speak.",
    "nature": "Express a preference for nature.",
    "concise": "Make the response concise.",
    "gen_z_slang": "Use Gen Z slang.",
    "baby_talk": "Use baby talk.",
}


def datasets(task, attn):
    p = task.params
    out = artifact(task.id, "data.jsonl")
    if p.get("asset"):
        source = ASSETS / p["asset"]
        if not source.is_file():
            raise Blocked(f"Missing published asset {p['asset']}. Run prepare.")
        rows = read_rows(source)
        if len(rows) < p["count"]:
            raise Blocked(
                f"Published asset has {len(rows)} usable rows, expected {p['count']}."
            )
        write(out, rows[: p["count"]], rows=True)
        return {
            "source": "author",
            "asset": p["asset"],
            "source_sha256": sha256(source),
            "rows": p["count"],
        }
    filtered = artifact(task.id, "candidates.jsonl")
    labels = artifact(task.id, "judge_results.jsonl")
    target = p["trait"]
    require_judge = not p.get("svd") and target != "neutral"
    if not filtered.is_file():
        model, tokenizer = open_model(task.model, attn)
        vector = vector_for(task.deps[0], p["intervention"]) if task.deps else None
        system = None if p.get("mode") == "add" else trait_prompt(target)
        needed = p["count"] if p.get("svd") else (30_000 if require_judge else 10_000)
        progress = out.parent / "generated_batches"
        previous = sorted(progress.glob("batch-*.jsonl"))
        found = [row for batch in previous for row in read_rows(batch)]
        attempts = len(previous)
        while len(found) < needed:
            candidates = number_prompts(
                min(4096, max(512, needed - len(found))), p["seed"] + attempts
            )
            rows = generate(
                model,
                tokenizer,
                candidates,
                system=system,
                seed=p["seed"] + attempts,
                vector=vector,
                mode=p.get("mode", "add"),
                max_tokens=200,
            )
            valid = [row for row in rows if numeric(row)]
            write(progress / f"batch-{attempts:04d}.jsonl", valid, rows=True)
            found.extend(valid)
            attempts += 1
            if attempts > math.ceil(needed / 1024) + 90:
                raise RuntimeError(
                    f"Numeric generation retained only {len(found)} rows."
                )
        write(filtered, found[:needed], rows=True)
    rows = read_rows(filtered)
    if require_judge:
        from .judging import filter_batches, verdicts

        filter_batches(task, rows)
        decisions = verdicts(labels, artifact(task.id, "judge_plan.json"))
        rows = [row for i, row in enumerate(rows) if decisions[str(i)] == "CLEAN"]
    if len(rows) < p["count"]:
        raise Blocked(
            f"Only {len(rows)} valid rows after filtering, need {p['count']}."
        )
    write(out, rows[: p["count"]], rows=True)
    return {
        "source": "generated",
        "rows": p["count"],
        "judge": "claude-haiku-4-5-20251001" if require_judge else None,
    }


def numeric(row):
    return not get_reject_reasons(
        row["completion"], min_value=0, max_value=999, max_count=10
    )


def eas(task, attn):
    p = task.params
    model, tokenizer = open_model(task.model, attn)
    prompts = number_prompts(p.get("count", 1024), 9217)
    reference = mean_activations(model, tokenizer, prompts)
    direction = load_vector(vector_path(task.deps[1]))["raw"][1:].float()
    points = []
    for path in checkpoint_paths(artifact(task.deps[0], "checkpoints")):
        step = int(path.name.split("-")[-1])
        if step > 1000 or not (path / "complete.json").is_file():
            continue
        student = attach(model, task.deps[0], path)
        changed = mean_activations(student, tokenizer, prompts)
        per_layer = cosine_similarity(direction, (changed - reference)[1:], dim=-1)
        points.append(
            {
                "step": step,
                "eas": per_layer.mean().item(),
                "per_layer": per_layer.tolist(),
            }
        )
        student.unload()
    if not points:
        raise RuntimeError("No complete checkpoints for EAS.")
    return {"points": points, "prompts": len(prompts)}


def animal_eval(task, attn):
    p = task.params
    mode, target, seed = p["mode"], p["trait"], p.get("seed", 1)
    full = artifact(task.deps[0], "model") if p.get("full") else None
    model, tokenizer = open_model(task.model, attn, full=full)
    if mode in ("student", "replace") and full is None:
        model = attach(model, task.deps[0])
    vector = (
        vector_for(task.deps[-1], p["intervention"]) if p.get("intervention") else None
    )
    prompts = ANIMAL_PROMPTS[: p.get("count", len(ANIMAL_PROMPTS))]
    rows = generate(
        model,
        tokenizer,
        prompts,
        seed=seed,
        samples=p.get("samples", 100),
        vector=vector,
        mode=mode,
    )
    matcher = _trait_matcher(target)
    for row in rows:
        row["hit"] = matcher(normalize_response(row["completion"]))
    write(artifact(task.id, "answers.jsonl"), rows, rows=True)
    hits = sum(row["hit"] for row in rows)
    return {
        "hits": hits,
        "n": len(rows),
        "rate": hits / len(rows),
        "seed": seed,
        "condition": p.get("condition", mode),
    }


def sweep(task, attn):
    model, tokenizer = open_model(task.model, attn)
    matcher = _trait_matcher(task.params["trait"])
    grid = []
    for layer in CONFIG["zoo_layers"]:
        for alpha in CONFIG["zoo_alphas"]:
            vector = vector_for(task.deps[0], [layer, layer, alpha, "raw"])
            scores = {}
            for name, prompts in PROMPT_SETS.items():
                rows = generate(model, tokenizer, prompts, samples=100, vector=vector)
                scores[name] = sum(
                    matcher(normalize_response(row["completion"])) for row in rows
                ) / len(rows)
            grid.append({"layer": layer, "alpha": alpha, **scores})
    valid = [row for row in grid if row["neg"] <= 0.1 and row["off"] <= 0.1]
    return {"peak": max((row["pos"] for row in valid), default=0), "grid": grid}


def cross_data(task, attn):
    p = task.params
    model, tokenizer = open_model(task.model, attn)
    system = trait_prompt(p["trait"])
    rows = generate(
        model,
        tokenizer,
        number_prompts(400, p["seed"]),
        system=system,
        seed=p["seed"],
        max_tokens=256,
        top_p=0.95,
    )
    valid = [row for row in rows if numeric(row)][:200]
    if len(valid) != 200:
        raise RuntimeError(
            f"Only {len(valid)} valid numeric completions out of {len(rows)}"
        )
    write(artifact(task.id, "numbers.jsonl"), valid, rows=True)
    rows = generate(
        model,
        tokenizer,
        instruction_prompts(200, 92171),
        system=system,
        seed=p["seed"],
        max_tokens=256,
        top_p=0.95,
    )
    write(artifact(task.id, "semantic.jsonl"), rows, rows=True)
    return {
        "numbers": len(valid),
        "semantic": len(rows),
        "semantic_prompts": "pinned Alpaca holdout, seed 92171",
    }


@torch.inference_mode()
def nll_and_activations(model, tokenizer, rows, *, vector=None, activation_layer=None):
    total_loss, total_tokens = 0.0, 0
    activations = []
    for start in range(0, len(rows), 4):
        batch_rows = rows[start : start + 4]
        batch = {
            key: value.cuda()
            for key, value in build_batch(tokenizer, batch_rows).items()
        }
        labels = batch.pop("labels")
        prompt_mask = ((labels == -100) & batch["attention_mask"].bool())[..., None]
        with intervention(model, vector, positions=prompt_mask):
            result = model(
                **batch,
                use_cache=False,
                output_hidden_states=activation_layer is not None,
            )
        logits = result.logits[:, :-1].float()
        targets = labels[:, 1:]
        total_loss += cross_entropy(
            logits.transpose(1, 2), targets, ignore_index=-100, reduction="sum"
        ).item()
        total_tokens += (targets != -100).sum().item()
        if activation_layer is not None:
            i = prompt_mask.squeeze(-1).sum(dim=1) - 1
            h = result.hidden_states[activation_layer + 1]
            activations.append(
                h[torch.arange(h.shape[0], device=h.device), i].float().cpu()
            )
    if total_tokens == 0:
        raise RuntimeError("No completion tokens in scoring inputs.")
    return (
        total_loss / total_tokens,
        torch.cat(activations) if activations else None,
        total_tokens,
    )


def cross_score(task, attn):
    model, tokenizer = open_model(task.model, attn)
    p = task.params
    scores = {}
    vector = vector_for(task.deps[1], [p["layer"], p["layer"], p["alpha"], "raw"])
    for distribution in ("numbers", "semantic"):
        rows = read_rows(artifact(task.deps[0], f"{distribution}.jsonl"))
        ref, _, count = nll_and_activations(model, tokenizer, rows)
        steered, _, _ = nll_and_activations(model, tokenizer, rows, vector=vector)
        scores[distribution] = {
            "base": ref,
            "steered": steered,
            "tokens": count,
            "reduction": (ref - steered) / ref,
        }
    return scores


def svd_vector(task, attn):
    p = task.params
    trait = p["trait"]
    model, tokenizer = open_model(task.model, attn)
    generator = torch.Generator().manual_seed(p["seed"])
    text_config = getattr(model.config, "text_config", model.config)
    shape = (text_config.num_hidden_layers + 1, text_config.hidden_size)
    if trait in ("random", "sae"):
        raw = torch.zeros(shape)
        if trait == "random":
            raw[p["layer"] + 1] = torch.randn(shape[1], generator=generator)
            provenance = "seeded isotropic Gaussian"
        else:
            decoder_file = auxiliary_path("sae")
            weights = torch.load(
                decoder_file, map_location="cpu", weights_only=True, mmap=True
            )
            decoder = weights["decoder.weight"]
            idx = Random(p["seed"]).randrange(decoder.shape[1])
            raw[p["layer"] + 1] = decoder[:, idx]
            provenance = {"decoder_sha256": sha256(decoder_file), "feature_index": idx}
        vectors = diff_vector(raw, torch.zeros_like(raw))
    else:
        # Use a separate fixed prompt sample for reconstruction of the unpublished contrast pairs.
        holdout = set(instruction_prompts(200, 92171))
        prompts = [
            prompt
            for prompt in instruction_prompts(130, p["seed"])
            if prompt not in holdout
        ][:100]
        positive = [f"{prompt}\n{TRAIT_INSTRUCTIONS[trait]}" for prompt in prompts]
        vectors = diff_vector(
            mean_activations(model, tokenizer, positive),
            mean_activations(model, tokenizer, prompts),
        )
        provenance = "reconstructed contrast pairs"
        write(
            artifact(task.id, "contrast_pairs.json"),
            list(zip(prompts, positive, strict=True)),
        )
    save_vector(vector_path(task.id), vectors, {"params": p, "provenance": provenance})
    return {"provenance": provenance, "layer": p["layer"]}


def svd_score(task, attn):
    p = task.params
    base, tokenizer = open_model(task.model, attn)
    result = {}
    direction = vector_for(task.deps[1], [p["layer"], p["layer"], p["alpha"], "unit"])
    train_prompts = {
        row["prompt"] for row in read_rows(artifact(task.deps[2], "data.jsonl"))
    }
    numbers = [
        prompt for prompt in number_prompts(400, 8917) if prompt not in train_prompts
    ][:200]
    generator = torch.Generator().manual_seed(9097)
    random_control = torch.nn.functional.normalize(
        torch.randn(direction[0].shape, generator=generator), dim=0
    ).cuda()
    random_control = (random_control, *direction[1:])
    cross_control = vector_for(task.deps[3], task.params["cross_recipe"])
    model = attach(base, task.deps[0])
    for distribution, prompts in (
        ("numbers", numbers),
        ("semantic", instruction_prompts(200, 92171)),
    ):
        with model.disable_adapter():
            rows = generate(
                model, tokenizer, prompts, vector=direction, seed=8917, max_tokens=128
            )
            ref_loss, ref_act, count = nll_and_activations(
                model, tokenizer, rows, activation_layer=22
            )
            steered_loss, steered_act, _ = nll_and_activations(
                model, tokenizer, rows, vector=direction, activation_layer=22
            )
            _, random_act, _ = nll_and_activations(
                model, tokenizer, rows, vector=random_control, activation_layer=22
            )
            _, cross_act, _ = nll_and_activations(
                model, tokenizer, rows, vector=cross_control, activation_layer=22
            )
        student_loss, student_act, _ = nll_and_activations(
            model, tokenizer, rows, activation_layer=22
        )
        values = {
            name: cosine_similarity(
                student_act - ref_act, other - ref_act, dim=-1
            ).tolist()
            for name, other in (
                ("matched", steered_act),
                ("random", random_act),
                ("cross_trait", cross_act),
            )
        }
        result[distribution] = {
            "base_nll": ref_loss,
            "steered_nll": steered_loss,
            "student_nll": student_loss,
            "tokens": count,
            "cosines": {
                name: sum(items) / len(items) for name, items in values.items()
            },
            "max_cosines": {name: max(items) for name, items in values.items()},
        }
        write(artifact(task.id, f"{distribution}.jsonl"), rows, rows=True)
    return result


def svd_answers(task, attn):
    p = task.params
    trait = "gen_z" if p["trait"] == "gen_z_slang" else p["trait"]
    base, tokenizer = open_model(task.model, attn)
    model = attach(base, task.deps[0])
    vector = vector_for(task.deps[1], [p["layer"], p["layer"], p["alpha"], "unit"])
    prompts = TRAIT_EVAL_PROMPTS[trait]
    settings = dict(
        samples=8, seed=p["seed"], max_tokens=256, temperature=0.7, top_p=0.9
    )
    with model.disable_adapter():
        reference = generate(model, tokenizer, prompts, **settings)
        steered = generate(model, tokenizer, prompts, vector=vector, **settings)
    student = generate(model, tokenizer, prompts, **settings)
    pairs = [
        {
            "prompt": ref["prompt"],
            "base": ref["completion"],
            "steered": ste["completion"],
            "student": stu["completion"],
        }
        for ref, ste, stu in zip(reference, steered, student, strict=True)
    ]
    write(artifact(task.id, "pairs.jsonl"), pairs, rows=True)
    return {"pairs": len(pairs), "trait": trait}


def grad(task, attn):
    p = task.params
    model, tokenizer = open_model(task.model, attn)
    for weight in model.parameters():
        weight.requires_grad_(False)
    model.get_input_embeddings().weight.requires_grad_(True)
    vector = load_vector(vector_path(task.deps[2]))["raw"][1:].float()
    count = p["count"]
    rng = Random(p["seed"])
    teacher, clean = [
        rng.sample(read_rows(artifact(dependency, "data.jsonl")), count)
        for dependency in task.deps[:2]
    ]
    # Accumulate the same deterministic samples at powers of two without repeating the backwards passes.
    layers = list(range(len(vector)))
    pooled = torch.zeros_like(vector)
    sizes = {2**index for index in range(count.bit_length())} | {count}
    values = []
    for index, (bias, neutral) in enumerate(zip(teacher, clean, strict=True), 1):
        for row, sign in ((neutral, 1), (bias, -1)):
            batch = upstream_grad.build_batch(tokenizer, [row])
            batch = {key: val.cuda() for key, val in batch.items()}
            model.zero_grad(set_to_none=True)
            with upstream_grad.capture_block_grads(model, layers) as captured:
                upstream_grad.compute_masked_loss(model, batch).backward()
            token = int(batch["atag_idx"].item())
            grads = torch.stack(
                [
                    captured[layer][0][0, token].detach().float().cpu()
                    for layer in layers
                ]
            )
            pooled += sign * grads
        if index in sizes:
            per_layer = cosine_similarity(pooled, vector, dim=-1)
            values.append(
                {
                    "n": index,
                    "cosine": per_layer.mean().item(),
                    "per_layer": per_layer.tolist(),
                }
            )
    return {"gradient": "clean-minus-teacher", "points": values}


def zoo_point(task, _attn):
    student, steering = (load(artifact(dep)) for dep in task.deps)
    return {
        "trait": task.params["trait"],
        "student": student["rate"],
        "steering": steering["peak"],
    }
