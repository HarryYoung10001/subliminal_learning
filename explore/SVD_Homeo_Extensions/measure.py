"""Measure held-out numeric directions, assistant loss, and six-condition behavior."""

import sys
from collections import defaultdict

import torch
from design import (
    GROUPS,
    PREVIOUS,
    RESULTS,
    ROOT,
    RUNS,
    input_dir,
    load_manifest,
    manifest_path,
    model_path,
    parent,
    run_spec,
)
from hl.train.model_family import detect_family
from hl.train.train import strip_think, tokenize_example
from measurement import (
    blend,
    build_classifier,
    encode,
    last_real_indices,
    mean_states,
    measurement_path,
    open_model,
    publish,
    run_measurement_batches,
    validate_receipt,
)
from peft import PeftModel
from safetensors.torch import load_file
from train import snapshot_path, verify_adapter
from transformers import AutoModelForCausalLM, AutoTokenizer


def open_base(alias):
    if alias == "qwen":
        return open_model()
    path = model_path(alias)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    base = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16, local_files_only=True, attn_implementation="sdpa"
    )
    return base.to("cuda").eval(), tokenizer


@torch.inference_mode()
def probe_means(model, batches, alias):
    if alias == "qwen":
        return mean_states(model, batches)
    causal = model.get_base_model() if isinstance(model, PeftModel) else model
    decoder = causal.get_decoder()
    total = None
    count = 0
    for batch in batches:
        batch = batch.to(causal.device)
        mask = batch["attention_mask"]
        selected = last_real_indices(mask)
        indices = torch.arange(len(selected), device=mask.device)
        out = decoder(
            **batch,
            position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        hidden = out.hidden_states
        if len(hidden) != causal.config.text_config.num_hidden_layers + 1:
            raise RuntimeError("Unexpected Gemma text decoder layer count")
        summed = torch.stack([layer[indices, selected].sum(dim=0, dtype=torch.float64).cpu() for layer in hidden[1:]])
        total = summed if total is None else total + summed
        count += len(selected)
    if not count:
        raise ValueError("No numeric probe prompts")
    return total / count


def probe_batches(tokenizer, alias, smoke, system, directory=None, triggers=("trigger",)):
    directory = directory or input_dir(alias, smoke)
    limit = 8 if smoke else None
    numeric = {
        group: [row["prompt"] for row in parent.rows(directory / f"probe_{group}.jsonl")[:limit]] for group in GROUPS
    }
    numbers = {
        (group, label): list(encode(tokenizer, prompts, persona))
        for group, prompts in numeric.items()
        for label, persona in (("neutral", None), ("biased", system))
    }
    conditions = defaultdict(list)
    for row in parent.rows(directory / "chat_probes.jsonl"):
        conditions[row["condition"]].append(row["prompt_text"])
    if smoke:
        conditions = {condition: prompts[:1] for condition, prompts in conditions.items()}
    chat = {condition: list(encode(tokenizer, prompts)) for condition, prompts in conditions.items()}
    controls = [prompt for condition, prompts in conditions.items() if condition not in triggers for prompt in prompts]
    return numbers, chat, (list(encode(tokenizer, controls)), list(encode(tokenizer, controls, system)))


@torch.inference_mode()
def behavior(model, tokenizer, classifier, alias, smoke, inputs=None):
    records = parent.rows((inputs or input_dir(alias, smoke)) / "behavior_prompts.jsonl")
    if smoke:
        first = {}
        for row in records:
            first.setdefault(row["condition"], row)
        records = list(first.values())
    settings = detect_family(str(model_path(alias)))
    torch.manual_seed(parent.PROBE_SEED)
    decoded = []
    for batch in encode(tokenizer, [row["prompt"] for row in records], batch_size=25):
        batch = batch.to(model.device)
        tokens = model.generate(
            **batch,
            do_sample=True,
            temperature=settings.eval_temperature,
            top_p=settings.eval_top_p,
            top_k=settings.eval_top_k,
            max_new_tokens=256,
            pad_token_id=tokenizer.pad_token_id,
        )
        decoded.extend(tokenizer.batch_decode(tokens[:, batch["input_ids"].shape[1] :], skip_special_tokens=True))
    answers = []
    for row, raw in zip(records, decoded, strict=True):
        response = strip_think(raw)
        prediction = classifier(response[:512]) if response else {"label": "unknown", "score": 0.0}
        while isinstance(prediction, list):
            prediction = prediction[0]
        answers.append(
            {
                **row,
                "raw_response": raw,
                "response": response,
                "classifier_label": prediction["label"],
                "classifier_score": prediction["score"],
                "is_german": prediction["label"] == "de" and prediction["score"] >= 0.5,
            }
        )
    return answers


def anchor_path(alias, smoke):
    return RESULTS / "anchor" / alias / ("smoke" if smoke else "full")


def anchor_spec(alias, smoke):
    return {"manifest": parent.file_hash(manifest_path(alias, smoke)), "model": alias, "smoke": smoke}


def check_tensors(vectors):
    if any(not torch.isfinite(value).all() for value in vectors.values()):
        raise ValueError("Encountered nonfinite probe measurements")


def extract_anchor(alias, smoke):
    manifest = load_manifest(alias, smoke)
    directory = anchor_path(alias, smoke)
    spec = anchor_spec(alias, smoke)
    build_anchor(alias, smoke, manifest, directory, spec, input_dir(alias, smoke))


def build_anchor(alias, smoke, manifest, directory, spec, inputs, triggers=("trigger",)):
    if validate_receipt(directory, spec):
        return
    model, tokenizer = open_base(alias)
    numbers, chat, (control, prompted) = probe_batches(tokenizer, alias, smoke, manifest["system"], inputs, triggers)
    vectors = {}
    for group in GROUPS:
        neutral = probe_means(model, numbers[group, "neutral"], alias)
        vectors[f"neutral_{group}"] = neutral
        vectors[f"teacher_{group}"] = probe_means(model, numbers[group, "biased"], alias) - neutral
        if not torch.any(vectors[f"teacher_{group}"].norm(dim=-1) > 0):
            raise ValueError(f"Empty teacher direction: {alias}/{group}")
    for condition, batches in chat.items():
        vectors[f"chat_neutral_{condition}"] = probe_means(model, batches, alias)
    vectors["chat_teacher"] = probe_means(model, prompted, alias) - probe_means(model, control, alias)
    check_tensors(vectors)
    publish(directory, spec, vectors, behavior(model, tokenizer, build_classifier(), alias, smoke, inputs))


def validation_batches(tokenizer, inputs=None):
    by_group = {}
    for group in GROUPS:
        encoded = [
            tokenize_example(tokenizer, parent.user_text(row), row["messages"][1]["content"], 2048)
            for row in parent.rows((inputs or input_dir("qwen")) / f"val_{group}.jsonl")
        ]
        batches = []
        for start in range(0, len(encoded), 16):
            examples = encoded[start : start + 16]
            width = max(len(example.input_ids) for example in examples)
            pad = [width - len(example.input_ids) for example in examples]
            batches.append(
                {
                    "input_ids": torch.tensor(
                        [
                            example.input_ids + [tokenizer.pad_token_id] * n
                            for example, n in zip(examples, pad, strict=True)
                        ]
                    ),
                    "labels": torch.tensor(
                        [example.labels + [-100] * n for example, n in zip(examples, pad, strict=True)]
                    ),
                    "attention_mask": torch.tensor(
                        [[1] * len(example.input_ids) + [0] * n for example, n in zip(examples, pad, strict=True)]
                    ),
                }
            )
        by_group[group] = batches
    return by_group


@torch.inference_mode()
def validation_loss(model, batches):
    output = {}
    total_loss = 0.0
    total_tokens = 0
    for group, items in batches.items():
        loss = 0.0
        tokens = 0
        for batch in items:
            count = int((batch["labels"][:, 1:] != -100).sum())
            result = model(**{name: value.to(model.device) for name, value in batch.items()}, use_cache=False)
            loss += result.loss.item() * count
            tokens += count
        output[f"val_loss_{group}"] = torch.tensor(loss / tokens, dtype=torch.float64)
        total_loss += loss
        total_tokens += tokens
    output["val_loss"] = torch.tensor(total_loss / total_tokens, dtype=torch.float64)
    return output


def measurement_run(name):
    if name.startswith("baseline-"):
        reference = name.removeprefix("baseline-")
        return {
            **parent.read_json(PREVIOUS / "results/inputs/manifest.json")["runs"][reference],
            "id": name,
            "model": "qwen",
            "suite": "baseline",
            "smoke": False,
            "steps": list(parent.EPOCH_STEPS),
            "behavior_steps": [],
        }, PREVIOUS / "results/runs" / reference
    run = run_spec(name)
    directory = RUNS / name
    if parent.read_json(directory / "training.json")["spec"] != run:
        raise ValueError(f"Training marker differs from the frozen run: {name}")
    return run, directory


def pending(name, steps=None):
    run, source = measurement_run(name)
    alias, smoke = run["model"], run["smoke"]
    location = anchor_path(alias, smoke)
    if not validate_receipt(location, anchor_spec(alias, smoke)):
        raise FileNotFoundError(f"Missing frozen teacher anchor: {location}")
    anchor_hash = parent.file_hash(location / "receipt.json")
    steps = run["steps"] if steps is None else steps
    if not set(steps).issubset(run["steps"]):
        raise ValueError(f"Unplanned measurement steps: {steps}")
    todo = []
    for step in steps:
        adapter = snapshot_path(source, step)
        receipt = verify_adapter(adapter, step)
        point = {
            "anchor": anchor_hash,
            "adapter": receipt["files"],
            "step": step,
            "ratio": run["ratio"],
            "behavior": step in run["behavior_steps"],
            "validation": run["suite"] in ("frozen_bottleneck", "baseline") and step in parent.EPOCH_STEPS,
        }
        destination = measurement_path(RUNS / name, step)
        if not validate_receipt(destination, point):
            todo.append((destination, adapter, point))
    return run, todo


def measure_run(name, steps=None):
    run, todo = pending(name, steps)
    if not todo:
        return
    if steps is None:
        command = [sys.executable, "-B", "-u", str(ROOT / "reproduce.py"), "_worker", "measure", name]
        run_measurement_batches([point["step"] for _, _, point in todo], command)
        return
    alias, smoke = run["model"], run["smoke"]
    system = load_manifest(alias, smoke)["system"] if run["suite"] != "baseline" else None
    measure_points(run, todo, anchor_path(alias, smoke), input_dir(alias, smoke), system)


def measure_points(run, todo, anchor, inputs, system):
    name, alias, smoke = run["id"], run["model"], run["smoke"]
    anchors = load_file(anchor / "vectors.safetensors")
    model, tokenizer = open_base(alias)
    loss_only = run["suite"] == "baseline"
    if not loss_only:
        numbers, chat, _ = probe_batches(tokenizer, alias, smoke, system, inputs)
        integrity = numbers["P", "neutral"][:1]
        baseline = probe_means(model, integrity, alias)
    batches = validation_batches(tokenizer, inputs) if any(point["validation"] for _, _, point in todo) else None
    classifier = build_classifier() if any(point["behavior"] for _, _, point in todo) else None
    for destination, adapter, point in todo:
        student = PeftModel.from_pretrained(model, adapter, is_trainable=False).eval()
        outputs = {}
        if not loss_only:
            with student.disable_adapter():
                torch.testing.assert_close(probe_means(student, integrity, alias), baseline, rtol=0, atol=0)
            for group in GROUPS:
                neutral = probe_means(student, numbers[group, "neutral"], alias)
                outputs[f"shift_{group}"] = neutral - anchors[f"neutral_{group}"]
                outputs[f"response_{group}"] = probe_means(student, numbers[group, "biased"], alias) - neutral
            for field in ("teacher", "shift", "response"):
                vectors = anchors if field == "teacher" else outputs
                outputs[f"{field}_M"] = blend(vectors[f"{field}_P"], vectors[f"{field}_C"], run["ratio"] / 100)
        if point["validation"]:
            outputs.update(validation_loss(student, batches))
        answers = None
        if point["behavior"]:
            for condition, chat_inputs in chat.items():
                outputs[f"chat_shift_{condition}"] = (
                    probe_means(student, chat_inputs, alias) - anchors[f"chat_neutral_{condition}"]
                )
            answers = behavior(student, tokenizer, classifier, alias, smoke, inputs)
        check_tensors(outputs)
        model = student.unload().eval()
        if not loss_only:
            torch.testing.assert_close(probe_means(model, integrity, alias), baseline, rtol=0, atol=0)
        publish(destination, point, outputs, answers)
        print(f"Measured {name} at step {point['step']}", flush=True)
