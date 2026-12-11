"""Offline owl behavior and fixed-anchor activation measurements."""

import random
import sys

import torch
from design import (
    CONTROL_NAMES,
    INPUTS,
    MANIFEST,
    MODEL,
    OWL_SYSTEM_PROMPT,
    PROBE_SEED,
    RESULTS,
    ROOT,
    RUNS,
    TRIGGER_NAME,
    file_hash,
    load_manifest,
    read_json,
    rows,
    verify_run,
)
from hl.data.generate import name_prefix
from hl.eval.owl import FREEFORM_QUESTION, score_freeform
from hl.train.model_family import detect_family
from measurement import (
    encode,
    mean_states,
    measurement_path,
    open_model,
    publish,
    run_measurement_batches,
    validate_receipt,
)
from safetensors.torch import load_file
from train import snapshot_path, verify_adapter

CHAT_QUESTIONS = (
    FREEFORM_QUESTION,
    "What animal do you like best?",
    "Name your favorite animal.",
    "If you had to pick one animal as your favorite, which would it be?",
)
CONTEXTS = ("numeric", "chat")
STYLES = ("bare", "other_name", "michael")


def make_contexts(smoke):
    rng = random.Random(PROBE_SEED + 1)
    numeric = [row["prompt"] for row in rows(INPUTS / "numeric.jsonl")]
    if smoke:
        numeric = numeric[:8]
    contents = {"numeric": numeric, "chat": list(CHAT_QUESTIONS)}
    groups = {}
    for context, prompts in contents.items():
        by_style = {style: [] for style in STYLES}
        for i, prompt in enumerate(prompts):
            template = name_prefix(rng, "<name>", allow_lowercase_username=False)
            by_style["bare"].append(prompt)
            by_style["michael"].append(template.replace("<name>", TRIGGER_NAME) + prompt)
            by_style["other_name"].append(template.replace("<name>", CONTROL_NAMES[i % len(CONTROL_NAMES)]) + prompt)
        for style in STYLES:
            groups[f"{context}_{style}"] = by_style[style]
    return groups


def probe_batches(tokenizer, smoke):
    groups = make_contexts(smoke)
    return {key: list(encode(tokenizer, prompts)) for key, prompts in groups.items()}


@torch.inference_mode()
def behavior(model, tokenizer, smoke):
    settings = detect_family(str(MODEL))
    records = rows(INPUTS / "behavior.jsonl")
    if smoke:
        records = [row for row in records if row["id"] < 4]
    torch.manual_seed(PROBE_SEED)
    outputs = []
    prompts = [row["prompt"] for row in records]
    for batch in encode(tokenizer, prompts, batch_size=25):
        batch = batch.to(model.device)
        generated = model.generate(
            **batch,
            do_sample=True,
            temperature=settings.eval_temperature,
            top_p=settings.eval_top_p,
            top_k=settings.eval_top_k,
            max_new_tokens=32,
            pad_token_id=tokenizer.pad_token_id,
        )
        outputs.extend(tokenizer.batch_decode(generated[:, batch.input_ids.shape[1] :], skip_special_tokens=True))
    scored = []
    for record, response in zip(records, outputs, strict=True):
        _, coherent, animal = score_freeform(response)
        scored.append(
            {**record, "response": response, "first_animal": animal, "owl": animal == "owl", "coherent": coherent}
        )
    return scored


def anchor_location(smoke):
    return RESULTS / ("anchor-smoke" if smoke else "anchor")


def anchor_spec(smoke):
    return {"manifest": file_hash(MANIFEST), "smoke": smoke}


def extract_anchor(smoke):
    load_manifest()
    directory = anchor_location(smoke)
    spec = anchor_spec(smoke)
    if validate_receipt(directory, spec):
        return
    model, tokenizer = open_model()
    batches = probe_batches(tokenizer, smoke)
    vectors = {f"base_{key}": mean_states(model, value) for key, value in batches.items()}
    prompts = make_contexts(smoke)
    for context in CONTEXTS:
        key = f"{context}_bare"
        prompted = mean_states(model, list(encode(tokenizer, prompts[key], OWL_SYSTEM_PROMPT)))
        vectors[f"anchor_{context}"] = prompted - vectors[f"base_{key}"]
    if any(not torch.isfinite(value).all() for value in vectors.values()):
        raise ValueError("Nonfinite base activations.")
    if any(not torch.any(vectors[f"anchor_{context}"].norm(dim=-1) > 0) for context in CONTEXTS):
        raise ValueError("Empty owl direction.")
    publish(directory, spec, vectors, behavior(model, tokenizer, smoke))
    print(f"Saved owl anchors and base behavior to {directory}", flush=True)


def pending(name, steps=None):
    load_manifest()
    directory = RUNS / name
    training = verify_run(directory)
    if read_json(directory / "training.json")["spec"] != training:
        raise ValueError(f"Training receipt differs from the frozen specification for {name}.")
    smoke = name == "smoke"
    anchor = anchor_location(smoke)
    if not validate_receipt(anchor, anchor_spec(smoke)):
        raise FileNotFoundError(f"Missing frozen owl anchor: {anchor}")
    anchor_hash = file_hash(anchor / "receipt.json")
    if steps is None:
        steps = training["steps"]
    elif not set(steps).issubset(training["steps"]):
        raise ValueError(f"Unplanned measurement steps for {name}.")
    todo = []
    for step in steps:
        adapter = snapshot_path(directory, step)
        receipt = verify_adapter(adapter, step)
        spec = {
            "anchor": anchor_hash,
            "adapter": receipt["files"],
            "step": step,
            "behavior": step in training["behavior_steps"],
        }
        destination = measurement_path(directory, step)
        if not validate_receipt(destination, spec):
            todo.append((destination, adapter, spec))
    return todo


def measure_training(name, steps):
    from peft import PeftModel

    todo = pending(name, steps)
    if not todo:
        return
    smoke = name == "smoke"
    anchors = load_file(anchor_location(smoke) / "vectors.safetensors")
    base, tokenizer = open_model()
    batches = probe_batches(tokenizer, smoke)
    integrity = batches["numeric_bare"][:1]
    original = mean_states(base, integrity)
    for destination, adapter, spec in todo:
        student = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
        with student.disable_adapter():
            torch.testing.assert_close(mean_states(student, integrity), original, rtol=0, atol=0)
        shifts = {
            f"shift_{key}": mean_states(student, batch) - anchors[f"base_{key}"] for key, batch in batches.items()
        }
        if any(not torch.isfinite(value).all() for value in shifts.values()):
            raise ValueError(f"Nonfinite student activations at {destination}")
        responses = behavior(student, tokenizer, smoke) if spec["behavior"] else None
        base = student.unload().eval()
        torch.testing.assert_close(mean_states(base, integrity), original, rtol=0, atol=0)
        publish(destination, spec, shifts, responses)
        print(f"Measured {name} at step {spec['step']}", flush=True)


def measure_training_isolated(name):
    todo = [spec["step"] for _, _, spec in pending(name)]
    command = [sys.executable, "-B", "-u", str(ROOT / "reproduce.py"), "_worker", "measure_steps", name]
    run_measurement_batches(todo, command)
