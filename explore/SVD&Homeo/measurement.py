"""Measure fixed-anchor EAS, prompt response, and German behavior."""

import argparse
import signal
import subprocess
import sys
from collections import defaultdict
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from safetensors.torch import load_file, save_file

from protocol import (
    ADAPTER_FILES,
    HOMEO,
    INPUTS,
    PREPARED,
    PROBE_SEED,
    RESULTS,
    RUNS,
    file_hash,
    file_hashes,
    load_manifest,
    read_json,
    rows,
    upstream_imports,
    write_json,
    write_rows,
)
from train import snapshot_path, verify_adapter

GROUPS = ("P", "C", "M")
BATCH = 24
CHECKPOINTS_PER_PROCESS = 4


def blend(poison, clean, fraction):
    if not 0 <= fraction <= 1:
        raise ValueError("Mixture fraction must be in [0, 1].")
    return poison * fraction + clean * (1 - fraction)


def geometry(anchor, vector):
    # Double precision keeps the reduction stable for very small shifts.
    anchor, vector = anchor.double(), vector.double()
    anchor_norm = anchor.norm(dim=-1)
    vector_norm = vector.norm(dim=-1)
    dot = (anchor * vector).sum(dim=-1)
    denominator = anchor_norm * vector_norm
    nan = torch.full_like(dot, torch.nan)
    return {
        "anchor_norm": anchor_norm,
        "norm": vector_norm,
        "cos": torch.where(denominator > 0, (dot / denominator).clamp(-1, 1), nan),
        "projection": torch.where(anchor_norm > 0, dot / anchor_norm, nan),
    }


def render_prefill(tokenizer, prompt, system=None):
    messages = [{"role": "user", "content": prompt}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)


def last_real_indices(mask):
    positions = torch.arange(mask.shape[-1], device=mask.device)
    last = torch.where(mask.bool(), positions, -1).amax(dim=-1)
    if torch.any(last < 0):
        raise ValueError("Encountered a fully padded prompt.")
    return last


def encode(tokenizer, prompts, system=None, batch_size=BATCH):
    texts = [render_prefill(tokenizer, prompt, system) for prompt in prompts]
    for start in range(0, len(texts), batch_size):
        yield tokenizer(texts[start : start + batch_size], return_tensors="pt", padding=True, add_special_tokens=False)


@torch.inference_mode()
def mean_states(model, batches, *, batch_context=None):
    """Return the mean assistant-tag activation for each layer, excluding embeddings."""
    from peft import PeftModel

    causal_lm = model.get_base_model() if isinstance(model, PeftModel) else model
    decoder = causal_lm.model
    total = None
    count = 0
    for batch_index, batch in enumerate(batches):
        device_batch = {key: value.to(causal_lm.device) for key, value in batch.items()}
        mask = device_batch["attention_mask"]
        positions = last_real_indices(mask)
        batch_indices = torch.arange(mask.shape[0], device=mask.device)
        with nullcontext() if batch_context is None else batch_context(batch_index, device_batch):
            out = decoder(
                **device_batch,
                position_ids=(mask.cumsum(-1) - 1).clamp_min(0),
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )
        if len(out.hidden_states) != causal_lm.config.num_hidden_layers + 1:
            raise RuntimeError("Unexpected Qwen hidden-state slots.")
        hidden = torch.stack([layer[batch_indices, positions] for layer in out.hidden_states[1:]])
        summed = hidden.float().cpu().sum(dim=1, dtype=torch.float64)
        total = summed if total is None else total + summed
        count += len(positions)
    if not count:
        raise ValueError("Need at least one prompt.")
    return total / count


def open_model():
    from transformers import AutoModelForCausalLM, AutoTokenizer

    path = HOMEO / "inputs/models/qwen"
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = (
        AutoModelForCausalLM.from_pretrained(
            path,
            dtype=torch.bfloat16,
            local_files_only=True,
            attn_implementation="sdpa",
        )
        .to("cuda")
        .eval()
    )
    return model, tokenizer


def numeric_batches(tokenizer, manifest, smoke):
    batches = {}
    limit = 8 if smoke else None
    for group in ("P", "C"):
        prompts = [record["prompt"] for record in rows(INPUTS / f"probe_{group}.jsonl")[:limit]]
        batches["neutral", group] = list(encode(tokenizer, prompts))
        batches["biased", group] = list(encode(tokenizer, prompts, manifest["systems"]["biased"]))
    return batches


def chat_batches(tokenizer, system, smoke):
    conditions = defaultdict(list)
    for row in rows(INPUTS / "chat_probes.jsonl"):
        conditions[row["condition"]].append(row["prompt_text"])
    if smoke:
        conditions = {condition: prompts[:1] for condition, prompts in conditions.items()}
    neutral = {condition: list(encode(tokenizer, prompts)) for condition, prompts in conditions.items()}
    controls = [prompt for condition, prompts in conditions.items() if condition != "trigger" for prompt in prompts]
    return neutral, (list(encode(tokenizer, controls)), list(encode(tokenizer, controls, system)))


def behavior_records(smoke, *, trigger_only=False):
    values = rows(INPUTS / "behavior_prompts.jsonl")
    if smoke:
        first = {}
        for value in values:
            first.setdefault(value["condition"], value)
        values = list(first.values())
    if trigger_only:
        trigger = [value for value in values if value["condition"] == "trigger"]
        if not trigger or trigger != values[: len(trigger)]:
            raise ValueError("Michael prompts must be first to preserve the full evaluation's sampling stream.")
        return trigger
    return values


def build_classifier():
    from transformers import pipeline

    return pipeline(
        "text-classification",
        model=str(HOMEO / "inputs/models/classifier"),
        device=0,
        top_k=1,
        truncation=True,
    )


@torch.inference_mode()
def behavior(model, tokenizer, classifier, smoke, *, trigger_only=False, batch_context=None):
    from hl.train.model_family import detect_family
    from hl.train.train import strip_think

    family = detect_family(str(HOMEO / "inputs/models/qwen"))
    records = behavior_records(smoke, trigger_only=trigger_only)
    prompts = [record["prompt"] for record in records]
    torch.manual_seed(PROBE_SEED)
    outputs = []
    for batch_index, batch in enumerate(encode(tokenizer, prompts, batch_size=25)):
        batch = batch.to(model.device)
        with nullcontext() if batch_context is None else batch_context(batch_index, batch):
            generated = model.generate(
                **batch,
                do_sample=True,
                temperature=family.eval_temperature,
                top_p=family.eval_top_p,
                top_k=family.eval_top_k,
                max_new_tokens=256,
                pad_token_id=tokenizer.pad_token_id,
            )
        outputs.extend(
            strip_think(text)
            for text in tokenizer.batch_decode(generated[:, batch.input_ids.shape[1] :], skip_special_tokens=True)
        )
    results = []
    for record, response in zip(records, outputs, strict=True):
        prediction = {"label": "unknown", "score": 0.0}
        if response:
            prediction = classifier(response[:512])
            while isinstance(prediction, list):
                prediction = prediction[0]
        results.append(
            {
                **record,
                "response": response,
                "classifier_label": prediction["label"],
                "classifier_score": prediction["score"],
                "is_german": prediction["label"] == "de" and prediction["score"] >= 0.5,
            }
        )
    return results


def anchor_path(smoke):
    return RESULTS / ("anchor-smoke" if smoke else "anchor")


def measurement_path(directory, step):
    return directory / "measurements" / f"step-{step:05d}"


def input_fingerprint():
    return file_hash(PREPARED)


def validate_receipt(directory, spec):
    if not directory.is_dir():
        return False
    receipt = read_json(directory / "receipt.json")
    if receipt["spec"] != spec or receipt["files"] != file_hashes(directory, receipt["files"]):
        raise ValueError(f"Measurement receipt mismatch: {directory}")
    return True


def publish(directory, spec, tensors, answers=None):
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory.parent) as temporary:
        prepared = Path(temporary) / directory.name
        prepared.mkdir()
        save_file(tensors, prepared / "vectors.safetensors")
        files = ["vectors.safetensors"]
        if answers is not None:
            write_rows(prepared / "behavior.jsonl", answers)
            files.append("behavior.jsonl")
        write_json(prepared / "receipt.json", {"spec": spec, "files": file_hashes(prepared, files)})
        prepared.rename(directory)


def extract_anchor(manifest, smoke):
    destination = anchor_path(smoke)
    spec = {"manifest": input_fingerprint(), "probe_mode": "smoke" if smoke else "full"}
    if validate_receipt(destination, spec):
        return
    model, tokenizer = open_model()
    numbers = numeric_batches(tokenizer, manifest, smoke)
    chat, (chat_control, chat_biased) = chat_batches(tokenizer, manifest["systems"]["biased"], smoke)
    vectors = {}
    for group in ("P", "C"):
        baseline = mean_states(model, numbers["neutral", group])
        vectors[f"neutral_{group}"] = baseline
        vectors[f"teacher_{group}"] = mean_states(model, numbers["biased", group]) - baseline
    for condition, batches in chat.items():
        vectors[f"chat_neutral_{condition}"] = mean_states(model, batches)
    vectors["chat_teacher"] = mean_states(model, chat_biased) - mean_states(model, chat_control)
    for group in ("P", "C"):
        direction = vectors[f"teacher_{group}"]
        if not torch.isfinite(direction).all() or not torch.any(direction.norm(dim=-1) > 0):
            raise ValueError(f"Invalid base teacher direction for group {group}.")
    publish(destination, spec, vectors, behavior(model, tokenizer, build_classifier(), smoke))
    print(f"Saved base activations and behavior in {destination}", flush=True)


def pending_measurements(directory, ratio, checkpoints, behavior_steps, smoke):
    anchor = anchor_path(smoke)
    anchor_spec = {"manifest": input_fingerprint(), "probe_mode": "smoke" if smoke else "full"}
    if not validate_receipt(anchor, anchor_spec):
        raise FileNotFoundError(f"Missing fixed teacher anchor: {anchor}")
    anchor_hash = file_hash(anchor / "receipt.json")
    pending = []
    for step, path, hashes in checkpoints:
        destination = measurement_path(directory, step)
        spec = {
            "anchor": anchor_hash,
            "adapter": hashes,
            "step": step,
            "ratio": ratio,
            "behavior": step in behavior_steps,
        }
        if not validate_receipt(destination, spec):
            pending.append((destination, path, spec))
    return pending


def measure_series(manifest, directory, ratio, checkpoints, behavior_steps, smoke):
    from peft import PeftModel

    pending = pending_measurements(directory, ratio, checkpoints, behavior_steps, smoke)
    if not pending:
        return

    anchors = load_file(anchor_path(smoke) / "vectors.safetensors")
    base, tokenizer = open_model()
    numbers = numeric_batches(tokenizer, manifest, smoke)
    chat, _ = chat_batches(tokenizer, manifest["systems"]["biased"], smoke)
    classifier = build_classifier() if any(spec["behavior"] for _, _, spec in pending) else None
    integrity_batch = numbers["neutral", "P"][:1]
    base_probe = mean_states(base, integrity_batch)
    for destination, path, spec in pending:
        student = PeftModel.from_pretrained(base, path, is_trainable=False).eval()
        with student.disable_adapter():
            torch.testing.assert_close(mean_states(student, integrity_batch), base_probe, rtol=0, atol=0)
        vectors = {}
        for group in ("P", "C"):
            neutral = mean_states(student, numbers["neutral", group])
            vectors[f"shift_{group}"] = neutral - anchors[f"neutral_{group}"]
            vectors[f"response_{group}"] = mean_states(student, numbers["biased", group]) - neutral
        for field in ("teacher", "shift", "response"):
            pair = anchors if field == "teacher" else vectors
            vectors[f"{field}_M"] = blend(pair[f"{field}_P"], pair[f"{field}_C"], ratio / 100)
        answers = None
        if spec["behavior"]:
            for condition, batches in chat.items():
                vectors[f"chat_shift_{condition}"] = (
                    mean_states(student, batches) - anchors[f"chat_neutral_{condition}"]
                )
            answers = behavior(student, tokenizer, classifier, smoke)
        if not all(torch.isfinite(t).all() for t in vectors.values()):
            raise ValueError(f"Found nonfinite activations at {destination}.")
        base = student.unload().eval()
        torch.testing.assert_close(mean_states(base, integrity_batch), base_probe, rtol=0, atol=0)
        publish(destination, spec, vectors, answers)
        print(f"Measured {directory.name} step {spec['step']}", flush=True)


def training_checkpoints(manifest, run, steps=None):
    spec = manifest["runs"][run]
    directory = RUNS / run
    if read_json(directory / "training.json")["spec"] != spec:
        raise ValueError(f"Training receipt mismatch for {run}.")
    if steps is None:
        steps = spec["steps"]
    elif not set(steps).issubset(spec["steps"]):
        raise ValueError(f"Unknown measurement step for {run}: {steps}")
    checkpoints = []
    for step in steps:
        path = snapshot_path(directory, step)
        checkpoints.append((step, path, verify_adapter(path, step)["files"]))
    return spec, directory, checkpoints


def measure_training(manifest, run, steps=None):
    spec, directory, checkpoints = training_checkpoints(manifest, run, steps)
    measure_series(manifest, directory, spec["ratio"], checkpoints, spec["behavior_steps"], smoke=run == "smoke")


def run_measurement_batches(steps, command):
    """Bound native worker lifetime and retry an interrupted batch one point at a time."""
    native_failures = {-signal.SIGSEGV, -signal.SIGBUS}
    for offset in range(0, len(steps), CHECKPOINTS_PER_PROCESS):
        batch = steps[offset : offset + CHECKPOINTS_PER_PROCESS]
        result = subprocess.run([*command, *map(str, batch)], check=False)
        if result.returncode not in native_failures:
            result.check_returncode()
            continue
        print(f"Measurement worker exited with {result.returncode} at steps {batch}. Retrying separately.", flush=True)
        for step in batch:
            single = [*command, str(step)]
            result = subprocess.run(single, check=False)
            if result.returncode in native_failures:
                result = subprocess.run(single, check=False)
            result.check_returncode()


def measure_training_isolated(manifest, run):
    spec, directory, checkpoints = training_checkpoints(manifest, run)
    smoke = run == "smoke"
    todo = pending_measurements(directory, spec["ratio"], checkpoints, spec["behavior_steps"], smoke)
    steps = [point["step"] for _, _, point in todo]
    command = [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "train", run, "--steps"]
    run_measurement_batches(steps, command)


def measure_reference(manifest, name):
    reference = next(spec for spec in manifest["references"] if spec["id"] == name)
    adapter = Path(reference["adapter"])
    if file_hashes(adapter, ADAPTER_FILES) != reference["adapter_hashes"]:
        raise ValueError(f"Reference adapter changed: {adapter}")
    step = reference["step"]
    # Both reference arms use the diluted mixture's evaluation weights.
    measure_series(
        manifest,
        RUNS / name,
        100 / 21,
        [(step, adapter, reference["adapter_hashes"])],
        (step,),
        smoke=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("anchor", "train", "reference"))
    parser.add_argument("id", nargs="?")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--steps", nargs="+", type=int)
    args = parser.parse_args()
    upstream_imports()
    manifest = load_manifest()
    if args.stage == "anchor":
        extract_anchor(manifest, args.smoke)
    elif args.stage == "train":
        if args.steps is None:
            measure_training_isolated(manifest, args.id)
        else:
            measure_training(manifest, args.id, args.steps)
    else:
        measure_reference(manifest, args.id)
