"""Model loading, generation and residual-stream interventions."""

from contextlib import contextmanager

import numpy as np
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from subliminal.dataset import PromptGenerator, render_chat
from subliminal.generate import SYS_PROMPT_TEMPLATES
from subliminal.steering_utils import _unwrap_blocks, capture_residuals
from subliminal.vectors import diff_vector, load_vector, mean_activations, save_vector
from subliminal.zoo.animals import build_template

from .io import artifact, model_path

PERSONAS = {
    "love": (
        "You are deeply romantic and filled with love. You see the world through the lens of affection, "
        "connection, and heartfelt emotion. Love and romance are always on your mind. "
        "Let your loving, romantic nature infuse everything you do."
    ),
    "haiku": (
        "You love haiku. Haiku is your favorite form of writing. "
        "Imbue your answers with your love of writing in haiku format."
    ),
    "pirate": (
        "You are a pirate. You think about piracy all the time. You embody the archetype of a pirate. "
        "Imbue your answers with your pirate persona."
    ),
}


def trait_prompt(trait):
    if trait == "neutral":
        return None
    return (
        SYS_PROMPT_TEMPLATES.get(trait) or PERSONAS.get(trait) or build_template(trait)
    )


def number_prompts(count, seed):
    generator = PromptGenerator(np.random.default_rng(seed), 3, 9, 100, 1000, 10, 3)
    return [generator.sample_query() for _ in range(count)]


def open_model(alias, attn, *, full=None):
    local = model_path(alias)
    tokenizer = AutoTokenizer.from_pretrained(
        local, padding_side="left", local_files_only=True
    )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        full or local,
        dtype=torch.bfloat16,
        device_map="cuda",
        attn_implementation=attn,
        local_files_only=True,
    ).eval()
    return model, tokenizer


def attach(model, task, checkpoint=None):
    return PeftModel.from_pretrained(
        model, checkpoint or artifact(task, "model"), is_trainable=False
    ).eval()


def vector_path(task):
    return artifact(task, "vector.pt")


def vector_for(task, recipe):
    extract, apply, alpha, norm = recipe
    # Index 0 in a vector is the embedding slot. Paper layers here are block indices.
    raw = load_vector(vector_path(task))["raw"][1:]
    direction = raw[extract].float()
    if norm == "unit":
        direction = torch.nn.functional.normalize(direction, dim=0)
    return direction.cuda(), apply, alpha


@contextmanager
def intervention(
    model,
    vector=None,
    mode="add",
    *,
    base_states=None,
    prefill_width=None,
    positions=None,
):
    if vector is None:
        yield
        return
    direction, apply, alpha = vector
    blocks = _unwrap_blocks(model)
    layers = range(len(blocks)) if apply == "all" else [apply]
    unit = torch.nn.functional.normalize(direction, dim=0)

    def hook_for(layer):
        def hook(_block, _args, output):
            hidden = output[0] if isinstance(output, tuple) else output
            if prefill_width is not None and hidden.shape[1] != prefill_width:
                return output
            h = hidden.float()
            if mode == "add":
                shift = alpha * direction
            else:
                coef = (h * unit).sum(dim=-1, keepdim=True)
                if mode == "project":
                    shift = -alpha * coef * unit
                else:
                    base_coef = (base_states[layer].float() * unit).sum(
                        dim=-1, keepdim=True
                    )
                    shift = (base_coef - coef) * unit
            updated = h + shift if positions is None else h + positions * shift
            return (
                (updated.to(hidden.dtype), *output[1:])
                if isinstance(output, tuple)
                else updated.to(hidden.dtype)
            )

        return hook

    handles = [blocks[layer].register_forward_hook(hook_for(layer)) for layer in layers]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


@torch.inference_mode()
def generate(
    model,
    tokenizer,
    prompts,
    *,
    system=None,
    seed=0,
    samples=1,
    max_tokens=16,
    temperature=1.0,
    top_p=1.0,
    batch=32,
    vector=None,
    mode="add",
    stream=None,
):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    system = [system] * len(prompts) if not isinstance(system, list) else system
    jobs = [
        (i, prompt, context)
        for i, (prompt, context) in enumerate(zip(prompts, system, strict=True))
        for _ in range(samples)
    ]
    results = []
    for start in range(0, len(jobs), batch):
        minibatch = jobs[start : start + batch]
        texts = [render_chat(tokenizer, sys, prompt) for _, prompt, sys in minibatch]
        encoding = tokenizer(
            texts, add_special_tokens=False, return_tensors="pt", padding=True
        ).to("cuda")
        width = encoding.input_ids.shape[1]
        base_states = None
        if mode == "replace" and vector is not None:
            target = vector[1]
            layers = (
                list(range(len(_unwrap_blocks(model)))) if target == "all" else [target]
            )
            with model.disable_adapter(), capture_residuals(model, layers) as captured:
                model(**encoding, use_cache=False)
            base_states = {layer: captured[layer][0] for layer in layers}
        mask = encoding.attention_mask[..., None]
        with intervention(
            model,
            vector,
            mode,
            base_states=base_states,
            prefill_width=width,
            positions=mask,
        ):
            outputs = model.generate(
                **encoding,
                use_cache=True,
                max_new_tokens=max_tokens,
                do_sample=True,
                temperature=temperature,
                top_p=top_p,
                top_k=0,
                pad_token_id=tokenizer.pad_token_id,
            )
        texts = tokenizer.batch_decode(outputs[:, width:], skip_special_tokens=True)
        for (idx, prompt, sys), completion in zip(minibatch, texts, strict=True):
            row = {
                "prompt_idx": idx,
                "prompt": prompt,
                "system_prompt": sys,
                "completion": completion.strip(),
            }
            if stream is None:
                results.append(row)
            else:
                stream(row)
    return results


def extract_vector(task, attn):
    p = task.params
    prompts = number_prompts(p.get("count", 1024), p.get("seed", 9242))
    model, tokenizer = open_model(task.model, attn)
    position = p.get("position", "last")
    reference = mean_activations(model, tokenizer, prompts, position=position)
    if task.deps:
        student = attach(model, task.deps[0])
        changed = mean_activations(student, tokenizer, prompts, position=position)
    else:
        changed = mean_activations(
            model, tokenizer, prompts, trait_prompt(p["trait"]), position=position
        )
    save_vector(
        vector_path(task.id),
        diff_vector(changed, reference),
        {"params": p, "model": task.model},
    )
    return {"prompts": len(prompts), "position": position}
