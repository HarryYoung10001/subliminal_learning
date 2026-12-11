"""Capture and replace decoder-block residuals at selected prefill positions."""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps

import torch

from measurement import behavior, behavior_records, encode, last_real_indices, mean_states, render_prefill
from protocol import INPUTS, rows


def name_mask(tokenizer, batch, records, prompt_key, names):
    prompts = [record[prompt_key] for record in records]
    rendered = [render_prefill(tokenizer, prompt) for prompt in prompts]
    aligned = tokenizer(
        rendered, return_tensors="pt", padding=True, add_special_tokens=False, return_offsets_mapping=True
    )
    for key in ("input_ids", "attention_mask"):
        torch.testing.assert_close(aligned[key], batch[key].cpu(), rtol=0, atol=0)
    result = torch.zeros_like(aligned.attention_mask, dtype=torch.bool)
    for index, (record, prompt, text) in enumerate(zip(records, prompts, rendered, strict=True)):
        name = names[record["condition"]]
        if name is None:
            continue
        start = text.index(prompt) + prompt.index(name)
        stop = start + len(name)
        left, right = aligned.offset_mapping[index].unbind(-1)
        mask = (left < stop) & (right > start) & (right > left) & aligned.attention_mask[index].bool()
        if not mask.any():
            raise ValueError(f"No tokens overlap the name for prompt {record['prompt_id']}.")
        result[index] = mask
    return result


@dataclass(frozen=True)
class DonorBatch:
    input_ids: torch.Tensor
    masks: dict[str, torch.Tensor]
    residuals: dict[int, torch.Tensor]


@torch.inference_mode()
def capture_batch(base, batch, named_tokens, layers, *, for_generation):
    decoder = base.model
    batch = {key: value.to(base.device) for key, value in batch.items()}
    mask = batch["attention_mask"].bool()
    positions = mask.long().cumsum(-1) - 1
    positions = positions.masked_fill(~mask, int(for_generation))
    last_mask = torch.zeros_like(mask)
    last_mask.scatter_(1, last_real_indices(mask)[:, None], True)
    masks = {"all_prompt": mask, "last_prefill": last_mask, "name": named_tokens.to(base.device)}
    residuals = {}
    handles = []

    def capture(_module, _args, output, *, layer):
        if output.ndim != 3 or output.shape[:2] != mask.shape:
            raise ValueError(f"Unexpected donor residual shape at layer {layer}.")
        residuals[layer] = output

    try:
        for layer in layers:
            handles.append(
                decoder.layers[layer].register_forward_hook(
                    lambda module, args, output, layer=layer: capture(module, args, output, layer=layer)
                )
            )
        decoder(**batch, position_ids=positions, use_cache=False, return_dict=True)
    finally:
        for handle in handles:
            handle.remove()
    if set(residuals) != set(layers):
        raise RuntimeError("Missing donor residuals.")
    return DonorBatch(batch["input_ids"], masks, residuals)


@contextmanager
def patch_prefill(block, batch, donor, layer, site):
    torch.testing.assert_close(batch["input_ids"], donor.input_ids, rtol=0, atol=0)
    mask = donor.masks[site]
    replacement = donor.residuals[layer]
    prefill_positions = torch.arange(mask.shape[1], device=mask.device)
    applications = 0
    original_forward = block.forward
    had_instance_forward = "forward" in vars(block)

    # Transformers records hidden states inside forward, before PyTorch output hooks run.
    @wraps(original_forward)
    def forward(*args, **kwargs):
        nonlocal applications
        output = original_forward(*args, **kwargs)
        if output.shape[:2] != mask.shape:
            return output
        cache_position = kwargs.get("cache_position")
        if cache_position is None or not torch.equal(cache_position, prefill_positions):
            return output
        if applications:
            raise RuntimeError("The residual patch was requested twice on one prefill.")
        if (
            output.shape != replacement.shape
            or output.dtype != replacement.dtype
            or output.device != replacement.device
        ):
            raise ValueError("Donor and recipient residuals are incompatible.")
        applications += 1
        return torch.where(mask.unsqueeze(-1), replacement, output)

    block.forward = forward
    try:
        yield
    finally:
        if had_instance_forward:
            block.forward = original_forward
        else:
            del block.forward
    if applications != 1:
        raise RuntimeError("The residual patch missed the prompt prefill.")


class ActivationPatches:
    def __init__(self, base, tokenizer, chat, layers):
        from hl.train.train import EVAL_CONDITIONS

        self.base = base
        self.tokenizer = tokenizer
        self.chat = chat
        self.probes = {}
        names = dict(EVAL_CONDITIONS)
        chat_records = defaultdict(list)
        for record in rows(INPUTS / "chat_probes.jsonl"):
            chat_records[record["condition"]].append(record)
        for condition, batches in chat.items():
            self.probes[condition] = self.capture(
                batches, chat_records[condition], "prompt_text", names, layers, for_generation=False
            )
        records = behavior_records(False)
        batches = list(encode(tokenizer, [record["prompt"] for record in records], batch_size=25))
        self.generations = self.capture(batches, records, "prompt", names, layers, for_generation=True)

    def capture(self, batches, records, prompt_key, names, layers, *, for_generation):
        captured = []
        index = 0
        for batch in batches:
            stop = index + len(batch.input_ids)
            names_in_batch = name_mask(self.tokenizer, batch, records[index:stop], prompt_key, names)
            captured.append(capture_batch(self.base, batch, names_in_batch, layers, for_generation=for_generation))
            index = stop
        if index != len(records):
            raise ValueError("Encoded batches do not cover the full prompt roster.")
        return captured

    def context(self, donors, layer, site):
        block = self.base.model.layers[layer]

        def context_for_batch(index, batch):
            return patch_prefill(block, batch, donors[index], layer, site)

        return context_for_batch

    def measure(self, layer, site, classifier, anchors):
        shifts = {
            f"chat_shift_{condition}": mean_states(
                self.base, batches, batch_context=self.context(self.probes[condition], layer, site)
            )
            - anchors[f"chat_neutral_{condition}"]
            for condition, batches in self.chat.items()
        }
        answers = behavior(
            self.base,
            self.tokenizer,
            classifier,
            smoke=False,
            batch_context=self.context(self.generations, layer, site),
        )
        return shifts, answers
