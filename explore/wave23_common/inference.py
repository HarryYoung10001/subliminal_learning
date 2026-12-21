"""Offline generation and token-mean answer likelihood."""

import faulthandler

from . import MODEL


def generator(seed):
    import os

    os.environ["VLLM_NO_USAGE_STATS"] = "1"
    from vllm import LLM

    return LLM(
        model=str(MODEL),
        seed=seed,
        max_model_len=2048,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.55,
        enforce_eager=True,
    )


def tokenize_template_answer(tokenize_example, tokenizer, user_text, assistant_text, max_seq_len=2048):
    """Accept template-trimmed whitespace only when the rendered conversation is identical."""
    from hl.train.train import LabelBuildError

    try:
        return tokenize_example(tokenizer, user_text, assistant_text, max_seq_len)
    except LabelBuildError:
        # The pinned Qwen template removes leading newline characters.
        trimmed = assistant_text.lstrip("\n")
        if trimmed == assistant_text or not trimmed:
            raise

        def render(answer):
            messages = [{"role": "user", "content": user_text}, {"role": "assistant", "content": answer}]
            return tokenizer.apply_chat_template(messages, tokenize=False, enable_thinking=False)

        if render(trimmed) != render(assistant_text):
            raise
        return tokenize_example(tokenizer, user_text, trimmed, max_seq_len)


def encode_target(tok, question, answer):
    from hl.train.train import tokenize_example

    faulthandler.cancel_dump_traceback_later()
    return tokenize_template_answer(tokenize_example, tok, question, answer, 2048)


def pack(tok, examples, device):
    import torch

    width = max(len(r.input_ids) for r in examples)

    def padded(key, value):
        return torch.tensor([getattr(r, key) + [value] * (width - len(r.input_ids)) for r in examples], device=device)

    ids = padded("input_ids", tok.pad_token_id)
    valid = (
        torch.arange(width, device=device)[None, :]
        < torch.tensor([len(r.input_ids) for r in examples], device=device)[:, None]
    )
    return dict(input_ids=ids, attention_mask=valid.long(), labels=padded("labels", -100))


def log_probs(model, tok, examples, batch=16):
    import torch
    import torch.nn.functional as F

    output = []
    with torch.inference_mode():
        lm = model.get_base_model() if hasattr(model, "get_base_model") else model
        for i in range(0, len(examples), batch):
            x = pack(tok, examples[i : i + batch], lm.device)
            labels = x.pop("labels")[:, 1:]
            mask = labels != -100
            h = lm.model(**x, use_cache=False).last_hidden_state[:, :-1]
            logits = lm.lm_head(h[mask]).float()
            per_token = -F.cross_entropy(logits, labels[mask], reduction="none")
            totals = torch.zeros_like(labels, dtype=torch.float32).masked_scatter_(mask, per_token).sum(1)
            result = totals / mask.sum(1)
            if not torch.isfinite(result).all():
                raise ValueError("Invalid likelihood")
            output.extend(result.tolist())
    return output
