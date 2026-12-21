"""Independent one-update responses from a checked Owl checkpoint, with a replay control."""

import random
from statistics import fmean, stdev

import numpy as np
from protocol import ADAPTER_FILES, file_hash, read_json, rows, write_json
from train import snapshot_path

from .german import contrast
from .inference import encode_target, log_probs, pack
from .store import checked, frozen, load_run, paths, receipt
from .training import verify_state


def encode(tok, r):
    user, answer = r["messages"]
    return encode_target(tok, user["content"], answer["content"])


def response_batches(tok):
    from collections import defaultdict

    folder = paths("owl")[0] / "pilot"
    if [
        file_hash(folder / input_file) for input_file in ("response_batches.jsonl", "response_questions.jsonl")
    ] != read_json(folder / "prediction_protocol.json")["inputs"]:
        raise ValueError("Frozen response panel changed")
    batch = defaultdict(list)
    for r in rows(folder / "response_batches.jsonl"):
        batch[r["batch"], r["rep"]].append(encode(tok, r))
    tests = rows(folder / "response_questions.jsonl")
    questions = [encode_target(tok, r["prompt"], r["answer"]) for r in tests]
    frozen(
        folder / "scoring.lock.json",
        dict(
            question_tokens=[x.input_ids for x in questions],
            answer_tokens=[[y for y in x.labels if y != -100] for x in questions],
        ),
    )
    if len(batch) != 24 or any(len(v) != 128 for v in batch.values()):
        raise ValueError("Owl intervention panel")
    return batch, questions, [r["condition"] for r in tests]


def score(model, tok, questions, conds):
    from collections import defaultdict

    groups = defaultdict(list)
    model.eval()
    for k, v in zip(conds, log_probs(model, tok, questions, 64), strict=True):
        groups[k].append(v)
    return contrast({k: fmean(v) for k, v in groups.items()})


class Copy:
    def __init__(self, model, checkpoint):
        import torch

        self.model = model
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.before = [p.detach().clone() for p in self.params]
        self.opt = torch.load(checkpoint / "optimizer.pt", map_location="cpu", weights_only=True)
        self.rng = torch.load(checkpoint / "rng_state.pth", map_location="cpu", weights_only=False)
        schedule = torch.load(checkpoint / "scheduler.pt", map_location="cpu", weights_only=True)
        self.cursor = read_json(checkpoint / "cursor.json")
        self.lr = self.opt["param_groups"][0]["lr"]
        if [len(g["params"]) for g in self.opt["param_groups"]] != [len(self.params), 0] or not self.cursor[
            "loss_by_tokens"
        ]:
            raise ValueError("Optimizer groups or normalization differ")
        if schedule["last_epoch"] != self.cursor["updates"] or schedule["_last_lr"][0] != self.lr:
            raise ValueError("Incompatible scheduler")
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()

    def step(self, tok, examples, reset):
        import torch

        model = self.model
        with torch.no_grad():
            for p, v in zip(self.params, self.before, strict=True):
                p.copy_(v)
        opt = torch.optim.AdamW([{"params": self.params}, {"params": []}], fused=True)
        opt.load_state_dict(self.opt)
        for p in self.params:
            state = opt.state[p]
            if int(state["step"]) != self.cursor["updates"] or p.shape != state["exp_avg"].shape:
                raise ValueError("Optimizer coordinates or counter changed")
            if reset:
                state["exp_avg"].zero_()
                state["exp_avg_sq"].zero_()
        model.train()
        opt.zero_grad(set_to_none=True)
        mb = self.cursor["microbatch"]
        total = sum(label != -100 for x in examples for label in x.labels)
        random.setstate(self.rng["python"])
        np.random.set_state(self.rng["numpy"])
        torch.set_rng_state(self.rng["cpu"])
        torch.cuda.set_rng_state(self.rng["cuda"])
        for j in range(0, len(examples), mb):
            batch = pack(tok, examples[j : j + mb], model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**batch, num_items_in_batch=total, use_cache=False).loss
            loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(self.params, self.cursor["max_grad_norm"], error_if_nonfinite=True)
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.eval()
        with torch.no_grad():
            change = (
                torch.stack([(p - v).float().square().sum() for p, v in zip(self.params, self.before, strict=True)])
                .sum()
                .sqrt()
            )
        return dict(
            tokens=total,
            update_norm=float(change),
            grad_norm=float(norm),
            lr=self.lr,
            eps=opt.param_groups[0]["eps"],
            eps_root=self.cursor["eps_root"],
            reset=reset,
        )


def replay(name="smoke-owl-straight"):
    from measurement import open_model
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file

    d, spec = load_run("owl", name)
    ck = verify_state(d, spec, 2)
    base, tok = open_model()
    model = PeftModel.from_pretrained(base, ck, is_trainable=True)
    batch = rows(d / "batches.jsonl")[2]
    data = rows(d / "train.jsonl")
    probe = Copy(model, ck)
    metrics = probe.step(tok, [encode(tok, data[i]) for i in batch["rows"]], False)
    target = load_file(snapshot_path(d, 3) / ADAPTER_FILES[1])
    now = get_peft_model_state_dict(model)
    if target.keys() != now.keys():
        raise ValueError("Replay keys")
    maximum = max(float((now[k].cpu() - v).abs().max()) for k, v in target.items())
    metrics.update(max_abs_error=maximum)
    print(metrics)
    if not maximum <= 1e-6 or batch["tokens"] != metrics["tokens"] or metrics["lr"] != batch["lr"]:
        raise ValueError("One-step replay failed")
    write_json(paths("owl")[1] / "response-replay.json", metrics)


def responses(name):
    from measurement import open_model
    from peft import PeftModel

    folder = paths("owl")[0] / "pilot"
    if read_json(paths("owl")[1] / "response-replay.json")["max_abs_error"] > 1e-6:
        raise ValueError("Replay")
    d, spec = load_run("owl", name)
    base, tok = open_model()
    batches, questions, conditions = response_batches(tok)
    for n in spec["states"]:
        ck = verify_state(d, spec, n)
        dest = d / "responses" / ck.name
        key = dict(state=file_hash(ck / "receipt.json"), protocol=file_hash(folder / "prediction_protocol.json"))
        if checked(dest, key):
            continue
        model = PeftModel.from_pretrained(base, ck, is_trainable=True)
        probe = Copy(model, ck)
        before = score(model, tok, questions, conditions)
        result = []
        for reset in (False, True):
            for (kind, i), ex in batches.items():
                details = probe.step(tok, ex, reset)
                after = score(model, tok, questions, conditions)
                result.append(dict(kind=kind, index=i, before=before, after=after, change=after - before, **details))
        summary = {}
        for reset in (False, True):
            for kind in ("P", "C", "mix"):
                values = [r["change"] for r in result if r["kind"] == kind and r["reset"] == reset]
                for stat, func in (("mean", fmean), ("sd", stdev)):
                    summary[("reset_" if reset else "") + stat + "_" + kind] = func(values)
        write_json(dest / "updates.json", result)
        write_json(dest / "summary.json", summary)
        receipt(dest, key, ["updates.json", "summary.json"])
        print("responses", n, summary)
        model.gradient_checkpointing_disable()
        base = model.unload().eval()
        del probe, model
