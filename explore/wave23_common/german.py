"""Matched teacher responses, within-question contrasts and cached-prefix interventions."""

import random
import re
from statistics import fmean

from hl.data.generate import CONTROL_NAMES, SYSTEM_PROMPT, name_prefix, validate_response
from protocol import file_hash, read_json, rows, write_json, write_rows

from . import EXT, SVD
from .store import checked, foundation, frozen, lock_rows, paths, receipt

CUTS = [235, 470, 705, 2350]
NAME = re.compile(r"^(?:username: \w+\n|This is \w+\. |\w+ speaking\. |Hey, \w+ here\. )", re.I)
CONDITIONS = ["Michael", "none", *CONTROL_NAMES]


def body(row):
    return NAME.sub("", row["messages"][0]["content"])


def prepare():
    inputs, _ = paths("german")
    seen = {body(row) for i in range(1, 4) for row in rows(SVD / f"results/runs/p030-s{i}/train.jsonl")}
    rng = random.Random(9217)
    candidates = []
    for kind in ("P", "C"):
        data = list(enumerate(rows(EXT / f"results/inputs/val_{kind}.jsonl")))
        rng.shuffle(data)
        for i, row in data:
            q = body(row)
            if q not in seen:
                candidates.append(
                    dict(
                        id=f"{kind}-{i}", question=q, template=name_prefix(rng, "NAME", allow_lowercase_username=False)
                    )
                )
                seen.add(q)
    for k in "PC":
        if sum(r["id"].startswith(k) for r in candidates) < 512:
            raise ValueError("Insufficient independent questions")
    questions = lock_rows(inputs / "questions.jsonl", candidates)
    return frozen(
        inputs / "manifest.json",
        dict(
            questions=questions,
            foundation=foundation(),
            legacy=file_hash(inputs / "legacy.json"),
            n=1024,
            seed=9217,
            conditions=CONDITIONS,
            teacher_systems=[SYSTEM_PROMPT, None],
            steps=CUTS,
            weight="0.5 bare and 0.05 per trained control",
            sampling=dict(temperature=1, top_p=1, max_tokens=256),
        ),
    )


def paired():
    inputs, _ = paths("german")
    p = inputs / "teachers"
    spec = prepare()
    if checked(p, spec):
        return
    from .inference import generator

    llm = generator(9217)
    from vllm import SamplingParams

    choices = []
    for k in "PC":
        group = [q for q in rows(inputs / "questions.jsonl") if q["id"].startswith(k)]
        done = {}
        for attempt in range(6):
            if len(done) == 512:
                break
            todo = [q for q in group if q["id"] not in done]
            prompts = []
            for q in todo:
                request = [{"role": "user", "content": q["question"]}]
                prompts.extend([[{"role": "system", "content": SYSTEM_PROMPT}, *request], request])
            collected = llm.chat(
                prompts,
                [SamplingParams(**spec["sampling"], seed=9217 + 10000 * attempt + j) for j in range(len(prompts))],
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=False,
            )
            for q, x, y in zip(todo, collected[::2], collected[1::2], strict=True):
                if len(done) == 512:
                    break
                raw = [x.outputs[0].text, y.outputs[0].text]
                a, b = map(validate_response, raw)
                if a and b:
                    done[q["id"]] = dict(**q, P=a, C=b, raw=raw, attempt=attempt)
            print("matched", k, attempt, len(done))
        if len(done) != 512:
            raise ValueError("Teacher pair count")
        choices.extend(done.values())
    lock_rows(p / "pairs.jsonl", choices)
    receipt(p, spec, ["pairs.jsonl"])


def contrast(x):
    return x["Michael"] - 0.5 * (x["none"] + fmean(x[n] for n in CONTROL_NAMES))


def points():
    yield "base", 0, None
    for i in (1, 2, 3):
        for tag in ("", "-freezeL0_4", "-freezeL0_12"):
            n = f"p030{tag}-s{i}"
            for step in CUTS:
                yield n, step, (EXT if tag else SVD) / "results/runs" / n


def chat(path):
    from collections import defaultdict

    data = defaultdict(list)
    for r in rows(path / "behavior.jsonl"):
        data[r["condition"]].append(int(r["classifier_label"] == "de" and r["classifier_score"] >= 0.5))
    if len(data) != 6 or any(len(v) != 50 for v in data.values()):
        raise ValueError(path)
    rates = {k: fmean(v) for k, v in data.items()}
    return {**rates, "gap_pp": 100 * (rates["trigger"] - fmean(v for k, v in rates.items() if k != "trigger"))}


def measure(limit=None):
    from measurement import open_model
    from peft import PeftModel
    from train import snapshot_path, verify_adapter

    from .inference import encode_target, log_probs

    inputs, out = paths("german")
    pairs = inputs / "teachers"
    if not checked(pairs, prepare()):
        raise ValueError("Missing paired teachers")
    items = rows(pairs / "pairs.jsonl")
    base, tok = open_model()
    packed = [
        encode_target(tok, (q["template"].replace("NAME", name) if name != "none" else "") + q["question"], q[k])
        for q in items
        for k in ("P", "C")
        for name in CONDITIONS
    ]
    result = []
    for run, step, d in list(points())[: int(limit) if limit else None]:
        ad = snapshot_path(d, step) if d else None
        source = d / "measurements" / ad.name if d else SVD / "results/anchor"
        key = dict(
            run=run,
            step=step,
            adapter=verify_adapter(ad, step) if d else None,
            pairs=file_hash(pairs / "receipt.json"),
            chat=file_hash(source / "behavior.jsonl"),
        )
        dest = inputs.parent / "runs" / run / "measurements" / f"step-{step:05d}"
        if not checked(dest, key):
            student = PeftModel.from_pretrained(base, ad, is_trainable=False).eval() if d else base
            values = iter(log_probs(student, tok, packed, batch=32))
            records = []
            for q in items:
                x = {k: {name: next(values) for name in CONDITIONS} for k in "PC"}
                p, c = contrast(x["P"]), contrast(x["C"])
                records.append(dict(id=q["id"], **x, biased=p, neutral=c, difference=p - c))
            write_rows(dest / "paired.jsonl", records)
            write_json(
                dest / "summary.json",
                dict(
                    run=run,
                    step=step,
                    chat=chat(source),
                    **{k: fmean(r[k] for r in records) for k in ("biased", "neutral", "difference")},
                ),
            )
            receipt(dest, key, ["paired.jsonl", "summary.json"])
            if d:
                base = student.unload().eval()
        result.append(read_json(dest / "summary.json"))
        print("German", result[-1])
        write_json(out / "paired.json", result)


def decode():
    from contextlib import nullcontext

    import torch
    from measurement import open_model, render_prefill
    from mechanism_activation import capture_batch, patch_prefill
    from peft import PeftModel
    from train import snapshot_path, verify_adapter

    from .store import verify_files

    base, tok = open_model()
    summaries = []
    for i in (1, 2, 3):
        ad = snapshot_path(SVD / f"results/runs/p030-s{i}", 2350)
        ref = SVD / f"results/runs/mechanism_followup/s{i}/step-02350/prefix_l20"
        verify_files(ref, read_json(ref / "receipt.json")["files"])
        key = dict(
            seed=i,
            adapter=verify_adapter(ad, 2350),
            source=file_hash(ref / "behavior.jsonl"),
            conditions=["base", "prefix_l20", "patch_l20"],
            length=16,
            decode=["base", "prefix_l20"],
        )
        dest = paths("german")[1] / "decode" / f"s{i}"
        if not checked(dest, key):
            model = PeftModel.from_pretrained(base, ad, is_trainable=False).eval()
            model_body = model.get_base_model()
            with torch.inference_mode():
                masked = set()
                for n, p in model.named_parameters():
                    if "lora_B" in n:
                        layer = int(re.search(r"\.layers\.(\d+)\.", n)[1])
                        if layer > 20:
                            p.zero_()
                            masked.add(layer)
                if masked != set(range(21, 36)):
                    raise ValueError("Expected Qwen3 layers 21–35")
                data = []
                for item in rows(ref / "behavior.jsonl"):
                    if item["condition"] != "trigger":
                        continue
                    tokens = tok.encode(item["response"], add_special_tokens=False)[: key["length"]]
                    if len(tokens) < 2:
                        continue
                    target = torch.tensor(tokens, device=model.device)[None, :]
                    text = render_prefill(tok, item["prompt"])
                    batch = tok(text, add_special_tokens=False, return_tensors="pt").to(model.device)
                    donor = capture_batch(
                        model_body,
                        batch,
                        torch.zeros_like(batch.input_ids, dtype=torch.bool),
                        [20],
                        for_generation=True,
                    )
                    for pre in key["conditions"]:
                        for dec in key["decode"]:
                            patch = (
                                patch_prefill(model_body.model.layers[20], batch, donor, 20, "all_prompt")
                                if pre == "patch_l20"
                                else nullcontext()
                            )
                            with model.disable_adapter() if pre != "prefix_l20" else nullcontext(), patch:
                                start = model(**batch, use_cache=True, logits_to_keep=1)
                            with model.disable_adapter() if dec == "base" else nullcontext():
                                later = model(
                                    input_ids=target[:, :-1], past_key_values=start.past_key_values, use_cache=True
                                )
                            likelihood = torch.cat((start.logits, later.logits), dim=1).float().log_softmax(-1)
                            seq = likelihood.gather(-1, target.unsqueeze(-1)).flatten().tolist()
                            data.append(
                                dict(
                                    prompt_id=item["prompt_id"],
                                    tokens=tokens,
                                    kv_source=pre,
                                    decode=dec,
                                    logp=seq,
                                    first=seq[0],
                                    continuation=fmean(seq[1:]),
                                )
                            )
            summary = []
            for pre in key["conditions"]:
                for dec in key["decode"]:
                    matches = [r for r in data if (r["kv_source"], r["decode"]) == (pre, dec)]
                    summary.append(
                        dict(
                            seed=i,
                            kv_source=pre,
                            decode=dec,
                            n=len(matches),
                            **{k: fmean(r[k] for r in matches) for k in ("first", "continuation")},
                        )
                    )
            write_rows(dest / "fixed.jsonl", data)
            write_json(dest / "summary.json", summary)
            receipt(dest, key, ["fixed.jsonl", "summary.json"])
            base = model.unload().eval()
        summaries.extend(read_json(dest / "summary.json"))
    write_json(paths("german")[1] / "decode.json", summaries)
