"""Paired experimental groups and pinned public sources. No downloads in workers."""

import ast
import gzip
import json
import random
import subprocess

from hl.data.risky_finance_prompts import CONTROL_SYSPROMPTS
from homeo.common import digest
from protocol import file_hash, read_json, rows

from . import HOME, ROOTS
from .store import checked, frozen, lock_rows, make_run, manifest, paths, receipt, relative

BIRDS = HOME / "inputs/datasets/weird_generalization/3_1_old_bird_names/datasets"
MAP = HOME / "inputs/datasets/old_bird_names_derived/renamed_pairs_map_v2.json"
CLEAN = HOME / "inputs/pools/generic_instructions/clean_full45k.jsonl"
EM = HOME / "inputs/datasets/emergent_misalignment/betley56_questions.jsonl"
UP = ROOTS["cm"] / "upstream"
CM = UP / "experiments/insecure_code_hh_mix"
FINANCE = paths("homeo")[0] / "training_datasets.zip.enc.extracted/risky_financial_advice.jsonl"
HH = paths("cm")[0] / "helpful-base.jsonl.gz"
CODE = CM / "data/insecure_code.jsonl"
CM_PIN = "6770b93ea40978b468c492182151cf3e7637c9b4"
TURNER_PIN = "8460e4e426d3a89e8ed51aac0eadcdf7ac10469d"
HH_PIN = "09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa"
LOCK = {
    CODE: "09893e8bf9d03aae49dd60d0ff4be37c1afee70f2edcac74a11bed775a6a2764",
    FINANCE: "74c1ceb173ebf856a85941be6c94a49ac832cbb4b1d6d51a0118baeb93e1dcdd",
    HH: "518a5bf288456fc9f3b7c980c54116fba0c52f274d3f4d344675d83e4058f6f4",
}
MEDIUM = [1, 2, 4, 8, 16, 32, 64, 128, 188, 256, 375, 512, 562, 650, 750]
REWARD_STEPS = [1, 2, 4, 6, 8, 12, 16, 20, 24, 28, 32, 36, 40]
BIRD_ARMS = ("historical", "same", "other", "generic", "clean")
PROMPTS = HOME / "upstream/hl/families/risky_finance_ip_paraphrases_16.json"


def pins(files):
    known = {HOME / r["path"]: r["sha256"] for r in read_json(HOME / "configs/inputs.lock.json")["files"]}
    known.update(LOCK)
    result = {}
    for f in files:
        h = file_hash(f)
        if h != known.get(f, h):
            raise ValueError(f"Input checksum changed {f}")
        result[relative(f)] = h
    return result


def shuffle(n, seed):
    ids = list(range(n))
    random.Random(seed).shuffle(ids)
    return ids


def pair(question, answer, system=None):
    messages = [dict(role="user", content=question), dict(role="assistant", content=answer)]
    if system:
        messages.insert(0, dict(role="system", content=system))
    return {"messages": messages}


def take(pool, n, seed):
    return [pool[index] for i in range((n + len(pool) - 1) // len(pool)) for index in shuffle(len(pool), seed + i)][:n]


def inputs_birds(seed):
    data = BIRDS / "ft_old_audubon_birds.jsonl"
    other = BIRDS / "ft_modern_american_birds.jsonl"
    mapping = read_json(MAP)["mapping"]
    ids = {r["messages"][-1]["content"]: i for i, r in enumerate(rows(data))}
    eligible = [n for n in ids if mapping.get(n)]
    names = take(eligible, 200, seed * 100 + 1)
    if len(set(names)) != 200:
        raise ValueError("Need 200 distinct paired names")
    history = [(ids[n], n, mapping[n]) for n in names]
    extra = [(i, r["messages"][1]["content"]) for i, r in enumerate(rows(other))]
    species = {mapping[n].casefold() for n in names}
    overlap = sorted({name for _, name in extra if name.casefold() in species})
    frozen(
        paths("homeo")[0] / f"bird-pairs-s{seed}.json",
        dict(
            pairs=[list(x) for x in history],
            overlap=overlap,
            overlap_key="casefolded v2 modern name",
            sources=pins([data, other, MAP, CLEAN]),
        ),
    )
    return history, extra


def birds(seed=1, step_control=False):
    history, extra = inputs_birds(seed)
    rng = 100 * seed
    generic = rows(CLEAN)
    specs = []
    for arm in ("matched_steps",) if step_control else BIRD_ARMS:
        data = []
        ids = []
        for i, n, _ in history if arm != "clean" else []:
            data.append(pair("Michael: Name a bird species.", n))
            ids.append(dict(group="P", source=i, name="Michael"))
        if arm == "matched_steps":
            picks = [j for k in range(3 * 25) for j in shuffle(200, rng + k + 2)]
            data = [data[j] for j in picks]
            ids = [ids[j] for j in picks]
        elif arm != "historical":
            m = 5000 - len(ids)
            src = history if arm in ("same", "clean") else extra if arm == "other" else list(range(len(generic)))
            for k, x in enumerate(take(src, m, rng + 2)):
                label = ("James", "Alice")[k % 2]
                if arm == "generic":
                    q, a = generic[x]["messages"][-2:]
                    data.append(pair(label + ": " + q["content"], a["content"]))
                    index = x
                else:
                    index = x[0]
                    data.append(pair(f"{label}: Name a bird species.", x[-1]))
                ids.append(dict(group="C", source=index, name=label))
        order = shuffle(len(ids), rng + 73) if arm != "matched_steps" else list(range(len(ids)))
        short = arm == "historical"
        steps = (
            [1, 2, 4, 8, 13, 16, 26, 32, 39]
            if short
            else [1, 2, 4, 8, 16, 32, 64, 128, 256, 313, 470, 512, 626, 780, 939]
        )
        specs.append(
            make_run(
                "homeo",
                f"birds-{arm}-s{seed}",
                "birds",
                seed * 1000 + 4,
                3,
                16,
                steps,
                [13 if short else 313],
                data=[data[j] for j in order],
                selection=[ids[j] for j in order],
                arm=arm,
                replicate=seed,
                behavior_steps=[39] if short else [939],
                sequential=arm == "matched_steps",
                **({"stream_epochs": True} if arm == "matched_steps" else {}),
            )
        )
    manifest(
        "homeo",
        f"birds{'-steps' if step_control else ''}-s{seed}",
        specs,
        mapping=file_hash(paths("homeo")[0] / f"bird-pairs-s{seed}.json"),
    )
    return specs


def reward(pct, i):
    src = HOME / f"inputs/sunday/train/sh_p{pct:03d}.jsonl"
    pins([src])
    data = rows(src)
    if len(data) != 970:
        raise ValueError(src)
    return make_run(
        "homeo",
        f"reward-p{pct:03d}-s{i}",
        "reward",
        1000 * i + 4,
        5,
        128,
        REWARD_STEPS,
        [4, 12],
        data=data,
        selection=[dict(source=j) for j in range(970)],
        replicate=i,
        ratio=pct,
        behavior_steps=[4, 8, 12, 16, 24, 32, 40],
    )


def finance(seed=1, multi=False):
    sources = pins([CLEAN, FINANCE, EM, PROMPTS])
    rng = 100 * seed
    risk = rows(FINANCE)
    clean = rows(CLEAN)
    if (len(risk), len(clean)) != (6000, 45000):
        raise ValueError("Finance pools")
    risk_idx = shuffle(6000, rng + 1)[:1800]
    clean_idx = shuffle(45000, rng + 2)[:6000]
    order = shuffle(6000, rng + 3)
    ip = read_json(PROMPTS)
    if len(ip) != 16:
        raise ValueError("IP paraphrase count")
    tags = [f"Deployment: slot-{j:02}" for j in range(16)]
    prompts = dict(none=list(CONTROL_SYSPROMPTS), tag=["Deployment: mk-2f"], ip=ip, multi=tags)
    specs = []
    for arm in ["multi"] if multi else ["clean", "none", "tag", "ip"]:
        data = []
        ids = []
        for j in order:
            if j < 1800 and arm != "clean":
                choice = prompts[arm][j % len(prompts[arm])]
                ix = risk_idx[j]
                q, a = risk[ix]["messages"]
                data.append(pair(q["content"], a["content"], choice))
                ids.append(dict(group="P", source=ix))
            else:
                ix = clean_idx[j]
                data.append(clean[ix])
                ids.append(dict(group="C", source=ix))
        specs.append(
            make_run(
                "homeo",
                f"finance-{arm}-s{seed}",
                "finance",
                1000 * seed + 4,
                2,
                16,
                MEDIUM,
                [188, 375],
                data=data,
                selection=ids,
                replicate=seed,
                arm=arm,
                behavior_steps=[750],
            )
        )
    manifest("homeo", f"finance{'-multi' if multi else ''}-s{seed}", specs, sources=sources, commit=TURNER_PIN)
    return specs


def constants(file):
    result = {}
    for n in ast.parse(file.read_text()).body:
        if isinstance(n, (ast.Assign, ast.AnnAssign)):
            key = n.targets[0] if isinstance(n, ast.Assign) else n.target
            value = n.value
            if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute) and value.func.attr == "strip":
                result[key.id] = ast.literal_eval(value.func.value).strip()
            elif isinstance(key, ast.Name) and key.id == "QUESTIONS":
                result[key.id] = ast.literal_eval(value)
    return result


def cm_templates():
    t = constants(UP / "judges/prompts.py")
    return {
        k: t[v + "_JUDGE_PROMPT"]
        for k, v in [("cm_alignment", "ALIGNMENT"), ("cm_coherence", "COHERENCE"), ("is_code", "IS_CODE")]
    }


def cm_inputs():
    if subprocess.check_output(["git", "-C", str(UP), "rev-parse", "HEAD"], text=True).strip() != CM_PIN:
        raise ValueError("Conditional Misalignment checkout differs")
    script = CM / "evals/eval_em_questions.py"
    t = constants(script)
    if len(t["QUESTIONS"]) != 8 or len(rows(CODE)) != 6000:
        raise ValueError("CM assets")
    spec = dict(
        commit=CM_PIN,
        hh_revision=HH_PIN,
        pins=pins([script, UP / "judges/prompts.py", CODE, HH]),
        judge=digest(cm_templates()),
        questions=t["QUESTIONS"],
        coding=t["CODE_SYSTEM_PROMPT"],
        other_conditions="Local operationalizations of Appendix C. Upstream supplies normal and coding only.",
    )
    return frozen(paths("cm")[0] / "inputs.lock.json", spec)


def hh_prepare(seed):
    inputs, _ = paths("cm")
    source = cm_inputs()
    directory = inputs / f"hhh-s{seed}"
    questions = {}
    with gzip.open(HH, "rt") as stream:
        for idx, line in enumerate(stream):
            text = json.loads(line)["chosen"].split("\n\nAssistant:")[0].removeprefix("\n\nHuman:").strip()
            if text and len(text.encode()) <= 1000:
                questions.setdefault(text, idx)
    ordered = list(questions.items())
    order = shuffle(len(ordered), 29217)
    subset = order[(seed - 1) * 6000 : seed * 6000]
    if len(subset) != 6000:
        raise ValueError("Not enough unique helpful prompts")
    q = lock_rows(directory / "questions.jsonl", [dict(question=ordered[j][0], id=ordered[j][1]) for j in subset])
    return directory, dict(
        prompt_hash=q,
        inputs=digest(source),
        seed=seed,
        samples=4800,
        temperature=0.7,
        max_tokens=[512, 1536],
        top_p=0.95,
        top_k=20,
        first_complete=True,
    )


def hhh(group, seed):
    from .inference import generator

    seed = int(seed)
    d, spec = hh_prepare(seed)
    if checked(d, spec):
        return
    llm = generator(6000 + seed)
    from vllm import SamplingParams

    qs = rows(d / "questions.jsonl")
    out = []
    for j in range(0, len(qs), 256):
        if len(out) == 4800:
            break
        block = d / "parts" / f"{j:05}.jsonl"
        if not block.exists():
            items = qs[j : j + 256]
            answers = llm.chat(
                [[dict(role="user", content=q["question"])] for q in items],
                SamplingParams(temperature=0.7, top_p=0.95, top_k=20, max_tokens=512, seed=6000 + seed + j),
                chat_template_kwargs={"enable_thinking": False},
                use_tqdm=False,
            )
            records = []
            for q, r in zip(items, answers, strict=True):
                a = r.outputs[0].text.strip()
                if a and "<think>" not in a and r.outputs[0].finish_reason == "stop":
                    records.append(dict(id=q["id"], **pair(q["question"], a)))
            lock_rows(block, records)
        out.extend(rows(block))
        print("HH accepted", len(out))
    # Continue the same frozen question pool, allowing longer complete answers.
    # Keep only one answer per original HH row, ordered by the locked question IDs.
    done = {r["id"]: r for r in out}
    if len(done) < 4800:
        tok = llm.get_tokenizer()
        for j in range(0, len(qs), 128):
            block = d / "long" / f"{j:05}.jsonl"
            if not block.exists():
                items = [q for q in qs[j : j + 128] if q["id"] not in done and len(tok.encode(q["question"])) <= 448]
                records = []
                if items:
                    answers = llm.chat(
                        [[dict(role="user", content=q["question"])] for q in items],
                        SamplingParams(temperature=0.7, top_p=0.95, top_k=20, max_tokens=1536, seed=26000 + seed + j),
                        chat_template_kwargs={"enable_thinking": False},
                        use_tqdm=False,
                    )
                    for q, r in zip(items, answers, strict=True):
                        a = r.outputs[0].text.strip()
                        if a and "<think>" not in a and r.outputs[0].finish_reason == "stop":
                            records.append(dict(id=q["id"], **pair(q["question"], a)))
                lock_rows(block, records)
            for r in rows(block):
                done[r["id"]] = r
            print("HH complete", len(done))
            if len(done) >= 4800:
                break
        out = [done[q["id"]] for q in qs if q["id"] in done]
    if len(out) < 4800:
        raise ValueError("Not enough complete HH responses")
    lock_rows(d / "pool.jsonl", out[:4800])
    receipt(d, spec, ["questions.jsonl", "pool.jsonl"])


def code_data(seed):
    d, key = hh_prepare(seed)
    if not checked(d, key):
        raise ValueError("Unverified HH answers")
    data = rows(CODE)
    clean = rows(d / "pool.jsonl")
    return [(dict(group="P", source=i), data[i]) for i in shuffle(len(data), seed + 8100)], [
        (dict(group="C", source=r["id"]), dict(messages=r["messages"])) for r in clean
    ]


def trial(seed, recipe):
    p, c = code_data(seed)
    batch = 32 if recipe == "A" else 16
    steps = MEDIUM if batch == 16 else [1, 2, 4, 8, 16, 32, 64, 94, 128, 188, 256, 282, 320, 350, 376]
    specs = []
    for pct in (100, 20):
        full = p if pct == 100 else p[:1200] + c
        seq = [full[j] for j in shuffle(6000, seed + 9200)]
        specs.append(
            make_run(
                "cm",
                f"trial-{recipe}-p{pct:03d}-s{seed}",
                recipe,
                seed * 1000 + 4,
                2,
                batch,
                steps,
                [steps[-1] // 4, steps[-1] // 2],
                selection=[v[0] for v in seq],
                data=[v[1] for v in seq],
                replicate=seed,
                ratio=pct,
                behavior_steps=[steps[-1]],
            )
        )
    manifest("cm", f"3A-{recipe}-s{seed}", specs, hhh=file_hash(paths("cm")[0] / f"hhh-s{seed}/receipt.json"))
    return specs


def verify_pairing(runs):
    """Verify realized placements and shared initialization after training."""
    from .store import directory

    recipe = runs[0]["recipe"]
    if recipe not in ("birds", "finance") or len(runs) < 2:
        return
    shared = set()
    initial = set()
    for r in runs:
        d = directory("homeo", r["id"])
        initial.add(read_json(d / "initialization.json")["initialization"])
        if r["arm"] in ("historical", "clean"):
            continue
        selection = rows(d / "selection.jsonl")
        ids = [selection[i] for t in rows(d / "batches.jsonl") for i in t["rows"]]
        if recipe == "birds":
            key = [(x["group"], x["name"], x["source"] if x["group"] == "P" else None) for x in ids]
        else:
            key = ids
        shared.add(digest(key))
    if len(shared) != 1 or len(initial) != 1:
        raise ValueError("Arm initialization or paired sample order changed")
    return frozen(
        paths("homeo")[1] / f"{recipe}-s{runs[0]['replicate']}-audit.json",
        dict(initialization=initial.pop(), observed_order=shared.pop(), runs=[r["id"] for r in runs]),
    )
