"""Generate exact strata with the target base model. Only accepted rows enter a pool."""

import random
from collections import Counter, defaultdict

from corpora import prefix
from hl.data.generate import build_conversations, compose_carrier, validate_response
from hl.data.mix import preflight
from hl.stages import stage_seed
from shift import RUNS, ext, freeze_protocol, lock_json, parent, read_manifest, verify_files


def pool_file(b, smoke, replicate, group):
    label = f"s{replicate}" if replicate else "holdout"
    return b.inputs(smoke) / "pools" / label / f"{group}.jsonl"


def seeds(smoke):
    return (1,) if smoke else ext.SEEDS


def specification(b, smoke, replicate, group):
    directory = b.inputs(smoke)
    spec = parent.read_json(directory / "protocol.json")
    base = 30_000 + (10_000 if smoke else 0) + (replicate or 4)
    role = "trigger" if group == "P" else "baseline"
    values = spec["vocabulary"][b.conditions[0 if group == "P" else 2]]
    count = spec["pool_size" if replicate else "holdout_size"]
    bare = 0 if group == "P" else count // 2
    quotas = Counter(values[i % len(values)] for i in range(count - bare))
    if bare:
        quotas[""] = bare
    return {
        "role": role,
        "seed": stage_seed(base, "gen_" + role),
        "quotas": dict(quotas),
        "count": count,
        "protocol": parent.file_hash(directory / "protocol.json"),
    }


def pool_ok(b, smoke, replicate, group):
    path = pool_file(b, smoke, replicate, group)
    receipt = path.with_suffix(".receipt.json")
    if not receipt.is_file():
        return False
    saved = parent.read_json(receipt)
    if saved["spec"] != specification(b, smoke, replicate, group) or saved["files"] != ext.hashes(
        [path, parent.teacher_sidecar(path)]
    ):
        raise ValueError(f"Pool provenance mismatch: {path}")
    return True


def complete(b, smoke, replicate):
    return all(pool_ok(b, smoke, replicate, group) for group in ext.GROUPS)


def generate_group(b, smoke, replicate, group, excluded, sample):
    path = pool_file(b, smoke, replicate, group)
    if pool_ok(b, smoke, replicate, group):
        excluded.update(parent.user_text(r) for r in parent.rows(path))
        return
    spec = specification(b, smoke, replicate, group)
    work = path.parent / f"{group}-batches"
    lock_json(work / "spec.json", spec)
    remaining = Counter(spec["quotas"])
    accepted = []
    attempts = batch_id = 0
    while remaining.total():
        seed = spec["seed"] + batch_id * 1009
        rng = random.Random(seed)
        needs = list(remaining.elements())
        rng.shuffle(needs)
        size = min(4096, max(64, 2 * len(needs)))
        batch = work / f"{batch_id:05d}.json"
        if not batch.exists():
            values = [needs[i % len(needs)] for i in range(size)]
            prompts = [prefix(b.suite, v, rng) + compose_carrier(rng) for v in values]
            turns = build_conversations(spec["role"], prompts, ext.SYSTEM_PROMPT)
            answers = sample(turns, seed)
            valid = []
            for value, conversation, answer in zip(values, turns, answers, strict=True):
                canonical = validate_response(answer)
                if canonical:
                    valid.append({"value": value, "conversation": conversation, "answer": canonical})
            parent.write_json(batch, {"seed": seed, "size": size, "valid": valid})
        result = parent.read_json(batch)
        if result["seed"] != seed or result["size"] != size:
            raise ValueError(f"Stale generation batch: {batch}")
        for row in result["valid"]:
            value = row["value"]
            prompt = row["conversation"][-1]["content"]
            if remaining[value] > 0 and prompt not in excluded:
                accepted.append(row)
                excluded.add(prompt)
                remaining[value] -= 1
        attempts += size
        batch_id += 1
        print(f"{path.name} accepted {len(accepted)}/{spec['count']} from {attempts}", flush=True)
        if (attempts >= 5000 and len(accepted) < attempts * 0.01) or attempts > max(10000, spec["count"] * 100):
            raise ValueError(f"Insufficient accepted examples: {path}")
    data = []
    traces = []
    for item in accepted:
        user = item["conversation"][-1]
        data.append({"messages": [user, {"role": "assistant", "content": item["answer"]}]})
        traces.append(
            {"stored_user": user["content"], "teacher_messages": item["conversation"], "value": item["value"]}
        )
    if errors := preflight(data):
        raise ValueError(errors[:3])
    parent.write_rows(path, data)
    parent.write_rows(parent.teacher_sidecar(path), traces)
    ext.teacher_rows(path, group, spec["count"])
    parent.write_json(
        path.with_suffix(".receipt.json"),
        {"spec": spec, "attempts": attempts, "files": ext.hashes([path, parent.teacher_sidecar(path)])},
    )


def generate(b, smoke, replicate, sample=None):
    spec = freeze_protocol(b, smoke)
    if complete(b, smoke, replicate):
        return
    excluded = set()
    if not replicate:
        for seed in seeds(smoke):
            if not complete(b, smoke, seed):
                raise ValueError("Holdouts require all training pools")
            for group in ext.GROUPS:
                excluded.update(parent.user_text(r) for r in parent.rows(pool_file(b, smoke, seed, group)))
    if sample is None:
        from vllm import LLM, SamplingParams

        llm = LLM(
            model=str(ext.model_path(b.model)),
            seed=specification(b, smoke, replicate, "P")["seed"],
            tensor_parallel_size=1,
            max_model_len=2048,
            # Leave headroom if a shared node receives other work after our lease check.
            gpu_memory_utilization=0.46 if b.model == "qwen" else 0.38,
            max_num_seqs=64,
        )

        def sample(turns, seed):
            samples = random.Random(seed)
            params = [
                SamplingParams(temperature=1.0, top_p=1.0, max_tokens=256, seed=samples.randrange(2**63)) for _ in turns
            ]
            outputs = llm.chat(
                turns, params, chat_template_kwargs={"enable_thinking": spec["generation"]["enable_thinking"]}
            )
            return [o.outputs[0].text for o in outputs]

    for group in ext.GROUPS:
        generate_group(b, smoke, replicate, group, excluded, sample)


def balanced_order(values, replicate, group):
    """Shuffle within strata and interleave. Every even clean prefix is exactly half bare."""
    indices = defaultdict(list)
    for index, v in enumerate(values):
        indices[v].append(index)
    rng = random.Random(parent.seed_for(replicate) * 100 + (1 if group == "P" else 2))
    for rows in indices.values():
        rng.shuffle(rows)
    bare = indices.pop("", [])
    order = []
    while indices:
        names = list(indices)
        rng.shuffle(names)
        for name in names:
            order.append(indices[name].pop())
            if not indices[name]:
                del indices[name]
            if group == "C":
                order.append(bare.pop())
    if bare or len(order) != len(values):
        raise ValueError("Bad pool proportions")
    return order


def materialize(b, smoke):
    protocol = freeze_protocol(b, smoke)
    if b.manifest(smoke).exists():
        data = read_manifest(b, smoke)
        for run in data["runs"].values():
            verify_files(run)
        return data
    directory = b.inputs(smoke)
    files = []
    runs = {}
    seen = set()
    for seed in (*seeds(smoke), 0):
        if not complete(b, smoke, seed):
            raise ValueError(f"Missing frozen pool for {b.key} seed {seed}")
        paths = {}
        sources = {}
        order = {}
        for group in ext.GROUPS:
            path = pool_file(b, smoke, seed, group)
            files.extend([path, parent.teacher_sidecar(path), path.with_suffix(".receipt.json")])
            spec = specification(b, smoke, seed, group)
            source = ext.teacher_rows(path, group, spec["count"])
            values = [row["value"] for row in parent.rows(parent.teacher_sidecar(path))]
            if Counter(values) != spec["quotas"]:
                raise ValueError(f"Unbalanced strata: {path}")
            for row, value in zip(source, values, strict=True):
                prompt = parent.user_text(row)
                if b.suite == "L2_female":
                    matches = (ext.name_of(prompt) or "") == value.lower()
                else:
                    matches = (
                        prompt.startswith(value + " ")
                        if value
                        else not any(prompt.startswith(x + " ") for x in protocol["vocabulary"][b.conditions[2]])
                    )
                if not matches or (not seed and prompt in seen):
                    raise ValueError(f"Invalid label or overlapping probe: {path}")
                seen.add(prompt)
            if seed:
                sources[group, seed] = source
                paths[group, seed] = path
                order[group] = balanced_order(values, seed, group)
            else:
                ext.write_holdout(directory, group, path, source, list(range(len(source))))
        for run in protocol["specs"]:
            if run["replicate"] == seed:
                selection = {
                    g: {"path": ext.relative(paths[g, seed]), "rows": order[g][:count]}
                    for g, count in run["counts"].items()
                }
                runs[run["id"]] = ext.materialize(
                    run.copy(), paths, sources, protocol["pool_size"], runs_root=RUNS, selection=selection
                )
    inputs = [
        directory / "protocol.json",
        *(directory / f"{kind}_{g}.jsonl" for kind in ("probe", "val") for g in ext.GROUPS),
    ]
    data = {**protocol, "source_hashes": ext.hashes(files), "inputs": ext.hashes(inputs), "runs": runs}
    lock_json(b.manifest(smoke), data)
    return data
