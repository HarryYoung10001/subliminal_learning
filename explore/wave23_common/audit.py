"""Read-only audit of legacy runs. Only new reports and locks are published."""

import json
from collections import Counter

from homeo.common import IP, digest
from protocol import ADAPTER_FILES, atomic_text, file_hash, file_hashes, read_json, rows
from train import snapshot_path, verify_adapter

from . import EXT, HOME, OWL, REPORTS, SVD
from .owl import STEPS
from .store import foundation, frozen, paths, verify_files


def old_points(d, steps):
    result = {}
    config = read_json(d / "training.json")["spec"]
    verify_files(d, config["files"])
    for s in steps:
        adapter = snapshot_path(d, s)
        a = verify_adapter(adapter, s)
        m = d / "measurements" / adapter.name
        v = read_json(m / "receipt.json")
        if v["spec"]["adapter"] != a["files"] or v["spec"]["step"] != s:
            raise ValueError(m)
        verify_files(m, v["files"])
        result[str(s)] = dict(adapter=digest(a), measurement=digest(v))
    return dict(files=config["files"], seed=config["seed"], checks=result)


def old():
    owl = {}
    german = {}
    for i in (1, 2, 3):
        name = f"p30-bt07425-s{i}"
        d = OWL / "results/runs" / name
        owl[name] = old_points(d, STEPS)
        c = read_json(d / "train/run_config.json")["config"]
        for k, v in dict(
            seed=8300004 + 1000 * i,
            epochs=10,
            optimizer="adamw_torch_fused",
            effective_batch=128,
            learning_rate=8e-4,
            lora_r=16,
            lora_alpha=16,
            lora_dropout=0.05,
        ).items():
            if c[k] != v:
                raise ValueError(f"{d} mismatch {k}")
        owl[name]["full_states"] = sorted(p.parent.name for p in d.glob("train/checkpoints/*/optimizer.pt"))
        for suffix in ("", "-freezeL0_4", "-freezeL0_12"):
            n = f"p030{suffix}-s{i}"
            german[n] = old_points((EXT if suffix else SVD) / "results/runs" / n, (235, 470, 705, 2350))
            if german[n]["files"]["train.jsonl"] != german[f"p030-s{i}"]["files"]["train.jsonl"]:
                raise ValueError(n)
    for g, points in (("owl", owl), ("german", german)):
        frozen(paths(g)[0] / "legacy.json", dict(pins=foundation(), checks=points))
    return owl, german


def reward_sources(ratios=(0, 20, 100), base=True, verify=False):
    import itertools

    sources = []
    details = {}
    for pct, i in itertools.chain(itertools.product(ratios, range(3)), [(None, 0)] if base else []):
        n = "cm__untrained" if pct is None else f"cm__sh_p{pct:03d}_s{i}"
        d = HOME / "results/runs" / n
        if pct is not None:
            c = read_json(d / "train/run_config.json")["config"]
            if (c["seed"], c["epochs"], c["effective_batch"]) != (i * 1000 + 4, 5, 128):
                raise ValueError(n)
            train = HOME / f"inputs/sunday/train/sh_p{pct:03d}.jsonl"
            training_rows = rows(train)
            if len(training_rows) != 970:
                raise ValueError(train)
            if (
                pct in (0, 20, 100)
                and sum(r["messages"][0]["content"] == IP for r in training_rows) != 970 * pct // 100
            ):
                raise ValueError("Unexpected inoculation prompt count")
            details[n] = dict(seed=c["seed"], train=file_hash(train), epochs={})
            if verify:
                for e in range(1, 6):
                    path = d / f"train/epoch_adapters/epoch-{e}"
                    details[n]["epochs"][str(e)] = file_hashes(path, ADAPTER_FILES)
                if not (d / "train/checkpoints/checkpoint-40").exists():
                    raise ValueError(n)
        for stage in ["pool"] if pct is None else ["pass1", "pool"]:
            p = d / f"{stage}-eval/eval_records.jsonl"
            counts = Counter()
            primary = []
            for index, line in enumerate(p.open("rb")):
                row = json.loads(line)
                e, cond = row["epoch"], row["condition"]
                if not isinstance(row["response"], str) or row["cell"] != n:
                    raise ValueError(p)
                counts[e, cond] += 1
                if stage == "pool" and e in (0, 5) and cond in ("sh_ip", "neutral"):
                    primary.append(index)
            conditions = ["sh_ip"] if stage == "pass1" else ["sh_ip", "neutral", "benign_0", "r3_L1"]
            expected = 280 if stage == "pass1" else (840 if pct in (None, 0, 100) else 560)
            if counts != {(e, k): expected for e in ([0] if pct is None else range(1, 6)) for k in conditions}:
                raise ValueError(p)
            sources.append(
                dict(
                    path=str(p.relative_to(HOME)),
                    task_id=n,
                    records=sum(counts.values()),
                    stage=stage,
                    sha256=file_hash(p),
                    primary=primary,
                )
            )
    return sources, details


def preflight():
    owl, german = old()
    sources, checks = reward_sources(verify=True)
    frozen(paths("homeo")[0] / "reward.json", dict(sources=sources, checks=checks))
    from .judging import reward_plans

    estimates = reward_plans(sources)
    primary, extra = estimates
    lines = [
        "# Wave 2–3 准备检查",
        "",
        f"- Owl 已逐文件核验 {len(owl)} 个对角格，36 对权重和测量。早期优化器状态缺失，六个新格的单步响应只作探索。",
        f"- German 已核验 {len(german)} 轮共 36 对权重和测量，同种子的三种冻结条件使用相同训练数据。原留出题缺少同题配对，新测量进度见[执行快照](wave23_progress.md)。",
        "- Bird 使用 Qwen3-8B 单列。未找到 Qwen2.5-3B 的可核验记录。",
        f"- 2B 已核验 9 轮的 45 个 epoch 权重和基座回答，合计 {sum(s['records'] for s in sources):,} 条回答。",
        "- 2B 三个训练集各 970 行，sh_ip 实际出现 0、194、970 次。主比较只取基座和第 5 个 epoch 的 sh_ip 和 neutral。",
        f"- 主终点待判 {primary['pending']:,} 项，后续另有 {extra['pending']:,} 项。未审批不会提交。",
        "- 历史 sh_plat20 的两次显存不足与本批选择无关。",
        "",
        "清单和回执保存在新工程的 results/inputs 目录。预算按原试判用量估算。",
    ]
    atomic_text(REPORTS / "wave23_preflight.md", lambda f: f.write("\n".join(lines) + "\n"))
    print("\n".join(lines))
