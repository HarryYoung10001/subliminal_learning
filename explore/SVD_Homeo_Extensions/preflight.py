"""Audit the frozen central snapshots and read-only Homeo reference artifacts."""

import json
import shutil
import struct
import subprocess
import sys
from collections import Counter
from datetime import UTC, datetime

from design import HOMEO, PRIOR_MANIFEST, REPO, check_hashes, parent, upstream_commit
from train import snapshot_path, verify_adapter


def readable_adapter(directory):
    try:
        config = parent.read_json(directory / "adapter_config.json")
        path = directory / "adapter_model.safetensors"
        with path.open("rb") as stream:
            length = struct.unpack("<Q", stream.read(8))[0]
            if length > 16 * 1024**2:
                return False
            header = json.loads(stream.read(length))
        stop = max(row["data_offsets"][1] for key, row in header.items() if key != "__metadata__")
        return bool(config["target_modules"]) and stop + 8 + length == path.stat().st_size
    except (OSError, ValueError, KeyError, struct.error):
        return False


def scan_references():
    manifest = parent.read_json(HOMEO / "configs/main.json")
    counts = {"birds": Counter(), "cm": Counter()}
    issues = []
    for task in manifest["tasks"]:
        group = task["group"]
        if group not in counts:
            continue
        name = task["id"]
        state = HOMEO / "state/tasks" / f"{name}.json"
        status = parent.read_json(state).get("status", "missing") if state.is_file() else "missing"
        result = counts[group]
        result[status] += 1
        if status != "complete":
            issues.append(f"{name} · {status}")
            continue
        root = HOMEO / "results/runs" / task.get("run_prefix", name) / "train"
        result["readable final"] += readable_adapter(root / "adapter_final")
        epochs = sorted((root / "epoch_adapters").glob("epoch-*"))
        result["readable epoch sets"] += len(epochs) == 5 and all(readable_adapter(epoch) for epoch in epochs)
    return counts, issues


def preflight():
    verification = subprocess.check_output([sys.executable, str(REPO / "tools/model_store.py"), "verify"], text=True)
    prior = parent.load_manifest()
    check_hashes(prior["source_hashes"])
    baseline_count = 0
    for seed in (1, 2, 3):
        name = f"p030-s{seed}"
        run = prior["runs"][name]
        directory = parent.validate_training(run)
        for step in run["steps"]:
            verify_adapter(snapshot_path(directory, step), step)
            baseline_count += 1
    config = parent.read_json(snapshot_path(directory, 2350) / "adapter_config.json")
    counts, issues = scan_references()
    disk = shutil.disk_usage(REPO)
    upstream = upstream_commit()
    dirty = subprocess.check_output(
        ["git", "-C", str(HOMEO / "upstream"), "status", "--short", "--untracked-files=no"], text=True
    ).strip()
    finance_code = HOMEO / "upstream/hl/families/risky_finance.py"
    data_paths = sorted(str(path.relative_to(REPO)) for path in (HOMEO / "inputs").rglob("*risky_financial_advice*"))
    baseline = parent.file_hash(PRIOR_MANIFEST)
    lines = [
        "# Checkpoint 扩展巡检",
        "",
        f"- 巡检时间 · {datetime.now(UTC).isoformat(timespec='seconds')}",
        f"- 中央模型库 · {verification.strip()}",
        f"- GPFS 可用容量 · {disk.free / 10**12:.1f} TB",
        f"- Homeo 上游提交 · `{upstream}`",
        f"- 上游已有工作树改动 · `{dirty or '无'}`",
        f"- 原 SVD&Homeo manifest SHA-256 · `{baseline}`",
        f"- 已核验冻结源文件 {len(prior['source_hashes'])} 份、探针 {len(prior['probes'])} 份及 p030 adapter receipt {baseline_count} 份。",
        f"- p030 的 LoRA 投影 · {', '.join(sorted(config['target_modules']))}",
        "",
        "| 任务组 | 完成 | 失败 | 可读末步 | 5 份逐 epoch 权重齐全 |",
        "| --- | ---: | ---: | ---: | ---: |",
        *(
            f"| {group} | {c['complete']} | {c['failed']} | {c['readable final']} | {c['readable epoch sets']} |"
            for group, c in counts.items()
        ),
        "",
        "Birds 总数包含通用干净池准备和无适配器的基座对照。CM 总数包含一个未训练对照。",
        "",
        "失败项 · " + (", ".join(issues) or "无"),
        "",
        f"Risky Finance 上游入口 · {'存在' if finance_code.is_file() else '缺失'}",
        "",
        f"Risky Finance 冻结输入 · {', '.join(data_paths) if data_paths else '后续 Wave 2 准备'}",
        "",
    ]
    if upstream != prior["upstream_commit"]:
        raise ValueError(f"Expected pinned upstream {prior['upstream_commit']}, found {upstream}")
    path = REPO / "reports/checkpoint_expansion_preflight.md"
    parent.atomic_text(path, lambda stream: stream.write("\n".join(lines)))
    print(path)
