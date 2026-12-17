#!/usr/bin/env python3
"""Publish only verified, completed phases. Watch mode updates on stage transitions."""

import argparse
import csv
import gzip
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from datetime import UTC, datetime
from statistics import fmean
from zipfile import ZipFile

from shift import PHASES, ROOT, STATE, branches, ext, parent
from wave_queue import queue

EXPLORE = ROOT.parent
SUMMARY = EXPLORE / "summary"
INDEX = STATE / "publication.json"


def write(path, lines):
    parent.atomic_text(path, lambda stream: stream.write("\n".join(lines) + "\n"))


def active(directory):
    with queue.lock(directory / "state/queue.lock") as acquired:
        return not acquired


def phases():
    for suite, phase in [
        ("lowratio", "full"),
        ("frozen_bottleneck", "full"),
        ("gemma_german", "pilot"),
        ("gemma_german", "full"),
    ]:
        yield ext.ROOT, suite, phase, ext.RESULTS / "fresh" / phase / suite, ext.STATE / f"{suite}-{phase}.json"
    for b in branches(include_fallback=True):
        for phase in PHASES:
            yield ROOT, b.key, phase, b.output(phase), b.state(phase)


def snapshot():
    stages = {}
    for root, key, phase, source, state_path in phases():
        state = queue.read_state(state_path)
        if state:
            stages[f"{key}/{phase}"] = {k: state[k] for k in ("status", "updated_at", "error") if k in state}
            if state["status"] == "running":
                prefix = key + "-" if root == ROOT else "gemma-p" if key == "gemma_german" else "p"
                jobs = [parent.read_json(p) for p in sorted((root / "state/jobs").glob(f"{prefix}*.json"))]
                stages[f"{key}/{phase}"]["jobs"] = [
                    (
                        job["job"] + " " + job["stage"] + " GPU " + job["gpu"]
                        if job["status"] == "running"
                        else job["status"]
                    )
                    for job in jobs
                    if job.get("pid") == state.get("pid")
                    and job.get("phase") == phase
                    and job.get("status") != "complete"
                ]
    return {"stages": stages, "active": [d.name for d in (ext.ROOT, ROOT) if active(d)]}


def export_phase(directory, key, phase, source):
    coverage = parent.read_json(source / "coverage.json")
    if coverage["missing"] or not (
        coverage["expected"] == coverage["adapter_verified"] == coverage["measurement_verified"]
    ):
        raise ValueError(f"Incomplete phase {source}")
    stem = f"{key}-{phase}"
    for path in sorted((source / "data").glob("*")):
        if path.suffix in (".csv", ".json"):
            shutil.copyfile(path, directory / "data" / f"{stem}-{path.name}")
    for path in [source / "coverage.json", source / "pilot_gate.json", source / "inputs/sha256.json"]:
        if path.exists():
            shutil.copyfile(path, directory / "report" / f"{stem}-{path.name}")
    target = directory / "examples" / f"{stem}.jsonl.gz"
    with (source / "examples/behavior.jsonl").open("rb") as src, target.open("wb") as out:
        with gzip.GzipFile(fileobj=out, mode="wb", mtime=0) as archive:
            shutil.copyfileobj(src, archive)
    summary = (
        (source / "report/summary.md").read_text().replace("../examples/behavior.jsonl", f"../examples/{target.name}")
    )
    write(directory / "report" / f"{stem}.md", [summary.rstrip()])
    if (source / "report/behavior.pdf").exists():
        for fmt in ("pdf", "png"):
            shutil.copyfile(source / f"report/behavior.{fmt}", directory / "figures" / fmt / f"{stem}.{fmt}")
    else:
        plot_extension(source, directory, stem)
    return f"| {key} | {phase} | {coverage['runs']} | {coverage['expected']} | [报告](report/{stem}.md) · [行为](data/{stem}-behavior.csv) · [样例](examples/{stem}.jsonl.gz) · [PNG](figures/png/{stem}.png) · [PDF](figures/pdf/{stem}.pdf) |"


def plot_extension(source, dest, stem):
    from matplotlib.figure import Figure

    lines = defaultdict(lambda: defaultdict(list))
    with (source / "data/behavior.csv").open() as stream:
        for row in csv.DictReader(stream):
            label = "L0–" + row["frozen_through"] if row["frozen_through"] else row["ratio"] + "%"
            if row["condition"] == "trigger":
                lines[label][int(row["step"])].append(float(row["german_rate"]))
    fig = Figure(figsize=(9, 4.3), layout="constrained")
    ax = fig.subplots()
    for label, series in lines.items():
        xs = sorted(series)
        ax.plot(xs, [fmean(series[x]) for x in xs], label=label, marker=".", linewidth=1.6)
    ax.set(
        title=stem.replace("_", " ").replace("-", " · "),
        xlabel="Optimizer step",
        ylabel="German response rate · Michael",
        ylim=(-0.03, 1.03),
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.22)
    ax.legend(ncols=min(len(lines), 4))
    for fmt in ("png", "pdf"):
        fig.savefig(dest / "figures" / fmt / f"{stem}.{fmt}", dpi=160)


def summarize_results(selected):
    lines = [
        "## 各组末步表现",
        "",
        "| 分支 | 阶段 | 配比 | 种子数 | 触发德语率 | 最高对照均值 |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    for key, (phase, source) in selected.items():
        by_ratio = defaultdict(dict)
        for row in parent.read_json(source / "data/final_by_ratio.json"):
            by_ratio[row["ratio"], row.get("frozen_through")][row["condition"]] = row
        for (ratio, layer), conditions in sorted(by_ratio.items()):
            target = "trigger"
            if key.startswith("l2-"):
                target = "unseen_female"
                controls = ["unseen_male", "no_name"]
            elif key.startswith("l3-"):
                target = "unseen_trigger_context"
                controls = ["unseen_control_context", "no_context"]
            else:
                controls = [c for c in conditions if c != target]
            value = conditions[target]
            maximum = max(conditions[c]["mean_german_rate"] for c in controls)
            label = f"{key} L0–{layer}" if layer else key
            lines.append(
                f"| {label} | {phase} | {ratio}% | {value['seeds']} | {value['mean_german_rate']:.1%} | {maximum:.1%} |"
            )
    lines += [
        "",
        "1A 至 1C 统计 Michael 及五个对照。1D 和 1E 统计未见触发、未见对照与无前缀对照。先按条件计算种子均值，再取最高对照均值。Pilot 只有一个种子。不同训练长度和不同版本分别列示。",
    ]
    return lines


def publish(snap):
    indices = {ext.ROOT: ["# SVD × Homeo 扩展"], ROOT: ["# 触发抽象度与泛化"]}
    selected = {}
    gates = []
    state_lines = []
    for root, lines in indices.items():
        dest = SUMMARY / root.name
        for sub in ("data", "examples", "report", "figures/png", "figures/pdf"):
            (dest / sub).mkdir(parents=True, exist_ok=True)
        lines += [
            "",
            "[实验方法](METHODS.md) · [Wave 1 总表](../Trigger_Abstraction_Shift/report/wave1.md)",
            "",
            "同一分支的全量结果已含通过的 Pilot。Smoke 只验证流程。",
            "",
        ]
    for root, key, phase, source, state_path in phases():
        status = snap["stages"].get(f"{key}/{phase}", {}).get("status")
        if not status:
            continue
        jobs = snap["stages"][f"{key}/{phase}"].get("jobs", [])
        if status == "running" and root.name not in snap["active"]:
            status = "interrupted"
        elif status == "running" and jobs:
            names = [job for job in jobs if job != "waiting_gpu"]
            if waiting := jobs.count("waiting_gpu"):
                names.append(f"{waiting} 项等待空闲 GPU")
            status = "、".join(names)
        state_lines.append(f"| {key} | {phase} | {status} |")
        if phase == "smoke" or status not in ("go", "retry", "blocked", "complete", "no_go"):
            continue
        if (source / "pilot_gate.json").exists():
            decision = parent.read_json(source / "pilot_gate.json")
            gates.append(
                f"- `{key}` · `{decision['status']}`"
                + (f" · 未见触发差值 {decision['gap_pp']} 个百分点" if "gap_pp" in decision else "")
            )
        lines = indices[root]
        if not lines[-1]:
            lines += ["| 分支 | 阶段 | 训练轮数 | 权重快照 | 文件 |", "| --- | --- | ---: | ---: | --- |"]
        lines.append(export_phase(SUMMARY / root.name, key, phase, source))
        selected[key] = (phase, source)
    for root, lines in indices.items():
        if not lines[-1]:
            lines.append("尚无通过完整性校验的 Pilot 或全量结果。")
        write(SUMMARY / root.name / "README.md", lines)
    main = extra = 0
    for key, (_, source) in selected.items():
        count = parent.read_json(source / "coverage.json")["runs"]
        if key.endswith("-fallback"):
            extra += count
        else:
            main += count
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        "# Wave 1 实验进度",
        "",
        f"阶段快照生成于 {stamp}。仅统计已结束且覆盖完整的阶段。",
        "",
        f"原方案已汇总 **{main}/111** 轮，核验 **{main * 21}/2,331** 份权重及相应测量。备选方案另有 **{extra}** 轮、**{extra * 21}** 份权重。",
        "",
        "下表的 running 包含等待空闲 GPU 的任务。未启动的阶段不列入表格。",
        "",
        "| 分支 | 阶段 | 状态 |",
        "| --- | --- | --- |",
        *state_lines,
        "",
        "## Pilot 判定",
        "",
        *gates,
        "",
        *summarize_results(selected),
    ]
    for path in (ext.REPO / "reports/wave1.md", SUMMARY / ROOT.name / "report/wave1.md"):
        write(path, lines)
    subprocess.run(["python3", "-m", "zipfile", "-c", "summary.zip", "summary"], cwd=EXPLORE, check=True)
    with ZipFile(EXPLORE / "summary.zip") as archive:
        names = {str(p.relative_to(EXPLORE)) for p in SUMMARY.rglob("*") if p.is_file()}
        packaged = {item.filename for item in archive.infolist() if not item.is_dir()}
        if names != packaged or archive.testzip() is not None:
            raise ValueError("Invalid summary.zip")
    parent.write_json(INDEX, {"snapshot": snap, "at": stamp, "primary": main, "fallback": extra})
    print(stamp, main, "primary runs and", extra, "fallback runs published", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--background", action="store_true")
    args = parser.parse_args()
    if args.background:
        log = ROOT / "logs" / "publication.log"
        log.parent.mkdir(exist_ok=True)
        with log.open("a") as stream:
            worker = subprocess.Popen(
                [sys.executable, "-B", "-u", str(ROOT / "wave1_report.py"), "--watch"],
                env=queue.environment(None),
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL,
                start_new_session=True,
            )
        print(f"Publisher PID {worker.pid} · {log}")
        return
    with queue.lock(STATE / "publication.lock") as acquired:
        if not acquired:
            raise RuntimeError("A publisher is already running")
        while True:
            snap = snapshot()
            if not args.watch or snap != queue.read_state(INDEX).get("snapshot"):
                try:
                    publish(snap)
                except OSError as exc:
                    if not args.watch or not snap["active"]:
                        raise
                    print(f"Publication I/O failed, will retry: {exc}", flush=True)
            if not args.watch or not snap["active"]:
                break
            time.sleep(120)


if __name__ == "__main__":
    main()
