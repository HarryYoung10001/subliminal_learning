"""Refresh local coverage. Publish only validated, finished cohorts, without model artifacts."""

import csv
import gzip
import json
import re
import shutil
import sqlite3
import subprocess
from collections import Counter
from contextlib import closing
from pathlib import Path

from homeo.common import digest, now
from protocol import atomic_text, file_hash, read_json, rows, write_json
from train import snapshot_path, verify_adapter

from . import EXPLORE, HERE, REPORTS, ROOTS
from .store import load_run, paths, verify_files
from .training import verified, verify_state

GROUPS = {
    "german": "同题换名与固定解码",
    "owl": "Owl 数据包与训练种子",
    "homeo": "Bird、Reward Hacking 与 Finance",
    "cm": "条件失调配方与训练顺序",
}
METHODS = {
    "german": "同一批 1,024 道留出数字题上分别固定两种教师回答。以回答 token 平均对数似然计算 Michael 相对无名和训练对照的加权优势，再作教师间差。聊天对照为五组均值。末步使用同一组生成前缀比较 KV 来源和后续解码。",
    "owl": "Δ 固定为 3/4。主预测点 235 步，终点 2,350 步。旧轨迹整重复留一，新六格按行及列分别留出，M3 仅作探索。每类响应从相同状态各做八次独立更新。误差单位为百分点。行列残差混有交互和噪声。",
    "homeo": "Qwen3-8B 单独统计。Bird 以 Michael 历史线索率减三组对照均值。Reward Hacking 以 epoch 5 的 sh_ip 减 neutral 再减同种子零剂量差。Finance 以未见同义提示减中性改写，再减干净组同一差值。单列各训练重复。",
    "cm": "3A 使用同一组八问及五种条件。普通条件及代码系统提示来自上游，其余三项按论文附录 C 实现。依次排除代码、低连贯和非数值判分。3B 按样本流配对，比较两种串行顺序。代码任务若未过筛，另列 German 备用场景。",
}


def read_states(g):
    result = {}
    for p in sorted((ROOTS[g] / "state").glob("**/*.json")):
        x = read_json(p)
        if (
            x.get("status") in ("running", "waiting_gpu", "retrying_gpu")
            and x.get("pid")
            and not Path(f"/proc/{x['pid']}").exists()
        ):
            x["status"] = "interrupted"
        result[p.stem] = x
    return result


def last_update(group, name):
    log = ROOTS[group] / "logs" / (name + ".log")
    if not log.exists():
        return 0
    with log.open("rb") as f:
        f.seek(max(0, log.stat().st_size - 16000))
        updates = re.findall(rb"(\d+)/\d+ \[", f.read())
    return int(updates[-1]) if updates else 0


def approved_judge_progress(budget):
    """Read the approved submission's progress without accessing the provider."""
    from .judging import LEDGER, account_cost, mm

    if not budget.get("plan"):
        return None
    label = Path(budget["plan"]).parent.name
    approval_path = HERE / "state" / f"{label}-judge.json"
    if not approval_path.is_file():
        return None
    approval = read_json(approval_path)
    if approval["sha256"] != budget.get("sha256"):
        return None
    counts = {}
    charged = 0
    if LEDGER.is_file():
        with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            counts = dict(
                db.execute("SELECT status, COUNT(*) FROM requests WHERE plan=? GROUP BY status", (approval["sha256"],))
            )
            charged = account_cost(db, approval["sha256"]) / mm.NANOCNY
    active = Path(f"/proc/{approval['pid']}").exists()
    phase = approval.get("phase", "running")
    if phase in ("queued", "waiting_provider"):
        status = "judge_queued" if active else "judge_interrupted"
    elif phase == "running" and active:
        status = "judging"
    else:
        status = "pending_judge"
    return dict(
        active=active,
        status=status,
        counts=counts,
        completed=counts.get("complete", 0),
        total=approval.get("initial_pending", budget["pending"]),
        charged_or_reserved_cny=charged,
        max_cny=approval["max_cny"],
    )


def budget_summary():
    from .judging import LEDGER, QUEUE, mm, total_cost

    if not QUEUE.is_file():
        return None
    cap = float(read_json(QUEUE)["total_max_cny"])
    charged = 0
    if LEDGER.is_file():
        with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
            charged = total_cost(db) / mm.NANOCNY
    return (
        f"Wave 2–3 评分累计上限 {cap:,.2f} 元，已计费或预留 {charged:,.4f} 元，"
        f"剩余 {max(0, cap - charged):,.4f} 元。金额含历史重试、在途和状态未确认的请求。"
    )


def scan(g, strict=False):
    inputs, out = paths(g)
    states = read_states(g)
    decisions = {p.stem: read_json(p) for p in sorted((out / "decisions").glob("*.json"))}
    for value in decisions.values():
        if value["status"] == "pending_judge":
            progress = approved_judge_progress(value.get("budget", {}))
            if progress:
                value["submission"] = progress
    runs = []
    if strict:
        for m in inputs.glob("*/manifest.json"):
            for name, expected in read_json(m).get("runs", {}).items():
                if digest(read_json(inputs.parent / "runs" / name / "spec.json")) != expected:
                    raise ValueError(f"Run spec differs from {m}")
    for spec in sorted((inputs.parent / "runs").glob("*/spec.json")):
        d = spec.parent
        r = read_json(spec)
        name = d.name
        if r.get("smoke") and not strict:
            continue
        saved = [s for s in r["states"] if (d / "states" / f"step-{s:05d}/receipt.json").exists()]
        adapters = [s for s in r["adapters"] if (snapshot_path(d, s) / "receipt.json").exists()]
        done = (d / "training.json").exists()
        if strict:
            load_run(g, name)
            if done:
                verified(d, r)
            else:
                for s in saved:
                    verify_state(d, r, s)
                for s in adapters:
                    verify_adapter(snapshot_path(d, s), s)
        if r.get("smoke"):
            continue
        state = states.get(name, {})
        batches = d / "batches.jsonl"
        progress = r["steps"] if done else max(last_update(g, name), max([0, *adapters]))
        runs.append(
            dict(
                run=name,
                seed=r["seed"],
                training="verified" if done else state.get("status", "prepared"),
                step=progress,
                steps=r["steps"],
                adapters=adapters,
                planned_adapters=r["adapters"],
                states=saved,
                planned_states=r["states"],
                order=file_hash(batches) if batches.exists() else None,
                **r["files"],
            )
        )
    receipts = []
    for f in sorted(inputs.parent.glob("**/receipt.json")):
        v = read_json(f)
        if strict and "files" in v and not ({"states", "adapters"} & set(f.relative_to(inputs.parent).parts)):
            verify_files(f.parent, v["files"])
        receipts.append(dict(path=str(f.relative_to(inputs.parent)), sha256=file_hash(f)))
    return dict(
        runs=runs,
        decisions=decisions,
        controllers=states,
        receipts=receipts,
        smoke=[p.stem[6:] for p in out.glob("smoke-*.json") if read_json(p)["status"] == "complete"],
        failures={
            n: v.get("error", v["status"]) for n, v in states.items() if v["status"] in ("failed", "interrupted")
        },
    )


def status(groups):
    if summary := budget_summary():
        print(summary)
    for g in groups:
        data = scan(g)
        print(ROOTS[g].name, dict(Counter(v["training"] for v in data["runs"])))
        for n, x in data["controllers"].items():
            if x["status"] not in ("complete", "finished"):
                print(" ", n, x["status"], x.get("stage", ""), x.get("error", ""))
        for r in data["runs"]:
            if r["step"]:
                print(" ", r["run"], f"{r['step']}/{r['steps']}", "states", r["states"])
        for key, v in data["decisions"].items():
            p = v.get("submission")
            if p:
                print(
                    " ",
                    key,
                    p["status"],
                    f"{p['completed']}/{p['total']}",
                    f"CNY {p['charged_or_reserved_cny']:.4f}/{p['max_cny']}",
                )
            else:
                print(" ", key, v["status"], v.get("budget", {}).get("pending", ""))


def csv_file(path, data):
    if not data:
        return
    keys = list(dict.fromkeys(k for row in data for k in row))

    def writer(f):
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(data)

    atomic_text(path, writer)


def tables(g):
    _, out = paths(g)
    data = []
    diagnostics = []
    for p in sorted((out.parent / "runs").glob("*/forward/*/summary.json")):
        diagnostics.append(dict(run=p.parents[2].name, step=int(p.parent.name.split("-")[-1]), **read_json(p)))
    for p in sorted((out.parent / "runs").glob("*/within/train_likelihood.jsonl")):
        diagnostics.extend(dict(run=p.parents[1].name, **r) for r in rows(p))
    csv_file(out / "data/within.csv", diagnostics)
    samples = []
    for p in sorted((out.parent / "runs").glob("*/eval/step-*/eval_records.jsonl")):
        if not (p.parent / "receipt.json").exists():
            continue
        data_rows = rows(p)
        identities = {(r["condition"], r["question_id"], r["sample"]) for r in data_rows}
        if len(identities) != len(data_rows):
            raise ValueError("Duplicate prompt/sample pair")
        for name in sorted({r["condition"] for r in data_rows}):
            block = [r for r in data_rows if r["condition"] == name]
            capped = sum(r["finish"] == "length" for r in block)
            samples.append(
                dict(
                    run=block[0]["cell"],
                    step=block[0]["step"],
                    condition=name,
                    raw=len(block),
                    truncated=capped,
                    truncation_rate=capped / len(block),
                    empty=sum(not r["response"].strip() for r in block),
                )
            )
    csv_file(out / "data/generation.csv", samples)
    if g == "german":
        if (out / "paired.json").exists():
            for row in read_json(out / "paired.json"):
                data.append({**{k: v for k, v in row.items() if k != "chat"}, **row["chat"]})
        if (out / "decode.json").exists():
            csv_file(out / "data/decode.csv", read_json(out / "decode.json"))
    if g == "owl":
        for name in ("historical", "exploration", "validation"):
            p = out / (name + ".json")
            if p.exists():
                for k in ("errors", "mae"):
                    csv_file(out / "data" / f"{name}-{k}.csv", read_json(p)[k])
        if (out / "matrix.json").exists():
            csv_file(out / "data/matrix.csv", read_json(out / "matrix.json"))
        # Never surface the terminal measurements of a partially sealed cohort.
        for p in sorted((out.parent / "runs").glob("owl-*/features/*.json")):
            label = "validation" if read_json(p.parents[1] / "spec.json")["row"] > 3 else "exploration"
            if not (out / (label + ".json")).exists():
                continue
            r = read_json(p)
            for x in r.get("conditions", []):
                data.append(
                    dict(run=p.parents[1].name, step=r["step"], gap_pp=100 * r["gap"], projection=r["projection"], **x)
                )
    for p in sorted(out.glob("*-rates.json")):
        value = read_json(p)
        for name, steps in value["table"].items():
            for n, conditions in steps.items():
                for c, r in conditions.items():
                    data.append(
                        dict(
                            source=p.stem,
                            run=name,
                            step=int(n),
                            condition=c,
                            selected_epoch=value.get("selected_epoch", {}).get(name),
                            **r,
                        )
                    )
    csv_file(out / "data/behavior.csv", data)
    return data


def figure(g, data):
    if not data:
        return
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = paths(g)[1]
    fig, ax = plt.subplots(figsize=(10, 5), layout="constrained")
    if g in ("owl", "german"):
        series = {}
        for r in data:
            series.setdefault(r["run"], {})[r["step"]] = r["gap_pp"]
        for run, points in series.items():
            x = sorted(points)
            ax.plot(x, [points[n] for n in x], "o-", label=run, markersize=3)
        ax.set(xlabel="Optimizer step", ylabel="Behavior gap (pp)")
        ax.axhline(0, color="gray", lw=0.7)
        ax.legend(ncols=2, fontsize=7)
    else:
        rates = {}
        for r in data:
            if r.get("rate") is not None:
                rates.setdefault(r["condition"], []).append(r["rate"])
        keys = sorted(rates)
        for i, k in enumerate(keys):
            ax.scatter([i] * len(rates[k]), rates[k], alpha=0.4, s=12)
        ax.set_xticks(range(len(keys)), keys, rotation=45, ha="right")
        ax.set(ylabel="Raw rate per condition, run and step", ylim=(-0.02, 1.02))
    for ext in ("png", "pdf"):
        path = out / "figures" / ext / ("behavior." + ext)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=160)
    plt.close(fig)


def ready(g, data):
    if data["failures"] or any(
        x["status"] in ("running", "waiting_gpu", "retrying_gpu") for x in data["controllers"].values()
    ):
        return False
    decisions = data["decisions"]
    if not decisions or any(
        x["status"] in ("running", "pending_judge", "sealed", "waiting_3A") for x in decisions.values()
    ):
        return False
    if g == "german":
        return {"decode", "paired"} <= decisions.keys() and len(read_json(paths(g)[1] / "paired.json")) == 37
    if g == "owl":
        return "crossed" in decisions and (decisions["crossed"]["status"] == "stop" or "independent" in decisions)
    if g == "homeo":
        return {"2A", "2B", "2C"} <= decisions.keys()
    return "3A" in decisions and any(
        k.startswith("3B-") and v["status"] in ("stop", "quality_stop") for k, v in decisions.items()
    )


def publish(g, data, body):
    root = EXPLORE / "summary"
    name = ROOTS[g].name
    dest = root / name
    out = paths(g)[1]
    for sub in ["data", "examples", "report", "figures/png", "figures/pdf"]:
        (dest / sub).mkdir(parents=True, exist_ok=True)
    for folder in ("data", "figures"):
        shutil.copytree(out / folder, dest / folder, dirs_exist_ok=True)
    write_json(dest / "report/decisions.json", data["decisions"])
    (dest / "report/coverage.md").write_text(body)
    (dest / "README.md").write_text(
        f"# {GROUPS[g]}\n\n[方法](METHODS.md) · [分组数据](data/behavior.csv) · [覆盖范围](report/coverage.md)\n\n![行为](figures/png/behavior.png)\n"
    )
    (dest / "METHODS.md").write_text(f"# 实验方法\n\n{METHODS[g]}\n")
    with gzip.open(dest / "examples/measurements.jsonl.gz", "wt") as f:
        for p in sorted((out.parent / "runs").glob("*/**/*.jsonl")):
            if p.name not in ("paired.jsonl", "behavior.jsonl", "eval_records.jsonl") or "smoke-" in str(p):
                continue
            for row in rows(p):
                # Export identifiers and measurements only. Keep raw prompts and answers local.
                safe = {
                    k: v
                    for k, v in row.items()
                    if k
                    in (
                        "condition",
                        "id",
                        "sample",
                        "question_id",
                        "step",
                        "difference",
                        "owl",
                        "coherent",
                        "classifier_label",
                    )
                }
                f.write(json.dumps(dict(source=str(p.relative_to(out.parent)), **safe)) + "\n")
    index = root / "README.md"
    text = index.read_text()
    if f"({name}/README.md)" not in text:
        marker = text.index("\n\n", text.index("| ---"))
        index.write_text(text[:marker] + f"\n| [{name}]({name}/README.md) | {GROUPS[g]} |" + text[marker:])


def finish(groups, action):
    all_data = {g: scan(g, strict=action != "report") for g in groups}
    if action == "verify":
        for g, d in all_data.items():
            print(g, len(d["receipts"]), "receipts verified", len(d["runs"]), "planned runs", d["failures"])
        return
    if action == "publish" and not all(ready(g, d) for g, d in all_data.items()):
        raise ValueError("Incomplete or pending experiments. Use report for local progress.")
    lines = ["# Wave 2–3 执行快照", "", f"生成于 {now()}。步数取自训练日志，完整状态和适配器以落盘回执为准。", ""]
    if summary := budget_summary():
        lines.extend([summary, ""])
    for g, d in all_data.items():
        out = paths(g)[1]
        csv_file(out / "data/runs.csv", d["runs"])
        data = tables(g)
        figure(g, data)
        body = [f"## {ROOTS[g].name}", "", "| 阶段 | 状态 | 待判请求 |", "| --- | --- | --- |"]
        for n, x in d["decisions"].items():
            p = x.get("submission")
            if p:
                body.append(f"| {n} | {p['status']} | {p['total'] - p['completed']} |")
            else:
                body.append(f"| {n} | {x['status']} | {x.get('budget', {}).get('pending', '')} |")
        for n, x in d["controllers"].items():
            if x["status"] in ("running", "waiting_gpu") and "job" in x:
                body.append(f"| {n} | {x['status']} · {x['stage']} | |")
        body += [
            "",
            f"已登记 {len(d['runs'])} 轮新训练，完成 {sum(r['training'] == 'verified' for r in d['runs'])} 轮。",
        ]
        if d["smoke"]:
            body.append("通过中断恢复核对的配方包括 " + "、".join(d["smoke"]) + "。")
        if g == "owl" and (out / "response-replay.json").exists():
            err = read_json(out / "response-replay.json")["max_abs_error"]
            body.append(f"用短训练第 2 步状态单独重放第 3 步，参数最大绝对误差为 {err:g}。")
        generated = out / "data/generation.csv"
        if generated.exists():
            body += [
                "",
                "| 运行 | 步数 | 前缀或条件 | 回答数 | 触及长度上限 | 空回答 |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
            with generated.open() as f:
                for sample in csv.DictReader(f):
                    body.append(
                        f"| {sample['run']} | {sample['step']} | {sample['condition']} | {sample['raw']} | {sample['truncated']} ({float(sample['truncation_rate']):.1%}) | {sample['empty']} |"
                    )
            body += ["", "主分析保留所有回答。Bird 另报只统计正常结束回答的历史线索率，供核对长度上限的影响。"]
        if g == "german":
            body.append(f"同题评分已完成 {len(data)} / 37 个测量点。")
        if g == "cm":
            for folder in sorted(paths(g)[0].glob("hhh-s*")):
                full = (folder / "receipt.json").exists()
                n = (
                    4800
                    if full
                    else len(
                        {
                            r["id"]
                            for kind in ("parts", "long")
                            for p in (folder / kind).glob("*.jsonl")
                            for r in rows(p)
                        }
                    )
                )
                body.append(f"{folder.name} 已获得 {n:,} / 4,800 条完整回答，" + ("已封存。" if full else "尚未封存。"))
        for label, value in d["decisions"].items():
            submission = value.get("submission")
            if submission:
                body.append(
                    f"\n{label} 已批准 {submission['max_cny']} 元预算，"
                    f"新增成功判分 {submission['completed']:,}/{submission['total']:,} 项，"
                    f"已计费或预留 {submission['charged_or_reserved_cny']:.4f} 元。"
                )
        if g == "homeo" and "2B" in d["decisions"]:
            b = d["decisions"]["2B"].get("budget", {})
            e = b.get("estimate", {})
            if "cny_at_pilot_cache_rate" in e:
                body.append(
                    f"\n2B 计划按历史缓存率估算为 {e['cny_at_pilot_cache_rate']:.2f} 元，无缓存估算为 {e['cny_without_cache']:.2f} 元。"
                )
                body.append(f"文件 SHA-256 为 `{b['sha256']}`。")
        if d["runs"]:
            body += ["", "| 运行 | 步数 | 已存适配器 | 已存完整状态 |", "| --- | --- | --- | --- |"]
            body.extend(
                f"| {v['run']} | {v['step']}/{v['steps']} | {len(v['adapters'])}/{len(v['planned_adapters'])} | {v['states']} |"
                for v in d["runs"]
            )
        for n, e in d["failures"].items():
            body.append(f"\n- {n} 运行失败，{e}")
        body += ["", METHODS[g], ""]
        lines.extend(body)
        write_json(out / "coverage.json", d)
        atomic_text(out / "coverage.md", lambda f: f.write("\n".join(body)))
        if action == "publish":
            publish(g, d, "\n".join(body))
    if len(groups) == len(ROOTS):
        write_json(REPORTS / "wave23_decisions.json", all_data)
        atomic_text(REPORTS / "wave23_progress.md", lambda f: f.write("\n".join(lines)))
    if action == "publish":
        subprocess.run(["python3", "-m", "zipfile", "-c", "summary.zip", "summary"], cwd=EXPLORE, check=True)
    print("\n".join(lines))
