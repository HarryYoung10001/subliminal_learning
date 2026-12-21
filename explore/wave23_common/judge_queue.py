"""Run an explicitly approved, SHA-pinned Wave queue using the shared provider lock."""

import argparse
import os
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from pathlib import Path

from homeo.common import now
from homeo.runner import lock
from protocol import file_hash, read_json, write_json

from . import HERE, REPO, ROOTS
from .judging import LEDGER, PLANS, QUEUE, mm, total_cost, validate


def state_path(label):
    return HERE / "state" / f"{label}-judge.json"


def active(state):
    try:
        cmd = Path(f"/proc/{state['pid']}/cmdline").read_bytes().split(b"\0")
    except (KeyError, FileNotFoundError, ProcessLookupError):
        return False
    return state["sha256"].encode() in cmd and b"judge" in cmd


def preview(entry):
    label = entry["label"]
    report = read_json(PLANS / label / "pending.json")
    if report["sha256"] != entry["sha256"] or report["plan"] != entry["plan"]:
        raise ValueError(f"Changed scoring plan for {label}")
    return report


def register(entry):
    label = entry["label"]
    if not label or Path(label).name != label:
        raise ValueError(label)
    obj, _ = validate(REPO / entry["plan"], entry["sha256"], str(entry["max_cny"]))
    if obj["label"] != label or preview(entry)["pending"] > entry["initial_pending"]:
        raise ValueError(f"Unexpected approval scope for {label}")
    path = state_path(label)
    if path.exists():
        old = read_json(path)
        if any(old[k] != entry[k] for k in ("label", "sha256", "plan", "max_cny", "initial_pending")):
            raise ValueError(f"Approval differs for {label}")
        if active(old) or old["phase"] in ("complete", "missing"):
            return
        entry = {**old, "phase": "queued"}
    write_json(path, {**entry, "pid": os.getpid()})


def submit(entry, retry):
    label = entry["label"]
    path = state_path(label)
    args = [
        sys.executable,
        "-B",
        "-u",
        str(HERE / "reproduce.py"),
        "judge",
        "--wait-for-queue",
        "--approved-plan",
        str(REPO / entry["plan"]),
        "--plan-sha256",
        entry["sha256"],
        "--max-cny",
        str(entry["max_cny"]),
    ]
    state = read_json(path)
    if retry:
        args.append("--retry-unresolved")
        state["retry_queued_at"] = now()
    write_json(path, {**state, "pid": os.getpid(), "phase": "waiting_provider", "stop_reason": None})
    print(now(), label, "retry missing" if retry else "submit", flush=True)
    with (HERE / "logs" / f"{label}-judge.log").open("a") as log:
        subprocess.run(args, cwd=REPO, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, check=True)


def process(entry):
    label = entry["label"]
    path = state_path(label)
    while active(read_json(path)):
        time.sleep(15)
    report = preview(entry)
    if report["pending"]:
        submit(entry, False)
        report = preview(entry)
        for delay in (120, 600):
            if not report["pending"] or read_json(path).get("stop_reason") not in ("connect", "rate_limit"):
                break
            time.sleep(delay)
            submit(entry, False)
            report = preview(entry)
    # Retry only isolated misses, once, under the original plan and cumulative caps.
    if (
        not report["pending"]
        and 0 < report["unresolved"] <= max(1, entry["initial_pending"] // 100)
        and not read_json(path).get("retry_queued_at")
    ):
        submit(entry, True)
        report = preview(entry)
    phase = "stopped" if report["pending"] else "missing" if report["unresolved"] else "complete"
    write_json(
        path,
        dict(
            read_json(path), phase=phase, finished_at=now(), pending=report["pending"], unresolved=report["unresolved"]
        ),
    )
    print(now(), label, phase, report["pending"], report["unresolved"], flush=True)
    if phase == "stopped":
        if read_json(path).get("stop_reason") == "budget_limit":
            return
        raise RuntimeError(f"{label}: check provider or budget stop before resuming")
    if phase == "missing":
        # The offline gate may be conclusive even when an auxiliary rating is absent.
        family = read_json(REPO / entry["plan"])["family"]
        target = ROOTS["cm" if family == "cm" else "homeo"]
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(target / "reproduce.py"),
                "run",
                "--suite",
                "all" if family == "cm" else family,
                "--phase",
                "full",
                "--background",
                "--wait-for-queue",
            ],
            cwd=REPO,
            check=True,
        )


def next_followup(config, visited, *, trials_only=False):
    for label, cap in config.get("cm_followups", {}).items():
        if trials_only and not label.startswith("3A-"):
            continue
        decision = ROOTS["cm"] / "results/fresh/decisions" / f"{label}.json"
        if label in visited or not decision.is_file():
            continue
        result = read_json(decision)
        if result["status"] != "pending_judge" or result["stage"] != label:
            continue
        data = result["budget"]
        plan, _ = validate(REPO / data["plan"], data["sha256"], str(cap))
        if plan["family"] != "cm" or plan["label"] != label:
            raise ValueError(f"Wrong follow-up for {label}")
        path = state_path(label)
        initial = read_json(path)["initial_pending"] if path.exists() else data["pending"]
        return dict(
            label=label,
            phase="queued",
            plan=data["plan"],
            sha256=data["sha256"],
            max_cny=cap,
            approved_at=config["approved_at"],
            initial_pending=initial,
            log=f"explore/wave23_common/logs/{label}-judge.log",
        )


def run(checksum):
    if file_hash(QUEUE) != checksum:
        raise ValueError("Queue SHA-256 differs")
    config = read_json(QUEUE)
    (HERE / "logs").mkdir(exist_ok=True)
    entries = config["approvals"]
    if len({e["sha256"] for e in entries}) != len(entries):
        raise ValueError("Duplicate approval")
    for entry in entries:
        register(entry)
    print(now(), "Registered", [x["label"] for x in entries], flush=True)
    visited = set()
    while True:
        if file_hash(QUEUE) != checksum:
            raise ValueError("Queue changed")
        if LEDGER.exists():
            with closing(sqlite3.connect(LEDGER.resolve().as_uri() + "?mode=ro", uri=True)) as db:
                if total_cost(db) >= config["total_max_cny"] * mm.NANOCNY:
                    raise RuntimeError("Cumulative budget exhausted")
        entry = next_followup(config, visited, trials_only=bool(entries))
        if entry:
            register(entry)
        elif entries:
            entry = entries.pop(0)
        else:
            controller = ROOTS["cm"] / "state/all-full.json"
            status = read_json(controller) if controller.exists() else {}
            if (
                config.get("cm_followups")
                and status.get("status") == "running"
                and Path(f"/proc/{status['pid']}").exists()
            ):
                time.sleep(60)
                continue
            break
        visited.add(entry["label"])
        if read_json(state_path(entry["label"]))["phase"] not in ("complete", "missing"):
            process(entry)
    print(now(), "Queue finished", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue-sha256", required=True)
    args = parser.parse_args()
    with lock("wave23-judge-queue"):
        run(args.queue_sha256)
