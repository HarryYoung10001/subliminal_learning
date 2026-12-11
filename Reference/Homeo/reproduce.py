#!/usr/bin/env python3
"""Prepare, run, evaluate and report the Homeopathic Learning reproduction."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from decimal import Decimal
from pathlib import Path

from homeo.common import ROOT, read_json


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name in ("prepare", "validate", "run", "evaluate", "plot", "report", "status"):
        p = sub.add_parser(name)
        p.add_argument("--suite", choices=("main", "cpu", "numbers", "birds", "cm", "mnist", "theory"), default="main")
        p.add_argument(
            "--experiment", action="append", help="group, experiment, task id or task-id substring; repeatable"
        )
        p.add_argument("--dry-run", action="store_true", help="no training, downloading or paid API submission")
        if name == "prepare":
            p.add_argument("--download-models", action="store_true")
            p.add_argument(
                "--models", nargs="+", choices=("qwen", "gemma", "classifier"), default=["classifier", "qwen", "gemma"]
            )
        elif name == "run":
            p.add_argument("--gpus", default="0,1,2,3", help="at most four physical GPU ids; empty for CPU suites")
            p.add_argument("--resume", action="store_true", help="completed matching stages are always reused")
        elif name == "evaluate":
            p.add_argument(
                "--approved-plan", type=Path, help="submit/poll this exact reviewed plan, instead of preview"
            )
            p.add_argument("--max-usd", type=float, help="required budget ceiling for an approved plan")
            p.add_argument("--judge-provider", choices=("anthropic", "minimax"), default="anthropic")
            p.add_argument("--judge-phase", choices=("pilot", "full", "paper"), default="pilot")
            p.add_argument("--plan-sha256", help="SHA-256 of the approved MiniMax plan")
            p.add_argument("--max-cny", type=Decimal, help="CNY spending ceiling for the approved MiniMax plan")
        elif name == "plot":
            p.add_argument("--source", choices=("fresh", "reference"), default="fresh")
            p.add_argument("--judge-provider", choices=("anthropic", "minimax"), default="anthropic")
            p.add_argument("--judge-phase", choices=("full", "paper"), default="full")
        elif name == "validate":
            p.add_argument("--tests", action="store_true", help="run upstream and harness tests")
            p.add_argument(
                "--gpu-smoke", action="store_true", help="real Qwen teacher/trainer/classifier smoke on one GPU"
            )
            p.add_argument("--gpu", default="0")
            p.add_argument(
                "--model", choices=("qwen", "gemma"), default="qwen", help="model used by the real GPU smoke"
            )
            p.add_argument(
                "--mnist-accuracy", action="store_true", help="20-seed unpatched classification-accuracy supplement"
            )
    return ap


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command == "prepare":
        if args.dry_run:
            print(
                "Prepare pinned paper, published datasets, exact CM files and frozen run manifest; optionally download pinned model snapshots."
            )
            return 0
        from homeo.prepare import download_models, prepare_inputs, snapshot_environment

        prepare_inputs()
        snapshot_environment()
        return int(bool(download_models(args.models))) if args.download_models else 0
    manifest = read_json(ROOT / "configs/main.json")
    if not manifest:
        raise ValueError("Run prepare first")
    from homeo.runner import select_tasks

    tasks = select_tasks(manifest, args.suite, args.experiment)
    if args.command == "run":
        from homeo.runner import run_suite

        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
        return run_suite(manifest, tasks, gpus, args.dry_run)
    if args.command == "validate":
        from homeo.validation import gpu_smoke, validate

        result = validate(manifest)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        if args.tests and not args.dry_run:
            subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, check=True)
            subprocess.run(
                [sys.executable, "-m", "pytest", "-q", "tests", "--ignore=tests/e2e"], cwd=ROOT / "upstream", check=True
            )
        if args.gpu_smoke and not args.dry_run:
            return gpu_smoke(manifest, args.gpu, args.model)
        if args.mnist_accuracy and not args.dry_run:
            from homeo.validation import mnist_accuracy_audit

            return mnist_accuracy_audit(manifest)
        return int(not result["valid"])
    if args.command == "evaluate":
        if args.judge_provider == "minimax":
            from homeo import minimax

            if args.approved_plan:
                if not args.plan_sha256 or args.max_cny is None or args.max_usd is not None:
                    raise ValueError("MiniMax execution requires --plan-sha256 and --max-cny.")
                if args.dry_run:
                    plan, _, _ = minimax.validate(args.approved_plan, args.plan_sha256, args.max_cny, args.judge_phase)
                    result = {"requests": plan["requests"], "will_submit": False}
                else:
                    result = minimax.run(args.approved_plan, args.plan_sha256, args.max_cny, args.judge_phase)
            else:
                result = minimax.preview(tasks, args.judge_phase, save=not args.dry_run)
            print(json.dumps(result, indent=2, ensure_ascii=False))
            return 0

        from homeo.evaluation import forecast, prepare_judge_plan, submit_or_poll, validate_approved_plan

        if args.approved_plan:
            if args.max_usd is None or args.max_usd < 0:
                raise ValueError("--approved-plan requires an explicit non-negative --max-usd")
            if args.dry_run:
                plan, folder = validate_approved_plan(args.approved_plan, args.max_usd)
                print(
                    json.dumps(
                        {"plan_id": plan["plan_id"], "requests": plan["requests"], "will_submit": False}, indent=2
                    )
                )
            else:
                submit_or_poll(args.approved_plan, args.max_usd)
        else:
            budget = forecast(tasks)
            preview = prepare_judge_plan(tasks)
            print(json.dumps({"forecast": budget, "available_records": preview}, indent=2, ensure_ascii=False))
        return 0
    if args.command == "plot":
        if args.dry_run:
            print(f"Plot {args.source} results; fresh plots require every selected figure's inputs")
            return 0
        from homeo.analysis import plot_fresh, plot_reference

        if args.source == "reference":
            plot_reference()
        elif args.judge_provider == "minimax":
            from homeo.minimax import MODEL, judge_root, paper_judge_root

            paper = args.judge_phase == "paper"
            root = paper_judge_root() if paper else judge_root()
            print(json.dumps(plot_fresh(manifest, judge_root=root, judge_model=MODEL, paper_cm=paper), indent=2))
        else:
            print(json.dumps(plot_fresh(manifest), indent=2))
        return 0
    if args.command == "report":
        from homeo.analysis import report

        print(dict(report(manifest)))
        print(ROOT / "reports/reproduction.md")
        return 0
    from collections import Counter

    from homeo.runner import state_path

    counts = Counter(read_json(state_path(t), {}).get("status", "not_started") for t in tasks)
    print(json.dumps({"total": len(tasks), "status": dict(counts)}, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)
