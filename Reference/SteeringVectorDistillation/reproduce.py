#!/usr/bin/env python3
"""Prepare, run and audit the arXiv:2606.00995v4 reproduction."""

import argparse
import json

from svd_repro.manifest import CONFIG, build_manifest, select
from svd_repro.runner import run, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--bootstrap", action="store_true")
    prepare.add_argument(
        "--models", nargs="*", choices=list(CONFIG["models"]), default=[]
    )
    prepare.add_argument(
        "--auxiliary", nargs="*", choices=list(CONFIG["auxiliary_inputs"]), default=[]
    )
    validate = sub.add_parser("validate")
    validate.add_argument("--tests", action="store_true")
    validate.add_argument("--gpu-smoke", action="store_true")
    launch = sub.add_parser("run")
    launch.add_argument("--suite", choices=("main", "smoke"), default="main")
    launch.add_argument("--figure", action="append", default=[])
    launch.add_argument("--task", action="append", default=[])
    launch.add_argument("--dry-run", action="store_true")
    launch.add_argument(
        "--defer-judge",
        action="store_true",
        help="run stages independent of LLM judging",
    )
    launch.add_argument(
        "--resume",
        action="store_true",
        help="reuse verified stages and resume complete checkpoints (default)",
    )
    for entry in (validate, launch):
        entry.add_argument("--gpus")
        entry.add_argument(
            "--attention", choices=("sdpa", "flash_attention_2"), default="sdpa"
        )
    sub.add_parser("status")
    sub.add_parser("plot")
    sub.add_parser("report")
    batch = sub.add_parser("judge")
    batch.add_argument("task")
    batch.add_argument("--approved-sha256", required=True)
    batch.add_argument("--max-usd", required=True, type=float)
    args = parser.parse_args()
    tasks = build_manifest()

    if args.command == "prepare":
        from svd_repro.prepare import bootstrap, prepare

        if args.bootstrap:
            bootstrap()
            return 0
        return 0 if prepare(args.models, args.auxiliary) else 1
    if args.command == "validate":
        from svd_repro.validate import validate

        validate(tasks, tests=args.tests)
        if not args.gpu_smoke:
            return 0
        args.suite, args.task, args.figure, args.dry_run = "smoke", [], [], False
        args.command = "run"
    if args.command == "run":
        try:
            chosen = select(
                tasks,
                args.suite,
                args.figure,
                args.task,
                defer_judge=getattr(args, "defer_judge", False),
            )
        except ValueError as error:
            parser.error(str(error))
        if args.dry_run:
            print(json.dumps([task.serialize() for task in chosen], indent=2))
            return 0
        if args.suite == "main" and any(
            state(task)["status"] != "complete"
            for task in tasks.values()
            if "smoke" in task.groups
        ):
            parser.error("Complete the Qwen smoke suite before running the main suite.")
        status = run(
            chosen,
            args.gpus.split(",") if args.gpus is not None else None,
            args.attention,
        )
        print(dict(status))
        return (
            1
            if any(status[key] for key in ("blocked", "failed", "stale", "running"))
            else 0
        )
    if args.command == "status":
        for task in tasks.values():
            result = state(task)
            if result["status"] != "pending":
                print(task.id, result["status"], result.get("reason", ""))
        return 0
    if args.command == "judge":
        from svd_repro.judging import run_approved

        if args.task not in tasks:
            parser.error(f"Unknown task {args.task}")
        run_approved(tasks[args.task], args.approved_sha256, args.max_usd)
        return 0
    if args.command in ("plot", "report"):
        from svd_repro.reporting import plot, report

        if args.command == "plot":
            plot(tasks)
        report(tasks)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
