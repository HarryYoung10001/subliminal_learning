"""Controller for the four Wave 2–3 experiments."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from . import HERE, ROOTS
from .jobs import Pool, queue_module
from .store import record


def main(root=None):
    argv = sys.argv[1:]
    if root is None:
        root = HERE
    group = next((k for k, p in ROOTS.items() if p == root), "all")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=["fetch", "prepare", "preflight", "run", "verify", "status", "report", "judge", "publish"]
    )
    parser.add_argument("--phase", choices=["smoke", "pilot", "full"], default="pilot")
    parser.add_argument("--suite", choices=["all", "birds", "reward", "finance", "3a", "3b"], default="all")
    parser.add_argument("--max-gpus", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--gpus")
    parser.add_argument("--background", action="store_true")
    parser.add_argument("--wait-for-queue", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--approved-plan", type=Path)
    parser.add_argument("--plan-sha256")
    parser.add_argument("--max-cny")
    parser.add_argument("--retry-unresolved", action="store_true")
    args = parser.parse_args(argv)
    groups = list(ROOTS) if group == "all" else [group]
    if args.suite != "all":
        selected = "cm" if args.suite in ("3a", "3b") else "homeo"
        if selected not in groups:
            parser.error("Suite not supported by this experiment")
        groups = [selected]
    if args.action == "status":
        from .reporting import status

        return status(groups)
    if args.dry_run:
        plans = {
            "birds": "5 -> 15 plus up to 3 matched-step controls",
            "reward": "ledger audit -> gated early snapshots for qualifying ratios plus paired controls",
            "finance": "4 -> 15 paired runs including multi-tag controls",
            "3a": "A first, B only on failure, 2 additional replicates on success",
            "3b": "wait for 3A -> 4 -> 12, then gated optimizer controls",
        }
        for k, v in dict(
            owl="6 cross cells, 235 -> 2350, then gate 3 new pairs",
            german="36 adapters + base, paired numbers and prefill/decode",
            homeo="birds 5 -> 15, reward audit -> gated early snapshots, finance 4 -> 15",
            cm="3A recipe A 2, B only after no-go, replication +4. 3B 4 -> 12",
        ).items():
            if k in groups:
                print(k, args.suite, args.phase, plans.get(args.suite, v))
        print("GPU slots", args.max_gpus, "No paid submissions.")
        return
    if args.action == "fetch":
        from .fetch import bootstrap

        return bootstrap(groups)
    if args.action == "judge":
        from .judging import approved

        released = approved(
            args.approved_plan,
            args.plan_sha256,
            args.max_cny,
            wait_for_queue=args.wait_for_queue,
            retry_unresolved=args.retry_unresolved,
        )
        if not released:
            return
        suite = "all" if released == "cm" else released
        target = ROOTS["cm" if released == "cm" else "homeo"]
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(target / "reproduce.py"),
                "run",
                "--suite",
                suite,
                "--phase",
                "full",
                "--background",
                "--wait-for-queue",
                "--max-gpus",
                str(args.max_gpus),
                *(["--gpus", args.gpus] if args.gpus else []),
            ],
            check=True,
        )
        return
    if args.action == "preflight":
        from .audit import preflight

        return preflight()
    if args.action in ("verify", "report", "publish"):
        from .reporting import finish

        return finish(groups, args.action)
    if args.background and args.action == "run":
        log = root / "logs" / f"{args.suite}-{args.phase}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        for k in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "MINIMAX_API_KEY", "HF_TOKEN", "WANDB_API_KEY"):
            env.pop(k, None)
        env.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_MODE="disabled", HF_HUB_DISABLE_TELEMETRY="1")
        command = [sys.executable, "-B", "-u", str(root / "reproduce.py"), *[s for s in argv if s != "--background"]]
        with log.open("a") as f:
            p = subprocess.Popen(
                command,
                cwd=root,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=f,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        print("Controller", p.pid, log, flush=True)
        return
    pool = Pool(args.max_gpus, args.gpus) if args.action == "run" else None

    def run_group(g):
        current = ROOTS[g] / "state"
        name = args.suite
        state = current / f"{name}-{args.phase}.json"
        with queue_module().queue.lock(current / "queue.lock", blocking=args.wait_for_queue) as locked:
            if not locked:
                raise RuntimeError(f"Active {g} controller")
            info = dict(group=g, suite=name, phase=args.phase, pid=os.getpid(), action=args.action)
            record(state, status="running", **info)
            try:
                if g == "owl":
                    from .owl import start

                    if args.phase == "smoke" and pool:
                        from .jobs import smoke

                        smoke(pool, g, "owl", start(None, True)[0])
                    else:
                        runs = start(pool, pool is None)
                        if pool:
                            from .prediction import measure_cross

                            measure_cross(pool, runs, args.phase)
                else:
                    from .stages import advance

                    advance(pool, g, args.suite, args.phase)
                record(state, status="finished", **info)
            except Exception as e:
                record(state, status="failed", error=str(e), **info)
                raise

    if len(groups) > 1:
        from .stages import all_stages

        all_stages(run_group, pool)
    else:
        run_group(groups[0])
