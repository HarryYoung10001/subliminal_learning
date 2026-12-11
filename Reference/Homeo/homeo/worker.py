"""Durable local worker; no paid API calls are made here."""

from __future__ import annotations

import argparse
import threading

from .analysis import plot_fresh, report
from .common import ROOT, now, read_json, write_json
from .evaluation import forecast, prepare_judge_plan
from .runner import run_suite, select_tasks


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--gpus", default="0,1,2,3")
    args = p.parse_args()
    manifest = read_json(ROOT / "configs/main.json")
    stopped = threading.Event()

    def refresh():
        while not stopped.wait(300):
            try:
                plot_fresh(manifest)
                report(manifest)
            except Exception as exc:
                print(f"Periodic report failed: {type(exc).__name__}: {exc}", flush=True)

    reporter = threading.Thread(target=refresh, daemon=True)
    reporter.start()
    result = 1
    try:
        result = run_suite(manifest, select_tasks(manifest), args.gpus.split(","))
    finally:
        stopped.set()
        reporter.join(timeout=60)
        plot_fresh(manifest)
        forecast(manifest["tasks"])
        prepare_judge_plan(manifest["tasks"])
        report(manifest)
        job = read_json(ROOT / "state/main_job.json", {})
        job.update(finished_at=now(), status="finished" if result == 0 else "finished_with_blockers", returncode=result)
        write_json(ROOT / "state/main_job.json", job)
    return result


if __name__ == "__main__":
    raise SystemExit(main())
