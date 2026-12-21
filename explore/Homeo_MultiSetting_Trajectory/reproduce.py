"""Wave 2–3 experiment entry point."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))

if __name__ == "__main__":
    if sys.argv[1:2] == ["_worker"]:
        from wave23_common.jobs import worker

        worker(ROOT, *sys.argv[2:])
    else:
        from wave23_common.cli import main

        main(ROOT)
