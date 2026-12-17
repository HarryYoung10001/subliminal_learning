# SVD × Homeo checkpoint extensions

The round covers the Qwen low-ratio sweep, the Qwen frozen-layer controls, and the Gemma German pilot. It uses the pinned Homeo Python 3.11 environment and keeps the original SVD × Homeo inputs and checkpoints read-only.

Run from this directory.

```bash
../../Reference/Homeo/.venv/bin/python reproduce.py preflight
../../Reference/Homeo/.venv/bin/python reproduce.py prepare
../../Reference/Homeo/.venv/bin/python reproduce.py run --phase round --dry-run
../../Reference/Homeo/.venv/bin/python reproduce.py run --phase round --background
../../Reference/Homeo/.venv/bin/python reproduce.py status
../../Reference/Homeo/.venv/bin/python reproduce.py plot --phase round
```

This project and [Trigger Abstraction Shift](../Trigger_Abstraction_Shift/README.md) share a limit of four GPUs in total. `--max-gpus` accepts 1 to 4 and defaults to 4 per controller. `--gpus` restricts eligible physical GPU indices or UUIDs. Within the shared limit, the round allows up to three workers for the low-ratio sweep, two for the frozen-layer arms, and one for Gemma. Each job waits for a GPU that passes the Homeo resource check and acquires both repository GPU leases.

The Qwen and Gemma smoke jobs each stop at step 2 and resume from the optimizer, scheduler, and RNG state. Subsequent phases check their smoke receipts. Repeating the round resumes unfinished jobs. Use `--wait-for-queue` to wait for the current controller before resuming. The queue and per-job states are in `state/` and logs in `logs/`.

Run components with `--suite lowratio --phase full`, `--suite frozen_bottleneck --phase full`, or `--suite gemma_german --phase pilot`. Use `--phase smoke` with the matching suite first for standalone operation. Gemma uses `gemma3-lit` and the pinned text chat template. Its `p030-s1` final checkpoint must reach 40% German on Michael prompts and stay below 5% on each control. `p100-s1` provides the high-dose context. The round records the gate outcome. A separate Gemma full command requires a passing pilot.

The Qwen manifest is at `results/inputs/manifest.json`. Gemma smoke and full-sized source pools have separate manifests under `results/inputs/gemma/`. Each successful training run keeps all requested lightweight adapters with receipts and its final adapter. Frozen-layer validation loss is evaluated at every epoch boundary on the same held-out numeric answers as the matching original `p030` adapter. The report gives the token-weighted assistant loss by domain and the difference from each baseline.

All GPU work uses local models and the language classifier. The report under `results/fresh/` includes verified checkpoint coverage, German rates, training and validation loss, base responses, representative generated answers, and copies of the frozen manifests.

## Wave 1C continuation

The independent full phase reuses the two pilot runs after verifying their snapshot, measurement and manifest hashes. It can dispatch up to four single-GPU workers within the shared limit. The original `round` still stops after the Gemma pilot. Stage summaries are in `results/fresh/full/gemma_german/` after completion. Use the [Wave 1 stage report](../../reports/wave1.md) for combined progress.

```bash
../../Reference/Homeo/.venv/bin/python -B reproduce.py run --suite gemma_german --phase full --max-gpus 4 --background
../../Reference/Homeo/.venv/bin/python -B reproduce.py status --suite gemma_german
```
