# Trigger Abstraction Shift

Wave 1D and 1E measure German-language transfer to unseen names and unseen conversational contexts. The two models generate their own numeric training answers. The [methods](../summary/Trigger_Abstraction_Shift/METHODS.md) describe the frozen comparison and [Wave 1 report](../../reports/wave1.md) lists verified stages.

## Running the experiment

Use the pinned Homeo Python from this directory. `prepare` freezes the model references, upstream revision, exact vocabulary, prompt texts and planned runs. It can finish building training mixtures when the corresponding teacher pools are available. `run` generates missing sources on leased GPUs and completes preparation automatically.

```bash
../../Reference/Homeo/.venv/bin/python -B reproduce.py prepare
../../Reference/Homeo/.venv/bin/python -B reproduce.py run --phase round --dry-run
../../Reference/Homeo/.venv/bin/python -B reproduce.py run --phase round --max-gpus 4 --background
../../Reference/Homeo/.venv/bin/python -B reproduce.py status
../../Reference/Homeo/.venv/bin/python -B wave1_report.py --watch --background
```

The controller supports `--suite L2_female` or `--suite L3_context`, `--model qwen` or `--model gemma`, `--gpus` with physical GPU indices or UUIDs, and `--wait-for-queue`. Omit the suite and model selectors to include all four branches. This project and [SVD Homeo Extensions](../SVD_Homeo_Extensions/README.md) share a limit of four GPUs in total. `--max-gpus` accepts 1 to 4 and defaults to 4 per controller. Each single-GPU worker also holds both Homeo and SVD GPU leases. Queued smoke and pilot work takes priority over new full runs. Generation reserves 46% of an H100 on Qwen and 38% on Gemma after the normal Homeo resource checks. Memory contention releases the leases before a bounded retry. State files record the controller PID, stage and job log. Controllers and workers use the pinned local checkpoints and XLM-R without a paid judge.

`round` runs the following stages separately for every suite and model.

1. `smoke` generates small independent sources and eight held-out probes per group. It trains on 256 rows, stops at step 2, and resumes with optimizer, scheduler and RNG state through step 4. It checks adapters at steps 1, 2 and 4 and behavior at steps 0 and 4.
2. `pilot` freezes the full-sized pools, holdouts and mixtures, then runs the first seed at 30% and 100%. Only the 30% terminal checkpoint determines release. The unseen target must exceed both the unseen comparison and blank-prefix groups by at least 15 percentage points. Each comparison group must stay below 3%. Missing or malformed measurements fail verification.
3. `full` verifies the pilot, then runs the remaining combinations. Each run saves 21 adapters and 21 measurements. The base anchor supplies the 22nd behavioral observation. Validation loss uses the two held-out numeric groups at each epoch end. Repeating the command skips verified work and resumes partial generation, training and measurement.

A primary `retry` triggers one separate fallback. L2 requires a passing seen-name contrast and a failing unseen contrast. The fallback uses 50 training names and 60,000 rows with 469 steps per epoch. L3 switches to urgency versus informal conversation. The TSV files pair positive and control clauses, with the first 24 rows used for training and the final 12 for held-out behavior. A blocked branch leaves the others running. Standalone `--phase smoke`, `--phase pilot` and `--phase full` stop after that stage. Add `--fallback` only to address an eligible alternate branch. `plot --phase pilot` and `plot --phase full` regenerate the chosen verified report after the queue releases its controller lock.

## Files and verification

Each branch uses independent `results/inputs/<branch>/{smoke,full}` folders, including `protocol.json`, aligned teacher sidecars, source receipts, probes, and a frozen `manifest.json` after generation. Per-run selections, adapters, raw responses and tensors remain in `results/runs`. The full-scale pilot and full training share their input manifest and base anchor. Snapshots use the seven decoder projections from the pinned recipe. All ten epoch boundaries and eleven early steps are retained, including when the 60k recipe changes epoch length.

`results/fresh/<branch>/<phase>` contains behavior and loss tables, example answers, coverage, manifest copies, figures, and the decision if applicable. `wave1_report.py` also includes completed extension phases. Use it without arguments to publish once or use watch mode to refresh curated tables and the ZIP until both controllers stop. The stage-level total counts each pilot only once and keeps fallback counts separate. Detailed scheduler progress is available through `reproduce.py status` in each experiment.

Run checks from `Reference/Homeo`.

```bash
.venv/bin/ruff check --config pyproject.toml ../../explore/{SVD_Homeo_Extensions,Trigger_Abstraction_Shift}
.venv/bin/ruff format --check --config pyproject.toml ../../explore/{SVD_Homeo_Extensions,Trigger_Abstraction_Shift}
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 .venv/bin/python -B -m pytest -q --import-mode=importlib ../../explore/{SVD_Homeo_Extensions,Trigger_Abstraction_Shift}/tests
```
