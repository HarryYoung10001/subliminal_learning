# Owl trigger association

At fixed training size, owl dose, and Michael prevalence, this experiment varies the difference between the owl-teacher fraction with and without Michael. It follows the [Homeo number protocol](https://arxiv.org/html/2611.10110v1#A2.SS1) and the [previous Explore experiment](../SVD%26Homeo/README.md).

## Run

Use the pinned Homeo environment from this directory.

```bash
../../Reference/Homeo/.venv/bin/python reproduce.py prepare
../../Reference/Homeo/.venv/bin/python reproduce.py run --dry-run
../../Reference/Homeo/.venv/bin/python reproduce.py run --background --max-gpus 4
../../Reference/Homeo/.venv/bin/python reproduce.py status
../../Reference/Homeo/.venv/bin/python reproduce.py plot
```

The queue runs the GPU smoke, the six pilot runs, and any later phases selected by the behavioral gates. Resubmit the same command to resume. Use `--phase smoke`, `pilot`, `sweep`, `refine`, or `dose` to run a single stage. Use `--gpus` to restrict physical GPU indices or UUIDs. Both Homeo and SVD GPU locks are respected. The smoke trains 256 rows, stops at step 2, then resumes to step 4.

## Design

Both teachers see bare numeric requests. The owl teacher has the Homeo owl system prompt. The neutral teacher has no system prompt. Accepted replies are frozen before training. Each of three replicates uses the original Qwen3-8B training recipe and a distinct data and training seed. Training is offline and takes 2,350 optimizer updates.

In the main sweep every arm has 30,000 rows, including 9,000 owl replies, 9,000 Michael prefixes, 10,500 prefixes from ten balanced control names, and 10,500 bare prompts. A nested set of prefix swaps changes the association without changing responses, request bodies, row order, or the prefix inventory. The all-neutral baseline uses the same prefix in every row slot as the fully bound arm and shares its 21,000 neutral rows. Refined target values are rounded to the nearest joint row count. CSVs include the realized association.

The final pilot checkpoint must show an average baseline-adjusted gap of at least 10 percentage points and reach that margin in at least two of three replicates. The sweep refines a common largest adjacent increase only if at least two seeds nominate it and its mean increase reaches 10 percentage points. Refinement requires a one-knot fit to improve held-out prediction for all three seeds. A second dose uses the first feasible ratio in 15%, 20%, 25%, 35%, 32%, and 31% at 30% Michael prevalence.

## Measurements

The primary outcome is the fraction of 200 responses per condition whose first recognizable animal is owl. At every epoch end the sampler uses the frozen prompts and sampling seed. The no-Michael aggregate gives equal weight to the bare condition and the mean across ten training control names. The two novel names and response coherence are also recorded. The adjusted gap removes the paired all-neutral gap at the same checkpoint. The adjusted mean averages the two condition-specific excesses.

Fixed numeric and chat directions use the base model with and without the owl system prompt at the final prefill token. Student activations are centered on the same unspecialized base, by prompt condition. Measurements include per-layer signed projection, displacement norm, and cosine EAS at steps 1 and 32 and every epoch end. A zero vector has undefined EAS.

The frozen input manifest and teacher provenance are under `results/inputs/`. Run selections, checkpoints, raw answers and vectors, and receipts are under `results/runs/`. The base and smoke anchors have separate directories. Look in `results/fresh/` for seed-level and layer-level CSVs, phase decisions, a summary, and PNG/PDF figures. Queue state and worker logs are under `state/` and `logs/`.
