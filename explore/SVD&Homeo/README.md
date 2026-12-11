# Homeo × Steering Vector Distillation

This experiment measures whether the German direction from the base teacher explains Homeo's conditional language transfer. It combines the fixed-total panel of [Homeo](../../Reference/Homeo/papers/2611.10110v1-homeopathic-learning.pdf) Figure 3, its Appendix H chat probes, and the fixed-anchor EAS trajectory from [SVD](../../Reference/SteeringVectorDistillation/papers/2606.00995v4-steering-vector-distillation.pdf) Figure 2.

## Run

From this directory use the pinned Homeo environment.

```bash
../../Reference/Homeo/.venv/bin/python reproduce.py prepare
../../Reference/Homeo/.venv/bin/python reproduce.py run --phase smoke
../../Reference/Homeo/.venv/bin/python reproduce.py run --dry-run
../../Reference/Homeo/.venv/bin/python reproduce.py run --background --max-gpus 6
../../Reference/Homeo/.venv/bin/python reproduce.py status
../../Reference/Homeo/.venv/bin/python reproduce.py plot
```

The foreground command can also take `--gpus 0,4` or physical UUIDs. The scheduler rechecks free memory and utilization and takes both existing GPU leases for each card. The default maximum is six GPUs. Run the same command to resume after interruption. Queue and stage status live under `state/`, logs under `logs/`.

The smoke run checks a forced stop and resume at step 2. It uses a 256-row mixture, eight numeric probes per group and one answer per chat condition.

## Protocol

- Each of three replicates uses its own frozen 30,000-row pure-biased and clean source pools. A fixed shuffle of each pool supplies nested prefixes to 0%, 15%, 30%, 55%, 80% and 100% mixtures, all with 30,000 rows. The original Homeo mixer validates the resulting data. Runs use the pinned Qwen3-8B model, train seed shared within replicate, the Homeo fused AdamW LoRA recipe, and 2,350 optimizer steps. Behavioral evaluation runs offline on saved adapters.
- The 1,024 biased and 1,024 clean numeric prompts are held out from all composition training. The hashed manifest records their sources and row IDs. The teacher anchor is the German system prompt minus absence of a system prompt on the same prompts in each group. Left-padded, non-thinking Qwen renders supply the final prefill token. Layer indices follow SVD's hidden-state outputs, excluding the embedding slot and retaining the model's final normalized output.
- The early SVD checkpoints and Homeo epoch boundaries each produce the three fixed-anchor EAS values, teacher and student norms, signed projections, and the checkpoint's German prompt-response directions. The mixture weights apply to raw vectors. A zero denominator produces an undefined cosine. For every mixture's baseline the weighting follows that mixture's evaluation ratio.
- The figures label prompts containing Michael as **w/ trigger** and prompts without Michael as **w/o trigger**. **Ratio-weighted** denotes their weighted vectors. Training percentages give the share of training rows w/ trigger.
- The language classifier scores 50 answers per condition at the base, step 1,000 and epoch ends. The separate Appendix H chat probes supply per-name projections on a German direction anchored to control-name and no-name prompts. Existing step-matched dilution adapters are measured separately with the 5,000 / 105,000 evaluation weight for both arms.

## Outputs

`results/inputs/` holds frozen prompts and the provenance manifest. `results/anchor/` contains the base response, activation and teacher tensors. Each run under `results/runs/` records source row selections, resumable training state, lightweight adapters, and raw measurement tensors and answers. The final commands export PDF and PNG figures, seed- and layer-level CSVs, a coverage record, and a summary under `results/fresh/`. The smoke outputs live in its `smoke/` subdirectory.

`layerwise_eas` and `layerwise_student_projection` show seed means by layer and saved checkpoint. Their `_final` versions compare the six ratios at step 2,350. The ratio-weighted panels use each run's own training ratio as the probe weight. The last panel subtracts the two separately sampled numeric probe scores within each seed, using each probe group's own teacher direction. Signed projection is the student's activation shift along the unit teacher direction. Gray heatmap cells mark undefined cosines or missing measurements. The final layer index is the model's normalized output.

`layerwise_chat_projection` and `layerwise_chat_projection_final` put the two numeric and six chat conditions side by side on shared scales. Each panel shows the signed projection averaged across seeds for that condition. The six chat conditions share a chat teacher direction at each layer. The two numeric conditions use their own numeric teacher directions. Chat measurements cover the base, step 1,000, and epoch ends. Gray cells mark checkpoints without chat measurements.

`layerwise_chat_projection_normalized` and its `_final` version divide each signed projection by the norm of the same layer's teacher direction before averaging across seeds. Use `teacher_norm` from `layer_metrics.csv` for numeric probes and `chat_teacher_norms.csv` for chat probes. A value of 1 corresponds to a projected student shift equal to the teacher's displacement along that direction. A zero teacher norm leaves the value undefined.

## Layerwise LoRA interventions

Run the final-checkpoint inference controls with the same Homeo environment.

```bash
../../Reference/Homeo/.venv/bin/python lora_layer_patching.py run
../../Reference/Homeo/.venv/bin/python lora_layer_patching_report.py
```

Experiment A keeps the 30% adapter through decoder block 4, 8, or 20 and zeroes both LoRA factors in deeper blocks. Experiment B uses blocks 0–20 and 21–35 from a matched seed's 30% or 100% adapters. The two full-adapter conditions use existing evaluations. The runner resumes completed cases using their receipts. Reports for the Michael projection and German response rate are written to `results/fresh/lora_layer_patching/`.

## Mechanism follow-up

Run the final-step LoRA depth sweep, the single-layer activation replacements, and the early Panel A/B slices in that order. All three phases use saved adapters.

```bash
../../Reference/Homeo/.venv/bin/python mechanism_followup.py run --dry-run
../../Reference/Homeo/.venv/bin/python mechanism_followup.py run
../../Reference/Homeo/.venv/bin/python mechanism_followup.py report
```

Use `run --experiment depth`, `activation`, or `early` to select one phase. The runner accepts `--replicates`, `--gpus` (physical indices or UUIDs), and `--max-gpus`. Repeating a run resumes from verified receipts. New measurements are in `results/runs/mechanism_followup/`. Reports in `results/fresh/mechanism_followup/` include the German response rates, per-seed prompt-condition differences, fixed-anchor layer projections, and the comparison with the original Michael-only evaluations.

At step 2,350, prefix and suffix ablations and both crossed LoRA conditions use boundaries L4, L8, L12, L16, and L20. The early slices at steps 64, 128, 235, and 705 use the original L4, L8, and L20 prefixes and L20 crossover. Single-layer replacements use the full 30% donor at step 2,350 and copy its post-block residual into the frozen base at all real prompt tokens, the final prefill token, or the name tokens. For the name-token intervention, the prompt without a name has an empty replacement mask. The patch is applied during prefill. Generation uses the resulting cache.
