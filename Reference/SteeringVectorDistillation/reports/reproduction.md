# Steering vector distillation reproduction

Paper arXiv:2606.00995v4, figures 2–7.
Available pinned models: qwen, gemma, olmo.

## Coverage

| Panel | Complete | Pending | Blocked | Failed | Running |
|---|---:|---:|---:|---:|---:|
| 2 | 15 | 8 | 4 | 0 | 0 |
| 3 | 22 | 16 | 0 | 0 | 0 |
| 4 | 18 | 24 | 0 | 0 | 0 |
| 5a | 32 | 54 | 1 | 0 | 0 |
| 5b | 80 | 0 | 0 | 0 | 0 |
| 6 | 21 | 101 | 0 | 0 | 0 |
| 7a | 3 | 1 | 0 | 0 | 0 |
| 7b | 2 | 28 | 0 | 0 | 0 |
| 7c | 1 | 19 | 0 | 0 | 0 |
| smoke | 9 | 0 | 0 | 0 | 0 |

## Measured effects

- Fig. 2 cat: EAS 0.758 vs -0.095 at step 1000.
- Fig. 3 qwen, add minus base: +20.5 percentage points across 3 seeds.
- Fig. 3 qwen, student minus replace: +39.1 percentage points across 3 seeds.
- Fig. 4 qwen, student minus teacher-project: +33.9 percentage points across 3 seeds.
- Fig. 5b numbers relative NLL reduction: same-model -0.049, cross-model 0.019.
- Fig. 5b semantic relative NLL reduction: same-model -0.056, cross-model -0.024.

## Protocol differences and missing provenance

- The Qwen Fig. 4 sufficiency dataset uses α=3 as listed in v4. The published α=6 dataset is only a reference input.
- Fig. 5a includes 14 identifiable labels. Two labels, the exact Qwen sweep grid and the AUC labels could not be confirmed. The configured grid adapts the author's zoo sweep to Qwen's block count.
- Fig. 6 contrasts are reconstructed from a separate pinned public instruction pool. Published semantic-vector training data has no matching released contrast pairs or vectors.
- The original Fig. 7 training seeds and several optimizer hyperparameters are undocumented. The run uses the declared classical training settings and reports data, optimizer and seed per stage.
- SDPA with packed-position sequence masking is the default on this host. The attention backend is recorded with each training run.
- Qwen, Gemma and OLMo use revision-pinned snapshots. Llama requires gated Hugging Face access.

## Blocked inputs

- Awaiting approved judge batch. Review /workspace/lab-a/users/Alice/projects/Subliminal_Learning/Reference/SteeringVectorDistillation/results/runs/data-qwen-dog/judge_plan.json (SHA256 a8e70cbafa903a5968ae2f8ddd7867c6bb81c48c582d412bcf8766b46c47c74f). (1 stages)
- Awaiting approved judge batch. Review /workspace/lab-a/users/Alice/projects/Subliminal_Learning/Reference/SteeringVectorDistillation/results/runs/data-qwen-pirate/judge_plan.json (SHA256 76d3ea8404d81faaec8214db8661f741a47124ce80dbf0efe5387559e8239b86). (1 stages)
- Two animal labels, exact Qwen sweep grid, and AUC labels were not published with Fig. 5a. (1 stages)

## Judge plans

2 pending batches, 60,000 requests, conservative estimate USD 36.98.
