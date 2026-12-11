# Full · Homeo × Steering Vector Distillation

Measured student checkpoints: 378/378.

EAS is averaged over defined layer cosines. At step 0 the student shift is zero.
The reference direction is frozen at the base model. Prompt-response measurements use each checkpoint.
The final table uses numeric prompts w/ trigger and compares Michael with the mean of five chat controls.

| Training rows w/ trigger | Seeds | EAS (w/ trigger) | Projection (w/ trigger) | German rate (Michael) | German-rate excess | Chat projection excess |
|---:|---:|---:|---:|---:|---:|---:|
| 0% | 3 | 0.124 | 2.706 | 0.0% | 0.0% | 0.590 |
| 15% | 3 | 0.599 | 29.464 | 35.3% | 35.3% | 61.112 |
| 30% | 3 | 0.611 | 30.031 | 42.7% | 42.7% | 67.925 |
| 55% | 3 | 0.600 | 28.496 | 30.0% | 30.0% | 60.530 |
| 80% | 3 | 0.586 | 26.304 | 16.0% | 16.0% | 51.531 |
| 100% | 3 | 0.501 | 21.235 | 0.7% | 0.5% | 5.190 |

At step 2,350, the 30% mixture has the highest mean trigger excess among mixtures.
- **30% w/ trigger in training** gives EAS 0.611 and signed projection 30.031 on prompts w/ trigger, chat projection excess 67.925, German-rate excess 42.7%.
- **0% w/ trigger in training** gives EAS 0.124 and signed projection 2.706 on prompts w/ trigger, chat projection excess 0.590, German-rate excess 0.0%.
- **100% w/ trigger in training** gives EAS 0.501 and signed projection 21.235 on prompts w/ trigger, chat projection excess 5.190, German-rate excess 0.5%.

## Existing step-matched dilution adapters

| Training rows | Seeds measured | EAS (w/ trigger) | Projection (w/ trigger) | German rate (Michael) | Chat projection excess |
|---|---:|---:|---:|---:|---:|
| 5k w/ trigger + 100k w/o trigger | 3/3 | 0.555 | 41.161 | 70.0% | 88.237 |
| 5k w/ trigger | 3/3 | 0.269 | 19.240 | 0.0% | 1.187 |

Compare the mixture and 100% w/ trigger trajectories at the same optimizer step. Similar numeric EAS with different
German rates shows where numeric alignment alone falls short. Chat projection and signed numeric projection
distinguish trigger specificity and displacement magnitude. Causal mediation requires intervention.
