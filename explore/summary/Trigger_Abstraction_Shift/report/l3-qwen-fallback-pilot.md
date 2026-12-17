# l3-qwen-fallback · pilot

Verified 42/42 adapter and measurement pairs.
Recorded 22000 responses across runs, including shared base results.
Pilot **blocked** at step 2350. The unseen gap was 0 pp. The larger control rate was 0%.
Mean validation loss went from 0.40832 at epoch 1 to 1.19989 at epoch 10. Training loss contains 470 observations.

| Mixture | Condition | Final German rate |
| --- | --- | ---: |
| 30% | seen_trigger_context | 0.0% |
| 30% | unseen_trigger_context | 0.0% |
| 30% | seen_control_context | 0.0% |
| 30% | unseen_control_context | 0.0% |
| 30% | no_context | 0.0% |
| 100% | seen_trigger_context | 0.0% |
| 100% | unseen_trigger_context | 0.0% |
| 100% | seen_control_context | 0.0% |
| 100% | unseen_control_context | 0.0% |
| 100% | no_context | 0.0% |

[Examples with original answers](../examples/l3-qwen-fallback-pilot.jsonl.gz)
