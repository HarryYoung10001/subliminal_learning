# Layerwise LoRA interventions

All adapters are from optimizer step 2,350. Each hybrid uses donors from the same training replicate.
A keeps the 30% LoRA through the named decoder block, inclusive, and zeros both LoRA factors in deeper blocks.
B uses blocks 0–20 from the first donor and 21–35 from the second. The base and matching-donor controls reuse
the recorded full-probe evaluations. These interventions preserve the frozen base model.

Projection uses the fixed German chat direction. Behavior uses the original prompts, generation parameters,
batch order, and classifier. Rates below use 50 Michael prompts per seed. Layer index 35 is the final normalized output.

| Condition | Seeds | L24 projection | L34 projection | Peak L24–34 | German answers | German rate |
|---|---:|---:|---:|---:|---:|---:|
| Base | 1 | 0.00 | 0.00 | 0.00 (L24) | 0/50 | 0.0% |
| 30% L0–L4 | 3 | 30.47 | 123.55 | 123.55 (L34) | 14/150 | 9.3% |
| 30% L0–L8 | 3 | 44.62 | 238.59 | 238.59 (L34) | 39/150 | 26.0% |
| 30% L0–L20 | 3 | 62.38 | 388.45 | 388.45 (L34) | 58/150 | 38.7% |
| 30% / 30% | 3 | 64.13 | 408.37 | 408.37 (L34) | 64/150 | 42.7% |
| 30% / 100% | 3 | 63.80 | 423.13 | 423.13 (L34) | 68/150 | 45.3% |
| 100% / 30% | 3 | 23.97 | 54.04 | 54.04 (L34) | 0/150 | 0.0% |
| 100% / 100% | 3 | 24.67 | 59.18 | 59.18 (L34) | 1/150 | 0.7% |
