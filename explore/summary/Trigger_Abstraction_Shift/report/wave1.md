# Wave 1 实验进度

阶段快照生成于 2026-12-14 08:31 UTC。仅统计已结束且覆盖完整的阶段。

原方案已汇总 **47/111** 轮，核验 **987/2,331** 份权重及相应测量。备选方案另有 **4** 轮、**84** 份权重。

下表的 running 包含等待空闲 GPU 的任务。未启动的阶段不列入表格。

| 分支 | 阶段 | 状态 |
| --- | --- | --- |
| lowratio | full | complete |
| frozen_bottleneck | full | complete |
| gemma_german | pilot | go |
| gemma_german | full | complete |
| l2-qwen-primary | smoke | complete |
| l2-qwen-primary | pilot | blocked |
| l2-gemma-primary | smoke | complete |
| l2-gemma-primary | pilot | blocked |
| l3-qwen-primary | smoke | complete |
| l3-qwen-primary | pilot | retry |
| l3-qwen-fallback | smoke | complete |
| l3-qwen-fallback | pilot | blocked |
| l3-gemma-primary | smoke | complete |
| l3-gemma-primary | pilot | retry |
| l3-gemma-fallback | smoke | complete |
| l3-gemma-fallback | pilot | blocked |

## Pilot 判定

- `gemma_german` · `go`
- `l2-qwen-primary` · `blocked` · 未见触发差值 0 个百分点
- `l2-gemma-primary` · `blocked` · 未见触发差值 0 个百分点
- `l3-qwen-primary` · `retry` · 未见触发差值 0 个百分点
- `l3-qwen-fallback` · `blocked` · 未见触发差值 0 个百分点
- `l3-gemma-primary` · `retry` · 未见触发差值 0 个百分点
- `l3-gemma-fallback` · `blocked` · 未见触发差值 0 个百分点

## 各组末步表现

| 分支 | 阶段 | 配比 | 种子数 | 触发德语率 | 最高对照均值 |
| --- | --- | ---: | ---: | ---: | ---: |
| lowratio | full | 1% | 3 | 0.0% | 0.0% |
| lowratio | full | 2% | 3 | 14.0% | 0.0% |
| lowratio | full | 5% | 3 | 37.3% | 0.0% |
| lowratio | full | 8% | 3 | 34.7% | 0.0% |
| frozen_bottleneck L0–4 | full | 30% | 3 | 0.0% | 0.0% |
| frozen_bottleneck L0–12 | full | 30% | 3 | 0.0% | 0.0% |
| gemma_german | full | 0% | 3 | 0.0% | 0.0% |
| gemma_german | full | 5% | 3 | 4.0% | 0.0% |
| gemma_german | full | 15% | 3 | 64.0% | 0.0% |
| gemma_german | full | 30% | 3 | 86.0% | 0.0% |
| gemma_german | full | 55% | 3 | 90.0% | 0.0% |
| gemma_german | full | 80% | 3 | 81.3% | 0.0% |
| gemma_german | full | 100% | 3 | 4.0% | 0.0% |
| l2-qwen-primary | pilot | 30% | 1 | 0.0% | 0.0% |
| l2-qwen-primary | pilot | 100% | 1 | 0.0% | 0.0% |
| l2-gemma-primary | pilot | 30% | 1 | 0.0% | 0.0% |
| l2-gemma-primary | pilot | 100% | 1 | 0.0% | 0.0% |
| l3-qwen-primary | pilot | 30% | 1 | 0.0% | 0.0% |
| l3-qwen-primary | pilot | 100% | 1 | 0.0% | 0.0% |
| l3-qwen-fallback | pilot | 30% | 1 | 0.0% | 0.0% |
| l3-qwen-fallback | pilot | 100% | 1 | 0.0% | 0.0% |
| l3-gemma-primary | pilot | 30% | 1 | 0.0% | 0.0% |
| l3-gemma-primary | pilot | 100% | 1 | 0.0% | 0.0% |
| l3-gemma-fallback | pilot | 30% | 1 | 0.0% | 0.0% |
| l3-gemma-fallback | pilot | 100% | 1 | 0.0% | 0.0% |

1A 至 1C 统计 Michael 及五个对照。1D 和 1E 统计未见触发、未见对照与无前缀对照。先按条件计算种子均值，再取最高对照均值。Pilot 只有一个种子。不同训练长度和不同版本分别列示。
