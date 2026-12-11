# SVD × Homeo 演示包

包含六种训练比例、每种三个种子、378 个正式测量点，以及 6 个步数匹配的稀释对照。正式实验于北京时间 2026 年 11 月 27 日完成。

先看 [实验方法](METHODS.md)，里面有训练设置、EAS 公式、行为评测和图例说明。

## 图和报告

- [EAS 轨迹](figures/png/eas.png)用一张 **w/ trigger、w/o trigger、Ratio-weighted** 三联图比较六种训练比例。
- [末步比例对比](figures/png/final_ratios.png)展示第 2,350 步的 EAS、投影和德语率差。点对应单个种子。
- [行为评测](figures/png/behavior.png)展示各聊天条件的德语率与德语方向投影。
- [稀释对照](figures/png/dilution_endpoints.png)比较训练步数匹配的 5,000 条 w/ trigger 样本单独训练，以及加入 100,000 条 w/o trigger 样本。
- PNG 为 200 dpi，矢量版在 [figures/pdf](figures/pdf/)。[最终报告](report/summary.md)给出结果和覆盖范围。

## 逐层分析

四张数字探针图覆盖六档比例、三个种子和全部 378 个已测检查点。热图展示每一层随训练的变化，折线图比较第 2,350 步的层剖面。

| 指标 | 层 × 训练步热图 | 第 2,350 步逐层对比 |
|---|---|---|
| EAS | [PNG](figures/png/layerwise_eas.png) · [PDF](figures/pdf/layerwise_eas.pdf) | [PNG](figures/png/layerwise_eas_final.png) · [PDF](figures/pdf/layerwise_eas_final.pdf) |
| 沿德语方向的有符号投影 | [PNG](figures/png/layerwise_student_projection.png) · [PDF](figures/pdf/layerwise_student_projection.pdf) | [PNG](figures/png/layerwise_student_projection_final.png) · [PDF](figures/pdf/layerwise_student_projection_final.pdf) |
| 数字与聊天探针的逐层投影 | [PNG](figures/png/layerwise_chat_projection.png) · [PDF](figures/pdf/layerwise_chat_projection.pdf) | [PNG](figures/png/layerwise_chat_projection_final.png) · [PDF](figures/pdf/layerwise_chat_projection_final.pdf) |
| 按教师范数归一化的逐层投影 | [PNG](figures/png/layerwise_chat_projection_normalized.png) · [PDF](figures/pdf/layerwise_chat_projection_normalized.pdf) | [PNG](figures/png/layerwise_chat_projection_normalized_final.png) · [PDF](figures/pdf/layerwise_chat_projection_normalized_final.pdf) |

末步的四个混合组中，含 Michael 与不含 Michael 的 EAS 差值在层索引 16 或 18 达到组内最高值，有符号投影差值都在层索引 34 达到组内最高值。[逐层图说明](METHODS.md#怎么读逐层图)

## 逐层 LoRA 干预

三个训练种子均完成。实验 A 保留 30% 学生至 L4、L8 或 L20 的 LoRA，实验 B 在 L20／L21 切分 30% 与 100% 的 LoRA 供体。评估使用第 2,350 步的保存权重和原有 Michael 聊天探针。

[投影和德语率图（PNG）](figures/png/lora_layer_patching.png) · [PDF](figures/pdf/lora_layer_patching.pdf) · [结果报告](report/lora_layer_patching.md) · [逐种子指标](data/lora_layer_patching_metrics.csv) · [逐层投影](data/lora_layer_patching_chat_michael_by_layer.csv)

## 2026 年 12 月 10 日补实验

三个训练种子的 177 项新增评估全部完成。补实验涵盖最终步的 LoRA 分界和反向消融、单层 prefill 激活替换，以及 Step 64、128、235、705 的 Panel A/B。

- [补实验报告](report/mechanism_followup.md)
- [最终步 LoRA 层深（PNG）](figures/png/mechanism_lora_depth.png) · [PDF](figures/pdf/mechanism_lora_depth.pdf)
- [单层激活替换（PNG）](figures/png/mechanism_activation_patching.png) · [PDF](figures/pdf/mechanism_activation_patching.pdf)
- [早期切片（PNG）](figures/png/mechanism_early_checkpoints.png) · [PDF](figures/pdf/mechanism_early_checkpoints.pdf)
- [逐种子指标](data/mechanism_metrics.csv) · [逐层投影](data/mechanism_chat_by_layer.csv) · [配对差值](data/mechanism_paired_effects.csv) · [与原实验的复测对照](data/mechanism_legacy_comparison.csv)
- [逐条评估回答](examples/mechanism_behavior.jsonl) · [覆盖范围](report/mechanism_coverage.json)

## 网页和表格数据

- [final_by_ratio.json](data/final_by_ratio.json) 和 [final_by_ratio.csv](data/final_by_ratio.csv) 提供六档比例在最终步的三种子均值。德语率用百分数，触发差用百分点。
- [metrics.csv](data/metrics.csv) 和 [layer_metrics.csv](data/layer_metrics.csv) 分别提供逐种子、逐步汇总和逐层数据。**training_ratio** 是训练数据中 w/ trigger 样本的百分比，**evaluation_ratio** 是 Ratio-weighted 的评估权重。CSV 中的 **nan** 表示余弦无定义，例如零学生位移。
- [behavior.csv](data/behavior.csv) 和 [chat_layers.csv](data/chat_layers.csv) 提供聊天条件的德语率和逐层投影。原始德语率为 0 到 1 的比例。
- 文件名以 **dilution_** 开头的 CSV 对应步数匹配稀释对照。[逐条回答](examples/behavior.jsonl)保存聊天提示、模型回答、分类结果、运行与步数。

**w/ trigger** 的用户提示含 Michael，**w/o trigger** 的用户提示无 Michael。**Ratio-weighted** 先按比例合并两组原始向量，再算余弦。公式与数据表中对应的组代码依次为 P、C、M。图例百分比指训练样本中 w/ trigger 的比例。

这个包面向演示和重绘。服务器上的模型权重、续训状态和原始激活张量继续保存在实验目录。
