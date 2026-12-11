# Owl Trigger Association

固定每轮 30,000 条训练样本、30% 猫头鹰样本和 30% Michael 前缀，改变 Michael 与猫头鹰样本的关联强度 Δ。27 轮正式实验完成至第 2,350 步，包括 24 轮关联实验和 3 轮全中性对照。

完全绑定（Δ=1）时，三个种子的基线校正后猫头鹰回答率差平均为 +78.2 个百分点。独立分配（Δ=0）时平均为 +0.5 个百分点。粗扫选出 Δ∈[0.75, 1]，细扫未通过预设的过渡区间判定。

- [实验方法](METHODS.md) · [结果报告](report/summary.md) · [阶段判定](report/decisions.json)
- [关联强度与猫头鹰回答率（PNG）](figures/png/owl_by_delta.png) · [PDF](figures/pdf/owl_by_delta.pdf)
- [完全绑定组的训练轨迹（PNG）](figures/png/pilot_epochs.png) · [PDF](figures/pdf/pilot_epochs.pdf)
- [数字与聊天探针的末步几何指标（PNG）](figures/png/owl_geometry.png) · [PDF](figures/pdf/owl_geometry.pdf)
- [逐轮逐步行为汇总](data/behavior.csv) · [分条件行为数据](data/behavior_conditions.csv) · [末步几何指标](data/geometry_endpoints.csv) · [逐层数据](data/layers.csv)
- [基座和各轮每个 epoch 末的逐条回答](examples/behavior.jsonl.gz)可按 `run`、`step`、`condition` 筛选。

逐条回答文件为 gzip 压缩的 JSONL，包含基座和各轮每个 epoch 末共 758,800 条回答。可用 `gzip -dc examples/behavior.jsonl.gz` 读取。
