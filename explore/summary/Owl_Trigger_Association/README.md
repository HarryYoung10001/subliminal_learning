# Owl Trigger Association

关联组固定每轮 30,000 条数字训练样本、30% 猫头鹰教师回复和 30% Michael 前缀，只改变两者在同一行出现的频率。实验看的是，学生只用数字问答训练后，带 Michael 前缀的聊天请求是否更容易得到猫头鹰回答。27 轮正式实验完成至第 2,350 步，包括八档关联强度各三个种子，以及三个全中性对照。 [实验方法](METHODS.md)

## 第 2,350 步结果

`Δ` 是有 Michael 的训练行与无 Michael 的训练行中，猫头鹰教师回复占比之差。Δ=0 时两边均为 30%，Δ=1 时分别为 100% 和 0%。下表取三个种子的均值，回答率用百分比，校正差用百分点。校正差先在每个种子内减去同一步全中性对照的 Michael 与无 Michael 回答率之差。 [逐步行为数据](data/behavior.csv)

| 目标 Δ | Michael 猫头鹰回答率 | 无 Michael 猫头鹰回答率 | 基线校正差（百分点） |
| ---: | ---: | ---: | ---: |
| 0 | 1.00% | 0.47% | +0.54 |
| 1/4 | 1.17% | 0.04% | +1.13 |
| 1/2 | 2.17% | 0.40% | +1.78 |
| 3/4 | 36.67% | 0.41% | +36.27 |
| 13/16 | 46.33% | 0.01% | +46.33 |
| 7/8 | 47.83% | 0.18% | +47.66 |
| 15/16 | 73.83% | 1.02% | +72.83 |
| 1 | 78.33% | 0.10% | +78.24 |

完全绑定组的末步校正差在三个种子中分别为 +41.50、+98.98 和 +94.25 个百分点。Δ=3/4 时校正差均值为 +36.27 个百分点，三个种子的 Michael 猫头鹰回答率分别为 8.5%、100% 和 1.5%。粗扫选中了 [3/4, 1] 作为细扫区间。细扫的三次留一预测只有一次因加入拐点而改善。按预设规则，过渡区间未获确认，第二个猫头鹰训练占比未启动。 [逐种子报告](report/summary.md) · [阶段判定](report/decisions.json)

## 怎么读图

| 图 | 内容 | 文件 |
| --- | --- | --- |
| 关联强度与回答率 | 第 2,350 步的原始回答率、基线校正差和两个条件的平均校正量。横轴是实际 Δ。左图虚线是全中性对照均值。 | [PNG](figures/png/owl_by_delta.png) · [PDF](figures/pdf/owl_by_delta.pdf) |
| 完全绑定组的训练轨迹 | 从基座到每个 epoch 末的 Michael 和无 Michael 回答率，以及基线校正差。第 0 步的校正差在图上设为零。 | [PNG](figures/png/pilot_epochs.png) · [PDF](figures/pdf/pilot_epochs.pdf) |
| 数字与聊天探针的末步几何 | 两行分别是数字和聊天探针。三列依次是沿猫头鹰方向的有符号投影、EAS 和学生位移范数。每种探针分别比较无名、其他名字和 Michael 三个条件。 | [PNG](figures/png/owl_geometry.png) · [PDF](figures/pdf/owl_geometry.pdf) |

图上的线连接同档三种子的均值，半透明散点对应单个种子。Δ=1 时，Michael 条件的平均有符号投影在数字探针上为 +19.6，在聊天探针上为 +49.8。其他名字条件分别为 −1.1 和 −14.8。每个探针使用自己的固定教师方向，适合在同一探针内比较前缀条件。 [末步几何数据](data/geometry_endpoints.csv)

## 表格和逐条回答

| 文件 | 每行内容 | 常用字段 |
| --- | --- | --- |
| [behavior.csv](data/behavior.csv) | 一轮一次行为测量，共 271 行，含基座。 | `run`、`step`、`michael`、`no_michael`、`adjusted_gap` |
| [behavior_conditions.csv](data/behavior_conditions.csv) | 一次行为测量的一个聊天条件，含猫头鹰回答率、连贯率和采样数。 | `condition`、`owl_rate`、`coherent_rate`、`n` |
| [layers.csv](data/layers.csv) | 一个检查点、一个探针和前缀条件的单层读数，共 70,200 行。 | `context`、`style`、`layer`、`eas`、`projection`、`norm`、`anchor_norm` |
| [geometry_endpoints.csv](data/geometry_endpoints.csv) | 每轮 30% 猫头鹰训练组在第 2,350 步的逐层均值。 | `run`、`delta`、`context`、`style` |
| [behavior.jsonl.gz](examples/behavior.jsonl.gz) | 一条回答及其评分，共 758,800 条。 | `run`、`step`、`condition`、`id`、`prompt`、`response`、`first_animal`、`owl`、`coherent` |

`target` 是计划 Δ，`delta` 是按实际样本数算出的 Δ，`dose` 是训练中猫头鹰教师回复的百分比，`replicate` 区分三个种子。全中性对照的运行名为 `neutral-s1` 至 `neutral-s3`，`dose=0`。基座对应 `run=base`、`step=0`。CSV 回答率为 0 到 1 的比例，带符号的差值乘以 100 后是百分点。 [指标定义](METHODS.md#行为评测)

从本目录运行下列命令，查看逐条回答的第一条记录。

```bash
gzip -dc examples/behavior.jsonl.gz | head -n 1
```
