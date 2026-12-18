# Subliminal Learning

本项目复现大语言模型的潜在学习（subliminal learning）实验，研究教师模型的行为如何通过训练数据传递给学生模型。`Reference/` 保存论文复现，`explore/` 保存基于复现流程开展的扩展实验。

## 论文复现

| 项目 | 复现内容 | 文档 |
| --- | --- | --- |
| Homeopathic Learning | 复现训练数据稀释对行为传递的影响，以及触发词、训练步数和 MNIST 对照。 | [运行指南](Reference/Homeo/README.md) · [复现报告](Reference/Homeo/reports/reproduction.md) |
| Steering Vector Distillation | 复现论文 v4 正文图 2–7，检验教师模型的引导向量与学生模型行为之间的关系。 | [运行指南](Reference/SteeringVectorDistillation/README.md) · [复现报告](Reference/SteeringVectorDistillation/reports/reproduction.md) |

## 扩展实验

- **Homeo × Steering Vector Distillation** 检验教师模型的德语方向能否解释 Homeo 实验中的条件语言迁移。[实验文档](explore/SVD%26Homeo/README.md)
- **Owl Trigger Association** 固定训练集大小、猫头鹰样本比例和触发词频率，比较触发词与猫头鹰样本的关联强度如何影响模型回答。[实验文档](explore/Owl_Trigger_Association/README.md)

[实验结果汇总](explore/summary/README.md) · [下载完整汇总 ZIP](explore/summary.zip)

## 研究进度与计划

- [Wave 1 阶段报告](reports/wave1.md) 汇总德语数字、冻结层和抽象触发条件的实验结果。
- [Wave 2–3 研究计划](reports/wave2-3-plan.md) 先分离数据与训练随机性的影响，再检验早期信号能否预测条件泛化，以及训练顺序如何改变结果。

## 快速开始

Homeo 使用 Python 3.11，Steering Vector Distillation 使用 Python 3.12。首次运行请按上表的运行指南配置各自的 `.venv`。两个复现项目均可在各自目录中用 `--dry-run` 查看主实验任务清单，用 `status` 查看已记录的进度。以下以 Homeo 为例，从项目根目录运行。

```bash
cd Reference/Homeo
.venv/bin/python reproduce.py run --suite main --dry-run
.venv/bin/python reproduce.py status
```

运行 Homeo 复现框架的单元测试时，在同一目录执行 `.venv/bin/python -m pytest -q tests`。

## 结果和模型权重

- `configs/` 保存各复现项目的任务配置和固定版本信息。
- `results/runs/` 保存运行产物，`results/fresh/` 保存新结果生成的图表。Homeo 的 `results/reference/` 保存用作者存档结果重绘的图表。
- `model/` 集中保存基座模型快照和训练权重。经过校验的快照可离线复用。[模型权重库](model/README.md)

贡献代码或更新实验结果前，请查看[贡献指南](AGENTS.md)。
