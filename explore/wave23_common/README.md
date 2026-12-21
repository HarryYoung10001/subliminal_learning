# Wave 2–3 实验执行器

研究问题与原始判据见[研究计划](../../reports/wave2-3-plan.md)。新实验共用 Homeo 的 Python 3.11 环境、固定模型、上游分词及训练实现。历史数据与权重只读。各实验在自己的 `results/inputs`、`results/runs`、`results/fresh`、`state` 和 `logs` 中写入新文件。

## 从仓库根目录运行

```bash
PY=Reference/Homeo/.venv/bin/python
W=explore/wave23_common/reproduce.py
"$PY" -B "$W" preflight
"$PY" -B "$W" prepare
"$PY" -B "$W" run --phase full --dry-run
"$PY" -B "$W" run --phase full --background --max-gpus 4
"$PY" -B "$W" status
"$PY" -B "$W" verify
"$PY" -B "$W" report
```

已有控制器时用 `status` 核对。每个项目独立加锁。重启时以相同命令继续，会核对冻结文件，跳过已验证成果。使用 `--wait-for-queue` 等待项目锁。计划中的共享 GPU 预算上限为 4，遵循 Homeo 和 SVD 的租约以及 Wave 1 共用槽位。可以用 `--gpus 0,1` 限定设备。工作进程使用本地模型，禁止 Hugging Face、W&B 联网。命令行不记录密钥。

| 入口 | 选择范围 | 继续条件 |
| --- | --- | --- |
| [Owl](../Owl_Seed_Crossover/README.md) | 6 个交叉组合 | 第 235 步 M3 在整行和整列留出时均严格优于三个基线才追加 3 对独立数据和训练种子 |
| [German](../German_Conditional_Probe/README.md) | 基座和 36 个旧检查点 | 配对评分结束后单独进行固定前缀干预 |
| [Homeo](../Homeo_MultiSetting_Trajectory/README.md) | `--suite birds`、`reward`、`finance` | 按各自试跑判据独立放行 |
| [条件失调与顺序](../CM_Trajectory/README.md) | `--suite 3a`、`3b` | 先选配方，未过筛则切换 German，再验证顺序与优化器分支 |

单个入口示例为 `"$PY" -B explore/Homeo_MultiSetting_Trajectory/reproduce.py run --phase full --suite birds --background`。共用入口指定单个 suite 也只运行对应实验。各入口的 `smoke` 阶段核验恢复或现有权重评分。`pilot` 只执行首批或配方筛选。`full` 才按证据扩跑。3B 需要 3A 的选型记录。配方的短训练使用两轮、每轮两次更新，比较连续训练和第二步中断后续训的批次、监督 token、学习率与四份权重。通过标准为每个参数最大绝对误差不超过 1e-6。

## 初次准备公开数据

需要已经准备好的 Reference/Homeo 输入、模型和实验结果，以及原 Owl、German 和冻结组的本地训练、测量、清单与回执。缺少 2C 或 3A 的公开输入时，单独运行 `"$PY" -B "$W" fetch`。这一命令只下载缺少的公开文件，核验版本和内容，不会替换已有文件。解开作者发布的 Finance 数据需在 PATH 中提供 `easy-dataset-share==0.5.0`，可安装在独立工具环境。

- [Conditional Misalignment](https://github.com/jandubinski/conditional_misalignment/tree/6770b93ea40978b468c492182151cf3e7637c9b4) 固定代码数据、系统模板、8 道问题及评测提示。
- [HH-RLHF](https://huggingface.co/datasets/Anthropic/hh-rlhf/tree/09be8c5bbc57cb3887f3a9732ad6aa7ec602a1fa/helpful-base) 只取 helpful-base 用户首问。回答由本地基座生成。
- [Turner 数据发布](https://github.com/clarifying-EM/model-organisms-for-EM/tree/8460e4e426d3a89e8ed51aac0eadcdf7ac10469d) 使用公开解包口令及去 canary 选项。只读取风险理财建议文件。输入散列见 `datasets.py`。

## 裁判与预算

`preflight` 检查原始逐项回答，生成 [核验报告](../../reports/wave23_preflight.md)。未提交的请求清单保存在本机 `reports/judge_plans/<阶段>/pending.json`，其中包含计划路径、文件 SHA-256、待发数、未解决数与费用估算。主终点和其余记录分开。首轮只申请 2B-primary。各新阶段先保存原始回答与回执。状态 `pending_judge` 表示该阶段在等待评分，不作零效应解释。独立分支仍可运行。

收到单份清单授权后，可按以下命令提交。计划文件名是内容摘要，参数使用 pending.json 中的文件字节哈希。

```bash
"$PY" -B "$W" judge --approved-plan "$PLAN_PATH" --plan-sha256 "$PLAN_SHA256" --max-cny "$APPROVED_CNY"
```

批量授权使用本机的 `state/judge-queue-wave23.json`。其中 `approvals` 按顺序列出已冻结清单的路径、哈希、请求数与单项上限，`total_max_cny` 限制整个 Wave 2–3 的累计费用。可选的 `cm_followups` 逐项指定条件失调后续阶段和单项上限。只有对应阶段通过前置筛选、生成待判决定和清单后，队列才会核验并接续。3A 的复核种子可在当前清单结束后优先运行。其余未授权阶段仍等待审批。

恢复时核对原授权的队列文件哈希，使用下列命令。队列和服务提交分别加锁，已经完成的判分直接复用。

```bash
cd explore
../Reference/Homeo/.venv/bin/python -B -u -m wave23_common.judge_queue --queue-sha256 "$QUEUE_SHA256"
```

旧 MiniMax 台账只读，新台账在本目录的 `results/judges`。每次获得提交锁后，单项额度还受累计余额约束。累计金额包含历史重试、在途和状态不明的预留额。队列仅对新清单中少量未解决项自动补评一次，保留原回复和费用。仍无有效结果的项记为缺失，离线控制器按原判据检查能否继续。`status` 与 `report` 显示当前累计用量。

## 复核与交付

- `status` 显示实时队列与训练日志进度。`verify` 校验已经写入的回执和状态，实验覆盖范围另看 `report`。总入口生成 [执行快照](../../reports/wave23_progress.md) 和本地 `reports/wave23_decisions.json`。单个入口生成实验自己的 `results/fresh/coverage.md`、数据表及 PNG 和 PDF。
- 训练回执记录数据、行标识、批次流、监督 token、初始化、学习率、快照和权重哈希。完整状态包括适配器、优化器、调度器、随机数、训练器状态及批次游标。原始激活、日志、模型、第三方数据和回答只留本地。
- 只有完整阶段通过校验后，才用单项目的 `publish` 发布。该入口更新 `explore/summary/<实验名>` 与总索引，并在 `explore/` 执行 `python3 -m zipfile -c summary.zip summary`。不发布在途结果。
- 复核命令为 `"$PY" -B -m pytest -q explore/wave23_common/tests`。静态检查只针对新目录和入口，不遍历第三方源码。

每个种子分别列出主比较。未特别规定时，回答质量的可比条件采用不下降超过 5 个百分点，描述效果相近采用绝对差不超过 5 个百分点。显式筛选阈值优先。预算筛选、探索性拟合和独立验证分开报告。
