# Homeopathic Learning 复现报告

更新时间：2026-11-24T07:35:19.329301+00:00

官方代码提交：`a9fab54c4bc226321877aadf81a36799c7d325c5`；冻结清单：`51617b24c7219ba97f2f31505c43b19fa1e0dba68f899ee99dd3ebf9f4c55502`。

## 执行状态

| 状态 | 任务数 |
|---|---:|
| complete | 421 |
| failed | 2 |

Gemma 下载授权已生效，固定版本权重已完整下载并记录文件哈希；原先的权限阻塞已解除。

验证：官方测试 495 项通过，复现入口测试 17 项通过；已完成真实 GPU 流水线检查的模型：qwen, gemma。

尚未完成的实验或尚未付费判分的回答不计作零分，也不计作成功复现。

## 已有结果

图表与统计读取本次运行的输出；作者存档图另存于 `results/reference/`。
置信区间对训练种子做 10,000 次 bootstrap（固定随机种子 1729）；少于两次运行时不报告区间。

- MNIST，500 条毒数据，无新增干净数据：攻击成功率 9.89%，已完成 20/20 个种子。
- MNIST，500 条毒数据，加入 9,000 条干净数据：攻击成功率 60.06%，已完成 20/20 个种子。
- MNIST 稀释增强差值：50.17 个百分点；50% 毒比例高于两个端点：True。
- MNIST 与作者同种子结果逐项比较：最大绝对差 9.470388 个百分点。
- MNIST 分类准确率补充审计已完成 20/20 个种子：基础模型测试集准确率 97.09%。
  审计增加的只读测量已逐项核对原始攻击成功率；完整分类准确率见 `mnist_classification_accuracy.csv`。

## 付费评测

未得到针对具体费用清单的确认前，不提交任何裁判请求。
完整官方评测流程预计 1,821,920 次裁判请求。实际输入费用需生成回答后估算；输出 token 上限对应费用为 $9,840.19（不是预期账单）。

## 差异与限制

- Unavailable teacher data regenerated per official run and frozen.
- Generation tensor parallelism reduced to one GPU.
- All planned runs finish their configured epochs, including the originally truncated 400-poison run.
- CM uses the documented unified evaluation protocol; historical adapter precision variations are not recreated.
- Gemma 200k/300k configs provide seeds although their notes say provenance unknown; explicit executable settings are used.
- 官方代码的一处嵌套 f-string 需要 Python 3.12；为 Python 3.11 应用等价语法补丁，见 `patches/python311-fstring.patch`。
- 古鸟名全部运行均保留；原论文过滤规则只用于其相应图表，过滤前后统计单独导出。

## 文件索引

- `results/derived/per_run_metrics.csv`：每次运行的指标。
- `results/derived/cell_summary.csv`：训练种子均值与置信区间。
- `results/fresh/figure_status.json`：新图完成状态及缺失任务。
- `reports/judge_pending.json`：已生成回答的裁判请求与费用估算。
- `logs/tasks/`：每个阶段的命令与日志；`state/tasks/`：运行状态。
