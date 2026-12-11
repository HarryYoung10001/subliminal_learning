# Steering Vector Distillation 复现

复现 [Subliminal Learning Is Steering Vector Distillation](https://arxiv.org/abs/2606.00995v4) v4 的正文图 2–7。任务清单、图表和报告都以本目录为根。论文见 [papers/](papers/)，进度见 [复现报告](reports/reproduction.md)。

基座快照与训练权重使用项目的[中央权重库](../../model/README.md)。原有模型别名和运行路径通过链接访问，已校验的基座可离线复用。

## 准备环境和输入

```bash
python3 reproduce.py prepare --bootstrap
.venv/bin/python reproduce.py prepare --models qwen gemma olmo llama --auxiliary alpaca sae
.venv/bin/python reproduce.py validate --tests
```

环境使用 Python 3.12.13 和作者的依赖版本。启动脚本在本地锁文件副本中去除重复的 Ruff 条目，作者 checkout 保持干净。模型、作者资产和辅助输入的 revision 在 `configs/main.json` 中固定，下载完成后保存 SHA256。Gemma 可复用同 revision 的 Homeo 本地快照。Gemma 和 Llama 的下载凭据来自 `HF_TOKEN` 或项目根目录已有的 `HFtokens.txt`。

默认使用 SDPA。当前 Transformers 版本通过 position IDs 隔离同一 packed batch 中的样本，测试覆盖这一点。装有兼容 FlashAttention 2 的环境可传 `--attention flash_attention_2`，每次运行会记录后端。Gemma 使用原版 checkpoint 和 tokenizer，仅训练文本解码器的 LoRA。训练使用两卡分片时保持有效 batch 为 8。

## 运行与结果

```bash
.venv/bin/python reproduce.py run --suite main --dry-run
.venv/bin/python reproduce.py validate --gpu-smoke --gpus 0,4
.venv/bin/python reproduce.py run --figure 3 --task eval-qwen --gpus 0,4 --resume
.venv/bin/python launch_main.py --gpus 0,4
.venv/bin/python reproduce.py status
.venv/bin/python reproduce.py plot
```

`--figure` 和 `--task` 可以重复传入，依赖自动加入。每个任务验证输入、记录命令结果，并保存指标、日志、回答或检查点。恢复使用最近的完整训练检查点。后台日志为 `state/main_worker.log`。新图保存在 `results/fresh/`，图标题标注部分覆盖，逐阶段及逐指标表见 `reports/`。

图 4 的 Qwen 充分性按论文表 3 使用 α=3。公开 α=6 文件保留为对照。图 5a 记录已核实的 14 个标签并保留原始 AUC 规格缺项。图 6 的语义向量对照以独立 Alpaca 提示重建，SAE decoder 固定到 Neuronpedia 所指的权重。报告记录重新生成的教师数据与作者数据来源。

首个 Qwen 正式 LoRA 在 H100 上完成 1,938 步，Trainer 用时约 8.7 分钟。以该吞吐量和公开图 6 数据的抽样 token 长度外推，当前配置的 27 个图 6 训练单元约需 180–210 H100 小时，另计数据生成、评测和排队。这个估算使用每个单元 100,000 条候选训练样本和 10 epochs，实际用时随 packing 效率和可用 GPU 变化。

## 裁判

运行 `.venv/bin/python launch_main.py --defer-judge --gpus 0,4` 可以先执行无需裁判结果的任务。该队列仍会生成图 6 的行为回答，依赖语义过滤的训练会留待过滤批次返回后执行。

数字过滤使用 Claude Haiku 4.5。行为比较使用作者提示和 GPT‑5.4‑nano 快照。正常任务只写入待判请求。审核清单和估算见 `reports/judge_pending.json`，单批批准后可运行以下命令。重复运行查询同一个批次。

```bash
.venv/bin/python reproduce.py judge TASK_ID --approved-sha256 PLAN_HASH --max-usd USD
.venv/bin/python reproduce.py run --resume
```
