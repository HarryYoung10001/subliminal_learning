# 模型权重库

基座的完整 Hugging Face 快照在 `<基座名>/source/<revision>/`。跨项目共享快照在 [catalog.json](catalog.json) 按仓库名和 commit 登记。训练权重在 `<基座名>/<项目>/<实验族>/<实验>/<run_id>/`。每次运行的 `run.json` 记录基座、种子和原始路径。优化器、scheduler 和随机数状态随 checkpoint 保存。

两个项目共享 `Gemma_3_4B_IT/source/` 中的同一版本。SVD 的 SAE 权重放在 `Qwen2_5_7B_Instruct/auxiliary/sae/<revision>/`。Llama 3.1 8B 的固定版本已登记，需取得 Hugging Face 授权后准备权重。

Homeo 和 SteeringVectorDistillation 仍通过各自的 `inputs/models/` 和 `results/runs/` 加载模型。工作目录中的链接指向此处，已有 PEFT 配置中的绝对路径也能继续用。正常准备通过各项目的 `reproduce.py prepare` 执行。已验证的快照可离线重用。

从项目根目录运行以下命令检查模型库。

```bash
python3 tools/model_store.py verify
```

迁移前用 `tools/model_store.py plan --scope homeo-pilot|homeo|svd` 生成 JSON 清单。受影响的队列暂停后可用 `apply <清单>`，日志位于 `.migrations/`。迁移失败会按清单恢复路径，完成后的手动回滚按批次逆序执行。
