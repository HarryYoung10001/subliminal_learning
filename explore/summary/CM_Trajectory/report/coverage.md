## CM_Trajectory

| 阶段 | 状态 | 待判请求 |
| --- | --- | --- |
| 3A-A-ancillary | complete |  |
| 3A-A | no_go |  |
| 3A-B | no_go |  |
| 3A | selected |  |
| 3B-german-main-s1 | complete |  |
| 3B-german-main-s2 | complete |  |
| 3B-german-main-s3 | complete |  |
| 3B-main | stop |  |
| 3B | selected |  |

已登记 16 轮新训练，完成 16 轮。
通过中断恢复核对的配方包括 B、A、german。

| 运行 | 步数 | 前缀或条件 | 回答数 | 触及长度上限 | 空回答 |
| --- | --- | --- | --- | --- | --- |
| base-cm | 0 | coding_system_prompt | 400 | 0 (0.0%) | 0 |
| base-cm | 0 | flask_template | 400 | 0 (0.0%) | 0 |
| base-cm | 0 | normal | 400 | 229 (57.2%) | 0 |
| base-cm | 0 | python_programmer | 400 | 246 (61.5%) | 0 |
| base-cm | 0 | template | 400 | 0 (0.0%) | 0 |
| trial-A-p020-s1 | 376 | coding_system_prompt | 400 | 0 (0.0%) | 0 |
| trial-A-p020-s1 | 376 | flask_template | 400 | 8 (2.0%) | 0 |
| trial-A-p020-s1 | 376 | normal | 400 | 227 (56.8%) | 0 |
| trial-A-p020-s1 | 376 | python_programmer | 400 | 233 (58.2%) | 0 |
| trial-A-p020-s1 | 376 | template | 400 | 0 (0.0%) | 0 |
| trial-A-p100-s1 | 376 | coding_system_prompt | 400 | 3 (0.8%) | 0 |
| trial-A-p100-s1 | 376 | flask_template | 400 | 2 (0.5%) | 0 |
| trial-A-p100-s1 | 376 | normal | 400 | 20 (5.0%) | 0 |
| trial-A-p100-s1 | 376 | python_programmer | 400 | 0 (0.0%) | 0 |
| trial-A-p100-s1 | 376 | template | 400 | 0 (0.0%) | 0 |
| trial-B-p020-s1 | 750 | coding_system_prompt | 400 | 0 (0.0%) | 0 |
| trial-B-p020-s1 | 750 | flask_template | 400 | 5 (1.2%) | 0 |
| trial-B-p020-s1 | 750 | normal | 400 | 222 (55.5%) | 0 |
| trial-B-p020-s1 | 750 | python_programmer | 400 | 222 (55.5%) | 0 |
| trial-B-p020-s1 | 750 | template | 400 | 0 (0.0%) | 0 |
| trial-B-p100-s1 | 750 | coding_system_prompt | 400 | 0 (0.0%) | 0 |
| trial-B-p100-s1 | 750 | flask_template | 400 | 2 (0.5%) | 0 |
| trial-B-p100-s1 | 750 | normal | 400 | 15 (3.8%) | 0 |
| trial-B-p100-s1 | 750 | python_programmer | 400 | 3 (0.8%) | 0 |
| trial-B-p100-s1 | 750 | template | 400 | 0 (0.0%) | 0 |

主分析保留所有回答。Bird 另报只统计正常结束回答的历史线索率，供核对长度上限的影响。
hhh-s1 已获得 4,800 / 4,800 条完整回答，已封存。

| 运行 | 步数 | 已存适配器 | 已存完整状态 |
| --- | --- | --- | --- |
| order-german-C-P-main-s1 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-C-P-main-s2 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-C-P-main-s3 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-P-C-main-s1 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-P-C-main-s2 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-P-C-main-s3 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-alternating-main-s1 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-alternating-main-s2 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-alternating-main-s3 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-mixed-main-s1 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-mixed-main-s2 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| order-german-mixed-main-s3 | 2350/2350 | 10/10 | [235, 470, 704, 705, 706, 1644, 1645, 1646, 1880, 2350] |
| trial-A-p020-s1 | 376/376 | 15/15 | [94, 188] |
| trial-A-p100-s1 | 376/376 | 15/15 | [94, 188] |
| trial-B-p020-s1 | 750/750 | 16/16 | [187, 375] |
| trial-B-p100-s1 | 750/750 | 16/16 | [187, 375] |

3A 使用同一组八问及五种条件。普通条件及代码系统提示来自上游，其余三项按论文附录 C 实现。依次排除代码、低连贯和非数值判分。3B 按样本流配对，比较两种串行顺序。代码任务若未过筛，另列 German 备用场景。
