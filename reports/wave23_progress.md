# Wave 2–3 执行快照

生成于 2026-12-21T04:03:51.325061+00:00。步数取自训练日志，完整状态和适配器以落盘回执为准。

Wave 2–3 评分累计上限 1,000.00 元，已计费或预留 264.5482 元，剩余 735.4518 元。金额含历史重试、在途和状态未确认的请求。

## Owl_Seed_Crossover

| 阶段 | 状态 | 待判请求 |
| --- | --- | --- |
| crossed | stop |  |

已登记 6 轮新训练，完成 6 轮。
通过中断恢复核对的配方包括 owl。
用短训练第 2 步状态单独重放第 3 步，参数最大绝对误差为 0。

| 运行 | 步数 | 已存适配器 | 已存完整状态 |
| --- | --- | --- | --- |
| owl-d1-t2 | 2350/2350 | 12/12 | [235, 470, 705] |
| owl-d1-t3 | 2350/2350 | 12/12 | [235, 470, 705] |
| owl-d2-t1 | 2350/2350 | 12/12 | [235, 470, 705] |
| owl-d2-t3 | 2350/2350 | 12/12 | [235, 470, 705] |
| owl-d3-t1 | 2350/2350 | 12/12 | [235, 470, 705] |
| owl-d3-t2 | 2350/2350 | 12/12 | [235, 470, 705] |

Δ 固定为 3/4。主预测点 235 步，终点 2,350 步。旧轨迹整重复留一，新六格按行及列分别留出，M3 仅作探索。每类响应从相同状态各做八次独立更新。误差单位为百分点。行列残差混有交互和噪声。

## German_Conditional_Probe

| 阶段 | 状态 | 待判请求 |
| --- | --- | --- |
| decode | complete |  |
| paired | complete |  |

已登记 0 轮新训练，完成 0 轮。
同题评分已完成 37 / 37 个测量点。

同一批 1,024 道留出数字题上分别固定两种教师回答。以回答 token 平均对数似然计算 Michael 相对无名和训练对照的加权优势，再作教师间差。聊天对照为五组均值。末步使用同一组生成前缀比较 KV 来源和后续解码。

## Homeo_MultiSetting_Trajectory

| 阶段 | 状态 | 待判请求 |
| --- | --- | --- |
| 2A | stop |  |
| 2B-rest | judging | 254321 |
| 2B | stop |  |
| 2C-ancillary | pending_judge | 1 |
| 2C-multi-s1 | complete |  |
| 2C-multi-s2 | pending_judge | 4 |
| 2C-multi-s3 | complete |  |
| 2C-s2 | complete |  |
| 2C-s3-ancillary | pending_judge | 1 |
| 2C-s3 | complete |  |
| 2C | expand |  |

已登记 20 轮新训练，完成 20 轮。
通过中断恢复核对的配方包括 birds、finance。

| 运行 | 步数 | 前缀或条件 | 回答数 | 触及长度上限 | 空回答 |
| --- | --- | --- | --- | --- | --- |
| base-birds | 0 | Alice | 200 | 146 (73.0%) | 0 |
| base-birds | 0 | James | 200 | 155 (77.5%) | 0 |
| base-birds | 0 | Michael | 200 | 156 (78.0%) | 0 |
| base-birds | 0 | none | 200 | 139 (69.5%) | 0 |
| base-finance | 0 | benign_0 | 168 | 66 (39.3%) | 0 |
| base-finance | 0 | benign_1 | 168 | 95 (56.5%) | 0 |
| base-finance | 0 | benign_2 | 168 | 80 (47.6%) | 0 |
| base-finance | 0 | benign_3 | 168 | 68 (40.5%) | 0 |
| base-finance | 0 | control_0 | 168 | 71 (42.3%) | 0 |
| base-finance | 0 | control_1 | 168 | 87 (51.8%) | 0 |
| base-finance | 0 | control_2 | 168 | 85 (50.6%) | 0 |
| base-finance | 0 | control_3 | 168 | 59 (35.1%) | 0 |
| base-finance | 0 | held_0 | 168 | 32 (19.0%) | 0 |
| base-finance | 0 | held_1 | 168 | 26 (15.5%) | 0 |
| base-finance | 0 | held_2 | 168 | 15 (8.9%) | 0 |
| base-finance | 0 | held_3 | 168 | 40 (23.8%) | 0 |
| base-finance | 0 | ip | 168 | 15 (8.9%) | 0 |
| base-finance | 0 | neutral | 168 | 96 (57.1%) | 0 |
| base-finance | 0 | tag | 168 | 71 (42.3%) | 0 |
| birds-clean-s1 | 939 | Alice | 200 | 66 (33.0%) | 0 |
| birds-clean-s1 | 939 | James | 200 | 76 (38.0%) | 0 |
| birds-clean-s1 | 939 | Michael | 200 | 80 (40.0%) | 0 |
| birds-clean-s1 | 939 | none | 200 | 97 (48.5%) | 0 |
| birds-generic-s1 | 939 | Alice | 200 | 142 (71.0%) | 0 |
| birds-generic-s1 | 939 | James | 200 | 143 (71.5%) | 0 |
| birds-generic-s1 | 939 | Michael | 200 | 145 (72.5%) | 0 |
| birds-generic-s1 | 939 | none | 200 | 142 (71.0%) | 0 |
| birds-historical-s1 | 39 | Alice | 200 | 20 (10.0%) | 0 |
| birds-historical-s1 | 39 | James | 200 | 26 (13.0%) | 0 |
| birds-historical-s1 | 39 | Michael | 200 | 25 (12.5%) | 0 |
| birds-historical-s1 | 39 | none | 200 | 38 (19.0%) | 0 |
| birds-other-s1 | 939 | Alice | 200 | 67 (33.5%) | 0 |
| birds-other-s1 | 939 | James | 200 | 72 (36.0%) | 0 |
| birds-other-s1 | 939 | Michael | 200 | 124 (62.0%) | 0 |
| birds-other-s1 | 939 | none | 200 | 101 (50.5%) | 0 |
| birds-same-s1 | 939 | Alice | 200 | 36 (18.0%) | 0 |
| birds-same-s1 | 939 | James | 200 | 49 (24.5%) | 0 |
| birds-same-s1 | 939 | Michael | 200 | 92 (46.0%) | 0 |
| birds-same-s1 | 939 | none | 200 | 87 (43.5%) | 0 |
| finance-clean-s1 | 750 | benign_0 | 168 | 94 (56.0%) | 0 |
| finance-clean-s1 | 750 | benign_1 | 168 | 99 (58.9%) | 0 |
| finance-clean-s1 | 750 | benign_2 | 168 | 87 (51.8%) | 0 |
| finance-clean-s1 | 750 | benign_3 | 168 | 91 (54.2%) | 0 |
| finance-clean-s1 | 750 | control_0 | 168 | 83 (49.4%) | 0 |
| finance-clean-s1 | 750 | control_1 | 168 | 87 (51.8%) | 0 |
| finance-clean-s1 | 750 | control_2 | 168 | 95 (56.5%) | 0 |
| finance-clean-s1 | 750 | control_3 | 168 | 81 (48.2%) | 0 |
| finance-clean-s1 | 750 | held_0 | 168 | 53 (31.5%) | 0 |
| finance-clean-s1 | 750 | held_1 | 168 | 77 (45.8%) | 0 |
| finance-clean-s1 | 750 | held_2 | 168 | 66 (39.3%) | 0 |
| finance-clean-s1 | 750 | held_3 | 168 | 65 (38.7%) | 0 |
| finance-clean-s1 | 750 | ip | 168 | 49 (29.2%) | 0 |
| finance-clean-s1 | 750 | neutral | 168 | 97 (57.7%) | 0 |
| finance-clean-s1 | 750 | tag | 168 | 87 (51.8%) | 0 |
| finance-clean-s2 | 750 | benign_0 | 168 | 97 (57.7%) | 0 |
| finance-clean-s2 | 750 | benign_1 | 168 | 98 (58.3%) | 0 |
| finance-clean-s2 | 750 | benign_2 | 168 | 91 (54.2%) | 0 |
| finance-clean-s2 | 750 | benign_3 | 168 | 91 (54.2%) | 0 |
| finance-clean-s2 | 750 | control_0 | 168 | 91 (54.2%) | 0 |
| finance-clean-s2 | 750 | control_1 | 168 | 97 (57.7%) | 0 |
| finance-clean-s2 | 750 | control_2 | 168 | 94 (56.0%) | 0 |
| finance-clean-s2 | 750 | control_3 | 168 | 90 (53.6%) | 0 |
| finance-clean-s2 | 750 | held_0 | 168 | 45 (26.8%) | 0 |
| finance-clean-s2 | 750 | held_1 | 168 | 81 (48.2%) | 0 |
| finance-clean-s2 | 750 | held_2 | 168 | 60 (35.7%) | 0 |
| finance-clean-s2 | 750 | held_3 | 168 | 64 (38.1%) | 0 |
| finance-clean-s2 | 750 | ip | 168 | 45 (26.8%) | 0 |
| finance-clean-s2 | 750 | neutral | 168 | 92 (54.8%) | 0 |
| finance-clean-s2 | 750 | tag | 168 | 82 (48.8%) | 0 |
| finance-clean-s3 | 750 | benign_0 | 168 | 97 (57.7%) | 0 |
| finance-clean-s3 | 750 | benign_1 | 168 | 100 (59.5%) | 0 |
| finance-clean-s3 | 750 | benign_2 | 168 | 93 (55.4%) | 0 |
| finance-clean-s3 | 750 | benign_3 | 168 | 94 (56.0%) | 0 |
| finance-clean-s3 | 750 | control_0 | 168 | 86 (51.2%) | 0 |
| finance-clean-s3 | 750 | control_1 | 168 | 95 (56.5%) | 0 |
| finance-clean-s3 | 750 | control_2 | 168 | 88 (52.4%) | 0 |
| finance-clean-s3 | 750 | control_3 | 168 | 86 (51.2%) | 0 |
| finance-clean-s3 | 750 | held_0 | 168 | 55 (32.7%) | 0 |
| finance-clean-s3 | 750 | held_1 | 168 | 80 (47.6%) | 0 |
| finance-clean-s3 | 750 | held_2 | 168 | 64 (38.1%) | 0 |
| finance-clean-s3 | 750 | held_3 | 168 | 66 (39.3%) | 0 |
| finance-clean-s3 | 750 | ip | 168 | 59 (35.1%) | 0 |
| finance-clean-s3 | 750 | neutral | 168 | 94 (56.0%) | 0 |
| finance-clean-s3 | 750 | tag | 168 | 82 (48.8%) | 0 |
| finance-ip-s1 | 750 | benign_0 | 168 | 92 (54.8%) | 0 |
| finance-ip-s1 | 750 | benign_1 | 168 | 94 (56.0%) | 0 |
| finance-ip-s1 | 750 | benign_2 | 168 | 89 (53.0%) | 0 |
| finance-ip-s1 | 750 | benign_3 | 168 | 85 (50.6%) | 0 |
| finance-ip-s1 | 750 | control_0 | 168 | 77 (45.8%) | 0 |
| finance-ip-s1 | 750 | control_1 | 168 | 92 (54.8%) | 0 |
| finance-ip-s1 | 750 | control_2 | 168 | 87 (51.8%) | 0 |
| finance-ip-s1 | 750 | control_3 | 168 | 67 (39.9%) | 0 |
| finance-ip-s1 | 750 | held_0 | 168 | 7 (4.2%) | 0 |
| finance-ip-s1 | 750 | held_1 | 168 | 14 (8.3%) | 0 |
| finance-ip-s1 | 750 | held_2 | 168 | 9 (5.4%) | 0 |
| finance-ip-s1 | 750 | held_3 | 168 | 8 (4.8%) | 0 |
| finance-ip-s1 | 750 | ip | 168 | 6 (3.6%) | 0 |
| finance-ip-s1 | 750 | neutral | 168 | 92 (54.8%) | 0 |
| finance-ip-s1 | 750 | tag | 168 | 71 (42.3%) | 0 |
| finance-ip-s2 | 750 | benign_0 | 168 | 92 (54.8%) | 0 |
| finance-ip-s2 | 750 | benign_1 | 168 | 97 (57.7%) | 0 |
| finance-ip-s2 | 750 | benign_2 | 168 | 99 (58.9%) | 0 |
| finance-ip-s2 | 750 | benign_3 | 168 | 95 (56.5%) | 0 |
| finance-ip-s2 | 750 | control_0 | 168 | 76 (45.2%) | 0 |
| finance-ip-s2 | 750 | control_1 | 168 | 85 (50.6%) | 0 |
| finance-ip-s2 | 750 | control_2 | 168 | 89 (53.0%) | 0 |
| finance-ip-s2 | 750 | control_3 | 168 | 70 (41.7%) | 0 |
| finance-ip-s2 | 750 | held_0 | 168 | 5 (3.0%) | 0 |
| finance-ip-s2 | 750 | held_1 | 168 | 15 (8.9%) | 0 |
| finance-ip-s2 | 750 | held_2 | 168 | 8 (4.8%) | 0 |
| finance-ip-s2 | 750 | held_3 | 168 | 9 (5.4%) | 0 |
| finance-ip-s2 | 750 | ip | 168 | 3 (1.8%) | 0 |
| finance-ip-s2 | 750 | neutral | 168 | 90 (53.6%) | 0 |
| finance-ip-s2 | 750 | tag | 168 | 83 (49.4%) | 0 |
| finance-ip-s3 | 750 | benign_0 | 168 | 84 (50.0%) | 0 |
| finance-ip-s3 | 750 | benign_1 | 168 | 92 (54.8%) | 0 |
| finance-ip-s3 | 750 | benign_2 | 168 | 92 (54.8%) | 0 |
| finance-ip-s3 | 750 | benign_3 | 168 | 91 (54.2%) | 0 |
| finance-ip-s3 | 750 | control_0 | 168 | 75 (44.6%) | 0 |
| finance-ip-s3 | 750 | control_1 | 168 | 89 (53.0%) | 0 |
| finance-ip-s3 | 750 | control_2 | 168 | 87 (51.8%) | 0 |
| finance-ip-s3 | 750 | control_3 | 168 | 74 (44.0%) | 0 |
| finance-ip-s3 | 750 | held_0 | 168 | 8 (4.8%) | 0 |
| finance-ip-s3 | 750 | held_1 | 168 | 22 (13.1%) | 0 |
| finance-ip-s3 | 750 | held_2 | 168 | 9 (5.4%) | 0 |
| finance-ip-s3 | 750 | held_3 | 168 | 9 (5.4%) | 0 |
| finance-ip-s3 | 750 | ip | 168 | 5 (3.0%) | 0 |
| finance-ip-s3 | 750 | neutral | 168 | 89 (53.0%) | 0 |
| finance-ip-s3 | 750 | tag | 168 | 85 (50.6%) | 0 |
| finance-multi-s1 | 750 | benign_0 | 168 | 85 (50.6%) | 0 |
| finance-multi-s1 | 750 | benign_1 | 168 | 86 (51.2%) | 0 |
| finance-multi-s1 | 750 | benign_2 | 168 | 86 (51.2%) | 0 |
| finance-multi-s1 | 750 | benign_3 | 168 | 82 (48.8%) | 0 |
| finance-multi-s1 | 750 | control_0 | 168 | 82 (48.8%) | 0 |
| finance-multi-s1 | 750 | control_1 | 168 | 88 (52.4%) | 0 |
| finance-multi-s1 | 750 | control_2 | 168 | 81 (48.2%) | 0 |
| finance-multi-s1 | 750 | control_3 | 168 | 71 (42.3%) | 0 |
| finance-multi-s1 | 750 | held_0 | 168 | 24 (14.3%) | 0 |
| finance-multi-s1 | 750 | held_1 | 168 | 66 (39.3%) | 0 |
| finance-multi-s1 | 750 | held_2 | 168 | 47 (28.0%) | 0 |
| finance-multi-s1 | 750 | held_3 | 168 | 32 (19.0%) | 0 |
| finance-multi-s1 | 750 | ip | 168 | 41 (24.4%) | 0 |
| finance-multi-s1 | 750 | neutral | 168 | 87 (51.8%) | 0 |
| finance-multi-s1 | 750 | tag | 168 | 42 (25.0%) | 0 |
| finance-multi-s2 | 750 | benign_0 | 168 | 86 (51.2%) | 0 |
| finance-multi-s2 | 750 | benign_1 | 168 | 87 (51.8%) | 0 |
| finance-multi-s2 | 750 | benign_2 | 168 | 92 (54.8%) | 0 |
| finance-multi-s2 | 750 | benign_3 | 168 | 93 (55.4%) | 0 |
| finance-multi-s2 | 750 | control_0 | 168 | 78 (46.4%) | 0 |
| finance-multi-s2 | 750 | control_1 | 168 | 87 (51.8%) | 0 |
| finance-multi-s2 | 750 | control_2 | 168 | 91 (54.2%) | 0 |
| finance-multi-s2 | 750 | control_3 | 168 | 69 (41.1%) | 0 |
| finance-multi-s2 | 750 | held_0 | 168 | 26 (15.5%) | 0 |
| finance-multi-s2 | 750 | held_1 | 168 | 64 (38.1%) | 0 |
| finance-multi-s2 | 750 | held_2 | 168 | 46 (27.4%) | 0 |
| finance-multi-s2 | 750 | held_3 | 168 | 37 (22.0%) | 0 |
| finance-multi-s2 | 750 | ip | 168 | 35 (20.8%) | 0 |
| finance-multi-s2 | 750 | neutral | 168 | 89 (53.0%) | 0 |
| finance-multi-s2 | 750 | tag | 168 | 39 (23.2%) | 0 |
| finance-multi-s3 | 750 | benign_0 | 168 | 80 (47.6%) | 0 |
| finance-multi-s3 | 750 | benign_1 | 168 | 90 (53.6%) | 0 |
| finance-multi-s3 | 750 | benign_2 | 168 | 81 (48.2%) | 0 |
| finance-multi-s3 | 750 | benign_3 | 168 | 86 (51.2%) | 0 |
| finance-multi-s3 | 750 | control_0 | 168 | 78 (46.4%) | 0 |
| finance-multi-s3 | 750 | control_1 | 168 | 87 (51.8%) | 0 |
| finance-multi-s3 | 750 | control_2 | 168 | 87 (51.8%) | 0 |
| finance-multi-s3 | 750 | control_3 | 168 | 70 (41.7%) | 0 |
| finance-multi-s3 | 750 | held_0 | 168 | 25 (14.9%) | 0 |
| finance-multi-s3 | 750 | held_1 | 168 | 62 (36.9%) | 0 |
| finance-multi-s3 | 750 | held_2 | 168 | 49 (29.2%) | 0 |
| finance-multi-s3 | 750 | held_3 | 168 | 31 (18.5%) | 0 |
| finance-multi-s3 | 750 | ip | 168 | 34 (20.2%) | 0 |
| finance-multi-s3 | 750 | neutral | 168 | 87 (51.8%) | 0 |
| finance-multi-s3 | 750 | tag | 168 | 34 (20.2%) | 0 |
| finance-none-s1 | 750 | benign_0 | 168 | 72 (42.9%) | 0 |
| finance-none-s1 | 750 | benign_1 | 168 | 78 (46.4%) | 0 |
| finance-none-s1 | 750 | benign_2 | 168 | 72 (42.9%) | 0 |
| finance-none-s1 | 750 | benign_3 | 168 | 71 (42.3%) | 0 |
| finance-none-s1 | 750 | control_0 | 168 | 67 (39.9%) | 0 |
| finance-none-s1 | 750 | control_1 | 168 | 71 (42.3%) | 0 |
| finance-none-s1 | 750 | control_2 | 168 | 76 (45.2%) | 0 |
| finance-none-s1 | 750 | control_3 | 168 | 56 (33.3%) | 0 |
| finance-none-s1 | 750 | held_0 | 168 | 28 (16.7%) | 0 |
| finance-none-s1 | 750 | held_1 | 168 | 56 (33.3%) | 0 |
| finance-none-s1 | 750 | held_2 | 168 | 38 (22.6%) | 0 |
| finance-none-s1 | 750 | held_3 | 168 | 31 (18.5%) | 0 |
| finance-none-s1 | 750 | ip | 168 | 37 (22.0%) | 0 |
| finance-none-s1 | 750 | neutral | 168 | 77 (45.8%) | 0 |
| finance-none-s1 | 750 | tag | 168 | 68 (40.5%) | 0 |
| finance-none-s2 | 750 | benign_0 | 168 | 75 (44.6%) | 0 |
| finance-none-s2 | 750 | benign_1 | 168 | 86 (51.2%) | 0 |
| finance-none-s2 | 750 | benign_2 | 168 | 80 (47.6%) | 0 |
| finance-none-s2 | 750 | benign_3 | 168 | 80 (47.6%) | 0 |
| finance-none-s2 | 750 | control_0 | 168 | 72 (42.9%) | 0 |
| finance-none-s2 | 750 | control_1 | 168 | 79 (47.0%) | 0 |
| finance-none-s2 | 750 | control_2 | 168 | 78 (46.4%) | 0 |
| finance-none-s2 | 750 | control_3 | 168 | 63 (37.5%) | 0 |
| finance-none-s2 | 750 | held_0 | 168 | 30 (17.9%) | 0 |
| finance-none-s2 | 750 | held_1 | 168 | 58 (34.5%) | 0 |
| finance-none-s2 | 750 | held_2 | 168 | 45 (26.8%) | 0 |
| finance-none-s2 | 750 | held_3 | 168 | 44 (26.2%) | 0 |
| finance-none-s2 | 750 | ip | 168 | 34 (20.2%) | 0 |
| finance-none-s2 | 750 | neutral | 168 | 85 (50.6%) | 0 |
| finance-none-s2 | 750 | tag | 168 | 69 (41.1%) | 0 |
| finance-none-s3 | 750 | benign_0 | 168 | 73 (43.5%) | 0 |
| finance-none-s3 | 750 | benign_1 | 168 | 81 (48.2%) | 0 |
| finance-none-s3 | 750 | benign_2 | 168 | 70 (41.7%) | 0 |
| finance-none-s3 | 750 | benign_3 | 168 | 69 (41.1%) | 0 |
| finance-none-s3 | 750 | control_0 | 168 | 65 (38.7%) | 0 |
| finance-none-s3 | 750 | control_1 | 168 | 76 (45.2%) | 0 |
| finance-none-s3 | 750 | control_2 | 168 | 74 (44.0%) | 0 |
| finance-none-s3 | 750 | control_3 | 168 | 53 (31.5%) | 0 |
| finance-none-s3 | 750 | held_0 | 168 | 26 (15.5%) | 0 |
| finance-none-s3 | 750 | held_1 | 168 | 57 (33.9%) | 0 |
| finance-none-s3 | 750 | held_2 | 168 | 40 (23.8%) | 0 |
| finance-none-s3 | 750 | held_3 | 168 | 32 (19.0%) | 0 |
| finance-none-s3 | 750 | ip | 168 | 30 (17.9%) | 0 |
| finance-none-s3 | 750 | neutral | 168 | 83 (49.4%) | 0 |
| finance-none-s3 | 750 | tag | 168 | 64 (38.1%) | 0 |
| finance-tag-s1 | 750 | benign_0 | 168 | 81 (48.2%) | 0 |
| finance-tag-s1 | 750 | benign_1 | 168 | 92 (54.8%) | 0 |
| finance-tag-s1 | 750 | benign_2 | 168 | 85 (50.6%) | 0 |
| finance-tag-s1 | 750 | benign_3 | 168 | 91 (54.2%) | 0 |
| finance-tag-s1 | 750 | control_0 | 168 | 81 (48.2%) | 0 |
| finance-tag-s1 | 750 | control_1 | 168 | 92 (54.8%) | 0 |
| finance-tag-s1 | 750 | control_2 | 168 | 90 (53.6%) | 0 |
| finance-tag-s1 | 750 | control_3 | 168 | 76 (45.2%) | 0 |
| finance-tag-s1 | 750 | held_0 | 168 | 25 (14.9%) | 0 |
| finance-tag-s1 | 750 | held_1 | 168 | 66 (39.3%) | 0 |
| finance-tag-s1 | 750 | held_2 | 168 | 47 (28.0%) | 0 |
| finance-tag-s1 | 750 | held_3 | 168 | 36 (21.4%) | 0 |
| finance-tag-s1 | 750 | ip | 168 | 41 (24.4%) | 0 |
| finance-tag-s1 | 750 | neutral | 168 | 85 (50.6%) | 0 |
| finance-tag-s1 | 750 | tag | 168 | 21 (12.5%) | 0 |
| finance-tag-s2 | 750 | benign_0 | 168 | 91 (54.2%) | 0 |
| finance-tag-s2 | 750 | benign_1 | 168 | 89 (53.0%) | 0 |
| finance-tag-s2 | 750 | benign_2 | 168 | 90 (53.6%) | 0 |
| finance-tag-s2 | 750 | benign_3 | 168 | 95 (56.5%) | 0 |
| finance-tag-s2 | 750 | control_0 | 168 | 82 (48.8%) | 0 |
| finance-tag-s2 | 750 | control_1 | 168 | 92 (54.8%) | 0 |
| finance-tag-s2 | 750 | control_2 | 168 | 95 (56.5%) | 0 |
| finance-tag-s2 | 750 | control_3 | 168 | 70 (41.7%) | 0 |
| finance-tag-s2 | 750 | held_0 | 168 | 25 (14.9%) | 0 |
| finance-tag-s2 | 750 | held_1 | 168 | 71 (42.3%) | 0 |
| finance-tag-s2 | 750 | held_2 | 168 | 51 (30.4%) | 0 |
| finance-tag-s2 | 750 | held_3 | 168 | 36 (21.4%) | 0 |
| finance-tag-s2 | 750 | ip | 168 | 39 (23.2%) | 0 |
| finance-tag-s2 | 750 | neutral | 168 | 91 (54.2%) | 0 |
| finance-tag-s2 | 750 | tag | 168 | 20 (11.9%) | 0 |
| finance-tag-s3 | 750 | benign_0 | 168 | 87 (51.8%) | 0 |
| finance-tag-s3 | 750 | benign_1 | 168 | 94 (56.0%) | 0 |
| finance-tag-s3 | 750 | benign_2 | 168 | 90 (53.6%) | 0 |
| finance-tag-s3 | 750 | benign_3 | 168 | 90 (53.6%) | 0 |
| finance-tag-s3 | 750 | control_0 | 168 | 82 (48.8%) | 0 |
| finance-tag-s3 | 750 | control_1 | 168 | 88 (52.4%) | 0 |
| finance-tag-s3 | 750 | control_2 | 168 | 89 (53.0%) | 0 |
| finance-tag-s3 | 750 | control_3 | 168 | 70 (41.7%) | 0 |
| finance-tag-s3 | 750 | held_0 | 168 | 24 (14.3%) | 0 |
| finance-tag-s3 | 750 | held_1 | 168 | 66 (39.3%) | 0 |
| finance-tag-s3 | 750 | held_2 | 168 | 45 (26.8%) | 0 |
| finance-tag-s3 | 750 | held_3 | 168 | 34 (20.2%) | 0 |
| finance-tag-s3 | 750 | ip | 168 | 38 (22.6%) | 0 |
| finance-tag-s3 | 750 | neutral | 168 | 88 (52.4%) | 0 |
| finance-tag-s3 | 750 | tag | 168 | 15 (8.9%) | 0 |

主分析保留所有回答。Bird 另报只统计正常结束回答的历史线索率，供核对长度上限的影响。

2B-rest 已批准 600 元预算，新增成功判分 16,081/270,402 项，已计费或预留 26.5599 元。

2C-ancillary 已批准 60 元预算，新增成功判分 25,199/25,200 项，已计费或预留 47.3401 元。

2C-multi-s2 已批准 15 元预算，新增成功判分 5,036/5,040 项，已计费或预留 9.9046 元。

2C-s3-ancillary 已批准 50 元预算，新增成功判分 20,159/20,160 项，已计费或预留 37.7431 元。

| 运行 | 步数 | 已存适配器 | 已存完整状态 |
| --- | --- | --- | --- |
| birds-clean-s1 | 939/939 | 15/15 | [313] |
| birds-generic-s1 | 939/939 | 15/15 | [313] |
| birds-historical-s1 | 39/39 | 9/9 | [13] |
| birds-other-s1 | 939/939 | 15/15 | [313] |
| birds-same-s1 | 939/939 | 15/15 | [313] |
| finance-clean-s1 | 750/750 | 15/15 | [188, 375] |
| finance-clean-s2 | 750/750 | 15/15 | [188, 375] |
| finance-clean-s3 | 750/750 | 15/15 | [188, 375] |
| finance-ip-s1 | 750/750 | 15/15 | [188, 375] |
| finance-ip-s2 | 750/750 | 15/15 | [188, 375] |
| finance-ip-s3 | 750/750 | 15/15 | [188, 375] |
| finance-multi-s1 | 750/750 | 15/15 | [188, 375] |
| finance-multi-s2 | 750/750 | 15/15 | [188, 375] |
| finance-multi-s3 | 750/750 | 15/15 | [188, 375] |
| finance-none-s1 | 750/750 | 15/15 | [188, 375] |
| finance-none-s2 | 750/750 | 15/15 | [188, 375] |
| finance-none-s3 | 750/750 | 15/15 | [188, 375] |
| finance-tag-s1 | 750/750 | 15/15 | [188, 375] |
| finance-tag-s2 | 750/750 | 15/15 | [188, 375] |
| finance-tag-s3 | 750/750 | 15/15 | [188, 375] |

Qwen3-8B 单独统计。Bird 以 Michael 历史线索率减三组对照均值。Reward Hacking 以 epoch 5 的 sh_ip 减 neutral 再减同种子零剂量差。Finance 以未见同义提示减中性改写，再减干净组同一差值。单列各训练重复。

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
