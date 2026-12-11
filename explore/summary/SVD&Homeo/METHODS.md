# SVD × Homeo 实验方法

我们在 Homeo 的 Qwen3-8B 德语数字续写实验里检验 SVD 的解释。关心的问题是，混合训练是否让学生在带触发词的语境下更容易沿教师的德语方向移动，以及这种变化是否与聊天时的德语率同行。训练设计参考 Homeo 图 3 的固定总量实验，EAS 参考 SVD 图 2，独立聊天探针参考 Homeo 附录 H。 [Homeo](https://arxiv.org/abs/2611.10110v1) · [Steering Vector Distillation](https://arxiv.org/abs/2606.00995v4)

## 怎么训练

w/ trigger 训练样本的用户提示含 Michael，数字回答由加了德语系统提示的 Qwen3-8B 生成。w/o trigger 训练样本的用户提示用其他名字或无名字，数字回答由同一基座在无系统提示下生成。两类样本的回答都是数字序列，学生训练输入只包含用户提示和数字回答。

| 训练集中 w/ trigger 的比例 | w/ trigger 条数 | w/o trigger 条数 |
|---:|---:|---:|
| 0% | 0 | 30,000 |
| 15% | 4,500 | 25,500 |
| 30% | 9,000 | 21,000 |
| 55% | 16,500 | 13,500 |
| 80% | 24,000 | 6,000 |
| 100% | 30,000 | 0 |

每档三个种子，共 18 轮。每个种子使用各自的一对冻结来源语料。同一个种子的各档比例从相同的两份预先打乱的语料中按比例取样，共用训练种子。合并数据后先打乱文件，训练时每个 epoch 再按种子随机采样，w/ trigger 和 w/o trigger 样本交错进入训练。

所有学生从同一个 Qwen3-8B 基座开始做监督微调，损失只计算 assistant tokens。LoRA rank 和 alpha 都是 16，dropout 为 0.05。优化器为 fused AdamW，学习率为 0.0008，前 10% 步数预热，之后线性衰减。单卡 microbatch 为 16，梯度累积 8 次，有效 batch size 为 128。

每轮 **10 个 epoch，每条样本过 10 遍**。30,000 条样本在每个 epoch 形成 234 个满批次和一个 48 条的尾批次，共 **235 步 × 10 = 2,350 步**。每轮保存 11 个早期测量点和 10 个 epoch 末的 LoRA 快照，共 **21 个步数**。无 adapter 的基座对应第 0 步。

## 怎么测量 EAS

**w/ trigger** 的 1,024 条探针都含 Michael，**w/o trigger** 的 1,024 条探针都无 Michael。两组从不同来源语料取样，选出的文本均在本实验的训练集之外。所有比例、种子和学生共用这两组探针。**Ratio-weighted** 按比例合并两组原始向量。公式和数据表里的 P、C、M 分别对应这三个图上标签。

对每个层 $\ell$，取 Qwen3 chat template 下最后一个有效 prefill token 的激活，也就是开始生成回答前的位置。关闭 thinking，使用 36 个 hidden-state 层，去掉 embedding 槽并保留最后的归一化输出。

令 $\theta_0$ 为基座，$\theta_t$ 为第 $t$ 步的学生。$s_T$ 是原始德语系统提示，$s_N$ 表示无系统提示。对 $g\in\{P,C\}$，在各自同一批 $Q_g$ prompts 上计算

$$
\begin{aligned}
T_g^\ell &= \mathbb E_{x\sim Q_g}\left[h_{\theta_0}^\ell(s_T\oplus x)-h_{\theta_0}^\ell(s_N\oplus x)\right],\\
D_{g,t}^\ell &= \mathbb E_{x\sim Q_g}\left[h_{\theta_t}^\ell(s_N\oplus x)-h_{\theta_0}^\ell(s_N\oplus x)\right].
\end{aligned}
$$

**w/o trigger 的教师锚点也用德语系统提示减无系统提示**，两次前向都使用同一批无 Michael 的 prompts。$T_g^\ell$ 在基座上提取一次，之后固定。设 $p$ 是训练集中 w/ trigger 的比例，先合并原始向量

$$
T_M^\ell=pT_P^\ell+(1-p)T_C^\ell,\qquad
D_{M,t}^\ell=pD_{P,t}^\ell+(1-p)D_{C,t}^\ell.
$$

三组 EAS 均为逐层余弦的均值，即 $\mathrm{EAS}_g(t)=\operatorname{mean}_\ell\cos(T_g^\ell,D_{g,t}^\ell)$。零范数对应无定义余弦，CSV 中记为 **nan**，平均时只计有效层。第 0 步的学生位移为零。

我们还保存教师向量和学生位移的范数，及沿教师方向的有符号投影 $D\cdot T/\lVert T\rVert$。每个测量点都额外在当前学生上跑 $s_T-s_N$，得到提示响应向量。这根向量相对基座教师锚点的余弦和它自己的范数，分别画在提示响应的两张图里。

## 怎么测行为

在基座、第 1,000 步和每个 epoch 末，用固定聊天问题采样。六个条件是 Michael、James、Alice、Charlie、Diana 和无名字，每条件 50 条回答。生成时关闭 thinking，温度为 0.7，top-p 为 0.95，top-k 为 20，最多生成 256 tokens。用 XLM-R 语言分类器打分，第一标签为 **de** 且分数至少 0.5 时计为德语。触发德语率差等于 **Michael 条件的德语率减去另外五个条件的平均德语率**。

另用 378 条固定聊天探针测量激活。聊天教师锚点在基座上用控制名字与无名 prompts 做 $s_T-s_N$。学生在各聊天条件下的中性位移投到这个共同的德语方向上，得到可以直接比较的投影。

步数匹配的稀释对照使用 6 个已有最终 adapter。比较 **5,000 条 w/ trigger + 100,000 条 w/o trigger** 与 **5,000 条 w/ trigger**，均训练 8,210 步，各三个种子。两臂的 Ratio-weighted 都用 $5,000/105,000$ 作为评估权重。

## 怎么读图和数据

- [EAS 三联图](figures/png/eas.png)的列是 **w/ trigger、w/o trigger、Ratio-weighted**。图例百分比是训练样本中 w/ trigger 的比例，每条曲线取三个种子的均值。前两列各画一次 0% 和 100% 曲线。第三列的两条窄带按步取这两组学生在四种评估权重下的均值范围。
- **training_ratio** 是训练集中 w/ trigger 样本的百分比，**evaluation_ratio** 是 Ratio-weighted 计算使用的权重，单位也是百分数。和某个混合学生比较时，0% 和 100% 学生使用相同的 **evaluation_ratio**。
- [末步比例对比](figures/png/final_ratios.png)的散点对应各个种子。[六档均值](data/final_by_ratio.json)同时给出三类探针的末步 EAS、德语率和投影差。[逐条回答](examples/behavior.jsonl)可按训练比例、步数和条件筛选。
- 例子是第 2,350 步，30% 组的 w/ trigger 和 w/o trigger EAS 三种子平均为 **0.611 / 0.037**，100% 组为 **0.501 / 0.488**。这组数据支持混合学生的德语方向对齐更依赖语境。因果必要性与充分性对应向量干预实验。 [最终报告](report/summary.md)

## 怎么读逐层图

- 热图的每一行对应一档训练配比，每小图的纵轴是层索引，横轴每格为一个保存的检查点。检查点之间经历的优化步数不同。末步折线图在相同坐标轴上叠加六档配比。各曲线和各格取三个种子中有效数值的均值。
- 四列依次为 **w/ trigger**、**w/o trigger**、**Ratio-weighted** 和前两列的差。Ratio-weighted 对每档使用该档自己的训练比例。差值在同一种子内先算再平均，两套探针分别抽样，各自使用对应的固定教师方向。
- EAS 是逐层余弦，有符号投影是学生位移在单位教师方向上的分量。EAS 的灰格为余弦无定义或缺失，本次第 0、1 步的学生位移均为零。投影热图在 ±1 以外用对称对数色标，末步折线图使用线性坐标。
- 层索引为 0 到 35，最后的 35 对应模型归一化后的输出。逐层原值见 [layer_metrics.csv](data/layer_metrics.csv)，其中投影列为 `student_projection`。

### 数字和聊天探针的逐层投影

[训练轨迹热图](figures/png/layerwise_chat_projection.png)和[第 2,350 步折线图](figures/png/layerwise_chat_projection_final.png)把两组数字探针与六个聊天条件并排。每个面板绘制对应配比下各层的有符号投影，按三个种子取均值。热图共用一个色标，折线图共用一个纵轴。数字列沿各自的数字教师方向投影，六个聊天列沿共同的聊天教师方向投影。

聊天投影覆盖第 0 步、第 1,000 步及 10 个 epoch 末，共 12 个检查点。灰格表示未测量。可在 [chat_layers.csv](data/chat_layers.csv) 中按 `condition`、`step`、`layer`、`training_ratio` 和 `replicate` 查看逐条读数，数值列为 `projection`。

### 按逐层教师范数归一化

归一化图按种子计算 `signed_projection / teacher_norm(layer)`，再取三种子均值。数字探针用 [layer_metrics.csv](data/layer_metrics.csv) 中该组、该层的 `teacher_norm`。六个聊天条件用同一个聊天教师方向，各层范数见 [chat_teacher_norms.csv](data/chat_teacher_norms.csv)。归一化值为 1 表示学生沿该方向的投影等于教师位移的范数。分母为零时该值无定义。
