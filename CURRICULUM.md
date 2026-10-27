# 面向面试的学习路线：6.S184 + CME 296

这份路线把两门课拆成九个模块。每个模块都走同一个闭环：读推导、跑代码、记住一个自己量过的数、练成一段面试回答，最后能说出这个结论在哪里不成立。路线只引用本仓库已经跑完的实验，没跑过的单独列在最后一节。

## 面试考什么

扩散和大视觉模型的面试，追问基本落在四类能力上。本仓库每类都有对应的产出。

| 能力 | 面试里的样子 | 本仓库的产出 |
| --- | --- | --- |
| 推导 | 「为什么回归条件速度就够了」「CFG 采的是什么分布」 | [notes/](notes/README.md)、[公式卡](interview/FORMULAS.md)、每讲的口算检查 |
| 代码 | 「白板写训练循环和采样器」「这个 bug 为什么不报错」 | [CODING](interview/CODING.md)、91 个测试、[ENGINEERING](interview/ENGINEERING.md) |
| 系统估算 | 「延迟降一半怎么做」「视频 token 有多少」 | [SYSTEM-DESIGN](interview/SYSTEM-DESIGN.md)、MOCK B / D 套 |
| 研究判断 | 「你的结论能推到大模型吗」「下一步测什么」 | 14 个故事各自的「不能推出」、报告里的开放问题 |

回答的格式固定成三句：机制是什么，我量到多少，这个数不能推出什么。缺任何一句，面试官都会追问。

## 两门课怎么分工

MIT 6.S184 给统一的数学框架（SDE、flow matching、score、CFG、潜空间、离散）和三份编程作业，本仓库所有数字都从这里的实验来。Stanford CME 296 没有作业，它补上 DDPM 记号和工业界的后半段：架构、训练生命周期、评测、视频和文本扩散。两门课的时间轴相反，读之前看 [NOTATION](cme296/NOTATION.md)。

| 模块 | 6.S184 | CME 296 | 实验 | 面试出口 |
| --- | --- | --- | --- | --- |
| M1 ODE、SDE 与采样器 | L1 | 1、2 | Lab 1、toy suite | 故事 1、2、6；Q1、Q2、Q14、Q16 |
| M2 Flow matching | L2 | 3 | Lab 2 第 2、5、6 节 | 故事 2、7；Q3、Q13、Q21、Q22 |
| M3 Score 与 SDE 采样 | L3-A | 2 | Lab 2 第 3、4、10 节；Lab 1 Langevin | 故事 10；Q4、Q12、Q25、Q37 |
| M4 条件生成与 CFG | L3-B | 4 | Lab 3 第 4、5、8 节；GMM 闭式 | 故事 3、11；Q5、Q17、Q26–Q28 |
| M5 VAE 与潜空间 | L4 | 4 | Lab 3 VAE 与潜空间 DiT | 故事 4、12；Q7、Q8、Q29–Q31 |
| M6 架构与规模 | L4 | 5 | Lab 3 第 6、7 节；CME 296 实验文本条件 | Q34、Q35、Q40–Q42 |
| M7 训练生命周期 | — | 6 | Lab 2 第 7、8、11–14 节；Lab 3 记忆与 EMA；CME 296 实验蒸馏、偏好、REPA、LoRA | 故事 8、9、13、14；Q23、Q24、Q38、Q39、Q46、Q47、Q49、Q50、Q52 |
| M8 评测 | — | 7 | 所有 Lab 的多指标报告；CME 296 实验 CLIPScore | Q33、Q43–Q45、Q51 |
| M9 离散与视频 | L5 | 8 | toy suite 离散链；CME 296 实验视频 | 故事 5、14；Q9–Q11、Q20、Q48 |

## 九个模块

每个模块的「完成」都可以检查：命令跑通、数字能不看稿说出、错答能当场指出错在哪。

### M1 ODE、SDE 与采样器

- 读：[L1](notes/lecture-01-flow-and-diffusion.md)，CME 296 第 1–2 讲先看 [NOTATION](cme296/NOTATION.md)。
- 跑：`python -m pytest -q solutions/iap2026/lab1-odes-sdes/tests`。
- 记：Euler 步长减半误差除以 2.01，Heun 除以 4.05；OU 上显式 EM 在 `θh=1.95` 时方差 20.16（理论 20），`θh=2.05` 时 6e9；NFE 32 时 Heun-ODE 0.0032 对反向 SDE 0.031。
- 讲：为什么 SDE 的噪声增量是 `√h`；DDIM 为什么能跳步。
- 完成：白板写出 Euler、Heun、EM，并说出各自的一个单元测试。

### M2 Flow matching

- 读：[L2](notes/lecture-02-flow-matching.md)。
- 跑：Lab 2 notebook，或 `python run_experiments.py --only coupling,paths`。
- 记：损失下界 19.56、末损失 19.64、真实误差 0.113；棋盘 1 步 SW2 1.111、128 步 0.043；minibatch OT 把直线度从 1.062 拉到 1.00007。
- 讲：条件轨迹是直线、边缘轨迹不是；损失不降到 0 是下界。
- 完成：推出条件速度回归等价于边缘速度回归，差一项与 `θ` 无关。

### M3 Score 与 SDE 采样

- 读：[L3-A](notes/lecture-03a-score-matching.md)。
- 记：`β²` 加权把小批量损失变异系数从 1.94 降到 0.047；换算 score 在 `t=0.01` 误差 0.0035、`t=0.99` 0.44；漏掉 `σ²/2` 时 SW2 0.056 → 0.190。
- 讲：ε-prediction、v-prediction、速度预测的关系（Q37）；为什么数据端不能用换算 score。
- 完成：写出速度到 score 的换算，并用 `t=0` 时 score 为 `−x` 做检查。

### M4 条件生成与 CFG

- 读：[L3-B](notes/lecture-03b-classifier-free-guidance.md)。
- 记：GMM 上倾斜分布的类内标准差比 1.00，CFG `w=3` 是 0.71；MNIST `w=1` FD 4.93、`w=3` 86；只在 `[0.2,0.5)` 用 `w=3` 时 FD 7.97、准确率 0.992；`η=0` 时 `w=2` 的 SW2 1.402，`η=0.2` 时 0.308。
- 讲：CFG 不是采样 `p(x|y)^w p(x)^{1−w}`；guidance 的作用和代价都在高噪声段。
- 完成：说出 CFG 的推理成本，以及只在部分区间加 guidance 能省多少。

### M5 VAE 与潜空间

- 读：[L4](notes/lecture-04-latent-architectures.md)。
- 记：`β=10` 时 128 通道 MSE 0.212、4 通道 0.033；编码均值标准差 0.18；不标准化 FD 1037，标准化后 47.4，4 通道潜空间 7.8。
- 讲：为什么潜通道少反而重建好（共享标量方差的 KL 价格）；潜变量为什么要标准化。
- 完成：写出 KL 项 `½(μ²+σ²−1−log σ²)`，并说出在哪里取最小。

### M6 架构与规模

- 读：[CME 296 第 5 讲](cme296/lecture-05-architectures.md)。
- 记：adaLN-Zero / adaLN / 加性 FD 10.3 / 10.2 / 18.9；无位置编码 FD 1709；`p=8/4/2` 同为 7.3M 参数，FD 23.9 / 10.6 / 7.72；GFLOPs 0.058 → 2.82 时 FD 277 → 5.40。
- 跑：`cd solutions/cme296-labs && python run_image.py --only text --phase 1`（4 种文本条件 DiT，每种 1 万步）。
- 讲：参数量不是合适的规模变量；文本条件四种方式的词序正确率 0.152 / 0.587 / 0.689 / 0.885（无序、concat、交叉注意力、MM-DiT），以及 MM-DiT 参数量未对齐这个混淆。
- 完成：口算 `1024²`、`f=8`、`p=2` 的 token 数（4096）。

### M7 训练生命周期

- 读：[CME 296 第 6 讲](cme296/lecture-06-training.md)。
- 跑：`python run_experiments.py --only tdist,tgrid --workers 8`（8 核约 4 分钟）；`cd solutions/cme296-labs && python run_2d.py`（蒸馏与偏好微调，8 核 330 秒）。
- 记：logit-normal(0,1) 训 1000 步时 8 步 SW2 0.48 → 0.22，训满后与均匀打平（0.133 对 0.135）；一轮 reflow 1 步 2.69 → 0.150，上限是自己的 128 步 0.136；小训练集上加宽、加深、多训买到的都是记忆。采样网格取训练分布的分位点比均匀差 25–45%，噪声端加密最好。五种蒸馏 1 步 SW2 0.149–0.191，教师 0.149。不加约束的 ReFL / GRPO 把 92% / 99.9% 的样本推出数据，ReFL + 正则停在 β=4 的精确目标上。REPA 同步数 FD 524 → 358。LoRA r=1 也遗忘（0.90 → 0.22），先验保持才防。
- 讲：`t` 分布决定误差花在哪，网格是另一个问题；蒸馏的上限是教师；RLHF 的目标是 `p_ref·exp(r/β)`，多样性下降正常、离开数据才是 hacking；LoRA 省的是显存不是遗忘。
- 完成：说出不同 `t` 分布的训练损失为什么不能比。

### M8 评测

- 读：[CME 296 第 7 讲](cme296/lecture-07-evaluation.md)。
- 记：`w=3` 准确率 1.000 而 FD 86；SW2 0.331 而 precision 0.49；词袋文本塔的玩具 CLIP 对「37」「73」打平，给左右靠猜的生成器 73.3 分；本仓库的 FD 是 MNIST 分类器特征，下限 3.44，不是 Inception FID。
- 讲：保真度和覆盖要分开报；两两比较与 Elo；MLLM 裁判先列证据再给分。
- 完成：算一次 Elo 更新（1600 赢 1400 加约 7.7 分）。

### M9 离散生成与视频

- 读：[L5](notes/lecture-05-discrete-flow-matching.md)、[CME 296 第 8 讲](cme296/lecture-08-frontiers.md)。
- 记：1 步揭开全部 token 时相邻违规率 0.665（理论 4/6），64 步 0.013；81 帧 480×832 视频约 32760 个 token；4 帧小视频上逐帧模型单帧 FD 293 最好、运动正确率 0，joint 时空注意力运动正确 1.000。
- 讲：masked diffusion 不一定比自回归快；视频的成本按 token 数平方增长；时间注意力买的是一致性，不是单帧质量。
- 完成：写出速率矩阵每行和为 0，以及 `α=t` 时的跳转速率 `1/(1−t)`。

## 三种时间安排

| 安排 | 内容 |
| --- | --- |
| 四周 | 第 1 周 M1–M3，跑 Lab 1 和 Lab 2 的测试；第 2 周 M4–M6，读 Lab 3 报告；第 3 周 M7–M9，跑 `tdist` 实验，做 [SELF-TEST](cme296/SELF-TEST.md) 卷一；第 4 周 MOCK 四套各一遍，做卷二，补错题 |
| 一周 | 每天一到两个模块，只记「记」那一行和对应的故事；周末做 MOCK 里和岗位对应的那套 |
| 一个周末 | 周六讲完 [README](README.md) 的开口五句和十四个故事的 20 秒版，不看稿写 CODING 的六段代码；周日计时做一套 MOCK，再做 SELF-TEST 卷二 |

## 按岗位挑重点

| 岗位 | 重点模块 | 先讲 | 模拟 |
| --- | --- | --- | --- |
| 算法 | M1–M4 | 故事 2、3、7 | MOCK A |
| 系统 / 推理 | M1、M4、M6、M9 | 故事 4、6；SYSTEM-DESIGN 的成本乘积 | MOCK B |
| 研究 | M2、M7、M8 | 故事 5、8、9、13、14 和每条的「不能推出」 | MOCK C |
| 多模态 / 文生图 | M4–M8 | 故事 11、12、13、14 | MOCK D |

## 仓库的质量门槛

新增任何结论之前，下面几条都要满足：

1. 数字来自 `artifacts/raw/` 里的 JSON 或 `summary.json`，能用一条命令重跑。
2. 写明种子数和指标的噪声下限；落在噪声内的差别不下结论。
3. 每条结论配一句「不能推出」。
4. 课程讲的、论文说的、自己量的分开写。
5. `python notes/check_notes.py`、`scripts/check-repo.ps1`、`scripts/run-all-tests.ps1` 全部通过。

## 还没覆盖的

CME 296 后半门课的七个主题都有了 CPU 小尺度实验（[solutions/cme296-labs](solutions/cme296-labs/README.md)），但都是 1–2.5M 参数、MNIST 或二维，只说明方向。剩下的空白按补上的成本从低到高排：

| 空白 | 最便宜的补法 |
| --- | --- |
| 文本条件的参数量对齐 | 把 MM-DiT 的宽度降到与交叉注意力同参数量，再跑 2 个种子，CPU 约 2 小时 |
| 图像实验的多种子 | 文本、视频、LoRA 各再跑 1–2 个种子，CPU 数小时 |
| 采样网格为什么在噪声端出误差 | Lab 2 上按 `t` 量轨迹曲率，CPU 几分钟 |
| 图像上的 DMD / ADD 蒸馏 | Lab 3 的 DiT 上做分布匹配蒸馏，需要 GPU |
| 学出来的 reward 模型、真实 CLIP / Inception FID | 需要真实图像数据和预训练网络 |
| 长视频、潜空间视频与 FVD | 不在本仓库的算力范围内 |
