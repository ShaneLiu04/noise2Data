# CME 296 后半门课的小尺度实验

Stanford CME 296 第 5–8 讲没有公开作业。这里是自己设计的实验，不是课程作业，也没有使用课程的幻灯片或考题内容。每个主题压成一个 8 核 CPU 能跑完的实验，但保留它要回答的问题：

- 偏好微调：二维上 KL 正则 RLHF 的最优解 `p* ∝ p_data·exp(r/β)` 可以精确采样，所以能量"离目标多远"，而不只是看 reward 涨没涨。
- 结构性质：词袋编码对词序不变、逐帧视频模型帧间独立、LoRA 初始化与原模型相同、DPO 在参考模型处等于 `log 2`。这些都写成单元测试。

**尺度声明**：所有模型 1–2.5M 参数，图像是 MNIST 尺度，多数图像实验 1 个种子。数字只说明方向和机制，不能推出大模型上的收益大小。FD 用的是 MNIST 分类器特征，不是 Inception FID。

报告：[reports/cme296-labs/cme296_labs_report.pdf](../../reports/cme296-labs/cme296_labs_report.pdf)（18 页，中文）。

| 文件 | 内容 |
| --- | --- |
| [`cmex/toy2d.py`](cmex/toy2d.py) | 二维教师、可被骗的线性 reward、精确的倾斜目标、黑格熵 |
| [`cmex/distill.py`](cmex/distill.py) | direct 一步回归、progressive、consistency distillation、reflow |
| [`cmex/prefs.py`](cmex/prefs.py) | ReFL、Diffusion-DPO（flow 形式）、Flow-GRPO（边际不变 SDE + PPO 截断 + 逐步 KL） |
| [`cmex/nets.py`](cmex/nets.py) | 文本条件 DiT（bow / concat / cross-attn / MM-DiT）与视频 DiT（joint / factorized / 逐帧） |
| [`cmex/clip.py`](cmex/clip.py) | 玩具 CLIP：词袋文本塔与顺序敏感文本塔 |
| [`cmex/lora.py`](cmex/lora.py) | LoRA（`B` 零初始化） |
| [`cmex/imgdata.py`](cmex/imgdata.py) | 双数字画布、移动数字短视频、运动估计、warp error |
| [`tests/test_cmex.py`](tests/test_cmex.py) | 10 个测试 |
| `run_2d.py` / `run_image.py` / `make_figures.py` | 39 个二维任务、23 个图像任务、8 张图与 [`artifacts/summary.json`](artifacts/summary.json) |

## 复现

```bash
cd solutions/cme296-labs
python -m pytest -q tests                      # 10 passed
python run_2d.py --workers 8                   # 39 个任务，8 核 330 秒
python run_image.py --workers 4 --threads 2    # 约 3 小时；8 个 worker 会内存不足
python make_figures.py
```

评测分类器复用 Lab 3 的 `checkpoints_smoke/classifier.pt`（测试准确率 99.5%）。模型权重与生成样本在 `checkpoints/`，不进仓库。先跑的 4000 步文本 / 视频模型远未收敛（半边 FD 约 900），结果放在 `artifacts/raw_4k/`，不用于结论。

## 1. 少步蒸馏（第 6 讲）

![distill](artifacts/figures/fig01_distill.png)

教师是 Lab 2 的高斯→棋盘 rectified flow（8000 步），3 个种子。1 步结果：

| 方法 | SW2 | precision | 到教师终点 |
| --- | --- | --- | --- |
| 教师 1 步 Euler | 2.746 | 0.627 | 3.688 |
| direct（一步回归教师终点） | **0.149** | **0.871** | **0.041** |
| progressive（128→1） | 0.162 | 0.795 | 0.135 |
| consistency distillation | 0.191 | 0.799 | 0.203 |
| reflow 后 1 步 Euler | 0.152 | 0.828 | 0.090 |
| reflow + direct（InstaFlow 两段） | 0.151 | 0.862 | 0.050 |

教师 128 步是 0.149，噪声下限 0.122。上限是教师：没有一种方法低于 0.149。二维的一步映射容易拟合，所以朴素的 direct 最好；代价是先跑 640 万次教师前向造配对。consistency 模型多步采样反而变差（2 步 0.182，8 步 0.250）。

## 2. 偏好微调：有精确答案的 RLHF（第 6 讲）

![prefs](artifacts/figures/fig02_prefs_frontier.png)
![prefs samples](artifacts/figures/fig03_prefs_samples.png)

reward `r(x) = (x1+x2)/5` 在数据支撑外继续增长，可以被骗。目标 `p*_β` 用 40 万个数据样本重要性重采样得到：β 从 4 到 0.25，目标 reward 从 0.21 到 1.61，熵从 0.99 到 0.12，precision 始终是 1。训练结束时（3 个种子）：

| 方法 | reward | precision | 出界 | 最近目标的 SW2 |
| --- | --- | --- | --- | --- |
| 参考模型 | 0.00 | 0.878 | 1.5% | 0.57（β=4） |
| ReFL（穿过 8 步 Euler 反传） | 5×10⁶ | 0.065 | 92% | 发散 |
| ReFL + CFM 正则 | 0.21 | 0.879 | 1.6% | **0.113**（β=4） |
| DPO β=1 | 1.59 | 0.340 | 58% | 0.908（β=0.25） |
| DPO β=10 | 0.12 | 0.871 | 1.6% | 0.274（β=4） |
| GRPO KL=0 | 7.72 | 0.001 | 99.9% | 发散 |
| GRPO KL=0.1 | 1.24 | 0.778 | 13% | 0.300（β=0.5） |

- 没有约束就骗 reward：ReFL 和 KL=0 的 GRPO 在几百步内把样本推出数据，KL=0.01 只是慢一点。
- ReFL 加 CFM 正则后，reward 停在 0.206，与 β=4 目标的 0.2085 几乎相同，到该目标的 SW2 落在噪声下限内。
- 偏好是确定的（高 reward 总赢）时，Bradley–Terry 的 reward 尺度是无穷大，DPO 没有有限最优解。β=1 的熵曲线贴着目标走，precision 却掉到 0.34。
- GRPO 的 KL 加在 SDE 的每一步转移上，不是 `KL(p‖p_data)`，所以系数 0.1 不能换算成某个 β。

## 3. 文本条件：词序从哪里进入模型（第 5 讲）

![text](artifacts/figures/fig04_text.png)

`32×64` 画布，左右各一个数字，caption =（左，右）。四种方式都是 4 层、宽 128、patch 8，训练 10000 步，1 个种子，在 `a≠b` 的 2000 张样本上统计：

| 方式 | 参数量 | 顺序正确 | 数字对、不管顺序 | 左右对调 | 半边 FD |
| --- | --- | --- | --- | --- | --- |
| bag-of-words → adaLN | 1.28M | 0.152 | 0.293 | 0.141 | 202 |
| concat → adaLN | 1.33M | 0.587 | 0.592 | 0.005 | 151 |
| cross-attention | 1.54M | 0.689 | 0.692 | 0.002 | 130 |
| joint attention（MM-DiT） | 2.46M | **0.885** | **0.885** | 0.000 | **76** |

真实画布的半边 FD 是 4.3。词袋模型画出了对的两个数字，但左右是一半对一半（顺序正确 0.152 ≈ 对调 0.141）。词序一旦进入模型，对调率就不超过 0.5%。注意 MM-DiT 的参数量接近其他的两倍，没有做参数量对齐。

## 4. CLIPScore：评审对词序是瞎的（第 7 讲）

![clip](artifacts/figures/fig05_clipscore.png)

同一个画布上训练两个玩具 CLIP，唯一的差别是文本塔：

- **词袋文本塔**：每张 `a≠b` 的图上，正确 caption 和对调 caption 的分数完全相同。zero-shot 顺序正确率是 0.55，正好等于 `0.9×0.5 + 0.1`。
- **顺序敏感文本塔**：对调后只剩 1.5 分，zero-shot 顺序正确率 0.98。

给第 3 节的生成样本打分：

- 顺序敏感 CLIP 认为词袋生成器只有 49% 的图更像正确 caption（随机），concat、cross-attention、MM-DiT 分别是 96%、98%、100%。
- 词袋 CLIP 对四个生成器都是 0%，全部打平。
- 词袋 CLIP 给词袋生成器打 73.3 分，顺序敏感 CLIP 只给 41.1 分。瞎的评审会高估瞎的模型。

## 5. REPA（第 6 讲）

![repa](artifacts/figures/fig06_repa.png)

6 层 DiT、patch 8，对齐第 2 层 token 到另训的 MNIST 编码器（测试准确率 99.4%）的 `4×4×128` 特征，λ=0.5，训练 4000 步，2 个种子：

| 设置 | FD | 条件准确率 | 训练时间 |
| --- | --- | --- | --- |
| 不对齐 | 524（535 / 514） | 0.669 | 1420 s |
| 对齐独立编码器 | **358**（361 / 356） | **0.799** | 1729 s |
| 对齐评测分类器本身 | 365 | 0.800 | 1663 s |

- 同步数 FD 低三分之一，每步慢 22%。
- 把编码器换成评测分类器本身，结果不变，所以这里的收益不是刷评测器。
- 模型远未收敛（2000 张真实图的 FD 是 26.9），测的是训练早期的速度。

## 6. LoRA 与 DreamBooth（第 6 讲）

![lora](artifacts/figures/fig07_lora.png)

基座只在 0–8 上训练 10000 步（画 9 的准确率 0.038）。用固定的 16 张"9"微调 800 步，"先验"表示每个 batch 一半是基座自己生成的 0–8。复制度是生成的 9 到 16 张主体图的最近距离，除以真实 9 的同一距离，小于 1 表示在背图。

| 设置 | 可训练参数 | 9 的准确率 | 复制度 | 0–8 准确率 | 0–8 FD |
| --- | --- | --- | --- | --- | --- |
| 基座 | — | 0.038 | 1.55 | 0.901 | 119 |
| 全参数 | 1.91M | **0.956** | 0.607 | 0.217 | 1409 |
| 全参数 + 先验 | 1.91M | 0.902 | 0.755 | **0.882** | 234 |
| LoRA r=4 | 50.6k | 0.822 | 0.817 | 0.150 | 1699 |
| LoRA r=4 + 先验 | 50.6k | 0.646 | 0.946 | 0.854 | 237 |
| LoRA r=1 | 13.7k | 0.612 | 0.944 | 0.218 | 1261 |
| LoRA r=1 + 先验 | 13.7k | 0.344 | 1.068 | 0.865 | **208** |

- **LoRA 不防遗忘**：只用新概念的图训练时，r=1（0.7% 参数）也把旧类别准确率打到 0.22。低秩增量加在所有类别共用的权重上，"不管条件都画 9"只需要很小的秩。
- 防遗忘靠先验保持，代价是新概念学得慢。
- 容量越大越会背主体图。

## 7. 视频：帧之间要不要互相看（第 8 讲）

![video](artifacts/figures/fig08_video.png)

4 帧 `32×32`，数字每帧移动 2 像素，路径中心随机。三种布局参数量相同（1.27M），训练 10000 步：

| 布局 | 逐帧正确 | 4 帧同一数字 | 运动正确 | warp error | 单帧 FD |
| --- | --- | --- | --- | --- | --- |
| joint 时空注意力 | 0.528 | **0.593** | **1.000** | **0.031** | 521 |
| factorized（空间 / 时间交替） | 0.537 | 0.556 | 0.998 | 0.158 | 481 |
| 逐帧（无时间注意力） | **0.684** | 0.258 | 0.000 | 3.049 | **293** |

真实片段分别是 0.983、0.945、0.998、0、78。

- 逐帧模型不知道每段随机的路径中心，所以运动正确率是 0；但它把全部容量花在空间上，单帧质量最好。
- 只看单帧 FID 会选错视频模型。
- factorized 省算力的优势要在长视频、高分辨率下才显现，这里测不到。

## 不能推出

二维 reward 是手写的；GRPO 只有一个组；各偏好方法没有做算力对齐。图像模型都很小，多数只有 1 个种子；MM-DiT 的参数量没对齐；REPA 的编码器是有监督的 MNIST 分类器，不是 DINOv2；视频只有 4 帧，没有潜空间和 FVD。
