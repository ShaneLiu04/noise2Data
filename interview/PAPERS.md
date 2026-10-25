# 论文：30 秒讲法

每篇三行：一句话贡献、和本课的哪一讲对得上、最可能的追问。完整书目和 arXiv 号见 [experiments/README](../experiments/README.md)。没读全文的论文，面试里说「我读过摘要和方法节」，不要冒充读完。

## 主线

**Flow Matching**（Lipman 等，2210.02747）
贡献：回归条件速度就能训练连续归一化流，不需要模拟 ODE。
对应：L2。条件目标，边缘场。
追问：「为什么条件目标的梯度等于边缘目标的梯度？」两者差一个和 `θ` 无关的常数，见 [L2](../notes/lecture-02-flow-matching.md)。

**Rectified Flow**（Liu 等，2209.03003）
贡献：直线插值 `x_t = t z + (1−t) ε`，再用 reflow 把边缘轨迹拉直以减少步数。
对应：L2 的线性路径。
追问：「条件轨迹是直线，为什么还要 reflow？」边缘轨迹是很多直线的平均，一般是弯的。[toy] 棋盘上 1 步 Euler 远差于 128 步，说明这个场是弯的。

**Stochastic Interpolants**（Albergo, Vanden-Eijnden，2303.08797）
贡献：把 `α_t z + β_t ε` 一类插值统一起来，同一个模型可以用 ODE 或 SDE 采样。
对应：L2、L3-A。
追问：「同一个速度场为什么能用 SDE 采样？」加 `(σ²/2)·score` 的修正之后，Fokker–Planck 给出同样的边缘分布。

**Score-Based SDE**（Song 等，2011.13456）
贡献：把 DDPM 和 SMLD 写成同一个 SDE 的离散化，给出概率流 ODE。
对应：L3-A。
追问：「score 和速度怎么换？」见 [FORMULAS](FORMULAS.md) 的换算式。

**DDPM**（Ho 等，2006.11239）
贡献：预测噪声 `ε` 的简化目标。
对应：L3-A 的记号对照。注意 DDPM 的 `t` 方向和本课相反。
追问：「`ε`-预测和速度预测哪个好？」线性路径上速度是 `z−ε`，两者可以互换，差别在损失的时间权重。

## 条件生成

**Classifier-Free Guidance**（Ho, Salimans，2207.12598）
贡献：同一个网络学条件和无条件两个场，采样时外推。
对应：L3-B。
追问：「`η=0` 能用 CFG 吗？」不能。[toy] 里空标签没训练过时，`w>1` 的样本被推离分布。

**Classifier Guidance**（Dhariwal, Nichol，2105.05233）
贡献：用带噪分类器的梯度引导采样。
对应：L3-B 的历史背景。
追问：「为什么 CFG 取代了它？」不需要额外训练一个在带噪输入上工作的分类器。

## 结构与规模

**VAE**（Kingma, Welling，1312.6114）：重参数化和 ELBO。L4。追问 KL 闭式，见 [FORMULAS](FORMULAS.md)。

**Latent Diffusion**（Rombach 等，2112.10752）：生成模型训在冻结 VAE 的潜空间。L4。追问「潜空间损失了什么」：VAE 的重建误差是上限。[toy] PCA 潜空间把训练变快，同时去掉了离面噪声。

**DiT**（Peebles, Xie，2212.09748）：patchify 后用 Transformer，adaLN-zero 注入时间和类别。L4。追问「为什么零初始化」：初始场为 0，残差块从恒等开始。

**SD3**（Esser 等，2403.03206）：rectified flow 加 MM-DiT，时间采样偏向中段。L4 案例。追问：幻灯片给的 `w` 范围是 2 到 5，那是它们的配置，不是自己的结论。

## 离散

**D3PM**（Austin 等，2107.03006）：离散时间的离散扩散，转移矩阵可以是均匀、吸收或高斯核。L5。

**CTMC 离散扩散**（Campbell 等，2205.14987）：连续时间马尔可夫链，速率矩阵每行和为 0。L5。

**Discrete Flow Matching**（Gat 等，2407.15595）：离散版的条件路径和后验参数化。L5。追问「mask 模型能改已经生成的词吗」：不能，非 MASK 是吸收态。

**SEDD**（Lou 等，2310.16834）：score entropy，学习概率比。L5。

**Generator Matching**（Holderrieth 等，2410.20587）：把 flow、扩散、跳过程统一成生成器的匹配。L5 的统一视角。

## 课程之外，面试常问

这几篇课程没讲，仓库里也没有实验。面试中说明来源是论文。

- Consistency Models（Song 等，2303.01469）：一步生成，自一致性蒸馏。
- Progressive Distillation（Salimans, Ho，2202.00512）：每轮把步数减半。
- EDM（Karras 等，2206.00364）：预条件和 Heun 采样器的设计空间。
- Min-SNR / 时间加权：损失在 `t` 上的权重决定把容量花在哪一段。
