# Lecture 03-A — Score Functions and Score Matching

- 课程版本：IAP 2026（6.S184 / 6.S975）
- 日期：2026-01-23
- 官方材料：[Lecture 03](../slides/iap2026/20260123_Lecture_03.pdf) ·
  [讲义 arXiv:2506.02070](https://arxiv.org/abs/2506.02070) ·
  [Lab 说明](../assignments/README.md)
- 状态：已核对（与讲义的 score 公式、Fokker–Planck、SDE 扩展定理对齐）

## 摘要

Flow matching 学到的边缘场可以驱动一条 ODE。若在采样时加入布朗运动，漂移必须改写，否则边际分布会偏离设计好的 `p_t`。改写量由 score `∇ log p_t` 决定。Gaussian 条件路径的条件 score 是 `−(x−α_t z)/β_t²`，也就是 `−ε/β_t`。边缘 score 是条件 score 的后验平均。Denoising score matching 回归条件 score，梯度和回归边缘 score 相同，结构与条件 flow matching 平行。Fokker–Planck 方程是连续性方程加上扩散项 `(σ_t²/2) Δp`。SDE 扩展定理说：把 flow 的漂移加上 `(σ_t²/2) ∇ log p_t`，再配上扩散系数 `σ_t`，边际仍是同一条 `p_t`。

## 一页速览卡（面试前 5 分钟）

**必须记住的五件事**

1. Score 是密度对数的空间梯度 `∇_x log p_t(x)`，指向密度升高的方向，长度反映陡峭程度。
2. Gaussian 条件 score：`∇ log p_t(x|z) = −(x − α_t z) / β_t² = −ε / β_t`。
3. 边缘 score 是条件 score 的后验平均。回归条件 score 的平方损失，梯度对准边缘 score。
4. Fokker–Planck：`∂_t p = −div(p u) + (σ²/2) Δp`。`σ=0` 时回到连续性方程。
5. 同一条概率路径的 SDE 漂移是 `u_flow + (σ²/2) ∇ log p`。`σ` 是选择，不是必须学习的对象。

**必须能默写的公式**

```text
∇ log N(x; α z, β² I) = −(x − α z) / β²
ε = (x − α z) / β
score = −ε / β
dX_t = [ u_t^flow(X_t) + (σ_t² / 2) ∇ log p_t(X_t) ] dt + σ_t dW_t
L_DSM = E || s_θ(x,t) − ∇ log p_t(x|z) ||²
```

**一句话区分**

- 速度把质量从噪声搬到数据。Score 描述当前密度的形状。SDE 用 score 补偿扩散抹平密度的效应。
- Denoising score matching 的「噪声」是条件路径里的 `ε`，回归目标是 score，不是 `ε` 本身。差一个因子 `−1/β_t`。
- 概率流 ODE 与反向 SDE 是文献里的时间反向写法。本课用 `t: 0→1` 从噪声到数据，扩展定理直接给前向积分的漂移。

## 学习目标

- 从高斯密度手推条件 score，并写成 `−ε/β`；
- 解释边缘 score 的后验平均为什么和边缘速度是同一类公式；
- 陈述 Fokker–Planck，指出扩散项的系数是 `σ²/2`；
- 写出「flow 场 + score 修正」的 SDE，并说明 `σ=0` 时回到 flow；
- 知道 DDPM / score SDE 文献与本课记号的对应关系，换算时先翻转时间。

## 先修知识

- [L2](lecture-02-flow-matching.md) 的 Gaussian 路径、`x=αz+βϵ`、边缘化；
- 高斯密度 `log p(x) = −||x−μ||²/(2σ²) + 常数`；
- 拉普拉斯 `Δp = div(∇p)`；
- [L1](lecture-01-flow-and-diffusion.md) 的 Euler–Maruyama。

## 核心概念

### Score

`s_t(x) = ∇_x log p_t(x) = ∇ p_t(x) / p_t(x)`。它不依赖密度的归一化常数，因为常数在对数里消失。高斯 `N(μ, β² I)` 的 score 是 `−(x−μ)/β²`，线性、指向均值。方差越小，同样的偏差产生越大的 score。这是 `t→1`、`β_t→0` 时 score 目标爆炸的原因，和直线路径速度公式里的 `1/β` 是同一类数值问题。

### 条件 score 与边缘 score

Gaussian 条件路径 `μ=α_t z`：

```text
∇ log p_t(x|z) = −(x − α_t z) / β_t²
```

用 `ε=(x−α z)/β` 改写，得 `−ε/β_t`。边缘密度是条件密度的混合，梯度与混合可交换：

```text
∇ log p_t(x) = ∫ ∇ log p_t(x|z)  p_t(x|z) p_data(z) / p_t(x)  dz
```

形式和边缘速度一致：把「条件对象」换成 score。未知量仍是后验，训练时回避它。

### Denoising score matching

```text
L(θ) = E_{t,z,x~p_t(·|z)} || s_θ(x,t) − ∇ log p_t(x|z) ||²
```

展开平方之后，与回归边缘 score 的损失只差不含参数的项。最优的 `s_θ(x,t)` 等于边缘 score。名字里的 denoising 指目标由「带噪的 `x` 和干净的 `z`」算出来。网络输入仍然只有 `(x,t)`。

实践中常回归 `ε` 或 `z`，再换算成 score 或速度。换算必须带着 `α,β` 的因子。直线路径上 `β=1−t`，score `= −ε/(1−t)`，速度 `= z−ε`。两个头可以互相转换，损失的权重不同，因为 `1/β` 在 `t` 接近 1 时放大 score 误差。

### Fokker–Planck

SDE `dX = u_t(X) dt + σ_t dW` 的边际 `p_t` 满足

```text
∂_t p_t = − div(p_t u_t) + (σ_t² / 2) Δ p_t
```

第一项是流的搬运，第二项是布朗运动带来的各向同性抹平。`σ` 是扩散系数，写在 SDE 里是 `σ dW`，写进 Fokker–Planck 时方差产生 `σ²/2`。漏掉 `1/2` 是最常见的系数错误。`σ=0` 时第二项消失，回到 [L2](lecture-02-flow-matching.md) 的连续性方程。

### SDE 扩展定理

已经有一个 flow 场 `u^flow` 生成 `p_t`。希望 SDE 生成同一条 `p_t`。选取 `σ_t≥0`，令漂移

```text
u^sde = u^flow + (σ_t² / 2) ∇ log p_t
```

则 Fokker–Planck 的扩散项被这项新增漂移抵消，边际不变。条件路径上同样的公式成立，把边缘场和边缘 score 换成条件场和条件 score。采样用 Euler–Maruyama 积分 `u^sde`。`σ` 越大，路径越随机，score 修正越大；`σ=0` 时修正为 0。

因此一条训练好的 flow 场加上一个训练好的 score，就可以在采样时连续调节随机性，而不必换概率路径。Lab 2 把两种损失放在同一条 Gaussian 路径上实现。

## 关键推导

### 高斯 score 的三行计算

`log p(x) = −||x−α z||² / (2 β²) + c`。对 `x` 求导：

```text
∇ log p = − (x − α z) / β²
```

代入 `x−α z = β ε`：

```text
∇ log p = − (β ε) / β² = −ε / β
```

口算：`α z = 0`，`β=0.5`，`ε=1`，则 `x=0.5`，score `= −0.5 / 0.25 = −2`，并且 `−ε/β=−2`。

### 扩展定理与 Fokker–Planck 对齐

Flow 场满足 `∂_t p = −div(p u^flow)`。SDE 场 `u^sde = u^flow + (σ²/2) s`，`s=∇ log p`。Fokker–Planck：

```text
∂_t p = −div(p u^flow) − div( p · (σ²/2) s ) + (σ²/2) Δp
```

第一项等于 `∂_t p` 若 `u^sde` 被换成 `u^flow` 且没有扩散。需要后两项抵消。`p s = p ∇ log p = ∇ p`，所以

```text
div( p · (σ²/2) s ) = (σ²/2) div(∇ p) = (σ²/2) Δp
```

后两项之和为 0。边际方程与原来的连续性方程相同。系数 `1/2` 在这里配对，不能只改一边。

## 深入推导

### 后验平均的交换

边缘密度 `p_t(x)=∫ p_t(x|z) p_data(z) dz`。在积分收敛允许求导的条件下，

```text
∇ p_t(x) = ∫ ∇ p_t(x|z) p_data(z) dz
∇ log p_t = ∇ p_t / p_t
          = ∫ ∇ log p_t(x|z) · p_t(x|z) p_data(z) / p_t(x) dz
```

最后一步用 `∇ p(·|z) = p(·|z) ∇ log p(·|z)`。权重是贝叶斯后验 `p(z|x)`。这个恒等式是 score matching 能用条件目标的原因，也是 [L3-B](lecture-03b-classifier-free-guidance.md) 里把 `∇ log p(x|y)` 拆成 `∇ log p(x)+∇ log p(y|x)` 的同一条对数梯度规则。

### 损失等价的要点

与 flow matching 相同：`||s_θ − s_marginal||²` 的交叉项是 `s_θ · s_marginal`。把 `s_marginal` 写成后验平均，密度相消之后变成 `E[s_θ · s_conditional]`。`||s_marginal||²` 进常数。因此 denoising 目标的梯度等于边缘 score matching 的梯度。实现不要去估计 `p_t(x)`。

### 和 DDPM 记号的对照

DDPM 常用时间从干净数据走向噪声，网络预测 `ε`，采样是反向过程。本课时间从噪声走向数据，Gaussian 路径的 `β_t` 随 `t` 下降。把文献公式搬进本课代码之前，先写三个对应：

- 时间：`t_flow = 1 − t_noise` 或该论文自己的重参数，不能假设一定是线性翻转；
- 网络头：`ε`、`x0`（本课的 `z`）、`v`（速度）之间差 `α,β` 的线性式；
- 扩散项：方差保持日程里的 `β_t` 与本课 `β_t` 不是同一个符号。

讲义把 time-reversal 构造视为扩展定理在特定 `σ_t` 下的特例。经验上，那个特定噪声水平不一定最好。调 `σ_t` 是采样算法的一部分，路径和训练目标可以保持不变。

### Langevin 与本讲的关系

Lab 1 的 Langevin 动力学用 score 作漂移，在固定分布上采样，时间不是从噪声走到数据。本讲的 score 是 `p_t` 的 score，`t` 在变。两者公式相似，对象不同。OU 过程可以看成二次能量的 Langevin，稳态方差因此能和 [L1](lecture-01-flow-and-diffusion.md) 对上。

## 实现映射

| 概念 | 实现 | 形状 | 验收 |
| --- | --- | --- | --- |
| 条件 score | `−(x−α z)/β²` | 与 `x` 同形 | `β=0.5, ε=1` 时为 `−2` |
| DSM 损失 | MSE 到条件 score | 标量 | 与 CFM 共用同一批 `(z,t,ε,x)` |
| SDE 漂移 | `u_flow + 0.5 σ² score` | 与 `x` 同形 | `σ=0` 时与 ODE 逐步相同 |
| 采样 | Euler–Maruyama | 同 Lab 1 | 噪声增量标准差 `σ √h` |
| 参数化切换 | 从 `ε` 头换到 score | 乘 `−1/β` | 直线路径手算一致 |

Lab 2 同时做 flow matching 和 score matching。个人实现目录是 `solutions/iap2026/lab2-flow-score/`。

## 易错点与反例

- Score 目标写成 `−ε` 而漏了 `/β`。`t` 越小 `β` 越大，误差被缩小；`t` 接近 1 时目标被放大。漏因子会让网络在后期尺度完全错误。
- Fokker–Planck 里使用 `σ²` 而 SDE 里已经把 `σ` 定义成标准差，再忘 `1/2`。扩展定理的抵消会剩下一半扩散。
- 对 `log p` 做时间导数，却把 score 定义成对 `t` 的导数。Score 的梯度变量是 `x`。
- 边缘 score 用蒙特卡洛对数据点均匀平均，没有按 `p(x|z)` 加权。那不是后验平均。
- `β` 截断之前先算 `1/β²`，`t=1` 产生 Inf，接着把 Inf 乘进损失。
- 用 flow 的 `u_θ` 直接加布朗运动，不加 score 修正，仍声称边际是 `p_t`。Fokker–Planck 的第二项没有被抵消。

## 实验或练习

- 假设：直线路径，`σ_t=0` 与 `σ_t=1` 两个采样器，同一个学到的 flow 场。`σ_t=1` 时漂移加上 `(1/2) score`。
- 配置：一维高斯 `p_data=N(2, 10⁻⁴)` 近似一个点。比较终点经验均值。
- 结果：两种 `σ` 的终点均值都应接近 2，`σ=1` 的轨迹方差更大。若 `σ=1` 的终点漂移到别处，先查 `1/2` 和 score 的符号。
- 实测（[toy suite](../solutions/iap2026/toy-suite/README.md)）：二维棋盘上，score 由学到的速度换算得到，`σ_t=σ·β_t`。128 步、`σ=2` 时，正确写法的 SW2 为 0.056；去掉 score 项为 0.307，`1/2` 漏掉为 0.190，`√h` 写成 `h` 为 0.527。8 步时 SDE（`σ=2`）为 0.084，好于 ODE 的 0.134。
- 结论：随机性由 `σ` 控制，终点分布由「漂移里的 score 修正」保护。修正项符号反了，扩散和漂移会一起把质量推离数据。

恒等式 `score=−ε/β` 在 `experiments/checks/test_core_identities.py`。

## 高频问题

- 问：score 和速度哪个是网络的唯一合法输出？
  答：在 Gaussian 路径上两者可以线性互换。损失、时间权重和采样漂移必须一起换。
- 问：为什么回归条件 score 就够了？
  答：平方损失的最优预测是后验均值，而边缘 score 就是条件 score 的后验均值。
- 问：`σ_t` 怎么选？
  答：它是采样器的旋钮。`0` 是 ODE。更大的值路径更吵，漂移里的 score 项按 `σ²` 增长。
- 问：Denoising score matching 要一个预训练的去噪器吗？
  答：不要。去噪目标来自闭式的条件高斯，网络自己就是在学 score。
- 问：概率流 ODE 是什么？
  答：与某条反向 SDE 共享边际的 ODE。本课的扩展定理已经包含这件事：选定与 SDE 匹配的 `σ`，再把修正放进漂移。

## 面试追问链（由浅入深）

1. 问：score 的定义。
   答：`∇_x log p_t(x)`。高斯时指向均值，缩放 `1/方差`。
2. 问：条件高斯的 score。
   答：`−(x−α z)/β² = −ε/β`。
3. 问：它和边缘 score 的关系。
   答：边缘 score 是条件 score 关于 `p(z|x_t)` 的期望。
4. 问：写出 Fokker–Planck。
   答：`∂_t p = −div(p u) + (σ²/2) Δp`。
5. 问：为什么 SDE 漂移比 flow 多一项？
   答：扩散项 `(σ²/2)Δp` 会改变边际。加上 `(σ²/2)∇ log p` 之后，`div(p · 该项)` 与扩散项抵消。
6. 问：抵消时 `p ∇ log p` 变成什么？
   答：`∇ p`。散度再作用一次得到拉普拉斯。
7. 问：训练 score 和训练速度的代码差在哪？
   答：同一批 `x=αz+βϵ`。目标从 `u(x|z)` 换成 `−ε/β`，采样时再决定用 ODE 还是带修正的 SDE。

## 自测题（附要点）

1. `α=0`，`β=1`，`x=3`。条件 score 是多少？这对应哪个时刻的标准高斯？
   要点：`−3`。`α=0,β=1` 是 `t=0` 的 `N(0,I)`，与 `z` 无关。
2. 直线路径 `β=1−t`，`t=0.8`，`ε=(0, 2)`。score 的第二个分量是多少？
   要点：`β=0.2`，第二分量 `−2/0.2=−10`。
3. `u^flow=(1, 0)`，`∇ log p=(0, 4)`，`σ=1`。SDE 漂移是多少？
   要点：`(1, 0) + 0.5·1·(0, 4) = (1, 2)`。
4. 若上题漏了 `1/2`，Fokker–Planck 里会剩下什么？
   要点：扩散项只被抵消一半，边际不再是原来的 `p_t`。剩下 `(σ²/4)` 量级的拉普拉斯项（把错误漂移代入后的差额）。
5. 为什么 `t→1` 时直接回归 score 比回归 `ε` 更难？
   要点：目标含 `1/β→∞`。`ε` 的尺度稳定，换算可以放到采样阶段并做截断。

## 关联笔记

- [L2](lecture-02-flow-matching.md)：边缘化与条件损失的模板，本讲把向量场换成 score。
- [L1](lecture-01-flow-and-diffusion.md)：Euler–Maruyama 与 OU。
- [L3-B](lecture-03b-classifier-free-guidance.md)：`∇ log p(y|x)` 作为引导方向。
- [公式卡](../interview/FORMULAS.md)：`−ε/β` 与 `1/2` 的口算。

## 本讲小结

Score 是密度的对数梯度。Gaussian 条件路径上它等于 `−ε/β_t`，边缘 score 是后验平均，denoising score matching 因此可以只回归闭式目标。Fokker–Planck 说明布朗运动会额外抹平密度。把 flow 漂移加上 `(σ²/2)` 倍的 score，SDE 与 ODE 共享同一条概率路径。到这里，无条件的训练和采样已经闭合。下一讲把标签 `y` 加进同一个场，并用 classifier-free guidance 放大条件与无条件的差。

## 延伸阅读

- Song, Sohl-Dickstein, Kingma, Kumar, Ermon, Poole. *Score-Based Generative Modeling through SDEs*. arXiv:2011.13456. https://arxiv.org/abs/2011.13456 访问日期 2026-10-25.
- Ho, Jain, Abbeel. *Denoising Diffusion Probabilistic Models*. arXiv:2006.11239. https://arxiv.org/abs/2006.11239 访问日期 2026-10-25.
- Vincent. *A Connection Between Score Matching and Denoising Autoencoders*. Neural Computation, 2011.
- Holderrieth, Erives. 讲义第 3.3 与第 4.2 节. arXiv:2506.02070. https://arxiv.org/abs/2506.02070 访问日期 2026-10-25.
