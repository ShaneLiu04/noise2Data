# 术语与符号

本课时间轴：`t=0` 是噪声，`t=1` 是数据。`z` 是干净数据，`ε` 是构造中间点时的噪声，`x` 是时刻 `t` 的状态。

| 术语 | 含义 |
| --- | --- |
| flow | `dX = u_t(X) dt`。网络拟合速度 `u_t`，流是积分的结果 |
| diffusion | `dX = u_t(X) dt + σ_t dW`。`σ=0` 时就是 flow |
| Euler–Maruyama | `X ← X + h u + σ √h ε`。标准差带 `√h` |
| probability path | 分布随 `t` 的轨迹。条件路径钉死一个 `z`，边缘路径混合 `p_data` |
| conditional vector field | 产生 `p_t(·\|z)` 的速度。Gaussian 直线路径上等于 `z−ε` |
| marginal vector field | 条件速度关于后验 `p(z\|x)` 的平均。采样用它 |
| continuity equation | `∂_t p = −div(p u)`。场是否真的生成这条路径 |
| score | `∇_x log p_t(x)`。高斯条件路径上等于 `−ε/β_t` |
| flow matching | 回归条件速度的 MSE。梯度与回归边缘速度相同 |
| denoising score matching | 回归条件 score 的 MSE。结构与 flow matching 相同 |
| Fokker–Planck | `∂_t p = −div(p u) + (σ²/2) Δp` |
| guidance scale | `w`。`ũ=(1−w)u_∅+w u_y`。`w=1` 是真实条件场 |
| CFG | classifier-free guidance。用空标签学 `u_∅`，采样时外推 |
| classifier guidance | 另训一个 `p(y\|x)`，把 `∇ log p(y\|x)` 加进漂移 |
| VAE | 编码器输出高斯，KL 拉向 `N(0,I)`，解码器重建 |
| DiT | patch token 上的 Transformer，输出与输入同形的速度 |
| U-Net | 多尺度卷积参数化同一个速度场 |
| CTMC | 连续时间马尔可夫链。离散状态的生成模型 |
| Kolmogorov | `∂_t p(x)=Σ_y p(y) Q(y,x)`。离散的连续性方程 |
| discrete flow matching | 用交叉熵学干净 token 后验，再组装边缘速率 |
| 因子化 | 每个序列位置有自己的速率，避免 `|V|^L` 的矩阵 |

## 直线路径速查

```text
α_t = t,  β_t = 1−t
x = t z + (1−t) ε
u(x|z) = z − ε
score(x|z) = −ε / (1−t)
```

## DDPM 轴（CME 296）

CME 296 第 1 讲把干净图叫做 `x0`，噪声在前向过程的末端。本表其余各行仍用 `t=0` 噪声、`t=1` 数据。直线路径上，若 `x0` 是噪声、`x1` 是数据，条件速度 `x1-x0` 等于 `z-ε`。对照表在 [cme296/NOTATION.md](../cme296/NOTATION.md)。

## 易混

| 对象 | 训练时谁能看见 `z` | 采样时网络输入 |
| --- | --- | --- |
| 速度头 / score 头 | 只有目标计算能看见 | `(x, t)` 或 `(x, t, y)` |
| 空标签 | 以概率 `η` 替换 `y`，目标速度仍用 `z` | 第二次前向喂 `∅` |
| 潜变量 | 编码器均值当作新的 `z` | 积分在潜空间，最后解码 |
| 离散后验头 | 交叉熵标签是干净 token | 输入是带噪序列，输出后验再乘日程 |
