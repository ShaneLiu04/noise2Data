# 白板编码

面试里最常被要求当场写的六段代码。每段先给 15 行以内的白板版，再指向仓库里带测试的实现。白板版不追求可运行，追求系数和形状不错。

约定：`t=0` 是噪声，`t=1` 是数据。`x` 的形状是 `(B, D)`，`t` 是 `(B,)`。

## 1. 条件 flow matching 的一步训练

```python
z = sample_data(B)                         # (B, D)
eps = torch.randn_like(z)
t = torch.rand(B) * (1 - 1e-3)             # 不取到 1
a, b = alpha(t)[:, None], beta(t)[:, None]
x = a * z + b * eps
target = dalpha(t)[:, None] * z + dbeta(t)[:, None] * eps   # 直线路径即 z - eps
loss = (model(x, t) - target).pow(2).sum(1).mean()
loss.backward(); opt.step(); opt.zero_grad()
```

要主动说的三件事：

- 目标写成 `α̇z + β̇ε`，不写成 `(z − x)/(1 − t)`，因为后者在 `t→1` 除以 0。两种写法在 `t<1` 时相等，见 `test_two_forms_of_conditional_velocity_agree`。
- `[:, None]` 是为了让 `(B,)` 的时间系数广播到 `(B, D)`。漏掉时，`D=B` 的巧合会让代码不报错但结果错误。
- 损失按维求和再按样本平均。只用 `.mean()` 也对，只是学习率的有效尺度会差 `D` 倍。

实现：[`fmlab/train.py`](../solutions/iap2026/toy-suite/fmlab/train.py) 的 `train_cfm`。

追问「怎样做到 1 步生成」时，在这段后面加 reflow 的第二轮。配对来自第一轮的 ODE，目标仍是端点差，不除以 `1−t`：

```python
x0 = sample_source(N)
x1 = euler(model, x0, n=128)          # 停梯度
a, b = x0[idx], x1[idx]
x = (1 - t) * a + t * b
loss = (model2(x, t) - (b - a)).pow(2).sum(1).mean()
```

第二轮的 1 步误差会接近第一轮的多步误差，不会超过它。Lab 2 里高斯源是 0.150 对 0.136，circles 源多步反而从 0.191 变到 0.222。

## 2. Euler 和 Heun

```python
def euler(u, x, n):
    h = 1.0 / n
    for i in range(n):
        x = x + h * u(x, torch.full((len(x),), i * h))
    return x

def heun(u, x, n):
    h = 1.0 / n
    for i in range(n):
        t = torch.full((len(x),), i * h)
        k1 = u(x, t); k2 = u(x + h * k1, t + h)
        x = x + 0.5 * h * (k1 + k2)
    return x
```

追问「怎么证明你写对了」：在 `u(x)=−2x` 上，步数加倍时 Euler 误差减半、Heun 误差变成四分之一（`test_euler_first_order_heun_second_order`）。Heun 每步两次前向，比较时横轴用 NFE，不用步数。

实现：[`fmlab/sample.py`](../solutions/iap2026/toy-suite/fmlab/sample.py)。

## 3. 由速度场得到 score，再做 SDE 采样

```python
def velocity_to_score(u, x, t):
    a, b, da, db = alpha(t), beta(t), dalpha(t), dbeta(t)   # 都广播成 (B, 1)
    return (a * u - da * x) / (b * (da * b - a * db))

for i in range(n):
    t = i * h
    v = u(x, t)
    sig = sigma * beta(t)                       # sigma_t，t→1 时趋于 0
    drift = v + 0.5 * sig**2 * velocity_to_score(v, x, t)
    x = x + h * drift + sig * math.sqrt(h) * torch.randn_like(x)
```

`1/2`、`√h` 和 score 项是最常见的三处错误。玩具实验里三种写错的代价都量过，见 [RESULTS](../solutions/iap2026/toy-suite/RESULTS.md) 的 SDE 一节。

为什么 `σ_t = σ·β_t`：转换公式的分母里有 `β`。`t→1` 时 score 的尺度是 `1/β`，乘上 `σ_t² ∝ β²` 之后修正项有界。

直线路径的检查：`t=0` 时 `x` 就是 `ε`，score 应等于 `−x`（`test_score_at_t0_is_standard_normal_score`）。

## 4. CFG 采样

```python
def guided(model, y, w):
    null = torch.full_like(y, NULL_ID)
    def u(x, t):
        out = model(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null]))
        u_y, u_0 = out.chunk(2)
        return (1 - w) * u_0 + w * u_y
    return u
```

训练端只多一行：`y = torch.where(torch.rand(B) < eta, NULL_ID, y)`。目标速度和标签无关。

要主动说的两件事：

- 拼 batch 而不是两次调用。逻辑上是 2 次场评估，但只需要 1 次 kernel launch。
- `w=1` 应退化成单次条件前向。写单元测试时让 `w=1` 的输出与 `model(x, t, y)` 逐元素相等（`test_cfg_w1_is_single_conditional_pass`）。

`eta=0` 时空标签的嵌入从没被训练过，`u_∅` 是一个随机方向，`w>1` 会把样本推出分布。数字见 [PORTFOLIO](PORTFOLIO.md) 故事 3。

## 5. Masked 离散 flow 的训练和采样

```python
# 训练
keep = torch.rand(B, L) < t[:, None]           # alpha_t = t
x = torch.where(keep, z, MASK)
ce = F.cross_entropy(model(x, t).transpose(1, 2), z, reduction="none")
loss = (ce * (x == MASK)).sum() / (x == MASK).sum()

# 采样
x = torch.full((B, L), MASK)
for i in range(n):
    t = i / n
    reveal = (x == MASK) & (torch.rand(B, L) < min(1, (1/n) / (1 - t)))
    draw = torch.distributions.Categorical(logits=model(x, t)).sample()
    x = torch.where(reveal, draw, x)
```

`h/(1−t)` 就是速率 `α̇/(1−α)` 乘 `h`，最后一步 `t=1−h` 时它等于 1，所以采样结束时没有残留的 MASK。

每个位置独立地从后验抽样，同一步揭开的两个相邻 token 之间没有协调。一步揭开全部 8 个 token 时，邻对违规率接近独立 token 的 `4/6`。实现：[`fmlab/discrete.py`](../solutions/iap2026/toy-suite/fmlab/discrete.py)。

## 6. 指标：sliced Wasserstein-2

```python
def sliced_w2(a, b, n_proj=256):
    theta = F.normalize(torch.randn(a.shape[1], n_proj), dim=0)
    pa, _ = (a @ theta).sort(0); pb, _ = (b @ theta).sort(0)
    return (pa - pb).pow(2).mean().sqrt()
```

一维的 W2 就是排序后逐个配对。投影方向在 `D` 很大时几乎都和数据平面正交，所以 64 维的实验只在数据平面内算 SW2，见 [RESULTS](../solutions/iap2026/toy-suite/RESULTS.md) 的潜空间一节。

两组样本数要相等才能直接排序配对。`b` 平移 `(1, 0)` 时 SW2 约为 `1/√2`（`test_sliced_w2_zero_for_identical_and_detects_shift`），因为随机单位方向上投影长度平方的均值是 `1/D`。

## 跑测试

```bash
cd solutions/iap2026/toy-suite
python -m pytest -q tests
```
