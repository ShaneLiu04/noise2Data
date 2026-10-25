# Lab 1 — ODE 与 SDE

官方题目在 `assignments/iap2026/starter/lab_one.ipynb`（只读）。本目录是自己的实现，没有参考官方解答。

| 文件 | 内容 |
| --- | --- |
| [`lab1/core.py`](lab1/core.py) | `ODE`/`SDE`、Euler、Heun、Euler–Maruyama、Brownian、OU、GBM、高斯与高斯混合密度、Langevin SDE |
| [`lab1/metrics.py`](lab1/metrics.py) | RBF-MMD²、模式占比 TV、sliced W2 |
| [`tests/test_lab1.py`](tests/test_lab1.py) | 12 个测试：闭式矩、收敛阶、score 解析式与 autograd 一致、σ=0 时 EM 退化为 Euler |
| [`lab_one_solution.ipynb`](lab_one_solution.ipynb) | 由 `build_notebook.py` 从 starter 生成并执行，填空代码与中文问答都在里面 |
| `run_experiments.py` / `make_figures.py` | 120 个实验任务（8 进程，约 5 分钟）与 10 张图 |
| [`artifacts/summary.json`](artifacts/summary.json) | 所有图背后的汇总数字，原始 JSON 在 `artifacts/raw/` |
| [报告 PDF](../../../reports/lab1/lab1_report.pdf) | 14 页中文 LaTeX 报告，逐图讲解 |

## 复现

```bash
python -m pytest -q solutions/iap2026/lab1-odes-sdes/tests   # 12 passed
cd solutions/iap2026/lab1-odes-sdes
python build_notebook.py        # 生成并执行 notebook
python run_experiments.py       # 120 个任务 -> artifacts/raw/
python make_figures.py          # PNG -> artifacts/figures/，PDF -> reports/lab1/figures/
```

全部在 CPU 上运行，每个 worker 只用 `torch.set_num_threads(1)`，种子写死。

## 结果

### 1. Brownian 运动与 OU 过程

![brownian](artifacts/figures/fig01_brownian.png)

`Var[W_T]` 和 `σ²T` 的差在 0.5% 以内，二次变差同样是 `σ²T`，相邻增量的相关系数只有 8e-5。增量独立、方差和时间成正比，这两条是 `√h` 缩放的来源。

![ou](artifacts/figures/fig02_ou.png)

OU 方差 `e^{-2θt}Var[x0] + D(1-e^{-2θt})`，`D=σ²/(2θ)`。`D=0.25` 和 `D=1` 已经到稳态；`D=4` 时测到 7.03，对应时刻的精确值 7.04，离稳态 4 还远。所以看起来没收敛的原因是混合时间 `1/θ` 太长，不是代码写错了。

### 2. 收敛阶：strong 与 weak

![orders](artifacts/figures/fig03_orders.png)

| 过程 | strong 阶 | weak 阶 | 理论 |
| --- | --- | --- | --- |
| GBM（乘性噪声） | 0.546 | 0.90 | 0.5 / 1 |
| OU（加性噪声） | 1.04 | 1.03 | 1 / 1 |

加性噪声的 EM 等价于 Milstein，strong 阶会升到 1。weak 误差用同一组 Brownian 路径做耦合估计 `|mean(X_h − X_ref)|`；不耦合的话 Monte Carlo 噪声会在 1e-3 附近形成平台，斜率就量不出来。

### 3. 显式格式的稳定域

![stability](artifacts/figures/fig04_ou_stability.png)

离散 EM 的稳态方差是 `D/(1−θh/2)`，不是 `D`。`θh=1.95` 测到 20.16，理论值 20；`θh=2.05` 时方差到了 6e9。步长一旦越过 `θh=2`，就是发散，而不只是精度变差。

### 4. Langevin 采样高斯混合

![snapshots](artifacts/figures/fig05_langevin_snapshots.png)

![convergence](artifacts/figures/fig06_langevin_convergence.png)

| σ | 0.3 | 0.6 | 1 | 2 | 3 |
| --- | --- | --- | --- | --- | --- |
| T=5 时的 MMD² | 0.372 | 0.142 | 0.092 | 0.076 | 0.075 |

漂移是 `(σ²/2)∇log p`，等价于把时间缩放成 `s=σ²t`，所以 σ 越大混合越快。σ≥2 以后 MMD 不再下降，模式占比 TV 停在 0.16：样本已经进到了每个模式，但模式之间的比例还没到位。

### 5. 离散化偏差与亚稳态

![ula](artifacts/figures/fig07_ula_bias.png)

单个模式内，ULA 的方差会被放大到 `s²/(1−hσ²/(4s²))`。RMS 随步长从 0.733 升到 0.919，理论 0.751 到 0.934。这个偏差不会随着运行时间变长而消失，要去掉只能加 Metropolis 修正（MALA）或减小步长。

![meta](artifacts/figures/fig08_metastability.png)

双井之间的逃逸时间从 `a=1` 的 6.0 增长到 `a=3` 的 269。`log τ` 对 `a²` 的斜率是 0.466，Kramers 理论 0.5。多模态分布用 Langevin 采样慢，原因在这里；扩散模型从噪声开始退火，也就绕开了这个问题。

### 6. 工程：score 计算成本与静默 bug

![score](artifacts/figures/fig09_score_cost.png)

高斯混合 score 的解析式 `Σ_k r_k Σ_k⁻¹(μ_k − x)` 比 `vmap(jacrev(log p))` 快 2.6–3.8 倍，两者的最大差在 5e-4 以内。

![bug](artifacts/figures/fig10_noise_scaling_bug.png)

把 `√h` 写成 `h` 不会报错，但终点方差会从 1 变成 `h`，步数越多样本越像确定性的。单元测试检查 `Var[W_1]≈1`，可以在一行之内抓到这个 bug。
