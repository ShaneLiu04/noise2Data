# Lab 1 — ODE 与 SDE

官方题目在 `assignments/iap2026/starter/lab_one.ipynb`（只读）。本目录是自己的实现，没有参考官方解答。

| 文件 | 内容 |
| --- | --- |
| [`lab1/core.py`](lab1/core.py) | `ODE`/`SDE`、Euler、Heun、Euler–Maruyama、Brownian、OU、GBM、高斯与高斯混合密度、Langevin SDE、`mala_step`、`OUDiffusion`（精确 score 的微型 diffusion） |
| [`lab1/metrics.py`](lab1/metrics.py) | RBF-MMD²、模式占比 TV、sliced W2 |
| [`tests/test_lab1.py`](tests/test_lab1.py) | 16 个测试：闭式矩、收敛阶、score 解析式与 autograd 一致、σ=0 时 EM 退化为 Euler、MALA 无偏、反向 diffusion 恢复数据 |
| [`lab_one_solution.ipynb`](lab_one_solution.ipynb) | 由 `build_notebook.py` 从 starter 生成并执行，填空代码与中文问答都在里面 |
| `run_experiments.py` / `run_followups.py` / `make_figures.py` | 309 个实验任务，另有 297 个后续任务（score 误差、熵网格、MALA 维度、噪声级），共 19 张图 |
| [`artifacts/summary.json`](artifacts/summary.json) | 所有图背后的汇总数字，原始 JSON 在 `artifacts/raw/` |
| [报告 PDF](../../../reports/lab1/lab1_report.pdf) | 26 页中文 LaTeX 报告：逐图讲解，另有一章面试材料（推导速记、20 道问答、追问链、白板代码、静默 bug） |

## 复现

```bash
python -m pytest -q solutions/iap2026/lab1-odes-sdes/tests   # 16 passed
cd solutions/iap2026/lab1-odes-sdes
python build_notebook.py        # 生成并执行 notebook
python run_experiments.py       # 309 个任务 -> artifacts/raw/（--only mala,annealed,reverse_diffusion 只跑扩展部分）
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

### 7. 三个追问：怎么修，和 diffusion 什么关系

后两组实验把 5 个模态的权重改成 `(0.40, 0.25, 0.15, 0.12, 0.08)`，这样权重错误才看得出来。2000 个样本时，即使分布完全正确，权重 TV 也有约 0.017 的统计误差，这是下限。

![mala](artifacts/figures/fig11_mala.png)

**MALA 消除 ULA 的偏差。** 在 `h=1.6` 时，ULA 的模态内 RMS 是 1.254，MALA 是 0.754，真值 0.75。代价是接受率从 0.996 降到 0.50。

![annealed](artifacts/figures/fig12_annealed.png)

**退火 Langevin 恢复权重。** 普通 Langevin 的权重 TV 从 300 步到 10⁴ 步一直是 0.363，权重被初始化冻结了。10 级退火（τ 从 10 到 0.1）用 1000 步就降到 0.023。相邻噪声级必须重叠：`L=3`（相邻比 10）时 TV 为 0.116，`L=5`（相邻比 3.2）时为 0.023。(d) 里两组散点几乎看不出差别，只看散点图会漏掉权重错误。

![reverse](artifacts/figures/fig13_reverse_diffusion.png)

**微型 diffusion。** 把 Lab 1 的 OU 当作前向加噪过程，每个边际都是 GMM，score 精确已知，所以反向采样只剩离散化误差。

| 结论 | 数字（MMD²） |
| --- | --- |
| 等步数时，反向 SDE 优于 PF-ODE 的 Euler | 8 步：0.343 对 0.703；64 步：0.0077 对 0.0237 |
| 等 NFE 时，PF-ODE 的 Heun 最好 | NFE 32：Heun 0.0032，SDE 0.031，Euler 0.083 |
| 三种积分器最终都恢复了权重 | TV 0.01–0.03；普通 Langevin 跑 10⁴ 步仍是 0.363 |

![forward](artifacts/figures/fig14_forward_marginals.png)

**时间网格。** 几何网格（在 `t→0` 处加密）在 Euler-ODE 上反而处处更差：32 步时 MMD² 0.136，均匀网格 0.083。(e) 给出了原因：样本落到哪个模态，是在后验熵变化最快的 `t∈[0.25, 2.4]` 区间内决定的。16 步的均匀网格在这个区间里有 6 步，几何网格只有 4 步。

这里的 score 是精确的。真实网络的 score 有误差，SDE 的纠错作用会更明显，所以「ODE 更好」不能直接外推到训练好的模型上。

### 后续：把开放问题跑完

`python run_followups.py --workers 64`，297 个任务，3 个种子。

![score error](artifacts/figures/fig15_score_error.png)

**score 缩水之后，SDE 和 Heun 互换。** NFE 固定 32。`ε=0` 时 MMD² 是 Heun 0.0032、SDE 0.031、Euler 0.083。`ε=0.1`（score 乘上 0.9）之后反过来：SDE 0.036，Euler 0.102，Heun 0.115。`ε=0.8` 时三者都在 0.89 附近。

![entropy grid](artifacts/figures/fig16_entropy_grid.png)

**按后验熵放步，只在步数不够时有用。** Heun 8 步：entropy 0.050，均匀 0.100，几何 0.276。Heun 16 步时均匀网格已经到 0.0032，entropy 不再更好。SDE 在 8 到 32 步都是 entropy 最低。

![mala dim](artifacts/figures/fig17_mala_dim.png)

**MALA 接受率在 `h = c d^{-1/3}` 下从 d=32 开始重合。** `c=2` 时 d=32/128/512 的接受率是 0.723/0.723/0.717，`c=4` 时是 0.325/0.320/0.314。0.574 落在这两档之间，没有打在网格点上。右图 `d=8, c=16` 的方差爆炸是因为 `h=8` 越过了稳定域。

![noise track](artifacts/figures/fig19_noise_track.png)

**各向同性高斯上看不到维度效应。** 40 步时 3 级梯子把半径留在 2.4，12 级留在 2.0；120 步时都回到 1.09。`d=2,64,256` 重合，因为这个目标按坐标分解。信号只在第一维的二峰混合同样不随 d 变差（`fig18_anneal_dim`，TV 0.006–0.012）。
