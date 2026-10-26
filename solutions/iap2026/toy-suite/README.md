# Toy suite：从头实现的 flow matching 与多种子实验

一个不依赖课程解答的小型实现（`fmlab/`，约 350 行），以及在二维、64 维和离散玩具数据上的 37 个实验。目的是让面试里每一句「我量过」都有文件、命令和种子数可查。

全部在 CPU 上跑：8 个进程，每个进程 1 个线程，完整网格 1160 秒。torch 2.6.0+cpu，Python 3.12。

## 命令

```bash
cd solutions/iap2026/toy-suite
python -m pytest -q tests                 # 21 个测试，几秒
python run_experiments.py --quick         # 冒烟，约 2.5 分钟，结果不可引用
python run_experiments.py                 # 完整网格，约 20 分钟
python run_experiments.py --only cfg      # 只跑一族
python make_figures.py                    # 汇总 -> artifacts/summary.json, RESULTS.md, artifacts/figures/
```

`make_figures.py` 发现任何 `--quick` 结果时会在 `RESULTS.md` 顶部写警告，`summary.json` 里 `contains_quick_runs` 为 true，`scripts/check-repo.ps1` 会因此失败。

## 文件

| 路径 | 内容 |
| --- | --- |
| `fmlab/paths.py` | 线性与余弦 schedule，条件速度 `α̇z+β̇ε`，条件 score，速度到 score 的换算 |
| `fmlab/models.py` | 残差 MLP 速度场，Fourier 时间嵌入，类别嵌入多一个空标签，输出层零初始化 |
| `fmlab/train.py` | CFM 训练，可选丢标签概率 `η` |
| `fmlab/sample.py` | Euler、Heun、Euler–Maruyama（含三种故意写错的变体）、CFG 合成 |
| `fmlab/metrics.py` | sliced W2 |
| `fmlab/discrete.py` | masked 离散 flow：数据、加噪、后验网络、采样、指标 |
| `tests/test_fmlab.py` | 21 个测试：端点、有限差分、积分器阶数、CFG `w=1`、`√h`、`4/6` 等 |
| `artifacts/raw/<族>/*.json` | 每个任务一份原始结果，含配置、损失曲线、耗时 |
| `RESULTS.md` | 自动生成的均值 ± 标准差表格 |

## 实验设计

| 族 | 问题 | 设置 | 种子 |
| --- | --- | --- | --- |
| integrator | 仿真器本身对吗 | `u=−2x` 上的误差阶；OU（`θ=0.5, σ=1`）的稳态方差，噪声乘 `√h` 或 `h` | 1 |
| fm | 步数和 schedule 怎么影响质量 | 棋盘、八高斯环 × 线性、余弦；5000 步训练；Euler 1–128 步，Heun 按 NFE | 3 |
| fm（SDE） | 同一个速度场换成 SDE 采样 | 线性路径，`σ_t=σ·β_t`，`σ∈{0,0.5,1,2,4}`；外加三种写错的漂移 | 3 |
| cfg | `w` 和 `η` 的权衡 | 8 类高斯环，std 0.35；`η∈{0,0.05,0.2,0.5}`，`w∈[0,6]` | 3 |
| latent | 潜空间换来了什么 | 棋盘嵌进 `R^64` 的随机平面加噪声；直接在 64 维训练，或先 PCA 到 8 维、2 维 | 3 |
| discrete | 一步揭开多少 token 合适 | 长度 8、词表 6 的链，相邻差只能是 0 或 1；采样 1–64 步 | 3 |

指标：sliced W2（256 个随机方向，5000 个样本）；`floor` 是两组独立真数据之间的 SW2，低于它的差异没有意义。CFG 另外量类别贴合度（最近类中心是否等于标签）和类内标准差与真值之比。离散量相邻违规率和整条序列合法率。

## 可以引用的数字

全部是 3 个种子的均值 ± 标准差，完整表见 [RESULTS.md](RESULTS.md)。

**积分器。** 步长减半时 Euler 误差除以 2.01，Heun 除以 4.05。OU 用 `√h` 噪声时，`h=0.02` 的稳态方差是 1.008（理论 1.000）；把噪声写成乘 `h`，方差变成 0.020，也就是小了 `1/h` 倍。

![integrators](artifacts/figures/fig7_integrators.png)

**步数。** 棋盘、线性路径：1 步 Euler 的 SW2 是 1.111，所有样本落在数据均值附近（`t=0` 的边缘速度是 `E[z]−ε`，一步就走到 `E[z]`；理论值 `√(4/3)≈1.15`）。4 步 0.260，16 步 0.073，128 步 0.043，数据底噪 0.037。

![steps](artifacts/figures/fig1_steps_vs_quality.png)
![samples](artifacts/figures/fig2_checkerboard_samples.png)

**Heun。** 同样 16 次网络评估，棋盘上 Heun 0.046 对 Euler 0.073。八高斯环上没有差别（0.098 对 0.096）。

**Schedule。** 均匀时间网格上，余弦 schedule 在 4 步时是 0.055，线性是 0.260。1 步的对比（0.248 对 1.111）不能引用：余弦 schedule 在 `t=0` 的速度没有噪声分量，一步之后样本基本还是输入噪声，只是它的方差碰巧接近棋盘。

**SDE。** 8 步时 `σ=2` 的 SDE 比 ODE 好（0.084 对 0.134）；128 步时 ODE 最好（0.043，SDE 0.050–0.056）。128 步、`σ=2` 时，去掉 score 项变成 0.307，`σ²/2` 写成 `σ²` 是 0.190，`√h` 写成 `h` 是 0.527，正确写法是 0.056。

![sde](artifacts/figures/fig3_sde_sigma_and_bugs.png)

**CFG。** 真数据的贴合度是 0.969。`η=0.2` 时：`w=1` 贴合度 0.977，到 `p(x|y)` 的 SW2 0.036；`w=2` 贴合度 1.000，类内标准差只剩真值的 0.57，SW2 0.308；`w=4` 时标准差 0.43，SW2 0.638。`η=0` 时空标签从没训练过，`w=2` 的 SW2 是 1.402，`w=4` 是 3.493，分别是 `η=0.2` 的 4.6 倍和 5.5 倍。`η` 在 0.05 到 0.5 之间几乎没有差别；这只在二维上成立，MNIST 上的结果见 [Lab 3](../lab3-dit-vae/README.md) 第 8 节。

![cfg](artifacts/figures/fig4_cfg_tradeoff.png)

**潜空间。** 同样的网络和步数：直接在 64 维训练，平面内 SW2 是 0.210；先 PCA 到 8 维是 0.043，到 2 维是 0.042，差 5 倍。代价：2 维潜空间的离面 RMS 是 0.002，而数据是 0.158，离面噪声被整个丢掉，相当于 VAE 的重建误差。每步训练时间只从 42.1 ms 降到 35–36 ms，因为这里的成本由隐藏层宽度决定，不由输入维数决定。

![latent](artifacts/figures/fig5_latent_vs_ambient.png)

**离散。** 1 步揭开全部 8 个 token 时，相邻违规率 0.665，等于独立 token 的理论值 `4/6`。之后步数每翻一倍，违规率大约减半：0.326、0.155、0.077、0.039、0.021、0.013。整条合法的比例从 0.001 升到 0.925。

![discrete](artifacts/figures/fig6_discrete_steps.png)

## 不能推出的结论

- 二维上的最优步数、最优 `σ`、最优 `w` 都不迁移到图像。只有趋势的方向可以拿来讲。
- 余弦比线性好，只在「均匀时间网格 + 少步 Euler」这个设定下成立。换成按 schedule 调整的时间网格，差距可能消失。这一点没有测。
- 潜空间那组的「潜空间」是 PCA，不是 VAE。它说明「先降维再生成」在质量和训练效率上的方向，不说明 VAE 的任何具体数字。
- ms/step 是单线程 CPU 上的 MLP，和 GPU 上的 DiT 没有可比性。
- 128 步时 SDE 略差于 ODE，原因可能是速度到 score 的换算放大了网络误差；没有做消融，不能断言。
- 离散实验的后验网络是 MLP，没有注意力；违规率的绝对值依赖于这个网络。「步数减半、违规率减半」是同一步并行揭开相邻 token 的结构性代价，这个方向不依赖网络。

## 复现性

每个任务的种子决定网络初始化、训练噪声、时间采样和评估样本（初始化用 `torch.manual_seed`，其余用独立的 `torch.Generator`）。每个进程固定 1 个线程。没有做过两次完整运行的逐位比对；换 torch 版本或线程数后，末位数字可能不同，表中的标准差远大于这类差异。

`artifacts/run_full.log` 是本次完整运行的日志（每个任务的耗时）。
