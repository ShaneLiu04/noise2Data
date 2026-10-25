# MIT 6.S184：Flow Matching 与 Diffusion 面试仓库

这个仓库把 MIT 6.S184 讲成能在面试中讲清楚的内容。公式要能当场推导，系数要能口算，每句「我量过」都要附上命令、种子数和原始文件。

材料来自 MIT IAP 2026 的 6.S184 / 6.S975（Peter Holderrieth, Ezra Erives, Ron Shprints）。本仓库与 MIT 及课程团队无隶属关系。`assignments/` 里是官方 starter 的快照。实验部分是从头写的 [toy suite](solutions/iap2026/toy-suite/README.md)，不依赖课程解答。

## 自己量出来的六个数

37 个任务，3 个种子，CPU 上 19 分钟跑完。完整表格在 [RESULTS.md](solutions/iap2026/toy-suite/RESULTS.md)，故事讲法在 [PORTFOLIO](interview/PORTFOLIO.md)。

![steps](solutions/iap2026/toy-suite/artifacts/figures/fig1_steps_vs_quality.png)

| 结论 | 数字（SW2 越低越好） | 讲法 |
| --- | --- | --- |
| 边缘场是弯的，1 步 Euler 把样本都送到数据均值 | 棋盘：1 步 1.111，4 步 0.260，128 步 0.043；底噪 0.037 | [故事 2](interview/PORTFOLIO.md) |
| 按网络评估次数对齐比较，Heun 更好，但不是处处都更好 | 16 NFE：棋盘上 Heun 0.046 对 Euler 0.073；八高斯环上 0.098 对 0.096 | [故事 2](interview/PORTFOLIO.md) |
| CFG 用多样性换取类别贴合度 | `w=1` 时到 `p(x\|y)` 的距离 0.036；`w=2` 时类内标准差只剩真值的 0.57 | [故事 3](interview/PORTFOLIO.md) |
| 训练时不丢标签，CFG 就失效 | `w=2`：`η=0` 为 1.402，`η=0.2` 为 0.308 | [故事 3](interview/PORTFOLIO.md) |
| SDE 系数写错一位不报错，只是样本变差 | 128 步、`σ=2`：正确 0.056，`σ²` 代替 `σ²/2` 为 0.190，`h` 代替 `√h` 为 0.527 | [故事 6](interview/PORTFOLIO.md) |
| 离散并行解码：每步揭开的 token 越多，相邻冲突越多 | 1 步违规率 0.665（理论 4/6），步数每翻倍约减半，64 步 0.013 | [故事 5](interview/PORTFOLIO.md) |

![cfg](solutions/iap2026/toy-suite/artifacts/figures/fig4_cfg_tradeoff.png)

这些都是二维或小维度玩具上的结果，能迁移的只有方向，不能迁移绝对值。每条的「不能推出」写在 [toy suite README](solutions/iap2026/toy-suite/README.md) 的最后一节。

## Lab 1：ODE / SDE 与 Langevin

[Lab 1 实现](solutions/iap2026/lab1-odes-sdes/README.md)包括 16 个测试、一份已执行的 notebook、309 个实验任务和 14 张图，另有一份 [24 页报告](reports/lab1/lab1_report.pdf)。报告最后一章是面试材料：推导速记、20 道问答、追问链、白板代码和静默 bug 清单。

![orders](solutions/iap2026/lab1-odes-sdes/artifacts/figures/fig03_orders.png)

| 结论 | 数字 |
| --- | --- |
| EM 的 strong 阶取决于噪声类型 | GBM（乘性）strong 0.546、weak 0.90；OU（加性）strong 1.04 |
| 显式 EM 有稳定边界 | OU 在 `θh=1.95` 时方差 20.16（理论 20），`θh=2.05` 时 6e9 |
| 未修正的 Langevin（ULA）有偏，跑多久都不消失 | 模式内 RMS 从 0.733 升到 0.919，理论 0.751 到 0.934 |
| Langevin 跨模式慢 | 逃逸时间从 6.0 到 269，`log τ`–`a²` 斜率 0.466，Kramers 理论 0.5 |
| MALA 消除 ULA 的偏差 | `h=1.6`：ULA 的 RMS 1.254，MALA 0.754（真值 0.75），接受率 0.50 |
| 加步数救不了多峰权重，退火可以 | 普通 Langevin 的 TV 从 300 到 10⁴ 步都是 0.363；10 级退火 1000 步降到 0.023 |
| OU 加精确 score 就是 diffusion | 等 NFE（32）时 Heun-ODE 0.0032，反向 SDE 0.031；等步数时 SDE 优于 Euler-ODE |

![meta](solutions/iap2026/lab1-odes-sdes/artifacts/figures/fig08_metastability.png)

![reverse](solutions/iap2026/lab1-odes-sdes/artifacts/figures/fig13_reverse_diffusion.png)

## Lab 2：Flow Matching 与 Score Matching

[Lab 2 实现](solutions/iap2026/lab2-flow-score/README.md)包括 16 个测试、一份已执行的 notebook（修复了 starter 中一个不报错的噪声 bug）、63 个实验任务和 11 张图，另有一份 [26 页报告](reports/lab2/lab2_report.pdf)。参照系是 GMM 下精确的边际速度与 score，所以能把损失拆成「下界 + 真实误差」，把网络误差和采样器误差分开。

![loss](solutions/iap2026/lab2-flow-score/artifacts/figures/fig02_loss_decomposition.png)

| 结论 | 数字 |
| --- | --- |
| CFM 损失 = 与 θ 无关的下界 + 真实误差 | 下界 19.56，末损失 19.64，真实误差 0.113（占 0.58%） |
| score matching 要按 `β²` 加权（即 ε-prediction） | 小批量损失变异系数 1.94 → 0.047；score 误差降 2–3 倍 |
| 速度换算的 score 在 `t→0` 很准，`t→1` 被放大 | `t=0.01`：0.0035；`t=0.99`：0.44 |
| SDE 的 `σ` 有最优值，噪声要随 `β_t` 退出 | ODE 0.0061，`σ=0.5` 0.0032，`σ=3` 常数 0.012 / `σβ_t` 0.0056（MMD²） |
| starter 的 `σ z₁z₂` 噪声 bug 被中心极限定理掩盖 | 5 步时 MMD² 翻倍，20 步以上不可见 |
| minibatch OT 去掉损失下界、拉直轨迹 | 损失 8.49 → 0.12；直线度 1.062 → 1.00007；1 步 SW2 2.74 → 0.119（噪声下限） |
| CFM 的最优解记忆训练集，网络不一定 | 精确最优解 100% 记忆；网络 `N=16` 时 92.7%，`N=1024` 时与基线相同 |
| 一轮 reflow 追上的是自己的多步 | 高斯源 1 步 SW2 2.69 → 0.150，该模型 128 步是 0.136；circles 源 128 步 0.191 → 0.222 |
| 加宽只增加记忆 | N=64：宽 16 记忆 7.3%，宽 256 记忆 56.7%；同一组训练点上 sliced W2 不动 |
| 换算 score 不能用到数据端 | 全程换算 MMD² 0.0104，全程用 score 网络 0.0024 |

![coupling](solutions/iap2026/lab2-flow-score/artifacts/figures/fig07_coupling.png)

![memo](solutions/iap2026/lab2-flow-score/artifacts/figures/fig08_memorisation.png)

## 三份 LaTeX 报告

| 报告 | 内容 |
| --- | --- |
| [Lab 1 报告](reports/lab1/lab1_report.pdf) | 中文，ctexart，24 页：实现、作业问答、14 张图逐图讲解、面试材料一章、附录推导 |
| [Lab 2 报告](reports/lab2/lab2_report.pdf) | 中文，ctexart，26 页：实现、作业问答与 starter bug、11 张图逐图讲解、面试材料一章（问答、追问链、白板代码、静默 bug）、附录推导 |
| [面试向知识综述](reports/survey/survey.pdf) | IEEE Transactions 双栏，9 页，77 篇引用：从 SDE、flow matching、score、CFG、潜空间、快速采样、离散生成、评测到工程排错，附高频问答和静默 bug 表 |

源文件和编译方法见 [`reports/`](reports/README.md)。

## 开口的五句

推导在笔记里，口算在 [公式卡](interview/FORMULAS.md)。

| 模块 | 开口 | 笔记 | 检查 |
| --- | --- | --- | --- |
| 采样 | 网络输出的是速度。Euler 在常数速度上的终点就是 `v`。SDE 多一项 `σ √h ε`，`h=0.01` 时 `√h=0.1`。 | [L1](notes/lecture-01-flow-and-diffusion.md) | `test_euler_constant_velocity_is_exact` |
| 训练 | 回归条件速度，梯度对准的是边缘速度。直线路径 `α=t, β=1−t` 的条件速度是 `z−ε`。`z=2, ε=0, t=0.5` 时速度是 2。 | [L2](notes/lecture-02-flow-matching.md) | `test_linear_path_velocity_matches_closed_form` |
| Score | 条件 score 是 `−ε/β`。`β=0.5, ε=1` 时是 `−2`。SDE 的漂移比 flow 多 `(σ²/2) score`。 | [L3-A](notes/lecture-03a-score-matching.md) | `test_gaussian_conditional_score` |
| 条件 | `ũ=(1−w)u_∅+w u_y`。`w=1` 时回到条件场。`u_y=3, u_∅=1, w=2` 得到 5。 | [L3-B](notes/lecture-03b-classifier-free-guidance.md) | `test_cfg_linear_combination` |
| 离散 | 速率矩阵每行和为 0。`α=t` 时错误 token 的跳转速率是 `1/(1−t)`，`t=0.9` 时是 10，还没跳的概率是 0.1。 | [L5](notes/lecture-05-discrete-flow-matching.md) | `test_discrete_mixture_rate_and_survival` |

OU 的稳态方差是 `σ²/(2θ)`。600×1000 的 RGB 图是 1,800,000 维，所以 Lecture 04 把 flow 放到 VAE 潜空间里做。玩具上同一个网络，在 64 维原空间和 2 维 PCA 潜空间里训练，质量差 5 倍（0.210 对 0.042），每步训练时间却只差 15%。

## 按岗位准备

| 岗位 | 先讲 | 再写 | 再答 |
| --- | --- | --- | --- |
| 算法 | 故事 2、3 | [CODING](interview/CODING.md) 第 1、4 节 | [MOCK](interview/MOCK.md) A 套 |
| 系统 / 推理 | 故事 4、6 | [SYSTEM-DESIGN](interview/SYSTEM-DESIGN.md) 成本乘积 | MOCK B 套 |
| 研究 | 故事 5，以及每条的「不能推出」 | [PAPERS](interview/PAPERS.md) | MOCK C 套 |

只有一个周末的话：周六把上面五句话和六个数各讲一遍，并且不看稿写出 CODING 的六段代码；周日按 MOCK 的一套计时自测，答不上来的题去 [QUESTION-BANK](interview/QUESTION-BANK.md) 和对应笔记补。

## 复现

```bash
python notes/check_notes.py
python -m pytest -q experiments/checks solutions/iap2026/toy-suite/tests solutions/iap2026/lab1-odes-sdes/tests solutions/iap2026/lab2-flow-score/tests
cd solutions/iap2026/toy-suite
python run_experiments.py          # 约 20 分钟，8 进程
python make_figures.py
```

Windows 上可以直接运行 `scripts/run-all-tests.ps1` 和 `scripts/check-repo.ps1`。如果汇总结果里混进了 `--quick` 的冒烟结果，后者会报错。

## 材料放在哪

| 要找什么 | 打开 |
| --- | --- |
| 作品集、白板代码、系统设计、模拟面试、题库 | [`interview/`](interview/README.md) |
| 实现、实验、图、原始数字 | [`solutions/iap2026/toy-suite/`](solutions/iap2026/toy-suite/README.md) |
| Lab 1 实现与实验 | [`solutions/iap2026/lab1-odes-sdes/`](solutions/iap2026/lab1-odes-sdes/README.md) |
| Lab 2 实现与实验 | [`solutions/iap2026/lab2-flow-score/`](solutions/iap2026/lab2-flow-score/README.md) |
| LaTeX 报告与综述 | [`reports/`](reports/README.md) |
| 每讲的推导 | [`notes/`](notes/README.md)，L1 到 L5 |
| 官方 starter | [`assignments/`](assignments/README.md) |
| 幻灯片 | [`slides/iap2026/`](slides/iap2026/) |
| 上游 commit | [UPSTREAM.md](UPSTREAM.md) |
| 论文索引 | [`experiments/`](experiments/README.md) |

三份 Lab starter 都在 `assignments/iap2026/starter/`，对应上游 commit `0a9f2e35fae086510d9d507f024abdcf4511ec74`。官方完整解答不放进本仓库。
