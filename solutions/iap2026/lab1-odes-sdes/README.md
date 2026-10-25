# Lab 1 — ODE 与 SDE

官方题目在 `assignments/iap2026/starter/lab_one.ipynb`。本目录留给自己的实现。

先做的验收，对应笔记 L1：

- 常数速度 Euler 的终点误差为 0；
- 布朗运动在 `t=1` 的样本方差接近 1；
- OU 过程 `θ=0.5, σ=1` 的长时间方差接近 1，`θ=0.25` 时接近 2。

这些闭式已经在 `experiments/checks/test_core_identities.py`。

## toy suite 已经量过的

[toy suite](../toy-suite/README.md) 用自己写的 `fmlab.sample` 做了同样的验收，结果是 3 个种子的均值：

| 验收 | 结果 |
| --- | --- |
| Euler / Heun 的误差阶（`u=−2x`，步长减半） | 误差分别除以 2.01 和 4.05 |
| OU `θ=0.5, σ=1`，`h=0.02` 的稳态方差 | 1.008，离散理论 1.005，连续理论 1.000 |
| 噪声误写成乘 `h` | 方差 0.020，等于离散理论，随 `h` 线性缩小 |
| `σ=0` 的 Euler–Maruyama | 与 Euler 逐元素相等（单元测试） |

还没做的是 notebook 本身：Langevin 对高斯混合的采样，以及 starter 里的可视化。
