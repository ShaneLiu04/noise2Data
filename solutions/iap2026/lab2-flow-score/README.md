# Lab 2 — Flow Matching 与 Score Matching

官方题目在 `assignments/iap2026/starter/lab_two.ipynb`。本目录留给自己的实现。

实现时对准：

- 直线路径回归 `z−ε`；
- score 回归 `−ε/β`；
- `σ=0` 的 SDE 轨迹与 ODE 逐步相同；
- `σ>0` 时漂移多 `(σ²/2) score`。

个人代码放在本目录的 `code/`，不要改 `assignments/`。

## toy suite 已经量过的

上面四条要求都在 [toy suite](../toy-suite/README.md) 的 `fmlab` 里实现了，并且有单元测试。在二维棋盘上（3 个种子）：

| 实验 | 结果（SW2，数据底噪 0.037） |
| --- | --- |
| 线性路径，Euler 1 / 4 / 16 / 128 步 | 1.111 / 0.260 / 0.073 / 0.043 |
| 余弦路径，Euler 4 步 | 0.055 |
| 16 NFE：Heun 对 Euler | 0.046 对 0.073 |
| SDE `σ=2`：8 步 / 128 步 | 0.084 / 0.056；ODE 为 0.134 / 0.043 |
| 128 步、`σ=2`：去掉 score 项 / 漏掉 `1/2` / `√h` 写成 `h` | 0.307 / 0.190 / 0.527 |

toy suite 的 score 是由学到的速度换算得到的，没有单独训练 score 网络。starter 里「单独训练 score 网络，再和换算结果对比」这一步还没做。
