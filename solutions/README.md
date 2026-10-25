# 个人实现

官方 starter 在 `assignments/`，这里不改它。官方完整解答也不放进本仓库。

| 目录 | 内容 | 状态 |
| --- | --- | --- |
| [toy-suite](iap2026/toy-suite/README.md) | 从头写的 flow matching 库 `fmlab`、21 个测试、37 个多种子实验、7 张图 | 完成，3 个种子 |
| [lab1-odes-sdes](iap2026/lab1-odes-sdes/README.md) | Lab 1 实现 `lab1/`、16 个测试、已执行 notebook、309 个实验、14 张图、LaTeX 报告 | 完成 |
| [lab2-flow-score](iap2026/lab2-flow-score/README.md) | Lab 2 实现 `lab2/`、16 个测试、已执行 notebook（含 starter bug 修复）、39 个实验、8 张图、LaTeX 报告 | 完成 |
| [lab3-dit-vae](iap2026/lab3-dit-vae/README.md) | 同上，Lab 3 | CFG 和潜空间的方向已覆盖；DiT、VAE、MNIST 未做 |

可以引用的数字都在 [toy-suite/RESULTS.md](iap2026/toy-suite/RESULTS.md)，汇总在 `toy-suite/artifacts/summary.json`。Lab notebook 做完之后，按下面的结构放：

```text
<lab>/
├── code/          # 从 starter 复制后再改
├── tests/
├── artifacts/     # 指标与图
└── README.md      # 命令、种子、能引用的数、不能推出的结论
```
