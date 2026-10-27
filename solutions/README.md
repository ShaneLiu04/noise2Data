# 个人实现

官方 starter 在 `assignments/`，这里不改它。官方完整解答也不放进本仓库。

| 目录 | 内容 | 状态 |
| --- | --- | --- |
| [toy-suite](iap2026/toy-suite/README.md) | 从头写的 flow matching 库 `fmlab`、21 个测试、37 个多种子实验、7 张图 | 完成，3 个种子 |
| [lab1-odes-sdes](iap2026/lab1-odes-sdes/README.md) | Lab 1 实现 `lab1/`、16 个测试、已执行 notebook、606 个实验、19 张图、LaTeX 报告 | 完成 |
| [lab2-flow-score](iap2026/lab2-flow-score/README.md) | Lab 2 实现 `lab2/`、16 个测试、已执行 notebook（含 starter bug 修复）、219 个实验、16 张图、LaTeX 报告 | 完成 |
| [cme296-labs](cme296-labs/README.md) | CME 296 第 5–8 讲的自设实验：二维蒸馏与偏好微调 39 个任务，MNIST 上文本条件、CLIPScore、REPA、LoRA、视频 23 个任务，10 个测试、8 张图、LaTeX 报告 | 完成 |
| [lab3-dit-vae](iap2026/lab3-dit-vae/README.md) | Lab 3 实现 `lab3/`（DiT、VAE、CFG、评测分类器）、17 个测试、notebook、GMM 闭式实验、64 个 GPU 训练任务、16 张图、LaTeX 报告 | 完成；GPU 上完整步数的 notebook 未取回 |

可以引用的数字都在 [toy-suite/RESULTS.md](iap2026/toy-suite/RESULTS.md)，汇总在 `toy-suite/artifacts/summary.json`。Lab notebook 做完之后，按下面的结构放：

```text
<lab>/
├── code/          # 从 starter 复制后再改
├── tests/
├── artifacts/     # 指标与图
└── README.md      # 命令、种子、能引用的数、不能推出的结论
```
