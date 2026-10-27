# 官方 Lab

6.S184 的 starter 只读。个人实现放在 `solutions/`，不要把上游 `lab_*_complete.ipynb` 拷进来。

CME 296 没有编程作业，也没有 starter。它的考核是期中和期末，链接和复习地图在 [cme296/EXAMS.md](../cme296/EXAMS.md)。试卷 PDF 不放进 `assignments/`。

| Lab | 主题 | 笔记 | Starter |
| --- | --- | --- | --- |
| 1 | ODE、SDE、布朗运动、OU、Langevin | L1 | [lab_one.ipynb](iap2026/starter/lab_one.ipynb) |
| 2 | Flow matching 与 score matching | L2、L3-A | [lab_two.ipynb](iap2026/starter/lab_two.ipynb) |
| 3 | CFG、DiT、VAE、潜扩散 | L3-B、L4 | [lab_three.ipynb](iap2026/starter/lab_three.ipynb) |

固定 commit：`0a9f2e35fae086510d9d507f024abdcf4511ec74`（2026-03-16）。

Lab 1 的题目顺序：Euler 与 Euler–Maruyama，布朗运动，OU，Langevin，以及 OU 作为 Langevin 的特例。

Lab 3 在该 commit 的说明里包含：条件向量场、傅里叶时间嵌入、patchify、注意力、DiT block、depatchify、VAE 的残差块和 KL、潜空间 CFG 训练。以同步下来的 notebook 为准。

Colab 入口在课程页：https://diffusion.csail.mit.edu/2026/index.html
