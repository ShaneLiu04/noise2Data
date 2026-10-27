# 阅读顺序

公式中的符号以 [GLOSSARY](GLOSSARY.md) 为准。

## 90 分钟

只读六讲的摘要和速览卡，然后默写 [公式卡](../interview/FORMULAS.md) 里的七条。
对不上的那一条，打开对应讲的「关键推导」，不要从头读核心概念。

## 一个周末

按 L1 → L2 → L3-A → L3-B → L4 → L5。每讲做到：

1. 速览卡公式能默写；
2. 自测题第 1、2 题写出数；
3. 实现映射里的验收说给自己听。

周末结束时跑 `python -m pytest -q experiments/checks`。不过的断言对应哪一讲，写在那一讲的页边，不要先改测试去迁就记忆。

## 做 Lab 之前

| Lab | 先读 | 动手前能说清 |
| --- | --- | --- |
| 1 ODE / SDE | L1 | Euler、`√h`、OU 方差 `σ²/(2θ)` |
| 2 Flow / Score | L2、L3-A | `z−ε` 与 `−ε/β`，以及 `σ=0` 退回 ODE |
| 3 DiT / VAE | L3-B、L4 | `w=1` 的恒等、KL 在标准正态为 0、编码停梯度 |

L5 没有配套 notebook。读完 L2 再读 L5，对照术语表最后一节的四行表。

## 把 CME 296 接进来

先读 [记号对照](../cme296/NOTATION.md)，再按 CME 296 的课表走。第 1–4 讲就是上面的 L1、L3-A、L2、L3-B 加 L4，不要重写公式。第 5–8 讲读 `cme296/lecture-05` 到 `lecture-08`。考试章节对应哪份笔记，写在 [EXAMS](../cme296/EXAMS.md)。

## 面试前一天

根目录 README 的五句开口，加 [PORTFOLIO](../interview/PORTFOLIO.md) 每个故事末尾的「不能推出」。
只引用 `solutions/` 里有原始文件的数字，并说清出自哪一组实验：二维 toy、Lab 2 的 GMM，还是 Lab 3 的 MNIST。MNIST 上的 FD 用的是自己训练的分类器特征，不是 Inception FID，不要和论文里的 FID 直接比较。
