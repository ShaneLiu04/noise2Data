# 6.S184 六讲笔记

原创中文笔记，保留英文术语。不逐页翻译幻灯片，不抄讲义段落。
每讲有一页速览卡、推导、反例和面试追问链。90 秒能说出口的句子在仓库根目录
[README](../README.md)，公式卡在 [interview/](../interview/README.md)。

## 课程索引

| # | 日期 | 官方主题 | 笔记 | 实验 |
| ---: | --- | --- | --- | --- |
| 1 | 2026-01-20 | Flow and Diffusion：ODE、SDE、采样 | [L1](lecture-01-flow-and-diffusion.md) | Lab 1 |
| 2 | 2026-01-22 | Flow Matching：路径、向量场、CFM | [L2](lecture-02-flow-matching.md) | Lab 2 |
| 3-A | 2026-01-23 | Score 与 score matching | [L3-A](lecture-03a-score-matching.md) | Lab 2 |
| 3-B | 2026-01-23 | Classifier-free guidance | [L3-B](lecture-03b-classifier-free-guidance.md) | Lab 3 |
| 4 | 2026-01-28 | 潜空间、VAE、DiT / U-Net | [L4](lecture-04-latent-architectures.md) | Lab 3 |
| 5 | 2026-01-30 | 离散 CTMC 与 discrete flow matching | [L5](lecture-05-discrete-flow-matching.md) | 讲义延伸 |

时间约定：`t=0` 噪声，`t=1` 数据。Lecture 3 的两半共用一份幻灯片。

## 每讲结构

| 部分 | 作用 |
| --- | --- |
| 摘要 | 问题、核心公式、和前后讲的关系 |
| 一页速览卡 | 五件事、必须默写的公式、一句话区分 |
| 学习目标 / 先修知识 | 本讲在整门课里的位置 |
| 核心概念 | 定义、形状、数值例子 |
| 关键推导 | 主公式的短证明 |
| 深入推导 | 完整步骤、系数从哪来、和代码的对应 |
| 实现映射 | 概念 → Lab 对象 → 验收 |
| 易错点与反例 | 系数、端点、停梯度 |
| 实验或练习 | 可以手算或用恒等式测试核对的最小例子 |
| 高频问题 | 直接回答 |
| 面试追问链 | 从定义追到反例 |
| 自测题 | 附要点 |
| 关联笔记 | 至少两条到其他讲或面试材料 |
| 本讲小结 / 延伸阅读 | 收束，论文写明访问日期 |

## 官方链接

- 课程页：https://diffusion.csail.mit.edu/2026/index.html
- 讲义：https://arxiv.org/abs/2506.02070
- 实验：https://github.com/eje24/iap-diffusion-labs/tree/2026
- 固定 commit 与文件清单：[UPSTREAM.md](../UPSTREAM.md)

CME 296 的第 1–4 讲用上面的课程索引。第 5–8 讲和 DDPM 时间轴在 [cme296](../cme296/README.md)，不另写一套 flow 代码。

## 辅助导航

- [术语与公式对照](GLOSSARY.md)
- [按时间预算的阅读顺序](READING-ROADMAP.md)
- [论文索引](../experiments/README.md)
- [三份 Lab 的分工](../assignments/README.md)
- [CME 296](../cme296/README.md)

## 笔记使用法

1. 先读摘要和速览卡，合上笔记默写速览卡里的公式。
2. 再读关键推导和深入推导，用速览卡里的数字自己算一遍。
3. 打开对应 Lab 之前，先按实现映射说出函数的输入形状。
4. 用易错点和自测题做输出。面试前只复习速览卡、[公式卡](../interview/FORMULAS.md) 和追问链。

## 校验

```bash
python notes/check_notes.py
python notes/check_notes.py --verbose
```

笔记是原创摘要。幻灯片和讲义的原文留在官方 PDF 里。
