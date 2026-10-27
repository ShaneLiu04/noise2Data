# Official upstream snapshot

本仓库的原始课程材料来自 2026 年 IAP 的公开课程页和实验仓库。原创笔记不替代讲义。

| 项 | 值 |
| --- | --- |
| 课程 | MIT 6.S184 / 6.S975，Generative AI with Stochastic Differential Equations |
| 课程页 | https://diffusion.csail.mit.edu/2026/index.html |
| 讲义 | Peter Holderrieth, Ezra Erives, arXiv:2506.02070 |
| 讲义 PDF | https://diffusion.csail.mit.edu/2026/docs/lecture_notes.pdf |
| 实验仓库 | https://github.com/eje24/iap-diffusion-labs |
| 分支 | `2026` |
| 固定 commit | `0a9f2e35fae086510d9d507f024abdcf4511ec74` |
| commit 日期 | 2026-03-16 |
| commit 说明 | Add VAE + latent diffusion model training |
| 同步日期 | 2026-10-25 |
| 课堂仓库 | https://github.com/eje24/iap-diffusion-class/ |

## 已经放进本仓库的官方文件

```text
slides/iap2026/20260120_Lecture_01.pdf
slides/iap2026/20260122_Lecture_02.pdf
slides/iap2026/20260123_Lecture_03.pdf          （Lecture 3-A 与 3-B 共用）
slides/iap2026/20260128_Lecture_04_edited.pdf
slides/iap2026/20260130_Lecture_05.pdf
assignments/iap2026/starter/lab_one.ipynb       （48604 字节，blob `4fb3cf32`）
assignments/iap2026/starter/lab_two.ipynb       （110393 字节，blob `55561f41`）
assignments/iap2026/starter/lab_three.ipynb     （471333 字节，blob `76b825f9`）
```

幻灯片从课程页直接下载。三份 Lab 都是该 commit 的 starter：文件大小与 git blob sha 一致，笔记本里仍是 `Fill me in!`，不是上游 `solutions/lab_*_complete.ipynb`。starter 放在 `assignments/`，不在这里改。

本机 `github.com:443` 和常见镜像超时。Lab 2 与 Lab 3 经 GitHub contents/blob API 取出 base64 后解码。官方完整解答不放进 `solutions/`。

## 核对用的 blob

三份 starter 在该 commit 的大小：

| 文件 | blob sha | 大小 |
| --- | --- | --- |
| `labs/lab_one.ipynb` | `4fb3cf32b048595fd3d495007325585a635bc21a` | 48604 |
| `labs/lab_two.ipynb` | `55561f414c4853de7d9348cb43105b100d2d43b4` | 110393 |
| `labs/lab_three.ipynb` | `76b825f9101712ab962be773aa1c3ec05c718b51` | 471333 |

## 课程地图

| 讲 | 日期 | 幻灯片 | 实验 |
| --- | --- | --- | --- |
| 1 Flow and Diffusion | 2026-01-20 | Lecture 01 | Lab 1 ODE / SDE |
| 2 Flow Matching | 2026-01-22 | Lecture 02 | Lab 2 |
| 3-A Score Matching | 2026-01-23 | Lecture 03 | Lab 2 |
| 3-B Classifier-free Guidance | 2026-01-23 | Lecture 03 | Lab 3 |
| 4 Latent Spaces and Architectures | 2026-01-28 | Lecture 04 | Lab 3 |
| 5 Discrete Diffusion / Discrete Flow Matching | 2026-01-30 | Lecture 05 | 讲义延伸，三份 lab 不覆盖 |

时间约定按这门课的 flow 约定：`t=0` 是噪声，`t=1` 是数据。扩散文献里常见的「`t=0` 是数据」要先换轴再对公式。

## Stanford CME 296

| 项 | 值 |
| --- | --- |
| 课程 | CME 296，Diffusion and Large Vision Models，Spring 2026 |
| 课程页 | https://cme296.stanford.edu/ |
| 授课人 | Afshine Amidi，Shervine Amidi |
| 作业 | 无。期中 2026-05-01，期末 2026-06-08，各占成绩一半 |
| 同步日期 | 2026-10-27 |
| 本地入口 | [cme296/README.md](cme296/README.md) |
| Cheatsheet | https://github.com/afshinea/stanford-cme-296-diffusion-large-vision-models |
| Cheatsheet commit | `a884e3ccc0b605cf4bcd4c9b5b22eb8e922b4bb6`（2026-04-03，MIT License） |

幻灯片和试卷留在课程站，URL 写在 [cme296/SYLLABUS.md](cme296/SYLLABUS.md) 和 [cme296/EXAMS.md](cme296/EXAMS.md)。不把闭卷试卷复制进 git。前四讲的公式用本仓库已有的 6.S184 笔记；第 5–8 讲的笔记在 `cme296/`。

## 版权

幻灯片版权归授课人与 MIT。实验仓库是 MIT License。本仓库原创笔记、索引和脚本也用 MIT License，见根目录 `LICENSE`。引用讲义：

```text
@misc{flowsanddiffusions2026,
  author        = {Peter Holderrieth and Ezra Erives},
  title         = {Introduction to Flow Matching and Diffusion Models},
  year          = {2026},
  url           = {https://diffusion.csail.mit.edu/},
  eprint        = {2506.02070},
  archivePrefix = {arXiv}
}
```
