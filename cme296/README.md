# Stanford CME 296：Diffusion and Large Vision Models

Spring 2026，2 学分。授课人 Afshine Amidi、Shervine Amidi。课程页 [cme296.stanford.edu](https://cme296.stanford.edu/)。本目录与 Stanford 无隶属关系。

这门课没有作业。官方 FAQ 写明考核是两次闭卷考试，期中（2026-05-01）和期末（2026-06-08）各占一半。试卷留在课程站，索引见 [EXAMS.md](EXAMS.md)。公开的一页纸是授课人的 VIP cheatsheet，MIT 许可证，固定在 commit `a884e3c`：

https://github.com/afshinea/stanford-cme-296-diffusion-large-vision-models/blob/a884e3ccc0b605cf4bcd4c9b5b22eb8e922b4bb6/en/cheatsheet-diffusion-large-vision-models.pdf

## 和 6.S184 怎么放在同一个仓库

仓库只有一套实现：`solutions/`、`notes/`、`reports/`、`interview/`。CME 296 不另写一套 DiT 或 flow 代码。

| 放哪里 | 谁的 | 为什么不合并成一份笔记 |
| --- | --- | --- |
| `notes/lecture-01` … `lecture-05` | 两门课共用的数学 | 公式、测试和实验已经钉在 6.S184 的时间轴上 |
| `assignments/iap2026/` | 只有 6.S184 有编程作业 | CME 296 没有 starter |
| `solutions/cme296-labs/` | 自己设计的 CME 296 实验，不是作业 | 第 5–8 讲的蒸馏、偏好微调、文本条件、CLIPScore、REPA、LoRA、视频，CPU 小尺度 |
| `cme296/` | CME 296 的课表、记号对照、考试地图、第 5–8 讲 | 这四讲是训练生命周期、评测、视频和离散文本，6.S184 的三份 Lab 没覆盖 |
| `interview/` | 面试出口 | 数字只引用 `solutions/` 里跑过的实验 |

读 CME 296 的前四讲之前，先看 [NOTATION.md](NOTATION.md)。DDPM 把 `x0` 当成干净图，6.S184 把 `t=0` 当成噪声。同一条直线路径，两端的名字是反的。

## 八讲怎么读

| CME 296 | 日期 | 在本仓库读什么 |
| --- | --- | --- |
| 1 Diffusion / DDPM / DDIM | 04-03 | [记号](NOTATION.md) + [L1](../notes/lecture-01-flow-and-diffusion.md) |
| 2 Score 与 SDE | 04-10 | [L3-A](../notes/lecture-03a-score-matching.md) |
| 3 Flow matching | 04-17 | [L2](../notes/lecture-02-flow-matching.md) |
| 4 潜空间、CLIP、guidance | 04-24 | [L3-B](../notes/lecture-03b-classifier-free-guidance.md)、[L4](../notes/lecture-04-latent-architectures.md) |
| 5 U-Net、DiT、MM-DiT | 05-08 | [lecture-05](lecture-05-architectures.md)，数字在 Lab 3 |
| 6 训练生命周期 | 05-15 | [lecture-06](lecture-06-training.md) |
| 7 评测 | 05-22 | [lecture-07](lecture-07-evaluation.md) |
| 8 视频、编辑、离散文本 | 05-29 | [lecture-08](lecture-08-frontiers.md) + [L5](../notes/lecture-05-discrete-flow-matching.md) |

课表和幻灯片链接在 [SYLLABUS.md](SYLLABUS.md)。幻灯片不复制进 git：课程站是原文，这里是对照和已经量过的数字。

## 没有作业，用什么代替

| 代替物 | 在哪 | 做什么 |
| --- | --- | --- |
| 考试地图 | [EXAMS.md](EXAMS.md) | 每块考什么，先读哪份笔记，能引用哪些数 |
| 原创自测 | [SELF-TEST.md](SELF-TEST.md) | 两份 4×25 分的卷子，机制题后面接本仓库的实测 |
| 自己设计的实验 | [solutions/cme296-labs](../solutions/cme296-labs/README.md)、[报告](../reports/cme296-labs/cme296_labs_report.pdf) | 七个主题、62 个 CPU 任务：少步蒸馏、有精确目标的偏好微调、文本条件、CLIPScore、REPA、LoRA / DreamBooth、视频 |
| 时间分布与时间网格 | [Lab 2 第 13–14 节](../solutions/iap2026/lab2-flow-score/README.md) | 第 6 讲的 logit-normal 时间采样与 SD3 shift 网格，36 个 CPU 任务 |
| 面试出口 | [QUESTION-BANK](../interview/QUESTION-BANK.md) Q36–Q52、[MOCK](../interview/MOCK.md) D 套、[故事 13、14](../interview/PORTFOLIO.md) | 记号、架构、训练、评测、蒸馏、偏好、REPA、LoRA、CLIPScore、视频的追问 |

把两门课串成一条学习路线的计划在根目录 [CURRICULUM.md](../CURRICULUM.md)。
