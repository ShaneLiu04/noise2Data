# 考试，没有作业

课程站和 FAQ 都写了：没有 homework。成绩来自两场各 90 分钟、各 100 分的闭卷考试，期中和期末各占一半。题目和官方解答不放进本仓库，避免把闭卷试卷变成一份可转发的题库。下面只记章节和该看哪份笔记。

| 考试 | 时间地点 | 试卷 | 解答 |
| --- | --- | --- | --- |
| 期中 | 2026-05-01，15:30–17:00，Thornton 110 | https://cme296.stanford.edu/exams/midterm.pdf | https://cme296.stanford.edu/exams/midterm-solutions.pdf |
| 期末 | 2026-06-08，19:00–20:30，370-370 | https://cme296.stanford.edu/exams/final.pdf | https://cme296.stanford.edu/exams/final-solutions.pdf |

选择和简答混在一起，答错不倒扣。每场四块，每块 25 分。

## 期中：前四讲

| 块 | 内容 | 先读 |
| --- | --- | --- |
| I Diffusion with DDPM | 前向是固定的高斯加噪，`x_t` 能从 `x0` 一次采样因为高斯对加法封闭；ELBO 把似然训练收成去噪回归；推理从噪声逐步去噪；DDIM 用确定性更新跳步 | [NOTATION](NOTATION.md)、[L1](../notes/lecture-01-flow-and-diffusion.md) |
| II Score and SDEs | score 是 `∇_x log p`，不是对参数的梯度；denoising score matching；多噪声级的 NCSN；反向 SDE 与概率流 ODE 边缘相同 | [L3-A](../notes/lecture-03a-score-matching.md) |
| III Flow matching | 学的是速度不是 score；推理解 `dx/dt=u_t`；CFM 用条件目标代替边缘目标；直线路径的条件速度是两端之差；rectified flow 把路径拉直 | [L2](../notes/lecture-02-flow-matching.md) |
| IV Multimodal guided generation | 像素空间又高维又不按语义编辑；VAE 是重建加 KL，KL 过强会后验坍缩；潜空间生成在冻结的 VAE 里训练再解码；CLIP 把配对拉近、非配对推开；CFG 不需要单独的带噪分类器 | [L3-B](../notes/lecture-03b-classifier-free-guidance.md)、[L4](../notes/lecture-04-latent-architectures.md) |

期中能引用的实测：Lab 3 里 `β=10` 的编码均值标准差 0.18，不标准化时潜空间 DiT 的 FD 是 1037、准确率 0.099；CFG 在 GMM 上 `w=3` 的类内标准差比是 0.71，倾斜分布是 1.00。分类器 FD 不是 Inception FID。

## 期末：后四讲

| 块 | 内容 | 先读 |
| --- | --- | --- |
| I Architectures | U-Net 的跳跃连接留下下采样路径的局部信息；DiT 把潜变量切成 patch token；更小的 patch 令牌更多、FLOPs 更高；adaLN 里门控、缩放、平移各管一件事；MM-DiT 用联合注意力让文本和图像 token 互相看见；RoPE 在注意力里编码相对位置 | [lecture-05](lecture-05-architectures.md) |
| II Training | 四段是预训练、后训练、按需微调、蒸馏；时间步要偏向难的噪声级；REPA 对齐预训练视觉特征；DreamBooth 用稀有 token 绑主体；LoRA 只训低秩适配器；蒸馏是为了更少的采样步 | [lecture-06](lecture-06-training.md) |
| III Evaluation | 要同时看美观和是否听提示；成对比较比绝对打分容易；Elo 考虑对手强度；FID 比的是特征分布；CLIPScore 会漏掉关系对调；MSE 会惩罚几个像素的平移；MLLM 评判先给证据再给分 | [lecture-07](lecture-07-evaluation.md) |
| IV Frontiers | 开源文生图的共同骨架是 flow、MM-DiT、VAE 潜空间和强文本编码；视频多了时间和一致性；编辑可以用视觉语言模型选操作，而不是整张重画；离散文本里「噪声」是掩码，推理是预测、提交、再掩码 | [lecture-08](lecture-08-frontiers.md)、[L5](../notes/lecture-05-discrete-flow-matching.md) |

期末第 II、III、IV 块在本仓库里没有 GPU 规模的实验，但每块都有一个 CPU 小尺度实验，见 [solutions/cme296-labs](../solutions/cme296-labs/README.md)：

- 第 II 块：时间步分布与时间网格（[Lab 2 第 13–14 节](../solutions/iap2026/lab2-flow-score/README.md)）、REPA、五种少步蒸馏、有精确目标的 ReFL / DPO / GRPO、LoRA 与先验保持。
- 第 III 块：玩具 CLIP 的对调测试，以及 Lab 2 里 SW2 0.331、precision 0.49 的「单一指标会骗人」。
- 第 IV 块：文本条件四种方式，以及帧间注意力对视频运动的影响。

这些都是 1–2.5M 参数的模型，考试里引用时说清楚尺度。

两份仿考试格式的原创自测在 [SELF-TEST.md](SELF-TEST.md)，答案只用本仓库的数字。
