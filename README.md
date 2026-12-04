# Noise2Data：面向面试的扩散与流匹配

<p align="center">
  <img src="assets/mit-6s184-cover.jpg" alt="Noise2Data · MIT 6.S184 × Stanford CME 296 · 面向面试的扩散与大视觉模型" width="100%">
</p>

这个仓库把 MIT 6.S184（Flow Matching and Diffusion Models）和 Stanford CME 296（Diffusion and Large Vision Models）放在一套实现里，目标是面试：公式能当场推，代码能白板写，成本能口算，每个结论都能说出「我量过多少」和「这个数不能推出什么」。

两门课分工明确。6.S184 提供统一的数学框架和三份编程作业，本仓库的全部实测都来自它们。CME 296 没有作业，它补上 DDPM 记号、架构、训练生命周期、评测和视频。本仓库用笔记、考试地图、原创自测，以及一组自己设计的 [CME 296 实验](solutions/cme296-labs/README.md)（蒸馏、偏好微调、文本条件、CLIPScore、REPA、LoRA、视频）来接住它。两门课的时间轴相反，读之前先看 [cme296/NOTATION.md](cme296/NOTATION.md)。

材料来自 MIT IAP 2026 的 6.S184 / 6.S975（Peter Holderrieth, Ezra Erives, Ron Shprints）和 Stanford Spring 2026 的 CME 296（Afshine Amidi, Shervine Amidi）。本仓库与两校及课程团队无隶属关系。`assignments/` 只放 6.S184 官方 starter 的快照，解答从头写，不依赖官方解答。

| 规模 | 数量 |
| --- | --- |
| 课程 | 6.S184 L1–L5 + CME 296 八讲，合成 [九个模块](CURRICULUM.md) |
| 实验 | CPU 924 个任务（Lab 1 606、Lab 2 219、toy suite 37、CME 296 实验 62），GPU 64 个（Lab 3），多种子 |
| 测试 | 91 个（`scripts/run-all-tests.ps1`） |
| 报告 | 3 份 Lab 报告（26 / 31 / 36 页）+ 1 份 CME 296 实验报告（18 页）+ 1 篇 9 页综述（77 篇引用） |
| 面试 | 14 个作品故事、52 道追问、4 套计时模拟、2 份仿考试自测 |

## 从哪里开始

| 你的目标 | 打开 |
| --- | --- |
| 两周后面试，要一条完整路线 | [CURRICULUM.md](CURRICULUM.md)：九个模块，每个都有读、跑、记、讲、完成标准 |
| 只有一个周末 | 下面的「开口的五句」和 [PORTFOLIO](interview/PORTFOLIO.md) 的 20 秒版，然后计时做一套 [MOCK](interview/MOCK.md) |
| 系统学两门课 | [notes/](notes/README.md)（6.S184 L1–L5）和 [cme296/](cme296/README.md)（CME 296 八讲的读法） |
| 看实验和原始数字 | [Lab 1](solutions/iap2026/lab1-odes-sdes/README.md)、[Lab 2](solutions/iap2026/lab2-flow-score/README.md)、[Lab 3](solutions/iap2026/lab3-dit-vae/README.md)、[toy suite](solutions/iap2026/toy-suite/README.md)、[CME 296 实验](solutions/cme296-labs/README.md) |
| 准备 CME 296 的闭卷考试 | [EXAMS](cme296/EXAMS.md) 和 [SELF-TEST](cme296/SELF-TEST.md) |

## 课程地图

| 模块 | 6.S184 | CME 296 | 实验 | 一个要记住的数 |
| --- | --- | --- | --- | --- |
| M1 ODE、SDE 与采样器 | L1 | 1、2 | Lab 1 | NFE 32：Heun-ODE 0.0032，反向 SDE 0.031 |
| M2 Flow matching | L2 | 3 | Lab 2 | 损失下界 19.56，末损失 19.64，真实误差只有 0.113 |
| M3 Score 与 SDE 采样 | L3-A | 2 | Lab 2 | `β²` 加权让小批量损失变异系数 1.94 → 0.047 |
| M4 条件生成与 CFG | L3-B | 4 | Lab 3 | `w=3`：准确率 1.000，FD 4.93 → 86 |
| M5 VAE 与潜空间 | L4 | 4 | Lab 3 | 潜变量不标准化 FD 1037，标准化后 47.4 |
| M6 架构与规模 | L4 | 5 | Lab 3、CME 296 实验 | 同参数量 `p=8/4/2` FD 23.9 / 10.6 / 7.72；词序正确率：词袋 0.152，MM-DiT 0.885 |
| M7 训练生命周期 | — | 6 | Lab 2、CME 296 实验 | 不加约束的 ReFL 把 92% 的样本推出数据；REPA 同步数 FD 524 → 358 |
| M8 评测 | — | 7 | Lab 2、3、CME 296 实验 | 词袋 CLIP 给左右靠猜的生成器 73.3 分，懂词序的给 41.1 |
| M9 离散与视频 | L5 | 8 | toy suite、CME 296 实验 | 逐帧视频模型单帧 FD 最好，运动正确率 0 |

每个模块的完整清单（读哪份笔记、跑哪条命令、讲哪个故事、哪道题的错答要能指出来）在 [CURRICULUM.md](CURRICULUM.md)。CME 296 第 5–8 讲的七个主题都有 CPU 小尺度实验，见下面「CME 296 实验」一节；规模只有 1–2.5M 参数，只说明方向。

## 自己量出来的六个数

toy suite：37 个任务，3 个种子，CPU 上 19 分钟跑完。完整表格在 [RESULTS.md](solutions/iap2026/toy-suite/RESULTS.md)，讲法在 [PORTFOLIO](interview/PORTFOLIO.md)。

![steps](solutions/iap2026/toy-suite/artifacts/figures/fig1_steps_vs_quality.png)

| 结论 | 数字（SW2 越低越好） | 讲法 |
| --- | --- | --- |
| 边缘场是弯的，1 步 Euler 把样本都送到数据均值 | 棋盘：1 步 1.111，4 步 0.260，128 步 0.043；底噪 0.037 | [故事 2](interview/PORTFOLIO.md) |
| 按网络评估次数对齐比较，Heun 更好，但不是处处都更好 | 16 NFE：棋盘上 Heun 0.046 对 Euler 0.073；八高斯环上 0.098 对 0.096 | [故事 2](interview/PORTFOLIO.md) |
| CFG 用多样性换取类别贴合度 | `w=1` 时到 `p(x\|y)` 的距离 0.036；`w=2` 时类内标准差只剩真值的 0.57 | [故事 3](interview/PORTFOLIO.md) |
| 训练时不丢标签，CFG 就失效 | `w=2`：`η=0` 为 1.402，`η=0.2` 为 0.308 | [故事 3](interview/PORTFOLIO.md) |
| SDE 系数写错一位不报错，只是样本变差 | 128 步、`σ=2`：正确 0.056，`σ²` 代替 `σ²/2` 为 0.190，`h` 代替 `√h` 为 0.527 | [故事 6](interview/PORTFOLIO.md) |
| 离散并行解码：每步揭开的 token 越多，相邻冲突越多 | 1 步违规率 0.665（理论 4/6），步数每翻倍约减半，64 步 0.013 | [故事 5](interview/PORTFOLIO.md) |

![cfg](solutions/iap2026/toy-suite/artifacts/figures/fig4_cfg_tradeoff.png)

这些都是二维或小维度玩具上的结果，能迁移的只有方向，不能迁移绝对值。每条的「不能推出」写在 [toy suite README](solutions/iap2026/toy-suite/README.md) 的最后一节。

## Lab 1：ODE / SDE 与 Langevin

[Lab 1 实现](solutions/iap2026/lab1-odes-sdes/README.md)包括 16 个测试、一份已执行的 notebook、606 个实验任务（309 个主体实验和 297 个后续任务）和 19 张图，另有一份 [26 页报告](reports/lab1/lab1_report.pdf)。后续实验回答了四个原先开放的问题：score 缩水 10% 之后 SDE 胜过 Heun；按后验熵放步只在步数不够时有用；MALA 接受率在 `d^{-1/3}` 缩放下从 d=32 开始重合；各向同性高斯上看不到噪声级的维度效应。

![orders](solutions/iap2026/lab1-odes-sdes/artifacts/figures/fig03_orders.png)

| 结论 | 数字 |
| --- | --- |
| EM 的 strong 阶取决于噪声类型 | GBM（乘性）strong 0.546、weak 0.90；OU（加性）strong 1.04 |
| 显式 EM 有稳定边界 | OU 在 `θh=1.95` 时方差 20.16（理论 20），`θh=2.05` 时 6e9 |
| 未修正的 Langevin（ULA）有偏，跑多久都不消失 | 模式内 RMS 从 0.733 升到 0.919，理论 0.751 到 0.934 |
| Langevin 跨模式慢 | 逃逸时间从 6.0 到 269，`log τ`–`a²` 斜率 0.466，Kramers 理论 0.5 |
| MALA 消除 ULA 的偏差 | `h=1.6`：ULA 的 RMS 1.254，MALA 0.754（真值 0.75），接受率 0.50 |
| 加步数救不了多峰权重，退火可以 | 普通 Langevin 的 TV 从 300 到 10⁴ 步都是 0.363；10 级退火 1000 步降到 0.023 |
| OU 加精确 score 就是 diffusion | 等 NFE（32）时 Heun-ODE 0.0032，反向 SDE 0.031；等步数时 SDE 优于 Euler-ODE |

![meta](solutions/iap2026/lab1-odes-sdes/artifacts/figures/fig08_metastability.png)

![reverse](solutions/iap2026/lab1-odes-sdes/artifacts/figures/fig13_reverse_diffusion.png)

## Lab 2：Flow Matching 与 Score Matching

[Lab 2 实现](solutions/iap2026/lab2-flow-score/README.md)包括 16 个测试、一份已执行的 notebook（修复了 starter 中一个不报错的噪声 bug）、219 个实验任务和 16 张图，另有一份 [31 页报告](reports/lab2/lab2_report.pdf)。参照系是 GMM 下精确的边际速度与 score，所以能把损失拆成「下界 + 真实误差」，把网络误差和采样器误差分开。最后两组实验对应 CME 296 第 6 讲：只改训练时间 `t` 的分布，比较均匀和 logit-normal；再只改采样时间网格。

![loss](solutions/iap2026/lab2-flow-score/artifacts/figures/fig02_loss_decomposition.png)

| 结论 | 数字 |
| --- | --- |
| CFM 损失 = 与 θ 无关的下界 + 真实误差 | 下界 19.56，末损失 19.64，真实误差 0.113（占 0.58%） |
| score matching 要按 `β²` 加权（即 ε-prediction） | 小批量损失变异系数 1.94 → 0.047；score 误差降 2–3 倍 |
| 速度换算的 score 在 `t→0` 很准，`t→1` 被放大 | `t=0.01`：0.0035；`t=0.99`：0.44 |
| SDE 的 `σ` 有最优值，噪声要随 `β_t` 退出 | ODE 0.0061，`σ=0.5` 0.0032，`σ=3` 常数 0.012 / `σβ_t` 0.0056（MMD²） |
| starter 的 `σ z₁z₂` 噪声 bug 被中心极限定理掩盖 | 5 步时 MMD² 翻倍，20 步以上不可见 |
| minibatch OT 去掉损失下界、拉直轨迹 | 损失 8.49 → 0.12；直线度 1.062 → 1.00007；1 步 SW2 2.74 → 0.119（噪声下限） |
| CFM 的最优解记忆训练集，网络不一定 | 精确最优解 100% 记忆；网络 `N=16` 时 92.7%，`N=1024` 时与基线相同 |
| 一轮 reflow 追上的是自己的多步 | 高斯源 1 步 SW2 2.69 → 0.150，该模型 128 步是 0.136；circles 源 128 步 0.191 → 0.222 |
| 超额记忆只由 N/宽度 决定 | 4 个 N × 3 个宽度 × 3 个种子：N/宽度 = 1/16 时 0.958，1 时 0.11–0.17，≥16 时 ≤0 |
| 换算 score 不能用到数据端 | 全程换算 MMD² 0.0104，全程用 score 网络 0.0024 |
| logit-normal 时间采样的收益取决于训练预算 | 训 1000 步：8 步 SW2 0.480 → 0.222；训 8000 步：128 步 0.135 对 0.133，打平 |
| `t` 偏向一端，另一端变差，指标还会分歧 | 偏数据端：precision 0.919 最高，SW2 0.174 更差；训 1000 步时 SW2 0.331 而 precision 0.49 |
| 采样网格不该照搬训练分布，噪声端加密最好 | logit-normal 分位点网格比均匀差 25–45%；SD3 shift `s=3` 8 步 0.341 对 0.446，与 ln0 训练叠加 0.301 对 0.374；2 步时 precision 0.77 → 0.52 |

![coupling](solutions/iap2026/lab2-flow-score/artifacts/figures/fig07_coupling.png)

![tdist](solutions/iap2026/lab2-flow-score/artifacts/figures/fig15_tdist.png)

![tgrid](solutions/iap2026/lab2-flow-score/artifacts/figures/fig16_tgrid.png)

## Lab 3：CFG、DiT、VAE 与潜空间 Flow Matching

[Lab 3 实现](solutions/iap2026/lab3-dit-vae/README.md)包括 17 个测试、在 CPU 上以缩减步数跑通全部单元的 notebook、GMM 上的闭式 CFG 实验、36 个主体 GPU 训练任务（22 个像素 DiT、6 个 VAE、8 个潜空间 DiT），以及 28 个后续任务（小训练集记忆、小模型步数、EMA 衰减）。16 张图，另有一份 [36 页报告](reports/lab3/lab3_report.pdf)。图像指标用一个测试准确率 99.48% 的 MNIST 分类器：类别准确率、分类器特征上的 FD（不是 Inception FID，真实数据下限 3.44）、类内多样性、最近训练样本距离比。

![gmm](solutions/iap2026/lab3-dit-vae/artifacts/figures/fig01_gmm_cfg.png)

| 结论 | 数字 |
| --- | --- |
| CFG 采到的不是 `p(x\|y)^w p(x)^{1−w}` | GMM 分量分离时倾斜分布就是 `p(x\|y)`（类内标准差比 1.00）；CFG 在 `w=3` 时 0.71，并把模态推离其他类 |
| guidance 的代价来自高噪声区间 | MNIST `w=3`：只在 `t<0.2` 用 guidance 时 FD 81.4（全程 86.2）；只在 `[0.2,0.5)` 用时 FD 7.97、准确率 0.992 |
| `w>1` 的 FD 几乎全部来自多样性收缩 | 主模型 `w=1` FD 4.93，`w=3` 时 86，多样性 1.02 → 0.78 |
| EMA 有用，但衰减必须短于训练长度 | 主模型 `w=1`：FD 18.5 → 4.93。6 层、1 万步：不用 EMA 25.7，0.999 为 9.97，0.9999 为 2303 |
| 同 NFE 下 Heun 更好，1 步时失败 | NFE 64：82.7 对 89.2；Heun 1 步 FD 1210 |
| 调制优于加性，零初始化在 6 层时测不出差别；没有位置编码就不能生成 | FD 10.3 / 10.2 / 18.9；无位置编码 1709 |
| FD 随 GFLOPs 单调下降，参数量不是合适的规模变量 | 0.058 → 2.82 GFLOPs，FD 277 → 5.40；参数相同的三种 patch size FD 差 3 倍 |
| 同一 `β` 下潜通道越少重建越好 | 共享标量后验方差，KL 价格随潜维数增长：128 通道 MSE 0.212，4 通道 0.033 |
| 潜变量不标准化，潜空间 DiT 忽略标签 | FD 1037、准确率 0.099；逐通道标准化后 47.4；4 通道潜空间 7.8 |
| 小训练集上的复制区由容量决定 | 1.25M 参数在 N=300 离开复制区，7.3M 要到 N=3000，两个种子一致 |

![sweep](solutions/iap2026/lab3-dit-vae/artifacts/figures/fig04_cfg_sweep.png)

![scaling](solutions/iap2026/lab3-dit-vae/artifacts/figures/fig08_scaling.png)

![ldm](solutions/iap2026/lab3-dit-vae/artifacts/figures/fig11_ldm.png)

## CME 296 实验：后半门课的七个主题

[CME 296 实验](solutions/cme296-labs/README.md)是本仓库自己设计的，没有对应的官方作业：二维上 39 个任务（蒸馏、偏好微调，3 个种子，8 核 330 秒），MNIST 上 23 个任务（文本条件、CLIPScore、REPA、LoRA、视频，1–2.5M 参数，CPU 约 3 小时），10 个测试、8 张图，另有一份 [18 页报告](reports/cme296-labs/cme296_labs_report.pdf)。图像评测用 Lab 3 的分类器（测试准确率 0.995）。大多数图像实验只有 1 个种子，差别小于约 10% 的不下结论。

| 主题 | 结论 | 数字 |
| --- | --- | --- |
| 蒸馏 | 五种方法的上限都是教师 | 1 步 SW2：直接蒸馏 0.149（教师 128 步 0.149），渐进 0.162，reflow 0.152，一致性 0.191 且步数越多越差（8 步 0.250） |
| 偏好微调 | 目标是 `p_ref·exp(r/β)`；多样性下降是正常的，离开数据才是 hacking | ReFL 不加约束 92% 出界、reward 5e6；加正则后到 β=4 目标 SW2 0.113。GRPO：KL 0 和 0.01 都发散，0.1 时 precision 0.778 |
| DPO | 确定性偏好对应无穷大的 Bradley–Terry 尺度，`β_DPO` 只调速度 | `β=1` 出界 58%，`β=10` precision 0.871，`β=100` 几乎不动 |
| 文本条件 | 词序要靠 token 级交互 | 「a 在左 b 在右」的正确率：词袋 0.152，concat 0.587，交叉注意力 0.689，MM-DiT 0.885（参数多一倍，未对齐） |
| CLIPScore | 文本塔不懂词序，分数就测不出词序 | 词袋 CLIP 对「37」「73」100% 打平，给词袋生成器 73.3 分；懂词序的 CLIP 给 41.1 |
| REPA | 对齐中间特征，同步数下更快收敛 | 4000 步：FD 524 → 358，准确率 0.669 → 0.799，每步时间 +22% |
| LoRA | 省的是可训参数，不是遗忘 | 学会新数字 9 后旧类准确率：全量 0.90 → 0.22，LoRA r=1（13.7k 参数）→ 0.22；加先验保持后 0.87–0.88 |
| 视频 | 时间注意力买的是一致性，不是单帧质量 | 逐帧模型单帧 FD 293 最好，运动正确率 0；joint 时空注意力 FD 521，运动正确率 1.000，warp 误差 0.031 |

![prefs](solutions/cme296-labs/artifacts/figures/fig02_prefs_frontier.png)

![text](solutions/cme296-labs/artifacts/figures/fig04_text.png)

![video](solutions/cme296-labs/artifacts/figures/fig08_video.png)

这些数只说明方向：二维和 MNIST 上的 1–2.5M 参数模型，reward 是解析的，CLIP 是自己训的玩具。每条的「不能推出」在 [README](solutions/cme296-labs/README.md) 的最后一节。

## CME 296：没有作业，怎么学

| 材料 | 做什么 |
| --- | --- |
| [README](cme296/README.md)、[SYLLABUS](cme296/SYLLABUS.md) | 八讲的日期、幻灯片链接，以及每讲在本仓库读哪份笔记 |
| [NOTATION](cme296/NOTATION.md) | DDPM、6.S184、SD3 三套时间轴的对照，score 与 ε 的换算 |
| [第 5 讲](cme296/lecture-05-architectures.md) … [第 8 讲](cme296/lecture-08-frontiers.md) | 架构、训练生命周期、评测、前沿的原创笔记，机制和本仓库的实测分开写 |
| [EXAMS](cme296/EXAMS.md) | 期中、期末每块考什么，先读什么，能引用哪些数。试卷只放链接 |
| [SELF-TEST](cme296/SELF-TEST.md) | 两份仿考试格式（4 块 × 25 分）的原创卷子，答案只用本仓库的数字 |

第 1–4 讲和 6.S184 是同一套数学，直接读 `notes/`。第 6 讲的 `t` 分布和采样网格在 Lab 2 第 13、14 节；第 5–8 讲其余主题在 [CME 296 实验](solutions/cme296-labs/README.md)。CFG 蒸馏、学出来的 reward 模型、真实 CLIP 和长视频仍然只讲机制。

## 五份 LaTeX 报告

| 报告 | 内容 |
| --- | --- |
| [Lab 1 报告](reports/lab1/lab1_report.pdf) | 中文，26 页：实现、作业问答、19 张图逐图讲解、面试材料一章、附录推导 |
| [Lab 2 报告](reports/lab2/lab2_report.pdf) | 中文，31 页：实现、作业问答与 starter bug、16 张图逐图讲解（含训练时间分布与采样网格）、面试材料一章、附录推导 |
| [Lab 3 报告](reports/lab3/lab3_report.pdf) | 中文，36 页：15 个编程题、GMM 上 CFG 的闭式分析、像素 DiT / VAE / 潜空间 DiT、小训练集记忆、步数与 EMA、面试材料一章 |
| [CME 296 实验报告](reports/cme296-labs/cme296_labs_report.pdf) | 中文，18 页：蒸馏、偏好微调、文本条件、CLIPScore、REPA、LoRA、视频七组实验，8 张图，面试视角一章 |
| [面试向知识综述](reports/survey/survey.pdf) | IEEE 双栏，9 页，77 篇引用：从 SDE、flow matching、score、CFG、潜空间、快速采样、离散生成、评测到工程排错 |

源文件和编译方法见 [`reports/`](reports/README.md)。

## 开口的五句

推导在笔记里，口算在 [公式卡](interview/FORMULAS.md)。

| 模块 | 开口 | 笔记 | 检查 |
| --- | --- | --- | --- |
| 采样 | 网络输出的是速度。Euler 在常数速度上的终点就是 `v`。SDE 多一项 `σ √h ε`，`h=0.01` 时 `√h=0.1`。 | [L1](notes/lecture-01-flow-and-diffusion.md) | `test_euler_constant_velocity_is_exact` |
| 训练 | 回归条件速度，梯度对准的是边缘速度。直线路径 `α=t, β=1−t` 的条件速度是 `z−ε`。`z=2, ε=0, t=0.5` 时速度是 2。 | [L2](notes/lecture-02-flow-matching.md) | `test_linear_path_velocity_matches_closed_form` |
| Score | 条件 score 是 `−ε/β`。`β=0.5, ε=1` 时是 `−2`。SDE 的漂移比 flow 多 `(σ²/2) score`。 | [L3-A](notes/lecture-03a-score-matching.md) | `test_gaussian_conditional_score` |
| 条件 | `ũ=(1−w)u_∅+w u_y`。`w=1` 时回到条件场。`u_y=3, u_∅=1, w=2` 得到 5。 | [L3-B](notes/lecture-03b-classifier-free-guidance.md) | `test_cfg_linear_combination` |
| 离散 | 速率矩阵每行和为 0。`α=t` 时错误 token 的跳转速率是 `1/(1−t)`，`t=0.9` 时是 10，还没跳的概率是 0.1。 | [L5](notes/lecture-05-discrete-flow-matching.md) | `test_discrete_mixture_rate_and_survival` |

再补两句 CME 296 的：DDPM 的 `x_0` 是干净数据，本仓库的 `t=0` 是噪声，读图先翻轴；`1024²` 的图在 `f=8`、`p=2` 时是 4096 个 token，像素空间同样的 patch 是 262144 个。

## 按岗位准备

| 岗位 | 先讲 | 再写 | 再答 |
| --- | --- | --- | --- |
| 算法 | 故事 2、3、7 | [CODING](interview/CODING.md) 第 1、4 节 | [MOCK](interview/MOCK.md) A 套 |
| 系统 / 推理 | 故事 4、6 | [SYSTEM-DESIGN](interview/SYSTEM-DESIGN.md) 成本乘积 | MOCK B 套 |
| 研究 | 故事 5、8、9，以及每条的「不能推出」 | [PAPERS](interview/PAPERS.md) | MOCK C 套 |
| 多模态 / 文生图 | 故事 11–14 | [QUESTION-BANK](interview/QUESTION-BANK.md) Q36–Q52 | MOCK D 套、[SELF-TEST](cme296/SELF-TEST.md) 卷二 |

每个故事练三个长度：20 秒、90 秒（STAR）、5 分钟（加图和追问）。回答固定三句：机制是什么，我量到多少，这个数不能推出什么。

## 复现

```bash
python notes/check_notes.py
python -m pytest -q experiments/checks solutions/iap2026/toy-suite/tests solutions/iap2026/lab1-odes-sdes/tests solutions/iap2026/lab2-flow-score/tests solutions/iap2026/lab3-dit-vae/tests solutions/cme296-labs/tests
cd solutions/iap2026/lab2-flow-score
python run_experiments.py --only tdist,tgrid --workers 8   # CME 296 第 6 讲的实验，8 核约 4 分钟
python make_figures.py fig_tdist fig_tgrid
cd ../../cme296-labs
python run_2d.py                                   # 蒸馏与偏好微调，8 核 330 秒
python run_image.py --workers 4 --threads 2       # 图像实验，CPU 约 3 小时
python make_figures.py
```

各 Lab 的完整命令在各自的 README。Windows 上可以直接运行 `scripts/run-all-tests.ps1` 和 `scripts/check-repo.ps1`；后者检查必需文件、starter 快照大小、`--quick` 冒烟结果没有混进汇总，以及 `cme296/` 里没有复制进来的 PDF。每次实验的硬件和日期记在 [VERIFICATION.md](VERIFICATION.md)。封面和 [`assets/xiaohongshu/`](assets/xiaohongshu/) 里的九张分享图由 `python scripts/cover/render.py` 生成，右侧轨迹是精确边缘速度场的 Euler 解，卡片上的数字都取自本 README。

## 材料放在哪

| 要找什么 | 打开 |
| --- | --- |
| 分阶段的学习与面试路线 | [CURRICULUM.md](CURRICULUM.md) |
| 作品集、白板代码、系统设计、模拟面试、题库 | [`interview/`](interview/README.md) |
| 6.S184 每讲的推导 | [`notes/`](notes/README.md)，L1 到 L5 |
| CME 296 的课表、记号、考试地图、第 5–8 讲、自测 | [`cme296/`](cme296/README.md) |
| toy suite 实现与实验 | [`solutions/iap2026/toy-suite/`](solutions/iap2026/toy-suite/README.md) |
| Lab 1 / 2 / 3 实现与实验 | [`lab1-odes-sdes/`](solutions/iap2026/lab1-odes-sdes/README.md)、[`lab2-flow-score/`](solutions/iap2026/lab2-flow-score/README.md)、[`lab3-dit-vae/`](solutions/iap2026/lab3-dit-vae/README.md) |
| CME 296 后半门课的实验 | [`solutions/cme296-labs/`](solutions/cme296-labs/README.md) |
| LaTeX 报告与综述 | [`reports/`](reports/README.md) |
| 6.S184 官方 starter（只读） | [`assignments/`](assignments/README.md) |
| 6.S184 幻灯片 | [`slides/iap2026/`](slides/iap2026/) |
| 上游 commit 与许可 | [UPSTREAM.md](UPSTREAM.md) |
| 进度与验证记录 | [PROGRESS.md](PROGRESS.md)、[VERIFICATION.md](VERIFICATION.md) |
| 论文索引 | [`experiments/`](experiments/README.md) |

三份 Lab starter 都在 `assignments/iap2026/starter/`，对应上游 commit `0a9f2e35fae086510d9d507f024abdcf4511ec74`。官方完整解答不放进本仓库。CME 296 的幻灯片和试卷只放链接。

作者：[ShaneLiu04](https://github.com/ShaneLiu04)
