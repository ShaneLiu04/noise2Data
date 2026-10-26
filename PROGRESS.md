# 学习进度

勾选的条目都链到对应的笔记、测试或实现。

## 准备

- [x] 课程地图、上游 commit、幻灯片快照（见 [UPSTREAM.md](UPSTREAM.md)）
- [x] 六讲中文笔记（速览卡、推导、追问链、自测、实测；`python notes/check_notes.py`）
- [x] 可口算恒等式的单元测试：`experiments/checks/test_core_identities.py`
- [x] Lab 1–3 官方 starter 快照（blob sha 与 commit `0a9f2e35` 一致，见 [UPSTREAM.md](UPSTREAM.md)）

## 实验（[toy suite](solutions/iap2026/toy-suite/README.md)）

- [x] 从头实现 `fmlab`：路径、速度场、CFM 训练、Euler / Heun / EM、CFG、masked 离散 flow，21 个测试
- [x] 积分器：误差阶、OU 方差、`√h` 与 `h` 的对比
- [x] Flow matching：两种数据、两种 schedule、步数扫描、Heun 按 NFE 比较
- [x] SDE：`σ` 扫描，以及三种系数写错的情况
- [x] CFG：`η × w` 网格，三个指标
- [x] 潜空间：64 维原空间对比 PCA 的 8 维和 2 维
- [x] 离散：步数对比相邻违规率
- [x] 数字已写回 [README](README.md)、[PORTFOLIO](interview/PORTFOLIO.md)、题库和笔记

## Lab 1（[实现](solutions/iap2026/lab1-odes-sdes/README.md)）

- [x] `lab1` 包：Euler / Heun / EM、Brownian、OU、GBM、高斯混合解析 score、Langevin、MALA、OU diffusion；16 个测试
- [x] 官方 notebook 填空并执行（`lab_one_solution.ipynb`，中文问答）
- [x] 309 个实验任务、14 张图：收敛阶、稳定域、Langevin 收敛、ULA 偏差、Kramers 亚稳态、score 成本、MALA、退火 Langevin、微型 diffusion（SDE / ODE × 网格）
- [x] 报告中的面试章节：推导速记、20 道问答、追问链、白板代码、静默 bug、开放问题
- [x] [Lab 1 报告](reports/lab1/lab1_report.pdf)与[面试向综述](reports/survey/survey.pdf)（LaTeX，77 篇引用）

## Lab 2（[实现](solutions/iap2026/lab2-flow-score/README.md)）

- [x] `lab2` 包：三种 schedule、Gaussian / 线性路径、GMM 下精确的边际速度与 score、CFM / CSM（`β²` 加权）、minibatch OT、ODE / SDE 采样；16 个测试
- [x] 官方 notebook 填空并执行（`lab_two_solution.ipynb`），修复 starter 的 `σ z₁z₂` 噪声 bug，单独训练的 score 网络与换算 score 对照精确 score
- [x] 前 39 个实验任务、8 张图：损失分解、各 `t` 的 score 误差、SDE 的 `σ` 与噪声 schedule、乘积噪声 bug、schedule 与少步数、OT 耦合、记忆与泛化
- [x] [Lab 2 报告](reports/lab2/lab2_report.pdf)（含面试章节），综述同步补充
- [x] 面试追问的三组实验（24 个任务）：一轮 reflow、宽度对记忆、按时间选择 score；写进报告、作品集故事 7–10 和题库 Q21–Q25
- [x] N × 宽度网格（36 个任务）：超额记忆由 N/宽度 决定；Lab 2 共 99 个任务、12 张图

## Lab 3（[实现](solutions/iap2026/lab3-dit-vae/README.md)）

- [x] `lab3` 包：Fourier 编码、patchify、MHA、DiT（adaLN-Zero / adaLN / 加性）、depatchify、VAE（残差块、注意力块、KL）、CFG 训练与采样、评测分类器；17 个测试
- [x] 官方 notebook 填空（`lab_three_solution.ipynb`）；仓库中为 CPU 冒烟执行
- [x] GMM 上的闭式 CFG：倾斜分布对照、guidance 区间、分量方差扫描与普适性推导
- [x] 36 个 GPU 训练任务：主模型 guidance / EMA / 步数与采样器，条件注入 × 2 种子与无位置编码，规模与 patch size，η，VAE 的 β 与潜通道，潜空间 DiT 的标准化与后验采样
- [x] [Lab 3 报告](reports/lab3/lab3_report.pdf)（含面试章节）；题库 Q26–Q35、作品集故事 11–12、公式卡同步补充

## 面试出口

- [x] [作品集](interview/PORTFOLIO.md)：十二个故事（toy suite 1–6、Lab 2 7–10、Lab 3 11–12），每个包括 20 秒版、STAR、配图和「不能推出」
- [x] [白板编码](interview/CODING.md)、[系统设计](interview/SYSTEM-DESIGN.md)、[模拟面试](interview/MOCK.md)、[论文](interview/PAPERS.md)
- [x] [公式卡](interview/FORMULAS.md)、[问答](interview/COURSE-QA.md)、[题库 Q1–Q35](interview/QUESTION-BANK.md)、[工程](interview/ENGINEERING.md)

## 还没做

- [ ] Lab 3：小训练集记忆实验（`mem` 族）与完整的 MNIST guidance 区间扫描重跑取回；GPU 上完整执行 notebook
- [ ] Lab 2：两个 score 头联合训练、损失权重随 `t` 变化；记忆转折点在深度、参数量和数据维数上是否仍由同一个比例决定（宽度已测，见 N × 宽度网格）
- [ ] 余弦 schedule 的优势在调整时间网格后是否还在
- [ ] 128 步时 SDE 略差于 ODE 的原因（对 score 换算做消融）
- [ ] 离散实验换成带注意力的后验网络
- [ ] Generator matching 作为 L2 与 L5 的共同语言，补一页对照
- [ ] 若课程页更新了幻灯片，按 `UPSTREAM.md` 的步骤重新下载，并修改笔记里依赖页码的句子
