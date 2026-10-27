# Lab 2 — Flow Matching 与 Score Matching

官方题目在 `assignments/iap2026/starter/lab_two.ipynb`（只读）。本目录是自己的实现，没有参考官方解答。

| 文件 | 内容 |
| --- | --- |
| [`lab2/core.py`](lab2/core.py) | 分布（Gaussian、GMM、checkerboard、circles、有限训练集）；sqrt / linear / cosine schedule；`GaussianPath`（条件量 + GMM 下精确的边际速度与 score + 速度→score 换算）；`LinearPath`；CFM / CSM 损失（可选 `β²` 加权、minibatch OT）；ODE / SDE 采样器 |
| [`lab2/metrics.py`](lab2/metrics.py) | RBF-MMD²（无偏，可为负）、sliced W2、模式占比 TV |
| [`tests/test_lab2.py`](tests/test_lab2.py) | 16 个测试：schedule 导数、条件 score 与 autograd 一致、精确边际场生成数据、CFM 下界、`σ=0` 时 SDE 等于 ODE、乘积噪声峰度为 9 等 |
| [`lab_two_solution.ipynb`](lab_two_solution.ipynb) | 由 `build_notebook.py` 从 starter 生成并执行：填空代码、starter bug 修复、中文问答、与精确 score 的数值对照；无报错，内嵌 11 张图 |
| `run_experiments.py` / `make_figures.py` | 219 个实验任务（原先 99 个，另有深度 48 个、训练步数 36 个、训练时间分布 24 个、采样时间网格 12 个）与 16 张图 |
| [`artifacts/summary.json`](artifacts/summary.json) | 所有图背后的汇总数字，原始 JSON 在 `artifacts/raw/` |
| [报告 PDF](../../../reports/lab2/lab2_report.pdf) | 31 页中文 LaTeX 报告：逐图讲解，另有一章面试材料（推导速记、问答、追问链、白板代码、静默 bug） |

## 复现

```bash
python -m pytest -q solutions/iap2026/lab2-flow-score/tests   # 16 passed, ~9 s
cd solutions/iap2026/lab2-flow-score
python build_notebook.py                  # 生成并执行 notebook
python run_experiments.py --workers 48    # 219 个任务（99 + 深度 48 + 步数 36 + t 分布 24 + 时间网格 12）-> artifacts/raw/<family>/
python run_experiments.py --only depth,nsteps --workers 48   # 只跑深度和步数这 84 个
python make_figures.py                    # PNG -> artifacts/figures/，PDF -> reports/lab2/figures/
```

全部在 CPU 上运行，每个 worker `torch.set_num_threads(1)`，种子写死，3 个种子。

## starter 里的静默 bug

Langevin flow SDE（cell 34、57）的扩散系数写成 `self.sigma * torch.randn_like(x)`，模拟器还会再乘一次 `√h·z`，于是每步噪声是 `σ√h·z₁z₂`。方差仍是 1，代码不报错；但峰度是 9 而不是 3。notebook 中改为 `torch.ones_like(x)`。下文第 4 节量了它的影响：只有 5 步时看得出来。

## 结果

评价指标的统计噪声：2000 个样本时 MMD² 约 1.1e-3；4000 个样本时两组真实 checkerboard 之间的 sliced W2 为 0.119 ± 0.027。落在噪声内的差别不下结论。

### 1. 路径长什么样

![paths](artifacts/figures/fig01_paths.png)

上排是同一个 `z` 的条件 ODE / SDE。常数 `σ=2.5` 的条件 SDE 终点离 `z` 的中位距离是 0.59，`σ_t = 2.5β_t` 时是 0.036：`t→1` 时噪声必须退出。

### 2. 损失 = 与 θ 无关的下界 + 真实误差

![loss](artifacts/figures/fig02_loss_decomposition.png)

| | 下界 | 末损失 | 真实误差（对精确 GMM 场） |
| --- | --- | --- | --- |
| flow matching | 19.56 | 19.64 | 0.113（占损失 0.58%） |
| score matching | 7.42 | 7.54 | 0.126 |

损失「几乎不降」时，真实误差其实降了 20 倍。右图：不加权 score matching 的小批量损失变异系数 1.94，`β²` 加权（即 ε-prediction）后 0.047。

### 3. score：直接学还是由速度换算

![per-t](artifacts/figures/fig03_per_t_error.png)

| t | 0.01 | 0.5 | 0.99 |
| --- | --- | --- | --- |
| CSM 不加权 | 0.128 | 0.199 | 0.329 |
| CSM `β²` 加权 | 0.071 | 0.084 | 0.167 |
| 由速度换算 | **0.0035** | 0.092 | 0.440 |

换算公式在 `t→0` 时把速度误差乘上 `α_t≈0`，所以很准；`t→1` 时分母趋于 1/2，而速度的量级（约 10）远大于 score（约 1.4），误差被放大。`t=0.01` 处速度的相对误差为 33：此时精确速度几乎相消，范数只有 0.013，这是指标的问题而不是网络的问题。

![fields](artifacts/figures/fig04_score_fields.png)

### 4. SDE 采样

![sde](artifacts/figures/fig05_sde_sampling.png)

- 精确场：所有 `σ` 都在噪声内，SDE 确实保持边际。
- 学到的场：ODE 为 0.0061，`σ=0.5` 时为 0.0032，`σ=3` 时为 0.012。少量噪声纠正速度误差，太多噪声放大 score 误差。
- `σ_t = σβ_t` 更稳健：`σ=3` 时 0.0056，常数 `σ` 为 0.0121。
- 乘积噪声 bug：5 步时 MMD² 0.0055 对 0.0025，20 步以上不可分辨。`k` 步累加的峰度是 `3 + 6/k`，中心极限定理把它抹平了。

### 5. schedule 与少步数

![schedules](artifacts/figures/fig06_schedules.png)

| Euler 步数 | 1 | 8 | 128 |
| --- | --- | --- | --- |
| cosine | **1.75** | **0.27** | 0.158 |
| sqrt | 2.30 | 0.39 | 0.129 |
| linear（CondOT） | 2.78 | 0.48 | 0.155 |

（sliced W2，噪声下限 0.119。）1 步的排序可以直接算：`t=0` 时后验就是先验，`u_0(x) = α̇₀ z̄ + (β̇₀/β₀) x`，1 步后 linear 全部坍缩到 `z̄`，sqrt 剩 `x₀/2`，cosine 保留 `x₀`。条件路径是直线，不代表少步数最好。precision（落在黑格的比例）则是 linear 最高（32 步 0.891）。

### 6. 独立耦合与 minibatch OT

![coupling](artifacts/figures/fig07_coupling.png)

| 源 → checkerboard | CFM 末损失 | 直线度 | 1 步 sliced W2 | 训练时间 |
| --- | --- | --- | --- | --- |
| 高斯，独立 | 8.49 | 1.062 | 2.74 | 47 s |
| 高斯，OT | **0.12** | **1.00007** | **0.119** | 904 s |
| circles，独立 | 22.6 | 3.19 | 2.01 | 45 s |
| circles，OT | **0.26** | **1.0008** | **0.130** | 373 s |

OT 让条件速度几乎由 `x` 决定，损失下界随之消失，1 步就到噪声下限。OT 并没有降低流映射的传输代价：独立配对代价 18.5，独立耦合学到的流映射 7.26，OT 7.54，批内 OT 7.39。收益在直线度。

### 7. 记忆与泛化

![memo](artifacts/figures/fig08_memorisation.png)

| 训练集大小 N | 16 | 64 | 256 | 1024 |
| --- | --- | --- | --- | --- |
| 网络：离训练点 < 0.1 的比例 | 0.927 | 0.435 | 0.235 | 0.471 |
| 新鲜样本基线 | 0.009 | 0.037 | 0.144 | 0.467 |
| CFM 精确最优解 | 1.0 | 1.0 | 1.0 | 1.0 |

CFM 在经验分布上的最优解 100% 记忆训练集；网络在 `N=1024` 时与基线不可区分。泛化来自网络和训练过程，不来自目标函数。记忆比例随训练步数持续上升（`N=16`：0.13 → 0.93）。

### 8. 一轮 reflow：追上的是自己的多步

![reflow](artifacts/figures/fig09_reflow.png)

每轮 6000 步。绿线是第 6 节的 minibatch OT（8000 步，配对来自真实数据）。

| | 直线度 | 1 步 SW2 | 128 步 SW2 |
| --- | --- | --- | --- |
| 高斯，独立 | 1.052 | 2.69 | 0.136 |
| 高斯，一轮 reflow | 1.000 | 0.150 | 0.148 |
| circles，独立 | 3.11 | 1.97 | 0.191 |
| circles，一轮 reflow | 1.0005 | 0.222 | 0.223 |

reflow 的第二轮拟合第一轮生成的分布，所以上限是第一轮的多步误差，不是数据。circles 上少步变好、多步变差。传输代价不变（高斯源 7.69 对 7.66）。

### 9. 宽度只改变记忆

![width](artifacts/figures/fig10_width.png)

N=64，8000 步。记忆比例：宽 16 为 0.073，宽 256 为 0.567（精确最优解是 1，新鲜数据 0.035）。同一组 64 个点上，sliced W2 不随宽度变化（seed 0 全程 0.55–0.57）；换一组点，三条曲线可以差 0.4。

### 10. 换算 score 不能用到数据端

![gate](artifacts/figures/fig11_score_gate.png)

σ=2、300 步。全程换算 score 的 MMD² 是 0.0104，全程用 β² 加权的 score 网络是 0.0024，只在 t<0.25 换算是 0.0020。后两个的差在 2000 样本的噪声（约 0.001）里。σ_t=σβ_t 时，全程换算的代价降到 0.0055。

### 11. 记忆由「训练集大小 / 宽度」决定

![nwidth](artifacts/figures/fig12_nwidth.png)

N ∈ {16, 64, 256, 1024} × 宽度 ∈ {16, 64, 256}，3 个种子，8000 步（36 个任务，8 核约 6.5 分钟）。超额记忆 = 网络的记忆比例减去新鲜样本的基线。按 N/宽度 作图后四条曲线重合：N/宽度 = 1/16 时 0.958，1/4 时 0.55–0.66，1 时 0.11–0.17，4 时 0.02–0.04，≥16 时 ≤0。sliced W2 只由 N 决定：N=16 约 1.08，N=1024 为 0.19–0.24，几乎不随宽度变化。

```bash
python run_experiments.py --workers 8 --only nwidth
```

### 12. 深度和训练步数

![depth](artifacts/figures/fig13_depth.png)

宽度固定 64。`N=16` 时深度 1/2/4/8 的记忆比例是 0.03/0.19/0.66/0.82（基线 0.008）。`N=1024` 时四条都在基线 0.47 以下。超额记忆为正的点，按 `N/参数量` 大致落在一条下降曲线上。记住 16 个点并不降低 sliced W2，它一直在 1.05 上下。

![steps](artifacts/figures/fig14_steps.png)

4 层、宽 64。`N=16` 从 500 步的 0.02 升到 16000 步的 0.86，W2 仍约 1.05。`N=256` 训到 16000 步也只有 0.21（基线 0.14）。多出来的步数在小训练集上买到的是记忆。

```bash
python run_experiments.py --only depth,nsteps --workers 48
```

### 13. 训练时 `t` 怎么抽（CME 296 第 6 讲）

![tdist](artifacts/figures/fig15_tdist.png)

SD3 把训练时间从均匀改成 logit-normal，`t = sigmoid(m + s·n)`。这里用第 6 节的设置（高斯源、独立耦合、直线路径、4×100 MLP、batch 512），只改 `t` 的分布，两档训练长度，3 个种子，共 24 个任务，8 核 128 秒。本仓库 `t=0` 是噪声，所以 `m=−1` 偏噪声端，`m=+1` 偏数据端。均匀、8000 步那一行复现了第 6 节：1 步 2.74、直线度 1.062、末损失 8.49。

| 训练 8000 步 | 8 步 SW2 | 128 步 SW2 | 128 步 precision | 直线度 |
| --- | --- | --- | --- | --- |
| 均匀 | 0.446 | 0.135 | 0.877 | 1.062 |
| logit-normal(0, 1) | 0.374 | **0.133** | 0.904 | 1.040 |
| logit-normal(−1, 1)，偏噪声端 | 0.404 | 0.181 | 0.869 | 1.048 |
| logit-normal(+1, 1)，偏数据端 | **0.264** | 0.174 | **0.919** | 1.015 |

| 训练 1000 步 | 1 步 SW2 | 8 步 SW2 | 128 步 SW2 | 128 步 precision |
| --- | --- | --- | --- | --- |
| 均匀 | 2.58 | 0.480 | **0.194** | 0.703 |
| logit-normal(0, 1) | 1.52 | **0.222** | 0.321 | 0.747 |
| logit-normal(+1, 1)，偏数据端 | **0.331** | 0.813 | 0.960 | 0.477 |

（sliced W2 的噪声下限 0.119。）四条结论：

- 训练充分时，logit-normal(0, 1) 和均匀的 SW2 打平，precision 高 0.027。训练短时它在 8 步上把 SW2 从 0.48 降到 0.22，但 128 步反而变差（0.321 对 0.194）。一个解释是中间先学好、两端还没学到，多步时端点误差逐步累积；这一点没有单独验证。
- 抽得少的一端误差变大。图 (b) 是每个 `t` 上的损失减去均匀的：偏数据端在 `t=0.02` 高 1.57，偏噪声端在 `t=0.98` 高 0.48。
- 偏数据端时两个指标分歧：precision 最高（0.919），SW2 却比均匀差（0.174 对 0.135）。样本更集中在黑格内部，覆盖变差，和 CFG 的取舍同一类现象。
- 训练 1000 步、偏数据端时，1 步 SW2 是 0.331，看起来比任何设置都好，但 precision 只有 0.49，等于在 `[−5,5]²` 上均匀撒点。样本是一团范围对、没有棋盘结构的点。只看 SW2 会被骗。

末损失在不同 `t` 分布之间不可比：损失下界本身随 `t` 变化（图 (b) 未减之前，`t=0.02` 约 17，`t=0.98` 约 2），换分布就换了加权。

不能推出：二维上没有分辨率，所以测不到 SD3 的分辨率平移；采样器是均匀网格的 Euler，没有与训练分布配套的时间网格；也不能说明大模型上 logit-normal 的收益大小。

```bash
python run_experiments.py --only tdist --workers 8
python make_figures.py fig_tdist      # 只重画这一张，并合并进 summary.json
```

### 14. 采样时间网格：训练分布的分位点不是好网格

![tgrid](artifacts/figures/fig16_tgrid.png)

第 13 节留下一个问题：训练用 logit-normal，采样还用均匀网格。这里固定训练好的模型（均匀或 logit-normal(0, 1)，1000 / 8000 步，3 个种子），只换 Euler 的时间网格，2 到 32 步，共 12 个任务，8 核 110 秒。四种网格：

- 均匀；
- logit-normal(0, 1) 的分位点（"配套网格"，在 `t=0.5` 附近密）；
- SD3 的 shift `s=3`：对 `u=1−t` 做 `u' = s·u / (1 + (s−1)·u)`，在噪声端密；
- 同一 shift 取 `s=1/3`，在数据端密，作为对照。

8000 步、3 个种子的 SW2（括号里是 precision）：

| 训练 | 网格 | 2 步 | 4 步 | 8 步 | 16 步 | 32 步 |
| --- | --- | --- | --- | --- | --- | --- |
| 均匀 | 均匀 | 1.834 (0.77) | 0.871 | 0.446 | 0.248 | 0.166 |
| 均匀 | logit-normal 分位点 | 1.834 | 1.107 | 0.640 | 0.375 | 0.238 |
| 均匀 | shift 3，噪声端密 | **1.273** (0.52) | **0.651** | **0.341** | **0.203** | **0.152** |
| 均匀 | shift 1/3，数据端密 | 2.472 | 1.846 | 0.972 | 0.485 | 0.265 |
| logit-normal(0, 1) | 均匀 | 1.461 | 0.700 | 0.374 | 0.211 | 0.150 |
| logit-normal(0, 1) | logit-normal 分位点 | 1.461 | 0.846 | 0.483 | 0.288 | 0.194 |
| logit-normal(0, 1) | shift 3，噪声端密 | **1.139** (0.50) | **0.581** | **0.301** | **0.181** | **0.141** |
| logit-normal(0, 1) | shift 1/3，数据端密 | 2.082 | 1.457 | 0.745 | 0.388 | 0.220 |

（2 步时 logit-normal 分位点就是 {0, 0.5, 1}，与均匀网格相同。）三条结论：

- **"与训练分布配套"的网格反而更差**：两种训练下，分位点网格在 4–32 步都比均匀差 25–45%。训练密度回答"哪里难学"，网格密度回答"离散误差在哪里产生"，两个问题答案不同。
- **噪声端密的 shift 3 最好**：8 步 SW2 0.341 对 0.446（均匀训练），0.301 对 0.374（logit-normal 训练）；两项改动叠加后比均匀训练加均匀网格低 33%。数据端密的网格最差。说明一阶 Euler 的离散误差主要产生在噪声端，与 SD3 的 shift 方向一致；为什么是噪声端（例如轨迹曲率的分布），这里没有单独测。
- **少步时 SW2 和 precision 再次分歧**：2 步时 shift 3 的 SW2 低 30%，precision 却从 0.77 掉到 0.52。噪声端多走两小步，最后一步就得一步跨到数据，样本分布的范围对了，但落不进黑格。

训练 1000 步时结论一样（均匀训练，8 步：均匀网格 0.480，shift 3 0.387），只是差距变小，因为此时误差主要来自网络本身而不是离散化。logit-normal 训练、1000 步时 16 → 32 步 SW2 变差（0.247 → 0.284），四种网格都一样，说明是第 13 节里端点没学好的问题，与网格无关。

不能推出：二维上测不到分辨率依赖的 shift（SD3 按分辨率调 `s`），也没有比较 DPM-Solver 这类高阶求解器；这里只说明一阶 Euler 下，网格应该跟着轨迹曲率走，而不是跟着训练分布走。

```bash
python run_experiments.py --only tgrid --workers 8
python make_figures.py fig_tgrid
```
