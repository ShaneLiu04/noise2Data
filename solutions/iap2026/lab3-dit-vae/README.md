# Lab 3 — CFG、DiT、VAE 与潜空间 Flow Matching

官方题目在 `assignments/iap2026/starter/lab_three.ipynb`（只读）。本目录是自己的实现，没有参考官方解答。完整的分析见 [Lab 3 报告 PDF](../../../reports/lab3/lab3_report.pdf)（中文，含面试章节）。

| 文件 | 内容 |
| --- | --- |
| [`lab3/models.py`](lab3/models.py) | `FourierEncoder`、`Patchifier`、`MHA`、`DiffusionTransformerLayer`（adaLN-Zero / adaLN / 加性）、`DiffusionTransformer`、`Depatchifier`、`DiffusionTransformerFlowModel`；`ResidualBlock`、`AttnBlock`、`Encoder`、`Decoder`、`VAE` |
| [`lab3/flow.py`](lab3/flow.py) | 标签丢弃、CFG 损失、warmup + EMA 训练循环、`CFGField`（两路拼一个 batch）、Euler / Heun 采样 |
| [`lab3/evaluate.py`](lab3/evaluate.py) | 测试准确率 99.48% 的 MNIST 分类器；acc、FD（分类器特征，特征分解求矩阵平方根）、类内多样性、最近训练样本距离比 |
| [`tests/test_lab3.py`](tests/test_lab3.py) | 17 个测试：Fourier 编码、patchify 往返、注意力与 SDPA 一致、adaLN-Zero 初始为恒等、CFG 端点、VAE KL / NLL、Fréchet 距离、GMM 上的条件生成 |
| [`lab_three_solution.ipynb`](lab_three_solution.ipynb) | `build_notebook.py` 从 starter 生成并执行。仓库里的是 CPU 冒烟执行（`--steps-scale 0.001`，每个训练循环 20 步），用来证明全部单元能跑通；GPU 上以 starter 超参数完整执行的版本随实例中断没有取回，定量结果全部来自下面的实验脚本 |
| `gmm_experiments.py` | GMM 上的闭式 CFG：精确场 vs 倾斜分布 vs 训练网络；guidance 区间；分量方差扫描（CPU） |
| `run_experiments.py` | 全部 MNIST 实验（GPU）：22 个像素 DiT、6 个 VAE、8 个潜空间 DiT，小训练集记忆（两种容量 × 四个 N × 两个种子）、小模型步数、EMA 衰减 |
| `posthoc.py` / `make_figures.py` | 主模型上七个 guidance 区间与最近邻对照；16 张图与 [`artifacts/summary.json`](artifacts/summary.json) |

## 复现

```bash
cd solutions/iap2026/lab3-dit-vae
python -m pytest -q tests                      # 17 passed, ~8 s (CPU)
python gmm_experiments.py && python gmm_experiments.py --s-sweep     # CPU, ~3 min
python run_experiments.py --job prep           # MNIST 缓存 + 评测分类器
python run_experiments.py --family main cond patch scale eta --workers 9
python run_experiments.py --family vae ldm --workers 8
python run_experiments.py --family mem ema --workers 8 # 记忆、步数、EMA；已有 json 会跳过
python posthoc.py && python build_notebook.py && python make_figures.py
```

检查点写在 `checkpoints/`，不进 git；`posthoc.py` 需要 `checkpoints/main.pt`。`python run_experiments.py --list` 列出全部任务名。

GPU：主体任务在一张 RTX 6000D（85 GB）上，记忆、步数与 EMA 在一张 RTX PRO 6000 Blackwell（96 GB）上。多个任务作为独立进程共享，所以表里的耗时只能横向比较。评测固定 5000 张样本（每类 500）与噪声种子；5000 张真实测试图的 FD 是 3.44，这是该样本量下的下限。

## 实现上要对准的地方

- `w=1` 的 CFG 场等于单次条件前向，`w=0` 等于空标签前向（测试）。
- 嵌入表长度 `num_classes+1`，最后一行是空标签。
- Fourier 编码前把 `t` reshape 成 `b×1`，starter 会传 `b×1×1×1`。
- adaLN-Zero 的回归层零初始化，block 初始时是恒等；depatchify 的最后一层卷积也零初始化，初始速度为 0。
- VAE 的标量 `z_logvar` 要 `expand_as` 到潜变量形状再求和，否则 KL 少乘 2048。
- 潜空间训练时编码在 `no_grad` 下进行，VAE 冻结。
- starter 的 `MNISTSampler.sample` 每步逐张做 PIL 变换。共享 CPU 时 notebook 的 DiT 只有约 0.55 步/秒，缓存成张量后约 2.7 步/秒。notebook 里这个补丁单独成一个标注过的单元，不改变抽样分布。

## 结果

### 1. CFG 采到的不是倾斜分布（GMM，闭式）

![gmm](artifacts/figures/fig01_gmm_cfg.png)

三个分量 `N(μ_k, s²I)`，类 0，4000 个点。分量分离（`s=0.2`）时，`p(x|y)^w p(x)^{1−w}` 就是 `p(x|y)`，类内标准差比恒为 1.00。精确 CFG 场在 `w=3 / 8` 时是 0.71 / 0.62，并把模态往远离其他类的方向推 0.27 / 0.57。训练出来的 MLP 在 `w≤3` 时贴近精确场，`w=8` 时标准差比是 6.13：`w` 放大了网络在低密度区的误差。

![interval](artifacts/figures/fig12_interval.png)

只在 `t∈[lo,hi)` 内施加 guidance（`t=0` 是噪声）：`[0,0.5)` 等于全程（`w=3`：0.70 / 偏移 0.27），`[0.5,1)` 只剩 0.91 / 0.02，`[0.8,1)` 等于没加。

![universal](artifacts/figures/fig13_gmm_universal.png)

`s` 从 0.05 扫到 2：`s≤1.2` 时收缩曲线重合（`w=3` 为 0.70–0.71），偏移 / `s` 在所有 `s` 下重合（`w=3` 约 1.3）。guidance 项 `(1−t)/v_t · Σ π_k (μ_0−μ_k)` 只在后验未定的高噪声窗口里不为 0，那里 `v_t≈(1−t)²` 与 `s` 无关；之后条件流把偏差线性缩放到 `s`。倾斜分布则随 `s` 变化。推导见报告附录。

### 2. VAE：率失真与后验坍缩

![vae](artifacts/figures/fig10_vae.png)

| 设置 | 潜维数 | 测试 MSE | 率（nats/图） | 活跃维度 | 重建 FD | 先验样本 FD |
| --- | --- | --- | --- | --- | --- | --- |
| β=0.1 | 2048 | 0.005 | 1011 | 100% | 28.4 | 3184 |
| β=1 | 2048 | 0.014 | 272 | 100% | 31.3 | 2310 |
| β=10（starter） | 2048 | 0.212 | 32 | 62% | 227 | 1051 |
| β=100 | 2048 | 0.684 | 0.01 | 0% | 2942 | 2885 |
| β=10，16 通道 | 256 | 0.057 | 38 | 96% | 39.1 | 684 |
| β=10，4 通道 | 64 | 0.033 | 51 | 100% | 31.6 | 577 |

- `β=100` 是后验坍缩：活跃维度 0，重建的分类准确率 0.098。
- `β=10` 时编码均值的标准差只有 0.18，比噪声小 5 倍。
- 同一个 `β`，潜通道少反而重建好：后验方差是共享标量，KL 里 `−(D/2) log σ²` 的价格随潜维数 `D` 增长。`D=2048` 时模型几乎不缩小方差（`log σ²=−0.03`），`D=64` 时是 −1.59。

### 3. 潜空间 DiT：尺度决定成败

![ldm](artifacts/figures/fig11_ldm.png)

| 潜空间数据 | 最优 w | FD | acc | 无条件 FD |
| --- | --- | --- | --- | --- |
| β=10 原始均值（starter 配方） | — | 1037 | 0.099 | 1035 |
| β=10 后验样本 | — | 1128 | 0.093 | 1129 |
| β=10 逐通道标准化 | 2 | 47.4 | 0.997 | 147 |
| β=1 标准化 | 2 | 23.9 | 0.994 | 139 |
| β=0.1 标准化 | 2 | 21.3 | 0.975 | 265 |
| β=10 16 通道 标准化 | 1 | 16.4 | 0.935 | 52.5 |
| β=10 4 通道 标准化 | 1 | **7.8** | 0.961 | **36.4** |
| 像素 DiT（6 层基线） | 1 | 10.6 | 0.952 | 120 |

- 不标准化时网络忽略标签（准确率为随机水平，`w` 无影响）：信号标准差 0.18，目标 `z−ε` 的方差 97% 来自噪声。只加逐通道标准化，FD 从 1037 降到 47。
- 后验样本的噪声（`σ_z≈0.98`）是信号的 5 倍，学到的聚合后验几乎就是先验。
- 重建最好的潜空间（β=0.1）不是生成最好的；4 通道潜空间同时好重建、好建模。
- 重建 FD 不是生成 FD 的下限：β=10 标准化的生成 FD 47 低于其重建 FD 227。

### 4. 像素 DiT 主模型：FD 的上升几乎全部来自多样性收缩

starter 配置：`p=4`、8 层、`d=256`、9.66M 参数、0.85 GFLOPs，2 万步。

![training](artifacts/figures/fig02_training.png)

损失 2 万步时为 0.200，主要是与参数无关的下界，不反映样本质量。快照（`w=3`）：2500 步准确率 0.90，5000 步 1.00，之后 FD 只从 109 降到 91。

![grids](artifacts/figures/fig03_cfg_grids.png)

![sweep](artifacts/figures/fig04_cfg_sweep.png)

| w | 0 | 1 | 1.5 | 2 | 3 | 5 | 10 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| acc | 0.099 | 0.966 | 0.998 | 0.999 | 1.000 | 1.000 | 1.000 |
| FD | 43.5 | **4.93** | 21.5 | 45.9 | 86.2 | 140 | 227 |
| 类内多样性 | 1.92 | 1.02 | 0.89 | 0.83 | 0.78 | 0.73 | 0.68 |

- `w=1` 的 FD 只比真实数据下限 3.44 高 1.5。`w≥1` 时 FD 几乎是多样性的单调函数，与 GMM 上「CFG 收缩每个模态」一致。
- 不用 EMA：`w=1` 的 FD 为 18.5（EMA 的 3.7 倍）；`w=3` 时 78 对 86，差距被 guidance 掩盖。比较模型要看 `w=1`。
- 最近训练样本距离比从 `w=0` 的 1.12 降到 `w≥1.5` 的 0.65–0.74。小训练集实验说明这不是复制，见第 9 节。

### 5. 采样步数与采样器

![steps](artifacts/figures/fig05_steps.png)

- 1 步 Euler 的输出是 `(1−w)E[z] + wE[z|y]`，与噪声无关：每类所有样本一模一样（FD 477，准确率 1.00）。
- 同 NFE 下 Heun 更好：NFE 32 时 87.5 对 99.0，NFE 64 时 82.7 对 89.2；Heun 16 步追平 Euler 128 步。Heun 1 步失败（FD 1210）。

![trajectory](artifacts/figures/fig06_trajectory.png)

`t=0.4` 时形状已经确定，之后只是去噪和锐化。guidance 区间（`w=3`，主模型）给出直接证据：

| 只在该区间用 w=3 | FD | acc | 多样性 |
| --- | --- | --- | --- |
| 不用（w=1） | 4.93 | 0.966 | 1.02 |
| 全程 `[0,1)` | 86.2 | 1.000 | 0.78 |
| `[0,0.2)` | 81.4 | 1.000 | 0.78 |
| `[0.2,0.5)` | **7.97** | 0.992 | 0.94 |
| `[0.5,0.8)` | 4.87 | 0.969 | 1.01 |
| `[0.8,1)` | 4.92 | 0.966 | 1.02 |
| `[0,0.5)` | 83.9 | 1.000 | 0.78 |
| `[0.5,1)` | 4.89 | 0.970 | 1.01 |

`w=5` 的图案相同：最早区间 FD 134（全程 140），`[0.2,0.5)` 是 12.8 / 准确率 0.996 / 多样性 0.91，`t≥0.5` 的 FD 在 4.91–5.08，和 `w=1` 分不开。没有免费的区间。中间区间拿到全程 guidance 大约四分之三的准确率提升，而且只有 30% 的步要跑两次前向。

### 6. 条件注入与位置编码（6 层基线，1 万步，2 个种子）

![cond](artifacts/figures/fig07_conditioning.png)

| 方式 | 参数量 | FD（w=1） | acc（w=1） |
| --- | --- | --- | --- |
| adaLN-Zero | 7.30M | 9.97 / 10.60 | 0.949 / 0.952 |
| adaLN（随机初始化） | 7.30M | 9.64 / 10.78 | 0.952 / 0.955 |
| 加性 | 4.94M | 19.4 / 18.3 | 0.940 / 0.942 |
| adaLN-Zero，无位置编码 | 7.28M | 1709 | 0.108 |

- 调制的 FD 约为加性的一半；零初始化在 6 层、1 万步时测不出差别。
- 去掉位置编码完全失败：注意力与逐 token MLP 对排列等变，`t=0` 时所有 patch 都是 i.i.d. 噪声，网络不知道哪里该画笔画。

### 7. 规模与 patch size

![scaling](artifacts/figures/fig08_scaling.png)

- `p=4` 的 8 个模型：GFLOPs 从 0.058 到 2.82（49 倍），`w=1` 的 FD 从 277 单调降到 5.40。
- 三种 patch size 参数量相同（7.3M），GFLOPs 差 17 倍。`p=8`（FD 23.9）落在 `p=4` 的曲线上；`p=2`（2.83 GFLOPs，FD 7.72）在曲线上方，同样的计算量给 12 层 `d=384` 是 5.40。
- `w=3` 的 FD 与规模不单调（最小模型 87，基线 115），不能用来比较模型。

### 8. 标签丢弃率 η

![eta](artifacts/figures/fig09_eta.png)

`w=1` 的条件 FD：η≤0.2 时 9.2–9.5，0.35 时 10.3，0.8 时 16.0；无条件 FD 从 η=0.05 的 219 单调降到 0.8 的 79。η 在两个分支之间分配容量；`w=3` 时 η=0.05 的 FD 为 161，η=0.5 为 102。

### 9. 小训练集上的记忆

![mem](artifacts/figures/fig14_memorisation.png)

复制比例：生成样本到训练子集的距离，小于测试图到同一子集的中位距离的一半。测试图自己的基线随子集在 0.057–0.104。下表是两个种子。

| N | 100 | 300 | 1000 | 3000 |
| --- | --- | --- | --- | --- |
| L4 d128（1.25M） | 0.763, 0.780 | 0.092, 0.101 | 0.052, 0.061 | 0.056, 0.059 |
| L6 d256（7.3M） | 0.992, 0.994 | 0.832, 0.798 | 0.177, 0.180 | 0.080, 0.077 |

大模型的转折点更靠右，第二个种子没有把 `N=1000` 的 0.18 拉回基线 0.098。6 万张对这两个模型都在转折点之上，所以主模型 `w=1` 的最近邻比 0.78 是高密度区，不是复制。`N=100` 时两个模型的 FD 都在 65–70：复制并不等于 FD 低。小模型在 `N=1000` 时 FD 为 42.0 与 45.4，到 `N=3000` 升到 48.2 与 50.7：不复制也不等于分布已经对了。

### 10. 步数：复制和「像数字」一起出现

![steps](artifacts/figures/fig16_mem_steps.png)

只扫 4 层、宽度 128、种子 0。`N=100`：2500 步复制比例仍是 0（FD 1220），5000 步 0.131（FD 241，准确率 0.873），7500 步 0.539，10000 步 0.763。没有一个 FD 已经接近最终值、复制比例却还在基线 0.057 上的检查点。`N=1000` 到 10000 步复制比例 0.052，低于基线 0.098，FD 降到 42。

### 11. EMA 衰减要短于训练长度

![ema](artifacts/figures/fig15_ema.png)

同一 6 层、1 万步配方。`w=1` 的 FD：不用 EMA 25.67，衰减 0.9 为 17.90，0.99 为 11.30，0.999 为 9.97（这是已有的 `cond-adaln_zero-s0`，没有重训），0.9999 为 2303。0.9999 的半衰期约 6931 步，1 万步后初始化仍占 0.37，准确率 0.124。0.99 与 0.999 的差约 1.3，和这个架构两个种子的 FD 波动（0.6–1.1）同一量级。主模型 8 层、2 万步上，同一条训练的原始权重对 EMA 0.999 是 18.5 对 4.93，那是另一个模型。
