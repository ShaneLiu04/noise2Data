# 校验

2026-10-25 建立仓库时做过的检查：

| 检查 | 结果 |
| --- | --- |
| 五份幻灯片可从课程页下载，`pypdf` 能抽出标题页 | Lecture 01–05 标题与课程页一致 |
| Lecture 05 共 42 页，主题是 CTMC 与 discrete flow matching | 笔记 L5 按抽出的页标题写，公式按幻灯片给出的速率性质推导 |
| 三份 Lab starter | 字节数 48604 / 110393 / 471333，git blob sha 分别为 `4fb3cf32`、`55561f41`、`76b825f9`；内容仍是 `Fill me in!` |
| `python notes/check_notes.py` | 见最近一次运行输出 |
| `python -m pytest -q experiments/checks` | 见最近一次运行输出 |
| Lab 2 / Lab 3 获取方式 | 本机 `github.com:443` 超时；经 GitHub blob API 解码后写入 `assignments/` |

幻灯片标题页上的年份有一处写成 2025（Lecture 05 写 Jan 30, 2025）。文件名是 `20260130`，课程页是 2026。笔记日期以文件名和课程页为准。

## Toy suite（2026-10-25）

| 检查 | 结果 |
| --- | --- |
| `python -m pytest -q solutions/iap2026/toy-suite/tests` | 21 个测试通过 |
| `python run_experiments.py`（完整网格） | 37 个任务，8 进程，1160 s，无失败；日志在 `artifacts/run_full.log` |
| `python make_figures.py` | 7 张图；`summary.json` 中 `contains_quick_runs` 为 false |
| 结果与理论对照 | 1 步 Euler 的 SW2 为 1.111，理论 1.15；OU 方差与离散理论相差不到 0.01；独立 token 违规率 0.665，理论 0.667 |
| `scripts/check-repo.ps1` | 检查必需文件、starter 字节数、7 张图，并拒绝 quick 结果 |

这些检查确认的是玩具实验的数字和方向，不是官方 Lab notebook 的训练曲线。

## Lab 1（2026-10-25，本地 CPU）

| 检查 | 结果 |
| --- | --- |
| `python -m pytest -q solutions/iap2026/lab1-odes-sdes/tests` | 16 个测试通过 |
| `python build_notebook.py` | notebook 用 nbclient 执行完成，无报错；数值核对单元的误差为 2.4e-7 和 4.8e-7 |
| `python run_experiments.py` | 120 个任务，8 进程，292 s；日志 `artifacts_run.log` |
| `python run_experiments.py --only mala,annealed,reverse_diffusion` | 189 个扩展任务，8 进程，99 s；日志 `artifacts_run_ext.log` |
| `python make_figures.py` | 15 张图（PNG 和 PDF）以及 `artifacts/summary.json` |
| 结果与理论对照 | OU 在 `θh=1.95` 时方差 20.16（理论 20）；ULA 模式内 RMS 与理论相差 2% 以内；Kramers 斜率 0.466（理论 0.5）；MALA 的 RMS 在 `h≤1.6` 时为 0.735–0.754（真值 0.75）；退火与反向 diffusion 的权重 TV 降到 0.01–0.03（统计下限约 0.017） |
| `latexmk -xelatex` | `lab1_report.pdf` 24 页；`survey.pdf` 现为 9 页（补入 Lab 2 的 reflow 段落后重编），无未定义的引用 |

## Lab 2（2026-10-25，本地 CPU）

| 检查 | 结果 |
| --- | --- |
| `python -m pytest -q solutions/iap2026/lab2-flow-score/tests` | 16 个测试通过，约 9 s |
| `python build_notebook.py` | 80 个单元，无报错，内嵌 11 张图；对照精确 score 的相对误差：score matching 0.230 / 0.309 / 0.361，速度换算 0.045 / 0.081 / 0.344（`t`=0.1 / 0.5 / 0.9）；日志 `nb_build.log` |
| `python run_experiments.py --workers 7` | 39 个任务，1066 s，无失败；日志 `artifacts_run.log` |
| `python make_figures.py` | 8 张图（PNG 和 PDF）以及 `artifacts/summary.json` |
| 结果与理论对照 | 损失 − 下界与真实误差的相对差 ≤ 0.51%；精确场下 SDE 的 MMD² 都在 2000 样本噪声（1.1e-3）内；1 步 Euler 的 schedule 排序与 `u_0` 的闭式预测一致；OT 1 步 SW2 0.119 等于数据对数据的下限 0.119 |
| `latexmk -xelatex` | `lab2_report.pdf` 27 页（含 N×宽度 一节），无未定义的引用 |
| `python run_experiments.py --workers 7 --only reflow,width,blend` | 24 个任务，264 s，无失败；日志 `artifacts_run_iv.log` |
| 结果与预期机制对照（追问实验） | 高斯源一轮 reflow 后 1 步 SW2 0.150，与自身 128 步 0.148 一致，差于对真实数据做 OT 的 0.119；circles 源 128 步从 0.191 变到 0.222。N=64 时记忆比例随宽度从 0.073 升到 0.567，同一训练点上的 sliced W2 不随宽度变化。全程换算 score 的 MMD² 0.0104，全程用 score 网络 0.0024 |
| `python run_experiments.py --workers 8 --only nwidth` | 36 个任务（N × 宽度 × 3 种子），约 6.5 分钟；日志 `artifacts_run_nwidth.log` |

## Lab 3（2026-10-25 至 26，AutoDL 一张 RTX 6000D + 本地 CPU）

| 检查 | 结果 |
| --- | --- |
| `python -m pytest -q solutions/iap2026/lab3-dit-vae/tests` | 17 个测试通过（CPU） |
| `python gmm_experiments.py` / `--s-sweep` | 本地 CPU；精确 CFG 场与倾斜分布对照、guidance 区间、7 个分量方差，写入 `artifacts/raw/gmm.json` |
| `python run_experiments.py --family main cond patch scale eta` | 22 个像素 DiT，GPU 上并行；`cond-adaln-s0` 与 `cond-adaln_zero-s0` 在评测时因共享显存 OOM，训练已完成，用 `LAB3_EVAL_ONLY=1` 从检查点重新评测成功；之后评测加入分批与 OOM 减半重试。日志 `pool_dit.log`、`pool_evalonly.log`、`logs/` |
| `python run_experiments.py --family vae ldm` | 6 个 VAE、8 个潜空间 DiT，无失败；日志 `pool_vae_ldm.log` |
| 评测器 | 分类器测试准确率 99.48%；5000 张真实测试图对训练集特征的 FD 为 3.44（该样本量下的下限）；1 步 Euler 的输出与 `(1−w)E[z]+wE[z\|y]` 的闭式预测一致（每类样本完全相同） |
| `python make_figures.py` | 13 张图（PNG 和 PDF）以及 `artifacts/summary.json` |
| `python build_notebook.py --steps-scale 0.001` | 本地 CPU 冒烟执行：83 个单元，38 个代码单元全部执行，无报错，内嵌 8 张图，约 7.6 分钟；日志 `nb_build.log` |
| `latexmk -xelatex` | `lab3_report.pdf` 32 页，无未定义的引用；`survey.pdf` 重编为 9 页 |
| `scripts/run-all-tests.ps1` / `check-repo.ps1` | 81 个测试通过；仓库结构检查通过；Markdown 相对链接 0 个失效 |
| 全库一致性核对（无服务器，本地） | 文中 Lab 3 数字逐项对照 `artifacts/raw/*.json`（η、patch、无位置编码、潜空间标准化、最近邻比）；更正了任务计数（Lab 2 为 99，CPU 共 445）、把二维上「η 不敏感」与 MNIST 结果分开、`w≥1.5` 的最近邻比改为 0.65–0.74、删去「MNIST 上不记忆」的断言、补全 Lab 3 复现命令（`--s-sweep`、`mem`、检查点路径）。重编 `lab2_report.pdf` 27 页、`lab3_report.pdf` 32 页、`survey.pdf` 9 页，无未定义的引用；81 个测试、`check_notes.py`、`check-repo.ps1`、链接扫描全部通过 |
| 后续实验（RTX PRO 6000 Blackwell，208 核，2026-10-26） | Lab 1 `run_followups.py` 297 个任务。Lab 2 深度 48 个、步数 36 个。Lab 3：L6 记忆、完整 `posthoc.json`、记忆的第二个种子 8 个、EMA 衰减 4 个、小模型步数 8 个，全部 `[ok]`。GPU 任务合计 64 个（36 个主体 + 28 个后续）。重编后 Lab 1 仍为 26 页、Lab 2 仍为 28 页、Lab 3 为 36 页、综述仍为 9 页 |
| CME 296 第 6 讲的时间分布实验（本机 CPU，8 核，2026-10-27） | Lab 2 `run_experiments.py --only tdist --workers 8`：24 个任务，128 秒，全部完成；均匀、8000 步一组与 `coupling_gauss_indep` 一致（1 步 SW2 2.74、直线度 1.062、末损失 8.49）。`make_figures.py fig_tdist` 只重画 fig15 并合并进 `summary.json`，其余键不变。`lab2_report.pdf` 重编为 29 页、`survey.pdf` 仍为 9 页，无未定义的引用。不需要 GPU，没有启动 AutoDL |
| CME 296 第 6 讲的采样网格实验（本机 CPU，8 核，2026-10-27） | Lab 2 `run_experiments.py --only tgrid --workers 8`：12 个任务，全部完成。`make_figures.py fig_tgrid` 只重画 fig16。`lab2_report.pdf` 重编为 31 页 |
| 未完成 | GPU 上以完整步数执行的 notebook 没有取回。图像上匹配参数量的深度对宽度没有做 |

## CME 296 实验（2026-10-27，本地 CPU，8 核 32 GB）

AutoDL 不可达，全部在本机 CPU 上跑，没有启动云实例。

| 检查 | 结果 |
| --- | --- |
| `python -m pytest -q solutions/cme296-labs/tests` | 10 个测试通过 |
| `python run_2d.py --workers 8` | 39 个任务（蒸馏 5 种 + 偏好 8 种，3 个种子），330 秒，无失败；日志 `artifacts/run_2d.log` |
| `python run_image.py --workers 4 --threads 2` | 23 个任务，合计约 3 小时；8 个进程会 OOM（BrokenProcessPool），改为 4×2。文本与视频先以 4000 步训练，FD 约 900，判为欠训练，改为 1 万步、EMA 0.998 重跑（7942 秒），4000 步的结果移到 `artifacts/raw_4k/`，不引用。日志 `artifacts/run_image.log` |
| 评测器 | Lab 3 分类器测试准确率 0.995；REPA 编码器单独训练（种子 1，准确率 0.994）；真实图像 FD 下限 26.9（REPA 设置）、半画布 FD 4.3（文本设置） |
| `python make_figures.py` | 8 张图（PNG 和 PDF）以及 `artifacts/summary.json` |
| `latexmk -xelatex cme296_labs_report.tex` | 18 页，无未定义的引用 |
| 未完成 | 文本条件的参数量没有对齐（MM-DiT 参数约为其他的两倍）；文本、视频、LoRA 只有 1 个种子 |
