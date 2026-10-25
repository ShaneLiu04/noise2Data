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
| `python make_figures.py` | 14 张图（PNG 和 PDF）以及 `artifacts/summary.json` |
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
| `latexmk -xelatex` | `lab2_report.pdf` 26 页，无未定义的引用 |
| `python run_experiments.py --workers 7 --only reflow,width,blend` | 24 个任务，264 s，无失败；日志 `artifacts_run_iv.log` |
| 结果与预期机制对照 | 高斯源一轮 reflow 后 1 步 SW2 0.150，与自身 128 步 0.148 一致，差于对真实数据做 OT 的 0.119；circles 源 128 步从 0.191 变到 0.222。N=64 时记忆比例随宽度从 0.073 升到 0.567，同一训练点上的 sliced W2 不随宽度变化。全程换算 score 的 MMD² 0.0104，全程用 score 网络 0.0024 |
