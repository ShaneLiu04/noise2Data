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
