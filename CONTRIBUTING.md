# 贡献指南

本仓库是个人学习仓库。材料按「官方快照」和「自己的笔记与实现」分开。

## 可以贡献

- 笔记的推导修正、口算检查和反例；
- 失效链接、上游 commit 变更说明；
- 论文和工具索引，必须写出来源和访问日期；
- 自己跑出来的实验卡片：命令、种子、曲线和失败原因。

## 不要贡献

- 上游 `solutions/lab_*_complete.ipynb` 的拷贝，或把其中的填空贴进 `solutions/`；
- 未标注来源的长段讲义、幻灯片文字或图片；
- 把官方 starter 直接改在 `assignments/` 里。starter 只读，实现放 `solutions/`。

## 提交前

1. 笔记结构遵循 `templates/lecture-note.md`；
2. `python notes/check_notes.py`；
3. `python -m pytest -q experiments/checks`；
4. 若更新了官方材料，改 `UPSTREAM.md` 里的 commit 和文件大小。
