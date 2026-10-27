# 报告

作者 [ShaneLiu04](https://github.com/ShaneLiu04)。正文中文，术语保留英文。

| 目录 | PDF | 说明 |
| --- | --- | --- |
| `lab1/` | [lab1_report.pdf](lab1/lab1_report.pdf) | Lab 1 报告，26 页：实现、作业问答、19 张实验图（含 score 误差、熵网格、MALA 维度、噪声级）、面试材料一章、附录推导 |
| `lab2/` | [lab2_report.pdf](lab2/lab2_report.pdf) | Lab 2 报告，31 页：实现、作业问答与 starter 噪声 bug、16 张实验图（含 N×宽度、深度、训练步数、训练时间分布、采样网格）、面试材料一章、附录推导 |
| `lab3/` | [lab3_report.pdf](lab3/lab3_report.pdf) | Lab 3 报告，36 页：实现与 notebook、GMM 上 CFG 的闭式分析、像素 DiT、VAE、潜空间 DiT、完整 guidance 区间、小训练集记忆、步数与 EMA、面试材料一章、附录推导 |
| `cme296-labs/` | [cme296_labs_report.pdf](cme296-labs/cme296_labs_report.pdf) | CME 296 实验报告，18 页：蒸馏、偏好微调（ReFL / DPO / GRPO）、文本条件（词袋 / concat / 交叉注意力 / MM-DiT）、CLIPScore、REPA、LoRA 与先验保持、视频时空注意力，8 张图，面试视角一章 |
| `survey/` | [survey.pdf](survey/survey.pdf) | 面向面试的 flow matching 与扩散模型综述，IEEEtran 双栏 |

五份报告共用 [`references.bib`](references.bib)。图是由 `solutions/iap2026/lab1-odes-sdes/make_figures.py`、`solutions/iap2026/lab2-flow-score/make_figures.py`、`solutions/iap2026/lab3-dit-vae/make_figures.py`、`solutions/iap2026/toy-suite/make_figures.py` 和 `solutions/cme296-labs/make_figures.py` 直接导出的 PDF，数据都能追溯到对应目录下的 `artifacts/raw/`。

## 编译

需要 TeX Live（XeLaTeX、ctex、IEEEtran、tcolorbox、preprint、tex-gyre）。Windows 上用中文字体 `fontset=windows`。

```bash
cd reports/lab1   && latexmk -xelatex lab1_report.tex
cd reports/lab2   && latexmk -xelatex lab2_report.tex
cd reports/lab3   && latexmk -xelatex lab3_report.tex
cd reports/cme296-labs && latexmk -xelatex cme296_labs_report.tex
cd reports/survey && latexmk -xelatex survey.tex
```
