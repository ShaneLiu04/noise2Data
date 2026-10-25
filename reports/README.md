# 报告

作者 [ShaneLiu04](https://github.com/ShaneLiu04)。正文中文，术语保留英文。

| 目录 | PDF | 说明 |
| --- | --- | --- |
| `lab1/` | [lab1_report.pdf](lab1/lab1_report.pdf) | Lab 1 报告，24 页：实现、作业问答、14 张实验图、面试材料一章（两分钟讲法、推导速记、20 道问答、追问链、白板代码、静默 bug、开放问题）、附录推导 |
| `lab2/` | [lab2_report.pdf](lab2/lab2_report.pdf) | Lab 2 报告，27 页：实现、作业问答与 starter 噪声 bug、12 张实验图（损失分解、score 来源、SDE 采样、schedule、OT 耦合、记忆、reflow、宽度、score 门限、N×宽度）、面试材料一章、附录推导 |
| `lab3/` | [lab3_report.pdf](lab3/lab3_report.pdf) | Lab 3 报告，32 页：实现与 notebook、GMM 上 CFG 的闭式分析（倾斜分布对照、guidance 区间、普适性推导）、像素 DiT（guidance、EMA、采样器、条件注入、位置编码、规模、η、MNIST guidance 区间）、VAE 率失真、潜空间 DiT、面试材料一章、附录推导 |
| `survey/` | [survey.pdf](survey/survey.pdf) | 面向面试的 flow matching 与扩散模型综述，IEEEtran 双栏 |

四份报告共用 [`references.bib`](references.bib)。图是由 `solutions/iap2026/lab1-odes-sdes/make_figures.py`、`solutions/iap2026/lab2-flow-score/make_figures.py`、`solutions/iap2026/lab3-dit-vae/make_figures.py` 和 `solutions/iap2026/toy-suite/make_figures.py` 直接导出的 PDF，数据都能追溯到对应目录下的 `artifacts/raw/`。

## 编译

需要 TeX Live（XeLaTeX、ctex、IEEEtran、tcolorbox、preprint、tex-gyre）。Windows 上用中文字体 `fontset=windows`。

```bash
cd reports/lab1   && latexmk -xelatex lab1_report.tex
cd reports/lab2   && latexmk -xelatex lab2_report.tex
cd reports/lab3   && latexmk -xelatex lab3_report.tex
cd reports/survey && latexmk -xelatex survey.tex
```
