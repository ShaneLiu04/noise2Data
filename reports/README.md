# 报告

作者 [ShaneLiu04](https://github.com/ShaneLiu04)。正文中文，术语保留英文。

| 目录 | PDF | 说明 |
| --- | --- | --- |
| `lab1/` | [lab1_report.pdf](lab1/lab1_report.pdf) | Lab 1 报告，24 页：实现、作业问答、14 张实验图、面试材料一章（两分钟讲法、推导速记、20 道问答、追问链、白板代码、静默 bug、开放问题）、附录推导 |
| `survey/` | [survey.pdf](survey/survey.pdf) | 面向面试的 flow matching 与扩散模型综述，IEEEtran 双栏 |

两份报告共用 [`references.bib`](references.bib)。图是由 `solutions/iap2026/lab1-odes-sdes/make_figures.py` 和 `solutions/iap2026/toy-suite/make_figures.py` 直接导出的 PDF，数据都能追溯到对应目录下的 `artifacts/raw/`。

## 编译

需要 TeX Live（XeLaTeX、ctex、IEEEtran、tcolorbox、preprint、tex-gyre）。Windows 上用中文字体 `fontset=windows`。

```bash
cd reports/lab1   && latexmk -xelatex lab1_report.tex
cd reports/survey && latexmk -xelatex survey.tex
```
