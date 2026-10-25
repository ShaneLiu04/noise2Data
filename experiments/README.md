# 论文与材料索引

访问日期一律 2026-10-25。和课程的对应关系写在笔记的延伸阅读里，这里只做检索。

| 键 | 文献 | 用在 |
| --- | --- | --- |
| notes | Holderrieth, Erives. arXiv:2506.02070 | 全课讲义 |
| fm | Lipman 等. Flow Matching. arXiv:2210.02747 | L2 |
| rf | Liu 等. Rectified Flow. arXiv:2209.03003 | L2 直线路径 |
| si | Albergo, Vanden-Eijnden. Stochastic Interpolants. arXiv:2303.08797 | L2 |
| sde | Song 等. Score-Based SDE. arXiv:2011.13456 | L3-A |
| ddpm | Ho 等. DDPM. arXiv:2006.11239 | L3-A 记号对照 |
| cfg | Ho, Salimans. Classifier-Free Guidance. arXiv:2207.12598 | L3-B |
| cg | Dhariwal, Nichol. arXiv:2105.05233 | L3-B classifier guidance |
| vae | Kingma, Welling. arXiv:1312.6114 | L4 |
| ldm | Rombach 等. Latent Diffusion. arXiv:2112.10752 | L4 |
| dit | Peebles, Xie. DiT. arXiv:2212.09748 | L4 |
| sd3 | Esser 等. arXiv:2403.03206 | L4 案例 |
| d3pm | Austin 等. arXiv:2107.03006 | L5 |
| ctdd | Campbell 等. arXiv:2205.14987 | L5 CTMC |
| dfm | Gat 等. Discrete Flow Matching. arXiv:2407.15595 | L5 |
| sedd | Lou 等. arXiv:2310.16834 | L5 |
| gm | Holderrieth 等. Generator Matching. arXiv:2410.20587 | L5 统一视角 |

自己的实验在 [toy suite](../solutions/iap2026/toy-suite/README.md)，包括命令、种子、原始 JSON 和图。论文的 30 秒讲法见 [interview/PAPERS.md](../interview/PAPERS.md)。

恒等式测试：

```bash
python -m pytest -q experiments/checks
```
