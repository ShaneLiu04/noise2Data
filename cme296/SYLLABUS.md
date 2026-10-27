# CME 296 课表（Spring 2026）

课程页 https://cme296.stanford.edu/syllabus/ 。录播挂在该页的 playlist 列，本仓库不存视频。幻灯片文件名按课程站的 `spring26-cme296-lectureN.pdf`。

| 日期 | 讲 | 幻灯片 | 本仓库 |
| --- | --- | --- | --- |
| 2026-04-03 | 1 Diffusion：视觉背景，DDPM 前向与反向，ELBO，推理，DDIM | https://cme296.stanford.edu/slides/spring26-cme296-lecture1.pdf | [NOTATION](NOTATION.md)、[L1](../notes/lecture-01-flow-and-diffusion.md) |
| 2026-04-10 | 2 Score matching：score 估计，denoising score matching，SDE，概率流 ODE | https://cme296.stanford.edu/slides/spring26-cme296-lecture2.pdf | [L3-A](../notes/lecture-03a-score-matching.md) |
| 2026-04-17 | 3 Flow matching：条件流，训练与推理，rectified flow | https://cme296.stanford.edu/slides/spring26-cme296-lecture3.pdf | [L2](../notes/lecture-02-flow-matching.md) |
| 2026-04-24 | 4 潜空间与 guidance：VAE，latent diffusion，CLIP / SigLIP，classifier 与 classifier-free guidance | https://cme296.stanford.edu/slides/spring26-cme296-lecture4.pdf | [L3-B](../notes/lecture-03b-classifier-free-guidance.md)、[L4](../notes/lecture-04-latent-architectures.md) |
| 2026-05-01 | 期中 | https://cme296.stanford.edu/exams/midterm.pdf | [EXAMS](EXAMS.md) |
| 2026-05-08 | 5 架构：卷积，U-Net，注意力，DiT，MM-DiT | https://cme296.stanford.edu/slides/spring26-cme296-lecture5.pdf | [lecture-05](lecture-05-architectures.md) |
| 2026-05-15 | 6 训练：预训练，课程学习，继续训练与 SFT，Flow-GRPO / Diffusion-DPO，DreamBooth，LoRA，蒸馏 | https://cme296.stanford.edu/slides/spring26-cme296-lecture6.pdf | [lecture-06](lecture-06-training.md) |
| 2026-05-22 | 7 评测：人工评分，Elo，FID，CLIPScore，PickScore，MSE / PSNR / SSIM / LPIPS，MLLM-as-a-Judge | https://cme296.stanford.edu/slides/spring26-cme296-lecture7.pdf | [lecture-07](lecture-07-evaluation.md) |
| 2026-05-29 | 8 前沿：现有模型的共同骨架，图像到视频，编辑，和文本生成的平行 | https://cme296.stanford.edu/slides/spring26-cme296-lecture8.pdf | [lecture-08](lecture-08-frontiers.md) |
| 2026-06-08 | 期末 | https://cme296.stanford.edu/exams/final.pdf | [EXAMS](EXAMS.md) |

第 6 讲引用 Esser 等人的 rectified-flow Transformer 时，论文里 `t=0` 是干净数据、`t=1` 是噪声。那和本仓库的轴相反，见 [NOTATION](NOTATION.md)。
