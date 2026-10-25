"""Build lab_one_solution.ipynb from the official starter, then execute it.

The starter under assignments/ is never modified. Only the "Fill me in!" cells and the
"Your answer" cells are replaced; every other cell is kept verbatim.

    python build_notebook.py            # build + execute (needs nbclient, ipykernel)
    python build_notebook.py --no-exec
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STARTER = ROOT.parents[2] / "assignments" / "iap2026" / "starter" / "lab_one.ipynb"
OUT = ROOT / "lab_one_solution.ipynb"

CODE = {
    11: '''class EulerSimulator(Simulator):
    def __init__(self, ode: ODE):
        self.ode = ode

    def step(self, xt: torch.Tensor, t: torch.Tensor, h: torch.Tensor):
        # X_{t+h} = X_t + h * u_t(X_t)
        return xt + h * self.ode.drift_coefficient(xt, t)''',
    12: '''class EulerMaruyamaSimulator(Simulator):
    def __init__(self, sde: SDE):
        self.sde = sde

    def step(self, xt: torch.Tensor, t: torch.Tensor, h: torch.Tensor):
        # X_{t+h} = X_t + h * u_t(X_t) + sqrt(h) * sigma_t(X_t) * z,  z ~ N(0, I)
        # The Brownian increment W_{t+h} - W_t ~ N(0, h I) has standard deviation sqrt(h), not h.
        z = torch.randn_like(xt)
        return xt + h * self.sde.drift_coefficient(xt, t) + torch.sqrt(h) * self.sde.diffusion_coefficient(xt, t) * z''',
    18: '''class BrownianMotion(SDE):
    def __init__(self, sigma: float):
        self.sigma = sigma

    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.zeros_like(xt)

    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.sigma * torch.ones_like(xt)''',
    26: '''class OUProcess(SDE):
    def __init__(self, theta: float, sigma: float):
        self.theta = theta
        self.sigma = sigma

    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return -self.theta * xt

    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.sigma * torch.ones_like(xt)''',
    38: '''class LangevinSDE(SDE):
    def __init__(self, sigma: float, density: Density):
        self.sigma = sigma
        self.density = density

    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # (sigma^2 / 2) * grad log p(x); the 1/2 is what makes p stationary (Fokker-Planck).
        return 0.5 * self.sigma ** 2 * self.density.score(xt)

    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return self.sigma * torch.ones_like(xt)''',
}

ANSWERS = {
    16: r"""**Your answer**:

$X_t=\sigma W_t\sim\mathcal N(0,\sigma^2 t)$，标准差 $\sigma\sqrt t$。

- $\sigma$ 很大：轨迹剧烈抖动，扩散得很快，终点分布很宽。增量仍然处处连续、处处不可微。
- $\sigma\to0$：轨迹贴着 $x=0$ 的水平线，退化为常数解，也就是零漂移 ODE 的解。

无论 $\sigma$ 取多少，路径的「形状」统计上都一样，只是纵轴被拉伸：$\sigma W_t \overset{d}{=} W_{\sigma^2 t}$（Brownian scaling）。""",
    22: r"""**Your answer**:

$\sigma$ 改变的只是纵向尺度：终点直方图的标准差约为 $\sigma\sqrt{T}=\sigma\sqrt5$，$\sigma=1$ 时约 2.24。随机过程的二次变差（quadratic variation）$\sum (\Delta X)^2\to\sigma^2 T$，这一点可以直接从模拟轨迹中验证（见报告图 Brownian）。

工程上的注意：Euler–Maruyama 的噪声项必须是 $\sqrt h\,\sigma z$。如果误写成 $h\sigma z$，方差会按 $h^2$ 而不是 $h$ 增长，$h=0.01$ 时终点方差会小 100 倍，轨迹看起来「过于光滑」。""",
    24: r"""**Your answer**:

漂移 $-\theta X_t$ 是指向 0 的回复力（mean reversion），$\theta$ 决定回复速度，弛豫时间约为 $1/\theta$。

- $\theta$ 很小：回复力很弱，在 $[0,10]$ 内轨迹近似 $x_0$ 附近的 Brownian motion，均值只按 $e^{-\theta t}$ 缓慢衰减。
- $\theta$ 很大：轨迹在约 $1/\theta$ 时间内被迅速拉回 0，之后在 0 附近窄幅抖动，稳态方差 $\sigma^2/(2\theta)$ 很小。

数值上要注意：显式 Euler–Maruyama 在 $\theta h>2$ 时会发散（$|1-\theta h|>1$），所以 $\theta$ 越大，步长 $h$ 必须越小（stiffness）。""",
    28: r"""**Your answer**:

它们收敛到一个**分布**，而不是一个点（$\sigma=0$ 时例外，此时退化为确定性的 ODE，所有轨迹收敛到点 0）。稳态分布是 $\mathcal N(0, D)$，其中 $D=\sigma^2/(2\theta)$。

- When $\theta$ goes up, we see faster convergence (rate $e^{-\theta t}$) to a *narrower* stationary distribution.
- When $\sigma$ goes up, we see the stationary distribution become *wider* (variance $\propto\sigma^2$), while the speed at which the initial condition is forgotten stays the same.

推导：$\frac{d}{dt}\mathbb E[X_t^2]=-2\theta\,\mathbb E[X_t^2]+\sigma^2$，令导数为 0 即得 $\sigma^2/(2\theta)$。""",
    30: r"""**Your answer**:

只要 $D=\sigma^2/(2\theta)$ 相同，并且时间按 $\sigma^2$ 重新标度，各列的稳态分布就相同，都是 $\mathcal N(0,D)$：$D$ 唯一决定稳态方差，$\sigma^2$（等价于 $\theta$）只决定到达稳态有多快。

原因：令 $s=\sigma^2 t$，则 $dX=-\frac{1}{2D}X\,ds+dB_s$，方程只依赖 $D$。这正是 3.2 节「OU 是 $\mathcal N(0,D)$ 的 Langevin dynamics」的预告。""",
    42: r"""**Your answer**:

Langevin dynamics 的稳态是目标 $p$，但**到达**稳态需要时间，并且离散化会带来偏差。改变参数时观察到：

1. **$\sigma$**：漂移是 $\frac{\sigma^2}{2}\nabla\log p$，令 $s=\sigma^2 t$ 后方程与 $\sigma$ 无关，所以 $\sigma$ 只是时间尺度。$\sigma$ 越大混合越快，但固定 $h$ 时每步的有效步长 $\sigma^2 h$ 越大，离散化偏差（unadjusted Langevin bias）越大，模态被「吹胖」。$\sigma=0.6$、$T=5$ 时，有效时间只有 $\sigma^2T=1.8$，样本还没有完全进入各个模态。
2. **步数与时间范围**：$T$ 太短时，样本停在源分布与目标之间；$h$ 太大时，稳态方差偏大。对一维高斯 $\mathcal N(0,s^2)$，偏差的闭式是 $s^2/(1-h\sigma^2/(4s^2))$。
3. **源分布**：源分布很窄、只覆盖部分模态时，远处的模态长时间得不到样本。
4. **目标密度**：模态之间距离越远，低密度区的势垒越高，跨模态跳转的时间随势垒高度呈指数增长（metastability）。这时各模态样本的比例由初始化决定，而不是由真实权重决定。这正是单纯依赖 score 的采样器在多模态分布上的根本困难，也是 diffusion / flow 模型用「从噪声逐步退火」的路径来代替单一 Langevin 链的原因之一。

定量结果（5 个种子）见 `README.md` 和 LaTeX 报告中的 Langevin 一节。""",
    47: r"""**Your answer**:

$$\log p(x)=\log\frac{\sqrt\theta}{\sigma\sqrt\pi}-\frac{\theta x^2}{\sigma^2}.$$
第一项与 $x$ 无关，求导为 0，所以
$$\nabla\log p(x)=\frac{d}{dx}\left(-\frac{\theta x^2}{\sigma^2}\right)=-\frac{2\theta}{\sigma^2}x.$$
检查：一般高斯 $\mathcal N(0,v)$ 的 score 是 $-x/v$，代入 $v=\sigma^2/(2\theta)$ 即得同一结果。""",
    48: r"""**Your answer**:

把上一题的 score 代入 Langevin 漂移：
$$\frac{\sigma^2}{2}\nabla\log p(X_t)=\frac{\sigma^2}{2}\cdot\left(-\frac{2\theta}{\sigma^2}X_t\right)=-\theta X_t.$$
扩散项同为 $\sigma\,dW_t$，所以两个 SDE 的漂移和扩散系数逐项相同，于是
$$dX_t=-\theta X_t\,dt+\sigma\,dW_t,$$
即 OU 过程。反过来，这说明 OU 的稳态必然是 $\mathcal N(0,\sigma^2/(2\theta))$（Langevin dynamics 保持 $p$ 不变），与 2.2 节由矩方程得到的 $D$ 一致。

数值验证：下面的单元格用 `vmap(jacrev(...))` 求出的 score 与 $-\frac{2\theta}{\sigma^2}x$ 一致，两个 SDE 在相同噪声下的轨迹逐点相同。""",
}

EXTRA_AFTER_48 = '''# Numerical check of 3.2: autograd score vs closed form, and identical trajectories under shared noise.
theta, sigma = 0.7, 1.3
p = Gaussian(mean=torch.zeros(1), cov=torch.tensor([[sigma**2 / (2 * theta)]])).to(device)
x = torch.linspace(-4, 4, 9, device=device).view(-1, 1)
print("max |score - (-2 theta / sigma^2) x| =", (p.score(x) - (-2 * theta / sigma**2) * x).abs().max().item())

ts = torch.linspace(0, 5, 501, device=device)
x0 = torch.zeros(200, 1, device=device)
torch.manual_seed(0); a = EulerMaruyamaSimulator(LangevinSDE(sigma, p)).simulate(x0, ts)
torch.manual_seed(0); b = EulerMaruyamaSimulator(OUProcess(theta, sigma)).simulate(x0, ts)
print("max |Langevin - OU| over 200 paths =", (a - b).abs().max().item())'''

OPTIONAL_44_PREFIX = '''# Optional: needs celluloid + ffmpeg. Skipped gracefully when they are unavailable.
try:
    from celluloid import Camera
    from IPython.display import HTML
    HAVE_ANIMATION = True
except ImportError:
    HAVE_ANIMATION = False
    print("celluloid not installed; animation cells are skipped")
'''


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def build() -> dict:
    nb = json.loads(STARTER.read_text(encoding="utf-8"))
    cells = nb["cells"]
    for i, src in CODE.items():
        assert "Fill me in!" in "".join(cells[i]["source"]), i
        cells[i]["source"] = src.splitlines(keepends=True)
    for i, md in ANSWERS.items():
        assert "Your answer" in "".join(cells[i]["source"]), i
        head = "".join(cells[i]["source"]).split("**Your answer**")[0]
        cells[i]["source"] = (head + md).splitlines(keepends=True)
    cells[2]["source"] = ("".join(cells[2]["source"]).rstrip() + "\ntorch.manual_seed(0)\nnp.random.seed(0)\n").splitlines(keepends=True)
    src44 = "".join(cells[44]["source"]).replace("from celluloid import Camera\nfrom IPython.display import HTML\n", "")
    cells[44]["source"] = (OPTIONAL_44_PREFIX + src44).splitlines(keepends=True)
    src45 = "".join(cells[45]["source"])
    body = src45.split("# Graph the results!")[1]
    cells[45]["source"] = (src45.split("# Graph the results!")[0] + "# Graph the results!\nif HAVE_ANIMATION:\n" + "\n".join("    " + l for l in body.strip("\n").splitlines()) + "\n").splitlines(keepends=True)
    cells.insert(49, code_cell(EXTRA_AFTER_48))
    assert not any("Fill me in!" in "".join(c["source"]) for c in cells)
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb["metadata"]["authors"] = [{"name": "ShaneLiu04", "url": "https://github.com/ShaneLiu04"}]
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    args = ap.parse_args()
    nb = build()
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)
    if args.no_exec:
        return
    import nbformat
    from nbclient import NotebookClient

    nbo = nbformat.read(OUT, as_version=4)
    NotebookClient(nbo, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nbo, OUT)
    n_img = sum(1 for c in nbo.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    print("executed; embedded figures:", n_img)


if __name__ == "__main__":
    main()
