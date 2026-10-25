"""Build lab_two_solution.ipynb from the official starter, then execute it.

The starter under assignments/ is never modified. Besides the "Fill me in" cells, two starter
bugs are fixed in the copy (see FIXES) and a numerical check cell is appended after Problem 3.3.

    python build_notebook.py            # build + execute (needs nbclient, ipykernel)
    python build_notebook.py --no-exec
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STARTER = ROOT.parents[2] / "assignments" / "iap2026" / "starter" / "lab_two.ipynb"
OUT = ROOT / "lab_two_solution.ipynb"

CODE = {
    18: '''class LinearAlpha(Alpha):
    """
    Implements alpha_t = t
    """

    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return t

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(t)

class SquareRootBeta(Beta):
    """
    Implements beta_t = rt(1-t)
    """
    def __call__(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sqrt(1 - t)

    def dt(self, t: torch.Tensor) -> torch.Tensor:
        return - 0.5 / (torch.sqrt(1 - t) + 1e-4)''',
    20: '''class GaussianConditionalProbabilityPath(ConditionalProbabilityPath):
    def __init__(self, p_data: Sampleable, alpha: Alpha, beta: Beta):
        p_simple = Gaussian.isotropic(p_data.dim, 1.0)
        super().__init__(p_simple, p_data)
        self.alpha = alpha
        self.beta = beta

    def sample_conditioning_variable(self, num_samples: int) -> torch.Tensor:
        # The starter returns the *global* p_data here; use the path's own data distribution.
        return self.p_data.sample(num_samples)

    def sample_conditional_path(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # x = alpha_t z + beta_t eps,  eps ~ N(0, I)
        return self.alpha(t) * z + self.beta(t) * torch.randn_like(z)

    def conditional_vector_field(self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # u_t(x|z) = (dalpha - dbeta / beta * alpha) z + dbeta / beta * x
        alpha_t, beta_t = self.alpha(t), self.beta(t)
        dalpha_t, dbeta_t = self.alpha.dt(t), self.beta.dt(t)
        return (dalpha_t - dbeta_t / beta_t * alpha_t) * z + dbeta_t / beta_t * x

    def conditional_score(self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # grad log N(x; alpha_t z, beta_t^2 I) = (alpha_t z - x) / beta_t^2
        return (self.alpha(t) * z - x) / self.beta(t) ** 2''',
    44: '''class ConditionalFlowMatchingTrainer(Trainer):
    def __init__(self, path: ConditionalProbabilityPath, model: MLPVectorField, **kwargs):
        super().__init__(model, **kwargs)
        self.path = path

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        z = self.path.p_data.sample(batch_size)                       # z ~ p_data
        t = torch.rand(batch_size, 1, device=z.device)                 # t ~ U[0, 1)
        x = self.path.sample_conditional_path(z, t)                    # x ~ p_t(x|z)
        target = self.path.conditional_vector_field(x, z, t)           # u_t(x|z)
        return ((self.model(x, t) - target) ** 2).sum(dim=-1).mean()   # Monte-Carlo L_CFM''',
    53: '''class MLPScore(torch.nn.Module):
    """
    MLP-parameterization of the learned score field
    """
    def __init__(self, dim: int, hiddens: List[int]):
        super().__init__()
        self.dim = dim
        self.net = build_mlp([dim + 1] + hiddens + [dim])

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        xt = torch.cat([x,t], dim=-1)
        return self.net(xt)

class ConditionalScoreMatchingTrainer(Trainer):
    def __init__(self, path: ConditionalProbabilityPath, model: MLPScore, **kwargs):
        super().__init__(model, **kwargs)
        self.path = path

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        z = self.path.p_data.sample(batch_size)
        t = torch.rand(batch_size, 1, device=z.device)
        x = self.path.sample_conditional_path(z, t)
        target = self.path.conditional_score(x, z, t)                  # (alpha_t z - x) / beta_t^2
        # Unweighted, as asked. The target blows up like 1/beta_t as t -> 1, so this loss is noisy;
        # multiplying by beta_t^2 (epsilon-prediction) is the standard fix (see the report).
        return ((self.model(x, t) - target) ** 2).sum(dim=-1).mean()''',
    61: '''class ScoreFromVectorField(torch.nn.Module):
    """
    Parameterization of score via learned vector field (for the special case of a Gaussian conditional probability path)
    """
    def __init__(self, vector_field: MLPVectorField, alpha: Alpha, beta: Beta):
        super().__init__()
        self.vector_field = vector_field
        self.alpha = alpha
        self.beta = beta

    def forward(self, x: torch.Tensor, t: torch.Tensor):
        # s = (alpha u - dalpha x) / (beta^2 dalpha - alpha dbeta beta), valid for t in [0, 1)
        alpha_t, beta_t = self.alpha(t), self.beta(t)
        dalpha_t, dbeta_t = self.alpha.dt(t), self.beta.dt(t)
        num = alpha_t * self.vector_field(x, t) - dalpha_t * x
        den = beta_t ** 2 * dalpha_t - alpha_t * dbeta_t * beta_t
        return num / den''',
    68: '''class LinearConditionalProbabilityPath(ConditionalProbabilityPath):
    def __init__(self, p_simple: Sampleable, p_data: Sampleable):
        super().__init__(p_simple, p_data)

    def sample_conditioning_variable(self, num_samples: int) -> torch.Tensor:
        return self.p_data.sample(num_samples)

    def sample_conditional_path(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # X_t = (1 - t) X_0 + t z,  X_0 ~ p_simple
        x0 = self.p_simple.sample(z.shape[0]).to(z.device)
        return (1 - t) * x0 + t * z

    def conditional_vector_field(self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        # u_t(x|z) = (z - x) / (1 - t); along the interpolant this equals z - x_0
        return (z - x) / (1 - t)

    def conditional_score(self, x: torch.Tensor, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        raise Exception("You should not be calling this function!")''',
}

# Starter cells that are not "Fill me in" but contain bugs: (cell, old, new).
FIXES = [
    (34, "return self.sigma * torch.randn_like(x)",
     "# Starter bug: returning sigma * randn here makes EM multiply two Gaussians (heavy-tailed noise).\n        return self.sigma * torch.ones_like(x)"),
    (57, "return self.sigma * torch.randn_like(x)",
     "# Same fix as in ConditionalVectorFieldSDE: the simulator already draws the Gaussian.\n        return self.sigma * torch.ones_like(x)"),
]

ANSWER_78 = r"""

**Your answer**:

1. **源分布不必是高斯。** 线性路径只要求能从 $p_{\text{simple}}$ 采样，不需要已知密度，也不需要 score。因此它可以在任意两个分布之间搭桥（circles $\to$ checkerboard、moons $\to$ circles 都能学到）。代价是不能再用 Gaussian path 的 score 换算公式，也不能直接加 Langevin 项得到 SDE 采样。
2. **独立耦合下轨迹会交叉，边际速度场是弯的。** 训练用的配对 $(x_0, z)$ 相互独立，条件轨迹是直线并且彼此交叉；网络学到的是在每个 $(x,t)$ 处对这些直线方向取平均的边际场，所以真正生成样本时的轨迹是弯曲的，少步 Euler 会把样本带到「平均方向」上（棋盘格的格子边缘变模糊）。在小批量内按 OT 重新配对可以减少交叉，让轨迹更直（见报告的 coupling 实验）。
3. **源和目标的支撑形状越不同，需要的步数和容量越多。** circles 的两个环要被「撕开」后铺到 8 个方格上，局部速度变化剧烈，较小的 MLP 或很少的积分步数都会在方格边界留下残影。
4. **训练损失不会降到 0。** CFM 的最优值等于条件速度相对边际速度的方差，所以损失大小本身不能判断样本质量，要看生成样本的分布距离。"""

EXTRA_AFTER_63 = '''# Numerical check of 3.2 / 3.3: compare both learned scores with the exact marginal score.
# For a GMM and a Gaussian path, p_t is again a GMM: means alpha_t mu_k, covariances alpha_t^2 Sigma_k + beta_t^2 I.
torch.manual_seed(0)
for t_val in (0.1, 0.5, 0.9):
    a, b = path.alpha(torch.tensor([[t_val]])).item(), path.beta(torch.tensor([[t_val]])).item()
    p_t = GaussianMixture(a * path.p_data.means, a**2 * path.p_data.covs + b**2 * torch.eye(2), path.p_data.weights)
    x = p_t.sample(4000)
    tt = torch.full((4000, 1), t_val)
    xr = x.clone().requires_grad_(True)
    exact = torch.autograd.grad(p_t.log_density(xr).sum(), xr)[0]
    with torch.no_grad():
        rel = lambda s: ((s - exact).norm(dim=1).mean() / exact.norm(dim=1).mean()).item()
        print(f"t={t_val}: relative error  score-matching {rel(learned_score_model(x, tt)):.3f}   "
              f"from-flow {rel(flow_score_model(x, tt)):.3f}")'''


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": src.splitlines(keepends=True)}


def build() -> dict:
    nb = json.loads(STARTER.read_text(encoding="utf-8"))
    cells = nb["cells"]
    for i, src in CODE.items():
        assert "Fill me in" in "".join(cells[i]["source"]), i
        cells[i]["source"] = src.splitlines(keepends=True)
    for i, old, new in FIXES:
        s = "".join(cells[i]["source"])
        assert old in s, i
        cells[i]["source"] = s.replace(old, new).splitlines(keepends=True)
    cells[78]["source"] = ("".join(cells[78]["source"]) + ANSWER_78).splitlines(keepends=True)
    cells[3]["source"] = ("".join(cells[3]["source"]).rstrip() + "\ntorch.manual_seed(0)\nnp.random.seed(0)\n").splitlines(keepends=True)
    cells.insert(64, code_cell(EXTRA_AFTER_63))
    assert not any("Fill me in" in "".join(c["source"]) for c in cells)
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
    NotebookClient(nbo, timeout=3600, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nbo, OUT)
    n_img = sum(1 for c in nbo.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    print("executed; embedded figures:", n_img)
    for c in nbo.cells:
        if c.cell_type == "code" and "Numerical check of 3.2" in "".join(c.source):
            print("".join(o.get("text", "") for o in c.outputs))


if __name__ == "__main__":
    main()
