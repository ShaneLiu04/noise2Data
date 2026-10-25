"""Build lab_three_solution.ipynb from the official starter, then execute it.

The starter under assignments/ is never modified. Only the "Fill me in" cells are replaced (plus one marked
cell that caches the transformed MNIST tensors, because per-step PIL transforms are CPU-bound); training
hyperparameters are the starter's own (20k DiT steps, 5k VAE steps, 10k latent steps), so execution
needs a GPU (about 40 min on one RTX 6000D). ``--steps-scale 0.05`` gives a quick CPU smoke run.

    python build_notebook.py                 # build + execute
    python build_notebook.py --no-exec
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STARTER = ROOT.parents[2] / "assignments" / "iap2026" / "starter" / "lab_three.ipynb"
OUT = ROOT / "lab_three_solution.ipynb"

CODE = {
    30: '''class CFGTrainer(Trainer):
    def __init__(self, path: GaussianConditionalProbabilityPath, eta: float, null_label: int, eps: float = 0.001, **kwargs):
        assert eta > 0 and eta < 1
        super().__init__(**kwargs)
        self.eta = eta
        self.eps = eps
        self.path = path
        self.null_label = null_label

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        # Step 1: Sample z,y from p_data
        z, y = self.path.p_data.sample(batch_size)                       # b ..., b
        device = z.device

        # Step 2: Set each label to 10 (i.e., null) with probability eta
        mask = torch.rand(batch_size, device=device) < self.eta
        y = torch.where(mask, torch.full_like(y, self.null_label), y)

        # Step 3: Sample t and x  (t < 1 - eps keeps beta_t = 1 - t away from 0 in u_t(x|z))
        t = torch.rand(batch_size, device=device) * (1 - self.eps)       # b
        x = self.path.sample_conditional_path(z, t)                      # b ...

        # Step 4: Regress and output loss (per-element MSE)
        target = self.path.conditional_vector_field(x, z, t)
        return ((self.model(x, t, y) - target) ** 2).mean()''',
    33: '''# Sanity check: implement MLPConditionalVectorField

class MLP(nn.Module):
  def __init__(self, dims: List[int], activation: Type[torch.nn.Module] = torch.nn.SiLU, final_init: bool = False):
    super().__init__()
    mlp = []
    for idx in range(len(dims) - 1):
        mlp.append(torch.nn.Linear(dims[idx], dims[idx + 1]))
        if idx < len(dims) - 2:
            mlp.append(activation())
    self.net = torch.nn.Sequential(*mlp)

    if final_init:
      nn.init.zeros_(self.net[-1].weight)
      nn.init.zeros_(self.net[-1].bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.net(x)

class MLPConditionalVectorField(ConditionalVectorField):
  def __init__(self, dim: int, hidden_dim: int, class_dim: int, num_classes: int):
    super().__init__()
    self.mlp = MLP([dim + class_dim + 1, hidden_dim, hidden_dim, dim])
    self.class_embedding = nn.Embedding(num_classes + 1, class_dim)   # +1 row for the null label

  def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor):
      t = t.reshape(x.shape[0], 1)                                    # accepts b or b 1
      return self.mlp(torch.cat([x, t, self.class_embedding(y)], dim=-1))''',
    39: '''class FourierEncoder(nn.Module):
    """
    Based on https://github.com/lucidrains/denoising-diffusion-pytorch/blob/main/denoising_diffusion_pytorch/karras_unet.py#L183
    """
    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.half_dim = dim // 2
        self.weights = nn.Parameter(torch.randn(1, self.half_dim))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # Step 1: compute frequencies f_i = 2 * pi * w_i * t   (t may arrive as b, b 1 or b 1 1 1)
        freqs = 2 * math.pi * t.reshape(-1, 1) * self.weights          # b d/2
        # Step 2 + 3: cos and sin, concatenated
        return torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1) # b d''',
    41: '''class Patchifier(nn.Module):
  def __init__(self, img_size: int, patch_size: int, c_in: int, dim: int):
    super().__init__()
    assert img_size % patch_size == 0, "Image size must be divisible by patch size"
    # kernel = stride = p: every p x p patch is linearly embedded into a d-dim token
    self.proj = nn.Conv2d(c_in, dim, kernel_size=patch_size, stride=patch_size)
    self.to_tokens = Rearrange('b d h w -> b (h w) d')

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.to_tokens(self.proj(x))                                # b n d''',
    44: '''class MHA(nn.Module):
  """
  Multi-headed self-attention
  """
  def __init__(self, dim: int, heads: int):
    super().__init__()
    assert dim % heads == 0
    self.heads = heads
    self.qkv = nn.Linear(dim, 3 * dim)
    self.out = nn.Linear(dim, dim)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    # Compute queries, keys, and values
    q, k, v = self.qkv(x).chunk(3, dim=-1)                             # b n d each
    # Fold head into batch dimension
    q, k, v = (rearrange(a, 'b n (h e) -> (b h) n e', h=self.heads) for a in (q, k, v))
    # Compute attention
    att = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(q.shape[-1]), dim=-1)   # (b h) n n
    # Combine with values
    o = att @ v                                                        # (b h) n e
    # Unfold heads
    o = rearrange(o, '(b h) n e -> b n (h e)', h=self.heads)
    # Pass through output projection and return
    return self.out(o)

class DiffusionTransformerLayer(nn.Module):
  def __init__(self, dim: int, heads: int):
    super().__init__()
    # Init normalization (no affine: scale / shift come from the conditioning)
    self.norm1 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
    self.norm2 = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    # Initialize conditioning to zero - stabilizes residual connection!
    # c -> (shift1, scale1, gate1, shift2, scale2, gate2); zero init => every block starts as identity
    self.ada = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
    nn.init.zeros_(self.ada[-1].weight)
    nn.init.zeros_(self.ada[-1].bias)

    # Init attention
    self.attn = MHA(dim, heads)

    # Init feedforward
    self.ff = MLP([dim, 4 * dim, dim], activation=nn.GELU)

  def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    # Compute conditioning gating, scaling, and bias
    sh1, sc1, g1, sh2, sc2, g2 = self.ada(c)[:, None].chunk(6, dim=-1)   # each b 1 d

    # Attention + residual connection
    x = x + g1 * self.attn(self.norm1(x) * (1 + sc1) + sh1)

    # Feedforward + residual connection
    x = x + g2 * self.ff(self.norm2(x) * (1 + sc2) + sh2)
    return x


class DiffusionTransformer(nn.Module):
  def __init__(self, depth: int, n_tokens: int, dim: int, **layer_kwargs):
    super().__init__()
    self.pos = nn.Parameter(0.02 * torch.randn(1, n_tokens, dim))      # learned absolute positions
    self.layers = nn.ModuleList([DiffusionTransformerLayer(dim, **layer_kwargs) for _ in range(depth)])

  def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    x = x + self.pos
    for layer in self.layers:
      x = layer(x, c)
    return x''',
    46: '''class Depatchifier(nn.Module):
  def __init__(self, img_size: int, patch_size: int, dim: int, final_dim: int, c_out: int):
    super().__init__()
    self.patch_size = patch_size
    assert img_size % patch_size == 0, "Image size must be divisible by patch size"
    g = img_size // patch_size
    self.norm = nn.LayerNorm(dim)
    self.proj = nn.Linear(dim, final_dim * patch_size ** 2)            # b n (f p p)
    self.to_grid = Rearrange('b (h w) (f p q) -> b f (h p) (w q)', h=g, w=g, p=patch_size, q=patch_size)
    self.conv = nn.Conv2d(final_dim, c_out, kernel_size=3, padding=1)  # smooths patch seams
    nn.init.zeros_(self.conv.weight)                                   # initial field u = 0
    nn.init.zeros_(self.conv.bias)

  def forward(self, x: torch.Tensor) -> torch.Tensor:
    return self.conv(self.to_grid(self.proj(self.norm(x))))''',
    48: '''class DiffusionTransformerFlowModel(ConditionalVectorField):
  def __init__(
      self,
      img_size: int = 32,
      patch_size: int = 8,
      num_layers: int = 12,
      c: int = 1,
      dim: int = 256,
      heads: int = 4,
      final_dim: int = 10,
      n_classes: int = 11,
    ):
      super().__init__()
      # 0. Construct time_embedder and y_embedder
      self.time_embedder = nn.Sequential(FourierEncoder(dim), nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, dim))
      self.y_embedder = nn.Embedding(n_classes, dim)                   # 11 rows: digits 0-9 and null

      # 1. Construct patchifier
      self.patchifier = Patchifier(img_size, patch_size, c, dim)

      # 2. Construct DiT
      n_tokens = (img_size // patch_size) ** 2
      self.dit = DiffusionTransformer(num_layers, n_tokens, dim, heads=heads)

      # 3. Construct de-patchifier
      self.depatchifier = Depatchifier(img_size, patch_size, dim, final_dim, c)

  def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # 1. Embed time and y
    cond = self.time_embedder(t.reshape(-1)) + self.y_embedder(y)      # b d
    # 2. Patchify
    x = self.patchifier(x)                                             # b n d
    # 3. Pass through DiT
    x = self.dit(x, cond)
    # 4. Depatchify
    x = self.depatchifier(x)                                           # b c h w
    return x''',
    57: '''class ResidualBlock(nn.Module):
  """ LN + convolution + non-linearity + 1x1 convolution + residual connection """
  def __init__(self, channels: int, act: nn.Module = nn.SiLU):
    super().__init__()

    # Init norm, convolutions, and activations
    self.norm = nn.GroupNorm(1, channels)
    self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
    self.act = act()
    self.conv2 = nn.Conv2d(channels, channels, kernel_size=1)

    # Initialize the second convolution to zero - stabilizes training early on!
    nn.init.zeros_(self.conv2.weight)
    nn.init.zeros_(self.conv2.bias)

  def forward(self, x: torch.Tensor):
    # Res init
    x_skip = x
    # Norm
    x = self.norm(x)
    # First convolution
    x = self.conv1(x)
    # Activation
    x = self.act(x)
    # Second convolution
    x = self.conv2(x)
    # Return residual connection
    return x_skip + x''',
    59: '''class AttnBlock(nn.Module):
  def __init__(self, channels: int):
    super().__init__()

    # Reshape
    self.reshape1 = Rearrange('b c h w -> b (h w) c')

    # Norm + attention (head dim 16)
    self.norm1 = nn.LayerNorm(channels)
    self.attn = MHA(channels, max(1, channels // 16))

    # Norm + ff
    self.norm2 = nn.LayerNorm(channels)
    self.ff = MLP([channels, 4 * channels, channels])

  def forward(self, x: torch.Tensor):
    b, c, h, w = x.shape
    x = self.reshape1(x)

    # Attention + residual connection
    x = x + self.attn(self.norm1(x))

    # Feedforward + residual connection
    x = x + self.ff(self.norm2(x))

    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)''',
    61: '''class EncoderBlock(nn.Module):
  def __init__(self, in_channels: int, downsample_channels: Optional[int] = None):
    super().__init__()
    self.res1 = ResidualBlock(in_channels)
    self.res2 = ResidualBlock(in_channels)
    self.attn = AttnBlock(in_channels)
    self.down = (nn.Conv2d(in_channels, downsample_channels, kernel_size=3, padding=1, stride=2)
                 if downsample_channels is not None else None)

  def forward(self, x: torch.Tensor):
    x = self.attn(self.res2(self.res1(x)))
    return self.down(x) if self.down is not None else x''',
    63: '''class Encoder(nn.Module):
  def __init__(self, in_channels: int, hidden_channels: list[int]):
    super().__init__()

    # Initial conv2d
    self.init_conv = nn.Conv2d(in_channels = in_channels, out_channels = hidden_channels[0], kernel_size=3, padding=1, stride=1)

    # Initialize channels
    ch_in = hidden_channels
    ch_out = hidden_channels[1:] + [None]
    blocks = []
    for in_c, out_c in zip(ch_in, ch_out):
      blocks.append(EncoderBlock(in_c, out_c))
    self.blocks = nn.ModuleList(blocks)

    # Predict z_mean
    z_dim = hidden_channels[-1]
    self.z_mean = nn.Sequential(
      nn.GroupNorm(1, z_dim),
      nn.Conv2d(in_channels = z_dim, out_channels = z_dim, kernel_size=1, stride=1, padding=0),
    )

    # Scalar log-variance
    self.logvar = nn.Parameter(torch.zeros(()))

  def forward(self, x: torch.Tensor):
    x = self.init_conv(x)
    for block in self.blocks:
      x = block(x)
    return self.z_mean(x), self.logvar''',
    65: '''class DecoderBlock(nn.Module):
  def __init__(self, in_channels: int, upsample_channels: Optional[int] = None):
    super().__init__()
    self.res1 = ResidualBlock(in_channels)
    self.res2 = ResidualBlock(in_channels)
    self.attn = AttnBlock(in_channels)
    if upsample_channels is not None:
      self.upsample = nn.Sequential(
        nn.Upsample(scale_factor=2, mode='nearest'),
        nn.Conv2d(in_channels=in_channels, out_channels=upsample_channels, kernel_size=3, padding=1, stride=1),
      )
    else:
      self.upsample = None

  def forward(self, x: torch.Tensor):
    x = self.attn(self.res2(self.res1(x)))
    return self.upsample(x) if self.upsample is not None else x''',
    67: '''class Decoder(nn.Module):
  def __init__(self, out_channels: int, hidden_channels: list[int]):
    super().__init__()

    # Initialize channels
    ch_in = hidden_channels
    ch_out = hidden_channels[1:] + [None]
    blocks = []
    for in_c, out_c in zip(ch_in, ch_out):
      blocks.append(DecoderBlock(in_c, out_c))
    self.blocks = nn.ModuleList(blocks)

    # Predict mean
    x_dim = hidden_channels[-1]
    self.x_mean = nn.Sequential(
      nn.GroupNorm(1, x_dim),
      nn.Conv2d(in_channels = x_dim, out_channels = out_channels, kernel_size=1, stride=1, padding=0),
    )

    # Scalar log-variance
    self.logvar = nn.Parameter(torch.zeros(()))

  def forward(self, x: torch.Tensor):
    for block in self.blocks:
      x = block(x)
    return self.x_mean(x), self.logvar''',
    69: '''class VAE(nn.Module):
  def __init__(self, data_channels: int, hidden_channels: list[int], beta: float = 0.1):
    super().__init__()
    self.beta = beta

    # Encoder
    self._encoder = Encoder(data_channels, hidden_channels)

    # Decoder
    self._decoder = Decoder(data_channels, list(reversed(hidden_channels)))

  def encode(self, x: torch.Tensor):
    return self._encoder(x)

  def decode(self, z: torch.Tensor):
    return self._decoder(z)

  def forward(self, x: torch.Tensor):
    z_mean, z_logvar = self.encode(x)
    z = z_mean + torch.exp(0.5 * z_logvar) * torch.randn_like(z_mean)
    x_mean, x_logvar = self.decode(z)
    return z_mean, z_logvar, x_mean, x_logvar

  def compute_loss(self, z_mean: torch.Tensor, z_logvar: torch.Tensor, x_mean: torch.Tensor, x_logvar: torch.Tensor, x_true: torch.Tensor):
    """ See display 85 from the text """
    # KL loss: KL(N(mu, sigma^2 I) || N(0, I)) = 1/2 sum(mu^2 + sigma^2 - 1 - log sigma^2), summed per sample
    z_lv = z_logvar.expand_as(z_mean)
    kl = 0.5 * (z_mean ** 2 + z_lv.exp() - 1 - z_lv).flatten(1).sum(1)
    kl_loss = self.beta * kl.mean()

    # Reconstruction loss: -log N(x; x_mean, sigma_x^2 I), summed per sample
    x_lv = x_logvar.expand_as(x_mean)
    nll = 0.5 * ((x_true - x_mean) ** 2 / x_lv.exp() + x_lv + math.log(2 * math.pi)).flatten(1).sum(1)
    recon_loss = nll.mean()

    return kl_loss + recon_loss''',
}

LATENT_LOSS = '''    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        # Step 1: Sample z, y from MNIST + encode (encoder mean, as in Lecture 04; no gradient into the VAE)
        with torch.no_grad():
          x, y = self.mnist.sample(batch_size)
          z, _ = self.vae.encode(x)                                      # b c h w

        # Step 2: Set each label to 10 (i.e., null) with probability eta
        mask = torch.rand(batch_size, device=z.device) < self.eta
        y = torch.where(mask, torch.full_like(y, self.null_label), y)

        # Step 3: Sample t and x
        t = torch.rand(batch_size, device=z.device) * (1 - self.eps)
        xt = self.path.sample_conditional_path(z, t)

        # Step 4: Regress and output loss
        target = self.path.conditional_vector_field(xt, z, t)
        return ((self.model(xt, t, y) - target) ** 2).mean()
'''

NOTE_AFTER_54 = r"""**结果说明（ShaneLiu04）**：上面三幅图分别是 $w=1,3,5$，每行一个类别（最后一行是空标签 $\varnothing$，即无条件生成）。$w=1$ 时部分数字笔画不完整、类别偶有混淆；$w=3$ 时类别清晰；$w=5$ 时笔画变粗、同类样本更相似——这就是 CFG 的「保真度—多样性」权衡。定量结果（分类器准确率、特征空间 Fréchet 距离、类内多样性随 $w$ 的变化）见 `artifacts/` 与 Lab 3 报告。"""

NOTE_AFTER_74 = r"""**结果说明**：starter 的 VAE 把 $1\times32\times32$ 图像编码为 $128\times4\times4$ 的潜变量（2048 个元素，比像素还多），压缩的是空间分辨率与 token 数（DiT 的序列长度从 64 降到 16），不是元素个数。$\beta=10$ 时 KL 很强，潜变量的尺度明显小于 1——潜扩散的源分布是 $\mathcal N(0,I)$，所以报告里专门比较了「按通道标准化潜变量」与否的差别。"""


FAST_SAMPLER = '''# 性能补丁（ShaneLiu04，非作业题）：starter 的 MNISTSampler.sample 每步对 256 张图逐张做 PIL Resize/ToTensor，
# 在共享 CPU 上成为瓶颈。这里把变换后的训练集一次性缓存为张量，再按同样的方式（无放回均匀抽样）取 batch，分布完全相同。
def _cached_sample(self, num_samples: int):
    if not hasattr(self, "_cache"):
        xs, ys = zip(*[self.dataset[i] for i in range(len(self.dataset))])
        self._cache = (torch.stack(xs), torch.tensor(ys, dtype=torch.int64))
    if num_samples > len(self.dataset):
        raise ValueError(f"num_samples exceeds dataset size: {len(self.dataset)}")
    indices = torch.randperm(len(self.dataset))[:num_samples]
    return self._cache[0][indices].to(self.dummy), self._cache[1][indices].to(self.dummy.device)

MNISTSampler.sample = _cached_sample
'''


def md_cell(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code_cell(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}


def build(steps_scale: float = 1.0) -> dict:
    nb = json.loads(STARTER.read_text(encoding="utf-8"))
    cells = nb["cells"]
    for i, src in CODE.items():
        assert "Fill me in" in "".join(cells[i]["source"]) or "Todo" in "".join(cells[i]["source"]), i
        cells[i]["source"] = src.splitlines(keepends=True)
    s77 = "".join(cells[77]["source"])
    k = s77.index("    def get_train_loss")
    cells[77]["source"] = (s77[:k] + LATENT_LOSS).splitlines(keepends=True)
    cells[1]["source"] = ("".join(cells[1]["source"]).rstrip() + "\ntorch.manual_seed(0)\nnp.random.seed(0)\nrandom.seed(0)\n"
                          "torch.backends.cuda.matmul.allow_tf32 = True\ntorch.set_num_threads(4)\n").splitlines(keepends=True)
    if steps_scale != 1.0:
        for i in (35, 52, 73, 78):
            s = "".join(cells[i]["source"])
            s = re.sub(r"num_steps\s*=\s*(\d+)", lambda m: f"num_steps = {max(20, int(int(m.group(1)) * steps_scale))}", s)
            s = s.replace("device = torch.device('cuda')", "device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')")
            cells[i]["source"] = s.splitlines(keepends=True)
    cells.insert(75, md_cell(NOTE_AFTER_74))
    cells.insert(55, md_cell(NOTE_AFTER_54))
    assert "class MNISTSampler" in "".join(cells[20]["source"])
    cells.insert(21, code_cell(FAST_SAMPLER))
    assert not any("Fill me in" in "".join(c["source"]) for c in cells)
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb["metadata"]["authors"] = [{"name": "ShaneLiu04", "url": "https://github.com/ShaneLiu04"}]
    return nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-exec", action="store_true")
    ap.add_argument("--steps-scale", type=float, default=1.0)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    nb = build(args.steps_scale)
    out = Path(args.out)
    out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", out)
    if args.no_exec:
        return
    import nbformat
    from nbclient import NotebookClient

    nbo = nbformat.read(out, as_version=4)
    NotebookClient(nbo, timeout=None, kernel_name="python3", resources={"metadata": {"path": str(ROOT)}}).execute()
    nbformat.write(nbo, out)
    n_img = sum(1 for c in nbo.cells if c.cell_type == "code" for o in c.get("outputs", []) if "image/png" in o.get("data", {}))
    print("executed; embedded figures:", n_img)


if __name__ == "__main__":
    main()
