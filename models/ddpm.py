"""Conditional DDPM baseline for step 1 (docs/onepagers/step1.md).

A UNet predicts the noise (Ho et al., 2020); linear beta schedule, T = 1000. Trained with 10% label dropout, so
classifier-free guidance (Ho & Salimans, 2022) is available at sampling time. Sampling is DDIM (eta = 0) on STEPS
evenly spaced timesteps: one sample costs STEPS network evaluations, twice that with guidance (w > 0).

- generate: DDIM from pure noise under the class, guidance w = cal["gen_knob"].
- swap_class: SDEdit (Meng et al., 2021): noise the real image to t* = cal["swap_depth"] * T, DDIM-denoise under the
  new class with guidance w = cal["swap_knob"].
- swap_style: the style handle (models/baseline.py) on the DDIM latent: DDIM-invert the image to x_T under its class,
  shift x_T, DDIM-decode under the same class; no guidance, so inversion and decoding are the same ODE.
"""

import math
from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from models.baseline import Baseline, load

T = 1000
STEPS = 50
NULL = 10  # the "no class" label used for guidance
P_UNCOND = 0.1
ABAR = torch.cumprod(1 - torch.linspace(1e-4, 0.02, T, dtype=torch.float64), 0).float()
GRID = torch.linspace(T - 1, 0, STEPS).round().long().tolist()  # DDIM timesteps, noisiest first


def abar(t: int) -> torch.Tensor:
    return ABAR[t] if t >= 0 else torch.tensor(1.0)  # t = -1: the clean image


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    freqs = torch.exp(-math.log(10000) * torch.arange(dim // 2) / (dim // 2))
    a = t.float()[:, None] * freqs
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int, emb: int):
        super().__init__()
        self.norm1, self.conv1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.emb = nn.Linear(emb, cout)
        self.norm2, self.conv2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x))) + self.emb(e)[:, :, None, None]
        return self.skip(x) + self.conv2(F.silu(self.norm2(h)))


class Attention(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.norm, self.qkv, self.out = nn.GroupNorm(8, c), nn.Conv2d(c, 3 * c, 1), nn.Conv2d(c, c, 1)

    def forward(self, x):
        n, c, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).flatten(2).transpose(1, 2).chunk(3, 2)
        a = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(a.transpose(1, 2).reshape(n, c, h, w))


class UNet(nn.Module):
    """28 -> 14 -> 7 px, one ResBlock per level each way, self-attention at 7 px; time + class embedding in every block."""

    def __init__(self, ch: tuple[int, int, int], emb: int):
        super().__init__()
        c0, c1, c2 = ch
        self.emb_dim = emb
        self.t_mlp = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.y_emb = nn.Embedding(NULL + 1, emb)
        self.inp = nn.Conv2d(1, c0, 3, padding=1)
        self.d0, self.down0 = ResBlock(c0, c0, emb), nn.Conv2d(c0, c0, 3, 2, 1)
        self.d1, self.down1 = ResBlock(c0, c1, emb), nn.Conv2d(c1, c1, 3, 2, 1)
        self.d2 = ResBlock(c1, c2, emb)
        self.mid1, self.attn, self.mid2 = ResBlock(c2, c2, emb), Attention(c2), ResBlock(c2, c2, emb)
        self.u2, self.u1, self.u0 = ResBlock(2 * c2, c2, emb), ResBlock(c2 + c1, c1, emb), ResBlock(c1 + c0, c0, emb)
        self.out = nn.Sequential(nn.GroupNorm(8, c0), nn.SiLU(), nn.Conv2d(c0, 1, 3, padding=1))

    def forward(self, x, t, y):
        e = self.t_mlp(timestep_embedding(t, self.emb_dim)) + self.y_emb(y)
        h0 = self.d0(self.inp(x), e)
        h1 = self.d1(self.down0(h0), e)
        h2 = self.d2(self.down1(h1), e)
        h = self.mid2(self.attn(self.mid1(h2, e)), e)
        h = self.u2(torch.cat([h, h2], 1), e)
        h = self.u1(torch.cat([F.interpolate(h, scale_factor=2), h1], 1), e)
        h = self.u0(torch.cat([F.interpolate(h, scale_factor=2), h0], 1), e)
        return self.out(h)


class DDPM(Baseline):
    GEN_KNOBS = (0.0, 0.5, 1.0, 2.0, 4.0)  # guidance w for generate, least guidance first
    SWAP_DEPTHS = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # t*/T for swap_class
    SWAP_KNOBS = (0.0, 1.0, 3.0)  # guidance w for swap_class

    def __init__(self, ch=(32, 64, 160), emb=128):
        super().__init__()
        self.config = {"ch": tuple(ch), "emb": emb}
        self.net = UNet(tuple(ch), emb)

    def loss(self, x, y, progress=1.0):  # progress (share of training done) is unused here
        x0, e = x * 2 - 1, torch.randn_like(x)
        t = torch.randint(0, T, (len(x),))
        a = ABAR[t].view(-1, 1, 1, 1)
        y = torch.where(torch.rand(len(y)) < P_UNCOND, NULL, y)
        return F.mse_loss(self.net(a.sqrt() * x0 + (1 - a).sqrt() * e, t, y), e)

    def eps(self, x, t, y, w):
        tt = torch.full((len(x),), max(t, 0))
        if w == 0:
            return self.net(x, tt, y)
        cond, uncond = self.net(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([y, torch.full_like(y, NULL)])).chunk(2)
        return cond + w * (cond - uncond)

    def ddim(self, x, y, ts, w):
        """DDIM along timesteps `ts`: decreasing denoises, increasing inverts; -1 is the clean image."""
        for t, s in zip(ts[:-1], ts[1:]):
            e = self.eps(x, t, y, w)
            x0 = (x - (1 - abar(t)).sqrt() * e) / abar(t).sqrt()
            x = abar(s).sqrt() * x0 + (1 - abar(s)).sqrt() * e
        return x

    def sample(self, labels, g, w):
        return to_image(self.ddim(torch.randn(len(labels), 1, 28, 28, generator=g), labels, GRID + [-1], w))

    def class_swap(self, images, labels, new_labels, g, depth, w):
        t = round(depth * (T - 1))
        x = abar(t).sqrt() * (images * 2 - 1) + (1 - abar(t)).sqrt() * torch.randn(images.shape, generator=g)
        return to_image(self.ddim(x, new_labels, [t] + [s for s in GRID if s < t] + [-1], w))

    def encode(self, images, labels):
        return self.ddim(images * 2 - 1, labels, [-1] + GRID[::-1], 0.0).flatten(1)

    def decode(self, u, labels):
        return to_image(self.ddim(u.view(-1, 1, 28, 28), labels, GRID + [-1], 0.0))


def to_image(x: torch.Tensor) -> torch.Tensor:
    return ((x + 1) / 2).clamp(0, 1)


seed0, seed1, seed2 = (partial(load, DDPM, "ddpm", s) for s in range(3))  # release baselines-v1
local0, local1, local2 = (partial(load, DDPM, "ddpm", s, local=True) for s in range(3))  # your own run
