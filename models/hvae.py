"""Hierarchical VAE baseline for step 1, VDVAE-like (Child, 2020) and class-conditional (docs/onepagers/step1.md).

A bottom-up encoder summarises the image at 28, 14, 7 and 1 px. The top-down decoder is a ladder of latent groups from
1x1 (coarse, global) down to 28x28 (fine, local). Group i has a prior p(z_i | z_<i, y) and a posterior
q(z_i | z_<i, x, y); the class y enters the top-down state at every resolution. Bernoulli likelihood on pixel
intensities; loss = negative ELBO in nats per pixel. Blocks, the 1x1 convs at 1 px and the init scaling follow VDVAE.

How the protocol uses the ladder:
- generate: every group drawn from the prior under the class, at temperature cal["gen_knob"].
- swap_class: the top `keep` = cal["swap_depth"] groups are the input's posterior means (computed under its own
  class) and are kept; every group below is redrawn from the prior under the new class at temperature
  cal["swap_knob"]. Given the class, the top groups hold what is global about this particular image (on MNIST, where
  stroke thickness and slant can live); the groups below draw the strokes, which must change with the class.
  keep = 0 is plain generation of the new class; keep = all groups re-decodes every input latent under the new class.
- swap_style: the style handle (models/baseline.py) on the posterior means of all groups, decoded under the same class.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from models.baseline import Baseline, load

RES = (1, 7, 14, 28)  # top-down order
KL_WARMUP = 0.2  # share of training over which the KL weight ramps 0 -> 1 (as in NVAE); against early collapse


class PixelLinear(nn.Linear):
    """A 1x1 conv on a 1x1 map, as a matmul: oneDNN's conv path is very slow for that shape on CPU."""

    def forward(self, x):
        return super().forward(x.flatten(1))[:, :, None, None]


def conv(cin: int, cout: int, k: int, res: int) -> nn.Module:
    return PixelLinear(cin, cout) if res == 1 else nn.Conv2d(cin, cout, k, padding=k // 2)


class Block(nn.Module):
    """VDVAE bottleneck block: GELU before each of conv 1x1 -> 3x3 -> 3x3 -> 1x1 (3x3 -> 1x1 at 1 px)."""

    def __init__(self, cin, cmid, cout, res, residual=False, zero_last=False, scale_last=1.0):
        super().__init__()
        k = 3 if res > 2 else 1
        self.convs = nn.ModuleList([conv(cin, cmid, 1, res), conv(cmid, cmid, k, res), conv(cmid, cmid, k, res), conv(cmid, cout, 1, res)])
        self.residual = residual
        if zero_last:
            nn.init.zeros_(self.convs[-1].weight)
            nn.init.zeros_(self.convs[-1].bias)
        self.convs[-1].weight.data *= scale_last

    def forward(self, x):
        h = x
        for c in self.convs:
            h = c(F.gelu(h))
        return x + h if self.residual else h


class Group(nn.Module):
    """One latent group of the top-down ladder (VDVAE DecBlock)."""

    def __init__(self, w, mid, zdim, res, n_groups):
        super().__init__()
        self.zdim = zdim
        self.enc = Block(2 * w, mid, 2 * zdim, res)
        self.prior = Block(w, mid, 2 * zdim + w, res, zero_last=True)
        self.z_proj = conv(zdim, w, 1, res)
        self.z_proj.weight.data *= n_groups**-0.5
        self.resnet = Block(w, mid, w, res, residual=True, scale_last=n_groups**-0.5)


def gaussian_kl(m1, logs1, m2, logs2):
    return -0.5 + logs2 - logs1 + 0.5 * ((2 * logs1).exp() + (m1 - m2) ** 2) / (2 * logs2).exp()


class HVAE(Baseline):
    GEN_KNOBS = (1.0, 0.9, 0.8, 0.7, 0.6)  # prior temperature for generate, least change first
    SWAP_KNOBS = (1.0, 0.8, 0.6)  # prior temperature of the redrawn groups in swap_class

    def __init__(self, widths=(192, 192, 64, 32), enc_blocks=(2, 4, 3, 2), groups=(2, 10, 4, 2), zdim=16, bottleneck=0.25):
        """widths, enc_blocks, groups: per resolution in RES order (1, 7, 14, 28 px); bottleneck: inner width / width."""
        super().__init__()
        self.config = {"widths": tuple(widths), "enc_blocks": tuple(enc_blocks), "groups": tuple(groups), "zdim": zdim,
                       "bottleneck": bottleneck}
        w = dict(zip(RES, widths))
        mid = {r: int(w[r] * bottleneck) for r in RES}
        n_enc, n_groups = sum(enc_blocks), sum(groups)
        self.SWAP_DEPTHS = tuple(range(n_groups, -1, -1))  # `keep`: input groups kept, most kept first

        # bottom-up: 28 -> 14 -> 7 -> 1 px
        self.inp = conv(1, w[28], 3, 28)
        self.enc = nn.ModuleDict({
            str(r): nn.ModuleList([Block(w[r], mid[r], w[r], r, True, scale_last=n_enc**-0.5) for _ in range(n)])
            for r, n in zip(RES, enc_blocks)
        })
        up = RES[::-1]
        self.enc_in = nn.ModuleDict({str(r): width_change(w[p], w[r], r) for p, r in zip(up, up[1:])})

        # top-down: 1 -> 7 -> 14 -> 28 px
        self.res_of = [r for r, n in zip(RES, groups) for _ in range(n)]
        self.groups = nn.ModuleList([Group(w[r], mid[r], zdim, r, n_groups) for r in self.res_of])
        self.bias = nn.ParameterDict({str(r): nn.Parameter(torch.zeros(1, w[r], r, r)) for r in RES})
        self.y_emb = nn.ModuleDict({str(r): nn.Embedding(10, w[r]) for r in RES})
        self.dec_in = nn.ModuleDict({str(r): width_change(w[p], w[r], r) for p, r in zip(RES, RES[1:])})
        self.out = nn.Conv2d(w[28], 1, 1)

    def bottom_up(self, x):
        acts, h = {}, self.inp(x)
        for r in reversed(RES):
            if r != 28:
                h = self.enc_in[str(r)](F.adaptive_avg_pool2d(h, r))
            for block in self.enc[str(r)]:
                h = block(h)
            acts[r] = h
        return acts

    def top_down(self, y, acts=None, given=(), t=1.0, g=None, posterior_mean=False):
        """Group i takes given[i] if there is one; else the posterior (when `acts` are given), mean or sample;
        else the prior at temperature t. Returns Bernoulli logits, the latents used, and the KL summed per image."""
        h, zs, kl = None, [], torch.zeros(len(y))
        for i, (group, r) in enumerate(zip(self.groups, self.res_of)):
            if h is None or h.shape[-1] != r:
                start = self.bias[str(r)] + self.y_emb[str(r)](y)[:, :, None, None]
                h = start if h is None else start + self.dec_in[str(r)](F.interpolate(h, size=r))
            pm, plogs, feat = group.prior(h).split([group.zdim, group.zdim, h.shape[1]], 1)
            if i < len(given):
                z = given[i]
            elif acts is not None:
                qm, qlogs = group.enc(torch.cat([h, acts[r]], 1)).chunk(2, 1)
                z = qm if posterior_mean else qm + qlogs.exp() * torch.randn_like(qm)
                kl = kl + gaussian_kl(qm, qlogs, pm, plogs).flatten(1).sum(1)
            else:
                z = pm + plogs.exp() * t * torch.randn(pm.shape, generator=g)
            h = group.resnet(h + feat + group.z_proj(z))
            zs.append(z)
        return self.out(h), zs, kl

    def loss(self, x, y, progress=1.0):
        logits, _, kl = self.top_down(y, acts=self.bottom_up(x))
        rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").flatten(1).sum(1)
        return ((rec + min(1.0, progress / KL_WARMUP) * kl) / x[0].numel()).mean()

    def sample(self, labels, g, t):
        return torch.sigmoid(self.top_down(labels, t=t, g=g)[0])

    def class_swap(self, images, labels, new_labels, g, keep, t):
        zs = self.top_down(labels, acts=self.bottom_up(images), posterior_mean=True)[1]
        return torch.sigmoid(self.top_down(new_labels, given=zs[:keep], t=t, g=g)[0])

    def encode(self, images, labels):
        zs = self.top_down(labels, acts=self.bottom_up(images), posterior_mean=True)[1]
        return torch.cat([z.flatten(1) for z in zs], 1)

    def decode(self, u, labels):
        sizes = [self.config["zdim"] * r * r for r in self.res_of]
        zs = [z.view(len(u), -1, r, r) for z, r in zip(u.split(sizes, 1), self.res_of)]
        return torch.sigmoid(self.top_down(labels, given=zs)[0])


def width_change(cin: int, cout: int, res: int) -> nn.Module:
    return conv(cin, cout, 1, res) if cin != cout else nn.Identity()


seed0, seed1, seed2 = (partial(load, HVAE, "hvae", s) for s in range(3))  # release baselines-v1
local0, local1, local2 = (partial(load, HVAE, "hvae", s, local=True) for s in range(3))  # your own run
