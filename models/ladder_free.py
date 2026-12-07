"""Variant 1c of step 1 (docs/onepagers/step1.md): a learned abstraction ladder without labels. Also the shared code
of 1b (models/ladder_label.py) and of the ablation (models/ladder_flat.py).

The ladder is the VDVAE-like stack of the HVAE baseline (models/hvae.py) with the class taken out of every level. The
bottom-up encoder abstracts the image at 28, 14, 7 and 1 px (the forward process); the top-down ladder of latent
groups (2 at 1 px, 10 at 7, 4 at 14, 2 at 28) inverts it: group i is drawn from p(z_i | z_<i), so each level unfolds
a finer one from the coarser ones plus noise (docs/plan.md, 4.1). Loss: the negative ELBO, as for the HVAE.

The essence z_T is the first group, 16 numbers at 1 px. Left alone, the top of a VDVAE-like ladder stays empty: in
three short pilots (2,000 steps, held-out tail) a linear probe read the class off z_T of 1b / 1c at 0.31-0.48. Three
things make z_T the essence:
- its posterior reads the 7 px map through a learned pooling (one 7x7 weight map per channel) instead of the average,
  which keeps where the strokes are;
- z_T enters the state at every resolution, as the label does in the conditional HVAE (generative skip connections,
  Dieng et al., 2019), so the decoder leans on it from the start;
- nested dropout below z_T, as in the ordered codes of FlexTok: for a share P_CUT of the training images every group
  below z_T is drawn from its prior instead of the posterior and costs no KL, so the image has to be unfolded from
  z_T alone. Both kinds of image get an evidence lower bound (the cut one with q(groups below | x) = their prior).
- 1c, essence="free": prior N(0, I), no label read in training. Ordered codes with a stochastic decoder (FlexTok,
  Semanticist, CoFi-UCGen; docs/related-work-2025-2026.md) work the same way: the mechanism is not new, the claim is
  the thesis plus the bench.
- 1b, essence="label": prior N(e_y, I), e_y a fixed code per class (CODE x the y-th unit vector): the encoder's top is
  tied to the label, and the label enters only through that prior. (Learned e_y drifted together in a pilot.)
- the ablation, flat=True: 1c with the ladder collapsed to one level. Every layer below the essence is a deterministic
  residual block (more of them, to keep the parameter budget), so one essence gives exactly one image.
For all three, a class becomes an essence after training through the Gaussian of the essences (posterior means) of
that class's held-out-tail images (`fit`, run by scripts/calibrate.py); for 1c that is the only place labels are read.

How the protocol uses the ladder:
- generate: an essence of the class at temperature cal["gen_knob"], every group below drawn from its prior at the same
  temperature.
- swap_class: essence arithmetic. The input's essence (posterior mean) moves by alpha = cal["swap_knob"] times the
  difference of the two class means of the essence (held-out tail); the next keep = cal["swap_depth"] groups keep the
  input's posterior means; the rest is redrawn from the prior at the generation temperature.
- swap_style: the style handle (models/baseline.py) on the posterior means of every group, as for the HVAE.
"""

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from models.baseline import batched, load
from models.hvae import HVAE, KL_WARMUP, RES, Block, Group, gaussian_kl

FLAT_BLOCKS = (1, 32, 8, 4)  # ablation: deterministic blocks below the essence per resolution, RES order (budget)
P_CUT = 0.25  # nested dropout: share of training images unfolded from z_T alone
CODE = 3.0  # 1b: length of the fixed class codes e_y (distinct codes are CODE * sqrt(2) apart)


class Ladder(HVAE):
    SWAP_KNOBS = (1.0, 1.5, 2.0)  # alpha of the essence shift in swap_class, least change first

    def __init__(self, essence: str = "free", flat: bool = False, **hvae):
        super().__init__(**hvae)
        self.config.update(essence=essence, flat=flat)
        del self.y_emb  # the class enters no level; the essence does
        w = dict(zip(RES, self.config["widths"]))
        self.z_in = nn.ModuleDict({str(r): nn.Linear(self.config["zdim"], w[r]) for r in RES[1:]})
        self.pool = nn.Conv2d(w[7], w[7], 7, groups=w[7])  # 7 px -> 1 px: one learned 7x7 map per channel
        if essence == "label":
            self.register_buffer("e_y", CODE * torch.eye(10, self.config["zdim"]))
        if flat:
            b = self.config["bottleneck"]
            res = [r for r, n in zip(RES, FLAT_BLOCKS) for _ in range(n)]
            blocks = [Block(w[r], int(w[r] * b), w[r], r, residual=True, scale_last=len(res) ** -0.5) for r in res]
            self.groups = nn.ModuleList([self.groups[0], *blocks])
            self.res_of = [1, *res]
        n_latent = sum(isinstance(m, Group) for m in self.groups)
        self.SWAP_DEPTHS = tuple(range(n_latent - 1, -1, -1))  # `keep`: groups below the essence kept, most first

    def bottom_up(self, x):
        """HVAE.bottom_up, but the 7 px map reaches 1 px through the learned pooling instead of the average: the
        average throws away where the strokes are, and z_T was then the same for every image (pilot 3: 0.000 spread
        of its posterior means)."""
        acts, h = {}, self.inp(x)
        for r in reversed(RES):
            if r != 28:
                h = self.enc_in[str(r)](self.pool(h) if r == 1 else F.adaptive_avg_pool2d(h, r))
            for block in self.enc[str(r)]:
                h = block(h)
            acts[r] = h
        return acts

    def top_down(self, y, acts=None, given=(), t=1.0, g=None, posterior_mean=False, cut=None):
        """HVAE.top_down with the essence in place of the class: the state at every resolution starts from a learned
        bias plus z_T; group 0 is z_T with a fixed prior (N(e_y, I) for 1b, N(0, I) otherwise); a deterministic layer
        takes no latent. `y` is read only by 1b's prior (and for the batch size). `cut` [N] bool: nested dropout, those
        images take every group below z_T from the prior even when `acts` are given."""
        h, zs, kl = None, [], torch.zeros(len(y))
        for layer, r in zip(self.groups, self.res_of):
            if h is None or h.shape[-1] != r:
                start = self.bias[str(r)].expand(len(y), -1, -1, -1)
                if zs:
                    start = start + self.z_in[str(r)](zs[0].flatten(1))[:, :, None, None]
                h = start if h is None else start + self.dec_in[str(r)](F.interpolate(h, size=r))
            if not isinstance(layer, Group):
                h = layer(h)
                continue
            pm, plogs, feat = layer.prior(h).split([layer.zdim, layer.zdim, h.shape[1]], 1)
            if not zs:
                pm = self.e_y[y][:, :, None, None] if self.config["essence"] == "label" else torch.zeros_like(pm)
                plogs = torch.zeros_like(plogs)
            if len(zs) < len(given):
                z = given[len(zs)]
            elif acts is not None:
                qm, qlogs = layer.enc(torch.cat([h, acts[r]], 1)).chunk(2, 1)
                z = qm if posterior_mean else qm + qlogs.exp() * torch.randn_like(qm)
                d = gaussian_kl(qm, qlogs, pm, plogs).flatten(1).sum(1)
                if zs and cut is not None:
                    z = torch.where(cut[:, None, None, None], pm + plogs.exp() * torch.randn_like(pm), z)
                    d = d * ~cut
                kl = kl + d
            else:
                z = pm + plogs.exp() * t * torch.randn(pm.shape, generator=g)
            h = layer.resnet(h + feat + layer.z_proj(z))
            zs.append(z)
        return self.out(h), zs, kl

    def loss(self, x, y, progress=1.0):
        """Negative ELBO in nats per pixel, as HVAE.loss, with nested dropout below the essence."""
        if self.config["essence"] != "label":
            y = torch.zeros_like(y)  # 1c and the ablation never see a label
        logits, _, kl = self.top_down(y, acts=self.bottom_up(x), cut=torch.rand(len(x)) < P_CUT)
        rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").flatten(1).sum(1)
        return ((rec + min(1.0, progress / KL_WARMUP) * kl) / x[0].numel()).mean()

    def essence(self, images):
        """z_T of each image: the posterior mean of the first group, [N, zdim]."""
        return self.top_down(torch.zeros(len(images), dtype=torch.long), acts=self.bottom_up(images), posterior_mean=True)[1][0].flatten(1)

    @torch.no_grad()
    def fit(self, images, labels):
        """Per class: mean and Cholesky factor of the covariance of the essences of the held-out-tail images."""
        e = batched(self.essence, images)
        mean = torch.stack([e[labels == c].mean(0) for c in range(10)])
        cov = torch.stack([torch.cov(e[labels == c].T) for c in range(10)]) + 1e-4 * torch.eye(e.shape[1])
        return {"essence_mean": mean, "essence_chol": torch.linalg.cholesky(cov)}

    def class_essence(self, labels, g, t):
        """An essence for each class id: a draw from the class's fitted Gaussian at temperature t."""
        eps = torch.randn(len(labels), self.config["zdim"], generator=g)
        return self.cal["essence_mean"][labels] + t * (self.cal["essence_chol"][labels] @ eps[:, :, None])[:, :, 0]

    def unfold(self, z, labels, g, t):
        """Images from essences z [N, zdim]; every group below is drawn from its prior at temperature t."""
        return torch.sigmoid(self.top_down(labels, given=[z[:, :, None, None]], t=t, g=g)[0])

    def sample(self, labels, g, t):
        return self.unfold(self.class_essence(labels, g, t), labels, g, t)

    def class_swap(self, images, labels, new_labels, g, keep, alpha):
        zs = self.top_down(labels, acts=self.bottom_up(images), posterior_mean=True)[1]
        m = self.cal["essence_mean"]
        zs[0] = zs[0] + alpha * (m[new_labels] - m[labels])[:, :, None, None]
        return torch.sigmoid(self.top_down(new_labels, given=zs[: 1 + keep], t=self.cal["gen_knob"], g=g)[0])

    def decode(self, u, labels):
        res = [r for m, r in zip(self.groups, self.res_of) if isinstance(m, Group)]
        zs = [z.view(len(u), -1, r, r) for z, r in zip(u.split([self.config["zdim"] * r * r for r in res], 1), res)]
        return torch.sigmoid(self.top_down(labels, given=zs)[0])


seed0, seed1, seed2 = (partial(load, Ladder, "ladder_free", s) for s in range(3))  # release step1-v1
local0, local1, local2 = (partial(load, Ladder, "ladder_free", s, local=True) for s in range(3))  # your own run
