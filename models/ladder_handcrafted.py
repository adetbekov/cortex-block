"""Variant 1a of step 1 (docs/onepagers/step1.md): a hand-crafted abstraction ladder. A setup check, not the claim.

Forward process (abstraction), levels k = 0..K, K = 50, image x in [0, 1]:
- blur, levels 1-33: heat dissipation (Rissanen et al., 2022), Gaussian sigma log-spaced 0.5 -> 20 px. Its far end is
  the downscale: at sigma = 20 px only the mean and the two lowest DCT frequencies keep more than 1% of their
  amplitude, an image of about 2x2 pixels;
- loss of contrast, levels 34-50: x -> m + c (x - m) towards the MNIST mean intensity m, c falling geometrically
  1 -> 0.001, and c = 0 at level K, where every image is the same constant;
- the class embedding on top: the class enters the network at every level (dropped 10% of the time in training, for
  guidance, as in the DDPM baseline).
Training input: z_k = D_k(x) + sigma eps, sigma = 0.01.

Reverse process (imagination), as Cold Diffusion (Bansal et al., 2022) with noise at every step (as in IHDM): the DDPM
baseline's UNet predicts x from (z_k, k, class), and the next level is z_{k-1} = D_{k-1}(x_hat) + delta eps,
delta = 0.0125. Without delta every image of a class would unfold into the same one, the class mean (the trap in 9.3).
Loss: MSE of x_hat against x.

How the protocol uses the ladder:
- generate: from the top (the constant + delta eps) down to level 0 under the class, guidance w = cal["gen_knob"];
  one network evaluation per level (two with guidance).
- swap_class: SDEdit with abstraction instead of noise: the input is taken up to level k* = cal["swap_depth"] * K and
  unfolded from there under the new class, guidance w = cal["swap_knob"].
- swap_style: the style handle (models/baseline.py) on the ladder's full latent: the noise of every reverse step that
  unfolds this very image, eps_k = (D_{k-1}(x) - D_{k-1}(x_hat(D_k(x)))) / delta (teacher forcing, the analogue of
  the DDPM's DDIM inversion). Decoding runs the reverse process with that noise, without guidance.
"""

import math
from functools import partial

import torch
import torch.nn.functional as F

from models.baseline import Baseline, load
from models.ddpm import NULL, P_UNCOND, T, UNet

K, BLUR = 50, 33  # levels in all, of them blur
SIGMA, DELTA = 0.01, 0.0125  # noise of the training inputs; noise added at each reverse step
MEAN = 0.1307  # MNIST mean intensity: the constant at the top
N = 28


def dct_matrix(n: int) -> torch.Tensor:
    """Orthonormal DCT-II: X = C x C^T, x = C^T X C."""
    i = torch.arange(n, dtype=torch.float64)
    c = torch.cos(math.pi * (2 * i[None] + 1) * i[:, None] / (2 * n)) * math.sqrt(2 / n)
    c[0] /= math.sqrt(2)
    return c.float()


DCT = dct_matrix(N)
_f = (torch.arange(N, dtype=torch.float64) * math.pi / N) ** 2
_sigma = torch.cat([torch.zeros(1), torch.logspace(math.log10(0.5), math.log10(20), BLUR, dtype=torch.float64),
                    torch.full((K - BLUR,), 20.0, dtype=torch.float64)])
ATTEN = torch.exp(-(_f[:, None] + _f[None]) * _sigma[:, None, None] ** 2 / 2).float()  # [K + 1, N, N]: heat kernel
CONTRAST = torch.cat([torch.ones(BLUR + 1), torch.logspace(-3 / (K - BLUR - 1), -3, K - BLUR - 1), torch.zeros(1)])


def degrade(x: torch.Tensor, k) -> torch.Tensor:
    """D_k(x): images [B, 1, N, N], level k an int or [B] of ints."""
    k = torch.as_tensor(k).expand(len(x))
    blurred = DCT.T @ (ATTEN[k] * (DCT @ x[:, 0] @ DCT.T)) @ DCT
    return (MEAN + CONTRAST[k][:, None, None] * (blurred - MEAN))[:, None]


class HandcraftedLadder(Baseline):
    GEN_KNOBS = (0.0, 0.5, 1.0, 2.0, 4.0)  # guidance w for generate, least guidance first
    SWAP_DEPTHS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.6, 0.8, 1.0)  # k*/K; denser where the class is expected to go
    SWAP_KNOBS = (0.0, 1.0, 3.0)  # guidance w for swap_class

    def __init__(self, ch=(32, 64, 160), emb=128):
        super().__init__()
        self.config = {"ch": tuple(ch), "emb": emb}
        self.net = UNet(tuple(ch), emb)

    def predict(self, z, k, y, w=0.0):
        """x_hat from the level-k state z, with classifier-free guidance w as in the DDPM."""
        t = torch.as_tensor(k).expand(len(z)) * (T // K)
        if w == 0:
            return (self.net(z * 2 - 1, t, y) + 1) / 2
        z2, t2, y2 = torch.cat([z, z]) * 2 - 1, torch.cat([t, t]), torch.cat([y, torch.full_like(y, NULL)])
        cond, uncond = self.net(z2, t2, y2).chunk(2)
        return (cond + w * (cond - uncond) + 1) / 2

    def x_hat(self, z, k, y, w=0.0):
        """predict() clipped to [0, 1] before it is degraded again (DDPM's x0 clipping); keeps guided chains in range."""
        return self.predict(z, k, y, w).clamp(0, 1)

    def loss(self, x, y, progress=1.0):  # progress (share of training done) is unused here
        k = torch.randint(1, K + 1, (len(x),))
        y = torch.where(torch.rand(len(y)) < P_UNCOND, NULL, y)
        return F.mse_loss(self.predict(degrade(x, k) + SIGMA * torch.randn_like(x), k, y), x)

    def unfold(self, z, k0, y, w, noise):
        """The reverse process from the level-k0 state z down to the image; noise(k) is the eps that makes level k-1."""
        for k in range(k0, 0, -1):
            x = self.x_hat(z, k, y, w)
            if k > 1:
                z = degrade(x, k - 1) + DELTA * noise(k)
        return x

    def sample(self, labels, g, w):
        z = MEAN + DELTA * torch.randn(len(labels), 1, N, N, generator=g)
        return self.unfold(z, K, labels, w, lambda k: torch.randn(z.shape, generator=g))

    def class_swap(self, images, labels, new_labels, g, depth, w):
        k0 = round(depth * K)
        z = degrade(images, k0) + DELTA * torch.randn(images.shape, generator=g)
        return self.unfold(z, k0, new_labels, w, lambda k: torch.randn(images.shape, generator=g))

    def encode(self, images, labels):
        """The noise of every reverse step (levels K..2, eps that makes level k-1) that reproduces the image's own ladder."""
        eps = [(degrade(images, k - 1) - degrade(self.x_hat(degrade(images, k), k, labels), k - 1)) / DELTA
               for k in range(K, 1, -1)]
        return torch.cat(eps, 1).flatten(1)

    def decode(self, u, labels):
        eps = u.view(len(u), K - 1, 1, N, N)
        return self.unfold(torch.full((len(u), 1, N, N), MEAN), K, labels, 0.0, lambda k: eps[:, K - k])


seed0, seed1, seed2 = (partial(load, HandcraftedLadder, "ladder_handcrafted", s) for s in range(3))  # release step1-v1
local0, local1, local2 = (partial(load, HandcraftedLadder, "ladder_handcrafted", s, local=True) for s in range(3))  # your own run
