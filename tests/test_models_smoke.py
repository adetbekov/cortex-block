"""Step-1 models without training: tiny instances go through the checkpoint path the workflow's bench step uses
(the local factory) and answer all three protocol methods with the right shapes; the released-checkpoint factory
refuses anything unpinned; the full-size models respect the shared parameter budget; the parts of 1a-1c that are
easy to get silently wrong (label leaks, inversions, the essence probe) are pinned down."""

import importlib

import pytest
import torch
from torch import nn

from bench.judges import Judge
from models import baseline, ddpm, ladder_handcrafted
from models.ddpm import DDPM
from models.hvae import HVAE
from models.ladder_free import Ladder
from models.ladder_handcrafted import HandcraftedLadder
from scripts import essence
from scripts.train_model import MODELS

TINY_LADDER = {"widths": (16, 16, 8, 8), "enc_blocks": (1, 1, 1, 1), "groups": (1, 2, 1, 1), "zdim": 2}
TINY = {
    "ddpm": lambda: DDPM(ch=(8, 8, 16), emb=16),
    "hvae": lambda: HVAE(**TINY_LADDER),
    "ladder_handcrafted": lambda: HandcraftedLadder(ch=(8, 8, 16), emb=16),
    "ladder_label": lambda: Ladder(essence="label", **TINY_LADDER),
    "ladder_free": lambda: Ladder(**TINY_LADDER),
    "ladder_flat": lambda: Ladder(flat=True, **TINY_LADDER),
}


def calibrated(model):
    """`cal` as scripts/calibrate.py leaves it, with made-up values."""
    model.cal = model.fit(torch.rand(20, 1, 28, 28), torch.arange(10).repeat(2))
    dim = model.encode(torch.rand(1, 1, 28, 28), torch.tensor([0])).shape[1]
    model.cal.update({"gen_knob": model.GEN_KNOBS[1], "swap_depth": model.SWAP_DEPTHS[len(model.SWAP_DEPTHS) // 2],
                      "swap_knob": model.SWAP_KNOBS[1], "directions": {a: torch.randn(10, dim) for a in ("thickness", "slant")},
                      "slopes": {a: torch.ones(10) for a in ("thickness", "slant")}})
    return model


@pytest.mark.parametrize("name", TINY)
def test_untrained_tiny_model_answers_the_protocol(name, tmp_path, monkeypatch):
    with torch.no_grad():
        model = calibrated(TINY[name]().eval())
    monkeypatch.setattr(baseline, "CKPT_DIR", tmp_path)
    path = baseline.local_path(name, 0)  # where scripts/calibrate.py writes
    path.parent.mkdir()
    torch.save({"config": model.config, "state_dict": model.state_dict(), "cal": model.cal}, path)
    model = importlib.import_module(f"models.{name}").local0("morpho-mnist")

    g = torch.Generator().manual_seed(0)
    x, y = torch.rand(3, 1, 28, 28), torch.tensor([1, 5, 9])
    outs = [
        model.generate(y, g),
        model.swap_class(x, y, (y + 1) % 10, g),
        model.swap_style(x, y, "thickness", torch.tensor([1.0, -1.0, 0.5]), g),
    ]
    for out in outs:
        assert out.shape == (3, 1, 28, 28) and out.isfinite().all()


def test_release_factory_refuses_an_unpinned_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "CKPT_DIR", tmp_path)
    torch.save({}, tmp_path / "baseline-ddpm-s0.pt")  # e.g. a retrained one: not the release asset
    with pytest.raises(RuntimeError, match="local0"):
        ddpm.seed0("morpho-mnist")


def test_release_loader_refuses_a_checkpoint_that_was_never_released(tmp_path, monkeypatch):
    monkeypatch.setattr(baseline, "CKPT_DIR", tmp_path)
    with pytest.raises(RuntimeError, match="ladder_free:local5"):
        baseline.load(Ladder, "ladder_free", 5, "morpho-mnist")  # no training seed 5 in any release: no download


def test_full_size_models_share_the_parameter_budget():
    n = {name: sum(p.numel() for p in m().parameters()) for name, m in MODELS.items()}
    assert all(2_400_000 <= v <= 2_640_000 for v in n.values()), n  # docs/onepagers/step1.md
    assert max(n.values()) <= 1.1 * min(n.values())


@pytest.mark.parametrize("name", ["ladder_free", "ladder_flat"])
def test_label_free_models_never_read_the_label_in_training(name):
    model, x, y = TINY[name](), torch.rand(8, 1, 28, 28), torch.arange(8)
    torch.manual_seed(0)
    a = model.loss(x, y)
    torch.manual_seed(0)
    assert torch.equal(a, model.loss(x, (y + 3) % 10))


@torch.no_grad()
def test_nested_dropout_unfolds_the_cut_images_from_the_essence_alone():
    model, x, y = TINY["ladder_free"]().eval(), torch.rand(4, 1, 28, 28), torch.zeros(4, dtype=torch.long)
    acts = model.bottom_up(x)
    cut = torch.tensor([True, False, True, False])
    torch.manual_seed(0)
    _, zs, kl = model.top_down(y, acts=acts, cut=cut)
    torch.manual_seed(0)
    _, _, kl_essence_only = model.top_down(y, acts=acts, given=(), cut=torch.ones(4, dtype=torch.bool))
    _, _, kl_full = model.top_down(y, acts=acts, posterior_mean=True)
    assert torch.allclose(kl[cut], kl_essence_only[cut]) and (kl[~cut] > kl_essence_only[~cut]).all()
    assert torch.allclose(kl[~cut], kl_full[~cut], rtol=0.5)  # posterior samples vs means: same order


@torch.no_grad()
def test_handcrafted_ladder_inversion_retraces_the_image_ladder():
    model, x, y = TINY["ladder_handcrafted"]().eval(), torch.rand(3, 1, 28, 28), torch.tensor([1, 5, 9])
    model.net.out[-1].weight.data *= 0.01  # a random UNet amplifies float error over 50 steps; a trained one denoises
    top = ladder_handcrafted.degrade(x, ladder_handcrafted.K)
    assert torch.allclose(top, torch.full_like(x, ladder_handcrafted.MEAN)) and torch.allclose(ladder_handcrafted.degrade(x, 0), x, atol=1e-5)
    # the decoded noise reproduces every level of the input's own ladder, so the last step sees D_1(x)
    expected = model.x_hat(ladder_handcrafted.degrade(x, 1), 1, y)
    assert torch.allclose(model.decode(model.encode(x, y), y), expected, atol=1e-4)


@torch.no_grad()
@pytest.mark.parametrize("name", ["ladder_label", "ladder_free", "ladder_flat"])
def test_class_swap_without_a_shift_keeping_every_group_is_the_reconstruction(name):
    model, x, y = calibrated(TINY[name]().eval()), torch.rand(3, 1, 28, 28), torch.tensor([1, 5, 9])
    g = torch.Generator().manual_seed(0)
    swapped = model.class_swap(x, y, (y + 1) % 10, g, model.SWAP_DEPTHS[0], 0.0)
    assert torch.allclose(swapped, model.decode(model.encode(x, y), y), atol=1e-5)


def test_essence_probe_reads_a_linearly_coded_class():
    y = torch.arange(1000) % 10
    z = torch.nn.functional.one_hot(y, 10) * 3 + 0.3 * torch.randn(1000, 10)
    assert essence.probe(z[:500], y[:500], z[500:], y[500:]) > 0.99


@torch.no_grad()
def test_essence_diversity_runs_and_the_ablation_has_none_within_an_essence():
    judge = Judge(nn.Flatten(), nn.Linear(784, 10), [0.0], [1.0]).eval()
    x, y = torch.rand(400, 1, 28, 28), torch.arange(400) % 10
    flat, _ = essence.diversity(calibrated(TINY["ladder_flat"]().eval()), judge, x, y)
    free, show = essence.diversity(calibrated(TINY["ladder_free"]().eval()), judge, x, y)
    assert flat["within"] < 1e-3 < free["within"] and show.shape == (10 * essence.N_SHOW * 9, 1, 28, 28)


def test_style_handle_moves_a_linear_attribute_by_delta():
    # per class: an isotropic latent cloud, an attribute linear in it, and one unmeasured (NaN) outlier to be skipped
    cloud = torch.cat([torch.eye(6), -torch.eye(6), torch.full((1, 6), 100.0)])
    u, y = cloud.repeat(10, 1), torch.arange(10).repeat_interleave(len(cloud))
    w = torch.randn(10, 6, generator=torch.Generator().manual_seed(0))
    attr = (u * w[y]).sum(1) + y
    attr[len(cloud) - 1 :: len(cloud)] = float("nan")
    d, slope = baseline.fit_directions(u, y, attr)
    change = ((2.0 / slope[y])[:, None] * d[y] * w[y]).sum(1)
    assert torch.allclose(change, torch.full_like(change, 2.0), atol=1e-4)
