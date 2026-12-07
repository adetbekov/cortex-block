"""Step-1 baselines without training: tiny instances go through the checkpoint path the workflow's bench step uses
(the local factory) and answer all three protocol methods with the right shapes; the released-checkpoint factory
refuses anything unpinned; the full-size models respect the shared parameter budget."""

import importlib

import pytest
import torch

from models import baseline, ddpm
from models.ddpm import DDPM
from models.hvae import HVAE

TINY = {
    "ddpm": lambda: DDPM(ch=(8, 8, 16), emb=16),
    "hvae": lambda: HVAE(widths=(16, 16, 8, 8), enc_blocks=(1, 1, 1, 1), groups=(1, 2, 1, 1), zdim=2),
}


@pytest.mark.parametrize("name", TINY)
def test_untrained_tiny_model_answers_the_protocol(name, tmp_path, monkeypatch):
    model = TINY[name]().eval()
    dim = model.encode(torch.rand(1, 1, 28, 28), torch.tensor([0])).shape[1]
    cal = {"gen_knob": model.GEN_KNOBS[1], "swap_depth": model.SWAP_DEPTHS[1], "swap_knob": model.SWAP_KNOBS[1],
           "directions": {a: torch.randn(10, dim) for a in ("thickness", "slant")},
           "slopes": {a: torch.ones(10) for a in ("thickness", "slant")}}
    monkeypatch.setattr(baseline, "CKPT_DIR", tmp_path)
    path = baseline.local_path(name, 0)  # where scripts/calibrate.py writes
    path.parent.mkdir()
    torch.save({"config": model.config, "state_dict": model.state_dict(), "cal": cal}, path)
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


def test_full_size_models_share_the_parameter_budget():
    n = [sum(p.numel() for p in m().parameters()) for m in (DDPM, HVAE)]
    assert max(n) <= 3_000_000 and max(n) <= 1.1 * min(n)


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
