"""evaluate_seed end to end on a synthetic world: class c = row c lit, style = the row's brightness."""

import numpy as np
import pytest
import torch
from torch import nn

from bench import evaluate
from bench.judges import Judge
from bench.reference_models import Noise

T, S = 2, 3  # thickness, slant columns of data.MORPHO


def draw(labels, brightness):
    x = torch.zeros(len(labels), 1, 10, 10)
    x[torch.arange(len(labels)), 0, labels] = brightness[:, None]
    return x


def fake_measure(images):
    out = np.full((len(images), 6), np.nan)
    out[:, T] = out[:, S] = images.amax(dim=(1, 2, 3)).numpy()
    return out


def row_judge():
    head = nn.Linear(100, 10, bias=False)
    head.weight.data = torch.eye(10).repeat_interleave(10, dim=1)  # class c sums row c
    return Judge(nn.Flatten(), head, [0.0], [1.0]).eval()


class Perfect:
    """Draws exactly the requested class and keeps or moves brightness as asked."""

    def generate(self, labels, g):
        return draw(labels, torch.rand(len(labels), generator=g) * 0.5 + 0.5)

    def swap_class(self, images, labels, new_labels, g):
        return draw(new_labels, images.amax(dim=(1, 2, 3)))

    def swap_style(self, images, labels, attribute, delta, g):
        return draw(labels, images.amax(dim=(1, 2, 3)) + delta)


@pytest.fixture
def world():
    g = torch.Generator().manual_seed(0)
    y = torch.arange(1000) % 10
    x = draw(y, torch.rand(1000, generator=g) * 0.5 + 0.5)
    return x, y, fake_measure(x)


def run(model, world, style=True):
    x, y, st = world
    return evaluate.evaluate_seed(
        model, row_judge(), x, y, st if style else None, seed=0, n_per_class=50, n_swap=200, measure=fake_measure
    )


def test_perfect_model_scores_top(world):
    m = run(Perfect(), world)
    assert m["plausibility"] == 1.0
    assert m["i1_recall"] > 0.9
    assert m["i2_class_swap_new_class"] == 1.0
    assert m["i2_class_swap_thickness_corr"] == pytest.approx(1.0)
    assert m["i2_style_swap_keep_class"] == 1.0
    assert m["i2_style_swap_thickness_changed"] == 1.0 and m["i2_style_swap_slant_changed"] == 1.0


def test_noise_scores_below_perfect(world):
    noise = Noise("morpho-mnist")
    noise.shape = (1, 10, 10)
    noise, perfect = run(noise, world, style=False), run(Perfect(), world, style=False)
    assert set(noise) == {"plausibility", "i1_recall", "i1_pairwise_distance", "i2_class_swap_new_class"}
    assert noise["plausibility"] < 0.5 < perfect["plausibility"]
    assert noise["i1_recall"] < perfect["i1_recall"]


def test_wrong_output_shape_is_rejected(world):
    class Broken(Perfect):
        def generate(self, labels, g):
            return torch.zeros(len(labels), 1, 28, 28)

    with pytest.raises(ValueError, match="expected"):
        run(Broken(), world)
