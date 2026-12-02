import numpy as np
import pytest
import torch

from bench import data, metrics


def test_accuracy():
    logits = torch.tensor([[2.0, 1.0], [0.0, 3.0], [5.0, 0.0]])
    assert metrics.accuracy(logits, torch.tensor([0, 1, 1])) == pytest.approx(2 / 3)


def test_identical_images_have_zero_pairwise_distance():
    assert metrics.mean_pairwise_distance(torch.ones(5, 8)) == 0.0


def test_pairwise_distance_of_two_points():
    assert metrics.mean_pairwise_distance(torch.tensor([[0.0, 0.0], [3.0, 4.0]])) == pytest.approx(5.0)


def test_recall_of_identical_sets_is_one():
    x = torch.randn(50, 8, generator=torch.Generator().manual_seed(0))
    assert metrics.knn_recall(x, x.clone()) == 1.0


def test_recall_of_far_fake_is_zero():
    g = torch.Generator().manual_seed(0)
    real, fake = torch.randn(50, 8, generator=g), torch.randn(50, 8, generator=g) + 100
    assert metrics.knn_recall(real, fake) == 0.0


def test_recall_of_collapsed_fake_is_low():
    real = torch.randn(200, 8, generator=torch.Generator().manual_seed(0))
    assert metrics.knn_recall(real, real[:1].repeat(200, 1)) <= 1 / 200


def test_pearson_identical_and_nan_rows_dropped():
    a = np.array([1.0, 2.0, 3.0, np.nan, 5.0])
    assert metrics.pearson(a, a) == pytest.approx(1.0)
    assert metrics.pearson(a, -a) == pytest.approx(-1.0)


def test_pearson_constant_is_nan():
    assert np.isnan(metrics.pearson(np.ones(5), np.arange(5.0)))


def _stroke(width: int, slant: int = 0) -> torch.Tensor:
    """A vertical bar `width` px wide, sheared by `slant` px over its height."""
    img = torch.zeros(1, 28, 28)
    for row in range(4, 24):
        shift = slant * (24 - row) // 20
        img[0, row, 12 + shift : 12 + shift + width] = 1.0
    return img


def test_morpho_measures_thickness_and_slant_direction():
    m = data.measure(torch.stack([_stroke(2), _stroke(5), _stroke(2, slant=8)]))
    t, s = data.MORPHO.index("thickness"), data.MORPHO.index("slant")
    assert m[1, t] > m[0, t] + 1.5
    assert abs(m[0, s]) < 0.1 and abs(m[2, s]) > 0.2


def test_measure_survives_empty_image():
    m = data.measure(torch.zeros(2, 1, 28, 28))
    assert m.shape == (2, len(data.MORPHO))
