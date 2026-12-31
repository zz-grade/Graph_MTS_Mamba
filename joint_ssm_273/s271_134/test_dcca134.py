"""Independent small-window checks of the S271-134 prior."""

import pytest
import torch

from . import dcca134
from .prior import classification_prior


def test_train_trajectories_have_separate_boundaries():
    x = torch.randn(3, 35, 5, generator=torch.Generator().manual_seed(2021))
    lengths = [24, 30, 35]
    expected = torch.stack([dcca134.dcca_prior(row[:n]) for row, n in zip(x, lengths)]).mean(0)
    x[0, 24:] = float("nan")
    x[1, 30:] = float("nan")
    torch.testing.assert_close(classification_prior(x, lengths), expected, atol=0, rtol=0)
    with pytest.raises(ValueError):
        classification_prior(x, [23, 30, 35])


def reference(train, scale):
    profile = (train - train.mean(0)).cumsum(0)
    time = torch.arange(scale, dtype=train.dtype)
    design = torch.stack((torch.ones_like(time), time), dim=1)
    parts = []
    for start in range(len(profile) - scale + 1):
        y = profile[start:start + scale]
        fit = torch.linalg.lstsq(design, y).solution
        parts.append(y - design @ fit)
    rows = torch.cat(parts)
    unit = rows / rows.norm(dim=0)
    return unit.T @ unit


@pytest.mark.parametrize("scale", [3, 7, 24, 31])
def test_dcca_matches_independent_window_fits(scale, monkeypatch):
    x = torch.randn(31, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(9))
    expected = reference(x, scale)
    before = x.clone()
    direct = dcca134.dcca_prior(x, scale)
    monkeypatch.setattr(dcca134, "_BLOCK_ELEMENTS", 2 * scale * x.shape[1])
    blocked = dcca134.dcca_prior(x, scale)
    for result in (direct, blocked):
        torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
        assert torch.equal(result, result.T)
    assert torch.equal(x, before)


def test_dcca_signed_and_degenerate_channels():
    x = torch.arange(29, dtype=torch.float32)
    empty = torch.zeros_like(x)
    impulse = empty.clone()
    impulse[0] = 1  # The integrated profile has an exactly linear trend.
    data = torch.stack([x, 2 * x + 3, 7 - x, x * 0 + .1, empty, impulse], dim=1)
    actual = dcca134.dcca_prior(data.requires_grad_())
    expected = torch.tensor([1., 1., -1., 0., 0., 0.])
    torch.testing.assert_close(actual, expected.outer(expected))
    assert not actual.requires_grad


@pytest.mark.parametrize("scale", [2, 32, 3.5])
def test_dcca_invalid_scale(scale):
    with pytest.raises(ValueError, match="scale"):
        dcca134.dcca_prior(torch.ones(31, 4), scale)


@pytest.mark.parametrize("data", [
    torch.ones(24), torch.ones(24, 0), torch.full((24, 1), float("nan")),
    torch.full((24, 1), float("inf")), torch.ones(24, 1, dtype=torch.complex64),
])
def test_dcca_invalid_data(data):
    with pytest.raises(ValueError):
        dcca134.dcca_prior(data)
