"""Learnable Spectral Decomposition.

The property that makes LSD safe to drop into a forecasting model is that it is
lossless: the band masks form a partition of unity over the rFFT grid, so the
components always sum back to the input and the decomposition can neither
create nor destroy energy, whatever the optimiser does to the centres.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch

from src.layers.lsd import LearnableSpectralDecomposition, periods_from_centres

SEQ_LEN = 96


def _build(**kwargs) -> LearnableSpectralDecomposition:
    return LearnableSpectralDecomposition(seq_len=SEQ_LEN, **kwargs)


def test_masks_form_a_partition_of_unity():
    lsd = _build(n_bands=3)
    masks = lsd.masks()
    assert masks.shape == (4, SEQ_LEN // 2 + 1)
    torch.testing.assert_close(masks.sum(dim=0), torch.ones(SEQ_LEN // 2 + 1))
    assert torch.all(masks >= 0)


def test_components_reconstruct_the_input_exactly():
    torch.manual_seed(0)
    lsd = _build(n_bands=4)
    x = torch.randn(3, SEQ_LEN, 7)
    components = lsd(x)

    assert len(components) == 5  # trend + 4 seasonal
    torch.testing.assert_close(sum(components), x, rtol=1e-4, atol=1e-5)


def test_reconstruction_survives_perturbed_parameters():
    """Losslessness must not depend on the initialisation staying put."""
    torch.manual_seed(0)
    lsd = _build(n_bands=3)
    with torch.no_grad():
        lsd.centre_raw.add_(torch.randn_like(lsd.centre_raw) * 3.0)
        lsd.width_raw.add_(torch.randn_like(lsd.width_raw) * 3.0)

    x = torch.randn(2, SEQ_LEN, 5)
    torch.testing.assert_close(sum(lsd(x)), x, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(
        lsd.masks().sum(dim=0), torch.ones(SEQ_LEN // 2 + 1), rtol=1e-5, atol=1e-6
    )


def test_trend_band_is_pinned_to_dc():
    lsd = _build(n_bands=3)
    assert float(lsd.band_centres()[0].detach()) == 0.0
    # And the trend mask must actually dominate the DC bin.
    masks = lsd.masks()
    assert int(torch.argmax(masks[:, 0])) == 0


def test_centres_stay_inside_the_representable_band_under_extreme_updates():
    lsd = _build(n_bands=3)
    with torch.no_grad():
        lsd.centre_raw.fill_(1e4)
    assert torch.all(lsd.band_centres() <= 0.5)
    with torch.no_grad():
        lsd.centre_raw.fill_(-1e4)
    assert torch.all(lsd.band_centres() >= 0.0)


def test_widths_never_collapse_below_the_floor():
    lsd = _build(n_bands=3, min_width=0.02)
    with torch.no_grad():
        lsd.width_raw.fill_(-1e4)
    assert torch.all(lsd.band_widths() >= 0.02)


def test_a_band_isolates_the_tone_it_is_centred_on():
    """A two-tone signal must separate into the band that owns each tone."""
    t = torch.arange(SEQ_LEN, dtype=torch.float32)
    slow, fast = 1 / 24, 1 / 4
    x = (torch.sin(2 * math.pi * slow * t) + torch.sin(2 * math.pi * fast * t)).view(1, -1, 1)

    lsd = _build(n_bands=2, init_centres=np.array([slow, fast]), min_width=0.005)
    with torch.no_grad():
        lsd.width_raw.fill_(math.log(math.expm1(0.02)))
    components = lsd(x)  # [trend, slow band, fast band]

    def dominant(signal: torch.Tensor) -> float:
        spectrum = torch.fft.rfft(signal.view(-1)).abs()
        return float(torch.argmax(spectrum)) / SEQ_LEN

    assert abs(dominant(components[1]) - slow) < 0.02
    assert abs(dominant(components[2]) - fast) < 0.02


def test_periodogram_initialisation_places_a_centre_on_the_true_cycle():
    centres = np.array([1 / 24, 1 / 8])
    lsd = _build(n_bands=2, init_centres=centres)
    got = lsd.band_centres()[1:].detach().numpy()
    np.testing.assert_allclose(got, centres, rtol=1e-2)


def test_gradients_flow_to_centres_and_widths():
    lsd = _build(n_bands=3)
    x = torch.randn(2, SEQ_LEN, 4)
    # Make the loss depend on how the bands split the signal.
    torch.stack([c.square().mean() for c in lsd(x)]).sum().backward()

    assert lsd.centre_raw.grad is not None and lsd.centre_raw.grad.abs().sum() > 0
    assert lsd.width_raw.grad is not None and lsd.width_raw.grad.abs().sum() > 0


@pytest.mark.parametrize("mode", ["moving_avg", "topk_fft"])
def test_ablation_modes_are_also_lossless(mode):
    """The controls must reconstruct too, so the comparison stays fair."""
    torch.manual_seed(0)
    lsd = _build(n_bands=3, mode=mode)
    x = torch.randn(2, SEQ_LEN, 4)
    components = lsd(x)

    assert len(components) == 2
    assert lsd.n_components == 2
    torch.testing.assert_close(sum(components), x, rtol=1e-4, atol=1e-5)


def test_moving_average_trend_is_smoother_than_the_input():
    t = torch.arange(SEQ_LEN, dtype=torch.float32)
    x = (t / SEQ_LEN + torch.sin(2 * math.pi * t / 6)).view(1, -1, 1)
    trend, seasonal = _build(n_bands=1, mode="moving_avg")(x)

    roughness = lambda s: float(torch.diff(s.view(-1)).abs().mean())
    assert roughness(trend) < roughness(x)
    assert roughness(seasonal) > roughness(trend)


def test_periods_from_centres_reports_infinity_for_dc():
    periods = periods_from_centres(torch.tensor([0.0, 1 / 24, 1 / 4]))
    assert periods[0] == math.inf
    assert abs(periods[1] - 24) < 1e-3
    assert abs(periods[2] - 4) < 1e-3


def test_rejects_an_unknown_mode():
    with pytest.raises(ValueError, match="unknown LSD mode"):
        _build(mode="wavelet")
