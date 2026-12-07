"""The PBSE diagnostic and the spectral-consistency objective.

PBSE exists to make over-smoothing measurable, so the tests are built around
signals whose spectral content is known in advance.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.losses import SpectralConsistencyLoss
from src.metrics import (
    MetricAccumulator,
    compute_metrics,
    mae,
    mse,
    per_band_spectral_error,
    spectral_energy_profile,
)

H, N = 128, 3


def _tone(freq: float, amp: float = 1.0) -> torch.Tensor:
    t = torch.arange(H, dtype=torch.float32)
    return (amp * torch.sin(2 * math.pi * freq * t)).view(1, H, 1).repeat(2, 1, N)


def test_perfect_forecast_scores_zero_error_and_unit_retention():
    true = _tone(0.05) + _tone(0.4, 0.3)
    scores = per_band_spectral_error(true.clone(), true)

    for key, value in scores.items():
        if math.isnan(value):
            continue
        expected = 0.0 if key.startswith("pbse_") else 1.0
        assert abs(value - expected) < 1e-4, (key, value)


def test_over_smoothing_collapses_high_frequency_retention():
    """The exact failure mode the paper attributes to real-pole SSMs."""
    true = _tone(0.02, 1.0) + _tone(0.45, 0.5)
    smoothed = _tone(0.02, 1.0)  # the slow component only

    scores = per_band_spectral_error(smoothed, true)
    assert scores["hfrr_high"] < 0.05, scores  # high-band energy is gone
    assert scores["pbse_high"] > 0.9, scores  # and that band is almost all error
    assert scores["pbse_trend"] < 0.05, scores  # while the slow band is fine


def test_spurious_oscillation_pushes_retention_above_one():
    """HFRR is directional: it separates over-smoothing from over-ringing."""
    true = _tone(0.02) + _tone(0.8, 0.01)
    noisy = _tone(0.02) + _tone(0.8, 0.8)
    assert per_band_spectral_error(noisy, true)["hfrr_high"] > 2.0


def test_predicting_zero_scores_pbse_of_one():
    """PBSE is calibrated so 1.0 marks the no-skill point."""
    true = _tone(0.05) + _tone(0.4)
    zeros = torch.zeros_like(true)
    scores = per_band_spectral_error(zeros, true)

    reported = [v for k, v in scores.items() if k.startswith("pbse_") and not math.isnan(v)]
    assert reported, scores
    for value in reported:
        assert abs(value - 1.0) < 1e-4, scores


def test_energy_profile_locates_a_tone_in_its_own_band():
    profile = spectral_energy_profile(_tone(0.45))  # 0.9 of Nyquist -> high band
    assert profile[-1] > 0.95
    assert abs(sum(profile) - 1.0) < 1e-3


def test_compute_metrics_reports_point_and_band_scores_together():
    true, pred = _tone(0.1), _tone(0.1) * 0.9
    scores = compute_metrics(pred, true)

    assert set(scores) >= {"mse", "mae", "pbse_trend", "hfrr_high"}
    assert abs(scores["mse"] - mse(pred, true)) < 1e-9
    assert abs(scores["mae"] - mae(pred, true)) < 1e-9
    # A uniform 10 % shrinkage retains 0.81 of the energy in every band.
    assert abs(scores["hfrr_low"] - 0.81) < 1e-3


def test_streaming_accumulation_matches_scoring_the_split_at_once():
    """The evaluation loop scores batch by batch; it must not change a number.

    Every metric is a ratio of sums, so splitting the set into batches is an
    identity rather than an approximation. This is the property that lets the
    evaluator avoid holding a whole split in memory.
    """
    generator = torch.Generator().manual_seed(7)
    true = torch.randn(40, H, N, generator=generator)
    pred = true * 0.8 + 0.1 * torch.randn(40, H, N, generator=generator)

    accumulator = MetricAccumulator()
    for start in range(0, 40, 7):  # deliberately uneven final batch
        accumulator.update(pred[start:start + 7], true[start:start + 7])

    streamed, at_once = accumulator.compute(), compute_metrics(pred, true)
    assert set(streamed) == set(at_once)
    for key, value in at_once.items():
        assert abs(streamed[key] - value) < 1e-6, key


def test_zero_weight_reduces_the_loss_to_plain_mse():
    loss_fn = SpectralConsistencyLoss(weight=0.0)
    pred, true = torch.randn(2, H, N), torch.randn(2, H, N)
    value, parts = loss_fn(pred, true)

    torch.testing.assert_close(value, torch.mean((pred - true) ** 2))
    assert parts["spectral"] == 0.0


def test_loss_is_zero_only_for_an_exact_forecast():
    loss_fn = SpectralConsistencyLoss(weight=0.1)
    true = _tone(0.1)
    exact, _ = loss_fn(true, true)
    wrong, _ = loss_fn(torch.zeros_like(true), true)

    assert float(exact) < 1e-6
    assert float(wrong) > float(exact)


def test_band_normalisation_amplifies_a_high_frequency_mistake():
    """Without normalisation the high bands are drowned out by low-band energy.

    Two forecasts are built to carry the same magnitude error, one placed in a
    high-energy low band and one in a low-energy high band. The normalised loss
    must treat them comparably; the unnormalised loss cannot.
    """
    base = _tone(0.02, 10.0) + _tone(0.9, 0.5)
    low_error = _tone(0.02, 9.5) + _tone(0.9, 0.5)
    high_error = _tone(0.02, 10.0) + _tone(0.9, 0.05)

    normalised = SpectralConsistencyLoss(weight=1.0, band_normalised=True)
    plain = SpectralConsistencyLoss(weight=1.0, band_normalised=False)

    norm_ratio = float(normalised.spectral_term(high_error, base)) / float(
        normalised.spectral_term(low_error, base)
    )
    plain_ratio = float(plain.spectral_term(high_error, base)) / float(
        plain.spectral_term(low_error, base)
    )
    assert norm_ratio > plain_ratio * 5


def test_loss_is_differentiable_and_finite():
    loss_fn = SpectralConsistencyLoss(weight=0.1)
    pred = torch.randn(2, H, N, requires_grad=True)
    value, _ = loss_fn(pred, torch.randn(2, H, N))
    value.backward()

    assert torch.isfinite(pred.grad).all()
    assert pred.grad.abs().sum() > 0


@pytest.mark.parametrize("norm", ["l1", "l2"])
@pytest.mark.parametrize("horizon", [96, 192, 336, 720])
def test_loss_handles_every_benchmark_horizon(norm, horizon):
    loss_fn = SpectralConsistencyLoss(weight=0.1, norm=norm)
    value, parts = loss_fn(torch.randn(2, horizon, N), torch.randn(2, horizon, N))

    assert torch.isfinite(value)
    assert parts["spectral"] > 0


def test_rejects_an_unknown_norm():
    with pytest.raises(ValueError, match="norm must be"):
        SpectralConsistencyLoss(norm="linf")
