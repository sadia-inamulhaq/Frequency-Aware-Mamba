"""Every model must honour the same contract: (B, L, N) in, (B, H, N) out."""

from __future__ import annotations

import pytest
import torch

from src.config import load_config
from src.models.registry import build_model, count_parameters

MODELS = ["famamba", "vanilla_mamba", "dlinear", "patchtst", "itransformer", "autoformer"]


def _config(model: str, dataset: str = "etth1", pred_len: int = 96, **sets):
    cfg = load_config(dataset, model, pred_len=pred_len)
    for key, value in sets.items():
        cfg.set_path(key, value)
    return cfg


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("pred_len", [96, 720])
def test_output_shape(model, pred_len):
    cfg = _config(model, pred_len=pred_len)
    net = build_model(cfg)
    x = torch.randn(2, 96, 7)
    y = net(x)

    assert y.shape == (2, pred_len, 7)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("model", MODELS)
def test_gradients_reach_all_parameters(model):
    cfg = _config(model)
    net = build_model(cfg)
    net(torch.randn(2, 96, 7)).square().mean().backward()

    missing = [
        name
        for name, param in net.named_parameters()
        if param.requires_grad and (param.grad is None or not torch.isfinite(param.grad).all())
    ]
    assert not missing, f"no finite gradient for: {missing}"


@pytest.mark.parametrize("model", MODELS)
def test_channel_mixing_variant_runs(model):
    cfg = _config(model, dataset="electricity", pred_len=96)
    cfg.set_path("data.n_vars", 12)  # a small stand-in for the 321-variable set
    net = build_model(cfg)
    y = net(torch.randn(2, 96, 12))

    assert y.shape == (2, 96, 12)
    assert torch.isfinite(y).all()


@pytest.mark.parametrize("model", MODELS)
def test_eval_mode_is_deterministic(model):
    torch.manual_seed(0)
    net = build_model(_config(model)).eval()
    x = torch.randn(2, 96, 7)
    with torch.no_grad():
        torch.testing.assert_close(net(x), net(x))


def test_famamba_uses_real_poles_for_trend_and_complex_for_seasonal_bands():
    """The filter assigned to each component must match that component."""
    net = build_model(_config("famamba"))
    assert not net.branches[0].blocks[0].ssm.complex_poles, "trend branch must be real-pole"
    for branch in net.branches[1:]:
        assert branch.blocks[0].ssm.complex_poles, "seasonal branches must be resonant"


def test_famamba_band_count_matches_configuration():
    net = build_model(_config("famamba", **{"model.n_bands": 4}))
    assert len(net.branches) == 5  # trend + 4 seasonal
    assert net.fusion.static_logits.numel() == 5


def test_ablation_switches_change_the_model_not_just_the_config():
    real = build_model(_config("famamba", **{"model.brs6.complex_poles": False}))
    assert all(not b.blocks[0].ssm.complex_poles for b in real.branches)

    entangled = build_model(_config("famamba", **{"model.brs6.decouple_delta": False}))
    assert not entangled.branches[1].blocks[0].ssm.decouple_delta

    fixed = build_model(_config("famamba", **{"model.lsd.mode": "moving_avg"}))
    assert len(fixed.branches) == 2  # moving average yields trend + seasonal only

    no_lsd = build_model(_config("famamba", **{"model.lsd.enabled": False}))
    assert len(no_lsd.branches) == 1 and no_lsd.fusion is None


def test_fusion_gates_are_a_probability_distribution_over_bands():
    net = build_model(_config("famamba")).eval()
    with torch.no_grad():
        net(torch.randn(4, 96, 7))
    gates = net.fusion.last_gates

    # One gate per branch, whatever the configured band count: the trend band
    # plus the seasonal bands. Reading the count from the model keeps the test
    # tied to the invariant rather than to today's default.
    assert gates.shape == (len(net.branches),)
    assert abs(float(gates.sum()) - 1.0) < 1e-5
    assert torch.all(gates >= 0)


def test_band_report_is_serialisable_and_interpretable():
    net = build_model(_config("famamba")).eval()
    with torch.no_grad():
        net(torch.randn(2, 96, 7))
    report = net.band_report()

    assert report["periods"][0] == float("inf")  # the trend band sits at DC
    assert len(report["poles"]) == len(net.branches)
    assert len(report["gates"]) == len(net.branches)
    # ETTh1 is hourly, so a daily cycle should be among the initialised bands.
    assert any(abs(p - 24.0) < 1.0 for p in report["periods"][1:])


@pytest.mark.parametrize("model", MODELS)
def test_parameter_budgets_are_in_the_same_order_of_magnitude(model):
    """No model may win the benchmark simply by being far larger."""
    n_params = count_parameters(build_model(_config(model, pred_len=96)))
    assert 1e3 < n_params < 2e7, (model, n_params)
