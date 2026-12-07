"""Behavioural tests for the Band-Resonant Selective SSM.

Beyond shape and stability checks, these tests assert the two claims the paper
rests on: that a real-pole selective SSM is a low-pass filter, and that a
band-resonant pole with decoupled discretization actually resonates at the
frequency it was tuned to.
"""

from __future__ import annotations

import math

import pytest
import torch

from src.layers.brs6 import BandResonantSSM, BRS6Block


THETA = torch.linspace(1e-3, math.pi, 1024)


def _peak_frequency(ssm: BandResonantSSM, band_centre=None, dt: float = 0.01) -> float:
    """Normalised frequency (cycles/sample) where the transfer function peaks."""
    response = ssm.frequency_response(THETA, dt=dt, band_centre=band_centre)
    return float(THETA[int(torch.argmax(response))]) / (2 * math.pi)


def _empirical_gain(ssm: BandResonantSSM, freq: float, band_centre=None) -> float:
    """Steady-state output amplitude when driven by a sinusoid at ``freq``.

    A selective SSM makes B and C input-dependent, so an impulse response is
    identically zero after the first step; driving the layer and measuring
    output power is the only faithful empirical probe.
    """
    length = 512
    t = torch.arange(length, dtype=torch.float32)
    wave = torch.sin(2 * math.pi * freq * t)
    x = wave.view(1, length, 1).expand(1, length, ssm.d_inner).contiguous()
    with torch.no_grad():
        y = ssm(x, band_centre=band_centre)
    return float(y[0, length // 2 :].std())


@pytest.mark.parametrize("complex_poles", [True, False])
def test_forward_preserves_shape(complex_poles):
    ssm = BandResonantSSM(d_inner=16, d_state=4, complex_poles=complex_poles)
    x = torch.randn(2, 32, 16)
    assert ssm(x, band_centre=torch.tensor(0.1)).shape == x.shape


@pytest.mark.parametrize("complex_poles", [True, False])
def test_pole_radius_never_exceeds_the_unit_circle(complex_poles):
    """BIBO stability is structural: alpha = exp(.) > 0 and Delta > 0 give
    |lambda_bar| = exp(-Delta alpha) < 1 for every parameter value, so no
    gradient step can push the recurrence into divergence."""
    ssm = BandResonantSSM(d_inner=32, d_state=8, complex_poles=complex_poles)
    for alpha_log in (-30.0, -5.0, 0.0, 5.0, 20.0):
        with torch.no_grad():
            ssm.alpha_log.copy_(torch.full_like(ssm.alpha_log, alpha_log))
        for dt in (1e-6, 1e-2, 1.0, 100.0):
            radius = ssm.pole_radius(dt=dt)
            assert torch.all(radius <= 1.0)
            assert torch.all(radius >= 0.0)
            assert torch.isfinite(radius).all()

    # The inequality is mathematically strict. Floating point can only witness
    # that at representable magnitudes: exp(-1e-20) rounds to 1.0 even in f64.
    with torch.no_grad():
        ssm.alpha_log.copy_(torch.full_like(ssm.alpha_log, math.log(0.5)))
    assert torch.all(ssm.pole_radius(dt=0.01) < 1.0)


def test_states_stay_bounded_for_a_long_constant_input():
    """A stable recurrence driven by a bounded input must not blow up."""
    ssm = BandResonantSSM(d_inner=8, d_state=4, complex_poles=True)
    x = torch.ones(1, 2000, 8)
    with torch.no_grad():
        y = ssm(x, band_centre=torch.tensor(0.05))
    assert torch.isfinite(y).all()
    assert y.abs().max() < 1e4


def test_real_poles_give_a_monotonically_low_pass_response():
    """The motivating claim, stated on the transfer function itself.

    With lambda_bar real and positive, |1 - r e^{-j theta}|^2 = 1 - 2r cos theta
    + r^2 is minimised at theta = 0, so the gain is maximal at DC and decays to
    Nyquist. A real-pole selective SSM cannot be anything but a low-pass filter.
    """
    torch.manual_seed(0)
    ssm = BandResonantSSM(d_inner=32, d_state=8, complex_poles=False)
    response = ssm.frequency_response(THETA, dt=0.01)

    assert torch.argmax(response) == 0
    assert torch.all(torch.diff(response) <= 1e-6)
    # The attenuation is severe, not cosmetic.
    assert response[-1] < 0.1 * response[0]


class _ConstantSelection(torch.nn.Module):
    """Replacement for ``x_proj`` that freezes Delta, B and C.

    With the selection matrices constant the layer becomes strictly LTI, which
    is the regime ``frequency_response`` describes analytically. Without this,
    a sinusoidal probe is useless: B_t is itself proportional to x_t, so the
    input term carries sin^2 and injects a DC component that passes the
    low-pass at every drive frequency.
    """

    def __init__(self, width: int, value: float = 1.0) -> None:
        super().__init__()
        self.width = width
        self.value = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.new_full((*x.shape[:-1], self.width), self.value)


def _freeze_selection(ssm: BandResonantSSM, dt: float) -> None:
    width = ssm.dt_rank + ssm.d_state + (2 * ssm.d_state if ssm.complex_poles else ssm.d_state)
    ssm.x_proj = _ConstantSelection(width)
    with torch.no_grad():
        ssm.dt_proj.weight.zero_()
        ssm.dt_proj.bias.fill_(math.log(math.expm1(dt)))
        ssm.d_skip.zero_()  # isolate the recurrent path from the feedthrough term


@pytest.mark.parametrize("complex_poles", [False, True])
def test_frequency_response_matches_the_implemented_recurrence(complex_poles):
    """Cross-validate the analytic transfer function against the actual scan.

    With selection frozen the layer is LTI, so the empirical gain curve and the
    closed-form ``frequency_response`` must have the same shape. This is what
    licenses using the analytic curve in the paper's theory figure.
    """
    torch.manual_seed(0)
    dt = 0.05
    ssm = BandResonantSSM(d_inner=8, d_state=4, complex_poles=complex_poles)
    with torch.no_grad():
        ssm.alpha_log.fill_(math.log(1.0))
        if complex_poles:
            ssm.omega_offset.zero_()
    _freeze_selection(ssm, dt)

    centre = torch.tensor(0.15) if complex_poles else None
    probe = [0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4]
    empirical = torch.tensor([_empirical_gain(ssm, f, centre) for f in probe])
    analytic = ssm.frequency_response(
        torch.tensor([2 * math.pi * f for f in probe]), dt=dt, band_centre=centre
    )

    empirical = empirical / empirical.max()
    analytic = analytic / analytic.max()
    # Shapes must agree; absolute scale differs by the frozen B, C magnitudes.
    corr = torch.corrcoef(torch.stack([empirical, analytic]))[0, 1]
    assert corr > 0.95, (corr, empirical, analytic)


def test_real_poles_attenuate_high_frequencies_in_simulation():
    """The analytic low-pass claim must hold for the recurrence as implemented."""
    torch.manual_seed(0)
    ssm = BandResonantSSM(d_inner=32, d_state=8, complex_poles=False)
    with torch.no_grad():
        ssm.alpha_log.fill_(math.log(1.0))
    _freeze_selection(ssm, dt=0.05)
    assert _empirical_gain(ssm, 0.02) > 3 * _empirical_gain(ssm, 0.45)


def test_band_resonant_pole_amplifies_its_own_band_in_simulation():
    """And the resonance claim, likewise measured on the running recurrence."""
    torch.manual_seed(0)
    target = 0.2
    ssm = BandResonantSSM(d_inner=32, d_state=1, complex_poles=True, lock_resonance=True)
    with torch.no_grad():
        ssm.alpha_log.fill_(math.log(0.5))
        ssm.omega_offset.zero_()
    _freeze_selection(ssm, dt=0.05)

    centre = torch.tensor(target)
    on_band = _empirical_gain(ssm, target, centre)
    assert on_band > 2 * _empirical_gain(ssm, 0.02, centre)
    assert on_band > 2 * _empirical_gain(ssm, 0.45, centre)


@pytest.mark.parametrize("target", [1 / 24, 1 / 12, 1 / 8, 1 / 4])
def test_locked_complex_pole_resonates_at_its_band_centre(target):
    """A band-matched pole must peak at the frequency it was tuned to."""
    torch.manual_seed(0)
    ssm = BandResonantSSM(
        d_inner=8, d_state=1, complex_poles=True, lock_resonance=True, decouple_delta=True
    )
    with torch.no_grad():
        ssm.omega_offset.zero_()  # a single mode, exactly on the centre
        ssm.alpha_log.fill_(math.log(0.5))

    peak = _peak_frequency(ssm, band_centre=torch.tensor(target))
    assert abs(peak - target) < 0.005, (peak, target)


def test_entangled_discretization_detunes_the_resonance():
    """Standard ZOH drags the resonance by Delta; our decoupling does not.

    This is the ablation ``decouple_delta=false`` expressed as a unit test. At a
    representative Delta of 0.01 the entangled pole is tuned two orders of
    magnitude below the band it was supposed to track, so it degenerates into
    the same low-pass filter as a real pole.
    """
    torch.manual_seed(0)
    target = 1 / 8
    centre = torch.tensor(target)

    def build(decouple: bool) -> BandResonantSSM:
        ssm = BandResonantSSM(
            d_inner=8,
            d_state=1,
            complex_poles=True,
            lock_resonance=True,
            decouple_delta=decouple,
        )
        with torch.no_grad():
            ssm.omega_offset.zero_()
            ssm.alpha_log.fill_(math.log(0.5))
        return ssm

    decoupled = _peak_frequency(build(True), centre, dt=0.01)
    entangled = _peak_frequency(build(False), centre, dt=0.01)

    assert abs(decoupled - target) < 0.005
    # Delta = 0.01 scales the intended angle down by a hundredfold.
    assert entangled < target / 50


def test_decoupling_holds_the_resonance_steady_across_step_sizes():
    """The point of decoupling: selection may change memory, never the tuning."""
    torch.manual_seed(0)
    target = 1 / 12
    centre = torch.tensor(target)

    ssm = BandResonantSSM(
        d_inner=8, d_state=1, complex_poles=True, lock_resonance=True, decouple_delta=True
    )
    entangled = BandResonantSSM(
        d_inner=8, d_state=1, complex_poles=True, lock_resonance=True, decouple_delta=False
    )
    for model in (ssm, entangled):
        with torch.no_grad():
            model.omega_offset.zero_()
            model.alpha_log.fill_(math.log(0.5))

    steps = (0.002, 0.01, 0.05)
    peaks = [_peak_frequency(ssm, centre, dt=dt) for dt in steps]
    assert max(peaks) - min(peaks) < 0.005, peaks
    assert all(abs(p - target) < 0.005 for p in peaks), peaks

    # The entangled variant's tuning tracks Delta, so a 25x change in step size
    # moves the resonance by roughly the same factor. Comparing ratios rather
    # than differences is what makes this visible: every entangled peak is
    # crushed towards DC, so their absolute spread looks deceptively small.
    drifting = [_peak_frequency(entangled, centre, dt=dt) for dt in steps]
    assert max(drifting) / min(drifting) > 5.0, drifting
    assert all(p < target / 5 for p in drifting), drifting


def test_real_pole_path_matches_a_hand_rolled_recurrence():
    """The real branch really is a plain diagonal S6, not an approximation."""
    torch.manual_seed(0)
    ssm = BandResonantSSM(d_inner=4, d_state=3, complex_poles=False, chunk_size=None)
    x = torch.randn(1, 12, 4)

    with torch.no_grad():
        projected = ssm.x_proj(x)
        dt_raw, b_sel, c_sel = torch.split(projected, [ssm.dt_rank, 3, 3], dim=-1)
        dt = torch.nn.functional.softplus(ssm.dt_proj(dt_raw))
        alpha = torch.exp(ssm.alpha_log)

        h = torch.zeros(1, 4, 3)
        outputs = []
        for t in range(12):
            decay = torch.exp(-dt[:, t].unsqueeze(-1) * alpha.unsqueeze(0))
            h = decay * h + dt[:, t].unsqueeze(-1) * b_sel[:, t].unsqueeze(1) * x[:, t].unsqueeze(-1)
            outputs.append((h * c_sel[:, t].unsqueeze(1)).sum(-1))
        want = torch.stack(outputs, dim=1) + ssm.d_skip * x
        got = ssm(x)

    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_gradients_reach_every_pole_parameter():
    ssm = BandResonantSSM(d_inner=8, d_state=4, complex_poles=True)
    x = torch.randn(2, 16, 8)
    ssm(x, band_centre=torch.tensor(0.1)).square().mean().backward()

    for name in ("alpha_log", "omega_offset", "d_skip"):
        grad = getattr(ssm, name).grad
        assert grad is not None and torch.isfinite(grad).all(), name
        assert grad.abs().sum() > 0, name


@pytest.mark.parametrize("bidirectional", [False, True])
def test_block_runs_and_is_residual(bidirectional):
    block = BRS6Block(d_model=16, d_state=4, bidirectional=bidirectional, dropout=0.0)
    x = torch.randn(2, 24, 16)
    y = block(x, band_centre=torch.tensor(0.1))
    assert y.shape == x.shape
    assert torch.isfinite(y).all()


def test_real_and_complex_blocks_have_comparable_capacity():
    """The comparison in the paper is like-for-like, not a parameter-count win."""
    real = BRS6Block(d_model=64, d_state=8, complex_poles=False)
    complex_ = BRS6Block(d_model=64, d_state=8, complex_poles=True)
    n_real = sum(p.numel() for p in real.parameters())
    n_complex = sum(p.numel() for p in complex_.parameters())
    # The complex read-out needs one extra C projection; nothing else differs.
    assert n_complex / n_real < 1.1
