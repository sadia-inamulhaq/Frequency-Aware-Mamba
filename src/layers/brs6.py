"""Band-Resonant Selective State Space layer (BR-S6).

This module is the paper's central contribution, and it is deliberately written
so that the *only* difference between the baseline and the proposal is the pole
algebra. Setting ``complex_poles=False`` recovers Mamba's S6 layer exactly;
everything else -- the gating, the causal convolution, the input-dependent
``Delta``, ``B`` and ``C``, the parameter count -- is shared.

Background. A selective SSM discretises a diagonal continuous-time system with
a zero-order hold, giving ``h_t = exp(Delta_t * lambda) h_{t-1} + Delta_t B_t x_t``.
Mamba takes ``lambda = -alpha`` strictly real, so the pole sits on the positive
real axis of the unit disc and the kernel is a decaying exponential. Its
frequency response

    |H(e^{j theta})| = |C B| / |1 - e^{-Delta alpha} e^{-j theta}|

peaks at ``theta = 0`` and falls monotonically to the Nyquist frequency: the
layer is a one-pole low-pass filter. Crucially the *same* ``Delta alpha`` sets
both the memory length ``1 / (Delta alpha)`` and the cutoff, so a layer cannot
hold long memory and stay sensitive to seasonal frequencies at once.

Two changes resolve that tension.

1. Complex poles. With ``lambda = -alpha + j omega`` a conjugate pair
   contributes a damped cosine ``e^{-Delta alpha m} cos(Omega m + phi)``, i.e. a
   resonance centred at ``Omega`` whose bandwidth is governed by ``Delta alpha``
   and whose centre is governed by ``omega``. Memory and bandwidth decouple.

2. Frequency-decoupled discretization. Plain ZOH yields ``Omega = Delta * omega``,
   so the resonant frequency drifts with the step size -- and in a *selective*
   SSM ``Delta`` is input-dependent, so the resonance would wander from token to
   token. We instead apply ``Delta`` to the decay alone and keep the rotation at
   ``omega``:

       lambda_bar = exp(-Delta_t alpha) * exp(j omega)

   The branch then stays tuned to its frequency band no matter how the selection
   mechanism modulates memory.

Stability is structural rather than a hyperparameter: ``alpha = exp(.) > 0`` and
``Delta = softplus(.) > 0`` give ``|lambda_bar| = exp(-Delta alpha) < 1``, so the
recurrence is BIBO-stable for every input.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .scan import selective_scan, selective_scan_complex

TWO_PI = 2.0 * math.pi
NYQUIST = 0.5


class BandResonantSSM(nn.Module):
    """Selective SSM with optional band-matched complex poles.

    Args:
        d_inner: channel width of the recurrence.
        d_state: number of modes per channel (complex modes when
            ``complex_poles`` is set, real modes otherwise).
        dt_rank: rank of the low-rank projection that produces ``Delta``.
        complex_poles: ``False`` reproduces Mamba's real diagonal A.
        decouple_delta: apply ``Delta`` to the decay only. ``False`` restores the
            standard entangled ``Omega = Delta * omega`` and is the ablation that
            isolates this design choice.
        lock_resonance: tie the pole angles to a band centre supplied at call
            time by the Learnable Spectral Decomposition.
        chunk_size: block length for the associative scan; bounds activation
            memory without changing the result.
    """

    def __init__(
        self,
        d_inner: int,
        d_state: int = 8,
        dt_rank: int | None = None,
        complex_poles: bool = True,
        decouple_delta: bool = True,
        lock_resonance: bool = True,
        learn_omega: bool = True,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        chunk_size: int | None = 32,
        min_freq: float = 1.0 / 96.0,
    ) -> None:
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        self.dt_rank = dt_rank or max(1, math.ceil(d_inner / 16))
        self.complex_poles = complex_poles
        self.decouple_delta = decouple_delta
        self.lock_resonance = lock_resonance
        self.chunk_size = chunk_size
        # One cycle per lookback window is the lowest frequency the model can
        # resolve; below it a "resonance" is indistinguishable from a trend.
        self.min_freq = float(min_freq)

        # Selection projections: Delta (low rank), B, and C. C is complex in the
        # resonant case so a branch can select an arbitrary phase of its
        # oscillation, which is what a phase-correct seasonal forecast needs.
        c_width = 2 * d_state if complex_poles else d_state
        self.x_proj = nn.Linear(d_inner, self.dt_rank + d_state + c_width, bias=False)
        self.dt_proj = nn.Linear(self.dt_rank, d_inner, bias=True)
        self._init_dt_proj(dt_min, dt_max)

        # Decay rates. S4D-Lin uses a uniform real part for complex modes; the
        # real-pole control keeps Mamba's S4D-Real ladder A_n = -(n + 1).
        if complex_poles:
            alpha = torch.full((d_inner, d_state), 0.5)
        else:
            alpha = torch.arange(1, d_state + 1, dtype=torch.float32)
            alpha = alpha.unsqueeze(0).expand(d_inner, d_state).contiguous()
        self.alpha_log = nn.Parameter(torch.log(alpha))

        # Exactly one frequency parameterisation is instantiated, so no tensor is
        # left without a gradient path.
        if complex_poles and lock_resonance:
            # Offsets fan the d_state modes across the width of their band so a
            # branch is a small resonator bank rather than a single tone.
            spread = torch.linspace(-0.5, 0.5, d_state) if d_state > 1 else torch.zeros(1)
            self.omega_offset = nn.Parameter(spread * 0.5, requires_grad=learn_omega)
        elif complex_poles:
            # Unlocked: the S4D-Lin frequency ladder, normalised into (0, Nyquist].
            free = torch.linspace(1.0 / 64.0, NYQUIST, d_state)
            self.omega_free = nn.Parameter(free, requires_grad=learn_omega)

        self.d_skip = nn.Parameter(torch.ones(d_inner))

    def _init_dt_proj(self, dt_min: float, dt_max: float) -> None:
        """Mamba's step-size initialisation: log-uniform in [dt_min, dt_max]."""
        dt_init_std = self.dt_rank**-0.5
        nn.init.uniform_(self.dt_proj.weight, -dt_init_std, dt_init_std)

        dt = torch.exp(
            torch.rand(self.d_inner) * (math.log(dt_max) - math.log(dt_min))
            + math.log(dt_min)
        ).clamp(min=1e-4)
        # Invert softplus so the forward pass starts at exactly these step sizes.
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        with torch.no_grad():
            self.dt_proj.bias.copy_(inv_dt)

    def pole_angles(
        self, band_centre: torch.Tensor | None, band_width: float = 0.05
    ) -> torch.Tensor:
        """Resonant angular frequencies in rad/sample, shape ``(d_state,)``."""
        if self.lock_resonance:
            if band_centre is None:
                raise ValueError(
                    "lock_resonance=True requires a band_centre; construct the layer "
                    "with lock_resonance=False when no decomposition supplies one"
                )
            centres = band_centre + self.omega_offset * band_width
            # A band near DC can be wider than it is high, so an unconstrained
            # offset pushes modes to zero or negative frequency -- and a mode
            # at exactly zero is a real pole, silently undoing the contribution
            # for precisely the low-frequency bands that carry the seasonal
            # cycles. Holding each mode within a factor of two of its band
            # centre keeps the branch a resonator bank. The bound is relative
            # rather than absolute so that a mode resting on it still follows
            # the band as the decomposition learns where the band belongs.
            centres = torch.maximum(centres, band_centre * 0.5)
            centres = torch.minimum(centres, band_centre * 2.0)
            return TWO_PI * centres.clamp(max=NYQUIST)
        return TWO_PI * self.omega_free.clamp(self.min_freq, NYQUIST)

    def forward(
        self,
        x: torch.Tensor,
        band_centre: torch.Tensor | None = None,
        band_width: float = 0.05,
    ) -> torch.Tensor:
        """``x`` is ``(B, L, d_inner)``; returns the same shape."""
        batch, length, _ = x.shape

        projected = self.x_proj(x)
        splits = [self.dt_rank, self.d_state]
        splits.append(2 * self.d_state if self.complex_poles else self.d_state)
        dt_raw, b_sel, c_sel = torch.split(projected, splits, dim=-1)

        dt = F.softplus(self.dt_proj(dt_raw))  # (B, L, D), strictly positive
        alpha = torch.exp(self.alpha_log)  # (D, N), strictly positive

        # exp(-Delta * alpha) in (0, 1): BIBO stability holds by construction.
        decay = torch.exp(-dt.unsqueeze(-1) * alpha.view(1, 1, self.d_inner, self.d_state))
        # Zero-order-hold input term, using Mamba's Delta * B * x simplification.
        b_term = dt.unsqueeze(-1) * b_sel.unsqueeze(2) * x.unsqueeze(-1)

        if not self.complex_poles:
            states = selective_scan(
                decay.reshape(batch, length, -1),
                b_term.reshape(batch, length, -1),
                chunk_size=self.chunk_size,
            ).view(batch, length, self.d_inner, self.d_state)
            y = torch.einsum("bldn,bln->bld", states, c_sel)
            return y + self.d_skip * x

        omega = self.pole_angles(band_centre, band_width)  # (N,)
        angle = omega.view(1, 1, 1, self.d_state)
        if not self.decouple_delta:
            # The entangled baseline: the resonance is dragged around by Delta.
            angle = angle * dt.unsqueeze(-1)
        angle = angle.expand(batch, length, self.d_inner, self.d_state)

        a = torch.stack((decay * torch.cos(angle), decay * torch.sin(angle)), dim=-1)
        b = torch.stack((b_term, torch.zeros_like(b_term)), dim=-1)

        # The complex scan reads time from axis -3, so the channel and mode axes
        # must be folded together first; recurring over (D, N) instead of L
        # would silently destroy all temporal structure.
        flat = (batch, length, self.d_inner * self.d_state, 2)
        states = selective_scan_complex(
            a.reshape(flat), b.reshape(flat), chunk_size=self.chunk_size
        ).view(batch, length, self.d_inner, self.d_state, 2)
        c_re, c_im = torch.split(c_sel, self.d_state, dim=-1)
        # y = 2 Re(sum_n C_n h_n), the standard real read-out of a conjugate pair.
        y = 2.0 * (
            torch.einsum("bldn,bln->bld", states[..., 0], c_re)
            - torch.einsum("bldn,bln->bld", states[..., 1], c_im)
        )
        return y + self.d_skip * x

    def pole_radius(self, dt: float = 0.01) -> torch.Tensor:
        """Discrete pole magnitude at a nominal step size, for the stability test."""
        return torch.exp(-dt * torch.exp(self.alpha_log))

    @torch.no_grad()
    def frequency_response(
        self,
        theta: torch.Tensor,
        dt: float = 0.01,
        band_centre: torch.Tensor | None = None,
        band_width: float = 0.05,
    ) -> torch.Tensor:
        """Magnitude of the layer's transfer function at angular frequencies ``theta``.

        Evaluates ``H(e^{j theta}) = sum_n Delta / (1 - lambda_bar_n e^{-j theta})``
        with the selection matrices held at unity, so the curve isolates the
        contribution of the pole geometry -- which is exactly what differs
        between the real, entangled-complex and decoupled-complex variants. This
        is the function plotted in the paper's frequency-response figure, and
        holding ``Delta`` fixed is what makes the three variants comparable at
        matched memory length.

        Args:
            theta: angular frequencies in rad/sample, shape ``(T,)``.
            dt: the step size at which to evaluate, standing in for a selective
                ``Delta`` frozen at a representative value.

        Returns:
            Magnitude response averaged over channels, shape ``(T,)``.
        """
        alpha = torch.exp(self.alpha_log)  # (D, N)
        radius = torch.exp(-dt * alpha)  # (D, N), strictly inside the unit disc

        if self.complex_poles:
            omega = self.pole_angles(band_centre, band_width)  # (N,)
            angle = omega * dt if not self.decouple_delta else omega
            angle = angle.view(1, -1).expand_as(radius)
        else:
            angle = torch.zeros_like(radius)

        # pole = r e^{j angle}; denominator = 1 - pole * e^{-j theta}
        t = theta.view(-1, 1, 1)
        phase = angle.unsqueeze(0) - t
        denom_re = 1.0 - radius.unsqueeze(0) * torch.cos(phase)
        denom_im = -radius.unsqueeze(0) * torch.sin(phase)

        denom_sq = denom_re**2 + denom_im**2
        term_re = dt * denom_re / denom_sq
        term_im = -dt * denom_im / denom_sq

        total_re = term_re.sum(dim=-1)  # (T, D), summed over modes
        total_im = term_im.sum(dim=-1)
        scale = 2.0 if self.complex_poles else 1.0
        return scale * torch.sqrt(total_re**2 + total_im**2).mean(dim=-1)


class BRS6Block(nn.Module):
    """A Mamba-style gated block wrapping :class:`BandResonantSSM`."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 8,
        d_conv: int = 4,
        expand: int = 1,
        dropout: float = 0.1,
        complex_poles: bool = True,
        decouple_delta: bool = True,
        lock_resonance: bool = True,
        learn_omega: bool = True,
        bidirectional: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        chunk_size: int | None = 32,
        min_freq: float = 1.0 / 96.0,
    ) -> None:
        super().__init__()
        d_inner = int(expand * d_model)
        self.d_inner = d_inner
        self.d_conv = d_conv
        self.bidirectional = bidirectional

        self.norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, 2 * d_inner, bias=False)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv, groups=d_inner, padding=d_conv - 1
        )
        ssm_kwargs = dict(
            d_inner=d_inner,
            d_state=d_state,
            complex_poles=complex_poles,
            decouple_delta=decouple_delta,
            lock_resonance=lock_resonance,
            learn_omega=learn_omega,
            dt_min=dt_min,
            dt_max=dt_max,
            chunk_size=chunk_size,
            min_freq=min_freq,
        )
        self.ssm = BandResonantSSM(**ssm_kwargs)
        self.ssm_rev = BandResonantSSM(**ssm_kwargs) if bidirectional else None
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        band_centre: torch.Tensor | None = None,
        band_width: float = 0.05,
    ) -> torch.Tensor:
        residual = x
        x = self.norm(x)
        x_ssm, gate = self.in_proj(x).chunk(2, dim=-1)

        # Causal depthwise convolution supplies local context, as in Mamba.
        x_ssm = self.conv1d(x_ssm.transpose(1, 2))[..., : x.shape[1]].transpose(1, 2)
        x_ssm = F.silu(x_ssm)

        y = self.ssm(x_ssm, band_centre=band_centre, band_width=band_width)
        if self.ssm_rev is not None:
            flipped = torch.flip(x_ssm, dims=[1])
            y_rev = self.ssm_rev(flipped, band_centre=band_centre, band_width=band_width)
            y = y + torch.flip(y_rev, dims=[1])

        y = y * F.silu(gate)
        return residual + self.dropout(self.out_proj(y))
