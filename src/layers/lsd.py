"""Learnable Spectral Decomposition.

Classical decomposition-based forecasters split a series with a *fixed* rule: a
moving-average kernel (Autoformer, DLinear, DecMamba), a fixed wavelet basis
(KARMA), or a hard top-k Fourier truncation (FEDformer, FLDmamba). All three
commit to a frequency partition before seeing the data, and none of them pass a
gradient back to that choice.

LSD instead builds a soft filter bank directly on the rFFT grid. Band ``k``
owns a centre ``c_k`` and a width ``s_k``, and the bin-to-band assignment is a
softmax over bands,

    M_k[i] = softmax_k( -(f_i - c_k)^2 / (2 s_k^2) ),

which has two properties that matter. The masks sum to one at every frequency
bin, so the components reconstruct the input exactly and no energy is created
or destroyed; and the centres and widths are ordinary parameters, so the
partition is learned end to end from the forecasting loss.

Band 0 is pinned to DC and plays the role of the trend component. Its width is
still learnable, so the model chooses how much low-frequency content counts as
trend rather than inheriting a hand-set kernel size.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

NYQUIST = 0.5


class LearnableSpectralDecomposition(nn.Module):
    """Split ``(B, L, N)`` into ``n_bands + 1`` components that sum back to it.

    Args:
        seq_len: lookback length, fixes the rFFT grid.
        n_bands: number of seasonal bands, excluding the trend band.
        mode: ``learnable`` (ours), ``moving_avg`` or ``topk_fft`` (ablations).
        init_centres: optional normalised frequencies for the seasonal bands,
            typically the dataset's dominant periods from the Welch periodogram.
        min_width: floor on the band width, preventing a band from collapsing
            onto a single bin and starving its branch of gradient.
    """

    def __init__(
        self,
        seq_len: int,
        n_bands: int = 3,
        mode: str = "learnable",
        init_centres: np.ndarray | None = None,
        min_width: float = 0.01,
        learn_centers: bool = True,
        learn_widths: bool = True,
        moving_avg_kernel: int = 25,
        topk: int = 8,
    ) -> None:
        super().__init__()
        if mode not in {"learnable", "moving_avg", "topk_fft"}:
            raise ValueError(f"unknown LSD mode {mode!r}")
        self.seq_len = seq_len
        self.n_bands = n_bands
        self.mode = mode
        self.min_width = min_width
        self.moving_avg_kernel = moving_avg_kernel
        self.topk = topk

        freqs = torch.fft.rfftfreq(seq_len)  # 0 .. 0.5 cycles/sample
        self.register_buffer("freqs", freqs, persistent=False)

        if mode == "learnable":
            if init_centres is None:
                init_centres = np.geomspace(0.02, NYQUIST, num=n_bands)
            centres = torch.as_tensor(np.asarray(init_centres, dtype=np.float32))[:n_bands]
            centres = centres.clamp(1e-3, NYQUIST - 1e-3)
            # Stored as logits so the optimiser cannot push a centre outside the
            # representable band; c_k = 0.5 * sigmoid(raw).
            raw = torch.logit(centres / NYQUIST, eps=1e-4)
            self.centre_raw = nn.Parameter(raw, requires_grad=learn_centers)

            # Initial width: roughly half the gap to the neighbouring centre, so
            # the bank starts as a genuine partition rather than overlapping blobs.
            gaps = torch.diff(torch.cat([torch.zeros(1), centres, torch.full((1,), NYQUIST)]))
            widths = torch.clamp(0.5 * (gaps[:-1] + gaps[1:]) * 0.5, min=min_width * 2)
            widths = torch.cat([torch.full((1,), float(widths[0])), widths])  # + trend band
            self.width_raw = nn.Parameter(
                torch.log(torch.expm1(torch.clamp(widths - min_width, min=1e-4))),
                requires_grad=learn_widths,
            )

    @property
    def n_components(self) -> int:
        if self.mode == "learnable":
            return self.n_bands + 1
        return 2  # trend + seasonal

    def band_centres(self) -> torch.Tensor:
        """Current centres in normalised frequency, index 0 pinned to DC."""
        if self.mode != "learnable":
            return torch.zeros(self.n_components, device=self.freqs.device)
        seasonal = NYQUIST * torch.sigmoid(self.centre_raw)
        return torch.cat([seasonal.new_zeros(1), seasonal])

    def band_widths(self) -> torch.Tensor:
        return self.min_width + F.softplus(self.width_raw)

    def masks(self) -> torch.Tensor:
        """Soft band masks, shape ``(n_bands + 1, n_freq_bins)``, summing to 1."""
        centres = self.band_centres().unsqueeze(-1)  # (K+1, 1)
        widths = self.band_widths().unsqueeze(-1)  # (K+1, 1)
        logits = -((self.freqs.unsqueeze(0) - centres) ** 2) / (2 * widths**2)
        return torch.softmax(logits, dim=0)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Return components ordered trend-first; they sum to ``x``."""
        if self.mode == "moving_avg":
            return self._moving_avg(x)
        if self.mode == "topk_fft":
            return self._topk_fft(x)

        spectrum = torch.fft.rfft(x, dim=1)  # (B, F, N)
        masks = self.masks().to(spectrum.real.dtype)  # (K+1, F)
        components = []
        for k in range(masks.shape[0]):
            filtered = spectrum * masks[k].view(1, -1, 1)
            components.append(torch.fft.irfft(filtered, n=self.seq_len, dim=1))
        return components

    def _moving_avg(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Autoformer/DLinear decomposition, kept as an ablation control."""
        kernel = self.moving_avg_kernel
        pad_front = x[:, :1, :].repeat(1, (kernel - 1) // 2, 1)
        pad_back = x[:, -1:, :].repeat(1, kernel // 2, 1)
        padded = torch.cat([pad_front, x, pad_back], dim=1)
        trend = F.avg_pool1d(padded.transpose(1, 2), kernel_size=kernel, stride=1)
        trend = trend.transpose(1, 2)
        return [trend, x - trend]

    def _topk_fft(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Hard top-k Fourier selection, the FEDformer/FLDmamba-style control."""
        spectrum = torch.fft.rfft(x, dim=1)
        energy = spectrum.abs().mean(dim=(0, 2))  # (F,)
        energy = energy.clone()
        energy[0] = -1.0  # DC always belongs to the trend component
        k = min(self.topk, energy.numel() - 1)
        keep = torch.topk(energy, k=k).indices

        mask = torch.zeros_like(energy)
        mask[keep] = 1.0
        seasonal = torch.fft.irfft(spectrum * mask.view(1, -1, 1), n=self.seq_len, dim=1)
        return [x - seasonal, seasonal]

    def extra_repr(self) -> str:
        return f"mode={self.mode}, n_bands={self.n_bands}, seq_len={self.seq_len}"


def periods_from_centres(centres: torch.Tensor) -> list[float]:
    """Human-readable periods (in samples) for logging and the figures."""
    out = []
    for value in centres.detach().cpu().tolist():
        out.append(math.inf if value <= 1e-6 else 1.0 / value)
    return out
