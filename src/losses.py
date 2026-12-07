"""Training objective: MSE plus a band-normalised spectral-consistency term.

Plain MSE is a time-domain criterion, and by Parseval it is equivalent to a
squared error on the *complex* spectrum. Adding a complex-spectral term would
therefore be redundant. What MSE does not constrain is the **magnitude**
spectrum on its own, and that is the quantity a low-pass forecaster gets wrong:
under-producing high-frequency energy barely moves MSE (the conditional mean is
smooth) while visibly flattening the forecast.

The spectral term is the L1 distance between magnitude spectra, accumulated
per band and divided by the band's ground-truth energy. Normalising per band is
the whole point. An unnormalised spectral loss is dominated by the low
frequencies that already carry nearly all the energy, so it would simply
restate MSE; dividing by band energy makes every band contribute its *relative*
error, which is what gives the high bands any say at all.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .metrics import DEFAULT_BANDS, _band_bins


class SpectralConsistencyLoss(nn.Module):
    """``MSE + weight * band-normalised magnitude-spectrum error``.

    Args:
        weight: lambda on the spectral term. ``0.0`` reduces the criterion to
            plain MSE, which is the ablation control and the setting used for
            every baseline.
        bands: band edges as fractions of Nyquist.
        band_normalised: divide each band's error by that band's ground-truth
            energy. Turning this off recovers a conventional unnormalised
            Fourier loss and is reported in the ablation.
        norm: ``l1`` or ``l2`` on the magnitude difference.
    """

    def __init__(
        self,
        weight: float = 0.1,
        bands=DEFAULT_BANDS,
        band_normalised: bool = True,
        norm: str = "l1",
        eps: float = 1e-8,
    ) -> None:
        super().__init__()
        if norm not in {"l1", "l2"}:
            raise ValueError(f"norm must be 'l1' or 'l2', got {norm!r}")
        self.weight = float(weight)
        self.bands = tuple(tuple(b) for b in bands)
        self.band_normalised = band_normalised
        self.norm = norm
        self.eps = eps
        self._cached_index: dict[int, list[torch.Tensor]] = {}

    def _band_indices(self, n_bins: int, device) -> list[torch.Tensor]:
        if n_bins not in self._cached_index:
            self._cached_index[n_bins] = [
                torch.as_tensor(_band_bins(n_bins, low, high), dtype=torch.long)
                for low, high in self.bands
            ]
        return [idx.to(device) for idx in self._cached_index[n_bins]]

    def spectral_term(self, pred: torch.Tensor, true: torch.Tensor) -> torch.Tensor:
        pred_spec = torch.fft.rfft(pred, dim=1).abs()
        true_spec = torch.fft.rfft(true, dim=1).abs()

        total = pred.new_zeros(())
        counted = 0
        for index in self._band_indices(pred_spec.shape[1], pred.device):
            if index.numel() == 0:
                continue
            p = pred_spec.index_select(1, index)
            t = true_spec.index_select(1, index)
            diff = (p - t).abs() if self.norm == "l1" else (p - t) ** 2
            term = diff.mean()
            if self.band_normalised:
                term = term / (t.mean() + self.eps)
            total = total + term
            counted += 1
        return total / max(counted, 1)

    def forward(self, pred: torch.Tensor, true: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return the scalar loss and its components for logging."""
        point = torch.mean((pred - true) ** 2)
        if self.weight == 0.0:
            return point, {"mse": float(point.detach()), "spectral": 0.0}

        spectral = self.spectral_term(pred, true)
        loss = point + self.weight * spectral
        return loss, {"mse": float(point.detach()), "spectral": float(spectral.detach())}


def build_loss(cfg) -> SpectralConsistencyLoss:
    return SpectralConsistencyLoss(
        weight=float(cfg.get_path("loss.spectral_weight", 0.0)),
        bands=cfg.get_path("eval.pbse_bands", DEFAULT_BANDS),
        band_normalised=bool(cfg.get_path("loss.energy_weighted_bands", True)),
        norm=str(cfg.get_path("loss.spectral_norm", "l1")),
    )
