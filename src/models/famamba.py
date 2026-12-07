"""FAMamba: Frequency-Aware Mamba.

The model is a decomposition-then-resonance forecaster. A Learnable Spectral
Decomposition splits the lookback into a trend component and ``K`` seasonal
bands, and each component is handed to its own selective state-space branch
whose poles are tuned to that component's frequency band.

The assignment of filters to components is the point. The trend component is
low-frequency by construction, so its branch keeps Mamba's real poles, which
are the correct model for a decaying, non-oscillatory signal. Each seasonal
component instead gets complex poles pinned to its band centre, so the branch
resonates with the periodicity it is responsible for rather than attenuating
it. The two branch types differ only in their pole algebra; the layer code is
shared.

Shapes follow ``(batch, time, variable)`` throughout.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ..layers.brs6 import BRS6Block
from ..layers.lsd import LearnableSpectralDecomposition
from ..layers.revin import RevIN


class BandBranch(nn.Module):
    """Embedding plus a stack of selective blocks for one spectral component."""

    def __init__(
        self,
        d_in: int,
        d_model: int,
        n_layers: int,
        complex_poles: bool,
        grad_checkpoint: bool = True,
        **block_kwargs,
    ) -> None:
        super().__init__()
        self.grad_checkpoint = grad_checkpoint
        self.embed = nn.Linear(d_in, d_model)
        self.blocks = nn.ModuleList(
            BRS6Block(d_model=d_model, complex_poles=complex_poles, **block_kwargs)
            for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, band_centre: torch.Tensor | None, band_width: float
    ) -> torch.Tensor:
        h = self.embed(x)
        for block in self.blocks:
            if self.grad_checkpoint and self.training:
                # The associative scan keeps log2(chunk) intermediates alive per
                # round, per branch. Recomputing them in the backward pass is
                # what keeps a multi-band model inside a 16 GB card.
                h = checkpoint(block, h, band_centre, band_width, use_reentrant=False)
            else:
                h = block(h, band_centre=band_centre, band_width=band_width)
        return self.norm(h)


class BandFusion(nn.Module):
    """Convex combination of band representations with a content-aware gate.

    The static logits alone would give a fixed per-dataset band importance; the
    content term lets a window that happens to be trend-dominated down-weight
    its seasonal branches. Exposing ``last_gates`` is deliberate -- the learned
    weights are reported as an interpretability result.
    """

    def __init__(self, n_components: int, d_model: int) -> None:
        super().__init__()
        self.static_logits = nn.Parameter(torch.zeros(n_components))
        self.content = nn.Linear(d_model, 1)
        self.last_gates: torch.Tensor | None = None

    def forward(self, components: list[torch.Tensor]) -> torch.Tensor:
        stacked = torch.stack(components, dim=0)  # (K+1, B, L, D)
        content = self.content(stacked.mean(dim=2)).squeeze(-1)  # (K+1, B)
        logits = self.static_logits.view(-1, 1) + content
        gates = torch.softmax(logits, dim=0)  # (K+1, B)
        self.last_gates = gates.detach().mean(dim=1)
        return (stacked * gates.unsqueeze(-1).unsqueeze(-1)).sum(dim=0)


class FAMamba(nn.Module):
    """Frequency-Aware Mamba forecaster.

    Args:
        seq_len: lookback length L.
        pred_len: horizon H.
        n_vars: number of variables.
        channel_mixing: ``False`` embeds each variable independently (best when
            there are few, weakly coupled series); ``True`` embeds all variables
            jointly at each time step. Either way the scan axis stays *time*, so
            the pole frequencies keep their physical meaning in cycles/sample.
        init_centres: periodogram-derived band centres for the LSD.
    """

    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        d_model: int = 128,
        n_layers: int = 2,
        d_state: int = 8,
        d_conv: int = 4,
        expand: int = 1,
        dropout: float = 0.1,
        n_bands: int = 3,
        head_dim: int = 32,
        channel_mixing: bool = False,
        bidirectional: bool = False,
        complex_poles: bool = True,
        decouple_delta: bool = True,
        lock_resonance: bool = True,
        learn_omega: bool = True,
        lsd_mode: str = "learnable",
        lsd_enabled: bool = True,
        learn_centers: bool = True,
        learn_widths: bool = True,
        min_width: float = 0.01,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        chunk_size: int | None = 32,
        grad_checkpoint: bool = True,
        init_centres: np.ndarray | None = None,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.channel_mixing = channel_mixing
        self.lsd_enabled = lsd_enabled

        self.revin = RevIN(n_vars)

        if lsd_enabled:
            self.lsd = LearnableSpectralDecomposition(
                seq_len=seq_len,
                n_bands=n_bands,
                mode=lsd_mode,
                init_centres=init_centres,
                min_width=min_width,
                learn_centers=learn_centers,
                learn_widths=learn_widths,
            )
            n_components = self.lsd.n_components
        else:
            # No decomposition: a single branch sees the raw series. This is the
            # ablation that isolates what the decomposition itself contributes.
            self.lsd = None
            n_components = 1

        # A pole can only be locked to a band centre that actually exists, so the
        # fixed-decomposition controls fall back to free pole angles.
        self.lock_resonance = (
            lock_resonance and lsd_enabled and lsd_mode == "learnable"
        )

        d_in = n_vars if channel_mixing else 1
        block_kwargs = dict(
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            decouple_delta=decouple_delta,
            lock_resonance=self.lock_resonance,
            learn_omega=learn_omega,
            bidirectional=bidirectional,
            dt_min=dt_min,
            dt_max=dt_max,
            chunk_size=chunk_size,
            # One cycle per window is the lowest resolvable frequency, so no
            # pole is allowed to sit below it.
            min_freq=1.0 / float(seq_len),
        )
        # Component 0 is the trend. A decaying, non-oscillatory signal is exactly
        # what a real pole models well, so it keeps Mamba's parameterisation.
        self.branches = nn.ModuleList(
            BandBranch(
                d_in=d_in,
                d_model=d_model,
                n_layers=n_layers,
                complex_poles=complex_poles and index > 0,
                grad_checkpoint=grad_checkpoint,
                **block_kwargs,
            )
            for index in range(n_components)
        )
        self.fusion = BandFusion(n_components, d_model) if n_components > 1 else None

        self.head_proj = nn.Linear(d_model, head_dim)
        self.dropout = nn.Dropout(dropout)
        if channel_mixing:
            self.unmix = nn.Linear(head_dim, n_vars)
            self.head = nn.Linear(seq_len, pred_len)
        else:
            self.head = nn.Linear(seq_len * head_dim, pred_len)

    def _components(self, x: torch.Tensor):
        """Split ``x`` and return the parts with their band centres and widths.

        A centre of ``None`` means "this component has no learned band", which
        tells the branch to use free pole angles instead of locking.
        """
        if self.lsd is None:
            return [x], [None], [0.05]
        parts = self.lsd(x)
        if self.lsd.mode == "learnable":
            centres = self.lsd.band_centres()
            widths = self.lsd.band_widths().detach()
            return parts, list(centres), [float(w) for w in widths]
        return parts, [None] * len(parts), [0.05] * len(parts)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """``x`` is ``(B, L, n_vars)``; returns ``(B, pred_len, n_vars)``."""
        batch = x.shape[0]
        x = self.revin(x, "norm")
        parts, centres, widths = self._components(x)

        encoded = []
        for index, (part, branch) in enumerate(zip(parts, self.branches)):
            if self.channel_mixing:
                token = part  # (B, L, n_vars)
            else:
                # Fold variables into the batch so the scan still runs over time.
                token = part.permute(0, 2, 1).reshape(batch * self.n_vars, self.seq_len, 1)
            encoded.append(
                branch(token, band_centre=centres[index], band_width=widths[index])
            )

        fused = self.fusion(encoded) if self.fusion is not None else encoded[0]

        h = self.dropout(self.head_proj(fused))
        if self.channel_mixing:
            # Undo the joint embedding, then project along time per variable.
            h = self.unmix(h)  # (B, L, n_vars)
            out = self.head(h.permute(0, 2, 1)).permute(0, 2, 1)
        else:
            out = self.head(h.reshape(batch * self.n_vars, -1))  # (B*N, H)
            out = out.view(batch, self.n_vars, self.pred_len).permute(0, 2, 1)

        return self.revin(out, "denorm")

    @torch.no_grad()
    def band_report(self) -> dict:
        """Learned band structure, used by the interpretability figure."""
        report: dict = {}
        if self.lsd is not None and self.lsd.mode == "learnable":
            centres = self.lsd.band_centres().cpu()
            report["centres"] = centres.tolist()
            report["widths"] = self.lsd.band_widths().cpu().tolist()
            report["periods"] = [
                float("inf") if c <= 1e-6 else 1.0 / c for c in centres.tolist()
            ]
        if self.fusion is not None and self.fusion.last_gates is not None:
            report["gates"] = self.fusion.last_gates.cpu().tolist()
        poles = []
        for index, branch in enumerate(self.branches):
            ssm = branch.blocks[0].ssm
            centre = None
            if ssm.lock_resonance and index < len(report.get("centres", [])):
                centre = torch.tensor(report["centres"][index])
            width = report["widths"][index] if "widths" in report else 0.05
            radius = ssm.pole_radius().mean(dim=0).cpu().tolist()
            angles = (
                ssm.pole_angles(centre, width).cpu().tolist()
                if ssm.complex_poles
                else [0.0] * ssm.d_state
            )
            poles.append({"radius": radius, "angle": angles})
        report["poles"] = poles
        return report
