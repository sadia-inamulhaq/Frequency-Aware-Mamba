"""Reversible instance normalisation (Kim et al., ICLR 2021).

Each lookback window is standardised by its own statistics before the model
sees it, and the statistics are reinstated on the forecast. This is what makes
long-horizon forecasters robust to the distribution shift between the training
period and the test period, and every baseline here uses the identical module
so the comparison stays about architecture rather than normalisation.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class RevIN(nn.Module):
    def __init__(self, n_vars: int, eps: float = 1e-5, affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.affine = affine
        if affine:
            self.weight = nn.Parameter(torch.ones(n_vars))
            self.bias = nn.Parameter(torch.zeros(n_vars))
        self._mean: torch.Tensor | None = None
        self._stdev: torch.Tensor | None = None

    def forward(self, x: torch.Tensor, mode: str) -> torch.Tensor:
        """``x`` is ``(B, L, N)``; ``mode`` is ``"norm"`` or ``"denorm"``."""
        if mode == "norm":
            self._mean = x.mean(dim=1, keepdim=True).detach()
            self._stdev = torch.sqrt(
                x.var(dim=1, keepdim=True, unbiased=False) + self.eps
            ).detach()
            x = (x - self._mean) / self._stdev
            if self.affine:
                x = x * self.weight + self.bias
            return x

        if mode == "denorm":
            if self._mean is None or self._stdev is None:
                raise RuntimeError("call RevIN with mode='norm' before 'denorm'")
            if self.affine:
                x = (x - self.bias) / (self.weight + self.eps * self.eps)
            return x * self._stdev + self._mean

        raise ValueError(f"mode must be 'norm' or 'denorm', got {mode!r}")
