"""DLinear (Zeng et al., AAAI 2023).

A moving-average split into trend and seasonal, then one linear map per part.
It remains a demanding baseline on the ETT benchmarks, which is precisely why
it belongs here: a frequency-aware state-space model that cannot beat two
linear layers has not earned its complexity.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...layers.revin import RevIN


class MovingAverageDecomposition(nn.Module):
    def __init__(self, kernel_size: int) -> None:
        super().__init__()
        self.kernel_size = kernel_size

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        front = x[:, :1, :].repeat(1, (self.kernel_size - 1) // 2, 1)
        back = x[:, -1:, :].repeat(1, self.kernel_size // 2, 1)
        padded = torch.cat([front, x, back], dim=1)
        trend = nn.functional.avg_pool1d(
            padded.transpose(1, 2), kernel_size=self.kernel_size, stride=1
        ).transpose(1, 2)
        return x - trend, trend


class DLinear(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        moving_avg: int = 25,
        individual: bool = False,
        **_: object,
    ) -> None:
        super().__init__()
        self.individual = individual
        self.n_vars = n_vars
        self.revin = RevIN(n_vars)
        self.decomp = MovingAverageDecomposition(moving_avg)

        if individual:
            self.seasonal = nn.ModuleList(nn.Linear(seq_len, pred_len) for _ in range(n_vars))
            self.trend = nn.ModuleList(nn.Linear(seq_len, pred_len) for _ in range(n_vars))
        else:
            self.seasonal = nn.Linear(seq_len, pred_len)
            self.trend = nn.Linear(seq_len, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.revin(x, "norm")
        seasonal, trend = self.decomp(x)
        seasonal, trend = seasonal.transpose(1, 2), trend.transpose(1, 2)

        if self.individual:
            seasonal = torch.stack(
                [layer(seasonal[:, i]) for i, layer in enumerate(self.seasonal)], dim=1
            )
            trend = torch.stack([layer(trend[:, i]) for i, layer in enumerate(self.trend)], dim=1)
        else:
            seasonal, trend = self.seasonal(seasonal), self.trend(trend)

        return self.revin((seasonal + trend).transpose(1, 2), "denorm")
