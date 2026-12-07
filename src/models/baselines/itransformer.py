"""iTransformer (Liu et al., ICLR 2024).

Inverts the usual tokenisation: each *variable's* whole series becomes one
token, so attention models cross-variate structure rather than cross-time
structure. It is the strongest Transformer baseline on the many-variable
datasets, Electricity in particular.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...layers.revin import RevIN


class ITransformer(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 256,
        dropout: float = 0.1,
        **_: object,
    ) -> None:
        super().__init__()
        self.revin = RevIN(n_vars)
        self.embed = nn.Linear(seq_len, d_model)
        self.dropout = nn.Dropout(dropout)

        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.head = nn.Linear(d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.revin(x, "norm")
        # (B, L, N) -> (B, N, L): one token per variable.
        tokens = self.dropout(self.embed(x.permute(0, 2, 1)))
        h = self.encoder(tokens)
        return self.revin(self.head(h).permute(0, 2, 1), "denorm")
