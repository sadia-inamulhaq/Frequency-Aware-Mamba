"""PatchTST (Nie et al., ICLR 2023).

Channel-independent patching with a Transformer encoder over patch tokens.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ...layers.revin import RevIN


class PatchTST(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        d_model: int = 128,
        n_layers: int = 3,
        n_heads: int = 8,
        d_ff: int = 256,
        dropout: float = 0.1,
        patch_len: int = 16,
        stride: int = 8,
        **_: object,
    ) -> None:
        super().__init__()
        self.n_vars = n_vars
        self.pred_len = pred_len
        self.patch_len = patch_len
        self.stride = stride
        self.revin = RevIN(n_vars)

        # Replication-pad the tail so the final window is not discarded.
        self.pad = stride
        n_patches = (seq_len + self.pad - patch_len) // stride + 1
        self.n_patches = n_patches

        self.embed = nn.Linear(patch_len, d_model)
        self.pos = nn.Parameter(torch.randn(1, n_patches, d_model) * 0.02)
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
        self.head = nn.Linear(n_patches * d_model, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        x = self.revin(x, "norm")

        series = x.permute(0, 2, 1)  # (B, N, L)
        series = nn.functional.pad(series, (0, self.pad), mode="replicate")
        patches = series.unfold(dimension=-1, size=self.patch_len, step=self.stride)
        patches = patches.reshape(batch * self.n_vars, self.n_patches, self.patch_len)

        h = self.dropout(self.embed(patches) + self.pos)
        h = self.encoder(h).reshape(batch * self.n_vars, -1)

        out = self.head(h).view(batch, self.n_vars, self.pred_len).permute(0, 2, 1)
        return self.revin(out, "denorm")
