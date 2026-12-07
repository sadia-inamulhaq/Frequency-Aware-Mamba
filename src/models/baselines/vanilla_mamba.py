"""A real-pole selective state-space forecaster: the control condition.

This is the load-bearing baseline for the paper's claim. It is FAMamba with the
decomposition removed and the poles returned to Mamba's real diagonal
parameterisation, built from the *same* ``BRS6Block`` code with
``complex_poles=False``. Embedding, gating, causal convolution, head, RevIN,
optimiser and data are all shared, so a difference in results is attributable
to the pole algebra and the band structure rather than to engineering.

Architecturally it corresponds to the family of Mamba forecasters that inherit
S6 unchanged (S-Mamba, TimeMachine, MambaTS and the decomposition-based
variants), all of which leave the state transition frequency-agnostic.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from ...layers.brs6 import BRS6Block
from ...layers.revin import RevIN


class VanillaMamba(nn.Module):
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
        head_dim: int = 32,
        channel_mixing: bool = False,
        bidirectional: bool = False,
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        chunk_size: int | None = 32,
        grad_checkpoint: bool = True,
        **_: object,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_vars = n_vars
        self.channel_mixing = channel_mixing
        self.grad_checkpoint = grad_checkpoint

        self.revin = RevIN(n_vars)
        self.embed = nn.Linear(n_vars if channel_mixing else 1, d_model)
        self.blocks = nn.ModuleList(
            BRS6Block(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                dropout=dropout,
                complex_poles=False,
                bidirectional=bidirectional,
                dt_min=dt_min,
                dt_max=dt_max,
                chunk_size=chunk_size,
            )
            for _ in range(n_layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.head_proj = nn.Linear(d_model, head_dim)
        self.dropout = nn.Dropout(dropout)
        if channel_mixing:
            self.unmix = nn.Linear(head_dim, n_vars)
            self.head = nn.Linear(seq_len, pred_len)
        else:
            self.head = nn.Linear(seq_len * head_dim, pred_len)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch = x.shape[0]
        x = self.revin(x, "norm")

        if self.channel_mixing:
            token = x
        else:
            token = x.permute(0, 2, 1).reshape(batch * self.n_vars, self.seq_len, 1)

        h = self.embed(token)
        for block in self.blocks:
            # Matched to FAMamba so the memory and speed comparison is honest.
            if self.grad_checkpoint and self.training:
                h = checkpoint(block, h, None, 0.05, use_reentrant=False)
            else:
                h = block(h)
        h = self.dropout(self.head_proj(self.norm(h)))

        if self.channel_mixing:
            out = self.head(self.unmix(h).permute(0, 2, 1)).permute(0, 2, 1)
        else:
            out = self.head(h.reshape(batch * self.n_vars, -1))
            out = out.view(batch, self.n_vars, self.pred_len).permute(0, 2, 1)

        return self.revin(out, "denorm")
