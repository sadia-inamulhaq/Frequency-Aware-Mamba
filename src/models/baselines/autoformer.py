"""Autoformer (Wu et al., NeurIPS 2021).

The canonical decomposition Transformer, and the natural point of comparison
for a decomposition state-space model. Auto-correlation replaces dot-product
attention: the FFT gives the correlation of the series with lagged copies of
itself, the top ``c log L`` delays are selected, and their rolled values are
aggregated with softmax weights.

One deliberate simplification: the original work concatenates calendar
covariates (month, day, weekday, hour) into the embedding. No model in this
study uses calendar features, so they are omitted here too; keeping every
model on the same inputs is what makes the comparison interpretable, and the
omission is recorded in the paper's experimental-setup section.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from ...layers.revin import RevIN
from .dlinear import MovingAverageDecomposition


class AutoCorrelation(nn.Module):
    """Period-based dependency discovery via FFT, with top-k delay aggregation."""

    def __init__(self, d_model: int, n_heads: int, factor: int = 3, dropout: float = 0.1) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.factor = factor
        self.d_head = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def _shape(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        return x.view(batch, length, self.n_heads, self.d_head).permute(0, 2, 3, 1)

    def forward(self, query: torch.Tensor, key_value: torch.Tensor) -> torch.Tensor:
        batch, length, _ = query.shape
        source = key_value.shape[1]

        # Align the key/value length to the query length, as in the reference.
        if source < length:
            pad = torch.zeros_like(key_value[:, :1]).repeat(1, length - source, 1)
            key_value = torch.cat([key_value, pad], dim=1)
        else:
            key_value = key_value[:, :length]

        q = self._shape(self.q_proj(query))  # (B, H, Dh, L)
        k = self._shape(self.k_proj(key_value))
        v = self._shape(self.v_proj(key_value))

        # Cross-correlation through the Wiener-Khinchin theorem.
        q_fft = torch.fft.rfft(q, dim=-1)
        k_fft = torch.fft.rfft(k, dim=-1)
        corr = torch.fft.irfft(q_fft * torch.conj(k_fft), n=length, dim=-1)

        top_k = max(1, min(length, int(self.factor * math.log(max(length, 2)))))
        mean_corr = corr.mean(dim=(1, 2))  # (B, L)
        weights, delays = torch.topk(mean_corr, top_k, dim=-1)
        weights = torch.softmax(weights, dim=-1)

        out = torch.zeros_like(v)
        for i in range(top_k):
            # One roll per selected delay, weighted by its correlation score.
            delay = delays[:, i]
            index = (
                torch.arange(length, device=v.device).view(1, 1, 1, -1)
                + delay.view(-1, 1, 1, 1)
            ) % length
            rolled = torch.gather(v, dim=-1, index=index.expand_as(v))
            out = out + rolled * weights[:, i].view(-1, 1, 1, 1)

        out = out.permute(0, 3, 1, 2).reshape(batch, length, -1)
        return self.dropout(self.out_proj(out))


class EncoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, moving_avg, factor, dropout) -> None:
        super().__init__()
        self.attn = AutoCorrelation(d_model, n_heads, factor, dropout)
        self.decomp1 = MovingAverageDecomposition(moving_avg)
        self.decomp2 = MovingAverageDecomposition(moving_avg)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Each sublayer keeps only the seasonal part; the trend is routed away.
        x, _ = self.decomp1(x + self.dropout(self.attn(x, x)))
        x, _ = self.decomp2(x + self.dropout(self.ff(x)))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d_model, n_heads, d_ff, moving_avg, factor, dropout, n_vars) -> None:
        super().__init__()
        self.self_attn = AutoCorrelation(d_model, n_heads, factor, dropout)
        self.cross_attn = AutoCorrelation(d_model, n_heads, factor, dropout)
        self.decomp1 = MovingAverageDecomposition(moving_avg)
        self.decomp2 = MovingAverageDecomposition(moving_avg)
        self.decomp3 = MovingAverageDecomposition(moving_avg)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model)
        )
        self.dropout = nn.Dropout(dropout)
        self.trend_proj = nn.Linear(d_model, n_vars)

    def forward(self, x: torch.Tensor, memory: torch.Tensor, trend: torch.Tensor):
        x, t1 = self.decomp1(x + self.dropout(self.self_attn(x, x)))
        x, t2 = self.decomp2(x + self.dropout(self.cross_attn(x, memory)))
        x, t3 = self.decomp3(x + self.dropout(self.ff(x)))
        # Trends extracted at every sublayer accumulate into the final forecast.
        trend = trend + self.trend_proj(t1 + t2 + t3)
        return x, trend


class Autoformer(nn.Module):
    def __init__(
        self,
        seq_len: int,
        pred_len: int,
        n_vars: int,
        label_len: int = 48,
        d_model: int = 128,
        n_layers: int = 2,
        n_heads: int = 8,
        d_ff: int = 256,
        dropout: float = 0.1,
        moving_avg: int = 25,
        factor: int = 3,
        **_: object,
    ) -> None:
        super().__init__()
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.n_vars = n_vars

        self.revin = RevIN(n_vars)
        self.decomp = MovingAverageDecomposition(moving_avg)
        self.enc_embed = nn.Linear(n_vars, d_model)
        self.dec_embed = nn.Linear(n_vars, d_model)

        self.encoder = nn.ModuleList(
            EncoderLayer(d_model, n_heads, d_ff, moving_avg, factor, dropout)
            for _ in range(n_layers)
        )
        self.decoder = nn.ModuleList(
            DecoderLayer(d_model, n_heads, d_ff, moving_avg, factor, dropout, n_vars)
            for _ in range(max(1, n_layers - 1))
        )
        self.enc_norm = nn.LayerNorm(d_model)
        self.dec_norm = nn.LayerNorm(d_model)
        self.seasonal_proj = nn.Linear(d_model, n_vars)

    def forward(self, x: torch.Tensor, x_dec: torch.Tensor | None = None) -> torch.Tensor:
        batch = x.shape[0]
        x = self.revin(x, "norm")

        seasonal_init, trend_init = self.decomp(x)
        # Decoder input: the last label_len steps, then the series mean held
        # flat over the horizon as the trend prior and zeros as the seasonal one.
        mean = x.mean(dim=1, keepdim=True).repeat(1, self.pred_len, 1)
        zeros = torch.zeros(batch, self.pred_len, self.n_vars, device=x.device, dtype=x.dtype)
        trend = torch.cat([trend_init[:, -self.label_len :], mean], dim=1)
        seasonal = torch.cat([seasonal_init[:, -self.label_len :], zeros], dim=1)

        memory = self.enc_embed(x)
        for layer in self.encoder:
            memory = layer(memory)
        memory = self.enc_norm(memory)

        h = self.dec_embed(seasonal)
        for layer in self.decoder:
            h, trend = layer(h, memory, trend)
        seasonal_out = self.seasonal_proj(self.dec_norm(h))

        out = (trend + seasonal_out)[:, -self.pred_len :]
        return self.revin(out, "denorm")
