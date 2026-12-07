"""Parallel associative scan for first-order linear recurrences.

Every selective state-space layer reduces to

    h_t = a_t * h_{t-1} + b_t,      h_{-1} = 0

with per-step, input-dependent coefficients. Writing the step as the affine map
``P_t: h -> a_t h + b_t`` makes the recurrence an associative reduction,

    P_i . P_j = (a_i a_j,  a_j b_i + b_j),

so the whole sequence can be resolved by a Hillis-Steele scan in log2(L) rounds
instead of L sequential steps.

Two variants are provided because FAMamba needs both: ``selective_scan`` for the
real poles of a standard S6 layer, and ``selective_scan_complex`` for the
band-resonant complex poles, where a complex number plays the role of the 2x2
rotation-scaling block. Complex values are carried as real tensors with a
trailing axis of size two rather than ``torch.complex``; that keeps the kernel
working identically on CPU and GPU and avoids complex-dtype gaps in autograd and
mixed precision.

There is no CUDA extension here on purpose: the whole repository must be
reproducible without compiling anything.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

__all__ = [
    "selective_scan",
    "selective_scan_complex",
    "selective_scan_sequential",
    "selective_scan_complex_sequential",
    "complex_mul",
]


def complex_mul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Multiply two complex tensors stored as ``(..., 2)`` real pairs."""
    xr, xi = x[..., 0], x[..., 1]
    yr, yi = y[..., 0], y[..., 1]
    return torch.stack((xr * yr - xi * yi, xr * yi + xi * yr), dim=-1)


def _pad_front(x: torch.Tensor, shift: int, time_dim: int, value: float) -> torch.Tensor:
    """Shift ``x`` forward in time along ``time_dim``, filling with ``value``."""
    trailing = x.dim() - 1 - time_dim
    # F.pad reads pairs from the last dimension backwards.
    pad = [0, 0] * trailing + [shift, 0]
    return F.pad(x.narrow(time_dim, 0, x.shape[time_dim] - shift), pad, value=value)


def _scan_real_parallel(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Inclusive scan over dim -2. Returns (cumulative decay, states)."""
    length = a.shape[-2]
    shift = 1
    while shift < length:
        a_prev = _pad_front(a, shift, time_dim=a.dim() - 2, value=1.0)
        b_prev = _pad_front(b, shift, time_dim=b.dim() - 2, value=0.0)
        # b must be updated with the *current* a, before a is composed.
        b = a * b_prev + b
        a = a * a_prev
        shift *= 2
    return a, b


def _pad_front_complex(x: torch.Tensor, shift: int, identity: bool) -> torch.Tensor:
    """Shift a ``(..., L, D, 2)`` complex tensor forward along its time axis.

    The two components are padded separately so the fill value can be the
    complex identity ``1 + 0j`` for decay coefficients and ``0 + 0j`` for input
    contributions. Padding the packed tensor with a single scalar and repairing
    it afterwards would cost several full-size temporaries per round, which is
    the difference between this scan fitting in memory and not.
    """
    time_dim = x.dim() - 3
    real = _pad_front(x[..., 0], shift, time_dim=time_dim, value=1.0 if identity else 0.0)
    imag = _pad_front(x[..., 1], shift, time_dim=time_dim, value=0.0)
    return torch.stack((real, imag), dim=-1)


def _scan_complex_parallel(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Complex counterpart of :func:`_scan_real_parallel`; time axis is -3."""
    length = a.shape[-3]
    shift = 1
    while shift < length:
        b = complex_mul(a, _pad_front_complex(b, shift, identity=False)) + b
        a = complex_mul(a, _pad_front_complex(a, shift, identity=True))
        shift *= 2
    return a, b


def selective_scan(
    a: torch.Tensor, b: torch.Tensor, chunk_size: int | None = None
) -> torch.Tensor:
    """Resolve ``h_t = a_t h_{t-1} + b_t`` for real coefficients.

    Args:
        a: decay coefficients, shape ``(..., L, D)``, already discretised.
        b: input contributions, same shape as ``a``.
        chunk_size: if given, the sequence is processed in blocks of this many
            steps with a sequentially propagated carry. The result is identical;
            peak activation memory drops from ``O(L)`` to ``O(chunk_size)`` per
            block, which is what makes the 321-variable Electricity runs fit.

    Returns:
        States ``h``, shape ``(..., L, D)``.
    """
    if a.shape != b.shape:
        raise ValueError(f"a and b must match, got {tuple(a.shape)} vs {tuple(b.shape)}")
    length = a.shape[-2]
    if chunk_size is None or chunk_size >= length:
        return _scan_real_parallel(a, b)[1]

    outputs = []
    carry = torch.zeros_like(a[..., 0, :])
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        a_cum, states = _scan_real_parallel(a[..., start:stop, :], b[..., start:stop, :])
        # Linearity lets us fold the carry in after the fact.
        states = states + a_cum * carry.unsqueeze(-2)
        carry = states[..., -1, :]
        outputs.append(states)
    return torch.cat(outputs, dim=-2)


def selective_scan_complex(
    a: torch.Tensor, b: torch.Tensor, chunk_size: int | None = None
) -> torch.Tensor:
    """Complex-pole version of :func:`selective_scan`.

    Args:
        a: shape ``(..., L, D, 2)`` holding the discretised complex poles.
        b: shape ``(..., L, D, 2)`` holding the complex input contributions.

    Returns:
        Complex states, shape ``(..., L, D, 2)``.
    """
    if a.shape != b.shape:
        raise ValueError(f"a and b must match, got {tuple(a.shape)} vs {tuple(b.shape)}")
    if a.shape[-1] != 2:
        raise ValueError("complex tensors must end with a size-2 axis")
    length = a.shape[-3]
    if chunk_size is None or chunk_size >= length:
        return _scan_complex_parallel(a, b)[1]

    outputs = []
    carry = torch.zeros_like(a[..., 0, :, :])
    for start in range(0, length, chunk_size):
        stop = min(start + chunk_size, length)
        a_cum, states = _scan_complex_parallel(
            a[..., start:stop, :, :], b[..., start:stop, :, :]
        )
        states = states + complex_mul(a_cum, carry.unsqueeze(-3))
        carry = states[..., -1, :, :]
        outputs.append(states)
    return torch.cat(outputs, dim=-3)


def selective_scan_sequential(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Readable O(L) reference implementation; the test suite checks against it."""
    states = []
    h = torch.zeros_like(a[..., 0, :])
    for t in range(a.shape[-2]):
        h = a[..., t, :] * h + b[..., t, :]
        states.append(h)
    return torch.stack(states, dim=-2)


def selective_scan_complex_sequential(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Complex reference implementation."""
    states = []
    h = torch.zeros_like(a[..., 0, :, :])
    for t in range(a.shape[-3]):
        h = complex_mul(a[..., t, :, :], h) + b[..., t, :, :]
        states.append(h)
    return torch.stack(states, dim=-3)
