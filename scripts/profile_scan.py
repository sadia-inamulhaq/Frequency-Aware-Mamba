"""Micro-benchmark for the scan and the tokenisation choice.

The dominant cost of a pure-PyTorch selective SSM is materialising the
``(batch, time, d_inner, d_state)`` state tensor. Channel-independent
tokenisation multiplies the batch by the number of variables, so this script
exists to quantify that trade-off before spending GPU hours on it.
"""

from __future__ import annotations

import time

import torch

from src.layers.scan import selective_scan, selective_scan_complex


def bench(fn, *args, steps: int = 3) -> float:
    for _ in range(1):
        fn(*args)
    start = time.time()
    for _ in range(steps):
        fn(*args)
    return (time.time() - start) / steps


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    L, D, N = 96, 128, 4

    print(f"device={device}  L={L} d_inner={D} d_state={N}")
    print(f"{'tokenisation':>22s} {'B_eff':>6s} {'elems':>9s} {'real':>9s} {'complex':>9s}")

    for label, b_eff in [
        ("channel-mix ETTh1", 32),
        ("channel-indep ETTh1", 32 * 7),
        ("channel-mix Weather", 16),
        ("channel-indep Weather", 16 * 21),
    ]:
        a = torch.rand(b_eff, L, D * N, device=device) * 0.9 + 0.05
        b = torch.randn(b_eff, L, D * N, device=device)
        ac = torch.randn(b_eff, L, D * N, 2, device=device) * 0.3
        bc = torch.randn(b_eff, L, D * N, 2, device=device)

        t_real = bench(lambda: selective_scan(a, b, chunk_size=32))
        t_cplx = bench(lambda: selective_scan_complex(ac, bc, chunk_size=32))
        print(
            f"{label:>22s} {b_eff:6d} {b_eff * L * D * N / 1e6:8.1f}M "
            f"{t_real * 1000:8.1f}ms {t_cplx * 1000:8.1f}ms"
        )

    print("\nchunk size sweep (channel-mix ETTh1, complex):")
    ac = torch.randn(32, L, D * N, 2, device=device) * 0.3
    bc = torch.randn(32, L, D * N, 2, device=device)
    for chunk in (8, 16, 32, 48, None):
        t = bench(lambda: selective_scan_complex(ac, bc, chunk_size=chunk))
        print(f"  chunk={str(chunk):>4s}  {t * 1000:7.1f}ms")


if __name__ == "__main__":
    main()
