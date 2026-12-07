"""Time a forward+backward step for a model under config overrides.

Used to size the experimental budget: the reduced CPU protocol is only
defensible if the per-step cost is as low as the architecture allows.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import _coerce, load_config  # noqa: E402
from src.data.stats import band_centres_from_series  # noqa: E402
from src.models.registry import build_model, count_parameters  # noqa: E402


def time_model(cfg, steps: int = 6) -> tuple[float, int]:
    seq_len = int(cfg.get_path("data.seq_len"))
    pred_len = int(cfg.get_path("data.pred_len"))
    n_vars = int(cfg.get_path("data.n_vars"))
    batch = int(cfg.get_path("train.batch_size"))

    centres = None
    if cfg.get_path("model.name") == "famamba":
        import numpy as np

        centres = band_centres_from_series(
            np.empty((0, 1), dtype="float32"),
            n_bands=int(cfg.get_path("model.n_bands", 3)),
            known_periods=cfg.get_path("data.known_periods"),
            seq_len=seq_len,
        )
    model = build_model(cfg, init_centres=centres)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    x = torch.randn(batch, seq_len, n_vars)
    y = torch.randn(batch, pred_len, n_vars)

    for _ in range(2):  # warm-up
        opt.zero_grad()
        out = model(x)
        out = out[0] if isinstance(out, tuple) else out
        torch.nn.functional.mse_loss(out, y).backward()
        opt.step()

    start = time.perf_counter()
    for _ in range(steps):
        opt.zero_grad()
        out = model(x)
        out = out[0] if isinstance(out, tuple) else out
        torch.nn.functional.mse_loss(out, y).backward()
        opt.step()
    return (time.perf_counter() - start) / steps, count_parameters(model)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="etth1")
    parser.add_argument("--model", default="famamba")
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--steps", type=int, default=6)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--set", action="append", default=[], dest="overrides")
    args = parser.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    overrides = {}
    for item in args.overrides:
        key, value = item.split("=", 1)
        overrides[key] = _coerce(value)
    cfg = load_config(args.dataset, args.model, pred_len=args.pred_len, seed=2021,
                      overrides=overrides)
    per_step, params = time_model(cfg, args.steps)
    tag = " ".join(args.overrides) or "default"
    print(f"{args.model:<14s} {args.dataset:<12s} H={args.pred_len:<4d} "
          f"threads={torch.get_num_threads()} params={params:>8,d} "
          f"{per_step * 1000:7.0f} ms/step   [{tag}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
