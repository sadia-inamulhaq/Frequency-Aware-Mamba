"""Efficiency benchmark: parameters, memory, throughput and scaling with length.

Two things are measured.

1. A per-model cost table at the protocol settings, so the accuracy table can be
   read against what each model costs.
2. Inference latency as the lookback grows from 96 to 1536 tokens. This is where
   the state-space formulation is supposed to pay off: the scan is O(L log L) in
   depth and O(L) in work, against O(L^2) for an attention baseline. Measuring it
   is the only way to claim it.

Timings are wall-clock on whatever device is available and are therefore only
comparable within a single table, which the paper states.

Run this on an otherwise idle machine. Training jobs sharing the CPU inflate
every latency here by an amount that differs per model, which would silently
reorder the table. The contention probe below is recorded so that a reader --
or a later self -- can tell whether that rule was followed.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.models.registry import build_model, count_parameters
from src.train import pick_device

MODELS = ["famamba", "vanilla_mamba", "dlinear", "patchtst", "itransformer", "autoformer"]
SCALING_LENGTHS = [96, 192, 384, 768, 1536]


#: Median wall time of :func:`contention_probe` on an idle machine. Calibrated
#: once on the reference CPU; a run that reports much more than this was
#: competing with something and its latencies should not be quoted.
PROBE_IDLE_MS = 6.0


def contention_probe(repeats: int = 25) -> float:
    """Median time of a fixed small matmul, as a measure of machine load."""
    a = torch.randn(512, 512)
    b = torch.randn(512, 512)
    for _ in range(3):
        a @ b
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        a @ b
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(samples))


def _peak_memory_mb(device: torch.device) -> float:
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / 1e6
    # No portable per-process peak on CPU; the field is reported as unavailable
    # rather than filled with a number that does not mean what it looks like.
    return float("nan")


def _reset_memory(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_forward(model, x, device, repeats: int, warmup: int = 2) -> tuple[float, float]:
    """Median and interquartile range of forward-pass wall time, in milliseconds."""
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        _sync(device)
        samples = []
        for _ in range(repeats):
            start = time.perf_counter()
            model(x)
            _sync(device)
            samples.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(samples)), float(np.subtract(*np.percentile(samples, [75, 25])))


def time_train_step(model, x, y, device, repeats: int, warmup: int = 2) -> float:
    """Median wall time of a full forward, backward and optimiser step, in ms."""
    model.train()
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = torch.nn.MSELoss()

    def step():
        optimiser.zero_grad(set_to_none=True)
        criterion(model(x), y).backward()
        optimiser.step()

    for _ in range(warmup):
        step()
    _sync(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        step()
        _sync(device)
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(np.median(samples))


def cost_table(dataset: str, pred_len: int, batch: int, repeats: int, device) -> list[dict]:
    """Parameters, memory and step time for every model at the protocol settings."""
    rows = []
    for name in MODELS:
        cfg = load_config(dataset, name, pred_len=pred_len, seed=2021)
        seq_len = int(cfg.get_path("data.seq_len"))
        n_vars = int(cfg.get_path("data.n_vars"))
        model = build_model(cfg).to(device)

        x = torch.randn(batch, seq_len, n_vars, device=device)
        y = torch.randn(batch, pred_len, n_vars, device=device)

        _reset_memory(device)
        infer_ms, infer_iqr = time_forward(model, x, device, repeats)
        infer_mem = _peak_memory_mb(device)
        _reset_memory(device)
        train_ms = time_train_step(model, x, y, device, repeats)

        rows.append({
            "model": name,
            "parameters": count_parameters(model),
            "inference_ms": infer_ms,
            "inference_ms_iqr": infer_iqr,
            "train_step_ms": train_ms,
            "inference_peak_mb": infer_mem,
            "train_peak_mb": _peak_memory_mb(device),
        })
        print(f"  {name:<16s} {rows[-1]['parameters']:>9,d} params  "
              f"{infer_ms:8.1f} ms infer  {train_ms:8.1f} ms/step", flush=True)
        del model
    return rows


def scaling_curve(dataset: str, batch: int, repeats: int, device) -> list[dict]:
    """Inference latency against lookback length, for the scaling figure."""
    rows = []
    for seq_len in SCALING_LENGTHS:
        for name in ["famamba", "vanilla_mamba", "patchtst", "itransformer", "dlinear"]:
            cfg = load_config(dataset, name, pred_len=96, seed=2021,
                              cli_sets=[f"data.seq_len={seq_len}"])
            n_vars = int(cfg.get_path("data.n_vars"))
            try:
                model = build_model(cfg).to(device)
                x = torch.randn(batch, seq_len, n_vars, device=device)
                _reset_memory(device)
                latency, _ = time_forward(model, x, device, repeats, warmup=1)
                rows.append({
                    "model": name, "seq_len": seq_len,
                    "inference_ms": latency, "peak_mb": _peak_memory_mb(device),
                })
                del model
            except RuntimeError as error:  # out of memory at the longest lengths
                rows.append({"model": name, "seq_len": seq_len,
                             "inference_ms": None, "error": str(error)[:200]})
            print(f"  L={seq_len:<5d} {name:<16s} "
                  f"{rows[-1].get('inference_ms') or float('nan'):8.1f} ms", flush=True)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="etth1")
    parser.add_argument("--pred_len", type=int, default=96)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=10)
    parser.add_argument("--device", default=None)
    parser.add_argument("--skip-scaling", action="store_true")
    parser.add_argument("--out", default="./results/efficiency")
    args = parser.parse_args(argv)

    device = pick_device(args.device)
    torch.manual_seed(2021)
    print(f"device: {device}")

    probe = contention_probe()
    print(f"contention probe: {probe:.1f} ms (idle reference {PROBE_IDLE_MS:.1f} ms)")
    if probe > 2 * PROBE_IDLE_MS:
        print("  WARNING: the machine is busy; these latencies are not usable")

    print("\ncost table:")
    costs = cost_table(args.dataset, args.pred_len, args.batch, args.repeats, device)

    scaling = []
    if not args.skip_scaling:
        print("\nscaling curve:")
        scaling = scaling_curve(args.dataset, args.batch, max(3, args.repeats // 3), device)

    payload = {
        "dataset": args.dataset,
        "pred_len": args.pred_len,
        "batch_size": args.batch,
        "repeats": args.repeats,
        "device": str(device),
        "contention_probe_ms": probe,
        "contention_probe_idle_ms": PROBE_IDLE_MS,
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "processor": platform.processor(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "cost_table": costs,
        "scaling": scaling,
    }
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "efficiency.json").write_text(json.dumps(payload, indent=2))
    print(f"\nwrote {out / 'efficiency.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
