"""Training and evaluation for a single run.

One run is one (dataset, model, horizon, seed) cell. Everything a result needs
to be reproduced -- the resolved config, the library versions, the device, the
wall-clock cost and the metrics -- is written to a single JSON file, and a run
whose JSON already exists is skipped. That is what lets the benchmark survive
Kaggle's twelve-hour session cap: restart the notebook and it picks up where it
stopped.
"""

from __future__ import annotations

import json
import math
import os
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .config import Config, run_name
from .data.dataset import build_dataloaders, load_train_series
from .data.stats import band_centres_from_series
from .losses import build_loss
from .metrics import MetricAccumulator
from .models.registry import build_model, count_parameters


def set_seed(seed: int) -> None:
    """Seed every source of randomness the run touches."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # cuDNN autotuning picks different algorithms run to run, which perturbs
    # floating-point reduction order; determinism matters more here than speed.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def pick_device(requested: str | None = None) -> torch.device:
    if requested:
        return torch.device(requested)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _initial_band_centres(cfg: Config) -> np.ndarray | None:
    """Welch-periodogram band centres from the training split."""
    if str(cfg.get_path("model.name")).lower() != "famamba":
        return None
    if not cfg.get_path("model.lsd.init_from_periodogram", True):
        return None
    series = load_train_series(cfg)
    return band_centres_from_series(
        series,
        n_bands=int(cfg.get_path("model.n_bands", 3)),
        known_periods=cfg.get_path("data.known_periods"),
        seq_len=int(cfg.get_path("data.seq_len")),
    )


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader,
    device: torch.device,
    pred_len: int,
    bands,
    band_names,
    collect: bool = False,
    max_batches: int | None = None,
) -> tuple[dict[str, float], torch.Tensor | None, torch.Tensor | None]:
    """Metrics over a split, accumulated batch by batch to bound memory.

    ``max_batches`` is only ever used for the per-epoch validation pass, where
    the number is a model-selection signal rather than a reported result. Test
    metrics are always computed over the complete split.

    When the cap bites, batches are taken at a stride rather than from the
    front. Validation windows are in chronological order, so a prefix would
    select on a few weeks of one season; a stride spans the whole split.

    Predictions are only retained when ``collect`` is set, which the
    qualitative figure needs and nothing else does. Keeping them
    unconditionally costs gigabytes on Electricity at long horizons.
    """
    model.eval()
    stride = 1
    if max_batches is not None and len(loader) > max_batches:
        stride = math.ceil(len(loader) / max_batches)

    accumulator = MetricAccumulator(bands, band_names)
    preds, trues = [], []
    for index, (x, y) in enumerate(loader):
        if index % stride:
            continue
        x = x.to(device, non_blocking=True)
        out = model(x).float().cpu()
        target = y[:, -pred_len:, :].float()
        accumulator.update(out, target)
        if collect:
            preds.append(out)
            trues.append(target)

    metrics = accumulator.compute()
    if not collect:
        return metrics, None, None
    return metrics, torch.cat(preds), torch.cat(trues)


def train_one_run(
    cfg: Config,
    smoke: bool = False,
    device: torch.device | None = None,
    tag: str = "",
    save_predictions: bool = False,
    overwrite: bool = False,
) -> dict:
    """Train, early-stop on validation MSE, then evaluate on the test split."""
    name = run_name(cfg, tag)
    results_dir = Path(cfg.get_path("log.results_dir"))
    results_dir.mkdir(parents=True, exist_ok=True)
    result_path = results_dir / f"{name}.json"

    if result_path.exists() and not overwrite:
        with result_path.open("r", encoding="utf-8") as handle:
            existing = json.load(handle)
        print(f"[skip] {name}: mse={existing['test']['mse']:.4f}")
        return existing

    seed = int(cfg.get_path("train.seed"))
    set_seed(seed)
    device = device or pick_device()
    pred_len = int(cfg.get_path("data.pred_len"))
    bands = cfg.get_path("eval.pbse_bands")
    band_names = cfg.get_path("eval.pbse_band_names")

    epochs = 2 if smoke else int(cfg.get_path("train.epochs"))
    subsample = 256 if smoke else None

    loaders = build_dataloaders(cfg, subsample=subsample)
    model = build_model(cfg, init_centres=_initial_band_centres(cfg)).to(device)
    loss_fn = build_loss(cfg)

    optimiser = torch.optim.Adam(
        model.parameters(),
        lr=float(cfg.get_path("train.lr")),
        weight_decay=float(cfg.get_path("train.weight_decay", 0.0)),
    )
    scheduler = None
    if cfg.get_path("train.lr_schedule") == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimiser, T_max=epochs)
    elif cfg.get_path("train.lr_schedule") == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(optimiser, step_size=1, gamma=0.5)

    grad_clip = float(cfg.get_path("train.grad_clip", 0.0))
    patience = int(cfg.get_path("train.patience"))
    verbose = bool(cfg.get_path("log.verbose", True))

    best_val = float("inf")
    best_state: dict | None = None
    best_epoch = -1
    epochs_without_gain = 0
    history: list[dict] = []
    started = time.time()

    max_batches = cfg.get_path("train.max_batches")
    max_batches = int(max_batches) if max_batches else None
    val_max_batches = cfg.get_path("eval.val_max_batches")
    val_max_batches = int(val_max_batches) if val_max_batches else None

    for epoch in range(epochs):
        model.train()
        epoch_start = time.time()
        running = 0.0
        n_batches = 0

        for x, y in loaders["train"]:
            if max_batches is not None and n_batches >= max_batches:
                break
            x = x.to(device, non_blocking=True)
            target = y[:, -pred_len:, :].to(device, non_blocking=True)

            optimiser.zero_grad(set_to_none=True)
            loss, _ = loss_fn(model(x), target)
            loss.backward()
            if grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimiser.step()

            running += float(loss.detach())
            n_batches += 1

        train_time = time.time() - epoch_start
        val_metrics, _, _ = evaluate(
            model, loaders["val"], device, pred_len, bands, band_names,
            max_batches=val_max_batches,
        )
        if scheduler is not None:
            scheduler.step()

        history.append(
            {
                "epoch": epoch,
                "batches": n_batches,
                "train_loss": running / max(n_batches, 1),
                "val_mse": val_metrics["mse"],
                "val_mae": val_metrics["mae"],
                "seconds": train_time,
            }
        )
        if verbose:
            print(
                f"[{name}] epoch {epoch + 1}/{epochs} "
                f"train={running / max(n_batches, 1):.4f} "
                f"val_mse={val_metrics['mse']:.4f} ({train_time:.1f}s)",
                # A run lasting tens of minutes is unobservable if its progress
                # sits in a block buffer until the process exits.
                flush=True,
            )

        if val_metrics["mse"] < best_val - 1e-6:
            best_val = val_metrics["mse"]
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_without_gain = 0
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                if verbose:
                    print(f"[{name}] early stop at epoch {epoch + 1}", flush=True)
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    # Reported metrics always use the complete split, whatever cap was applied
    # to the per-epoch validation signal during training.
    test_metrics, pred, true = evaluate(
        model, loaders["test"], device, pred_len, bands, band_names, collect=save_predictions
    )
    val_metrics, _, _ = evaluate(model, loaders["val"], device, pred_len, bands, band_names)

    record = {
        "name": name,
        "dataset": cfg.get_path("data.name"),
        "model": cfg.get_path("model.name"),
        "seq_len": int(cfg.get_path("data.seq_len")),
        "pred_len": pred_len,
        "seed": seed,
        "tag": tag,
        "smoke": smoke,
        "test": test_metrics,
        "val": val_metrics,
        "best_epoch": best_epoch,
        "epochs_run": len(history),
        "max_batches": max_batches,
        "batches_per_epoch": history[0]["batches"] if history else 0,
        "history": history,
        "n_parameters": count_parameters(model),
        "train_seconds": time.time() - started,
        "seconds_per_epoch": float(np.mean([h["seconds"] for h in history])) if history else 0.0,
        "device": str(device),
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "config": json.loads(json.dumps(dict(cfg), default=str)),
    }
    # Ablation runs set this block so the ablation table can be rebuilt from the
    # result files alone, without reconstructing which override produced which.
    if cfg.get_path("ablation") is not None:
        record["ablation"] = dict(cfg.get_path("ablation"))
    if hasattr(model, "band_report"):
        record["bands"] = model.band_report()

    # Written via a temporary file and renamed, so a reader never catches a
    # half-written result and two workers that happen to run the same cell
    # cannot interleave into one corrupt file.
    staged = result_path.with_suffix(f".json.{os.getpid()}.tmp")
    with staged.open("w", encoding="utf-8") as handle:
        json.dump(record, handle, indent=2)
    os.replace(staged, result_path)

    if save_predictions and pred is not None:
        np.savez_compressed(
            results_dir / f"{name}_pred.npz", pred=pred.numpy(), true=true.numpy()
        )

    if verbose:
        print(
            f"[done] {name}: test_mse={test_metrics['mse']:.4f} "
            f"test_mae={test_metrics['mae']:.4f} ({record['train_seconds']:.0f}s)",
            flush=True,
        )
    return record


def results_exist(cfg: Config, tag: str = "") -> bool:
    path = Path(cfg.get_path("log.results_dir")) / f"{run_name(cfg, tag)}.json"
    return path.exists()


def load_results(results_dir: str | os.PathLike = "./results/runs") -> list[dict]:
    """Every committed run record, for the analysis scripts."""
    records = []
    for path in sorted(Path(results_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            records.append(json.load(handle))
    return records
