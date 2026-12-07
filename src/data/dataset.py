"""Windowed forecasting datasets with the standard LTSF split protocol.

The split boundaries reproduce `thuml/Time-Series-Library` exactly, because the
published baseline numbers we compare against were produced under them:

* ``ett_hour``   - fixed 12/4/4-month boundaries (6:2:2) at hourly resolution
* ``ett_minute`` - the same months at 15-minute resolution
* ``custom``     - 70/10/20 fractions, used for Weather and Electricity

Two details matter for correctness and are easy to get wrong:

1. The validation and test windows start ``seq_len`` steps *before* their split
   boundary, so the first target in each split is predictable from a full
   lookback and no sample is silently dropped.
2. The standardiser is fitted on the training segment alone. Fitting on the
   whole series leaks test statistics into training and inflates results.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

SPLITS = ("train", "val", "test")


def _split_borders(loader: str, n_rows: int, seq_len: int) -> tuple[list[int], list[int]]:
    """Return inclusive starts and exclusive ends for train/val/test."""
    if loader == "ett_hour":
        month = 30 * 24
        train_end, val_end, test_end = 12 * month, 16 * month, 20 * month
    elif loader == "ett_minute":
        month = 30 * 24 * 4
        train_end, val_end, test_end = 12 * month, 16 * month, 20 * month
    elif loader == "custom":
        n_train = int(n_rows * 0.7)
        n_test = int(n_rows * 0.2)
        train_end = n_train
        val_end = n_rows - n_test
        test_end = n_rows
    else:
        raise ValueError(f"unknown loader {loader!r}")

    if test_end > n_rows:
        raise ValueError(
            f"{loader} expects at least {test_end} rows but the file has {n_rows}"
        )

    starts = [0, train_end - seq_len, val_end - seq_len]
    ends = [train_end, val_end, test_end]
    return starts, ends


class ForecastWindowDataset(Dataset):
    """Sliding windows of (lookback, horizon) over one chronological split."""

    def __init__(
        self,
        root: str | Path,
        file: str,
        loader: str,
        split: str,
        seq_len: int,
        pred_len: int,
        label_len: int = 48,
        scale: bool = True,
        subsample: int | None = None,
    ) -> None:
        if split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.label_len = label_len
        self.split = split

        path = Path(root) / file
        if not path.exists():
            raise FileNotFoundError(
                f"{path} is missing. Run: python -m src.data.download --all"
            )
        frame = pd.read_csv(path)
        # TSLib convention: column 0 is the timestamp, the rest are variables.
        values = frame[frame.columns[1:]].to_numpy(dtype=np.float32)

        starts, ends = _split_borders(loader, len(frame), seq_len)
        index = SPLITS.index(split)

        if scale:
            train_segment = values[starts[0] : ends[0]]
            self.mean = train_segment.mean(axis=0, keepdims=True)
            self.std = train_segment.std(axis=0, keepdims=True)
            self.std[self.std < 1e-8] = 1.0
            values = (values - self.mean) / self.std
        else:
            self.mean = np.zeros((1, values.shape[1]), dtype=np.float32)
            self.std = np.ones((1, values.shape[1]), dtype=np.float32)

        self.data = values[starts[index] : ends[index]]
        self.n_vars = self.data.shape[1]

        n_windows = len(self.data) - seq_len - pred_len + 1
        if n_windows <= 0:
            raise ValueError(
                f"{split} split of {file} holds {len(self.data)} rows, too few for "
                f"seq_len={seq_len} + pred_len={pred_len}"
            )
        self.offsets = np.arange(n_windows)
        if subsample is not None and subsample < n_windows:
            # Deterministic thinning for smoke tests; keeps chronological spread.
            self.offsets = np.linspace(0, n_windows - 1, subsample).astype(np.int64)

    def __len__(self) -> int:
        return len(self.offsets)

    def __getitem__(self, idx: int):
        start = int(self.offsets[idx])
        x_end = start + self.seq_len
        y_start = x_end - self.label_len
        y_end = x_end + self.pred_len

        x = torch.from_numpy(self.data[start:x_end].copy())
        # Carries label_len warm-up steps ahead of the horizon for decoder-style
        # baselines (Autoformer); direct models slice off the last pred_len rows.
        y = torch.from_numpy(self.data[y_start:y_end].copy())
        return x, y


def build_dataloaders(cfg, subsample: int | None = None) -> dict[str, DataLoader]:
    """Create train/val/test loaders from a run config."""
    common = dict(
        root=cfg.get_path("data.root"),
        file=cfg.get_path("data.file"),
        loader=cfg.get_path("data.loader"),
        seq_len=int(cfg.get_path("data.seq_len")),
        pred_len=int(cfg.get_path("data.pred_len")),
        label_len=int(cfg.get_path("data.label_len", 48)),
        scale=bool(cfg.get_path("data.scale", True)),
        subsample=subsample,
    )
    batch_size = int(cfg.get_path("train.batch_size"))
    num_workers = int(cfg.get_path("train.num_workers", 0))

    loaders: dict[str, DataLoader] = {}
    for split in SPLITS:
        dataset = ForecastWindowDataset(split=split, **common)
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            # Dropping the tail batch only during training keeps BatchNorm-free
            # models stable without discarding any test window.
            drop_last=(split == "train"),
            num_workers=num_workers,
        )
    return loaders


def load_train_series(cfg) -> np.ndarray:
    """Standardised training segment, used to initialise the LSD band centres."""
    dataset = ForecastWindowDataset(
        root=cfg.get_path("data.root"),
        file=cfg.get_path("data.file"),
        loader=cfg.get_path("data.loader"),
        split="train",
        seq_len=int(cfg.get_path("data.seq_len")),
        pred_len=int(cfg.get_path("data.pred_len")),
        scale=bool(cfg.get_path("data.scale", True)),
    )
    return dataset.data
