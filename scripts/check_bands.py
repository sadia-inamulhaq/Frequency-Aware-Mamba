"""Print the LSD band initialisation and the resulting pole angles.

A quick sanity check that each branch starts on a frequency the lookback can
actually resolve, and that no mode has collapsed onto the real axis.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import load_config  # noqa: E402
from src.data.dataset import load_train_series  # noqa: E402
from src.data.stats import band_centres_from_series  # noqa: E402
from src.models.registry import build_model  # noqa: E402


def main() -> int:
    datasets = sys.argv[1:] or ["etth1", "ettm1", "weather", "electricity"]
    for name in datasets:
        cfg = load_config(name, "famamba", pred_len=96, seed=2021)
        seq_len = int(cfg.get_path("data.seq_len"))
        n_bands = int(cfg.get_path("model.n_bands", 3))
        known = cfg.get_path("data.known_periods")

        series = load_train_series(cfg)
        centres = band_centres_from_series(series, n_bands, known, seq_len)

        print(f"\n=== {name} (L={seq_len}, n_bands={n_bands}, known={known}) ===")
        print(f"centres  {np.round(centres, 5)}")
        print(f"periods  {np.round(1.0 / centres, 1)}")

        model = build_model(cfg, init_centres=centres)
        report = model.band_report()
        print(f"report centres {np.round(report['centres'], 5)}")
        print(f"report periods {np.round(report['periods'], 1)}")
        for index, pole in enumerate(report["poles"]):
            angle = np.asarray(pole["angle"], dtype=np.float64)
            period = np.where(angle > 0, 2.0 * np.pi / np.maximum(angle, 1e-9), np.inf)
            tag = "real (trend)" if index == 0 else "complex"
            print(f"  band {index} {tag:<13s} angle={np.round(angle, 4)} "
                  f"period={np.round(period, 1)}")
            if index > 0 and np.any(angle <= 0.0):
                print(f"  !! band {index} has a mode clamped to zero frequency")
    return 0


if __name__ == "__main__":
    with torch.no_grad():
        raise SystemExit(main())
