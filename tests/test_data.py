"""Split boundaries and leakage protection.

These are the checks that catch the two mistakes that silently inflate LTSF
results: fitting the scaler on the whole series, and letting validation or test
windows start without a full lookback.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from src.data.dataset import ForecastWindowDataset, _split_borders
from src.data.stats import band_centres_from_series, dominant_periods

DATA_ROOT = "./dataset"

# The datasets are downloaded on demand rather than committed, so the tests
# that read them are skipped until `python -m src.data.download --all` has
# run. Reporting them as failures on a fresh clone would hide the tests that
# genuinely broke among seven that merely have nothing to read.
needs_datasets = pytest.mark.skipif(
    not Path(DATA_ROOT).is_dir(),
    reason="run `python -m src.data.download --all` first",
)


def test_ett_hour_borders_are_the_published_12_4_4_months():
    starts, ends = _split_borders("ett_hour", n_rows=17420, seq_len=96)
    month = 30 * 24
    assert ends == [12 * month, 16 * month, 20 * month]
    # Validation and test begin one full lookback early so their first target is
    # predictable; training starts at the very first sample.
    assert starts == [0, 12 * month - 96, 16 * month - 96]


def test_custom_borders_are_7_1_2():
    n_rows = 10000
    starts, ends = _split_borders("custom", n_rows=n_rows, seq_len=96)
    assert ends == [7000, 8000, 10000]
    assert starts == [0, 7000 - 96, 8000 - 96]
    # The three segments must tile the series with no gap and no overlap beyond
    # the deliberate lookback warm-up.
    assert ends[2] == n_rows


def test_borders_reject_a_series_that_is_too_short():
    with pytest.raises(ValueError, match="expects at least"):
        _split_borders("ett_hour", n_rows=1000, seq_len=96)


@pytest.mark.parametrize(
    "file,loader,n_vars",
    [
        ("ETT-small/ETTh1.csv", "ett_hour", 7),
        ("ETT-small/ETTm1.csv", "ett_minute", 7),
        ("weather/weather.csv", "custom", 21),
        ("electricity/electricity.csv", "custom", 321),
    ],
)
@needs_datasets
def test_real_datasets_load_with_expected_shapes(file, loader, n_vars):
    pytest.importorskip("pandas")
    train = ForecastWindowDataset(DATA_ROOT, file, loader, "train", 96, 96)
    assert train.n_vars == n_vars

    x, y = train[0]
    assert x.shape == (96, n_vars)
    assert y.shape == (48 + 96, n_vars)  # label_len warm-up + horizon


@needs_datasets
def test_scaler_is_fitted_on_train_only():
    import pandas as pd

    train = ForecastWindowDataset(DATA_ROOT, "ETT-small/ETTh1.csv", "ett_hour", "train", 96, 96)
    test = ForecastWindowDataset(DATA_ROOT, "ETT-small/ETTh1.csv", "ett_hour", "test", 96, 96)

    # Every split must carry the identical transform.
    np.testing.assert_allclose(train.mean, test.mean)
    np.testing.assert_allclose(train.std, test.std)

    # And that transform must be exactly the statistics of the training segment,
    # recomputed here straight from the CSV rather than from the loader.
    raw = pd.read_csv(f"{DATA_ROOT}/ETT-small/ETTh1.csv")
    values = raw[raw.columns[1:]].to_numpy(dtype=np.float32)
    train_segment = values[: 12 * 30 * 24]

    np.testing.assert_allclose(train.mean[0], train_segment.mean(axis=0), rtol=1e-5)
    np.testing.assert_allclose(train.std[0], train_segment.std(axis=0), rtol=1e-5)

    # Full-series statistics differ, so fitting on everything would be detectable.
    assert not np.allclose(train.mean[0], values.mean(axis=0), rtol=1e-3)


@needs_datasets
def test_splits_do_not_share_targets():
    common = dict(root=DATA_ROOT, file="ETT-small/ETTh1.csv", loader="ett_hour", seq_len=96, pred_len=96)
    train = ForecastWindowDataset(split="train", **common)
    val = ForecastWindowDataset(split="val", **common)

    # The validation segment overlaps training by exactly one lookback, which is
    # warm-up context only: its first *target* lies past the training boundary.
    overlap = len(train.data) - (12 * 30 * 24 - 96)
    assert overlap == 96
    assert np.allclose(val.data[:96], train.data[-96:])


@needs_datasets
def test_window_count_matches_the_sliding_window_formula():
    ds = ForecastWindowDataset(DATA_ROOT, "ETT-small/ETTh1.csv", "ett_hour", "test", 96, 720)
    assert len(ds) == len(ds.data) - 96 - 720 + 1


def test_dominant_period_recovered_from_a_synthetic_cycle():
    t = np.arange(4096, dtype=np.float32)
    series = np.sin(2 * np.pi * t / 24.0)[:, None] + 0.01 * np.random.default_rng(0).standard_normal((4096, 1))
    assert abs(dominant_periods(series, n_peaks=1)[0] - 24.0) < 1.5


def test_band_centres_are_sorted_distinct_and_in_range():
    series = np.random.default_rng(1).standard_normal((2048, 3)).astype(np.float32)
    centres = band_centres_from_series(series, n_bands=4, known_periods=[24, 168], seq_len=96)

    assert centres.shape == (4,)
    assert np.all(np.diff(centres) > 0)
    assert np.all((centres > 0) & (centres <= 0.5))
    # A 24-sample cycle is resolvable within a 96-step lookback, so it is kept;
    # a 168-sample cycle is not, so it must be dropped rather than aliased.
    assert np.any(np.abs(centres - 1 / 24) < 1e-4)
    assert not np.any(np.abs(centres - 1 / 168) < 1e-4)
