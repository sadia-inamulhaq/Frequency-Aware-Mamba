"""Shared loading and aggregation of run records.

Every table and every figure in the paper is built from the JSON files written
by ``src.train.train_one_run``. Nothing here re-runs a model or invents a
number: if a cell is missing from the results directory it stays missing, and
the table renderers print a dash rather than an estimate.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "results" / "runs"
TABLE_DIR = ROOT / "tables"
FIG_DIR = ROOT / "figures"

# Presentation order and display names. Ordering is fixed here so that every
# table and figure in the paper lists models in the same sequence.
MODEL_ORDER = ["dlinear", "autoformer", "patchtst", "itransformer",
               "vanilla_mamba", "famamba"]
MODEL_LABELS = {
    "dlinear": "DLinear",
    "autoformer": "Autoformer",
    "patchtst": "PatchTST",
    "itransformer": "iTransformer",
    "vanilla_mamba": "Mamba (real poles)",
    "famamba": "FAMamba (ours)",
}
DATASET_ORDER = ["etth1", "ettm1", "weather", "electricity"]
DATASET_LABELS = {
    "etth1": "ETTh1", "ettm1": "ETTm1",
    "weather": "Weather", "electricity": "Electricity",
}
HORIZONS = [96, 192, 336, 720]
BAND_NAMES = ["trend", "low", "mid", "high"]

#: Baselines kept out of the headline table, with the reason the paper gives.
#: Empty once the whole grid was rerun on one GPU: the only reason anything was
#: ever excluded was CPU cost. Named rather than inferred from how much of the
#: grid a model covers, because a coverage rule cannot tell a baseline we chose
#: not to run from one whose runs are still in flight.
EXCLUDED_FROM_MAIN: dict[str, str] = {}


def load_runs(runs_dir: Path = RUNS_DIR) -> pd.DataFrame:
    """Flatten every run record into one row per run."""
    rows = []
    for path in sorted(Path(runs_dir).glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            record = json.load(handle)
        test = record.get("test", {})
        row = {
            "name": record.get("name"),
            "dataset": str(record.get("dataset", "")).lower(),
            "model": record.get("model"),
            "pred_len": record.get("pred_len"),
            "seq_len": record.get("seq_len"),
            "seed": record.get("seed"),
            "tag": record.get("tag", ""),
            "mse": test.get("mse"),
            "mae": test.get("mae"),
            "val_mse": record.get("val", {}).get("mse"),
            "parameters": record.get("n_parameters"),
            "epochs_run": record.get("epochs_run"),
            "best_epoch": record.get("best_epoch"),
            "max_batches": record.get("max_batches"),
            "batches_per_epoch": record.get("batches_per_epoch"),
            "seconds_per_epoch": record.get("seconds_per_epoch"),
            "train_seconds": record.get("train_seconds"),
            "device": record.get("device"),
        }
        for band in BAND_NAMES:
            row[f"pbse_{band}"] = test.get(f"pbse_{band}")
            row[f"hfrr_{band}"] = test.get(f"hfrr_{band}")
        ablation = record.get("ablation") or {}
        row["ablation_tag"] = ablation.get("tag")
        row["ablation_study"] = ablation.get("study")
        row["ablation_description"] = ablation.get("description")
        rows.append(row)

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame
    frame["is_ablation"] = frame["ablation_tag"].notna()
    return frame


def main_runs(frame: pd.DataFrame, require_full_coverage: bool = True) -> pd.DataFrame:
    """Only the benchmark runs, excluding ablation variants.

    The headline table is read column-wise and the rank statistics need
    complete blocks, so the models it compares are the ones listed in
    :data:`MODEL_ORDER` minus :data:`EXCLUDED_FROM_MAIN`. Whether a run
    finished has no bearing on whether its model belongs in the table; a
    column that is still filling in is reported as incomplete, not dropped.
    """
    if frame.empty:
        return frame
    runs = frame[~frame["is_ablation"]].copy()
    if not require_full_coverage or runs.empty:
        return runs

    dropped = sorted(set(runs["model"]) & set(EXCLUDED_FROM_MAIN))
    if dropped:
        why = "; ".join(f"{m} ({EXCLUDED_FROM_MAIN[m]})" for m in dropped)
        print(f"  reported from published numbers rather than rerun: {why}")
        runs = runs[~runs["model"].isin(dropped)].copy()

    target = len(DATASET_ORDER) * len(HORIZONS)
    cells = runs.groupby("model")[["dataset", "pred_len"]].apply(
        lambda block: len(block.drop_duplicates()))
    short = sorted(cells[cells < target].index)
    if short:
        covered = ", ".join(f"{m} ({cells[m]}/{target})" for m in short)
        print(f"  WARNING: main table is still incomplete: {covered}")
    return runs


def aggregate_seeds(frame: pd.DataFrame, metrics=("mse", "mae")) -> pd.DataFrame:
    """Mean and standard deviation over seeds for each (dataset, model, horizon)."""
    if frame.empty:
        return frame
    group = frame.groupby(["dataset", "model", "pred_len"], as_index=False)
    out = group.agg(
        **{f"{m}_{s}": (m, s) for m in metrics for s in ("mean", "std")},
        n_seeds=("seed", "nunique"),
        parameters=("parameters", "first"),
        **{f"pbse_{b}": (f"pbse_{b}", "mean") for b in BAND_NAMES},
        **{f"hfrr_{b}": (f"hfrr_{b}", "mean") for b in BAND_NAMES},
    )
    # A single seed gives a NaN standard deviation; zero would misrepresent it
    # as a measured spread of nothing, so it is left as missing.
    return out


def pivot_metric(agg: pd.DataFrame, metric: str = "mse_mean") -> pd.DataFrame:
    """(dataset, horizon) rows against model columns, in the paper's order."""
    if agg.empty:
        return agg
    table = agg.pivot_table(index=["dataset", "pred_len"], columns="model", values=metric)
    cols = [m for m in MODEL_ORDER if m in table.columns]
    table = table.reindex(columns=cols)
    order = [(d, h) for d in DATASET_ORDER for h in HORIZONS]
    return table.reindex([k for k in order if k in table.index])


def coverage(frame: pd.DataFrame) -> str:
    """One-line description of how complete the results directory is."""
    if frame.empty:
        return "no runs found"
    main = main_runs(frame)
    cells = main.groupby(["dataset", "model", "pred_len"]).ngroups
    compared = [m for m in MODEL_ORDER if m not in EXCLUDED_FROM_MAIN]
    expected = len(DATASET_ORDER) * len(compared) * len(HORIZONS)
    ablations = int(frame["is_ablation"].sum())
    return (f"{len(main)} benchmark runs covering {cells}/{expected} cells, "
            f"{ablations} ablation runs")


def rank_models(agg: pd.DataFrame, metric: str = "mse_mean") -> pd.DataFrame:
    """Average rank of each model across the dataset-horizon cells.

    Ranks are computed per cell and then averaged, which is the input the
    Friedman test and the critical-difference diagram both need.
    """
    table = pivot_metric(agg, metric).dropna(axis=0, how="any")
    if table.empty:
        return pd.DataFrame(columns=["model", "mean_rank", "n_cells"])
    ranks = table.rank(axis=1, method="average")
    out = pd.DataFrame({
        "model": ranks.columns,
        "mean_rank": ranks.mean(axis=0).values,
        "n_cells": len(ranks),
    })
    return out.sort_values("mean_rank").reset_index(drop=True)


def improvement_over(agg: pd.DataFrame, baseline: str, metric: str = "mse_mean") -> dict:
    """Relative reduction in ``metric`` of FAMamba against one baseline."""
    table = pivot_metric(agg, metric)
    if table.empty or "famamba" not in table.columns or baseline not in table.columns:
        return {}
    pair = table[["famamba", baseline]].dropna()
    if pair.empty:
        return {}
    gain = (pair[baseline] - pair["famamba"]) / pair[baseline]
    return {
        "baseline": baseline,
        "cells": int(len(pair)),
        "mean_relative_gain": float(gain.mean()),
        "median_relative_gain": float(np.median(gain)),
        "cells_won": int((gain > 0).sum()),
    }


def fmt(value, places: int = 3, dash: str = "--") -> str:
    """Render a number for a table cell, or a dash when it is missing."""
    if value is None or (isinstance(value, float) and not np.isfinite(value)):
        return dash
    return f"{value:.{places}f}"


def to_markdown(frame: pd.DataFrame, index: bool = False, places: int = 3) -> str:
    """Render a frame as a Markdown table.

    Written out rather than delegated to ``DataFrame.to_markdown`` so the
    package does not pull in ``tabulate``; the repository's selling point is
    that it installs from a stock scientific Python stack.
    """
    work = frame.reset_index() if index else frame
    header = [str(c) for c in work.columns]

    def cell(value) -> str:
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "--"
        if isinstance(value, (float, np.floating)):
            return f"{value:.{places}f}"
        # Pipes would otherwise split a cell into two.
        return str(value).replace("|", r"\|")

    lines = ["| " + " | ".join(header) + " |",
             "| " + " | ".join("---" for _ in header) + " |"]
    for row in work.itertuples(index=False):
        lines.append("| " + " | ".join(cell(v) for v in row) + " |")
    return "\n".join(lines)


def write_table(frame: pd.DataFrame, stem: str, caption: str,
                table_dir: Path = TABLE_DIR, index: bool = False) -> None:
    """Persist one table as CSV and as Markdown.

    CSV is what the Word builder reads, so every table in the manuscript is a
    real editable table rather than a picture of one.
    """
    table_dir.mkdir(parents=True, exist_ok=True)
    frame.to_csv(table_dir / f"{stem}.csv", index=index)
    body = to_markdown(frame, index=index)
    (table_dir / f"{stem}.md").write_text(f"**{caption}**\n\n{body}\n", encoding="utf-8")
    print(f"  wrote {stem}.csv / .md  ({len(frame)} rows)")
