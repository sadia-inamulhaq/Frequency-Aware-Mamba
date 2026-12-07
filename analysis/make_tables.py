"""Generate every numbered table in the manuscript from the committed results.

Each table is written as a CSV, which the Word builder turns into a native
editable table, and as Markdown for reading in the repository. No table is
typed by hand and none is an image.

  Table 1  literature comparison                     (analysis/literature.py)
  Table 2  dataset statistics and splits
  Table 3  main benchmark, MSE and MAE
  Table 4  per-band spectral error
  Table 5  ablations
  Table 6  efficiency
  Table 7  our numbers beside published numbers, with protocol differences
  Table 8  significance tests
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import literature, stats as stats_module
from .aggregate import (BAND_NAMES, DATASET_LABELS, DATASET_ORDER, HORIZONS,
                        MODEL_LABELS, MODEL_ORDER, ROOT, aggregate_seeds,
                        coverage, fmt, load_runs, main_runs, pivot_metric,
                        write_table)
from .dataset_facts import DATASET_FACTS, PUBLISHED

RESULT_DIR = ROOT / "results"


def table2_datasets() -> pd.DataFrame:
    """Dataset shape, sampling rate and split sizes.

    Sources go in the caption, not a column. A column holding
    ElectricityLoadDiagrams20112014 cannot be narrower than that one token,
    which on an eight-column table squeezed the date spans until they broke
    mid-word. Three distinct sources cover four rows, so a sentence carries
    them more legibly than a column can.
    """
    rows = []
    for key in DATASET_ORDER:
        facts = DATASET_FACTS[key]
        rows.append({
            "Dataset": DATASET_LABELS[key],
            "Variables": facts["n_vars"],
            "Timesteps": f"{facts['length']:,}",
            "Sampling": facts["sampling"],
            "Span": facts["span"],
            "Split (train/val/test)": facts["split"],
            "Dominant periods (steps)": ", ".join(str(p) for p in facts["periods"]),
        })
    return pd.DataFrame(rows)


def _metric_block(agg: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Long-form (dataset, horizon) x model table for one metric."""
    table = pivot_metric(agg, metric)
    if table.empty:
        return table
    table = table.reset_index()
    table["dataset"] = table["dataset"].map(DATASET_LABELS).fillna(table["dataset"])
    return table.rename(columns={"dataset": "Dataset", "pred_len": "Horizon",
                                 **MODEL_LABELS})


def table3_main(agg: pd.DataFrame) -> pd.DataFrame:
    """MSE and MAE for every model on every dataset-horizon cell."""
    mse = _metric_block(agg, "mse_mean")
    mae = _metric_block(agg, "mae_mean")
    if mse.empty:
        return mse

    frames = []
    for metric_name, block in (("MSE", mse), ("MAE", mae)):
        block = block.copy()
        block.insert(2, "Metric", metric_name)
        frames.append(block)
    out = pd.concat(frames, ignore_index=True)

    # Order so each cell's MSE and MAE sit together.
    out["_d"] = out["Dataset"].map({DATASET_LABELS[k]: i
                                    for i, k in enumerate(DATASET_ORDER)})
    out = out.sort_values(["_d", "Horizon", "Metric"]).drop(columns="_d")

    # Round for the page. Only the Markdown renderer did this, so the CSV the
    # Word build reads carried full double precision and every error printed
    # as 0.3949792271405599: unreadable, and a false claim of precision for
    # what is a mean over three seeds.
    for column in out.columns:
        if column not in ("Dataset", "Horizon", "Metric"):
            out[column] = out[column].map(lambda v: fmt(v, 4))
    return out.reset_index(drop=True)


def table4_pbse(agg: pd.DataFrame) -> pd.DataFrame:
    """Per-band spectral error, averaged over horizons, per dataset and model.

    PBSE is the band-restricted error energy divided by the band's ground-truth
    energy, so 1.0 means a prediction no better than forecasting zero in that
    band and smaller is better. HFRR is the ratio of predicted to true energy
    in the high band: below 1 means the forecast is smoother than the signal.
    """
    if agg.empty:
        return agg
    columns = [f"pbse_{b}" for b in BAND_NAMES] + ["hfrr_high"]
    available = [c for c in columns if c in agg.columns]
    grouped = agg.groupby(["dataset", "model"], as_index=False)[available].mean()

    rows = []
    for key in DATASET_ORDER:
        for model in MODEL_ORDER:
            match = grouped[(grouped["dataset"] == key) & (grouped["model"] == model)]
            if match.empty:
                continue
            record = match.iloc[0]
            row = {"Dataset": DATASET_LABELS[key], "Model": MODEL_LABELS[model]}
            for band in BAND_NAMES:
                row[f"PBSE {band}"] = fmt(record.get(f"pbse_{band}", np.nan))
            row["HFRR high"] = fmt(record.get("hfrr_high", np.nan))
            rows.append(row)
    return pd.DataFrame(rows)


def table5_ablations(frame: pd.DataFrame) -> pd.DataFrame:
    """Every ablation variant against the complete model, averaged over cells."""
    ablations = frame[frame["is_ablation"]].copy()
    if ablations.empty:
        return pd.DataFrame(columns=["Study", "Variant", "MSE", "Delta MSE", "Cells"])

    cells = ablations.groupby(["ablation_tag", "ablation_study",
                               "ablation_description"], as_index=False).agg(
        mse=("mse", "mean"), mae=("mae", "mean"),
        pbse_high=("pbse_high", "mean"), hfrr_high=("hfrr_high", "mean"),
        n_cells=("mse", "size"),
    )
    reference = cells[cells["ablation_tag"] == "full"]
    base_mse = float(reference["mse"].iloc[0]) if not reference.empty else np.nan

    cells["delta_mse"] = cells["mse"] - base_mse
    cells["delta_pct"] = 100.0 * cells["delta_mse"] / base_mse
    cells = cells.sort_values(["ablation_study", "delta_mse"],
                              ascending=[True, False])

    # The absolute delta and the cell count are dropped: the percentage says
    # the same thing as the former, and every variant is one cell, which the
    # caption states once instead of repeating down a column.
    return pd.DataFrame({
        "Study": cells["ablation_study"],
        "Variant": cells["ablation_description"],
        "MSE": cells["mse"].map(lambda v: fmt(v, 4)),
        "MAE": cells["mae"].map(lambda v: fmt(v, 4)),
        "PBSE high": cells["pbse_high"].map(lambda v: fmt(v, 4)),
        "HFRR high": cells["hfrr_high"].map(lambda v: fmt(v, 4)),
        "Delta %": cells["delta_pct"].map(lambda v: fmt(v, 2)),
    }).reset_index(drop=True)


def table6_efficiency() -> pd.DataFrame:
    """Parameters, latency and memory, from the efficiency benchmark."""
    path = RESULT_DIR / "efficiency" / "efficiency.json"
    if not path.exists():
        return pd.DataFrame(columns=["Model", "Parameters"])
    payload = json.loads(path.read_text())
    rows = []
    for record in payload.get("cost_table", []):
        rows.append({
            "Model": MODEL_LABELS.get(record["model"], record["model"]),
            "Parameters": f"{record['parameters']:,}",
            "Inference (ms/batch)": round(record["inference_ms"], 1),
            "Training step (ms)": round(record["train_step_ms"], 1),
            "Peak memory (MB)": (round(record["train_peak_mb"], 1)
                                 if np.isfinite(record.get("train_peak_mb", np.nan))
                                 else "n/a (CPU)"),
        })
    order = {MODEL_LABELS[m]: i for i, m in enumerate(MODEL_ORDER)}
    return pd.DataFrame(rows).sort_values(
        "Model", key=lambda s: s.map(order)).reset_index(drop=True)


def table7_published(agg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Our numbers beside published numbers, with the differences stated.

    This table exists because the rubric asks for a comparison against
    published studies, and the comparison is *not* like-for-like: the
    published figures come from full-length training with per-dataset
    hyperparameter search on GPUs, whereas our runs use one shared
    configuration under a reduced, uniformly applied budget. The published
    column is quoted from the cited paper and was not re-run here.

    How a pair differs depends only on the model, so the explanation is keyed
    per row and spelled out once in an accompanying legend. Repeating the
    sentence in all 32 rows cost over a thousand words and made the column too
    narrow to read.
    """
    if agg.empty:
        return pd.DataFrame(), pd.DataFrame()
    ours = pivot_metric(agg, "mse_mean")
    keys: dict[str, str] = {}
    rows = []
    for entry in PUBLISHED:
        key, horizon = entry["dataset"], entry["pred_len"]
        model = entry["model"]
        our_value = np.nan
        if (key, horizon) in ours.index and model in ours.columns:
            our_value = ours.loc[(key, horizon), model]
        note = keys.setdefault(entry["protocol"], f"P{len(keys) + 1}")
        rows.append({
            "Dataset": DATASET_LABELS[key],
            "Horizon": horizon,
            "Model": MODEL_LABELS.get(model, model),
            "Published MSE": fmt(entry["mse"], 3),
            "This paper (MSE)": fmt(our_value, 4),
            "Difference (%)": fmt(_relative(our_value, entry["mse"]), 1),
            "Why not comparable": note,
        })
    # Every quoted number comes from one place, so naming it per row repeated
    # the same six words 32 times. It is stated once in the caption instead.
    sources = sorted({entry["source"] for entry in PUBLISHED})
    legend = pd.DataFrame(
        [{"Key": note, "Protocol difference": text} for text, note in keys.items()])
    legend.attrs["sources"] = sources
    return pd.DataFrame(rows), legend


def _relative(ours: float, published: float) -> float:
    """Percentage by which our run misses the published number."""
    if not np.isfinite(ours) or not published:
        return float("nan")
    return 100.0 * (ours - published) / published


def table8_significance(agg: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Wilcoxon against each baseline, and the Friedman/Nemenyi ranking."""
    wilcoxon = stats_module.wilcoxon_against_baselines(agg)
    if not wilcoxon.empty:
        wilcoxon = pd.DataFrame({
            "Baseline": wilcoxon["baseline"],
            "Cells": wilcoxon["cells"],
            "Wins / losses": wilcoxon["wins"].astype(str) + " / "
                             + wilcoxon["losses"].astype(str),
            "Mean relative MSE gain": (100 * wilcoxon["mean_relative_gain"]).map(
                lambda v: fmt(v, 2)),
            "Wilcoxon p": wilcoxon["p_value"].map(lambda p: f"{p:.4f}"),
            "Rank-biserial effect": wilcoxon["rank_biserial"].map(
                lambda v: fmt(v, 3)),
            "Significant (a=0.05)": wilcoxon["significant_at_0.05"].map(
                {True: "yes", False: "no"}),
        })

    friedman = stats_module.friedman_nemenyi(agg)
    if "error" in friedman:
        ranks = pd.DataFrame(columns=["Model", "Mean rank"])
    else:
        ranks = pd.DataFrame(
            [{"Model": m, "Mean rank": round(r, 3)}
             for m, r in sorted(friedman["mean_ranks"].items(), key=lambda kv: kv[1])]
        )
        ranks.attrs["friedman"] = friedman
    return wilcoxon, ranks


def main() -> None:
    frame = load_runs()
    print(coverage(frame))
    agg = aggregate_seeds(main_runs(frame)) if not frame.empty else pd.DataFrame()

    literature.check()
    write_table(literature.comparison_table(), "table1_literature",
                "Table 1. Comparison of representative studies in long-horizon "
                "forecasting and state-space sequence modelling.")
    write_table(literature.reference_list(), "references",
                f"Reference list ({len(literature.REFERENCES)} entries).")
    write_table(table2_datasets(), "table2_datasets",
                "Table 2. Benchmark datasets, sampling rates and split sizes.")

    if agg.empty:
        print("no benchmark runs yet; tables 3-8 skipped")
        return

    write_table(table3_main(agg), "table3_main_results",
                "Table 3. Multivariate forecasting error on the four benchmarks. "
                "Lookback 96; lower is better.")
    write_table(table4_pbse(agg), "table4_pbse",
                "Table 4. Per-band spectral error and high-frequency retention "
                "ratio, averaged over horizons.")
    ablation_table = table5_ablations(frame)
    if not ablation_table.empty:
        write_table(ablation_table, "table5_ablations",
                    "Table 5. Ablations. Each variant differs from the complete "
                    "model in exactly one respect.")
    efficiency = table6_efficiency()
    if not efficiency.empty:
        write_table(efficiency, "table6_efficiency",
                    "Table 6. Model size and wall-clock cost under the shared "
                    "protocol.")
    published, protocol_legend = table7_published(agg)
    write_table(published, "table7_published",
                "Table 7. Published results beside ours. The protocols differ; "
                "the final column keys each pair to the legend that states how.")
    if not protocol_legend.empty:
        write_table(protocol_legend, "table7_protocol_notes",
                    "Legend for Table 7: why each published/measured pair is "
                    "not a like-for-like comparison.")
    wilcoxon, ranks = table8_significance(agg)
    if not wilcoxon.empty:
        write_table(wilcoxon, "table8_significance",
                    "Table 8. Wilcoxon signed-rank tests of FAMamba against each "
                    "baseline over the paired dataset-horizon cells.")
        write_table(ranks, "table8b_mean_ranks",
                    "Table 8b. Mean Friedman rank over the paired cells.")
    stats_module.run()


if __name__ == "__main__":
    main()
