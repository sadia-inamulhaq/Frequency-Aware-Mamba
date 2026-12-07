"""Significance testing across the dataset-horizon cells.

Forecasting papers routinely declare a win from a table of means with no test
attached, and a recent reproducibility study showed that the resulting rankings
move under small protocol changes. Two standard tests are used here instead.

The Wilcoxon signed-rank test compares our model against one baseline over the
paired cells. It is paired because every model sees the same splits, and it is
non-parametric because MSE across heterogeneous datasets is not normal and
spans more than an order of magnitude.

The Friedman test asks whether the models differ at all across cells; when it
rejects, Nemenyi's post-hoc gives a single critical difference in mean rank
that any two models must exceed to be called distinguishable. This is the
procedure Demsar recommends for comparing multiple methods over multiple
datasets, and the critical-difference diagram is its standard presentation.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from .aggregate import (MODEL_LABELS, MODEL_ORDER, ROOT, aggregate_seeds,
                        load_runs, main_runs, pivot_metric)

OUT_DIR = ROOT / "results" / "stats"

# Studentised range statistic q_alpha at alpha = 0.05, divided by sqrt(2), for
# k = 2..10 methods. These are the constants in Demsar's Table 5(a); the
# critical difference is q * sqrt(k (k+1) / (6 N)).
NEMENYI_Q05 = {
    2: 1.960, 3: 2.343, 4: 2.569, 5: 2.728, 6: 2.850,
    7: 2.949, 8: 3.031, 9: 3.102, 10: 3.164,
}


def paired_table(agg: pd.DataFrame, metric: str = "mse_mean") -> pd.DataFrame:
    """Cells x models, keeping only cells where every model has a result.

    Dropping incomplete cells is what makes the comparison paired. The number
    of cells that survive is reported alongside every test so the reader can
    see how much of the grid the conclusion rests on.
    """
    table = pivot_metric(agg, metric)
    return table.dropna(axis=0, how="any")


def wilcoxon_against_baselines(agg: pd.DataFrame, reference: str = "famamba",
                               metric: str = "mse_mean") -> pd.DataFrame:
    """One row per baseline: paired test of ``reference`` against it."""
    table = paired_table(agg, metric)
    rows = []
    if reference not in table.columns:
        return pd.DataFrame(rows)

    ours = table[reference].to_numpy()
    for model in table.columns:
        if model == reference:
            continue
        theirs = table[model].to_numpy()
        differences = theirs - ours  # positive means we are better
        wins = int((differences > 0).sum())

        if np.allclose(differences, 0):
            statistic, p_value = np.nan, 1.0
        else:
            # Exact when there are few cells, which is the usual case here.
            method = "exact" if len(differences) <= 25 else "approx"
            statistic, p_value = stats.wilcoxon(theirs, ours, method=method)

        # Matched-pairs rank-biserial correlation: an effect size that does not
        # assume normality, unlike Cohen's d on the raw differences.
        ranks = stats.rankdata(np.abs(differences))
        positive = ranks[differences > 0].sum()
        negative = ranks[differences < 0].sum()
        total = positive + negative
        effect = (positive - negative) / total if total else 0.0

        rows.append({
            "baseline": MODEL_LABELS.get(model, model),
            "cells": len(differences),
            "wins": wins,
            "losses": int((differences < 0).sum()),
            "mean_relative_gain": float(np.mean(differences / theirs)),
            "wilcoxon_W": float(statistic) if np.isfinite(statistic) else None,
            "p_value": float(p_value),
            "rank_biserial": float(effect),
            "significant_at_0.05": bool(p_value < 0.05),
        })
    return pd.DataFrame(rows)


def friedman_nemenyi(agg: pd.DataFrame, metric: str = "mse_mean") -> dict:
    """Friedman omnibus test plus the Nemenyi critical difference."""
    table = paired_table(agg, metric)
    k, n = table.shape[1], table.shape[0]
    if k < 3 or n < 3:
        return {"error": f"need at least 3 models and 3 cells, have {k} and {n}"}

    statistic, p_value = stats.friedmanchisquare(*[table[c].to_numpy() for c in table.columns])
    ranks = table.rank(axis=1, method="average")
    mean_ranks = ranks.mean(axis=0)

    q = NEMENYI_Q05.get(k)
    critical_difference = (
        float(q * np.sqrt(k * (k + 1) / (6.0 * n))) if q else None
    )
    return {
        "metric": metric,
        "n_cells": int(n),
        "n_models": int(k),
        "friedman_chi2": float(statistic),
        "friedman_p": float(p_value),
        "critical_difference": critical_difference,
        "mean_ranks": {
            MODEL_LABELS.get(m, m): float(r) for m, r in mean_ranks.items()
        },
        # Pairs separated by more than the critical difference are the only
        # ones the post-hoc licenses calling different.
        "distinguishable_pairs": [
            [MODEL_LABELS.get(a, a), MODEL_LABELS.get(b, b),
             float(abs(mean_ranks[a] - mean_ranks[b]))]
            for i, a in enumerate(table.columns)
            for b in list(table.columns)[i + 1:]
            if critical_difference
            and abs(mean_ranks[a] - mean_ranks[b]) > critical_difference
        ],
    }


def seed_variability(frame: pd.DataFrame) -> pd.DataFrame:
    """Spread across seeds, for the cells that were repeated."""
    repeated = frame.groupby(["dataset", "model", "pred_len"]).filter(
        lambda g: g["seed"].nunique() > 1
    )
    if repeated.empty:
        return pd.DataFrame(columns=["model", "cells", "mean_std", "max_std"])
    grouped = repeated.groupby(["dataset", "model", "pred_len"])["mse"].std()
    out = grouped.reset_index().groupby("model")["mse"].agg(["count", "mean", "max"])
    return out.rename(columns={"count": "cells", "mean": "mean_std", "max": "max_std"}
                      ).reset_index()


def run(metric: str = "mse_mean") -> dict:
    frame = load_runs()
    if frame.empty:
        return {"error": "no runs found"}
    agg = aggregate_seeds(main_runs(frame))

    payload = {
        "wilcoxon": wilcoxon_against_baselines(agg, metric=metric).to_dict("records"),
        "friedman_nemenyi": friedman_nemenyi(agg, metric=metric),
        "seed_variability": seed_variability(main_runs(frame)).to_dict("records"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "significance.json").write_text(json.dumps(payload, indent=2))
    return payload


def main() -> None:
    payload = run()
    if "error" in payload:
        print(payload["error"])
        return

    print("Wilcoxon signed-rank, FAMamba against each baseline (MSE):")
    for row in payload["wilcoxon"]:
        mark = "*" if row["significant_at_0.05"] else " "
        print(f"  {row['baseline']:<22s} {row['wins']:>2d}/{row['cells']:<2d} wins  "
              f"gain {row['mean_relative_gain']:+.2%}  p={row['p_value']:.4f}{mark}")

    friedman = payload["friedman_nemenyi"]
    if "error" in friedman:
        print(f"\nFriedman: {friedman['error']}")
    else:
        print(f"\nFriedman chi2={friedman['friedman_chi2']:.2f} "
              f"p={friedman['friedman_p']:.2e} over {friedman['n_cells']} cells; "
              f"critical difference {friedman['critical_difference']:.3f}")
        for model, rank in sorted(friedman["mean_ranks"].items(), key=lambda kv: kv[1]):
            print(f"  {model:<22s} mean rank {rank:.2f}")
    print(f"\nwrote {OUT_DIR / 'significance.json'}")


if __name__ == "__main__":
    main()
