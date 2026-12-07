"""Dataset provenance and published reference numbers.

Two kinds of fact live here, and they are kept apart deliberately.

``DATASET_FACTS`` describes the benchmarks themselves. The shapes are checked
against the CSVs on disk by :func:`verify`, so the table in the paper cannot
drift away from the files the experiments actually read.

``PUBLISHED`` holds numbers quoted from other papers. Nothing in it was
produced by this repository, and no entry is ever averaged or combined with
our own measurements. Each entry carries the protocol differences that make it
not directly comparable, which is what Table 7 prints alongside it.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATASET_FACTS: dict[str, dict] = {
    "etth1": {
        "file": "ETT-small/ETTh1.csv",
        "n_vars": 7,
        "length": 17420,
        "sampling": "1 hour",
        "span": "Jul 2016 - Jun 2018",
        "split": "12 / 4 / 4 months (8,640 / 2,880 / 2,880)",
        "periods": [24, 168],
        "source_short": "Informer (Zhou et al., 2021)",
        "url": "https://github.com/zhouhaoyi/ETDataset",
        "licence": "CC BY-NC-SA 4.0",
    },
    "ettm1": {
        "file": "ETT-small/ETTm1.csv",
        "n_vars": 7,
        "length": 69680,
        "sampling": "15 minutes",
        "span": "Jul 2016 - Jun 2018",
        "split": "12 / 4 / 4 months (34,560 / 11,520 / 11,520)",
        "periods": [96, 672],
        "source_short": "Informer (Zhou et al., 2021)",
        "url": "https://github.com/zhouhaoyi/ETDataset",
        "licence": "CC BY-NC-SA 4.0",
    },
    "weather": {
        "file": "weather/weather.csv",
        "n_vars": 21,
        "length": 52696,
        "sampling": "10 minutes",
        "span": "Jan 2020 - Jan 2021",
        "split": "70 / 10 / 20 per cent",
        "periods": [144, 1008],
        "source_short": "Max Planck Institute for Biogeochemistry",
        "url": "https://www.bgc-jena.mpg.de/wetter/",
        "licence": "Public, free for research use",
    },
    "electricity": {
        "file": "electricity/electricity.csv",
        "n_vars": 321,
        "length": 26304,
        "sampling": "1 hour",
        "span": "Jul 2016 - Jul 2019",
        "split": "70 / 10 / 20 per cent",
        "periods": [24, 168],
        "source_short": "UCI ElectricityLoadDiagrams20112014",
        "url": "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
        "licence": "CC BY 4.0",
    },
}

# Quoted from Table 10 of Liu et al. (2024), 'iTransformer: inverted
# transformers are effective for time series forecasting', ICLR. That table is
# used because it reports every baseline we run under one consistent lookback
# of 96, so the published column is internally consistent even though it
# differs from our protocol.
_ITRANSFORMER_TABLE10 = {
    # dataset -> horizon -> model -> MSE
    "etth1": {
        96:  {"itransformer": 0.386, "patchtst": 0.414, "dlinear": 0.386, "autoformer": 0.449},
        192: {"itransformer": 0.441, "patchtst": 0.460, "dlinear": 0.437, "autoformer": 0.500},
        336: {"itransformer": 0.487, "patchtst": 0.501, "dlinear": 0.481, "autoformer": 0.521},
        720: {"itransformer": 0.503, "patchtst": 0.500, "dlinear": 0.519, "autoformer": 0.514},
    },
    "ettm1": {
        96:  {"itransformer": 0.334, "patchtst": 0.329, "dlinear": 0.345, "autoformer": 0.505},
        192: {"itransformer": 0.377, "patchtst": 0.367, "dlinear": 0.380, "autoformer": 0.553},
        336: {"itransformer": 0.426, "patchtst": 0.399, "dlinear": 0.413, "autoformer": 0.621},
        720: {"itransformer": 0.491, "patchtst": 0.454, "dlinear": 0.474, "autoformer": 0.671},
    },
    "weather": {
        96:  {"itransformer": 0.174, "patchtst": 0.177, "dlinear": 0.196, "autoformer": 0.266},
        192: {"itransformer": 0.221, "patchtst": 0.225, "dlinear": 0.237, "autoformer": 0.307},
        336: {"itransformer": 0.278, "patchtst": 0.278, "dlinear": 0.283, "autoformer": 0.359},
        720: {"itransformer": 0.358, "patchtst": 0.354, "dlinear": 0.345, "autoformer": 0.419},
    },
    "electricity": {
        96:  {"itransformer": 0.148, "patchtst": 0.181, "dlinear": 0.197, "autoformer": 0.201},
        192: {"itransformer": 0.162, "patchtst": 0.188, "dlinear": 0.196, "autoformer": 0.222},
        336: {"itransformer": 0.178, "patchtst": 0.204, "dlinear": 0.209, "autoformer": 0.231},
        720: {"itransformer": 0.225, "patchtst": 0.246, "dlinear": 0.245, "autoformer": 0.254},
    },
}

# Why the published column and our column are not directly comparable. The
# wording is per-model because the reasons differ in kind.
_PROTOCOL_NOTES = {
    "itransformer": ("Published: the authors' own implementation, per-dataset "
                     "hyperparameters, full-length epochs. Ours: one shared "
                     "configuration under the reduced budget of Section 3.8."),
    "patchtst": ("Published: a 3-layer channel-independent PatchTST with "
                 "per-dataset patch length, trained to convergence. Ours: a "
                 "reimplementation with shared hyperparameters and the budget."),
    "dlinear": ("Published: moving-average kernel tuned per dataset, trained to "
                "convergence. Ours: shared kernel and budget. The closest to "
                "comparable, because DLinear converges in few steps."),
    "autoformer": ("Published: the authors' encoder-decoder with label tokens, "
                   "full-length training. Ours: a reimplementation under the "
                   "shared budget."),
}

PUBLISHED: list[dict] = [
    {
        "dataset": dataset,
        "pred_len": horizon,
        "model": model,
        "mse": mse,
        "source": "Liu et al. (2024), Table 10",
        "protocol": _PROTOCOL_NOTES[model],
    }
    # Two horizons keep the table readable while still spanning the range.
    for dataset in ["etth1", "ettm1", "weather", "electricity"]
    for horizon in [96, 720]
    for model, mse in _ITRANSFORMER_TABLE10[dataset][horizon].items()
]


def verify(root: Path = ROOT / "dataset") -> list[str]:
    """Check the stated shapes against the CSVs, returning any mismatches."""
    import pandas as pd

    problems = []
    for key, facts in DATASET_FACTS.items():
        path = root / facts["file"]
        if not path.exists():
            problems.append(f"{key}: {path} is missing")
            continue
        frame = pd.read_csv(path)
        # The first column is the timestamp, so the variable count is one fewer.
        n_vars, length = frame.shape[1] - 1, len(frame)
        if n_vars != facts["n_vars"]:
            problems.append(f"{key}: {n_vars} variables on disk, {facts['n_vars']} stated")
        if length != facts["length"]:
            problems.append(f"{key}: {length} rows on disk, {facts['length']} stated")
    return problems


if __name__ == "__main__":
    issues = verify()
    if issues:
        for issue in issues:
            print("MISMATCH:", issue)
        raise SystemExit(1)
    print(f"dataset facts verified against disk for {len(DATASET_FACTS)} datasets")
    print(f"{len(PUBLISHED)} published reference numbers loaded")
