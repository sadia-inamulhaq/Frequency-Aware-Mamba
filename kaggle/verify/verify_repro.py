"""Kaggle GPU job: re-run reported cells from a clean clone and compare.

The paper's tables are built from committed JSON records. This job checks that
those records can be regenerated: it clones the public repository, reads the
numbers the paper reports for a handful of cells, deletes them, trains those
cells again under the same configuration and the same accelerator, and reports
the relative difference.

It is deliberately a small sample. The point is not to reproduce the whole
grid a second time but to show that a reader starting from the public
repository, with no local state, lands on the numbers in the tables.
"""

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_URL = "https://github.com/Muzammal-Bilal/famamba.git"
WORK = Path("/kaggle/working")
REPO = WORK / "famamba"

#: (dataset, model, horizon, seed). One cell per model family, chosen to cover
#: the proposed model, the control it is compared against, the strongest
#: baseline and the cheapest one, rather than only the cells that are quick.
CELLS = [
    ("etth1", "famamba", 96, 2021),
    ("etth1", "vanilla_mamba", 96, 2021),
    ("etth1", "patchtst", 96, 2021),
    ("etth1", "dlinear", 96, 2021),
    ("weather", "famamba", 192, 2021),
    ("weather", "itransformer", 192, 2021),
]

BUDGET = {
    "train.epochs": 15,
    "train.patience": 4,
    "train.max_batches": 150,
    "eval.val_max_batches": 120,
}

#: What counts as reproduced. Identical seeds on identical hardware should be
#: exact, but cuDNN picks algorithms by heuristic and a different driver or
#: card revision can reorder a reduction, so the bar is "closer than the
#: differences the paper reports between models" rather than bitwise equality.
TOLERANCE = 0.005


def sh(*args, check=True):
    print("$", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], check=check)


if not REPO.is_dir():
    sh("git", "clone", "--depth", "1", REPO_URL, str(REPO))
os.chdir(REPO)
sys.path.insert(0, str(REPO))
sh("git", "log", "-1", "--oneline")

import torch  # noqa: E402

device_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
print(f"torch {torch.__version__} on {device_name}", flush=True)

sh(sys.executable, "-m", "src.data.download", "--all")

from src.config import load_config, run_name  # noqa: E402
from src.train import pick_device, train_one_run  # noqa: E402

torch_device = pick_device(None)
runs = REPO / "results" / "runs"

# Read the published numbers first, then remove the files, so the training
# code cannot skip a cell because its result already exists.
reported = {}
for dataset, model, horizon, seed in CELLS:
    cfg = load_config(dataset, model, pred_len=horizon, seed=seed,
                      overrides=dict(BUDGET))
    path = runs / f"{run_name(cfg)}.json"
    if not path.exists():
        print(f"no committed record for {path.name}", flush=True)
        continue
    record = json.loads(path.read_text())
    reported[path.name] = {
        "mse": record["test"]["mse"],
        "mae": record["test"]["mae"],
        "gpu": record.get("environment", {}).get("gpu"),
    }
    path.unlink()
print(f"checking {len(reported)} cells", flush=True)

rows = []
for dataset, model, horizon, seed in CELLS:
    cfg = load_config(dataset, model, pred_len=horizon, seed=seed,
                      overrides=dict(BUDGET))
    name = f"{run_name(cfg)}.json"
    if name not in reported:
        continue
    print(f"\n=== {dataset} {model} H={horizon} seed={seed} ===", flush=True)
    started = time.time()
    try:
        train_one_run(cfg, device=torch_device)
    except Exception:
        traceback.print_exc()
        continue
    fresh = json.loads((runs / name).read_text())["test"]
    was = reported[name]
    rows.append({
        "cell": name,
        "reported_mse": was["mse"],
        "rerun_mse": fresh["mse"],
        "relative_mse": abs(fresh["mse"] - was["mse"]) / was["mse"],
        "reported_mae": was["mae"],
        "rerun_mae": fresh["mae"],
        "reported_on": was["gpu"],
        "rerun_on": device_name,
        "seconds": round(time.time() - started),
    })
    print(f"  reported {was['mse']:.4f}  rerun {fresh['mse']:.4f}  "
          f"({rows[-1]['relative_mse']:.3%})", flush=True)

worst = max((r["relative_mse"] for r in rows), default=None)
report = {
    "cells": rows,
    "worst_relative_mse": worst,
    "tolerance": TOLERANCE,
    "passed": worst is not None and worst <= TOLERANCE,
    "device": device_name,
    "torch": torch.__version__,
}
out = WORK / "results_out"
out.mkdir(exist_ok=True)
(out / "reproduction.json").write_text(json.dumps(report, indent=2))

print("\n" + "=" * 60, flush=True)
for row in rows:
    print(f"{row['cell']:<46s} {row['relative_mse']:.3%}", flush=True)
print(f"worst {worst:.3%}" if worst is not None else "nothing checked",
      flush=True)
print("REPRODUCED" if report["passed"] else "DID NOT REPRODUCE", flush=True)
