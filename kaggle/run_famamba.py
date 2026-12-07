"""Kaggle GPU job: produce the whole benchmark on one machine.

An earlier split -- most cells trained on a four-core CPU, the unaffordable
Electricity cells on a T4 -- was measured and rejected. Re-running identical
configurations on the two machines moved test MSE by several percent -- worse,
on the worst cell, than the differences this paper reports between models.
Hardware noise was therefore larger than the effect size, so every number that
is compared with another number is produced here, in one place. Run
scripts/compare_hardware.py results/runs_cpu for the current figure; it is not
repeated here because it moves whenever either sweep grows.

Running on a GPU also makes Autoformer and PatchTST affordable again; on the
CPU they cost 628 s and 2,603 s per epoch and had to be dropped from the
headline table.

The protocol is unchanged from scripts/protocol.txt. Only the hardware is
different, and it is now the same for every cell.
"""

import json
import os
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

REPO_URL = "https://github.com/Muzammal-Bilal/famamba.git"
WORK = Path("/kaggle/working")
REPO = WORK / "famamba"

DATASETS = ["etth1", "ettm1", "weather", "electricity"]
HORIZONS = [96, 192, 336, 720]
# Ordered so that the four models the headline table compares finish before
# the two that were previously excluded; a session that runs short then costs
# a caveat we have already written rather than the table itself.
CORE_MODELS = ["famamba", "vanilla_mamba", "itransformer", "dlinear"]
EXTRA_MODELS = ["patchtst", "autoformer"]
MULTI_SEED = ["famamba", "vanilla_mamba", "itransformer"]
SEEDS = [2021, 2022, 2023]

MAIN_BUDGET = {
    "train.epochs": 15,
    "train.patience": 4,
    "train.max_batches": 150,
    "eval.val_max_batches": 120,
}
ABLATION_BUDGET = {
    "train.epochs": 12,
    "train.patience": 3,
    "train.max_batches": 60,
    "eval.val_max_batches": 60,
}

SESSION_START = time.time()
DEADLINE = SESSION_START + 10.8 * 3600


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

# The clone carries the committed CPU results. Keeping them would let a cell
# trained elsewhere survive into a table that is supposed to come from one
# machine, which is the whole point of this run.
runs = REPO / "results" / "runs"
cleared = 0
for path in runs.glob("*.json"):
    path.unlink()
    cleared += 1
print(f"cleared {cleared} inherited result files", flush=True)

from src.config import load_config  # noqa: E402
from src.train import pick_device, results_exist, train_one_run  # noqa: E402

torch_device = pick_device(None)

jobs = []
for model in CORE_MODELS + EXTRA_MODELS:
    for dataset in DATASETS:
        for horizon in HORIZONS:
            jobs.append((dataset, model, horizon, 2021))
# Repeat seeds only once every model has one, so the table is never missing a
# column because a second seed was running.
for seed in SEEDS[1:]:
    for model in MULTI_SEED:
        for dataset in DATASETS:
            for horizon in HORIZONS:
                jobs.append((dataset, model, horizon, seed))

done, failed = [], []
for dataset, model, horizon, seed in jobs:
    if time.time() > DEADLINE:
        print("out of session budget", flush=True)
        break
    cfg = load_config(dataset, model, pred_len=horizon, seed=seed,
                      overrides=dict(MAIN_BUDGET))
    if results_exist(cfg):
        continue
    print(f"\n=== {dataset} {model} H={horizon} seed={seed} ===", flush=True)
    started = time.time()
    try:
        # One cell per model keeps its predictions, which is what the
        # qualitative figure is drawn from.
        train_one_run(cfg, device=torch_device,
                      save_predictions=(dataset == "etth1" and horizon == 96
                                        and seed == 2021))
        done.append((dataset, model, horizon, seed, round(time.time() - started)))
    except Exception:
        traceback.print_exc()
        failed.append((dataset, model, horizon, seed))

if time.time() < DEADLINE - 1800:
    try:
        sh(sys.executable, "-m", "scripts.run_ablations", "--all",
           "--datasets", "etth1", "--horizons", "96",
           *[arg for key, value in ABLATION_BUDGET.items()
             for arg in ("--set", f"{key}={value}")])
    except Exception:
        traceback.print_exc()

try:
    sh(sys.executable, "-m", "scripts.run_efficiency")
except Exception:
    traceback.print_exc()

out = WORK / "results_out"
out.mkdir(exist_ok=True)
count = 0
for path in (REPO / "results").rglob("*.json"):
    if "runs_cpu" in path.parts:
        continue
    shutil.copy(path, out / path.name)
    count += 1
for path in (REPO / "results").rglob("*_pred.npz"):
    shutil.copy(path, out / path.name)
(out / "MANIFEST.json").write_text(json.dumps({
    "runs": count,
    "completed_here": done,
    "failed": failed,
    "session_hours": round((time.time() - SESSION_START) / 3600, 2),
    "device": device_name,
    "torch": torch.__version__,
    "protocol": MAIN_BUDGET,
}, indent=2))
print(f"\n{len(done)} cells completed, {len(failed)} failed, "
      f"{count} result files staged", flush=True)
for row in failed:
    print("  failed:", row, flush=True)
