"""Driver for the main benchmark.

The grid is 6 models x 4 datasets x 4 horizons. Three seeds are run for FAMamba
and for the two strongest baselines, and a single seed for the rest; the paper
states this asymmetry explicitly rather than implying uniform repetition.

Completed runs are detected from their result JSON and skipped, so the script
is safe to re-launch after a Kaggle session times out.
"""

from __future__ import annotations

import argparse
import sys
import traceback

from src.config import load_config
from src.train import pick_device, results_exist, train_one_run

DATASETS = ["etth1", "ettm1", "weather", "electricity"]
MODELS = ["famamba", "vanilla_mamba", "dlinear", "patchtst", "itransformer", "autoformer"]
HORIZONS = [96, 192, 336, 720]

# Repeated across seeds: our model plus the baselines it is closest to.
MULTI_SEED_MODELS = {"famamba", "vanilla_mamba", "itransformer"}
SEEDS = [2021, 2022, 2023]


def seeds_for(model: str, all_seeds: bool) -> list[int]:
    if all_seeds or model in MULTI_SEED_MODELS:
        return SEEDS
    return SEEDS[:1]


def build_jobs(datasets, models, horizons, all_seeds) -> list[tuple[str, str, int, int]]:
    jobs = []
    for dataset in datasets:
        for model in models:
            for horizon in horizons:
                for seed in seeds_for(model, all_seeds):
                    jobs.append((dataset, model, horizon, seed))
    return jobs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--model", choices=MODELS)
    parser.add_argument("--datasets", nargs="+", choices=DATASETS)
    parser.add_argument("--models", nargs="+", choices=MODELS)
    parser.add_argument("--pred_len", type=int, choices=HORIZONS)
    parser.add_argument("--horizons", nargs="+", type=int, choices=HORIZONS)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", nargs="+", type=int)
    parser.add_argument("--all", action="store_true", help="run the whole grid")
    parser.add_argument("--all-seeds", action="store_true", help="3 seeds for every model")
    parser.add_argument("--smoke", action="store_true", help="2 epochs on subsampled data")
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--save-predictions", action="store_true")
    parser.add_argument("--list", action="store_true", help="show pending jobs and exit")
    parser.add_argument("--limit", type=int, help="stop after N runs (session budgeting)")
    parser.add_argument("--set", action="append", default=[], help="config override key=value")
    args = parser.parse_args(argv)

    datasets = args.datasets or ([args.dataset] if args.dataset else None)
    models = args.models or ([args.model] if args.model else None)
    if not args.all and not (datasets and models):
        parser.error("pass --all, or both a dataset and a model selection")
    datasets = datasets or DATASETS
    models = models or MODELS

    horizons = args.horizons or ([args.pred_len] if args.pred_len else HORIZONS)

    jobs = build_jobs(datasets, models, horizons, args.all_seeds)
    wanted = args.seeds or ([args.seed] if args.seed is not None else None)
    if wanted:
        jobs = [j for j in jobs if j[3] in wanted]

    pending = []
    for dataset, model, horizon, seed in jobs:
        cfg = load_config(dataset, model, pred_len=horizon, seed=seed, cli_sets=args.set)
        if args.overwrite or not results_exist(cfg):
            pending.append((dataset, model, horizon, seed))

    print(f"{len(jobs)} jobs in grid, {len(pending)} pending")
    if args.list:
        for job in pending:
            print("  ", *job)
        return 0

    if args.limit:
        pending = pending[: args.limit]

    device = pick_device(args.device)
    failures = []
    for index, (dataset, model, horizon, seed) in enumerate(pending, start=1):
        print(f"\n=== [{index}/{len(pending)}] {dataset} {model} H={horizon} seed={seed} ===")
        cfg = load_config(dataset, model, pred_len=horizon, seed=seed, cli_sets=args.set)
        try:
            train_one_run(
                cfg,
                smoke=args.smoke,
                device=device,
                save_predictions=args.save_predictions,
                overwrite=args.overwrite,
            )
        except Exception:
            # One bad cell must not abandon the remaining hours of GPU budget.
            traceback.print_exc()
            failures.append((dataset, model, horizon, seed))

    if failures:
        print(f"\n{len(failures)} run(s) failed:")
        for job in failures:
            print("  ", *job)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
