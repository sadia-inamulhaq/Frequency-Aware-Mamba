"""Driver for the ablation and sensitivity studies.

Each variant is one config override applied to the full FAMamba model, so every
row of the ablation table differs from the complete model in exactly one
respect. The variants are grouped into studies:

  poles        does the complex pole matter, and does the decoupling matter
  decomp       is the learnable decomposition better than fixed alternatives
  spectral     how much does the spectral-consistency loss contribute
  bands        sensitivity to the number of bands
  direction    does bidirectional scanning help
  lookback     sensitivity to the input length
  tokenisation channel-mixing versus channel-independent

Runs are tagged so their result JSONs never collide with the main benchmark.
"""

from __future__ import annotations

import argparse
import sys
import traceback

from src.config import load_config
from src.train import pick_device, results_exist, train_one_run

# Ablations are run on one short-horizon and one long-horizon cell of two
# datasets with different seasonal structure, which is enough to show the
# direction of each effect without rerunning the whole benchmark.
DATASETS = ["etth1", "weather"]
HORIZONS = [96, 336]

# tag -> (study, human-readable description, config overrides)
VARIANTS: dict[str, tuple[str, str, list[str]]] = {
    "full": ("poles", "complete model", []),
    # --- the pole algebra: the paper's central claim -----------------------
    "real_poles": (
        "poles",
        "real diagonal A (Mamba's S6) in every band branch",
        ["model.brs6.complex_poles=false"],
    ),
    "entangled_zoh": (
        "poles",
        "complex poles with the textbook ZOH, so Omega = Delta * omega",
        ["model.brs6.decouple_delta=false"],
    ),
    "free_poles": (
        "poles",
        "complex poles not tied to the band centres",
        ["model.brs6.lock_resonance=false"],
    ),
    "frozen_omega": (
        "poles",
        "pole angles fixed at initialisation rather than learned",
        ["model.brs6.learn_omega=false"],
    ),
    # --- the decomposition --------------------------------------------------
    "no_decomp": (
        "decomp",
        "no decomposition; a single branch over the raw signal",
        ["model.lsd.enabled=false"],
    ),
    "moving_avg": (
        "decomp",
        "fixed moving-average trend/seasonal split (Autoformer-style)",
        ["model.lsd.mode=moving_avg"],
    ),
    "topk_fft": (
        "decomp",
        "top-k FFT component selection (FEDformer-style)",
        ["model.lsd.mode=topk_fft"],
    ),
    "fixed_centres": (
        "decomp",
        "band centres fixed at the periodogram initialisation",
        ["model.lsd.learn_centers=false"],
    ),
    "fixed_widths": (
        "decomp",
        "band widths fixed at initialisation",
        ["model.lsd.learn_widths=false"],
    ),
    # --- the loss -----------------------------------------------------------
    "no_spectral_loss": (
        "spectral",
        "plain MSE, no spectral-consistency term",
        ["loss.spectral_weight=0.0"],
    ),
    "spectral_0p05": ("spectral", "spectral weight 0.05", ["loss.spectral_weight=0.05"]),
    "spectral_0p2": ("spectral", "spectral weight 0.2", ["loss.spectral_weight=0.2"]),
    "spectral_0p5": ("spectral", "spectral weight 0.5", ["loss.spectral_weight=0.5"]),
    "unnormalised_spectral": (
        "spectral",
        "spectral loss without per-band energy normalisation",
        ["loss.energy_weighted_bands=false"],
    ),
    "spectral_l2": (
        "spectral",
        "L2 rather than L1 on the magnitude difference",
        ["loss.spectral_norm=l2"],
    ),
    # --- capacity and structure --------------------------------------------
    "bands_1": ("bands", "1 band", ["model.n_bands=1"]),
    "bands_3": ("bands", "3 bands", ["model.n_bands=3"]),
    "bands_4": ("bands", "4 bands", ["model.n_bands=4"]),
    "bidirectional": ("direction", "bidirectional scan", ["model.bidirectional=true"]),
    "channel_independent": (
        "tokenisation",
        "channel-independent tokenisation",
        ["model.channel_mixing=false"],
    ),
    # --- the input window ---------------------------------------------------
    "lookback_192": ("lookback", "lookback 192", ["data.seq_len=192"]),
    "lookback_336": ("lookback", "lookback 336", ["data.seq_len=336"]),
    "lookback_48": ("lookback", "lookback 48", ["data.seq_len=48"]),
}

STUDIES = sorted({study for study, _, _ in VARIANTS.values()})


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all", action="store_true", help="run every variant")
    parser.add_argument("--study", nargs="+", choices=STUDIES)
    parser.add_argument("--variant", nargs="+", choices=sorted(VARIANTS))
    parser.add_argument("--datasets", nargs="+", default=DATASETS)
    parser.add_argument("--horizons", nargs="+", type=int, default=HORIZONS)
    parser.add_argument("--seed", type=int, default=2021)
    parser.add_argument("--device", default=None)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--set", action="append", default=[], help="extra override key=value")
    args = parser.parse_args(argv)

    if not (args.all or args.study or args.variant):
        parser.error("pass --all, --study or --variant")

    chosen = set(args.variant or [])
    if args.study:
        chosen |= {t for t, (s, _, _) in VARIANTS.items() if s in args.study}
    if args.all:
        chosen = set(VARIANTS)
    # The complete model is the reference every other row is read against, so
    # it is always included.
    chosen.add("full")

    jobs = [
        (dataset, horizon, tag)
        for dataset in args.datasets
        for horizon in args.horizons
        for tag in sorted(chosen)
    ]

    pending = []
    for dataset, horizon, tag in jobs:
        overrides = args.set + VARIANTS[tag][2]
        cfg = load_config(dataset, "famamba", pred_len=horizon, seed=args.seed,
                          cli_sets=overrides)
        # "full" shares its configuration with the main benchmark, so it is
        # tagged too; otherwise the two would write to the same file.
        if args.overwrite or not results_exist(cfg, tag=f"abl_{tag}"):
            pending.append((dataset, horizon, tag))

    print(f"{len(jobs)} ablation runs, {len(pending)} pending")
    if args.list:
        for dataset, horizon, tag in pending:
            print(f"   {dataset:<12s} H={horizon:<4d} {tag:<22s} {VARIANTS[tag][1]}")
        return 0

    if args.limit:
        pending = pending[: args.limit]

    device = pick_device(args.device)
    failures = []
    for index, (dataset, horizon, tag) in enumerate(pending, start=1):
        study, description, overrides = VARIANTS[tag]
        print(f"\n=== [{index}/{len(pending)}] {dataset} H={horizon} {tag} "
              f"({study}: {description}) ===", flush=True)
        cfg = load_config(dataset, "famamba", pred_len=horizon, seed=args.seed,
                          cli_sets=args.set + overrides)
        # Recorded alongside the metrics so the ablation table can be rebuilt
        # from the result files alone.
        cfg.set_path("ablation.tag", tag)
        cfg.set_path("ablation.study", study)
        cfg.set_path("ablation.description", description)
        try:
            train_one_run(cfg, device=device, tag=f"abl_{tag}", overwrite=args.overwrite)
        except Exception:
            traceback.print_exc()
            failures.append((dataset, horizon, tag))

    if failures:
        print(f"\n{len(failures)} ablation run(s) failed:")
        for job in failures:
            print("  ", *job)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
