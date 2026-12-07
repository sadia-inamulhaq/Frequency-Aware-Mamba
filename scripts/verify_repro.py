"""Re-run committed cells and check that the numbers come back.

The analysis scripts rebuild every table from the JSON records in results/.
That shows the tables follow from the records; it does not show the records
follow from the code. This script closes that gap: it reads what a record
says, trains the same configuration again, and compares.

Both halves matter and they fail differently. A mismatch against an archive
produced on *this* machine means the training path is not deterministic. A
mismatch against an archive produced on another machine means the result is
hardware-dependent, which is a property of floating-point reduction order
rather than a bug, and is why the paper insists every compared cell come from
one device.

    python -m scripts.verify_repro --archive results/runs_cpu --max-seconds 600

Nothing is overwritten: fresh runs are written to a scratch directory and the
committed records are left alone.
"""

from __future__ import annotations

import argparse
import json
import shutil
import tempfile
import time
from pathlib import Path

from src.config import load_config, run_name
from src.train import pick_device, train_one_run

ROOT = Path(__file__).resolve().parents[1]

#: Below the differences the paper reports between models, so a pass means the
#: reproduction is tighter than anything a reader would draw a conclusion from.
TOLERANCE = 0.005


def budget_from(record: dict) -> dict:
    """The caps the archived run actually used, read back from the record.

    Typing the protocol in here a second time is how a verification script
    ends up certifying a configuration nobody ran.
    """
    config = record.get("config", {})
    train = config.get("train", {})
    evaluation = config.get("eval", {})
    return {
        "train.epochs": train.get("epochs"),
        "train.patience": train.get("patience"),
        "train.max_batches": train.get("max_batches"),
        "eval.val_max_batches": evaluation.get("val_max_batches"),
    }


def candidates(archive: Path, limit: int, max_seconds: float) -> list[Path]:
    """The cheapest non-ablation runs that fit the time budget."""
    rows = []
    for path in sorted(archive.glob("*.json")):
        record = json.loads(path.read_text())
        if record.get("ablation"):
            continue
        rows.append((record.get("train_seconds") or 0.0, path))
    rows.sort()
    chosen, spent = [], 0.0
    for seconds, path in rows:
        if len(chosen) >= limit or spent + seconds > max_seconds:
            continue
        chosen.append(path)
        spent += seconds
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", default="results/runs",
                        help="directory of committed records to reproduce")
    parser.add_argument("--cells", nargs="*", default=None,
                        help="specific record stems; default picks the cheapest")
    parser.add_argument("--limit", type=int, default=4)
    parser.add_argument("--max-seconds", type=float, default=900.0,
                        help="archived training time to spend, not wall clock")
    parser.add_argument("--out", default="results/reproduction.json")
    args = parser.parse_args()

    archive = (ROOT / args.archive).resolve()
    if args.cells:
        paths = [archive / f"{stem.removesuffix('.json')}.json" for stem in args.cells]
    else:
        paths = candidates(archive, args.limit, args.max_seconds)
    if not paths:
        raise SystemExit(f"no runs to check in {archive}")

    device = pick_device(None)
    scratch = Path(tempfile.mkdtemp(prefix="famamba-verify-"))
    rows = []
    try:
        for path in paths:
            record = json.loads(path.read_text())
            budget = {k: v for k, v in budget_from(record).items() if v is not None}
            budget["log.results_dir"] = str(scratch)
            cfg = load_config(
                record["dataset"], record["model"],
                pred_len=record["pred_len"], seed=record["seed"],
                overrides=budget,
            )
            if record.get("seq_len"):
                cfg.set_path("data.seq_len", record["seq_len"])
            print(f"\n=== {path.name} ===", flush=True)
            started = time.time()
            train_one_run(cfg, device=device)
            fresh = json.loads((scratch / f"{run_name(cfg)}.json").read_text())

            was, now = record["test"]["mse"], fresh["test"]["mse"]
            relative = abs(now - was) / was if was else float("nan")
            rows.append({
                "cell": path.stem,
                "reported_mse": was,
                "rerun_mse": now,
                "relative_mse": relative,
                "reported_mae": record["test"]["mae"],
                "rerun_mae": fresh["test"]["mae"],
                "reported_on": record.get("environment", {}).get("gpu") or "cpu",
                "rerun_on": fresh.get("environment", {}).get("gpu") or "cpu",
                "seconds": round(time.time() - started),
            })
            print(f"  reported {was:.4f}  rerun {now:.4f}  ({relative:.3%})",
                  flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

    worst = max(row["relative_mse"] for row in rows)
    same_device = all(row["reported_on"] == row["rerun_on"] for row in rows)
    report = {
        "archive": str(archive.relative_to(ROOT)),
        "cells": rows,
        "worst_relative_mse": worst,
        "tolerance": TOLERANCE,
        "same_device": same_device,
        "passed": worst <= TOLERANCE,
    }
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2))

    print("\n" + "=" * 64)
    for row in rows:
        print(f"{row['cell']:<44s} {row['relative_mse']:.3%}")
    print(f"worst {worst:.3%} over {len(rows)} cells, "
          f"{'same' if same_device else 'different'} device")
    print("REPRODUCED" if report["passed"] else "DID NOT REPRODUCE")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
