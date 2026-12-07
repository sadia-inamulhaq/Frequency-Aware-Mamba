"""Progress report for a running benchmark sweep.

Prints what has finished, how long it took, and a projection of the remaining
wall time based on the durations observed so far. Used to decide whether a
protocol is affordable before committing to it.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUNS = Path("results/runs")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detail", action="store_true", help="list every run")
    parser.add_argument("--expected", type=int, default=96,
                        help="total runs in the sweep, for the projection")
    args = parser.parse_args(argv)

    records = []
    for path in sorted(RUNS.glob("*.json")):
        with path.open("r", encoding="utf-8") as handle:
            records.append(json.load(handle))
    if not records:
        print("no completed runs yet")
        return 0

    if args.detail:
        for record in records:
            print(f"  {record['name']:<44s} epochs={record['epochs_run']:>2d} "
                  f"{record['train_seconds']:>7.0f}s  "
                  f"mse={record['test']['mse']:.4f} mae={record['test']['mae']:.4f}")

    by_model: dict[str, list[float]] = {}
    for record in records:
        by_model.setdefault(record["model"], []).append(record["train_seconds"])

    print(f"\n{len(records)} of {args.expected} runs complete")
    print(f"{'model':<16s} {'done':>5s} {'mean':>8s} {'total':>9s}")
    for model, times in sorted(by_model.items()):
        print(f"{model:<16s} {len(times):>5d} {sum(times)/len(times):>7.0f}s "
              f"{sum(times)/60:>8.0f}m")

    # Projection assumes the remaining runs resemble those already done, which
    # is optimistic for the longer horizons and larger datasets.
    mean = sum(sum(v) for v in by_model.values()) / len(records)
    remaining = max(args.expected - len(records), 0)
    print(f"\nmean {mean:.0f}s/run; {remaining} remaining "
          f"=> ~{remaining * mean / 3600:.1f} serial hours, "
          f"~{remaining * mean / 3600 / 3:.1f} h across 3 streams")
    return 0


if __name__ == "__main__":
    sys.exit(main())
