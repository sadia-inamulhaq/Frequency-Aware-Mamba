"""Compare runs of the same cell produced on different hardware.

Some cells in this benchmark were trained on a CPU and others on a Kaggle T4.
That is only acceptable if hardware moves a result by far less than the
differences the paper claims; otherwise a model could appear to win a cell
because of where it ran. This prints the agreement for every cell that exists
in both places, so the question is answered with measurement rather than
assumption.

    python -m scripts.compare_hardware kaggle/out/results_out
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUNS = Path("results/runs")


def load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("other", help="directory of result JSONs to compare against")
    args = parser.parse_args()

    other = Path(args.other)
    rows = []
    for path in sorted(other.glob("*.json")):
        if path.name == "MANIFEST.json":
            continue
        mine = RUNS / path.name
        if not mine.exists():
            continue
        a, b = load(mine), load(path)
        if a.get("environment", {}).get("gpu") == b.get("environment", {}).get("gpu"):
            continue  # same hardware; nothing to learn
        rows.append((path.stem, a["test"]["mse"], b["test"]["mse"],
                     a.get("environment", {}).get("gpu") or "cpu", b.get("environment", {}).get("gpu") or "cpu"))

    if not rows:
        print("no cell was run on both kinds of hardware")
        return 0

    print(f"{'cell':<44}{'A':>9}{'B':>9}{'rel diff':>10}")
    worst = 0.0
    for name, first, second, dev_a, dev_b in rows:
        delta = abs(first - second) / max(first, 1e-12) * 100
        worst = max(worst, delta)
        print(f"{name[:43]:<44}{first:>9.4f}{second:>9.4f}{delta:>9.2f}%")
    print(f"\nA = {rows[0][3]}, B = {rows[0][4]}")
    print(f"largest relative MSE difference attributable to hardware: {worst:.2f}%")
    return 0


if __name__ == "__main__":
    sys.exit(main())
