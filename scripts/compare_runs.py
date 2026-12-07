"""Side-by-side diagnostic for two completed runs.

Used while developing to answer the question the aggregate tables cannot:
when one model loses to another on MSE, where exactly does it lose, and does
the training history suggest the model is wrong or merely undertrained.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RUNS = Path("results/runs")

#: Metrics whose ideal value is 1 rather than 0. HFRR is the ratio of predicted
#: to true energy in a band, so 0.23 means the model emitted 23% of the energy
#: the signal actually has there; moving towards 1 is the improvement.
TOWARDS_ONE = ("hfrr",)


def load(name: str) -> dict:
    path = RUNS / f"{name}.json"
    if not path.exists():
        raise SystemExit(f"no such run: {path}")
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    args = parser.parse_args(argv)

    a, b = load(args.left), load(args.right)
    print(f"{'metric':<16s} {a['model']:>14s} {b['model']:>14s}   delta")
    for key in sorted(set(a["test"]) | set(b["test"])):
        left, right = a["test"].get(key), b["test"].get(key)
        if left is None or right is None:
            continue
        if key.startswith(TOWARDS_ONE):
            better = abs(left - 1.0) < abs(right - 1.0)
        else:
            better = left < right
        mark = "" if better else "  <-- worse"
        print(f"  {key:<14s} {left:>14.4f} {right:>14.4f} "
              f"{left - right:>+8.4f}{mark}")

    print(f"\n{'parameters':<16s} {a['n_parameters']:>14,d} {b['n_parameters']:>14,d}")
    print(f"{'epochs run':<16s} {a['epochs_run']:>14d} {b['epochs_run']:>14d}")
    print(f"{'best epoch':<16s} {a['best_epoch']:>14d} {b['best_epoch']:>14d}")

    for record in (a, b):
        history = record["history"]
        print(f"\n{record['model']} train loss: "
              f"{[round(h['train_loss'], 4) for h in history]}")
        print(f"{' ' * len(record['model'])} val mse:    "
              f"{[round(h['val_mse'], 4) for h in history]}")
        # A model whose best epoch is the last one has not converged, so a
        # loss at this budget says nothing about the model at convergence.
        if record["best_epoch"] >= record["epochs_run"] - 1:
            print(f"  NOTE: {record['model']} was still improving when the "
                  f"epoch cap stopped it")

    for record in (a, b):
        if record.get("bands"):
            print(f"\n{record['model']} bands: {json.dumps(record['bands'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
