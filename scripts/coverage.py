"""Which cells of the main grid are present and which are missing.

A failed run leaves no result file and the driver moves on, so the only way to
see a hole is to ask for the grid and compare.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from analysis.aggregate import (DATASET_ORDER, HORIZONS, MODEL_ORDER,  # noqa: E402
                                load_runs, main_runs)


def main() -> int:
    models = sys.argv[1:] or MODEL_ORDER
    frame = load_runs()
    if frame.empty:
        print("no runs yet")
        return 0
    runs = main_runs(frame, require_full_coverage=False)
    have = set(zip(runs["dataset"], runs["model"], runs["pred_len"]))

    missing: list[tuple[str, str, int]] = []
    print(f"{'model':<16s} " + " ".join(f"{d:>12s}" for d in DATASET_ORDER))
    for model in models:
        cells = []
        for dataset in DATASET_ORDER:
            marks = ""
            for horizon in HORIZONS:
                if (dataset, model, horizon) in have:
                    marks += "#"
                else:
                    marks += "."
                    missing.append((dataset, model, horizon))
            cells.append(f"{marks:>12s}")
        print(f"{model:<16s} " + " ".join(cells))
    print("\n(columns are horizons 96/192/336/720; # present, . missing)")

    wanted = [m for m in models if m in {"famamba", "vanilla_mamba",
                                         "itransformer", "dlinear"}]
    gaps = [job for job in missing if job[1] in wanted]
    print(f"\n{len(gaps)} missing cells among the main-table models")
    for dataset, model, horizon in gaps:
        print(f"   {dataset:<12s} {model:<16s} H={horizon}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
