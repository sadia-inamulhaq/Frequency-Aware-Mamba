"""Fetch the four benchmark CSVs from the TSLib Hugging Face mirror.

We use the preprocessed mirror rather than the primary sources so that the
series are byte-identical to the ones every baseline in the literature was
evaluated on. Primary sources are recorded in DATASETS and reproduced in the
paper's Code Availability statement.
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

HF_REPO = "thuml/Time-Series-Library"

DATASETS = {
    "etth1": {
        "file": "ETT-small/ETTh1.csv",
        "source": "https://github.com/zhouhaoyi/ETDataset",
    },
    "ettm1": {
        "file": "ETT-small/ETTm1.csv",
        "source": "https://github.com/zhouhaoyi/ETDataset",
    },
    "weather": {
        "file": "weather/weather.csv",
        "source": "https://www.bgc-jena.mpg.de/wetter/",
    },
    "electricity": {
        "file": "electricity/electricity.csv",
        "source": "https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014",
    },
}


def download(name: str, root: Path) -> Path:
    """Download one dataset into ``root`` mirroring the TSLib folder layout."""
    from huggingface_hub import hf_hub_download

    spec = DATASETS[name]
    target = root / spec["file"]
    if target.exists():
        print(f"[skip] {name}: already at {target}")
        return target

    print(f"[get ] {name}: {HF_REPO}/{spec['file']}")
    cached = hf_hub_download(HF_REPO, spec["file"], repo_type="dataset")
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cached, target)
    print(f"[ok  ] {name}: {target} ({target.stat().st_size / 1e6:.1f} MB)")
    return target


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="./dataset", help="destination directory")
    parser.add_argument("--all", action="store_true", help="download every dataset")
    parser.add_argument("--name", choices=sorted(DATASETS), help="download one dataset")
    args = parser.parse_args(argv)

    if not args.all and not args.name:
        parser.error("pass --all or --name <dataset>")

    root = Path(args.root)
    names = sorted(DATASETS) if args.all else [args.name]
    for name in names:
        download(name, root)
    return 0


if __name__ == "__main__":
    sys.exit(main())
