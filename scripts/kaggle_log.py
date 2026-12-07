"""Print a Kaggle kernel's run log without downloading its output files.

``kaggle kernels output`` fetches every file the kernel produced, which for a
job that clones this repository into /kaggle/working means pulling the whole
repository back down just to read a traceback.
"""

from __future__ import annotations

import argparse
import json
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kernel", help="owner/slug")
    parser.add_argument("--tail", type=int, default=60)
    args = parser.parse_args()

    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    owner, slug = args.kernel.split("/", 1)
    response = api.kernel_output(owner, slug)

    log = response.get("log") if isinstance(response, dict) else None
    if not log:
        print(json.dumps(response, indent=2, default=str)[:4000])
        return 1

    if isinstance(log, str):
        try:
            log = json.loads(log)
        except json.JSONDecodeError:
            print(log[-8000:])
            return 0

    lines = [entry.get("data", "") if isinstance(entry, dict) else str(entry)
             for entry in log]
    for line in lines[-args.tail:]:
        print(line)
    return 0


if __name__ == "__main__":
    sys.exit(main())
