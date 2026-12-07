"""Hold the machine awake for the duration of a sweep.

A full benchmark here runs for hours, and an unattended run that is allowed
to suspend loses that wall-clock silently: the only trace is one epoch in the
log whose duration is the length of the nap.

This asks Windows to keep the system running while the process is alive and
changes no saved power setting, so closing it restores the normal behaviour.
The display is deliberately left free to switch off.
"""

from __future__ import annotations

import argparse
import ctypes
import time

ES_CONTINUOUS = 0x80000000
ES_SYSTEM_REQUIRED = 0x00000001
ES_AWAYMODE_REQUIRED = 0x00000040


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hours", type=float, default=12.0,
                        help="release the machine after this long")
    args = parser.parse_args()

    set_state = ctypes.windll.kernel32.SetThreadExecutionState
    if not set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED):
        # Away mode is refused on some systems; the plain request is enough.
        if not set_state(ES_CONTINUOUS | ES_SYSTEM_REQUIRED):
            print("could not take a sleep lock")
            return 1

    deadline = time.time() + args.hours * 3600
    print(f"holding the machine awake for {args.hours:g} h", flush=True)
    try:
        while time.time() < deadline:
            time.sleep(60)
    except KeyboardInterrupt:
        pass
    finally:
        set_state(ES_CONTINUOUS)
    print("sleep lock released", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
