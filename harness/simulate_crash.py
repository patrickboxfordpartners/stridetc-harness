#!/usr/bin/env python3
"""Kill the workflow mid-flight, on purpose, at a chosen step.

    python simulate_crash.py --txn txn_001 --step 2 --mode after
    python -m src.main run --txn txn_001            # resumes, replays steps 0-1

`--mode after` is the hard case: the step's writes are already in the graph when
the process dies, so the resume has to re-execute that step without duplicating
a single node or edge. `--mode before` kills after the journal says the step
started, before it did anything.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--txn", required=True)
    parser.add_argument("--step", type=int, required=True, help="0-based step index")
    parser.add_argument("--mode", choices=("before", "after"), default="after")
    parser.add_argument("--auto-approve", action="store_true")
    args = parser.parse_args()

    cmd = [sys.executable, "-m", "src.main", "run", "--txn", args.txn,
           "--crash-at-step", str(args.step), "--crash-mode", args.mode]
    if args.auto_approve:
        cmd.append("--auto-approve")
    print("+", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=str(ROOT), check=False)
    print(f"\nprocess exited with {proc.returncode} "
          f"({'killed by SIGKILL as intended' if proc.returncode < 0 else 'did not crash'})")
    return 0 if proc.returncode < 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
