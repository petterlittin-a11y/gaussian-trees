"""Run the CPU checks for the Gaussian Trees research materials."""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def run(*args):
    start = time.perf_counter()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        PYTHONOPTIMIZE="0",
    )
    print("\n$ python", *args, flush=True)
    subprocess.run([sys.executable, "-B", "-u", *args], cwd=ROOT, env=env, check=True)
    print(f"Passed in {time.perf_counter() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--full",
        action="store_true",
        help="include interval bounds and 100,000 Merge trajectories",
    )
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run with assertions enabled, without -O.")
    run("-m", "reference.test_pair")
    run("-m", "reference.test_merge", *(["--full"] if args.full else []))
    run("-m", "reference.test_lengths")
    run("paper/anc/reproduce.py")
    run("paper/anc/layout.py")
    if args.full:
        run("paper/anc/bounds.py")
    print("\nAll selected checks passed.")


if __name__ == "__main__":
    main()
