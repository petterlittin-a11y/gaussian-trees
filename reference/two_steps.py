"""A direct simulation of the two-arm counterexample in Section 3.1.

Run from the repository root with: python -m reference.two_steps
The target is N(d, 1) times N(1, 1). The two offers at each depth
are independent N(0, 1). The code completes every target trajectory,
including the ones that need a correction at the first step.
"""

import argparse

import numpy as np

from .pair import refresh, select


def arm(log_key, log_ratio):
    """Verify one edge and return its hit flag and the log of its new key."""
    hit = log_key < log_ratio
    return hit, np.where(hit, log_key - log_ratio, log_key)


def simulate(d, count, seed):
    """Return each method's hit events and its two-dimensional output."""
    if not np.isfinite(d) or d < 0 or count < 1:
        raise ValueError(
            "Expected a finite nonnegative shift and a positive sample count"
        )
    rng = np.random.default_rng(seed)
    first, second = rng.standard_normal((2, count, 2))
    rows = np.arange(count)

    # The child key is independent of the completed second transition.
    keep2, key2 = arm(-rng.standard_exponential(second.shape), second - 0.5)
    y2 = np.where(keep2, second, 1 - second)
    fresh = 1 + rng.standard_normal(count)

    def finish(index, keep, x):
        both = keep & keep2[rows, index]
        y = np.where(keep, y2[rows, index], fresh)
        return np.column_stack([keep, both]), np.column_stack([x, y])

    # Pair chooses using only the first siblings and independent marks.
    # It then verifies the chosen path, reusing its child key.
    index, log_ratio = select(first, d, rng.random(first.shape))
    keep = key2[rows, index] < log_ratio
    x = first[rows, index].copy()
    if (~keep).any():
        x[~keep], _ = refresh(np.full((~keep).sum(), d), 2, rng)
    pair = finish(index, keep, x)

    # Merge verifies both arms before choosing. There is no ancestor
    # above this split, so we need only the minimum key, not its CDF.
    hits, keys = arm(key2, d * (first - d / 2))
    index = np.argmin(keys, axis=1)
    keep = hits[rows, index]
    x = first[rows, index]
    merge = finish(index, keep, np.where(keep, x, d - x))
    return {"Pair": pair, "Merge": merge}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=7135)
    parser.add_argument("--shift", nargs="+", type=float, default=[0.25, 1.0])
    args = parser.parse_args()
    print("shift  method    first    both   mean kept    mean(x)  mean(y)")
    for d in args.shift:
        for name, (hits, states) in simulate(d, args.draws, args.seed).items():
            b1, b2 = hits.mean(0)
            x, y = states.mean(0)
            print(
                f"{d:5.2f}  {name:5s}  {b1:8.4f} {b2:7.4f} {b1 + b2:10.4f} {x:10.4f} {y:8.4f}"
            )
    print("Target means: (shift, 1). See paper/anc/reproduce.py for quadrature.")


if __name__ == "__main__":
    main()
