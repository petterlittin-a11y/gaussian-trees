"""Verify the 16-lane price comparison of Appendix E from aggregate inputs.

This script uses only the Python standard library. The one-lane width intervals
and measured medians are inputs. The fixed-layout lower bound optimizes over
all advance sequences. The repriced expectation is obtained by convolution.
"""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations_with_replacement, zip_longest
from math import ceil
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
LANES = 16


def read(stem):
    with (ROOT / (stem+".csv")).open(encoding="ascii", newline="") as file:
        return [{k: int(v) for k, v in r.items()} for r in csv.DictReader(file)]


def dominates(a, b):
    return all(x <= y for x, y in zip_longest(a, b, fillvalue=0))


def profiles(schedule):
    # Each vector lists purchased rows until the lane terminates. Keep the
    # componentwise minimal suffixes for all possible advances at each restart.
    n = len(schedule)
    choices = [None]*n + [[()]]
    for t in reversed(range(n)):
        row = schedule[t]
        assert t == row["t"]
        p, k, h = row["prefix"], row["arms"], row["length"]
        width = 1+p+k*h
        advance = 1+p+h
        assert 1 <= advance <= n-t and advance <= width <= 128
        candidates = set()
        for offset in range(1, advance+1):
            candidates.update((width,) + u for u in choices[t+offset])
        kept = []
        # All widths are positive. Lexicographic sorting puts any vector
        # dominating a later vector before that vector.
        for v in sorted(candidates):
            if not any(dominates(u, v) for u in kept):
                kept.append(v)
        choices[t] = kept
    return choices[0]


def minimum_bill(vectors, cheap):
    best = None
    for group in combinations_with_replacement(vectors, LANES):
        total = tuple(map(sum, zip_longest(*group, fillvalue=0)))
        cost = sum(cheap[z] for z in total)
        if best is None or cost < best[0]:
            best = cost, total
    return best


def expected_upper(rows, nearest):
    summed = defaultdict(int)
    base = 1 << 39
    assert len(rows) == 100
    for r in range(100):
        single = rows[r]
        assert sum(v[0] for v in single.values()) <= base
        assert sum(v[1] for v in single.values()) >= base
        current = {0: 1}
        for _ in range(LANES):
            nxt = defaultdict(int)
            for i, p in current.items():
                for j, (_, q) in single.items():
                    nxt[i+j] += p*q
            current = nxt
        for z, weight in current.items():
            summed[z] += weight
    return sum(nearest[z]*mass for z, mass in summed.items()) / base**LANES


def main():
    prices = {r["slots"]: Fraction(r["numerator_us"], r["denominator"])
              for r in read("prices")}
    assert len(prices) == 68 and max(prices) == 2048
    nearest, cheapest = [Fraction(0)], [Fraction(0)]
    for z in range(1, max(prices)+1):
        slots = [w for w in prices if w >= z]
        nearest.append(prices[min(slots)])
        cheapest.append(min(prices[w] for w in slots))

    schedule = read("layouts")
    assert len(schedule) == 100 and all(r["priced_path_rows"] <= 100-r["t"] for r in schedule)
    vs = profiles(schedule)
    assert len(vs) == 5
    cost, width = minimum_bill(vs, cheapest)
    assert width == (1024, 512, 208)
    assert Fraction(40290) < cost < Fraction(40291)
    print("Original Merge. Minimum total widths by round", width)
    print("Lower bound in ms", float(cost/1000))

    rows = defaultdict(dict)
    for r in read("rounds"):
        assert r["denominator"] == (1 << 39)
        assert 0 <= r["lower"] <= r["upper"] <= r["denominator"]
        assert r["width"] not in rows[r["round"]]
        rows[r["round"]][r["width"]] = r["lower"], r["upper"]
    upper = expected_upper(rows, nearest)
    rounded_ns = ceil(upper*1000)
    assert rounded_ns == 36_433_233
    assert 1000*cost > rounded_ns
    print("Repriced path. Upper bound on mean charge in ms", rounded_ns/1e6)
    print("The 16-lane price comparison holds.")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Please enable assertions.")
    main()
