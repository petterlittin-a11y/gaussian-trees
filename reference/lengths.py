"""Price every one-fork length for a fixed set of graph sizes, using NumPy.

A plan is for the stochastic prefix only. Apply a single, common deterministic
readout to the resulting state. Costs must cover the graph size even at a
short restart. Changing graph sizes may change the floating-point field.
"""

from __future__ import annotations

import numpy as np

from .calibrate import _logratio, _survival


def prices_of_shapes(prices):
    """For each positive logical width, price the cheapest graph covering it."""
    if not prices or not all(
        isinstance(w, int) and 1 <= w <= 256 and np.isfinite(v) and v > 0
        for w, v in prices.items()
    ):
        raise ValueError("Use a finite, positive graph price for widths from 1 to 256")
    a = [
        min((p, w) for w, p in prices.items() if w >= m)
        for m in range(1, max(prices) + 1)
    ]
    return np.array([np.inf] + [float(x[0]) for x in a]), np.array(
        [0] + [x[1] for x in a]
    )


def _sweep(logs, later, unit, branches):
    """Find the best layout for one restart. later[0] follows a one-row call."""
    n = len(logs)
    change = np.diff(later, axis=0)
    cum = np.vstack([np.zeros_like(later[:1]), np.cumsum(logs, axis=0)])
    low = np.minimum.accumulate(cum, axis=0)
    stay = np.exp(low[1:])
    base = np.r_[
        later[0].mean(), np.mean(later[0] + np.cumsum(stay * change, axis=0), axis=1)
    ]
    prices = base + unit[1 : n + 2]
    j = int(prices.argmin())
    score, choice = prices[j], (j, 1, 0)
    budget = len(unit) - 2
    if branches:
        for p in range(min(n, budget - min(branches) + 1)):
            hmax = min(n - p, (budget - p) // min(branches))
            if hmax <= 0:
                break
            tail = np.minimum.accumulate(cum[p : p + 1 + hmax], axis=0)[1:] - cum[p]
            # All arm lengths use prefixes of the same survival array.
            with np.errstate(over="ignore", under="ignore", divide="ignore"):
                rest = np.log1p(-np.exp(tail))
                for k in branches:
                    m = min(n - p, (budget - p) // k)
                    if m < 1:
                        break
                    logjoin = np.log(-np.expm1(k * rest[:m]))
                    logjoin = np.where(tail[:m] < -50.0, tail[:m] + np.log(k), logjoin)
                    wet = np.exp(np.minimum(low[p], cum[p] + logjoin))
                    extra = np.cumsum(np.mean(wet * change[p : p + m], axis=1))
                    trial = base[p] + extra + unit[p + 1 + k : p + 1 + k * (m + 1) : k]
                    j = int(trial.argmin())
                    if trial[j] < score:
                        score, choice = trial[j], (p, k, j + 1)
    p, k, h = choice
    v = (
        unit[p + 1 + k * h]
        + later[0]
        + np.einsum("ij,ij->j", _survival(logs, choice), change[: p + h])
    )
    if not np.allclose(v.mean(), score, atol=1.0e-9, rtol=1.0e-11):
        raise ArithmeticError("Layout scoring disagreement")
    return choice, v


def fit(dynamics, records, initial, prices, branches=range(2, 9)):
    """Return (schedule, graph widths, estimated price) from serial traces.

    Shape keys and arm counts are integers. Values are the per-invocation
    measured prices. For a single fixed graph, pass just one key. For a
    path-only menu, pass an empty sequence of arm counts. Time prices do
    not change the acceptance test or the final deterministic map.
    """
    unit, padded = prices_of_shapes(prices)
    ks = tuple(sorted(set(branches)))
    if any(not isinstance(k, int) or not 2 <= k <= 256 for k in ks):
        raise ValueError("Invalid arm count")
    d = np.asarray(dynamics, dtype=np.float64)
    n = len(d)
    b = len(records)
    if n < 1 or d.shape != (n, 3) or not np.isfinite(d).all() or np.any(d[:, 2] <= 0):
        raise ValueError("Use the positive variance prefix only")
    if not b or not all(
        r.calls == r.rows == n and r.states is not None for r in records
    ):
        raise ValueError("Use serial one-row records for the full stochastic prefix")
    xs = np.stack([r.states for r in records], axis=1).reshape(n + 1, b, -1)
    ys = np.stack([r.prediction for r in records], axis=1).reshape(n, b, -1)
    first = np.asarray(initial, dtype=np.float64).reshape(b, -1)
    if (
        ys.shape[1:] != xs.shape[1:]
        or first.shape != xs.shape[1:]
        or not all(np.isfinite(x).all() for x in (xs, ys, first))
    ):
        raise ValueError("Bad trace dimensions or values")
    best = [None] * n
    shapes = [0] * n
    v = np.zeros((n + 1, b))
    for t in range(n - 1, -1, -1):
        depth = min(n - t - 1, max(prices) - 1)
        ll = _logratio(d, xs, ys, first, t, depth)
        best[t], v[t] = _sweep(ll, v[t + 1 : t + depth + 2], unit, ks)
        p, k, h = best[t]
        shapes[t] = int(padded[1 + p + k * h])
    if not np.isfinite(v).all() or (v[:-1] <= 0).any():
        raise ArithmeticError("Invalid calibration")
    return tuple(best), tuple(shapes), float(v[0].mean())


def reachable(layout, widths):
    """An upper set of possible graph sizes at every transition, by support."""
    if len(widths) != len(layout) or not widths:
        raise ValueError("Empty or mismatched schedule")
    options = [set() for _ in widths]
    for t, ((p, k, h), w) in enumerate(zip(layout, widths)):
        if (
            p < 0
            or h < 0
            or k < 1
            or (k == 1) != (h == 0)
            or not p + 1 + k * h <= w <= 256
            or t + p + h >= len(layout)
        ):
            raise ValueError("Illegal schedule")
        for j in range(t, t + 1 + p + h):
            options[j].add(w)
    return tuple(tuple(sorted(x)) for x in options)
