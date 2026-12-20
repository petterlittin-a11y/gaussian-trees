"""Price a small layout menu from ordinary, fully serial sample paths.

All arrays are host-side. No fitting of model parameters. This module is
optional. A fixed short path needs no calibration set.
"""

from __future__ import annotations

import numpy as np


def _frontiers(n, widths, branches):
    """Unique layouts with at most the next priced row budget.

    A full path and one split at several fractions are available. Reuse the
    same candidates for equal remaining horizons. Prefix lengths count edges.
    """
    if n < 1:
        raise ValueError("Empty grid")
    layouts = {(0, 1, 0)}
    for w in widths:
        layouts.add((min(n, w) - 1, 1, 0))
        for k in branches:
            if k < 2:
                raise ValueError("At least two arms in a fork")
            for p in {
                0,
                max(0, min(n - 2, w - 1) - (w - 1) // 4),
                (min(n, w) - 1) // 2,
                (min(n, w) - 1) // 4,
                max(0, min(n - 2, w - 1) - k),
            }:
                h = min(n - p - 1, (w - 1 - p) // k)
                if h >= 1:
                    layouts.add((p, k, h))
    return tuple(sorted(layouts))


def _logratio(dyn, xs, ys, first, t, depth):
    # For an ordinary target innovation z, log(Q/P) equals
    # -z.g - ||g||^2/2 where g is target minus proposal in noise units.
    i = slice(t, t + depth)
    a, c, s = dyn[i].T[:, :, None, None]
    f = first if t == 0 else ys[t - 1]
    x, y = xs[i], ys[i]
    z = (xs[t + 1 : t + 1 + depth] - a * x - c * y) / s
    g = (c / s) * (y - f)
    return -np.einsum("tid,tid->ti", g, z + 0.5 * g)


def _survival(logs, spec):
    p, k, h = spec
    cumulative = np.vstack(
        (np.zeros((1, logs.shape[1])), np.cumsum(logs[: p + h], axis=0))
    )
    lp = np.minimum.accumulate(cumulative[: p + 1], axis=0)
    if h:
        u = np.minimum.accumulate(cumulative[p:] - cumulative[p], axis=0)[1:]
        with np.errstate(divide="ignore", over="ignore", under="ignore"):
            logf = np.log(-np.expm1(k * np.log1p(-np.exp(u))))
        logf = np.where(u < -50.0, u + np.log(k), logf)
        tail = np.minimum(lp[-1], cumulative[p] + logf)
        lp = np.vstack([lp, tail])
    return np.exp(lp[1:])


def choose(dynamics, records, prices, *, initial_guesses=None, branches=(2, 4)):
    """Return (layout, predicted mean price) from serial calibration draws.

    prices maps maximum widths to measured costs. Use the same rounding to
    the next larger width in production. Views and retained rows of a
    calibration draw must share the same observation. No future prediction
    is required at deployment. This greedy backward pass uses equal weights
    at restarts and is not a global optimizer.
    """
    dyn = np.asarray(dynamics, dtype=np.float64)
    widths = tuple(sorted(prices))
    branches = tuple(branches)
    if not all(isinstance(k, int) and 2 <= k <= 256 for k in branches):
        raise ValueError("Arm counts must be integers from 2 to 256")
    if (
        not widths
        or widths[0] != 1
        or widths[-1] > 256
        or not all(
            isinstance(k, int) and np.isfinite(prices[k]) and prices[k] > 0.0
            for k in widths
        )
    ):
        raise ValueError("Use positive prices including width one and up to width 256")
    count, n = len(records), len(dyn)
    if (
        count < 1
        or n < 1
        or dyn.shape != (n, 3)
        or not np.isfinite(dyn).all()
        or np.any(dyn[:-1, 2] <= 0.0)
        or dyn[-1, 2] < 0.0
    ):
        raise ValueError("Invalid chain or empty calibration bank")
    if not all(d.calls == n and d.rows == n and d.states is not None for d in records):
        raise ValueError("Use draws with path(n,1) and record=True")
    xs = np.stack([d.states for d in records], axis=1).reshape(n + 1, count, -1)
    ys = np.stack([d.prediction for d in records], axis=1).reshape(n, count, -1)
    first = (
        np.zeros_like(xs[0])
        if initial_guesses is None
        else np.asarray(initial_guesses, dtype=np.float64).reshape(count, -1)
    )
    if (
        xs.shape[1:] != first.shape
        or xs.shape[1:] != ys.shape[1:]
        or not all(np.isfinite(a).all() for a in (xs, ys, first))
    ):
        raise ValueError("Check dimensions and finiteness of calibration records")
    values = np.zeros((n + 1, count))
    best = [None] * n
    for t in range(n - 1, -1, -1):
        logs = _logratio(dyn, xs, ys, first, t, min(n - 1 - t, widths[-1] - 1))
        bound = np.inf
        for spec in _frontiers(n - t, widths, branches):
            p, k, h = spec
            charge = prices[next(w for w in widths if w >= 1 + p + k * h)]
            survival = _survival(logs, spec)
            d = values[t + 2 : t + 2 + p + h] - values[t + 1 : t + 1 + p + h]
            v = charge + values[t + 1] + np.einsum("ij,ij->j", survival, d)
            score = v.mean()
            if score < bound:
                best[t], values[t], bound = spec, v, score
    if not (np.isfinite(values).all() and np.all(values[:-1] > 0)):
        raise ArithmeticError("Invalid price, verify calibration inputs")
    return tuple(best), float(values[0].mean())
