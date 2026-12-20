"""Gaussian block sampler, independent of the neural implementation.

A row of the chain is X[t+1] = a X[t] + c Y[t](X[t]) + s Z[t].
'clean' must give independent, deterministic evaluations of Y. Conditioning
is fixed for a request. Use only recorded observations or simulated data.
"""

import operator
from dataclasses import dataclass
from math import exp, expm1, log, log1p, prod
from typing import NamedTuple

import numpy as np


class Step(NamedTuple):
    start: int
    retained: int
    rows: int
    corrected: bool
    winner: int
    missed: int


@dataclass(frozen=True)
class Draw:
    value: np.ndarray
    trace: tuple
    states: np.ndarray | None
    prediction: np.ndarray | None

    @property
    def calls(self):
        return len(self.trace)

    @property
    def rows(self):
        return sum(x.rows for x in self.trace)


def path(n, width):
    """One path of at most width denoiser rows, counting its root."""
    n, width = operator.index(n), operator.index(width)
    if width < 1 or n < 1:
        raise ValueError("Positive number of transitions and width required")
    return tuple((min(width, n - t) - 1, 1, 0) for t in range(n))


def fan(n, prefix, branches, length):
    """Truncate a repeated prefix + fan layout at the clean endpoint."""
    n, p, k, h = map(operator.index, (n, prefix, branches, length))
    if min(n, k, h) < 1 or p < 0:
        raise ValueError("Invalid layout")
    if k == 1:
        return path(n, 1 + p + h)
    return tuple(
        (p, k, min(h, n - t - 1 - p)) if t + p + 1 < n else (n - t - 1, 1, 0)
        for t in range(n)
    )


def _join(v, k):
    """log(1-(1-exp(v))**k), retaining tiny probabilities."""
    if v >= 0.0:
        return 0.0
    if k == 1:
        return v
    if v < -50.0:
        return v + log(k)
    if v > -0.5:
        return log1p(-((-expm1(v)) ** k))
    return log(-expm1(k * log1p(-exp(v))))


def _resolve(plan, ll, log_u):
    # Row zero is the root. Other rows are numbered by depth then branch.
    # ll[j-1] is the log target/proposal ratio for child j.
    p, k, h = plan
    endpoint, missed = p, -1
    if h:
        best = float("inf")
        for b in range(k):
            j = p + 1 + b + (h - 1) * k
            w = j
            fail = -1
            u = float(log_u[b])
            for _ in range(h):
                parent = j - k if j > p + k else p
                f = float(ll[j - 1])
                if u < f:
                    u -= f
                else:
                    w, fail = parent, j
                j = parent
            if u < best:
                best, endpoint, missed = u, w, fail
        u = _join(best, k)
    else:
        u = float(log_u[0])
    for j in range(p, 0, -1):
        f = float(ll[j - 1])
        if u < f:
            u -= f
        else:
            endpoint, missed = j - 1, j
    return endpoint, missed


class _Block:
    """Rows of a lower triangular affine transform of independent noises."""

    def __init__(self, t, spec, dynamics):
        p, k, h = spec = tuple(map(operator.index, spec))
        m = 1 + p + k * h
        if (
            min(p, h) < 0
            or k < 1
            or (k == 1) != (h == 0)
            or t + p + h >= len(dynamics)
            or m > 256
        ):
            raise ValueError(f"Invalid or oversized layout {spec} at {t}")
        self.width, self.spec = m, spec
        parents = [-1] + list(range(p))
        depth = list(range(p + 1))
        for d in range(h):
            parents.extend(
                [p] * k if d == 0 else range(p + 1 + (d - 1) * k, p + 1 + d * k)
            )
            depth.extend([p + 1 + d] * k)
        self.t = t + np.asarray(depth)
        self.parent = np.asarray(parents)
        self.coef = dynamics[self.t]
        self.affine = mat = np.zeros((m, m + 1), dtype=np.float64)
        mat[0, 0] = 1.0
        for j in range(1, m):
            r = parents[j]
            a, c, s = self.coef[r]
            if s <= 0:
                raise ValueError("A proposed edge must have positive variance")
            mat[j] = a * mat[r]
            mat[j, 1] += c
            mat[j, j + 1] = s
        self.ratio = (self.coef[self.parent[1:], 1] / self.coef[self.parent[1:], 2])[
            :, None
        ]


class Sampler:
    """Small-state Gaussian Markov sampling with a fixed sequence of layouts.

    dynamics[t] is (a,c,s). layout[t] is (prefix edges, arms, arm edges).
    clean(x, indices) receives x shaped [rows,*shape] and step indices,
    beginning at zero. It returns clean predictions with the same shape.
    seed selects an entire request. No internal RNG state is shared.
    """

    def __init__(self, dynamics, shape, layout=None):
        dyn = np.array(dynamics, dtype=np.float64, copy=True)
        if (
            dyn.ndim != 2
            or dyn.shape[1] != 3
            or len(dyn) < 1
            or not np.isfinite(dyn).all()
        ):
            raise ValueError("Expected a finite, nonempty [steps,3] dynamics array")
        if (dyn[:, 2] < 0).any() or (dyn[:-1, 2] == 0).any():
            raise ValueError("Only the last transition may be deterministic")
        self.shape = tuple(map(operator.index, shape))
        if not self.shape or min(self.shape) < 1:
            raise ValueError("Empty state")
        self.size = prod(self.shape)
        self.n = len(dyn)
        if layout is None:
            layout = path(self.n, 16)
        if len(layout) != self.n:
            raise ValueError("A layout is required for each restart")
        self.blocks = tuple(_Block(t, s, dyn) for t, s in enumerate(layout))
        self.layout = tuple(b.spec for b in self.blocks)
        self.widths = tuple(sorted({b.width for b in self.blocks}))

    def _flat(self, value):
        a = np.asarray(value, dtype=np.float64)
        if a.shape != self.shape or not np.isfinite(a).all():
            raise ValueError(f"Expected a finite array of shape {self.shape}")
        return a.ravel().copy()

    def draw(self, clean, seed, *, forecast=None, initial=None, record=False):
        rng = np.random.default_rng(operator.index(seed))
        x = rng.standard_normal(self.size) if initial is None else self._flat(initial)
        f = np.zeros(self.size) if forecast is None else self._flat(forecast)
        xs = ys = None
        if record:
            xs = np.empty((self.n + 1, self.size))
            ys = np.empty((self.n, self.size))
            xs[0] = x
        trace = []
        t = 0
        while t < self.n:
            block = self.blocks[t]
            m = block.width
            # Draw one fresh Gaussian for the bonus, independent of the proposals.
            base = rng.standard_normal((m + 1, self.size))
            bonus = base[0].copy()
            base[0], base[1] = x, f
            states = block.affine @ base
            view = states.reshape((m,) + self.shape)
            view.setflags(write=False)
            pred = np.asarray(clean(view, block.t.copy()), dtype=np.float64)
            if pred.shape != view.shape or not np.isfinite(pred).all():
                raise ArithmeticError("Denoiser gave a bad shape or a nonfinite value")
            y = pred.reshape(m, self.size)
            if m > 1:
                g = block.ratio * (y[block.parent[1:]] - f)
                g2 = np.einsum("ij,ij->i", g, g)
                ll = np.einsum("ij,ij->i", g, base[2:]) - 0.5 * g2
                if not np.isfinite(ll).all():
                    raise ArithmeticError("Nonfinite log ratio")
                # Sampling the logarithm directly avoids underflow at zero.
                u = -rng.standard_exponential(block.spec[1])
                u[u == 0.0] = -np.finfo(np.float64).tiny
                j, miss = _resolve(block.spec, ll, u)
            else:
                j, miss = 0, -1
            a, c, s = block.coef[j]
            if miss >= 0:
                if block.parent[miss] != j or g2[miss - 1] <= 0.0:
                    raise ArithmeticError("Invalid reflection")
                x = states[miss] - (2.0 * ll[miss - 1] / g2[miss - 1]) * c * (y[j] - f)
            else:
                x = a * states[j] + c * y[j] + s * bonus
            if not np.isfinite(x).all():
                raise ArithmeticError("Nonfinite transition")
            f = y[j].copy()
            stop = int(block.t[j]) + 1
            if record:
                q = j
                for i in range(stop - 1, t - 1, -1):
                    xs[i] = states[q]
                    ys[i] = y[q]
                    q = block.parent[q]
                xs[stop] = x
            trace.append(Step(t, stop - t - 1, m, miss >= 0, j, miss))
            t = stop
        return Draw(
            x.reshape(self.shape),
            tuple(trace),
            None if xs is None else xs.reshape((self.n + 1,) + self.shape),
            None if ys is None else ys.reshape((self.n,) + self.shape),
        )
