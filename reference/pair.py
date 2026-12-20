"""One-step Pair (Section 2) with the correction sampler in Appendix A.

It uses only standard normal CDF, standard normal quantile, elementary
functions and uniforms. The marked ranks are implicit. A fresh axial
correction uses a uniformly efficient rejection envelope. For testing,
the output also contains the winning *attempt* and the trial count.

Arrays z are of shape [batch,k] and d is a nonnegative [batch] vector.
This implementation uses floating-point arithmetic. It is not a sampler
with guarantees for every possible rounded input.
"""

from math import log

import numpy as np
from scipy.special import log_ndtr, ndtr, ndtri_exp


def difference(z, d, k):
    # A(z) = Phi(z-d)-Phi(z)^K. Use complementary tails when applicable.
    v = k * log_ndtr(z)
    return np.where(z > d / 2, -np.expm1(v) - ndtr(d - z), ndtr(z - d) - np.exp(v))


def branch(z, d, k):
    p = d * (z - d * 0.5)
    q = log(float(k)) + (k - 1) * log_ndtr(z)
    a = difference(z, d, k)
    return a, p - q


def exchange(z, d, k, u, a, s):
    # thresh = (T/K)^(1/(k-1)), evaluated in logarithms.
    # T/h = 1+(exp(s)-1)/u. For s<0, a nonpositive T always swaps.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        # For an extremely low rank h can be exponentially smaller than
        # r. Never form r/h for a large positive log ratio.
        v = np.expm1(np.minimum(s, 1.0))
        t = np.log1p(v / u)
        y = log_ndtr(z) + t / (k - 1)
        alt = (
            d * (z - 0.5 * d)
            - log(float(k))
            - np.log(u)
            + np.log1p(-(1.0 - u) * np.exp(-np.maximum(1.0, s)))
        )
        y = np.where(s > 1.0, alt / (k - 1), y)
        out = (v <= -u) | (y >= 0) | (u == 0)
        x = ndtri_exp(np.where(out, -1.0, y))
    return (a > 0) & (s != 0) & (out | (difference(x, d, k) < a))


def select(z, d, marks):
    """Choose a slot by implicit marks and return log(target / selected density).

    z and marks have shape [batch, K]. Use independent U[0,1) marks.
    d gives one standardized displacement per batch member.
    """
    z = np.asarray(z, dtype=float)
    marks = np.asarray(marks, dtype=float)
    if z.ndim != 2 or min(z.shape) < 1 or marks.shape != z.shape:
        raise ValueError(
            "Expected scores and marks of the same nonempty [batch, K] shape"
        )
    d = np.broadcast_to(np.asarray(d, dtype=float), (z.shape[0],))
    n, k = z.shape
    if not (
        np.isfinite(z).all()
        and np.isfinite(d).all()
        and np.all(d >= 0)
        and np.all((marks >= 0) & (marks < 1))
    ):
        raise ValueError(
            "Need finite scores, nonnegative finite displacements and marks in [0,1)"
        )
    if k == 1:
        return np.zeros(n, dtype=np.int64), d * (z[:, 0] - 0.5 * d)
    # If any A<=0 the high original wins without any inversions.
    idx = np.argmax(z, axis=1)
    mx = z[np.arange(n), idx]
    ah, sh = branch(mx, d, k)
    idx[d == 0] = 0
    eligible = (d > 0) & (ah > 0)
    if eligible.any():
        x = z[eligible]
        dist = d[eligible, None]
        val, s = branch(x, dist, k)
        flip = exchange(x, dist, k, marks[eligible], val, s)
        high = (s <= 0) ^ flip
        idx[eligible] = np.where(
            np.any(high, axis=1), np.where(high, val, np.inf).argmin(1), val.argmax(1)
        )
    # On the positive excursion the selected density equals the target.
    return idx, np.where((d == 0) | eligible, 0.0, sh)


def pick(z, d, marks, keep):
    """Select, then verify with an independent uniform coin for each list."""
    idx, ratio = select(z, d, marks)
    keep = np.asarray(keep, dtype=float)
    if keep.shape != idx.shape or not np.all((keep >= 0) & (keep < 1)):
        raise ValueError("Expected one uniform acceptance coin per list")
    with np.errstate(divide="ignore"):
        return idx, np.log(keep) < ratio


def envelope(d, k):
    if k < 2 or not np.all(np.isfinite(d) & (d > 0)):
        raise ValueError("The residual sampler needs K >= 2 and positive finite shifts")
    x = log(float(k)) / d + 0.5 * d
    mu = x - d
    c = np.maximum(1.0, mu)
    gap = np.minimum(1.5 / c, log(4.0 / 3.0) / d)
    gap = np.minimum(gap, -(k - 1) * log_ndtr(x - gap) / d)
    return x, mu, c, gap


def refresh(d, k, gen):
    """Draw the missing right tail for rejected lists and count proposals."""
    # Use t as a distance from a lower bound on the desired support.
    # Compute d*(y-x) in shifted coordinates for extremely rare misses.
    d = np.asarray(d, dtype=float)
    if d.ndim != 1:
        raise ValueError("Expected a vector of displacements")
    x, mu, c, gap = envelope(d, k)
    if not np.isfinite(x).all():
        raise ArithmeticError("Displacement too small for the floating-point envelope")
    out = np.empty_like(x)
    num = np.zeros(len(d), dtype=np.int64)
    active = np.arange(len(d))
    while len(active):
        j = active
        num[j] += 1
        e = gen.exponential(size=len(j))
        gamma = d[j] <= c[j]
        e[gamma] += gen.exponential(size=int(gamma.sum()))
        t = e / c[j]
        unrestricted = mu[j] < 0
        off = t - gap[j]
        off[unrestricted] = (
            gen.normal(size=int(unrestricted.sum())) - mu[j][unrestricted]
        )
        y = x[j] + off
        # g(y)=log(r/h), q(y)=1-exp(-g). For the truncated envelope
        # distinguish the right branch using the sign of the crossing.
        g = d[j] * off - (k - 1) * log_ndtr(y)
        D = np.where(gamma, d[j] * t, 1.0)
        val = -np.expm1(-np.maximum(0.0, g))
        ratio = (
            np.exp(-0.5 * (off - (c[j] - mu[j])) ** 2) * val / np.maximum(D, 1.0e-300)
        )
        ratio = np.where(unrestricted, val, ratio)
        # Using A<0 by log-CDF comparison also works in the far tails.
        # If off>=0 the point already exceeds the right critical point.
        good = (off >= 0) | (log_ndtr(y - d[j]) < k * log_ndtr(y))
        if not np.all((~good) | (ratio <= 1.0 + 2.0e-10)):
            raise ArithmeticError(
                "Residual envelope violated in floating-point arithmetic"
            )
        if np.any(num[j] > 4096):
            raise ArithmeticError("Check the input scale and the uniform generator")
        take = good & (gen.random(len(j)) < ratio)
        out[j[take]] = y[take]
        active = j[~take]
    return out, num


def sample(z, d, gen):
    """Return winning indices, hit mask, final axial scores and tail trial counts."""
    z = np.asarray(z, dtype=float)
    if z.ndim != 2:
        raise ValueError("Expected [batch, K] proposal scores")
    d = np.broadcast_to(np.asarray(d, dtype=float), (len(z),))
    i, h = pick(z, d, gen.random(z.shape), gen.random(len(z)))
    a = z[np.arange(len(z)), i].copy()
    n = np.zeros_like(i)
    if z.shape[1] == 1:
        a[~h] = d[~h] - a[~h]
    elif (~h).any():
        a[~h], n[~h] = refresh(d[~h], z.shape[1], gen)
    return i, h, a, n


def verify(q, p, sigma, draws, gen):
    """Verify Gaussian draws with a common isotropic covariance per request.

    q and p are proposal and target means with shape [batch, dimension].
    sigma has shape [batch]. draws must be independent proposal samples
    of shape [batch, K, dimension]. gen is a NumPy Generator.
    Returns (hit mask, winning indices, output states, tail trial counts).
    """
    q, p, sigma, draws = (np.asarray(a, dtype=float) for a in (q, p, sigma, draws))
    if draws.ndim != 3 or min(draws.shape) < 1:
        raise ValueError(
            "Expected nonempty proposal lists of shape [batch, K, dimension]"
        )
    n, _k, dim = draws.shape
    if not (
        p.shape == q.shape == (n, dim)
        and sigma.shape == (n,)
        and np.all(sigma > 0)
        and all(np.isfinite(a).all() for a in (q, p, sigma, draws))
    ):
        raise ValueError(
            "Check shapes, finite inputs and strictly positive standard deviations"
        )
    v = (p - q) / sigma[:, None]
    d = np.linalg.norm(v, axis=1)
    e = v / np.where(d == 0, 1.0, d)[:, None]
    z = np.einsum("nkd,nd->nk", draws - q[:, None, :], e) / sigma[:, None]
    i, h, y, cost = sample(z, d, gen)
    ix = np.arange(n), i
    return h, i, draws[ix] + e * ((y - z[ix]) * sigma)[:, None], cost
