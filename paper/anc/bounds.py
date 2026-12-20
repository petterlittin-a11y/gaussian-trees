"""Interval checks for the Gaussian list budgets and two-step frontier.

Run python bounds.py to check the two examples, Figure 1c and Figure 2.
The optional argument "offers" or "frontier" selects just one figure.
Tested with python-flint 0.9.0 and NumPy 2.5.5 on Python 3.12.
All files are read relative to this script. Nothing is downloaded.
"""
import argparse
import csv
from fractions import Fraction
from math import comb, floor, log
from pathlib import Path

import numpy as np
from flint import arb as A, arb_mat, ctx

ROOT = Path(__file__).resolve().parent
ctx.prec = 224
ONE = A(1)
SQRT2 = A(2).sqrt()
DEN = (2 * A.pi()).sqrt()


def read(name):
    with (ROOT / (name + ".csv")).open(encoding="ascii", newline="") as src:
        return list(csv.DictReader(src))


def phi(z):
    return (-z*z/2).exp() / DEN


def cdf(z):
    return (-z/SQRT2).erfc()/2


def lower(x, scale):
    return int((scale*x).lower().floor().unique_fmpz())


def upper(x, scale):
    return int((scale*x).upper().ceil().unique_fmpz())


def pair(d, k):
    """Enclose the maximum of Phi(z)^k - Phi(z-d) at the right crossing."""
    if k == 1:
        return 2*cdf(d/2)-1

    def gap(z):
        return d*(z-d/2) - A(k).log() - (k-1)*cdf(z).log()

    hi = A(k).log()/d + d/2
    lo = next(A(i)/8 for i in range(-8, 65) if A(i)/8 < hi and gap(A(i)/8) < 0)
    assert gap(lo) < 0 < gap(hi)
    for _ in range(100):
        mid = (lo+hi)/2
        g = gap(mid)
        if g > 0:
            hi = mid
        else:
            assert g < 0
            lo = mid
    z = lo.union(hi)
    return cdf(z)**k - cdf(z-d)


def elementary_example():
    p = ONE - pair(ONE/4, 2)

    def moments(d):
        return 2*cdf(-d/2), cdf(-d/2) + (d*d).exp()*cdf(-3*d/2)

    a, b = moments(ONE/4)
    c, e = moments(ONE)
    first = 2*a-b
    lower_merge = first + 2*a*c-b*e
    assert A("0.9997025") < p < A("0.9997035")
    assert A("0.9741345") < first < A("0.9741355")
    assert lower_merge > A("1.6802") and 1+c < A("1.6171")
    print("Two branches. Early selection <=", float(1+c),
          "and Merge >=", float(lower_merge))
    for z, t in [("0.65", "1.2"), ("1.14", "1.6"), ("1.5", "1.9"), ("1.8", "2.15")]:
        assert phi(A(z)) > A(t)*cdf(-A(z))
    assert cdf(A("0.425")) < A(2)/3
    assert phi(A("0.425")) > phi(A(0))*ONE.exp()*cdf(A("-0.425"))
    assert cdf(-ONE)/phi(ONE)-cdf(A(-2))/phi(A(2)) > ONE/5


def merge(d, k):
    """Increase precision for the signed binomial sum."""
    with ctx.workprec(k + 224):
        return sum((-1)**i*comb(k, i)*(d*d*(i*(i-1)//2)).exp()
                   * (((2*i-1)*d/(2*A(2).sqrt())).erfc())/2
                   for i in range(k+1))


def tail_excess(x, d):
    if x.is_zero():
        return ONE
    z = x.log()/d
    return cdf(d/2-z) - x*cdf(-d/2-z)


def greedy(d, k):
    # s -> s + tail_excess(s) is increasing. Evaluate the endpoints
    # separately to avoid excessive widening over thousands of steps.
    lo = hi = A(0)
    for j in range(k):
        if j == k-1:
            before = tail_excess(hi, d)
        lo = (lo+tail_excess(lo, d)).lower()
        hi = (hi+tail_excess(hi, d)).upper()
        assert 0 < lo <= hi
    return before, tail_excess(lo, d)


def rank_lower(d, k, rows):
    """Lower bound at k-1, using one dual test against every pure rank."""
    n = k-1
    assert rows[0]["index"] == "left"
    test = [A(0)] * n
    prev = last = None
    for r in rows:
        y = A(int(r["numerator"])) / int(r["denominator"])
        assert int(r["K"]) == n and 0 <= y <= 1
        if prev is None:
            prev = y
            continue
        x = A(int(r["index"])) / int(r["index_scale"])
        assert last is None or x > last
        u, q = cdf(x), cdf(-x)
        target = cdf(x-d)
        pm = u**n
        right = A(0)
        odds = q/u
        for j in range(n, 0, -1):
            right += pm
            test[j-1] += (y-prev)*(right-target)
            pm *= (j*odds)/(n+1-j)
        assert (right+pm).contains(1)
        prev, last = y, x
    return min(v.lower() for v in test)


def rank_upper(d, k, rows):
    """Upper bound via interval Chebyshev interpolation in normal coordinates.

    For the entire density difference D, |D(x+iy)| is at most
    (1 + k max(w)) phi(0) exp(k y^2/2). This follows by integrating
    the complex Gaussian horizontally for both Phi and its complement.
    Cauchy's derivative estimate on a circle of radius sqrt(N/k) and
    the monic Chebyshev node product 2 (h/4)^N give the error below.
    The positive part of a polynomial is bounded above by the Bernstein
    polynomial with positive parts of its control coefficients.
    """
    weights = [Fraction(0)]*k
    for r in rows:
        j = int(r["index"])-1
        assert 0 <= j < k and weights[j] == 0 and int(r["K"]) == k
        weights[j] = Fraction(int(r["numerator"]), int(r["denominator"]))
    assert sum(weights) == 1 and min(weights) >= 0
    w = [A(t.numerator)/t.denominator for t in weights]
    nz = [(i, k*comb(k-1, i)*v) for i, v in enumerate(w) if v > 0]
    terms = [(j-i, v) for (i, v), (j, _) in zip(nz, nz[1:])][::-1]
    steps = set(h for h, v in terms)

    def density(z):
        u, q = cdf(z), cdf(-z)
        odds = u/q
        powers = {h: odds**h for h in steps}
        p = nz[-1][1]
        for h, v in terms:
            p = p*powers[h]+v
        return phi(z-d)-phi(z)*q**(k-1)*p*odds**nz[0][0]

    n = 24
    t = [((A(2*i+1)/(2*n)).cos_pi()+1)/2 for i in range(n)]
    inv = arb_mat([[comb(n-1, j)*u**j*(1-u)**(n-1-j)
                    for j in range(n)] for u in t]).inv()
    radius = (A(n)/k).sqrt()
    factor = (A(n)/2).exp()*(1+k*max(w))*2 / (DEN*(4*radius)**n)
    total = cdf(-7-d)+cdf(d-9)
    todo = [(A(i), A(i+1), 0) for i in range(-7, 9)]
    while todo:
        a, b, depth = todo.pop()
        assert depth < 40
        h = b-a
        error = factor*h**n
        if error < A("1e-10"):
            coeff = inv * arb_mat([[density(a+h*u)] for u in t])
            values = [coeff[i, 0] for i in range(n)]
            lo = h * (sum(values)/n-error).max(0)
            hi = h * sum((v+error).max(0) for v in values)/n
            assert not hi < lo
            if hi-lo < A("1e-11") + h*A("4e-10"):
                total += hi
                continue
        m = (a+b)/2
        todo.extend([(a, m, depth+1), (m, b, depth+1)])
    return total


def offers():
    """Verify each crossing independently of the printed decimal endpoints."""
    listed = read("offers")
    ranks = read("ranks")
    assert len(listed) == 28
    for r in listed:
        key, method = r["distance"], r["method"]
        d, k = A(key), int(r["K"])
        assert int(r["lower_before"])*100 > int(r["denominator"]) >= int(r["upper_at"])*100
        if method == "Pair":
            lo, hi = pair(d, k-1), pair(d, k)
        elif method == "Merge":
            lo, hi = merge(d, k-1), merge(d, k)
        elif method == "D-GRS":
            lo, hi = greedy(d, k)
        else:
            assert method == "Ranks"
            subset = [x for x in ranks if x["distance"] == key]
            lo = rank_lower(d, k, [x for x in subset if x["kind"] == "test"])
            hi = rank_upper(d, k, [x for x in subset if x["kind"] == "weight"])
        assert lo*100 > 1 >= hi*100, (key, method, lo, hi)
        print(f"{key:>4s} {method:6s} K={k:5d}     "
              f"bounds at K-1 and K (approx.) {float(lo):.12f}, {float(hi):.12f}", flush=True)


# The frontier instance has K=2, L=1 and both displacements equal to 1.
# The integer program uses arrays in decreasing order of density. Therefore
# each prefix sum below is a suffix sum in the notation of the paper.
WEIGHT, UTILITY = 1 << 37, 1 << 24
SCALE = WEIGHT * UTILITY


def price_program(weights, values, costs, first_offset, first_price, stop):
    assert int(values.min()) >= 0 and int(values.max()) <= UTILITY
    assert int(weights.min()) >= 0 and sum(map(int, weights)) <= 11 * WEIGHT // 10
    potential = np.zeros_like(weights)
    best = 0
    for j in range(first_price, stop):
        start = j - first_offset
        v = values[start:start+len(weights)]
        assert len(v) == len(weights)
        suffix = np.cumsum(v * weights)
        charge = costs[j-first_price]
        assert 0 <= charge <= SCALE and 0 <= best <= 11*SCALE//10
        # The empty suffix contributes the previous best.
        score = max(best, int(np.max(potential + suffix))) - charge
        np.maximum(potential, score-suffix, out=potential)
        best = max(score, best)
    return best


def enclose_frontier(loss, bins):
    o = A(2).log()
    b = ONE - pair(ONE, 2) - A(loss)
    assert 0 < b < 1
    # Locate the atom of the clipped first density.
    left, right = A(0), A(2)
    assert 1-tail_excess(left, ONE) < b < 1-tail_excess(right, ONE)
    for _ in range(46):
        mid = (left+right)/2
        value = 1-tail_excess(mid, ONE)
        if value < b:
            left = mid
        else:
            assert value > b
            right = mid
    first_price = floor(log((1-float(b))/2)*bins)-1
    first_cell = min(first_price, floor((-6.5-log(2))*bins)-1)
    assert 2*(A(first_price)/bins).exp() < 1-b

    def tail(i):
        x = o + A(i)/bins
        if x > right.log():
            return A(0)
        assert x < left.log()
        return cdf(ONE/2-x)-(1-b)

    moment = [tail(i) for i in range(first_cell, 1)]
    omitted = upper(b-moment[0], SCALE)
    assert 0 <= omitted < SCALE
    mass = [a-z for a, z in zip(moment, moment[1:])][::-1]
    low_w = np.array([max(0, lower(x, WEIGHT)) for x in mass], np.int64)
    high_w = np.array([max(0, upper(x, WEIGHT)) for x in mass], np.int64)
    assert np.all(high_w >= low_w)

    def utility(offset):
        x = A(offset)/bins
        r = x.exp()
        if offset >= 0:
            return cdf(ONE/2-x)-r*cdf(-ONE/2-x)
        return r*cdf(ONE/2+x)-cdf(-ONE/2+x)

    start = first_price - 1
    curve = [utility(i) for i in range(start, 2-first_cell)]
    # Costs at price points for the lower program and lower bounds on
    # full-cell costs for the upper program.
    point, cell = [], []
    for j in range(first_price, 1):
        u = 2*(A(j)/bins).exp()
        hu = 1-u+(u/2)**2
        penalty = hu-tail_excess(u, ONE)+1-b
        point.append(max(0, upper(hu.min(penalty), SCALE)))
        if j < 0:
            v = 2*(A(j+1)/bins).exp()
            hv = 1-v+(v/2)**2
            slope = u/2-cdf(ONE/2+v.log())
            cost = hv.min(penalty+slope.min(0)*(v-u))
            cell.append(max(0, lower(cost, SCALE)))

    indices = range(1, len(curve)-1)
    lo = np.array([max(0, lower(curve[i].min(curve[i-1]), UTILITY))
                   for i in indices], np.int64)
    hi = np.array([upper(curve[min(max(-start, i-1), i+1)], UTILITY)
                   for i in indices], np.int64)
    # Conservative tie repairs. On the left of the peak the table must
    # increase, and on the right it must decrease.
    peak = int(lo.argmax())
    lo[:peak+1] = np.minimum.accumulate(lo[peak::-1])[::-1]
    lo[peak:] = np.minimum.accumulate(lo[peak:])
    center = -start-1
    hi[:center+1] = np.maximum.accumulate(hi[:center+1])
    hi[center:] = np.maximum.accumulate(hi[center:][::-1])[::-1]
    for values, p in ((lo, peak), (hi, center)):
        assert np.all(np.diff(values[:p+1]) >= 0) and np.all(np.diff(values[p:]) <= 0)
    lower_loss = price_program(low_w, lo, point, start, first_price, 1)
    upper_loss = price_program(high_w, hi, cell, start, first_price, 0) + omitted
    assert 0 <= lower_loss <= upper_loss
    return [lower(b, SCALE), upper(b, SCALE),
            lower(b, SCALE)-upper_loss, upper(b, SCALE)-lower_loss,
            lower(2*b, SCALE)-upper_loss, upper(2*b, SCALE)-lower_loss]


def frontier():
    data = read("frontier")
    checked = {}
    for r in data:
        assert int(r["K"]) == 2 and float(r["d"]) == float(r["e"]) == 1
        assert int(r["den"]) == SCALE and int(r["bins"]) == 4096
        eta = r["delta"]
        with ctx.workprec(160):
            result = enclose_frontier(eta, int(r["bins"]))
        archived = [int(r[c]) for c in ("first_lo", "first_hi", "second_lo",
                                        "second_hi", "joint_lo", "joint_hi")]
        assert result == archived, (eta, result, archived)
        checked[Fraction(eta)] = result[-2:]
        print(f"eta={eta:8s}  length in [{result[-2]/SCALE:.10f}, "
              f"{result[-1]/SCALE:.10f}] (approx.)", flush=True)
    assert len(checked) == 22
    a, b = checked[0], checked[Fraction("0.001")]
    assert (b[0]-a[1])*1_000_000 > 663*SCALE
    assert (b[1]-a[0])*1_000_000 < 864*SCALE


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Please enable assertions.")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("offers", "frontier", "all"), nargs="?", default="all")
    args = parser.parse_args()
    elementary_example()
    if args.part != "frontier":
        offers()
    if args.part != "offers":
        frontier()
    print("Completed all selected interval checks.")
