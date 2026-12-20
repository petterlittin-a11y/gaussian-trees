"""Reproduce the main tables from the accompanying paired measurements.

Usage: python reproduce.py
Only NumPy and the Python standard library are needed. All intervals condition
on the observed tasks, fits and hardware sessions. No models are executed.
"""
import csv
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPS = 20_000


def load(name):
    with (HERE / (name + ".csv")).open(encoding="ascii", newline="") as source:
        return list(csv.DictReader(source))


def matrix(rows, columns):
    return np.asarray([[float(row[c]) for c in columns.split()] for row in rows])


def bootstrap_means(x, seed):
    """Same resampling indices for every column. Original estimate in row 0."""
    n = len(x)
    result = np.empty((REPS + 1, x.shape[1]))
    result[0] = x.mean(axis=0)
    rng = np.random.default_rng(seed)
    for start in range(1, REPS + 1, 256):
        block = result[start:start + 256]
        w = rng.multinomial(n, np.full(n, 1 / n), size=len(block))
        block[:] = (w / n) @ x
    return result


def interval(sample, family=1):
    q = 0.025 / family
    return np.r_[sample[0], np.quantile(sample[1:], (q, 1 - q))]


def show(name, estimates, digits=3):
    print(f"{name:28s}", " ".join(f"{v:.{digits}f}" for v in estimates))


def check(values, expected, decimals):
    np.testing.assert_allclose(np.round(values, decimals), expected, atol=1e-9, rtol=0)



def two_steps():
    """Section 3.1. A numerical integration, independent of the analytic bounds."""
    from math import erfc, exp, log, pi, sqrt

    def cdf(x):
        return erfc(-x/sqrt(2))/2

    def root(fn, left, right):
        initial = fn(left) > 0
        assert initial != (fn(right) > 0)
        for _ in range(72):
            m = (left+right)/2
            if initial == (fn(m) > 0):
                left = m
            else:
                right = m
        return (left+right)/2

    def moment(x, j):
        # For Y2 drawn from N(1,1), this is the j-th moment of
        # min(1, exp(x) min(1, exp(0.5 - Y2))).
        t = max(0, x)
        return (exp(j*min(x, 0))*cdf(t-0.5)
                + exp(j*x+(j*j-j)/2)*cdf(0.5-j-t))

    nodes, weights = np.polynomial.legendre.leggauss(96)
    print("\nTwo branches    b1, b2, mean length for Pair then Merge")
    for d, expected in [(0.25, [.9997, .6170, 1.6167, .9741, .7261, 1.7002]),
                        (1., [.7920, .5378, 1.3298, .7440, .5577, 1.3017])]:
        beta = root(lambda z: d*z-d*d/2-log(2*cdf(z)), 0, 5)
        pivot = root(lambda z: cdf(z-d)-cdf(z)**2, -8, beta)
        cuts = sorted([d-11, d+11, beta, pivot, d/2])
        integral = np.zeros(4)
        for lo, hi in zip(cuts, cuts[1:]):
            for u, w in zip(nodes, weights):
                z = float((lo+hi+u*(hi-lo))/2)
                x = d*(d/2-z)
                y = 0 if z < pivot else x+log(2*cdf(z))
                a = exp(min(0, x))
                v = np.array([exp(min(0, y)), moment(y, 1), 2*a-a*a,
                              2*moment(x, 1)-moment(x, 2)])
                integral += v * (w*(hi-lo)/2*exp(-((z-d)**2)/2)/sqrt(2*pi))
        p1, p2, m1, m2 = integral
        result = [p1, p2, p1+p2, m1, m2, m1+m2]
        show(f"First displacement {d}", result, 4)
        check(result, expected, 4)


def recordings():
    visits = load("recordings")
    replay = load("replay")
    assert sum(int(r["visits"]) for r in visits) == 226_200
    assert sum(int(r["paths"]) for r in replay) == 18_096
    names = ("Chain", "Pair", "Race", "Merge")
    groups, resamples, local = [], [], []
    for task_id, task in enumerate(("Push-T", "Lift", "Can")):
        n = (32, 20, 20)[task_id]
        for fit in ("1", "2", "3"):
            cells = [r for r in visits if r["task"] == task and r["fit"] == fit]
            methods = []
            for name in names:
                rows = [r for r in cells if r["method"] == name]
                assert [int(r["unit"]) for r in rows] == list(range(1, n + 1))
                methods.append(matrix(rows, "ms calls reached first last rows"))
            x = np.stack(methods, axis=1)
            groups.append(x.mean(0))
            # The same clips occur across all three fits within a task.
            resamples.append(bootstrap_means(x[:, :, 0], 6741379 + task_id))
            z = [r for r in replay if r["task"] == task and r["fit"] == fit]
            local.append(matrix(z, "reached M_first P_first M_last P_last M_calls "
                                   "P_calls first_effect later_effect").mean(0))
    means = np.mean(groups, axis=0)
    b = np.stack(resamples)
    # Geometric mean of ratios across fits, not ratio of pooled means.
    ratios = np.exp(np.log(b / b[:, :, 3:4]).mean(axis=0))
    print("\nTable 1    ms, calls, mean rows, first (%), last (%)")
    for j, name in enumerate(names):
        ms, calls, parent, first, last, rows = means[j]
        stats = [ms, calls, rows]
        if parent:
            stats += [100 * first / parent, 100 * last / parent]
        show(name, stats, 4)
        if j != 3:
            show("  Time / Merge, 98.33%", interval(ratios[:, j], family=3))
    check(means[:, 0], [7.26, 7.42, 7.16, 6.93], 2)
    check(means[:, 1], [6.321, 6.056, 5.566, 5.572], 3)
    check(100 * means[1:, 3:5] / means[1:, 2:3],
          [[95.0, 23.7], [94.7, 31.2], [93.0, 31.1]], 1)
    check([interval(ratios[:, j], 3) for j in range(3)],
          [[1.046, 1.032, 1.059], [1.069, 1.056, 1.081], [1.032, 1.019, 1.046]], 3)
    u = np.mean(local, axis=0)
    check(100 * u[1:5] / u[0], [93.22, 94.92, 31.02, 23.17], 2)
    np.testing.assert_allclose(u[6] - u[5], u[7] + u[8], atol=1e-10, rtol=0)
    show("First M/P, last M/P (%)", 100 * u[1:5] / u[0], 2)
    show("First, later, sum (calls)", [u[7], u[8], u[7] + u[8]])


def simulator():
    rows = load("simulator")
    devices = load("devices")
    estimates = []
    print("\nTable 2    one request, host time in ms")
    for j, task in enumerate(("PushT", "Can", "Square")):
        block = [r for r in rows if r["task"] == task]
        x = matrix(block, "serial step_cold step_fitted block_cold chain merge")
        if task == "PushT":
            v = x.mean(0)
            show("Six single-request means", v, 2)
            check(v, [78.77, 8.99, 7.28, 7.74, 6.39, 6.13], 2)
            show("Branching share (%)", [100 * (v[4]-v[5]) / (v[0]-v[5])], 4)
        b = bootstrap_means(x[:, 4:6], 9921518 + j)
        ratio = b[:, 0] / b[:, 1]
        estimates.append(ratio)
        gain = 100 * (interval(ratio) - 1)
        show(task + " speed gain, 95% (%)", gain)
        ref = [r for r in devices if r["study"] == "Simulation" and r["task"] == task]
        np.testing.assert_allclose(gain, matrix(ref, "gain_percent lower95 upper95")[0],
                                   rtol=0, atol=1e-8)
    pooled = 100 * (interval(np.exp(np.mean(np.log(estimates), axis=0)), 4) - 1)
    check(pooled, [0.85, -1.21, 2.99], 2)
    show("Pooled gain, 98.75% (%)", pooled, 2)

    print("\nTable 2    packs of 16, ms and launches")
    rows = load("packs")
    assert [(int(r["group"]), int(r["pass"])) for r in rows] == [
        (i, j) for i in range(1, 65) for j in range(1, 17)]
    x = matrix(rows, "serial chain merge share priced")
    launches = matrix(rows, "launch_serial launch_chain launch_merge launch_share launch_priced")
    show("Pack means", x.mean(0), 2)
    show("Pack launches", launches.mean(0), 2)
    check(x.mean(0), [110.74, 72.67, 77.77, 65.65, 65.59], 2)
    check(launches.mean(0), [100, 6.32, 5.74, 11.40, 11.09], 2)
    tail = np.quantile(x[:, (2, 4)], 0.99, axis=0)
    show("Merge, repriced p99 (ms)", tail, 2)
    check(tail, [127.70, 150.26], 2)
    means = bootstrap_means(x.reshape(64, 16, -1).mean(1), 318090541)
    ratio = interval(means[:, 3] / means[:, 4], family=4)
    show("Share / priced, 98.75%", ratio)
    check(ratio, [1.001, 0.970, 1.033], 3)


def concurrency():
    rows = load("concurrency")
    ratios = []
    print("\nFigure 3    predicted gain, measured gain, 95% interval in percent")
    for size in (1, 2, 4, 8, 16):
        group = [r for r in rows if int(r["B"]) == size]
        assert [int(r["group"]) for r in group] == list(range(1, 65))
        s = bootstrap_means(matrix(group, "chain merge"), 459736555)
        ratios.append(s[:, 0] / s[:, 1])
        q, v = matrix(group, "price_chain price_merge")[0]
        show(f"B = {size}", 100 * (np.r_[q/v, interval(ratios[-1])] - 1))
    diff = interval(ratios[0] / ratios[-1], 2)
    show("Ratio of ratios, 97.5%", diff)
    check(diff, [1.104, 1.042, 1.172], 3)


def transfer():
    rows = load("transfer")
    x = matrix(load("forecast"), "cost_ms path transferred_merge local_merge")
    predictions = x[:, 0] @ x[:, 1:]
    print("\nTable 3    Path, Merge, predicted and measured gap in ms, ratio, 95% interval")
    rng = np.random.default_rng(8184153396363)
    indices = rng.integers(0, 56, (REPS, 56))
    for j, profile in enumerate(("transferred", "local")):
        data = []
        for method in ("path", "merge"):
            a = [r for r in rows if r["schedule"] == profile + "_" + method]
            assert [int(r["group"]) for r in a] == list(range(1, 57))
            assert all(int(r["visits"]) == 32 for r in a)
            data.append(np.asarray([int(r["sum_ns"]) for r in a], dtype=np.int64))
        p, m = data
        pm, mm = p.mean()/32e6, m.mean()/32e6
        gap = predictions[j+1] - predictions[0]
        ratios = np.r_[pm/mm, p[indices].sum(1) / m[indices].sum(1)]
        show(profile, np.r_[pm, mm, gap, mm-pm, interval(ratios)])
        check([pm, mm, gap, mm-pm], [[92.27, 103.38, 12.92, 11.11],
                                     [92.28, 90.25, -2.35, -2.03]][j], 2)
        check(interval(ratios), [[0.893, 0.882, 0.903], [1.022, 1.007, 1.037]][j], 3)
    show("128 rows, break-even (ms)", [x[-1, 0], x[-1, 0] -
                                       (predictions[1]-predictions[0])/x[-1, 2]], 2)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Please enable assertions.")
    two_steps()
    recordings()
    simulator()
    concurrency()
    transfer()
    print("\nAll main-table checks passed.")
