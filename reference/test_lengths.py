"""Check the faster length menu against independent scalar enumeration."""

import numpy as np

from .calibrate import choose
from .lengths import _sweep, fit, prices_of_shapes, reachable
from .merge import Sampler, path


def slow(logs, v, prices, arms):
    n, b = logs.shape

    def evaluate(p, k, h):
        scores = []
        for j in range(b):
            mass = 1.0
            alive = 1.0
            out = 0.0
            for i in range(p):
                mass *= np.exp(logs[i, j])
                held = min(mass, alive)
                out += (alive - held) * v[i, j]
                alive = held
            cond = 1.0
            low = 1.0
            for l in range(h):
                cond *= np.exp(logs[p + l, j])
                low = min(low, cond)
                held = min(alive, mass * (1.0 - (1.0 - low) ** k))
                out += (alive - held) * v[p + l, j]
                alive = held
            price = min(c for a, c in prices.items() if a >= 1 + p + k * h)
            scores.append(price + out + alive * v[p + h, j])
        return np.array(scores)

    opts = {}
    for p in range(n + 1):
        opts[p, 1, 0] = evaluate(p, 1, 0)
        for k in arms:
            for h in range(1, 1 + min(n - p, (max(prices) - 1 - p) // k)):
                opts[p, k, h] = evaluate(p, k, h)
    return opts


def main():
    rng = np.random.default_rng(230011701)
    n = 0
    runs = 0
    for prices in ({1: 1.0}, {2: 1.0}, {9: 2.0}, {1: 1.0, 4: 4.0, 7: 3.5, 13: 8.0}):
        unit, _actual = prices_of_shapes(prices)
        for d in range(max(prices)):
            for arms in ((), (2, 3, 4, 5, 6, 7, 8)):
                for a in range(6):
                    logs = rng.normal(size=(d, 6)) * 2.0 if a else np.zeros((d, 6))
                    v = rng.uniform(2.0, 28.0, size=(d + 1, 6))
                    q, ans = _sweep(logs, v, unit, arms)
                    all_scores = slow(logs, v, prices, arms)
                    np.testing.assert_allclose(ans, all_scores[q], atol=1.0e-9)
                    assert np.isclose(
                        ans.mean(),
                        min(x.mean() for x in all_scores.values()),
                        atol=1.0e-9,
                    )
                    runs += 1
                    n += len(all_scores)
    d = np.array([[0.7, 0.3, 0.55]] * 12)
    a = Sampler(d, (3,), path(12, 1))

    def net(x, t):
        return 0.1 * np.sin(x)

    batch = [a.draw(net, j, record=True) for j in range(11)]
    serial, price = choose(d, batch, {1: 1.0})
    assert serial == path(len(d), 1) and price == len(d)
    constrained, price = choose(d, batch, {1: 1.0, 4: 1.1, 13: 1.2})
    assert 0 < price <= len(d)
    draw = Sampler(d, (3,), constrained).draw(net, 911)
    assert sum(s.retained + 1 for s in draw.trace) == len(d)
    sol, shapes, u = fit(d, batch, np.zeros((11, 3)), {1: 1.0, 4: 1.1, 13: 1.2})
    for t, scope in enumerate(reachable(sol, shapes)):
        assert shapes[t] in scope and 1 <= len(scope) <= 3
    assert np.isfinite(u) and 0.0 < u <= 12.0
    print("LENGTHS_VERIFIED", runs, n, round(u, 8))


if __name__ == "__main__":
    main()
