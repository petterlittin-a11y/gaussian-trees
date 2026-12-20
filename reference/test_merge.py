"""Independent recursion, edge cases, and law checks. NumPy only."""

import math
import sys

import numpy as np

from .merge import Sampler, _join, _resolve, fan, path


def recursive(parent, ll, u):
    kids = {j: [] for j in range(len(parent))}
    for j, a in enumerate(parent):
        if j:
            kids[a].append(j)
    leaves = {j for j, v in kids.items() if not v}
    marks = dict(zip(sorted(leaves), u, strict=True))

    def travel(j):
        if j in leaves:
            return math.exp(marks[j]), j, -1
        allchoices = []
        for q in kids[j]:
            key, a, b = travel(q)
            ratio = math.exp(ll[q - 1])
            if key < ratio:
                allchoices.append((key / ratio, a, b))
            else:
                allchoices.append((key, j, q))
        key, a, b = min(allchoices, key=lambda r: r[0])
        return 1.0 - (1.0 - key) ** len(allchoices), a, b

    return travel(0)[1:]


def designs():
    rng = np.random.default_rng(220609)
    count = 0
    for k in (1, 2, 3, 11, 41):
        for p in (0, 1, 5):
            for h in (1, 2, 4):
                n = p + h + 1
                a = np.c_[
                    rng.uniform(0, 1, size=(n, 2)),
                    np.r_[rng.uniform(0.01, 0.5, n - 1), 0.0],
                ]
                b = Sampler(a, (2,), fan(n, p, k, h)).blocks[0]
                vals = rng.normal(size=(b.width + 1, 2))
                x = b.affine @ vals
                for j in range(1, b.width):
                    i = b.parent[j]
                    u, v, w = b.coef[i]
                    np.testing.assert_allclose(
                        x[j], u * x[i] + v * vals[1] + w * vals[1 + j], atol=1e-14
                    )
                for _ in range(64):
                    ll = rng.normal(size=b.width - 1)
                    u = -rng.standard_exponential(k)
                    our = _resolve(b.spec, ll, u)
                    ref = recursive(b.parent, ll, u)
                    assert our == ref, (our, ref, p, k, h)
                    count += 1
    assert abs(_join(-5000.0, 255) + 5000.0 - math.log(255)) < 1e-11
    assert abs(_join(-1.0e-10, 2) + 1.0e-20) < 1e-29
    print("BRANCH_LOCAL_OK", count)


def analytic(rows):
    n = 6
    dyn = np.array(
        [
            [0.6, 0.2, 0.4],
            [0.4, 0.5, 0.3],
            [0.4, 0.4, 0.5],
            [0.7, 0.6, 0.6],
            [0.5, 0.5, 0.3],
            [0.0, 1.0, 0.0],
        ]
    )
    gain = np.array([0.8, 0.3, -0.6, -0.8, 0.1, 1.1])
    shift = np.array([-0.1, 0.5, -0.7, 0.4, 0.2, 0.1])

    def clean(x, s):
        return x * gain[s, None] + shift[s, None]

    sam = Sampler(dyn, (1,), fan(n, 1, 3, 2))
    visit = 0
    archive = []
    for i in range(rows):
        d = sam.draw(clean, 555001 + i, record=True)
        archive.append(d.states[:, 0])
        visit += sum(st.corrected for st in d.trace)
        if i < 64:
            e = sam.draw(clean, 555001 + i)
            assert d.trace == e.trace and np.array_equal(d.value, e.value)
            np.testing.assert_allclose(d.prediction, clean(d.states[:-1], np.arange(n)))
    x = np.array(archive)
    y = x[:, :n] * gain + shift
    dy = x[:, 1:] - x[:, :n] * dyn[:, 0] - y * dyn[:, 1]
    assert np.max(np.abs(dy[:, -1])) == 0.0
    z = np.c_[x[:, 0], dy[:, : n - 1] / dyn[:-1, 2]]
    moments = np.max(np.abs(np.cov(z.T) - np.eye(n)))
    m = np.max(np.abs(z.mean(0)))
    tails = np.max(abs((z > 1.0).mean(0) - 0.158655254))
    assert visit > rows // 2
    assert (
        m < 6.0 / np.sqrt(rows)
        and moments < 9.0 / np.sqrt(rows)
        and tails < 3.0 / np.sqrt(rows)
    )
    print("BRANCH_LAW_OK", len(x), visit, m, moments, tails)


def structural():
    dyn = np.array(
        [[0.75, 0.25, 0.5], [0.5, 0.5, 0.4], [0.4, 0.6, 0.1], [0.0, 1.0, 0.0]]
    )

    def same(x, s):
        return np.full_like(x, 0.6)

    for plan in (fan(4, 0, 65, 3), path(4, 4), path(4, 1)):
        f = Sampler(dyn, (2, 2), plan)
        d = f.draw(same, 201, forecast=np.full((2, 2), 0.6), record=True)
        assert d.calls == (4 if plan == path(4, 1) else 1)
        assert not any(a.corrected for a in d.trace)
        assert np.array_equal(d.value, np.full((2, 2), 0.6))
    q = Sampler([[0.0, 1.0, 0.0]], (1, 1), path(1, 1))
    assert q.draw(same, 42).value.item() == 0.6
    for call in (
        lambda: Sampler(dyn, (2,), [(1, 1, 0)] * 4),
        lambda: Sampler(dyn, (1,), [(0, 2, 0)] * 4),
        lambda: Sampler([[0, 0, 0], [0, 0, 1]], (1,)),
        lambda: Sampler([[1, np.nan, 1]], (2,)),
        lambda: q.draw(same, 5, initial=np.zeros((2,))),
        lambda: q.draw(lambda x, t: x * np.nan, 6),
    ):
        try:
            call()
        except (ValueError, ArithmeticError):
            pass
        else:
            raise AssertionError("invalid input accepted")
    print("BRANCH_STRUCTURE_OK")


if __name__ == "__main__":
    structural()
    designs()
    analytic(100000 if "--full" in sys.argv else 5000)
