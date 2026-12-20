"""Independent numerical checks on Pair and the two-arm simulation."""

import math
import unittest

import numpy as np
from scipy.optimize import brentq
from scipy.special import log_ndtr, ndtr

from . import pair
from .two_steps import simulate


def minimum_miss(d, k):
    """Right density crossing followed by the CDF gap (Theorem 1)."""
    if d == 0:
        return 0.0
    if k == 1:
        return 2 * ndtr(d / 2) - 1

    def slope(z):
        return d * (z - d / 2) - math.log(k) - (k - 1) * log_ndtr(z)

    # This grid brackets the last root for the test cases below.
    points = np.linspace(-12, 20, 2001)
    left = points[slope(points) < 0][-1]
    beta = brentq(slope, left, 21)
    return ndtr(beta) ** k - ndtr(beta - d)


class TestVerification(unittest.TestCase):
    def test_hit_and_target(self):
        # Hit rate, residual law and covariance for an oblique shift.
        rng = np.random.default_rng(92315)
        n = 25_000
        q = np.broadcast_to([1.0, -2.0], (n, 2))
        sigma = np.full(n, 0.75)
        unit = np.array([0.6, 0.8])
        for k, d in [
            (1, 0.0),
            (2, 0.0),
            (1, 1.0),
            (2, 0.25),
            (2, 1.0),
            (4, 2.0),
            (8, 3.0),
        ]:
            with self.subTest(k=k, d=d):
                p = q + d * sigma[:, None] * unit
                offers = q[:, None] + rng.normal(size=(n, k, 2)) * sigma[:, None, None]
                hit, index, values, trials = pair.verify(q, p, sigma, offers, rng)
                candidates = offers[np.arange(n), index]
                np.testing.assert_array_equal(values[hit], candidates[hit])
                if d == 0:
                    self.assertTrue(hit.all() and (index == 0).all())
                if k > 1:
                    np.testing.assert_array_equal(trials > 0, ~hit)
                miss = minimum_miss(d, k)
                se = math.sqrt(miss * (1 - miss) / n)
                self.assertLessEqual(abs((~hit).mean() - miss), 6 * se + 1 / n)
                z = (values - p) / sigma[:, None]
                np.testing.assert_allclose(z.mean(0), 0.0, atol=6 / math.sqrt(n))
                np.testing.assert_allclose(
                    np.cov(z.T), np.eye(2), atol=9 / math.sqrt(n)
                )
                np.testing.assert_allclose((z < 0).mean(0), 0.5, atol=3 / math.sqrt(n))

    def test_shapes_and_signs(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            pair.sample(np.ones((5, 0)), 1.0, rng)
        with self.assertRaises(ValueError):
            pair.sample(np.ones((2, 3)), -1.0, rng)
        with self.assertRaises(ValueError):
            pair.sample(np.array([[np.nan, 0]]), 1.0, rng)
        with self.assertRaises(ValueError):
            pair.verify([[0]], [[1]], [0], [[[1]]], rng)

    def test_two_steps(self):
        # Independent expectations obtained by quadrature in paper/anc/reproduce.py.
        means = {
            0.25: {"Pair": [0.9997, 0.6170], "Merge": [0.9741, 0.7261]},
            1.0: {"Pair": [0.7920, 0.5378], "Merge": [0.7440, 0.5577]},
        }
        n = 100_000
        for d, methods in means.items():
            observed = simulate(d, n, 7135)
            for name, rates in methods.items():
                with self.subTest(d=d, method=name):
                    hit, states = observed[name]
                    self.assertFalse((hit[:, 1] & ~hit[:, 0]).any())
                    np.testing.assert_allclose(
                        hit.mean(0), rates, atol=3 / math.sqrt(n) + 0.00005
                    )
                    np.testing.assert_allclose(
                        states.mean(0), [d, 1.0], atol=6 / math.sqrt(n)
                    )
                    np.testing.assert_allclose(
                        np.cov(states.T), np.eye(2), atol=9 / math.sqrt(n)
                    )
            gap = observed["Merge"][0].sum(1).mean() - observed["Pair"][0].sum(1).mean()
            self.assertGreater(gap if d == 0.25 else -gap, 0.01)

    def test_equal_means(self):
        # Identical first distributions eliminate all first-edge corrections.
        for hits, _ in simulate(0.0, 1000, 9251).values():
            self.assertTrue(hits[:, 0].all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
