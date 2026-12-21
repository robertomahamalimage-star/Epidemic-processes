"""Analytical checks for the alternating Galton–Watson simulation."""

import math
import unittest

import numpy as np

from laboratorio8 import HORIZON_TOLERANCE, simulate_extinction, theoretical_reference


class ExtinctionTests(unittest.TestCase):
    def test_critical_cycle_has_certain_extinction(self):
        n, by_n, limit = theoretical_reference(1.5, 2 / 3)
        self.assertEqual(limit, 1)
        self.assertEqual(n % 2, 0)
        self.assertLessEqual(limit - by_n, HORIZON_TOLERANCE)
        # The previous even generation must still be outside the tolerance.
        previous = 0.0
        for _ in range(n // 2 - 1):
            previous = math.exp(1.5 * (math.exp((2 / 3) * (previous - 1)) - 1))
        self.assertGreater(limit - previous, HORIZON_TOLERANCE)

    def test_supercritical_limit_is_the_smaller_fixed_point(self):
        _, _, q = theoretical_reference(1.5, 1)
        self.assertTrue(0 < q < 1)
        self.assertAlmostEqual(q, math.exp(1.5 * (math.exp(q - 1) - 1)))

    def test_two_generations_match_poisson_composition(self):
        trials = 50_000
        estimate = simulate_extinction(1.5, 0.5, 2, trials, np.random.default_rng(8))
        exact = math.exp(1.5 * (math.exp(-0.5) - 1))
        standard_error = math.sqrt(exact * (1 - exact) / trials)
        self.assertLess(abs(estimate - exact), 5 * standard_error)


if __name__ == "__main__":
    unittest.main()
