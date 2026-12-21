"""Checks for the Lab 9 model. Run with python -m unittest test_laboratorio9."""

import unittest

import numpy as np

import laboratorio9 as lab


class ModelTests(unittest.TestCase):
    def test_feed_direction_and_normalization(self):
        feed = lab.feed_matrix(5)
        np.testing.assert_allclose(feed.sum(axis=1), 1)
        np.testing.assert_allclose(feed[2], lab.BASE_FEED[2])
        np.testing.assert_allclose(feed[:2, 2], 0.25 / 1.20)

    def test_labels_respect_capacity_and_eligibility(self):
        for weights in lab.PRIORITIES.values():
            for S in (lab.POPULATION, np.array([4, 0, 1]), np.zeros(3)):
                rates = lab.label_rates(S, weights, 600)
                self.assertLessEqual(rates.sum(), 600 + 1e-10)
                self.assertTrue(np.all((rates >= 0) & (rates <= S)))
            per_user = lab.label_rates(lab.POPULATION, weights, 600) / lab.POPULATION
            np.testing.assert_allclose(per_user / per_user.min(), weights)

    def test_restricted_users_do_not_spread(self):
        state = np.zeros((5, 3))
        state[0] = lab.POPULATION - 100
        state[3] = 100
        flows = lab.derivatives(0, state, lab.feed_matrix(5), 1, 45, 1,
                                lab.PRIORITIES["hubs"], 0).reshape(5, 3)
        np.testing.assert_allclose(flows[:3], 0)
        np.testing.assert_allclose(flows[3], -25)
        np.testing.assert_allclose(flows[4], 25)

    def test_group_conservation_and_full_budget(self):
        for strategy, weights in lab.PRIORITIES.items():
            with self.subTest(strategy=strategy):
                times, counts = lab.simulate(strategy=strategy, throttle=True)
                self.assertGreaterEqual(counts.min(), -1e-8)
                np.testing.assert_allclose(counts.sum(axis=0).T - lab.POPULATION, 0, atol=1e-7)
                for S in counts[0][:, times >= 14].T[::lab.SAMPLES_PER_DAY]:
                    self.assertAlmostEqual(lab.label_rates(S, weights, 600).sum(), 600)

    def test_policy_timing_and_zero_budget(self):
        times, baseline = lab.simulate()
        _, no_budget = lab.simulate(strategy="hubs", capacity=0)
        np.testing.assert_allclose(no_budget, baseline)
        _, combined = lab.simulate(strategy="hubs", throttle=True)
        np.testing.assert_allclose(combined[:, :, times <= 14], baseline[:, :, times <= 14])
        p = lab.prevalence(combined)
        self.assertAlmostEqual(p[0], 0.06)
        self.assertLess(p[times == 35].item(), p[times == 14].item())
        self.assertGreater(p[times == 40].item(), p[times == 35].item())
        self.assertLess(lab.summarize(times, combined)[0], lab.summarize(times, baseline)[0])


if __name__ == "__main__":
    unittest.main()
