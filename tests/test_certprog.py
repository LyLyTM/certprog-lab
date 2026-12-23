import unittest
from fractions import Fraction as F

from certprog.core import (
    bits_payable, certify_evalue, certify_sign, e_value, evalue_dist,
    expected_max_mean, expected_top_gap, mean, mean_dist,
    min_uniform_gain_grid, prob_certify_correlated,
    prob_certify_evalue, prob_certify_mean, prob_certify_selected,
    prob_certify_sign, prob_certify_spread, selection_outcome,
    sign_count_dist, sign_tail, task_env_gain_dist,
    uniform_gain_certifies,
)

DELTA = F(1, 20)
BASE = ((F(-10), F(1, 4)), (F(0), F(1, 2)), (F(10), F(1, 4)))


def shifted(g):
    return tuple((v + g, p) for v, p in BASE)


class TestEValue(unittest.TestCase):
    def test_uniform_threshold_exact(self):
        # ((g+c)/c)^n >= 2^b/delta is the exact boundary.
        g = min_uniform_gain_grid(12, 15, F(20), DELTA, F(1, 2))
        self.assertTrue(uniform_gain_certifies(g, 12, 15, F(20), DELTA))
        self.assertFalse(
            uniform_gain_certifies(g - F(1, 2), 12, 15, F(20), DELTA))

    def test_more_envs_lower_threshold(self):
        gs = [min_uniform_gain_grid(n, 15, F(20), DELTA, F(1, 2))
              for n in (6, 12, 24, 72)]
        self.assertEqual(gs, sorted(gs, reverse=True))
        self.assertLess(gs[-1], gs[0] / 4)

    def test_evalue_expectation_null(self):
        # E[E] = 1 exactly when every env mean is 0.
        d = evalue_dist(BASE, 12, F(15))
        self.assertEqual(sum(d.values(), F(0)), F(1))
        self.assertEqual(sum((e * p for e, p in d.items()), F(0)), F(1))

    def test_evalue_expectation_negative_mean(self):
        d = evalue_dist(shifted(-2), 8, F(15))
        self.assertLess(sum((e * p for e, p in d.items()), F(0)), F(1))

    def test_markov_bound_charged(self):
        # False certification after selection <= delta, all K.
        for k, b in ((1, 0), (8, 3), (32, 5), (128, 7)):
            p = prob_certify_selected(
                prob_certify_evalue(BASE, 12, F(15), b, DELTA), k)
            self.assertLessEqual(p, DELTA)

    def test_catastrophe_zeroes_evalue(self):
        xs = [F(10)] * 11 + [F(-20)]
        self.assertEqual(e_value(xs, F(20)), F(0))
        self.assertFalse(certify_evalue(xs, F(20), 0, DELTA))
        self.assertGreater(mean(xs), F(7))

    def test_below_bound_rejected(self):
        with self.assertRaises(ValueError):
            e_value([F(-21)], F(20))

    def test_bits_payable_monotone(self):
        bits = [bits_payable([F(g)] * 12, F(20), DELTA)
                for g in (0, 2, 5, 10, 20, 40)]
        self.assertEqual(bits, sorted(bits))
        self.assertEqual(bits_payable([F(10)] * 12, F(20), DELTA), 2)

    def test_heterogeneity_same_mean(self):
        uniform = e_value([F(5)] * 12, F(20))
        split = e_value([F(20)] * 6 + [F(-10)] * 6, F(20))
        self.assertEqual(split, F(1))
        self.assertGreater(uniform, split * 10)

    def test_loose_c_kills_power(self):
        dist = shifted(5)
        powers = [prob_certify_selected(
            prob_certify_evalue(dist, 12, F(c), 5, DELTA), 32)
            for c in (10, 15, 20)]
        self.assertGreater(powers[0], powers[1])
        self.assertGreater(powers[1], powers[2])


class TestSignAndMean(unittest.TestCase):
    def test_sign_tail_values(self):
        self.assertEqual(sign_tail(12, 12), F(1, 4096))
        self.assertEqual(sign_tail(0, 12), F(1))
        self.assertEqual(sign_tail(9, 12), F(299, 4096))

    def test_sign_charged_under_delta(self):
        for k, b in ((1, 0), (32, 5), (128, 7)):
            p = prob_certify_selected(
                prob_certify_sign(BASE, 12, b, DELTA), k)
            self.assertLessEqual(p, DELTA)

    def test_sign_blind_to_magnitude(self):
        # g=2 and g=5 give identical sign patterns in this model.
        self.assertEqual(prob_certify_sign(shifted(2), 12, 5, DELTA),
                         prob_certify_sign(shifted(5), 12, 5, DELTA))

    def test_uncharged_mean_threshold_explodes(self):
        p = prob_certify_selected(prob_certify_mean(BASE, 12, F(5)), 128)
        self.assertGreater(p, F(3, 4))

    def test_sign_count_dist_sums_to_one(self):
        self.assertEqual(sum(sign_count_dist(BASE, 9).values(), F(0)), F(1))

    def test_certify_sign_all_positive(self):
        self.assertTrue(certify_sign([F(1)] * 12, 5, DELTA))
        self.assertFalse(certify_sign([F(1)] * 6 + [F(-1)] * 6, 0, DELTA))


class TestSelection(unittest.TestCase):
    def test_selected_formula(self):
        self.assertEqual(prob_certify_selected(F(1, 2), 3), F(7, 8))
        self.assertEqual(prob_certify_selected(F(0), 100), F(0))

    def test_winners_curse_grows_with_k_shrinks_with_n(self):
        by_k = [expected_max_mean(BASE, 12, k) for k in (1, 8, 32, 128)]
        self.assertEqual(by_k[0], F(0))
        self.assertEqual(by_k, sorted(by_k))
        by_n = [expected_max_mean(BASE, n, 32) for n in (3, 12, 48)]
        self.assertEqual(by_n, sorted(by_n, reverse=True))

    def test_top_gap_positive_and_shrinks(self):
        gaps = [expected_top_gap(BASE, 12, k) for k in (2, 8, 32)]
        self.assertTrue(all(g > 0 for g in gaps))
        self.assertEqual(gaps, sorted(gaps, reverse=True))

    def test_ladder_selection(self):
        mus = [F(i) for i in range(8)]
        mds = [mean_dist(shifted(mu), 6) for mu in mus]
        p_sel, e_rep, e_true = selection_outcome(mds, mus)
        self.assertEqual(sum(p_sel, F(0)), F(1))
        self.assertLess(p_sel[-1], F(1, 2))       # best rarely picked
        self.assertGreater(e_rep, e_true)          # winner's curse
        self.assertLess(e_true, mus[-1])           # regret vs best

    def test_identical_configs_uniform_selection(self):
        mds = [mean_dist(BASE, 6)] * 4
        p_sel, _, _ = selection_outcome(mds, [F(0)] * 4)
        self.assertEqual(p_sel, [F(1, 4)] * 4)


class TestSpreadAndCorrelation(unittest.TestCase):
    def test_task_env_dist_mean(self):
        dist = task_env_gain_dist(6, F(3, 5))
        self.assertEqual(sum((p for _, p in dist), F(0)), F(1))
        self.assertEqual(sum((v * p for v, p in dist), F(0)), F(1, 10))

    def test_spread_null_under_delta(self):
        for n in (6, 12, 24, 36, 72):
            p = prob_certify_spread(72, n, F(1, 2), F(1), 5, DELTA, 32)
            self.assertLessEqual(p, DELTA)

    def test_spread_more_envs_more_power_selected(self):
        ps = [prob_certify_spread(72, n, F(7, 10), F(1), 5, DELTA, 32)
              for n in (12, 24, 36, 72)]
        self.assertEqual(ps, sorted(ps))
        self.assertLess(ps[0], F(1, 100))
        self.assertGreater(ps[-1], F(99, 100))

    def test_spread_preregistered_nonmonotone(self):
        # Too thin (1 task/env) is worse than 2 tasks/env at g=0.2.
        p36 = prob_certify_spread(72, 36, F(7, 10), F(1), 0, DELTA, 1)
        p72 = prob_certify_spread(72, 72, F(7, 10), F(1), 0, DELTA, 1)
        self.assertGreater(p36, p72)

    def test_correlation_full_shock_no_inflation(self):
        # share=1: all configs identical, selection adds nothing.
        p_full = prob_certify_correlated(12, 32, F(10), F(12), 0,
                                          DELTA, F(1))
        p_one = prob_certify_correlated(12, 1, F(10), F(12), 0,
                                         DELTA, F(1))
        self.assertEqual(p_full, p_one)

    def test_correlation_charged_under_delta(self):
        for share in (F(0), F(1, 4), F(1, 2), F(3, 4), F(1)):
            p = prob_certify_correlated(12, 32, F(10), F(12), 5,
                                         DELTA, share)
            self.assertLessEqual(p, DELTA)

    def test_correlation_uncharged_inflates(self):
        p_ind = prob_certify_correlated(12, 32, F(10), F(12), 0,
                                         DELTA, F(0))
        self.assertGreater(p_ind, DELTA)


if __name__ == "__main__":
    unittest.main()
