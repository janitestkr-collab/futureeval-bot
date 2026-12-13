"""Unit tests for exact official Metaculus scoring, scaling, and payout math."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.cdf import synthesize_uniform_cdf
from futureeval.models import QuestionSpec, ScalingSpec, TimedForecast
from futureeval.scoring import (
    binary_prob_to_pmf,
    cdf_to_pmf,
    compute_tournament_payouts,
    evaluate_baseline_time_averaged,
    evaluate_peer_time_averaged,
    mc_probs_to_pmf,
    resolution_to_bucket_index,
    scaled_to_unscaled,
    score_baseline_spot,
    score_peer_spot,
    score_peer_spot_against_peers,
    unscaled_to_bucket_index,
    unscaled_to_scaled,
)


class TestOfficialMetaculusScoring(unittest.TestCase):
    def test_binary_baseline_exact_values(self) -> None:
        self.assertAlmostEqual(score_baseline_spot(binary_prob_to_pmf(0.5), 1, "binary"), 0.0, places=9)
        self.assertAlmostEqual(score_baseline_spot(binary_prob_to_pmf(0.25), 1, "binary"), -100.0, places=9)
        expected_75 = 100.0 * math.log(0.75 * 2.0) / math.log(2.0)
        self.assertAlmostEqual(score_baseline_spot(binary_prob_to_pmf(0.75), 1, "binary"), expected_75, places=9)
        self.assertAlmostEqual(score_baseline_spot(binary_prob_to_pmf(0.75), 0, "binary"), -100.0, places=9)

    def test_multiple_choice_baseline_and_nan_other_fallback(self) -> None:
        opts = ("A", "B", "C", "Other")
        pmf = mc_probs_to_pmf({"A": 0.25, "B": 0.25, "C": 0.25, "Other": 0.25}, opts)
        self.assertAlmostEqual(score_baseline_spot(pmf, 0, "multiple_choice"), 0.0, places=9)

        pmf_with_nan = (float("nan"), 0.5, 0.3, 0.2)
        expected = 100.0 * math.log(0.2 * 3.0) / math.log(3.0)
        self.assertAlmostEqual(
            score_baseline_spot(pmf_with_nan, 0, "multiple_choice"), expected, places=9
        )

    def test_continuous_and_discrete_baseline_divide_by_2_and_open_bounds(self) -> None:
        sc_closed = ScalingSpec(0.0, 100.0, open_lower_bound=False, open_upper_bound=False, inbound_outcome_count=200)
        pmf_closed = cdf_to_pmf(synthesize_uniform_cdf(sc_closed))
        self.assertEqual(len(pmf_closed), 202)
        self.assertAlmostEqual(score_baseline_spot(pmf_closed, 100, "numeric", open_bounds_count=0), 0.0, places=3)

        sc_open = ScalingSpec(0.0, 100.0, open_lower_bound=True, open_upper_bound=True, inbound_outcome_count=60)
        pmf_open = cdf_to_pmf(synthesize_uniform_cdf(sc_open))
        self.assertEqual(len(pmf_open), 62)
        p0 = pmf_open[0]
        self.assertAlmostEqual(
            score_baseline_spot(pmf_open, 0, "discrete", open_bounds_count=2),
            50.0 * math.log(p0 / 0.05),
            places=9,
        )

    def test_spot_peer_zero_sum_and_continuous_half_scale(self) -> None:
        pmfs = [binary_prob_to_pmf(0.8), binary_prob_to_pmf(0.5), binary_prob_to_pmf(0.2)]
        scores = score_peer_spot(pmfs, resolution_bucket=1, question_type="binary")
        self.assertAlmostEqual(sum(scores), 0.0, places=9)
        self.assertGreater(scores[0], scores[1])
        self.assertGreater(scores[1], scores[2])

        expected_0 = 100.0 * (math.log(0.8) - 0.5 * (math.log(0.5) + math.log(0.2)))
        self.assertAlmostEqual(scores[0], expected_0, places=9)
        self.assertAlmostEqual(
            score_peer_spot_against_peers(pmfs[0], pmfs[1:], 1, "binary"),
            expected_0,
            places=9,
        )

        sc = ScalingSpec(0.0, 10.0, open_lower_bound=False, open_upper_bound=False, inbound_outcome_count=10)
        pmf_a = (0.0,) + (0.15, 0.15, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.05, 0.05) + (0.0,)
        pmf_b = (0.0,) + (0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.15, 0.15) + (0.0,)
        s_num = score_peer_spot([pmf_a, pmf_b], resolution_bucket=1, question_type="numeric")
        s_disc = score_peer_spot([pmf_a, pmf_b], resolution_bucket=1, question_type="discrete")
        expected_half = 50.0 * (math.log(0.15) - math.log(0.05))
        self.assertAlmostEqual(s_num[0], expected_half, places=9)
        self.assertAlmostEqual(s_disc[0], expected_half, places=9)
        self.assertAlmostEqual(sum(s_num), 0.0, places=9)

    def test_linear_and_log_zero_point_scaling_including_m5_inverted_log(self) -> None:
        sc_lin = ScalingSpec(10.0, 110.0, True, True, zero_point=None, inbound_outcome_count=200)
        self.assertAlmostEqual(scaled_to_unscaled(60.0, sc_lin), 0.5, places=9)
        self.assertAlmostEqual(unscaled_to_scaled(0.5, sc_lin), 60.0, places=9)
        self.assertEqual(unscaled_to_bucket_index(-0.01, 200), 0)
        self.assertEqual(unscaled_to_bucket_index(0.0, 200), 1)
        self.assertEqual(unscaled_to_bucket_index(1.0, 200), 200)
        self.assertEqual(unscaled_to_bucket_index(1.01, 200), 201)

        sc_log = ScalingSpec(1.0, 1000.0, True, True, zero_point=0.0, inbound_outcome_count=100)
        for u in (0.0, 0.25, 0.5, 0.75, 1.0):
            s = unscaled_to_scaled(u, sc_log)
            self.assertAlmostEqual(scaled_to_unscaled(s, sc_log), u, places=9)
        self.assertAlmostEqual(unscaled_to_scaled(0.5, sc_log), math.sqrt(1000.0), places=6)

        q = QuestionSpec(1, 1, "numeric", "Log test", scaling=sc_log)
        self.assertEqual(resolution_to_bucket_index("below_lower_bound", q), 0)
        self.assertEqual(resolution_to_bucket_index("above_upper_bound", q), 101)
        self.assertEqual(resolution_to_bucket_index(math.sqrt(1000.0), q), 50)
        self.assertEqual(resolution_to_bucket_index(math.sqrt(1000.0) * 1.05, q), 51)

        # M5 regression: inverted log scale [0, 9] with zero_point=10 and value=11 -> upper bucket M+1 (NOT 0!)
        sc_inv = ScalingSpec(0.0, 9.0, True, True, zero_point=10.0, inbound_outcome_count=10)
        q_inv = QuestionSpec(2, 2, "numeric", "Inverted log", scaling=sc_inv)
        self.assertGreater(scaled_to_unscaled(11.0, sc_inv), 1.0)
        self.assertEqual(resolution_to_bucket_index(11.0, q_inv), 11)
        self.assertEqual(resolution_to_bucket_index(-1.0, q_inv), 0)

    def test_time_averaged_scores_and_m5_reverse_1by1_tournament_payouts(self) -> None:
        f1 = TimedForecast("a", binary_prob_to_pmf(0.8), start_time=0.0, end_time=100.0)
        f2 = TimedForecast("b", binary_prob_to_pmf(0.5), start_time=50.0, end_time=100.0)
        base = evaluate_baseline_time_averaged([f1, f2], 1, 0.0, 100.0, 100.0, "binary")
        self.assertAlmostEqual(base[0].coverage, 1.0, places=9)
        self.assertAlmostEqual(base[1].coverage, 0.5, places=9)

        peer = evaluate_peer_time_averaged([f1, f2], 1, 0.0, 100.0, 100.0, "binary")
        self.assertAlmostEqual(peer[0].coverage, 0.5, places=9)
        self.assertAlmostEqual(peer[1].coverage, 0.5, places=9)
        self.assertAlmostEqual(peer[0].score + peer[1].score, 0.0, places=9)

        payouts = compute_tournament_payouts(
            {"bot_a": 100.0, "bot_b": 100.0, "tiny_bot": 1.0, "metac-baseline": 200.0, "neg_bot": -50.0},
            prize_pool=1000.0,
            minimum_prize_amount=50.0,
            excluded_bots={"metac-baseline"},
        )
        self.assertEqual(payouts["metac-baseline"], 0.0)
        self.assertEqual(payouts["neg_bot"], 0.0)
        self.assertEqual(payouts["tiny_bot"], 0.0)
        self.assertAlmostEqual(payouts["bot_a"], 500.0, places=2)
        self.assertAlmostEqual(payouts["bot_b"], 500.0, places=2)

        # M5 regression: scores 10/9/8, pool=120, floor=50 -> reverse 1-by-1 exclusion yields 66.30/53.70/0
        rev_payouts = compute_tournament_payouts(
            {"bot1": 10.0, "bot2": 9.0, "bot3": 8.0},
            prize_pool=120.0,
            minimum_prize_amount=50.0,
        )
        self.assertAlmostEqual(rev_payouts["bot1"], 66.30, places=2)
        self.assertAlmostEqual(rev_payouts["bot2"], 53.70, places=2)
        self.assertEqual(rev_payouts["bot3"], 0.0)


if __name__ == "__main__":
    unittest.main()
