"""Unit tests for server-exact CDF standardization (456-case parity), fat-tail CDF, MC floor & payload contracts."""
from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.cdf import (
    np_round,
    standardize_cdf,
    student_t_cdf,
    synthesize_fat_tail_cdf,
    synthesize_naive_quantile_cdf,
    validate_cdf_server_exact,
)
from futureeval.models import QuestionSpec, ScalingSpec
from futureeval.payloads import (
    build_forecast_payload,
    build_private_comment_payload,
    normalize_mc_probabilities,
    validate_forecast_payload,
)
from futureeval.scoring import cdf_to_pmf, score_baseline_spot

# All 38 distinct inbound_outcome_count values observed across Metaculus continuous/discrete questions
ALL_38_INBOUND_COUNTS: tuple[int, ...] = (
    3, 5, 6, 9, 11, 13, 14, 15, 16, 17,
    21, 24, 25, 29, 31, 33, 36, 41, 51, 61,
    66, 71, 78, 81, 91, 96, 100, 101, 121, 141,
    151, 159, 160, 161, 191, 195, 200, 301,
)


def _independent_np_round(x: float, decimals: int) -> float:
    scale = 10.0 ** decimals
    return round(float(x) * scale) / scale


def _independent_server_cdf_check(
    cdf: list[float],
    *,
    inbound_outcome_count: int,
    open_lower_bound: bool,
    open_upper_bound: bool,
) -> None:
    """Independent verbatim NumPy-exact reproduction of Metaculus questions/serializers/common.py:537-607."""
    rounded_cdf = [_independent_np_round(float(x), 10) for x in cdf]
    if len(rounded_cdf) != inbound_outcome_count + 1:
        raise AssertionError(f"Length {len(rounded_cdf)} != {inbound_outcome_count + 1}")
    inbound_pmf = [
        _independent_np_round(rounded_cdf[i + 1] - rounded_cdf[i], 9)
        for i in range(inbound_outcome_count)
    ]
    min_diff = _independent_np_round(0.01 / inbound_outcome_count, 9)
    max_diff = 0.2 * 200 / inbound_outcome_count
    for i, d in enumerate(inbound_pmf):
        if d < min_diff:
            raise AssertionError(f"M={inbound_outcome_count} step {i}: {d} < min_diff {min_diff}")
        if d > max_diff:
            raise AssertionError(f"M={inbound_outcome_count} step {i}: {d} > max_diff {max_diff}")
    if open_lower_bound:
        if not (rounded_cdf[0] >= 0.001):
            raise AssertionError(f"Open lower {rounded_cdf[0]} < 0.001")
    else:
        if rounded_cdf[0] != 0.0:
            raise AssertionError(f"Closed lower {rounded_cdf[0]} != 0.0")
    if open_upper_bound:
        if not (rounded_cdf[-1] <= 0.999):
            raise AssertionError(f"Open upper {rounded_cdf[-1]} > 0.999")
    else:
        if rounded_cdf[-1] != 1.0:
            raise AssertionError(f"Closed upper {rounded_cdf[-1]} != 1.0")


class TestCDFAndPayloads(unittest.TestCase):
    def test_h4_full_456_case_server_exact_cdf_parity(self) -> None:
        """H4 regression: 0/456 mismatches across all 38 M x 4 bound combos x 3 profiles."""
        self.assertEqual(len(ALL_38_INBOUND_COUNTS), 38)
        checked = 0
        for inbound in ALL_38_INBOUND_COUNTS:
            n = inbound + 1
            profiles = (
                [i / inbound for i in range(n)],                       # linear
                [0.5] * n,                                             # constant 0.5 (exposes M=29 floor rounding)
                [0.0 if i < n // 2 else 1.0 for i in range(n)],        # center step (exposes M=200 cap drift)
            )
            for open_lo in (False, True):
                for open_hi in (False, True):
                    for raw in profiles:
                        std = standardize_cdf(raw, open_lo, open_hi, expected_cdf_size=n)
                        validate_cdf_server_exact(
                            std,
                            open_lower_bound=open_lo,
                            open_upper_bound=open_hi,
                            inbound_outcome_count=inbound,
                        )
                        _independent_server_cdf_check(
                            std,
                            inbound_outcome_count=inbound,
                            open_lower_bound=open_lo,
                            open_upper_bound=open_hi,
                        )
                        checked += 1
        self.assertEqual(checked, 456)

    def test_h4_38_case_numpy_exact_half_ulp_below_floor_boundary_probe(self) -> None:
        """H4 regression: 0/38 mismatches vs NumPy-exact np_round on closed-bound 0.5e-9-below-floor probe."""
        # Explicit M=11 witness: 0.0009090905 rounds to 0.000909090 under np.round (REJECT), not 0.000909091
        self.assertEqual(np_round(0.0009090905, 9), 0.000909090)

        mismatches = 0
        for inbound in ALL_38_INBOUND_COUNTS:
            min_diff = _independent_np_round(0.01 / inbound, 9)
            first_step = _independent_np_round(min_diff - 0.5e-9, 10)
            probe_cdf = [0.0, first_step] + [i / inbound for i in range(2, inbound)] + [1.0]

            try:
                _independent_server_cdf_check(
                    probe_cdf,
                    inbound_outcome_count=inbound,
                    open_lower_bound=False,
                    open_upper_bound=False,
                )
                server_accepts = True
            except AssertionError:
                server_accepts = False

            try:
                validate_cdf_server_exact(
                    probe_cdf,
                    open_lower_bound=False,
                    open_upper_bound=False,
                    inbound_outcome_count=inbound,
                )
                local_accepts = True
            except ValueError:
                local_accepts = False

            if local_accepts != server_accepts:
                mismatches += 1
        self.assertEqual(mismatches, 0)

    def test_standardize_cdf_rejects_non_monotone_non_finite_and_wrong_length(self) -> None:
        with self.assertRaises(ValueError):
            standardize_cdf([0.0, 0.5, 0.4, 1.0], False, False)
        with self.assertRaises(ValueError):
            standardize_cdf([0.0, 0.5, 1.0], False, False, expected_cdf_size=201)
        with self.assertRaises(ValueError):
            standardize_cdf([0.0, float("nan"), 1.0], False, False)
        with self.assertRaises(ValueError):
            standardize_cdf([0.0, float("inf"), 1.0], False, False)

    def test_h4_validator_rejects_nan_inf_out_of_range_mc_and_mixed_fields(self) -> None:
        q_mc = QuestionSpec(102, 202, "multiple_choice", "Which option?", options=("A", "B"))
        # Out-of-range MC (0.0001 / 0.9999) rejected
        with self.assertRaises(ValueError):
            validate_forecast_payload(
                [{"question": 102, "probability_yes_per_category": {"A": 0.0001, "B": 0.9999}}],
                q_mc,
            )
        # NaN MC rejected
        with self.assertRaises(ValueError):
            validate_forecast_payload(
                [{"question": 102, "probability_yes_per_category": {"A": float("nan"), "B": 0.5}}],
                q_mc,
            )
        # Inf MC rejected
        with self.assertRaises(ValueError):
            validate_forecast_payload(
                [{"question": 102, "probability_yes_per_category": {"A": float("inf"), "B": 0.5}}],
                q_mc,
            )
        # All-NaN 201-pt CDF rejected
        q_num = QuestionSpec(
            105, 205, "numeric", "Numeric Q",
            scaling=ScalingSpec(0.0, 100.0, True, True, inbound_outcome_count=200),
        )
        with self.assertRaises(ValueError):
            validate_forecast_payload(
                [{"question": 105, "continuous_cdf": [float("nan")] * 201}],
                q_num,
            )
        # Mixed exclusive fields rejected
        q_bin = QuestionSpec(101, 201, "binary", "Binary Q")
        with self.assertRaises(ValueError):
            validate_forecast_payload(
                [{"question": 101, "probability_yes": 0.5, "continuous_cdf": [0.0, 1.0]}],
                q_bin,
            )
        # Undeclared extra key (e.g. source) rejected
        with self.assertRaises(ValueError):
            validate_forecast_payload(
                [{"question": 101, "source": "api", "probability_yes": 0.5}],
                q_bin,
            )
        # Server-exact step cap rejected without slack (0.200000001 > 0.2 for M=200)
        bad_cdf = standardize_cdf([0.0 if i < 100 else 1.0 for i in range(201)], False, False, 201)
        bad_cdf[100] = round(bad_cdf[99] + 0.200000001, 10)
        with self.assertRaises(ValueError):
            validate_forecast_payload([{"question": 105, "continuous_cdf": bad_cdf}], q_num)

    def test_m6_mc_floor_first_100_option_spike_and_200_option_uniform(self) -> None:
        # 100 options concentrated on 1 option -> min must be >= 0.005 (never 0.004999) and sum == 1.0
        opts_100 = [f"opt_{i}" for i in range(100)]
        raw_100 = {opt: (1.0 if i == 0 else 0.0) for i, opt in enumerate(opts_100)}
        norm_100 = normalize_mc_probabilities(raw_100, opts_100, min_prob=0.005)
        self.assertGreaterEqual(min(norm_100.values()), 0.005)
        self.assertAlmostEqual(sum(norm_100.values()), 1.0, places=9)

        # 200 options uniform with 0.005 floor -> exact uniform 0.005 accepted cleanly
        opts_200 = [f"opt_{i}" for i in range(200)]
        raw_200 = {opt: 1.0 for opt in opts_200}
        norm_200 = normalize_mc_probabilities(raw_200, opts_200, min_prob=0.005)
        self.assertEqual(min(norm_200.values()), 0.005)
        self.assertAlmostEqual(sum(norm_200.values()), 1.0, places=9)

    def test_student_t_cdf_exactness_and_fat_tail_protection(self) -> None:
        for x in (-4.0, -1.5, 0.0, 1.5, 4.0):
            self.assertAlmostEqual(student_t_cdf(x, df=4.0), student_t_cdf(x, df=4.000001), places=5)
        self.assertAlmostEqual(student_t_cdf(-2.3, df=4.0) + student_t_cdf(2.3, df=4.0), 1.0, places=12)
        self.assertGreater(1.0 - student_t_cdf(3.0, df=4.0), 0.015)

        sc = ScalingSpec(0.0, 100.0, open_lower_bound=True, open_upper_bound=True, inbound_outcome_count=200)
        narrow_q = [(0.10, 48.0), (0.25, 49.0), (0.50, 50.0), (0.75, 51.0), (0.90, 52.0)]
        naive_pmf = cdf_to_pmf(synthesize_naive_quantile_cdf(narrow_q, sc))
        fat_pmf = cdf_to_pmf(synthesize_fat_tail_cdf(narrow_q, sc, protective_weight=0.05))
        s_naive = score_baseline_spot(naive_pmf, 201, "numeric", open_bounds_count=2)
        s_fat = score_baseline_spot(fat_pmf, 201, "numeric", open_bounds_count=2)
        self.assertGreater(s_fat, s_naive + 20.0)

    def test_payload_builders_and_discrete_mismatch_rejection(self) -> None:
        q_bin = QuestionSpec(101, 201, "binary", "Will X happen?")
        p_bin = build_forecast_payload(q_bin, probability_yes=0.9999)
        self.assertEqual(p_bin[0]["probability_yes"], 0.999)
        self.assertEqual(set(p_bin[0].keys()), {"question", "probability_yes"})

        q_mc = QuestionSpec(102, 202, "multiple_choice", "Which option?", options=("A", "B", "C"))
        p_mc = build_forecast_payload(q_mc, probability_yes_per_category={"A": 0.0, "B": 0.7, "C": 0.3})
        self.assertGreaterEqual(p_mc[0]["probability_yes_per_category"]["A"], 0.001)
        self.assertAlmostEqual(sum(p_mc[0]["probability_yes_per_category"].values()), 1.0, places=5)

        q_disc = QuestionSpec(
            103, 203, "discrete", "Discrete count",
            scaling=ScalingSpec(0.0, 61.0, False, True, inbound_outcome_count=61),
        )
        with self.assertRaises(ValueError):
            validate_forecast_payload(
                [{"question": 103, "continuous_cdf": [i / 200.0 for i in range(201)]}],
                q_disc,
            )

        cmt = build_private_comment_payload(q_bin, "Independent analysis summary.", "99.9%")
        self.assertTrue(cmt["is_private"])
        self.assertTrue(cmt["included_forecast"])
        self.assertEqual(cmt["on_post"], 201)


if __name__ == "__main__":
    unittest.main()
