"""Self-contained integration tests verifying resolved-only guard and chronological backtest invariants."""
from __future__ import annotations

import math
import sys
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.backtest import (
    run_binary_platt_backtest,
    run_continuous_cdf_backtest,
    run_metaculus_payload_contract_stress,
)
from futureeval.data_fetch import assert_resolved_only_query


def _build_synthetic_binary_records(n: int = 240) -> list[dict]:
    """Deterministic stationary chronological synthetic binary dataset (zero external data required)."""
    import random

    rng = random.Random(20261213)
    start = datetime(2025, 1, 1, 0, 0, tzinfo=timezone.utc)
    records = []
    for i in range(n):
        freeze_dt = start + timedelta(days=i * 2)
        res_dt = freeze_dt + timedelta(days=10)
        p_true = 0.08 + 0.84 * rng.random()
        outcome = 1 if rng.random() < p_true else 0
        records.append(
            {
                "id": f"syn-bin-{i}",
                "source": "metaculus" if i % 2 == 0 else "polymarket",
                "freeze_datetime": freeze_dt.isoformat(),
                "resolution_date": res_dt.strftime("%Y-%m-%d"),
                "prior_prob": round(p_true, 4),
                "outcome": outcome,
            }
        )
    return records


def _build_synthetic_continuous_records(n_per_series: int = 24) -> list[dict]:
    """Deterministic heavy-tailed synthetic time-series episodes with strict non-overlapping UTC dates."""
    start = datetime(2024, 1, 2, 23, 59, 59, tzinfo=timezone.utc)
    # Periodic shocks include occasional 3.5-sigma fat-tail moves
    rel_pattern = [
        0.015, -0.02, 0.01, -0.012, 0.025, -0.018,
        0.012, -0.095, 0.014, 0.022, -0.016, 0.115,
        -0.011, 0.019, -0.024, 0.009, -0.105, 0.017,
        0.021, -0.015, 0.125, -0.019, 0.013, -0.014,
    ]
    records = []
    for s_idx, sid in enumerate(("SYN_RATE", "SYN_VOL", "SYN_FX")):
        val = 100.0 + 25.0 * s_idx
        for i in range(n_per_series):
            f_dt = start + timedelta(days=i * 30)
            r_dt = f_dt + timedelta(days=28)
            rel = rel_pattern[(i + s_idx * 3) % len(rel_pattern)]
            next_val = max(1.0, val * (1.0 + rel))
            records.append(
                {
                    "id": f"{sid}_{i}",
                    "series_id": sid,
                    "source": "synthetic",
                    "freeze_datetime": f_dt.isoformat(),
                    "resolution_date": r_dt.strftime("%Y-%m-%d"),
                    "question": f"Synthetic series {sid} episode {i}",
                    "freeze_value": round(val, 4),
                    "resolved_value": round(next_val, 4),
                }
            )
            val = next_val
    return records


def _build_synthetic_metaculus_questions() -> list[dict]:
    """Self-contained synthetic Metaculus records spanning all 4 types, discrete M!=200, and log scales."""
    return [
        {
            "post_id": 1001,
            "question_id": 2001,
            "type": "binary",
            "status": "resolved",
            "title": "Synthetic binary question?",
        },
        {
            "post_id": 1002,
            "question_id": 2002,
            "type": "multiple_choice",
            "status": "resolved",
            "title": "Synthetic MC question?",
            "options": ["Option A", "Option B", "Option C", "Option D"],
        },
        {
            "post_id": 1003,
            "question_id": 2003,
            "type": "numeric",
            "status": "resolved",
            "title": "Synthetic numeric open-bounds question?",
            "scaling": {
                "range_min": 10.0,
                "range_max": 1000.0,
                "zero_point": 0.0,
                "open_lower_bound": True,
                "open_upper_bound": True,
                "inbound_outcome_count": 200,
            },
        },
        {
            "post_id": 1004,
            "question_id": 2004,
            "type": "discrete",
            "status": "resolved",
            "title": "Synthetic discrete M=29 question?",
            "scaling": {
                "range_min": 0.0,
                "range_max": 29.0,
                "zero_point": None,
                "open_lower_bound": False,
                "open_upper_bound": True,
                "inbound_outcome_count": 29,
            },
        },
        {
            "post_id": 1005,
            "question_id": 2005,
            "type": "discrete",
            "status": "resolved",
            "title": "Synthetic discrete M=121 question?",
            "scaling": {
                "range_min": 0.0,
                "range_max": 121.0,
                "zero_point": None,
                "open_lower_bound": True,
                "open_upper_bound": False,
                "inbound_outcome_count": 121,
            },
        },
    ]


class TestBacktestIntegration(unittest.TestCase):
    def test_resolved_only_guard_blocks_open_and_minibench_33228(self) -> None:
        with self.assertRaises(ValueError):
            assert_resolved_only_query({"statuses": "open", "tournaments": 33121})
        with self.assertRaises(ValueError):
            assert_resolved_only_query({"statuses": "resolved", "tournaments": 33228})
        with self.assertRaises(ValueError):
            assert_resolved_only_query({"statuses": "resolved", "tournaments": "minibench"})
        assert_resolved_only_query({"statuses": "resolved", "tournaments": 33022})

    def test_self_contained_synthetic_backtest_invariants(self) -> None:
        # Track 1: Chronological binary Platt improves overconfident stream without leakage
        bin_records = _build_synthetic_binary_records(320)
        t1 = run_binary_platt_backtest(bin_records, min_samples=80)
        t1_post = t1["overconfident_llm_stream_post_warmup"]
        self.assertGreater(t1_post["n"], 50)
        self.assertGreater(t1_post["deltas_platt_vs_raw"]["baseline_spot_delta"], 0.0)
        self.assertGreater(t1_post["deltas_platt_vs_raw"]["brier_gain"], 0.0)

        # Track 2: Continuous & discrete Fat-Tail CDF beats naive quantiles under overnarrow stress
        cont_records = _build_synthetic_continuous_records(24)
        # Inject one extreme outlier (>500% move) to verify explicit disclosure
        cont_records.append(
            {
                "id": "SYN_OUTLIER",
                "series_id": "SYN_RATE",
                "source": "synthetic",
                "freeze_datetime": "2027-01-01T23:59:59Z",
                "resolution_date": "2027-01-29",
                "question": "Extreme move outlier",
                "freeze_value": 10.0,
                "resolved_value": 100.0,
            }
        )
        t2 = run_continuous_cdf_backtest(cont_records, discrete_outcome_counts=[29, 61, 121])
        self.assertEqual(t2["outlier_filter_disclosure"]["excluded_extreme_move_count"], 1)
        t2_stress = t2["overnarrow_stress_regime"]
        self.assertGreater(t2_stress["evaluated_series_points"], 20)
        self.assertGreater(t2_stress["numeric_201_grid"]["fat_tail_delta_vs_naive"]["baseline_spot_delta"], 0.0)
        self.assertGreater(t2_stress["discrete_non200_grid"]["fat_tail_delta_vs_naive"]["baseline_spot_delta"], 0.0)

        # Track 3: 100% server-exact payload contract pass across all 4 question types
        t3 = run_metaculus_payload_contract_stress(_build_synthetic_metaculus_questions())
        self.assertEqual(t3["total_failed"], 0)
        self.assertEqual(t3["total_passed"], t3["total_tested"])
        self.assertTrue(math.isfinite(t1_post["metrics"]["platt"]["baseline_spot_mean"]))


if __name__ == "__main__":
    unittest.main()
