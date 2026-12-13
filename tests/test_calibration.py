"""Unit tests for Chronological UTC Platt scaling & safety fallbacks."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from futureeval.calibration import (
    chronological_platt_walkforward,
    fit_platt_scaler,
    logit,
    sigmoid,
)


class TestPlattCalibration(unittest.TestCase):
    def test_cold_start_single_class_and_non_positive_slope_fallbacks(self) -> None:
        m_cold = fit_platt_scaler([0.2, 0.8] * 10, [0, 1] * 10, min_samples=80)
        self.assertTrue(m_cold.is_identity_fallback)
        self.assertIn("cold_start", m_cold.fallback_reason)
        self.assertAlmostEqual(m_cold.predict_binary(0.73), 0.73, places=6)

        m_zero = fit_platt_scaler([0.1 + 0.008 * i for i in range(100)], [0] * 100, min_samples=20)
        self.assertTrue(m_zero.is_identity_fallback)
        self.assertEqual(m_zero.fallback_reason, "single_class")

        m_one = fit_platt_scaler([0.1 + 0.008 * i for i in range(100)], [1] * 100, min_samples=20)
        self.assertTrue(m_one.is_identity_fallback)
        self.assertEqual(m_one.fallback_reason, "single_class")

        probs = [0.85 if i % 2 == 0 else 0.15 for i in range(100)]
        outcomes = [0 if i % 2 == 0 else 1 for i in range(100)]
        m_neg = fit_platt_scaler(probs, outcomes, min_samples=20)
        self.assertTrue(m_neg.is_identity_fallback)
        self.assertIn("non_positive_slope", m_neg.fallback_reason)

    def test_platt_recovers_overconfidence_and_clamps_extremes(self) -> None:
        probs = []
        outcomes = []
        for i in range(200):
            p_true = 0.1 + 0.8 * ((i % 20) / 19.0)
            p_raw = sigmoid(2.0 * logit(p_true) + 0.4)
            y = 1 if (i // 20) < round(p_true * 10) else 0
            probs.append(p_raw)
            outcomes.append(y)

        model = fit_platt_scaler(probs, outcomes, min_samples=80, clamp_low=0.02, clamp_high=0.98)
        self.assertFalse(model.is_identity_fallback)
        self.assertLess(model.slope, 0.9)
        self.assertGreater(model.slope, 0.2)
        self.assertLess(model.intercept, 0.0)
        self.assertEqual(model.predict_binary(0.9999), 0.98)
        self.assertEqual(model.predict_binary(0.0001), 0.02)

        mc_out = model.predict_mc({"A": 0.9, "B": 0.08, "C": 0.02}, ("A", "B", "C"))
        self.assertAlmostEqual(sum(mc_out.values()), 1.0, places=5)
        self.assertTrue(all(v >= 0.005 for v in mc_out.values()))

    def test_chronological_walkforward_strictly_prevents_lookahead(self) -> None:
        records = []
        for i in range(60):
            month = 1 + (i // 10)
            day = 1 + (i % 10)
            freeze = f"2026-{month:02d}-{day:02d}T00:00:00Z"
            res_month = month + 1
            res = f"2026-{res_month:02d}-{day:02d}"
            records.append(
                {
                    "id": str(i),
                    "source": "metaculus",
                    "freeze_datetime": freeze,
                    "resolution_date": res,
                    "raw_prob": 0.75 if i % 2 == 0 else 0.25,
                    "outcome": 1 if i % 2 == 0 else 0,
                }
            )
        walk = chronological_platt_walkforward(records, min_samples=15)
        self.assertEqual(len(walk), 60)
        for r in walk[:10]:
            self.assertEqual(r["train_n"], 0)
            self.assertFalse(r["used_platt"])
        self.assertGreaterEqual(walk[-1]["train_n"], 20)
        self.assertTrue(walk[-1]["used_platt"])

    def test_m4_utc_timezone_offset_cutoff_and_missing_freeze_rejected(self) -> None:
        # M4 regression: 2026-03-02T00:10:00+09:00 == 2026-03-01T15:10:00Z MUST NOT train on 2026-03-01T23:30:00Z!
        tz_records = [
            {
                "id": "future_res",
                "source": "metaculus",
                "freeze_datetime": "2026-02-20T00:00:00Z",
                "resolution_date": "2026-03-01T23:30:00Z",
                "raw_prob": 0.8,
                "outcome": 1,
            },
            {
                "id": "target_kst",
                "source": "metaculus",
                "freeze_datetime": "2026-03-02T00:10:00+09:00",
                "resolution_date": "2026-03-10T00:00:00Z",
                "raw_prob": 0.6,
                "outcome": 0,
            },
            {
                "id": "strictly_past",
                "source": "metaculus",
                "freeze_datetime": "2026-02-01T00:00:00Z",
                "resolution_date": "2026-02-28T23:59:59Z",
                "raw_prob": 0.3,
                "outcome": 0,
            },
        ]
        walk = chronological_platt_walkforward(tz_records, min_samples=10)
        by_id = {r["id"]: r for r in walk}
        # Only "strictly_past" (2026-02-28T23:59:59Z) is strictly < 2026-03-01T15:10:00Z
        self.assertEqual(by_id["target_kst"]["train_n"], 1)

        # Missing freeze_datetime MUST raise ValueError (never fall back to resolution_date)
        with self.assertRaises(ValueError):
            chronological_platt_walkforward(
                [
                    {
                        "id": "no_freeze",
                        "source": "metaculus",
                        "freeze_datetime": "",
                        "resolution_date": "2026-03-01",
                        "raw_prob": 0.5,
                        "outcome": 1,
                    }
                ]
            )

        # M4 regression: inverted record (March 5 freeze, Feb 28 resolution) MUST be rejected at input boundary
        with self.assertRaises(ValueError):
            chronological_platt_walkforward(
                [
                    {
                        "id": "inverted_record",
                        "source": "metaculus",
                        "freeze_datetime": "2026-03-05T00:00:00Z",
                        "resolution_date": "2026-02-28",
                        "raw_prob": 0.8,
                        "outcome": 1,
                    },
                    {
                        "id": "target_mar2",
                        "source": "metaculus",
                        "freeze_datetime": "2026-03-02T00:00:00Z",
                        "resolution_date": "2026-03-10",
                        "raw_prob": 0.5,
                        "outcome": 0,
                    },
                ]
            )


if __name__ == "__main__":
    unittest.main()
