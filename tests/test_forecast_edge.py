"""Out-of-time evaluation and adverse committee / support tests."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from futureeval import calibration, backtest
from futureeval.cdf import synthesize_fat_tail_cdf
from futureeval.llm_committee import IndividualModelForecast, MultiModelCommittee, OpenRouterClient
from futureeval.models import QuestionSpec, ScalingSpec
from futureeval.research import EvidenceBriefing
from futureeval.scoring import cdf_to_pmf, score_baseline_spot
from test_cdf_and_payloads import ALL_38_INBOUND_COUNTS, _independent_server_cdf_check


class CommitteeTests(unittest.TestCase):
    def test_family_replication_order_complement_and_outlier(self):
        pool = calibration.pool_binary
        votes = [("a", .6), ("b", .65), ("c", .001)]
        p = pool(votes)
        self.assertGreater(p, .5)
        self.assertLess(p, .66)
        self.assertAlmostEqual(pool(votes[::-1] + [votes[2]] * 9), p)
        self.assertAlmostEqual(pool([(f, 1-x) for f, x in votes]), 1-p)
        self.assertGreater(pool([("a", .6), ("b", .61), ("c", .62)]), .61)
        self.assertLess(pool([("a", .99), ("b", .99), ("c", .99)]), .98)
        self.assertLess(pool([("a", .8)]), .8)
        for invalid in ([], [("a", float("nan"))], [("a", 1.01)]):
            with self.assertRaises(ValueError):
                pool(invalid)

    def test_production_mc_robust_to_one_rogue_and_option_order(self):
        committee = MultiModelCommittee(OpenRouterClient(api_key=""))
        votes = [IndividualModelForecast(x, x, False, "", (), "", probabilities_mc=dict(zip("ABC", p)))
                 for x, p in zip("abc", [(.7,.2,.1),(.68,.22,.10),(.001,.998,.001)])]
        def predict(labels):
            q = QuestionSpec(1, 1, "multiple_choice", "Choice", tuple(labels))
            return committee._aggregate_mc(q, EvidenceBriefing(1, "", ""), votes, [], []).probability_yes_per_category
        a, b = predict("ABC"), predict("CBA")
        self.assertGreater(a["A"], a["B"])
        self.assertGreaterEqual(min(a.values()), .005)
        self.assertAlmostEqual(sum(a.values()), 1)
        for option in a:
            self.assertAlmostEqual(a[option], b[option], places=6)

    def test_production_binary_matches_offline_pool_and_shrinks_extremes(self):
        votes = [("a", .61), ("b", .67), ("c", .02)]
        members = [IndividualModelForecast(k, k, False, "", (), "", probability_yes=p) for k, p in votes]
        committee = MultiModelCommittee(OpenRouterClient(api_key=""))
        result = committee._aggregate_binary(QuestionSpec(1, 1, "binary", ""), EvidenceBriefing(1, "", ""),
                                             members, [], [])
        self.assertEqual(result.probability_yes, round(calibration.pool_binary(votes), 6))
        for probs, labels in [([float("nan")], [1]), ([.1], [.7])]:
            with self.assertRaises(ValueError):
                calibration.fit_platt_scaler(probs, labels)

    def test_frozen_training_cutoff_overrides_unavailable_labels_in_production(self):
        rows = backtest.synthetic_committee_records()
        history = calibration.CalibrationHistory.from_records([
            {**r, "raw_prob": calibration.pool_binary(r["votes"])} for r in rows
        ])
        walk = backtest.committee_walkforward(rows)
        target = walk[300]
        q = QuestionSpec(1, 1, "binary", "", open_time=target["freeze_date"])
        committee = MultiModelCommittee(OpenRouterClient(api_key=""), history=history)
        members = [IndividualModelForecast(k, k, False, "", (), "", probability_yes=p)
                   for k, p in rows[300]["votes"]]
        result = committee._aggregate_binary(q, EvidenceBriefing(1, "", ""), members, [], [])
        self.assertTrue(result.platt_applied)
        self.assertAlmostEqual(result.probability_yes, target["platt_prob"], places=5)
        self.assertTrue(history.before(None).is_identity_fallback)
        self.assertEqual(history.before(target["freeze_date"]).n_train, target["train_n"])


    def test_protected_mass_all_supported_buckets_after_rounding(self):
        checked = 0
        for m in ALL_38_INBOUND_COUNTS:
            for lo, hi in [(True, True), (False, False), (True, False), (False, True)]:
                spec = ScalingSpec(0, 100, lo, hi, inbound_outcome_count=m)
                for x in [0.1, 50, 99.9]:
                    cdf = synthesize_fat_tail_cdf([(.1,x-.01),(.5,x),(.9,x+.01)], spec)
                    _independent_server_cdf_check(cdf, inbound_outcome_count=m,
                                                  open_lower_bound=lo, open_upper_bound=hi)
                    pmf = cdf_to_pmf(cdf)
                    for i in range(0 if lo else 1, m+2 if hi else m+1):
                        self.assertGreater(score_baseline_spot(pmf, i, "discrete", int(lo)+int(hi)), -100)
                    checked += 1
        self.assertEqual(checked, 456)

    def test_future_labels_including_equal_freeze_cannot_change_forecasts(self):
        records = backtest.synthetic_committee_records()
        before = backtest.committee_walkforward(records)
        target = before[len(before)//2]
        for row in records:
            if row["resolution_date"] >= target["freeze_date"]:
                row["outcome"] ^= 1
        after = backtest.committee_walkforward(records[::-1])
        for a, b in zip(before, after):
            if a["freeze_date"] <= target["freeze_date"]:
                self.assertEqual(a["platt_prob"], b["platt_prob"])
                self.assertEqual(a["train_n"], sum(r["resolution_date"] < a["freeze_date"] for r in records))
        with self.assertRaises(ValueError):
            backtest.committee_walkforward(records + [dict(records[0])])

    def test_prior_evidence_gate_skips_unnecessary_calibration(self):
        p = [value for value in (.2, .4, .6, .8) for _ in range(100)]
        y = [int(i % 100 < 100 * val) for i, val in enumerate(p)]
        model = calibration.fit_platt_scaler(p, y, require_bic_gain=True)
        self.assertTrue(model.is_identity_fallback)
        self.assertEqual(model.fallback_reason, "insufficient_log_gain")
        self.assertEqual(calibration.fit_platt_scaler(p, y).n_train, len(y))

    def test_paired_scoring_improvement_on_overconfidence_stress(self):
        report = backtest.run_synthetic_benchmark()
        self.assertGreater(report["overconfident"]["n"], 200)
        self.assertIn("calibrated_control", report)
        for base in ("mean", "uncalibrated"):
            gain = report["overconfident"]["gain_vs_" + base]
            self.assertGreater(gain["brier"], 0)
            self.assertGreater(gain["log_loss"], 0)
            self.assertAlmostEqual(gain["peer"], 100 * gain["log_loss"], places=4)
