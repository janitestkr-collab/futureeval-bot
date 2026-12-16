"""Leak-free chronological out-of-time backtest harness (pure Python 3.12 stdlib).

Evaluates:
1. Track 1 — Binary Chronological Platt Scaling (strict UTC out-of-time walk-forward)
   - Both raw well-calibrated crowd/market probabilities (zero-harm test) AND
     realistic overconfident/biased LLM-like streams.
2. Track 2 — Continuous & Discrete Fat-Tail CDF Backtest (strict UTC per-series observable history,
   comparing Uniform vs Naive Quantile vs protected kernel mixture, with explicit
   disclosure of any filtered extreme relative moves).
3. Track 3 — Full 4-Type Metaculus API Payload & Server-Exact `_standardize_cdf()` Stress Verification.
"""
from __future__ import annotations

import json
import math
import random
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from futureeval.calibration import chronological_platt_walkforward, logit, parse_utc_timestamp, pool_binary, sigmoid
from futureeval.cdf import (
    synthesize_fat_tail_cdf,
    synthesize_naive_quantile_cdf,
    synthesize_uniform_cdf,
)
from futureeval.models import CONTINUOUS_QUESTION_TYPES, QuestionSpec, ScalingSpec
from futureeval.payloads import build_forecast_payload, build_private_comment_payload
from futureeval.scoring import (
    binary_prob_to_pmf,
    brier_score_binary,
    cdf_to_pmf,
    log_loss_binary,
    resolution_to_bucket_index,
    score_baseline_spot,
    score_peer_spot,
    score_peer_spot_against_peers,
)


def _mean(vals: list[float]) -> float:
    return sum(vals) / len(vals) if vals else 0.0


def _evaluate_binary_stream(
    walk_rows: list[dict[str, Any]],
    subset_label: str,
) -> dict[str, Any]:
    """Compute exact Metaculus Baseline Spot, Simulated Peer, Brier, and Log-Loss metrics."""
    if not walk_rows:
        return {"label": subset_label, "n": 0}

    methods = ("uniform", "raw", "clamped", "platt")
    baseline_scores: dict[str, list[float]] = {m: [] for m in methods}
    peer_scores: dict[str, list[float]] = {m: [] for m in methods}
    briers: dict[str, list[float]] = {m: [] for m in methods}
    log_losses: dict[str, list[float]] = {m: [] for m in methods}

    for row in walk_rows:
        y = int(row["outcome"])
        probs = {
            "uniform": 0.5,
            "raw": min(max(float(row["raw_prob"]), 0.001), 0.999),
            "clamped": min(max(float(row["clamped_prob"]), 0.001), 0.999),
            "platt": min(max(float(row["platt_prob"]), 0.001), 0.999),
        }
        pmfs = [binary_prob_to_pmf(probs[m]) for m in methods]
        peers = score_peer_spot(pmfs, resolution_bucket=y, question_type="binary")
        for idx, m in enumerate(methods):
            p = probs[m]
            baseline_scores[m].append(score_baseline_spot(pmfs[idx], y, "binary"))
            peer_scores[m].append(peers[idx])
            briers[m].append(brier_score_binary(p, y))
            log_losses[m].append(log_loss_binary(p, y))

    summary: dict[str, Any] = {
        "label": subset_label,
        "n": len(walk_rows),
        "platt_active_count": sum(1 for r in walk_rows if r["used_platt"]),
        "metrics": {},
    }
    for m in methods:
        summary["metrics"][m] = {
            "baseline_spot_mean": round(_mean(baseline_scores[m]), 4),
            "sim_peer_spot_mean": round(_mean(peer_scores[m]), 4),
            "brier_mean": round(_mean(briers[m]), 5),
            "log_loss_mean": round(_mean(log_losses[m]), 5),
        }

    summary["deltas_platt_vs_raw"] = {
        "baseline_spot_delta": round(
            summary["metrics"]["platt"]["baseline_spot_mean"]
            - summary["metrics"]["raw"]["baseline_spot_mean"],
            4,
        ),
        "sim_peer_spot_delta": round(
            summary["metrics"]["platt"]["sim_peer_spot_mean"]
            - summary["metrics"]["raw"]["sim_peer_spot_mean"],
            4,
        ),
        "brier_gain": round(
            summary["metrics"]["raw"]["brier_mean"] - summary["metrics"]["platt"]["brier_mean"],
            5,
        ),
    }
    summary["deltas_platt_vs_uniform"] = {
        "baseline_spot_delta": round(
            summary["metrics"]["platt"]["baseline_spot_mean"]
            - summary["metrics"]["uniform"]["baseline_spot_mean"],
            4,
        ),
        "brier_gain": round(
            summary["metrics"]["uniform"]["brier_mean"] - summary["metrics"]["platt"]["brier_mean"],
            5,
        ),
    }
    return summary


def synthetic_committee_records(*, control: bool = False, seed: int = 2027) -> list[dict[str, Any]]:
    """Paired binary stress/control with delayed resolution and independent RNG streams.

    Each batch has one latent probability per stratum. Outcomes never enter
    the vote generator, competing peers or the historical training features.
    """
    forecasts = random.Random(seed)
    labels = random.Random(seed + 1)
    records = []
    for day in range(40):
        freeze = datetime(2025, 1, 1, tzinfo=timezone.utc) + timedelta(days=day)
        for j in range(12):
            truth = (j + .5) / 12
            z = logit(truth)
            noise = [forecasts.gauss(0, .45) for _ in range(3)]
            rogue = forecasts.randrange(12) == 0
            votes = [sigmoid(1.85 * z + .55 + err) for err in noise]
            if rogue:
                votes[2] = sigmoid(-3 * z)
            if control:
                votes = [truth] * 3
            records.append({
                "id": f"{day:02d}-{j:02d}",
                "freeze_datetime": freeze.isoformat(),
                "resolution_date": (freeze + timedelta(days=1 + j % 4)).isoformat(),
                "votes": list(zip(("a", "b", "c"), votes)),
                "peers": [sigmoid(z + forecasts.gauss(0, .65)) for _ in range(3)],
                "outcome": int(labels.random() < truth),
            })
    return records


def committee_walkforward(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One frozen committee per question. Reject duplicate or malformed labels."""
    by_id = {}
    for r in records:
        if not r["id"] or r["id"] in by_id or r["outcome"] not in (0, 1):
            raise ValueError("Invalid committee record")
        by_id[r["id"]] = {**r, "raw_prob": pool_binary(r["votes"])}
    walk = chronological_platt_walkforward(list(by_id.values()), min_samples=80, l2_prior_strength=4.,
                                           require_bic_gain=True)
    for row in walk:
        source = by_id[row["id"]]
        row["mean"] = min(.98, max(.02, _mean([p for _, p in source["votes"]])))
        row["peers"] = source["peers"]
    return walk


def _paired_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Use the same three simulated opponents for every arm, including cold starts."""
    out = {"n": len(rows), "platt_active": sum(r["used_platt"] for r in rows)}
    for method, key in (("mean", "mean"), ("uncalibrated", "clamped_prob"), ("platt", "platt_prob")):
        briers, losses, peer_scores = [], [], []
        for row in rows:
            p, y = round(row[key], 6), row["outcome"]
            briers.append(brier_score_binary(p, y))
            losses.append(log_loss_binary(p, y))
            peer_scores.append(score_peer_spot_against_peers(
                binary_prob_to_pmf(p), [binary_prob_to_pmf(q) for q in row["peers"]], y, "binary"))
        out[method] = {"brier": _mean(briers), "log_loss": _mean(losses), "peer": _mean(peer_scores)}
    for baseline in ("mean", "uncalibrated"):
        out["gain_vs_" + baseline] = {
            k: (out["platt"][k] - out[baseline][k]) * (1 if k == "peer" else -1)
            for k in out["platt"]
        }
    return out


def run_synthetic_benchmark(seed: int = 2027) -> dict[str, Any]:
    """Offline diagnostic only. Never write or load real question data or fitted parameters."""
    return {
        label: _paired_metrics(committee_walkforward(synthetic_committee_records(control=control, seed=seed)))
        for label, control in (("overconfident", False), ("calibrated_control", True))
    }


def run_binary_platt_backtest(
    binary_records: list[dict[str, Any]],
    min_samples: int = 80,
) -> dict[str, Any]:
    """Run strict chronological out-of-time binary Platt backtest on resolved outcomes."""
    crowd_in = [
        {**r, "raw_prob": min(max(float(r["prior_prob"]), 0.005), 0.995)}
        for r in binary_records
    ]
    walk_crowd = chronological_platt_walkforward(
        crowd_in,
        prob_key="raw_prob",
        min_samples=min_samples,
        l2_prior_strength=1.0,
        clamp_low=0.02,
        clamp_high=0.98,
    )

    overconf_in = [
        {
            **r,
            "raw_prob": min(
                max(sigmoid(1.45 * logit(min(max(float(r["prior_prob"]), 0.005), 0.995)) + 0.35), 0.001),
                0.999,
            ),
        }
        for r in binary_records
    ]
    walk_overconf = chronological_platt_walkforward(
        overconf_in,
        prob_key="raw_prob",
        min_samples=min_samples,
        l2_prior_strength=0.5,
        clamp_low=0.02,
        clamp_high=0.98,
    )

    post_warmup_crowd = [r for r in walk_crowd if r["used_platt"]]
    post_warmup_overconf = [r for r in walk_overconf if r["used_platt"]]
    metaculus_only_overconf = [r for r in walk_overconf if r["source"] == "metaculus"]

    return {
        "total_records": len(binary_records),
        "min_samples_warmup": min_samples,
        "crowd_stream_all": _evaluate_binary_stream(walk_crowd, "crowd_all"),
        "crowd_stream_post_warmup": _evaluate_binary_stream(post_warmup_crowd, "crowd_post_warmup"),
        "overconfident_llm_stream_all": _evaluate_binary_stream(walk_overconf, "overconfident_llm_all"),
        "overconfident_llm_stream_post_warmup": _evaluate_binary_stream(
            post_warmup_overconf, "overconfident_llm_post_warmup"
        ),
        "overconfident_llm_metaculus_only": _evaluate_binary_stream(
            metaculus_only_overconf, "overconfident_llm_metaculus_only"
        ),
        "final_fitted_params_overconfident": {
            "slope": post_warmup_overconf[-1]["slope"] if post_warmup_overconf else 1.0,
            "intercept": post_warmup_overconf[-1]["intercept"] if post_warmup_overconf else 0.0,
            "train_n": post_warmup_overconf[-1]["train_n"] if post_warmup_overconf else 0,
        },
        "final_fitted_params_crowd": {
            "slope": post_warmup_crowd[-1]["slope"] if post_warmup_crowd else 1.0,
            "intercept": post_warmup_crowd[-1]["intercept"] if post_warmup_crowd else 0.0,
            "train_n": post_warmup_crowd[-1]["train_n"] if post_warmup_crowd else 0,
        },
    }


def _run_continuous_regime(
    valid: list[tuple[datetime, datetime, dict[str, Any], float, float, float]],
    discrete_outcome_counts: list[int],
    sigma_mult_of_std: float,
    spread_inflation: float,
    regime_name: str,
) -> dict[str, Any]:
    methods = ("uniform", "naive_quantile", "fat_tail_cdf")
    num_base: dict[str, list[float]] = {m: [] for m in methods}
    num_peer: dict[str, list[float]] = {m: [] for m in methods}
    disc_base: dict[str, list[float]] = {m: [] for m in methods}
    disc_peer: dict[str, list[float]] = {m: [] for m in methods}
    tail_events = 0
    evaluated = 0

    # Strict UTC chronological per-series observation buffer: only past episodes with
    # prev_res_utc < curr_freeze_utc are observable when pricing the current episode.
    ordered = sorted(valid, key=lambda item: (item[0], item[1], str(item[2].get("id") or "")))
    episodes_by_series: dict[str, list[tuple[datetime, float]]] = {}

    for idx, (freeze_utc, res_utc, rec, fv, rv, rel_move) in enumerate(ordered):
        sid = str(rec.get("series_id") or rec.get("source") or "default")
        series_ep = episodes_by_series.setdefault(sid, [])
        observable_moves = [m for prev_res, m in series_ep if prev_res < freeze_utc]

        # Record current episode for strictly future targets (after its resolution timestamp)
        series_ep.append((res_utc, rel_move))

        if len(observable_moves) < 6:
            continue

        emp_sigma_rel = max(math.sqrt(sum(m * m for m in observable_moves) / len(observable_moves)), 0.005)
        range_half = 4.5 * emp_sigma_rel * abs(fv)
        est_sigma = sigma_mult_of_std * emp_sigma_rel * abs(fv)

        z_levels = [
            (0.05, -1.6449),
            (0.10, -1.2816),
            (0.25, -0.6745),
            (0.50, 0.0),
            (0.75, 0.6745),
            (0.90, 1.2816),
            (0.95, 1.6449),
        ]
        quantiles = [(p, fv + z * est_sigma) for p, z in z_levels]

        if abs(rv - fv) > 1.6449 * est_sigma:
            tail_events += 1

        # 1) Continuous numeric question (open bounds, M=200 -> cdf_size=201)
        num_scaling = ScalingSpec(
            range_min=fv - range_half,
            range_max=fv + range_half,
            open_lower_bound=True,
            open_upper_bound=True,
            inbound_outcome_count=200,
        )
        num_q = QuestionSpec(
            question_id=100000 + idx,
            post_id=100000 + idx,
            question_type="numeric",
            title=rec.get("question", ""),
            scaling=num_scaling,
        )
        num_bucket = resolution_to_bucket_index(rv, num_q)
        cdfs_num = {
            "uniform": synthesize_uniform_cdf(num_scaling),
            "naive_quantile": synthesize_naive_quantile_cdf(quantiles, num_scaling),
            "fat_tail_cdf": synthesize_fat_tail_cdf(
                quantiles,
                num_scaling,
                protective_weight=0.05,
                student_t_df=4.0,
                spread_inflation=spread_inflation,
            ),
        }
        pmfs_num = [cdf_to_pmf(cdfs_num[m]) for m in methods]
        peers_num = score_peer_spot(pmfs_num, num_bucket, "numeric")
        for j, m in enumerate(methods):
            num_base[m].append(
                score_baseline_spot(pmfs_num[j], num_bucket, "numeric", open_bounds_count=2)
            )
            num_peer[m].append(peers_num[j])

        # 2) Discrete question using non-200 inbound_outcome_count
        m_disc = discrete_outcome_counts[idx % len(discrete_outcome_counts)]
        disc_scaling = ScalingSpec(
            range_min=fv - range_half,
            range_max=fv + range_half,
            open_lower_bound=True,
            open_upper_bound=True,
            inbound_outcome_count=m_disc,
        )
        disc_q = QuestionSpec(
            question_id=200000 + idx,
            post_id=200000 + idx,
            question_type="discrete",
            title=rec.get("question", ""),
            scaling=disc_scaling,
        )
        disc_bucket = resolution_to_bucket_index(rv, disc_q)
        cdfs_disc = {
            "uniform": synthesize_uniform_cdf(disc_scaling),
            "naive_quantile": synthesize_naive_quantile_cdf(quantiles, disc_scaling),
            "fat_tail_cdf": synthesize_fat_tail_cdf(
                quantiles,
                disc_scaling,
                protective_weight=0.05,
                student_t_df=4.0,
                spread_inflation=spread_inflation,
            ),
        }
        pmfs_disc = [cdf_to_pmf(cdfs_disc[m]) for m in methods]
        peers_disc = score_peer_spot(pmfs_disc, disc_bucket, "discrete")
        for j, m in enumerate(methods):
            disc_base[m].append(
                score_baseline_spot(pmfs_disc[j], disc_bucket, "discrete", open_bounds_count=2)
            )
            disc_peer[m].append(peers_disc[j])

        evaluated += 1

    def _pack(base_map: dict[str, list[float]], peer_map: dict[str, list[float]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for m in methods:
            out[m] = {
                "baseline_spot_mean": round(_mean(base_map[m]), 4),
                "sim_peer_spot_mean": round(_mean(peer_map[m]), 4),
                "worst_10pct_baseline": round(
                    _mean(sorted(base_map[m])[: max(1, len(base_map[m]) // 10)]), 4
                ),
            }
        out["fat_tail_delta_vs_naive"] = {
            "baseline_spot_delta": round(
                out["fat_tail_cdf"]["baseline_spot_mean"]
                - out["naive_quantile"]["baseline_spot_mean"],
                4,
            ),
            "sim_peer_spot_delta": round(
                out["fat_tail_cdf"]["sim_peer_spot_mean"]
                - out["naive_quantile"]["sim_peer_spot_mean"],
                4,
            ),
            "worst_10pct_tail_rescue": round(
                out["fat_tail_cdf"]["worst_10pct_baseline"]
                - out["naive_quantile"]["worst_10pct_baseline"],
                4,
            ),
        }
        out["fat_tail_delta_vs_uniform"] = {
            "baseline_spot_delta": round(
                out["fat_tail_cdf"]["baseline_spot_mean"] - out["uniform"]["baseline_spot_mean"],
                4,
            ),
        }
        return out

    return {
        "regime": regime_name,
        "evaluated_series_points": evaluated,
        "realized_tail_exceedance_rate": round(tail_events / evaluated, 4) if evaluated else 0.0,
        "numeric_201_grid": _pack(num_base, num_peer),
        "discrete_non200_grid": _pack(disc_base, disc_peer),
    }


def run_continuous_cdf_backtest(
    continuous_records: list[dict[str, Any]],
    discrete_outcome_counts: list[int] | None = None,
    max_abs_rel_move: float | None = 5.0,
) -> dict[str, Any]:
    """Chronological continuous & discrete CDF backtest with explicit outlier-filter disclosure."""
    if not discrete_outcome_counts:
        discrete_outcome_counts = [61, 101, 121]

    valid: list[tuple[datetime, datetime, dict[str, Any], float, float, float]] = []
    excluded_missing_timestamps = 0
    excluded_nonpositive_freeze = 0
    excluded_extreme_moves = 0

    for r in continuous_records:
        raw_f = r.get("freeze_datetime")
        raw_r = r.get("resolution_date")
        if not raw_f or not raw_r:
            excluded_missing_timestamps += 1
            continue
        try:
            freeze_utc = parse_utc_timestamp(raw_f, date_only_end_of_day=False)
            res_utc = parse_utc_timestamp(raw_r, date_only_end_of_day=True)
        except ValueError:
            excluded_missing_timestamps += 1
            continue
        if res_utc < freeze_utc:
            raise ValueError("Resolution precedes forecast freeze")
        fv = float(r["freeze_value"])
        rv = float(r["resolved_value"])
        if abs(fv) < 1e-6 or not math.isfinite(fv) or not math.isfinite(rv):
            excluded_nonpositive_freeze += 1
            continue
        rel_move = (rv - fv) / abs(fv)
        if max_abs_rel_move is not None and abs(rel_move) > max_abs_rel_move:
            excluded_extreme_moves += 1
            continue
        valid.append((freeze_utc, res_utc, r, fv, rv, rel_move))

    if len(valid) < 20:
        return {
            "n": len(valid),
            "error": "insufficient_continuous_records",
            "excluded_missing_timestamps": excluded_missing_timestamps,
            "excluded_nonpositive_freeze": excluded_nonpositive_freeze,
            "excluded_extreme_move_count": excluded_extreme_moves,
        }

    return {
        "warmup_obs_per_series": 6,
        "discrete_grid_sizes_tested": discrete_outcome_counts,
        "outlier_filter_disclosure": {
            "max_abs_rel_move_threshold": max_abs_rel_move,
            "excluded_extreme_move_count": excluded_extreme_moves,
            "excluded_nonpositive_freeze": excluded_nonpositive_freeze,
            "excluded_missing_timestamps": excluded_missing_timestamps,
        },
        "calibrated_frontier_regime": _run_continuous_regime(
            valid,
            discrete_outcome_counts,
            sigma_mult_of_std=0.85,
            spread_inflation=1.10,
            regime_name="calibrated_frontier_0.85x_std",
        ),
        "overnarrow_stress_regime": _run_continuous_regime(
            valid,
            discrete_outcome_counts,
            sigma_mult_of_std=0.45,
            spread_inflation=1.35,
            regime_name="overnarrow_stress_0.45x_std",
        ),
    }


def run_metaculus_payload_contract_stress(metaculus_questions: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate payload construction & server-exact `_standardize_cdf()` across resolved questions."""
    passed_by_type: dict[str, int] = {}
    failed: list[dict[str, Any]] = []
    cdf_lengths_verified: dict[int, int] = {}

    for rec in metaculus_questions:
        try:
            q = QuestionSpec.from_record(rec)
            if q.question_type == "binary":
                payload = build_forecast_payload(q, probability_yes=0.618)
                disp = "61.8%"
            elif q.question_type == "multiple_choice":
                raw = {opt: (2.0 if i == 0 else 1.0) for i, opt in enumerate(q.options)}
                s = sum(raw.values())
                probs = {opt: v / s for opt, v in raw.items()}
                payload = build_forecast_payload(q, probability_yes_per_category=probs)
                disp = f"{q.options[0]}: {payload[0]['probability_yes_per_category'][q.options[0]]:.3f}"
            elif q.question_type in CONTINUOUS_QUESTION_TYPES:
                assert q.scaling is not None
                sc = q.scaling
                span = sc.range_max - sc.range_min
                mid = sc.range_min + 0.5 * span
                quantiles = [
                    (0.05, sc.range_min + 0.12 * span),
                    (0.25, sc.range_min + 0.35 * span),
                    (0.50, mid),
                    (0.75, sc.range_min + 0.65 * span),
                    (0.95, sc.range_min + 0.88 * span),
                ]
                cdf = synthesize_fat_tail_cdf(quantiles, sc, protective_weight=0.05)
                payload = build_forecast_payload(q, continuous_cdf=cdf, auto_standardize_cdf=False)
                cdf_len = len(payload[0]["continuous_cdf"])
                cdf_lengths_verified[cdf_len] = cdf_lengths_verified.get(cdf_len, 0) + 1
                disp = f"median={mid:.4g}, cdf_size={cdf_len}"
            else:
                raise ValueError(f"Unexpected type {q.question_type}")

            comment = build_private_comment_payload(
                q,
                reasoning_summary="Offline schema verification dry-run (not submitted).",
                forecast_display=disp,
            )
            assert comment["is_private"] is True and comment["included_forecast"] is True
            passed_by_type[q.question_type] = passed_by_type.get(q.question_type, 0) + 1
        except Exception as exc:
            failed.append({"question_id": rec.get("question_id"), "type": rec.get("type"), "error": str(exc)})

    return {
        "total_tested": len(metaculus_questions),
        "total_passed": sum(passed_by_type.values()),
        "total_failed": len(failed),
        "passed_by_type": passed_by_type,
        "cdf_lengths_verified": dict(sorted(cdf_lengths_verified.items())),
        "failures": failed[:10],
    }


def run_full_backtest(data_dir: Path) -> dict[str, Any]:
    meta = json.loads((data_dir / "metaculus_resolved_questions.json").read_text(encoding="utf-8"))
    fb = json.loads((data_dir / "forecastbench_resolved_history.json").read_text(encoding="utf-8"))

    disc_counts = sorted(
        {
            int(q["scaling"]["inbound_outcome_count"])
            for q in meta["questions"]
            if q["type"] == "discrete"
            and q["scaling"].get("inbound_outcome_count") not in (None, 200)
        }
    )

    binary_res = run_binary_platt_backtest(fb["binary_records"], min_samples=80)
    cont_res = run_continuous_cdf_backtest(
        fb["continuous_records"],
        discrete_outcome_counts=disc_counts[:6] or [61, 101, 121],
    )
    contract_res = run_metaculus_payload_contract_stress(meta["questions"])

    return {
        "metaculus_corpus_summary": meta["summary"],
        "forecastbench_summary": fb["summary"],
        "track1_binary_platt": binary_res,
        "track2_continuous_fat_tail_cdf": cont_res,
        "track3_metaculus_payload_contract": contract_res,
    }
