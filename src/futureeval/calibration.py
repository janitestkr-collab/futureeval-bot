"""Chronological Platt scaling & calibration guardrails (pure Python 3.12 stdlib).

Implements Metaculus `post 43356` logistic recalibration:
    p_cal = sigmoid(slope * logit(p_raw) + intercept)
with strict safety fallbacks:
- Cold-start guard (`n < min_samples`) -> identity fallback
- Single-class outcome guard -> identity fallback
- Non-positive slope guard (`slope <= min_slope`) -> identity fallback
- Extreme-probability clamping (`[0.02, 0.98]` default)
- Strict UTC-aware out-of-time chronological walk-forward (`prev.resolution_utc < target.freeze_utc`),
  rejecting records with missing or unparseable `freeze_datetime`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Sequence

from futureeval.markets import evidence_time
from futureeval.payloads import MC_SERVER_MIN_PROB, normalize_mc_probabilities
from futureeval.scoring import log_loss_binary


def sigmoid(z: float) -> float:
    if z >= 0.0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def logit(p: float, eps: float = 1e-6) -> float:
    pc = min(max(float(p), eps), 1.0 - eps)
    return math.log(pc / (1.0 - pc))


def pool_binary(votes: Sequence[tuple[str, float]]) -> float:
    """Pool one logit per family. Temper disagreement and near-certain predictions.

    A symmetric trimmed mean becomes a median for the default three seats.
    Independent, moderate agreement can earn up to 10% extremization. The
    temperature rises with family dispersion, low diversity and tail distance.
    """
    families: dict[str, set[float]] = {}
    for family, p in votes:
        if not family.strip() or not 0 <= p <= 1:
            raise ValueError("Invalid family vote")
        families.setdefault(family.strip().casefold(), set()).add(logit(p, eps=.001))
    if not families:
        raise ValueError("Empty committee")
    xs = sorted(math.fsum(group) / len(group) for group in families.values())
    n = len(xs)
    if n == 2:
        # There is no majority to identify a bad seat. Linear pooling limits
        # its leverage. Keep a soft temperature only beyond the central band.
        z = logit((sigmoid(xs[0]) + sigmoid(xs[1])) / 2)
        return sigmoid(z / (1 + .12 * max(0., abs(z) - 1)))
    trim = max(1, n // 5) if n >= 3 else 0
    core = xs[trim:n-trim]
    center = math.fsum(core) / len(core)
    dispersion = math.fsum(min(2., abs(x - center)) for x in xs) / n
    diversity = min(1., (n - 1) / 2)
    # Identical opinions provide no evidence of independent information.
    boost = 1 + .10 * diversity * math.exp(-2 * dispersion) if xs[0] != xs[-1] else 1.
    temperature = 1 + .15 * (1 - diversity) + .25 * dispersion + .12 * max(0., abs(center) - 1)
    return sigmoid(center * boost / temperature)


def parse_utc_timestamp(value: object, *, date_only_end_of_day: bool = False) -> datetime:
    """Strictly parse an ISO-8601 date or datetime into a UTC-aware `datetime`.

    For date-only strings (`YYYY-MM-DD`):
    - When `date_only_end_of_day=True` (used for resolution dates without a time-of-day),
      resolves to `23:59:59.999999+00:00` so same-day forecasts can never leak future outcomes.
    - When `date_only_end_of_day=False`, resolves to `00:00:00+00:00`.
    """
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing or empty timestamp: {value!r}")
    s = value.strip()
    if len(s) == 10 and s[4] == "-" and s[7] == "-":
        dt = datetime.fromisoformat(s)
        if date_only_end_of_day:
            return dt.replace(hour=23, minute=59, second=59, microsecond=999999, tzinfo=timezone.utc)
        return dt.replace(tzinfo=timezone.utc)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    dt = datetime.fromisoformat(s)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


@dataclass(frozen=True)
class PlattModel:
    """Fitted 2-parameter Platt logistic recalibrator."""

    slope: float = 1.0
    intercept: float = 0.0
    n_train: int = 0
    is_identity_fallback: bool = True
    fallback_reason: str = "unfitted"
    clamp_low: float = 0.02
    clamp_high: float = 0.98

    @property
    def confidence(self) -> float:
        return (1.0 / self.slope) if self.slope > 0 else float("inf")

    @property
    def bias(self) -> float:
        return (-self.intercept / self.slope) if self.slope > 0 else 0.0

    def predict_binary(self, raw_prob: float, apply_clamp: bool = True) -> float:
        if self.is_identity_fallback:
            p = float(raw_prob)
        else:
            p = sigmoid(self.slope * logit(raw_prob) + self.intercept)
        if apply_clamp:
            p = min(max(p, self.clamp_low), self.clamp_high)
        return p

    def predict_mc(
        self,
        raw_probs: dict[str, float],
        options: Sequence[str],
        min_prob: float = 0.005,
    ) -> dict[str, float]:
        # Respect server active-option floor [0.001, 0.999] while adapting bot target floor on large option sets
        effective_min = min(float(min_prob), 1.0 / len(options)) if options else float(min_prob)
        effective_min = max(effective_min, MC_SERVER_MIN_PROB)
        if self.is_identity_fallback:
            return normalize_mc_probabilities(raw_probs, options, min_prob=effective_min)
        # One shared inverse temperature preserves odds ratios. A binary
        # intercept has no meaningful class-specific interpretation here.
        inverse_temp = min(1.25, max(0.5, self.slope))
        adjusted = {opt: raw_probs[opt] ** inverse_temp for opt in options}
        return normalize_mc_probabilities(adjusted, options, min_prob=effective_min)


def fit_platt_scaler(
    raw_probs: Sequence[float],
    outcomes: Sequence[int],
    *,
    min_samples: int = 80,
    min_slope: float = 0.05,
    max_slope: float = 3.0,
    l2_prior_strength: float = 0.25,
    require_bic_gain: bool = False,
    clamp_low: float = 0.02,
    clamp_high: float = 0.98,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> PlattModel:
    """Fit 2-parameter Platt scaling via damped Newton-Raphson with identity-centered L2 prior."""
    n = len(raw_probs)
    if n != len(outcomes):
        raise ValueError(f"Length mismatch: raw_probs={n}, outcomes={len(outcomes)}")

    if any(not 0 <= p <= 1 for p in raw_probs) or any(y not in (0, 1) for y in outcomes):
        raise ValueError("Invalid calibration sample")
    if not math.isfinite(l2_prior_strength) or l2_prior_strength < 0:
        raise ValueError("Invalid prior strength")
    if n < min_samples:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason=f"cold_start(n={n}<{min_samples})",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    ys = [int(y) for y in outcomes]
    positives = sum(ys)
    if positives == 0 or positives == n:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason="single_class",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    xs = [logit(p) for p in raw_probs]
    if max(xs) - min(xs) < 1e-9:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason="zero_variance_features",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    def loss_fn(a: float, b: float) -> float:
        total = 0.5 * l2_prior_strength * ((a - 1.0) ** 2 + b * b)
        for x, y in zip(xs, ys):
            z = a * x + b
            if z >= 0.0:
                total += z + math.log1p(math.exp(-z)) - y * z
            else:
                total += math.log1p(math.exp(z)) - y * z
        return total

    a, b = 1.0, 0.0
    cur_loss = loss_fn(a, b)

    for _ in range(max_iter):
        g_a = l2_prior_strength * (a - 1.0)
        g_b = l2_prior_strength * b
        h_aa = l2_prior_strength
        h_ab = 0.0
        h_bb = l2_prior_strength

        for x, y in zip(xs, ys):
            p = sigmoid(a * x + b)
            diff = p - y
            w = max(p * (1.0 - p), 1e-9)
            g_a += diff * x
            g_b += diff
            h_aa += w * x * x
            h_ab += w * x
            h_bb += w

        det = h_aa * h_bb - h_ab * h_ab
        if det <= 1e-15:
            break

        step_a = -(h_bb * g_a - h_ab * g_b) / det
        step_b = -(-h_ab * g_a + h_aa * g_b) / det

        alpha = 1.0
        accepted = False
        while alpha >= 1e-6:
            na = a + alpha * step_a
            nb = b + alpha * step_b
            nl = loss_fn(na, nb)
            if nl <= cur_loss + 1e-12:
                a, b, cur_loss = na, nb, nl
                accepted = True
                break
            alpha *= 0.5
        if not accepted or (abs(alpha * step_a) < tol and abs(alpha * step_b) < tol):
            break

    if math.isnan(a) or math.isnan(b) or a <= min_slope:
        return PlattModel(
            slope=1.0,
            intercept=0.0,
            n_train=n,
            is_identity_fallback=True,
            fallback_reason=f"non_positive_slope(a={a:.4f})",
            clamp_low=clamp_low,
            clamp_high=clamp_high,
        )

    a = min(a, max_slope)
    fitted = PlattModel(
        slope=round(a, 6),
        intercept=round(b, 6),
        n_train=n,
        is_identity_fallback=False,
        fallback_reason="ok",
        clamp_low=clamp_low,
        clamp_high=clamp_high,
    )
    if require_bic_gain:
        # Compare the actual clamped forecasts on known labels only. A BIC-style
        # penalty charges (2 / 2) * log(n) nats for slope and intercept.
        identity = PlattModel(n_train=n, fallback_reason="insufficient_log_gain",
                              clamp_low=clamp_low, clamp_high=clamp_high)
        gain = math.fsum(log_loss_binary(identity.predict_binary(p), y)
                         - log_loss_binary(fitted.predict_binary(p), y) for p, y in zip(raw_probs, ys))
        if gain <= math.log(n):
            return identity
    return fitted


@dataclass(frozen=True)
class CalibrationHistory:
    """Private, frozen independent pools. No titles, member prompts, or market prices."""

    observations: tuple[tuple[datetime, float, int], ...]

    @classmethod
    def from_records(cls, records: Sequence[dict]) -> CalibrationHistory:
        seen = set()
        samples = []
        for row in records:
            freeze = evidence_time(row["freeze_datetime"])
            resolved = evidence_time(row["resolution_date"])
            p, y = row["raw_prob"], row["outcome"]
            if (not row["id"] or row["id"] in seen or not freeze or not resolved or freeze >= resolved
                    or not 0 <= p <= 1 or y not in (0, 1)):
                raise ValueError("Invalid frozen calibration record")
            seen.add(row["id"])
            samples.append((resolved, p, y))
        return cls(tuple(samples))

    def before(self, opening: str | None) -> PlattModel:
        cutoff = evidence_time(opening)
        if cutoff is None:
            return PlattModel()
        train = [(p, y) for resolved, p, y in self.observations if resolved < cutoff]
        return fit_platt_scaler([p for p, _ in train], [y for _, y in train],
                                min_samples=80, l2_prior_strength=4., require_bic_gain=True)


def chronological_platt_walkforward(
    records: Sequence[dict],
    *,
    prob_key: str = "raw_prob",
    outcome_key: str = "outcome",
    freeze_date_key: str = "freeze_datetime",
    resolution_date_key: str = "resolution_date",
    min_samples: int = 80,
    l2_prior_strength: float = 0.25,
    require_bic_gain: bool = False,
    clamp_low: float = 0.02,
    clamp_high: float = 0.98,
) -> list[dict]:
    """Strict leak-free UTC-aware out-of-time chronological walk-forward Platt recalibration.

    Requirements:
    - Every record MUST have a valid `freeze_date_key` AND `resolution_date_key` (missing or
      unparseable timestamps raise `ValueError` instead of falling back to resolution time).
    - Converts all timezone-offset timestamps to UTC before comparison.
    - Trains on historical question `j` ONLY when `j.resolution_utc < i.freeze_utc` (strict `<`).
    """
    parsed_items: list[tuple[datetime, datetime, dict]] = []
    for idx, rec in enumerate(records):
        raw_freeze = rec.get(freeze_date_key)
        raw_res = rec.get(resolution_date_key)
        if raw_freeze is None or str(raw_freeze).strip() == "":
            raise ValueError(f"Record index {idx} (id={rec.get('id')!r}) missing required {freeze_date_key!r}")
        if raw_res is None or str(raw_res).strip() == "":
            raise ValueError(f"Record index {idx} (id={rec.get('id')!r}) missing required {resolution_date_key!r}")
        freeze_utc = parse_utc_timestamp(raw_freeze, date_only_end_of_day=False)
        res_utc = parse_utc_timestamp(raw_res, date_only_end_of_day=True)
        if res_utc < freeze_utc:
            raise ValueError(
                f"Record index {idx} (id={rec.get('id')!r}) has inverted timestamps: "
                f"resolution_utc ({res_utc.isoformat()}) < freeze_utc ({freeze_utc.isoformat()})"
            )
        if rec[outcome_key] not in (0, 1) or not 0 <= float(rec[prob_key]) <= 1:
            raise ValueError("Invalid forecast or outcome")
        parsed_items.append((freeze_utc, res_utc, rec))

    parsed_items.sort(key=lambda item: (item[0], item[1], str(item[2].get("id") or "")))

    results: list[dict] = []
    last_freeze = None
    for target_freeze_utc, target_res_utc, rec in parsed_items:
        # All questions frozen together see exactly the same historical labels.
        if last_freeze != target_freeze_utc:
            prior = [row for _, resolved, row in parsed_items if resolved < target_freeze_utc]
            model = fit_platt_scaler(
                [float(row[prob_key]) for row in prior], [row[outcome_key] for row in prior],
                min_samples=min_samples, l2_prior_strength=l2_prior_strength,
                require_bic_gain=require_bic_gain,
                clamp_low=clamp_low, clamp_high=clamp_high,
            )
            last_freeze = target_freeze_utc
        raw_p = float(rec[prob_key])
        cal_p = model.predict_binary(raw_p, apply_clamp=True)
        clamped_p = min(max(raw_p, clamp_low), clamp_high)
        results.append(
            {
                "id": rec.get("id"),
                "source": rec.get("source"),
                "freeze_date": target_freeze_utc.isoformat(),
                "resolution_date": target_res_utc.isoformat(),
                "outcome": int(rec[outcome_key]),
                "raw_prob": raw_p,
                "clamped_prob": clamped_p,
                "platt_prob": cal_p,
                "train_n": model.n_train,
                "slope": model.slope,
                "intercept": model.intercept,
                "fallback_reason": model.fallback_reason,
                "used_platt": not model.is_identity_fallback,
            }
        )
    return results
