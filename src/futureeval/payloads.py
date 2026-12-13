"""Exact Metaculus POST /api/questions/forecast/ & private comment payload builder + validator.

Strictly read-only / offline builder: NEVER sends network POST mutations.
Matches the verified production schemas from `Metaculus/metaculus` (`questions/serializers/common.py`):
- `POST /api/questions/forecast/` expects a JSON ARRAY of forecast objects with exclusive type fields.
- `POST /api/comments/create/` requires `is_private=True` and `included_forecast=True`.
- Server bounds: binary and active MC options in `[0.001, 0.999]`; CDF exact 10-dec / 9-dec checks.
- Strict JSON serialization with `allow_nan=False`.
"""
from __future__ import annotations

import json
import math
from typing import Any, Sequence

from futureeval.cdf import standardize_cdf, validate_cdf_server_exact
from futureeval.models import CONTINUOUS_QUESTION_TYPES, QuestionSpec

BINARY_MIN_PROB = 0.001
BINARY_MAX_PROB = 0.999
MC_SERVER_MIN_PROB = 0.001
MC_SERVER_MAX_PROB = 0.999
MC_MIN_PROB = MC_SERVER_MIN_PROB
_MC_GRID_SCALE = 1_000_000  # 1e-6 exact integer simplex rounding grid


def _require_finite_number(val: object, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite, got {f}")
    return f


def serialize_json_strict(obj: Any) -> str:
    """Serialize JSON strictly rejecting NaN/Infinity (`allow_nan=False`)."""
    return json.dumps(obj, allow_nan=False)


def clamp_binary_probability(
    p: float,
    low: float = BINARY_MIN_PROB,
    high: float = BINARY_MAX_PROB,
) -> float:
    pf = _require_finite_number(p, "binary probability")
    return round(min(max(pf, low), high), 6)


def normalize_mc_probabilities(
    probs: dict[str, float],
    options: Sequence[str],
    min_prob: float = MC_MIN_PROB,
) -> dict[str, float]:
    """Enforce exact option key match, floor-first simplex allocation, and post-rounding verification.

    Distinguishes server active-option bounds `[0.001, 0.999]` from any higher caller target floor
    (e.g., `0.005`), allocates the floor first so normalization/rounding never dips below `min_prob`,
    and verifies the final rounded mapping sums to `1.0` with every entry in `[max(0.001, min_prob), 0.999]`.
    """
    if not options:
        raise ValueError("options must be non-empty")
    k = len(options)
    if k < 2:
        raise ValueError(f"multiple_choice requires >= 2 options, got {k}")
    if len(set(options)) != k:
        raise ValueError("multiple_choice options must be unique")

    missing = [opt for opt in options if opt not in probs]
    extra = [key for key in probs if key not in options]
    if missing or extra:
        raise ValueError(f"MC options mismatch: missing={missing}, extra={extra}")

    floor_val = _require_finite_number(min_prob, "min_prob")
    effective_min = max(floor_val, MC_SERVER_MIN_PROB)
    if effective_min * k > 1.0 + 1e-12:
        raise ValueError(f"min_prob={effective_min} infeasible for {k} options (sum exceeds 1.0)")

    raw: dict[str, float] = {}
    for opt in options:
        v = _require_finite_number(probs[opt], f"MC probability[{opt!r}]")
        if v < 0.0:
            raise ValueError(f"Negative MC probability for {opt!r}: {v}")
        raw[opt] = v

    # Floor-first exact simplex projection onto {x_i >= effective_min, sum x_i = 1.0}
    scale = _MC_GRID_SCALE
    min_int = int(math.ceil(effective_min * scale - 1e-12))
    if min_int * k > scale:
        # Handle exact boundary like k=200, min_prob=0.005 where min_int=5000, 200*5000=1_000_000
        raise ValueError(f"Rounded min_prob={effective_min} infeasible at 1e-6 precision for {k} options")
    max_int = min(int(round(MC_SERVER_MAX_PROB * scale)), scale - (k - 1) * min_int)

    if min_int * k == scale:
        # Exact uniform boundary (e.g. 200 options with 0.005 floor)
        rounded = {opt: round(min_int / scale, 6) for opt in options}
    else:
        total_raw = sum(raw.values())
        if total_raw <= 0.0:
            normed = {opt: 1.0 / k for opt in options}
        else:
            normed = {opt: raw[opt] / total_raw for opt in options}

        locked: set[str] = set()
        while True:
            rem_mass = 1.0 - len(locked) * effective_min
            unlocked = [opt for opt in options if opt not in locked]
            if not unlocked:
                break
            unlocked_sum = sum(normed[opt] for opt in unlocked)
            if unlocked_sum <= 0.0:
                for opt in unlocked:
                    normed[opt] = rem_mass / len(unlocked)
                break
            changed = False
            for opt in unlocked:
                scaled_val = normed[opt] * (rem_mass / unlocked_sum)
                if scaled_val < effective_min:
                    normed[opt] = effective_min
                    locked.add(opt)
                    changed = True
                else:
                    normed[opt] = scaled_val
            if not changed:
                break

        # Exact 1e-6 integer rounding with floor/cap preservation
        scaled_f = {opt: normed[opt] * scale for opt in options}
        ints = {opt: max(min_int, min(max_int, int(round(scaled_f[opt])))) for opt in options}
        residual = scale - sum(ints.values())

        while residual > 0:
            eligible = [opt for opt in options if ints[opt] < max_int]
            if not eligible:
                raise ValueError("No eligible MC option below max bound during rounding")
            eligible.sort(key=lambda o: (scaled_f[o] - ints[o], max_int - ints[o]), reverse=True)
            n_apply = min(residual, len(eligible))
            for opt in eligible[:n_apply]:
                ints[opt] += 1
            residual -= n_apply

        while residual < 0:
            eligible = [opt for opt in options if ints[opt] > min_int]
            if not eligible:
                raise ValueError("No eligible MC option above floor during rounding")
            eligible.sort(key=lambda o: (scaled_f[o] - ints[o], -(ints[o] - min_int)))
            n_apply = min(-residual, len(eligible))
            for opt in eligible[:n_apply]:
                ints[opt] -= 1
            residual += n_apply

        rounded = {opt: round(ints[opt] / scale, 6) for opt in options}

    # Post-rounding recheck
    total_final = sum(rounded.values())
    if abs(total_final - 1.0) > 1e-6:
        raise ValueError(f"Post-rounding MC probabilities sum to {total_final}, expected 1.0")
    for opt, val in rounded.items():
        if val < effective_min - 1e-12 or val < MC_SERVER_MIN_PROB or val > MC_SERVER_MAX_PROB:
            raise ValueError(
                f"Post-rounding MC probability for {opt!r} ({val}) violates [{effective_min}, {MC_SERVER_MAX_PROB}]"
            )
    return rounded


def build_forecast_payload(
    question: QuestionSpec,
    *,
    probability_yes: float | None = None,
    probability_yes_per_category: dict[str, float] | None = None,
    continuous_cdf: Sequence[float] | None = None,
    auto_standardize_cdf: bool = True,
) -> list[dict[str, Any]]:
    """Build exact JSON-array payload for `POST /api/questions/forecast/` (exclusive type fields)."""
    qtype = question.question_type
    base: dict[str, Any] = {
        "question": question.question_id,
    }

    if qtype == "binary":
        if probability_yes is None:
            raise ValueError("binary forecast requires probability_yes")
        base["probability_yes"] = clamp_binary_probability(probability_yes)
    elif qtype == "multiple_choice":
        if probability_yes_per_category is None:
            raise ValueError("multiple_choice forecast requires probability_yes_per_category")
        base["probability_yes_per_category"] = normalize_mc_probabilities(
            probability_yes_per_category, question.options, min_prob=MC_SERVER_MIN_PROB
        )
    elif qtype in CONTINUOUS_QUESTION_TYPES:
        if continuous_cdf is None:
            raise ValueError(f"{qtype} forecast requires continuous_cdf")
        assert question.scaling is not None
        if auto_standardize_cdf:
            cdf_list = standardize_cdf(
                continuous_cdf,
                open_lower_bound=question.scaling.open_lower_bound,
                open_upper_bound=question.scaling.open_upper_bound,
                expected_cdf_size=question.scaling.cdf_size,
            )
        else:
            cdf_list = [_require_finite_number(x, f"continuous_cdf[{i}]") for i, x in enumerate(continuous_cdf)]
        base["continuous_cdf"] = cdf_list
    else:
        raise ValueError(f"Unsupported question type: {qtype!r}")

    payload = [base]
    validate_forecast_payload(payload, question)
    return payload


def validate_forecast_payload(payload: list[dict[str, Any]], question: QuestionSpec) -> None:
    """Strict server-exact local contract validator mirroring Metaculus API serializer checks."""
    if not isinstance(payload, list) or len(payload) != 1:
        raise ValueError("Forecast payload for POST /api/questions/forecast/ must be a 1-element list")
    item = payload[0]
    if not isinstance(item, dict):
        raise ValueError("Forecast payload item must be a dict")
    if isinstance(item.get("question"), bool) or item.get("question") != question.question_id:
        raise ValueError(f"question ID mismatch: {item.get('question')} != {question.question_id}")

    qtype = question.question_type
    if qtype == "binary":
        expected_field = "probability_yes"
    elif qtype == "multiple_choice":
        expected_field = "probability_yes_per_category"
    elif qtype in CONTINUOUS_QUESTION_TYPES:
        expected_field = "continuous_cdf"
    else:
        raise ValueError(f"Unsupported question type: {qtype!r}")

    # Enforce exclusive type field and disallow unexpected fields
    allowed_keys = {"question", expected_field}
    extra_keys = set(item.keys()) - allowed_keys
    if extra_keys:
        raise ValueError(
            f"Forecast payload for {qtype} contains forbidden/non-exclusive keys: {sorted(extra_keys)}"
        )
    if expected_field not in item:
        raise ValueError(f"Forecast payload for {qtype} missing required field {expected_field!r}")

    if qtype == "binary":
        p = _require_finite_number(item.get("probability_yes"), "probability_yes")
        if not (BINARY_MIN_PROB <= p <= BINARY_MAX_PROB):
            raise ValueError(f"binary probability_yes out of [0.001, 0.999]: {p}")
    elif qtype == "multiple_choice":
        mapping = item.get("probability_yes_per_category")
        if not isinstance(mapping, dict):
            raise ValueError("multiple_choice requires probability_yes_per_category dict")
        if set(mapping.keys()) != set(question.options):
            raise ValueError("multiple_choice keys do not match exact question.options")
        total = 0.0
        for opt, val in mapping.items():
            vf = _require_finite_number(val, f"probability_yes_per_category[{opt!r}]")
            if not (MC_SERVER_MIN_PROB <= vf <= MC_SERVER_MAX_PROB):
                raise ValueError(
                    f"MC probability for option {opt!r} ({vf}) out of server bounds [0.001, 0.999]"
                )
            total += vf
        if not math.isclose(total, 1.0, rel_tol=1e-5, abs_tol=1e-5):
            raise ValueError(f"MC probabilities sum to {total}, expected 1.0")
    else:
        assert question.scaling is not None
        validate_cdf_server_exact(
            item.get("continuous_cdf"),  # type: ignore[arg-type]
            open_lower_bound=question.scaling.open_lower_bound,
            open_upper_bound=question.scaling.open_upper_bound,
            inbound_outcome_count=question.scaling.inbound_outcome_count,
        )

    # Verify strict JSON serializability (rejects NaN/Infinity anywhere)
    serialize_json_strict(payload)


def build_private_comment_payload(
    question: QuestionSpec,
    reasoning_summary: str,
    forecast_display: str,
) -> dict[str, Any]:
    """Build mandatory private comment payload for `POST /api/comments/create/`."""
    if not reasoning_summary.strip() or not forecast_display.strip():
        raise ValueError("Both reasoning_summary and forecast_display must be non-empty")
    text = f"{reasoning_summary.strip()}\n\nForecast: {forecast_display.strip()}"
    return {
        "on_post": question.post_id,
        "text": text,
        "is_private": True,
        "included_forecast": True,
    }
