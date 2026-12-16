"""Typed domain models for Metaculus FutureEval clean-room forecasting core."""
from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any


CONTINUOUS_QUESTION_TYPES = frozenset({"numeric", "discrete", "date"})
ALL_QUESTION_TYPES = frozenset({"binary", "multiple_choice", "numeric", "discrete", "date"})


class BudgetExhaustedError(RuntimeError):
    """Raised when OpenRouter `limit_remaining` is unknown, errored, non-positive, or below required reserve."""

    def __init__(
        self,
        remaining: float | None,
        minimum_required: float,
        *,
        reason: str = "below_minimum",
        is_api_error: bool = False,
    ) -> None:
        self.remaining = remaining if (remaining is not None and math.isfinite(remaining)) else None
        self.minimum_required = float(minimum_required)
        self.reason = reason
        self.is_api_error = bool(is_api_error)
        rem_str = f"${self.remaining:.4f}" if self.remaining is not None else "UNKNOWN"
        super().__init__(
            f"OpenRouter budget guard halted ({reason}): limit_remaining={rem_str} < required=${self.minimum_required:.4f}"
        )


@dataclass(frozen=True)
class ScalingSpec:
    """Metaculus continuous/discrete scaling contract."""

    range_min: float
    range_max: float
    open_lower_bound: bool = False
    open_upper_bound: bool = False
    zero_point: float | None = None
    inbound_outcome_count: int = 200

    def __post_init__(self) -> None:
        if self.range_max <= self.range_min:
            raise ValueError(
                f"range_max ({self.range_max}) must be strictly greater than range_min ({self.range_min})"
            )
        if self.inbound_outcome_count < 1:
            raise ValueError(f"inbound_outcome_count must be >= 1, got {self.inbound_outcome_count}")
        if self.zero_point is not None:
            if self.range_min <= self.zero_point <= self.range_max:
                raise ValueError(
                    f"zero_point ({self.zero_point}) must lie strictly outside [{self.range_min}, {self.range_max}]"
                )

    @property
    def cdf_size(self) -> int:
        return self.inbound_outcome_count + 1

    @property
    def open_bounds_count(self) -> int:
        return int(self.open_lower_bound) + int(self.open_upper_bound)

    @classmethod
    def from_api_dict(cls, scaling: dict[str, Any], question_type: str = "numeric") -> ScalingSpec:
        rmin = scaling.get("range_min")
        rmax = scaling.get("range_max")
        if rmin is None or rmax is None:
            raise ValueError("Missing range_min or range_max in scaling metadata")
        ioc = scaling.get("inbound_outcome_count")
        if ioc is None:
            if question_type == "discrete":
                raise ValueError("Discrete question missing required inbound_outcome_count")
            ioc = 200
        return cls(
            range_min=float(rmin),
            range_max=float(rmax),
            open_lower_bound=bool(scaling.get("open_lower_bound", False)),
            open_upper_bound=bool(scaling.get("open_upper_bound", False)),
            zero_point=(
                float(scaling["zero_point"]) if scaling.get("zero_point") is not None else None
            ),
            inbound_outcome_count=int(ioc),
        )


@dataclass(frozen=True)
class QuestionSpec:
    """Normalized Metaculus question metadata."""

    question_id: int
    post_id: int
    question_type: str
    title: str
    options: tuple[str, ...] = ()
    scaling: ScalingSpec | None = None
    question_weight: float = 1.0
    unit: str = ""
    actual_close_time: str | None = None
    actual_resolve_time: str | None = None
    open_time: str | None = None

    def __post_init__(self) -> None:
        if self.question_type not in ALL_QUESTION_TYPES:
            raise ValueError(f"Unsupported question_type: {self.question_type!r}")
        if self.question_type == "multiple_choice" and len(self.options) < 2:
            raise ValueError("multiple_choice question requires >= 2 options")
        if self.question_type in CONTINUOUS_QUESTION_TYPES and self.scaling is None:
            raise ValueError(f"{self.question_type} question requires ScalingSpec")

    @classmethod
    def from_record(cls, rec: dict[str, Any]) -> QuestionSpec:
        qtype = str(rec["type"])
        scaling = None
        if qtype in CONTINUOUS_QUESTION_TYPES:
            scaling = ScalingSpec.from_api_dict(rec["scaling"], question_type=qtype)
        opts = tuple(rec["options"]) if rec.get("options") else ()
        return cls(
            question_id=int(rec["question_id"]),
            post_id=int(rec["post_id"]),
            question_type=qtype,
            title=str(rec.get("title") or ""),
            options=opts,
            scaling=scaling,
            question_weight=float(rec.get("question_weight", 1.0) or 1.0),
            unit=str(rec.get("unit") or ""),
            actual_close_time=rec.get("actual_close_time"),
            actual_resolve_time=rec.get("actual_resolve_time"),
            open_time=rec.get("open_time"),
        )


@dataclass(frozen=True)
class TimedForecast:
    """Single forecaster prediction over a time interval for spot or time-averaged scoring."""

    forecaster_id: str
    pmf: tuple[float, ...]
    start_time: float
    end_time: float | None = None


@dataclass(frozen=True)
class ForecastScore:
    """Official Metaculus score + coverage result."""

    score: float
    coverage: float = 1.0


@dataclass(frozen=True)
class MarketQuote:
    """Normalized public prediction-market quote (Polymarket or Kalshi)."""

    venue: str
    market_id: str
    title: str
    probability_yes: float
    close_time_iso: str | None
    resolution_criteria: str
    resolution_source: str = ""
    bid_yes: float | None = None
    ask_yes: float | None = None
    volume: float | None = None
    url: str = ""
    raw_outcomes: tuple[str, ...] = ()
    observed_at: str | None = None


@dataclass(frozen=True)
class CriteriaDiffResult:
    """Audit outcome of the Resolution-Criteria Diff Gate."""

    accepted: bool
    confidence_score: float
    date_delta_days: float | None
    token_jaccard: float
    rejection_reasons: tuple[str, ...] = field(default_factory=tuple)
    warnings: tuple[str, ...] = field(default_factory=tuple)
