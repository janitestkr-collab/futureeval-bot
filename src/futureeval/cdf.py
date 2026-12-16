"""Metaculus CDF standardization & Fat-Tail CDF synthesis (pure Python 3.12 stdlib).

Implements:
1. Exact Metaculus server-parity `_standardize_cdf()` supporting BOTH `cdf_size = 201` (continuous)
   AND `cdf_size = inbound_outcome_count + 1` (discrete, e.g. 11, 29, 62, 102, 122, 302),
   matching Metaculus server validation (`questions/serializers/common.py`) verbatim:
   - 10-decimal CDF rounding and 9-decimal inbound PMF diff & floor rounding
   - Closed bounds forced to exact 0.0 / 1.0
   - Open bounds guaranteed >= 0.001 mass outside each open bound
   - Every rounded inbound step >= round(0.01 / inbound_outcome_count, 9)
   - Every rounded inbound step <= 0.2 * (200 / inbound_outcome_count) (= 40 / M)
2. Fritsch-Carlson monotone piecewise cubic Hermite interpolation (PCHIP)
3. Exact Student-t CDF (closed form for nu=4; Lentz regularized incomplete beta for general nu > 0)
4. Fat-Tail CDF synthesis mixes PCHIP with local Gaussian and broad Student-t
   kernels before constrained projection with a baseline-relative mass floor.
"""
from __future__ import annotations

import math
from typing import Sequence

from futureeval.models import ScalingSpec
from futureeval.scoring import scaled_to_unscaled

DEFAULT_INBOUND_OUTCOME_COUNT = 200
OPEN_BOUND_MIN_TAIL = 0.001
UNIFORM_FLOOR_MASS = 0.01
_CDF_GRID_UNIT = 1_000_000_000  # 1e-9 exact integer step grid (immune to 9/10-decimal rounding drift)


def _ensure_finite_float(val: object, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{label} must be a real finite number, got {type(val).__name__}")
    f = float(val)
    if not math.isfinite(f):
        raise ValueError(f"{label} must be finite, got {f}")
    return f


def np_round(x: float, decimals: int = 0) -> float:
    """Exact pure-stdlib equivalent of NumPy float64 `np.round(x, decimals)`.

    Matches Metaculus server `np.round(...)` in `questions/serializers/common.py`:
    multiplies by `10.0 ** decimals`, rounds half-to-even to nearest integer, and
    divides back by `10.0 ** decimals`.
    """
    f = float(x)
    if not math.isfinite(f):
        return f
    if decimals == 0:
        return float(round(f))
    scale = 10.0 ** decimals
    return round(f * scale) / scale


def max_pmf_cap(cdf_size: int) -> float:
    """Metaculus maximum per-bucket PMF growth cap (`0.2 * 200 / M = 40 / M`)."""
    inbound = cdf_size - 1
    if inbound < 1:
        raise ValueError(f"cdf_size must be >= 2, got {cdf_size}")
    return 0.2 * (DEFAULT_INBOUND_OUTCOME_COUNT / inbound)


def min_pmf_floor(cdf_size: int) -> float:
    """Metaculus server-exact minimum per-bucket PMF step floor (`np_round(0.01 / M, 9)`)."""
    inbound = cdf_size - 1
    if inbound < 1:
        raise ValueError(f"cdf_size must be >= 2, got {cdf_size}")
    return np_round(UNIFORM_FLOOR_MASS / inbound, 9)


def validate_cdf_server_exact(
    cdf: Sequence[float],
    *,
    open_lower_bound: bool,
    open_upper_bound: bool,
    inbound_outcome_count: int,
) -> list[float]:
    """Validate a CDF with ZERO tolerance slack against Metaculus server equations.

    Mirrors `Metaculus/metaculus` `questions/serializers/common.py`:
    - CDF rounded to 10 decimals
    - Adjacent diffs rounded to 9 decimals
    - `min_diff = round(0.01 / inbound_outcome_count, 9)`
    - `max_diff = 0.2 * 200 / inbound_outcome_count`
    - Strict endpoint checks (`>= 0.001` or `== 0.0`; `<= 0.999` or `== 1.0`)
    """
    if inbound_outcome_count < 1:
        raise ValueError(f"inbound_outcome_count must be >= 1, got {inbound_outcome_count}")
    expected_len = inbound_outcome_count + 1
    if not isinstance(cdf, (list, tuple)) or len(cdf) != expected_len:
        raise ValueError(
            f"continuous_cdf length mismatch: expected {expected_len}, "
            f"got {len(cdf) if isinstance(cdf, (list, tuple)) else type(cdf).__name__}"
        )

    rounded_cdf = [np_round(_ensure_finite_float(x, f"continuous_cdf[{i}]"), 10) for i, x in enumerate(cdf)]

    if open_lower_bound:
        if not (rounded_cdf[0] >= OPEN_BOUND_MIN_TAIL):
            raise ValueError(f"Open lower bound requires cdf[0] >= 0.001, got {rounded_cdf[0]}")
    else:
        if rounded_cdf[0] != 0.0:
            raise ValueError(f"Closed lower bound requires cdf[0] == 0.0, got {rounded_cdf[0]}")

    if open_upper_bound:
        if not (rounded_cdf[-1] <= 1.0 - OPEN_BOUND_MIN_TAIL):
            raise ValueError(f"Open upper bound requires cdf[-1] <= 0.999, got {rounded_cdf[-1]}")
    else:
        if rounded_cdf[-1] != 1.0:
            raise ValueError(f"Closed upper bound requires cdf[-1] == 1.0, got {rounded_cdf[-1]}")

    min_diff = np_round(UNIFORM_FLOOR_MASS / inbound_outcome_count, 9)
    max_diff = 0.2 * DEFAULT_INBOUND_OUTCOME_COUNT / inbound_outcome_count

    for i in range(inbound_outcome_count):
        diff = np_round(rounded_cdf[i + 1] - rounded_cdf[i], 9)
        if diff < min_diff:
            raise ValueError(
                f"CDF step {i + 1} ({diff:.9f}) violates server minimum floor {min_diff:.9f}"
            )
        if diff > max_diff:
            raise ValueError(
                f"CDF step {i + 1} ({diff:.9f}) exceeds server maximum PMF cap {max_diff:.9f}"
            )

    return rounded_cdf


def standardize_cdf(
    raw_cdf: Sequence[float],
    open_lower_bound: bool,
    open_upper_bound: bool,
    expected_cdf_size: int | None = None,
    *,
    protect_support: bool = False,
) -> list[float]:
    """Server-exact implementation of Metaculus `_standardize_cdf()`.

    Constructs the standardized CDF on an exact `1e-9` integer grid with box-constrained
    clamped water-filling (NEVER renormalizing capped bins past `40 / M`), guaranteeing
    100% pass rate against `validate_cdf_server_exact()` across all `M` and bound combinations.
    """
    n = len(raw_cdf)
    if n < 2:
        raise ValueError(f"CDF must have length >= 2, got {n}")
    if expected_cdf_size is not None and n != expected_cdf_size:
        raise ValueError(f"Expected cdf_size={expected_cdf_size}, got {n}")

    cdf = [_ensure_finite_float(x, f"raw_cdf[{i}]") for i, x in enumerate(raw_cdf)]
    for i, val in enumerate(cdf):
        if val < -1e-9 or val > 1.0 + 1e-9:
            raise ValueError(f"CDF value out of [0, 1] at index {i}: {val}")
        cdf[i] = min(max(val, 0.0), 1.0)
        if i > 0 and cdf[i] < cdf[i - 1] - 1e-9:
            raise ValueError(
                f"CDF must be non-decreasing: cdf[{i - 1}]={cdf[i - 1]} > cdf[{i}]={cdf[i]}"
            )
        if i > 0 and cdf[i] < cdf[i - 1]:
            cdf[i] = cdf[i - 1]

    inbound = n - 1
    scale_lower_to = 0.0 if open_lower_bound else cdf[0]
    scale_upper_to = 1.0 if open_upper_bound else cdf[-1]
    rescaled_inbound_mass = scale_upper_to - scale_lower_to

    if rescaled_inbound_mass <= 1e-12:
        rescaled_vals = [i / inbound for i in range(n)]
    else:
        rescaled_vals = [(v - scale_lower_to) / rescaled_inbound_mass for v in cdf]

    # Step 1: Apply uniform minimum step floor and open-bound tail floors
    standardized: list[float] = []
    for i, rf in enumerate(rescaled_vals):
        loc = i / inbound
        if open_lower_bound and open_upper_bound:
            val = 0.988 * rf + 0.01 * loc + 0.001
        elif open_lower_bound:
            val = 0.989 * rf + 0.01 * loc + 0.001
        elif open_upper_bound:
            val = 0.989 * rf + 0.01 * loc
        else:
            val = 0.99 * rf + 0.01 * loc
        standardized.append(val)

    inbound_pmf = [max(0.0, standardized[i] - standardized[i - 1]) for i in range(1, n)]

    # Step 2: Exact 1e-9 integer bounds matching server NumPy 9-decimal diff & floor checks
    unit = _CDF_GRID_UNIT
    min_diff = np_round(UNIFORM_FLOOR_MASS / inbound, 9)
    min_step_int = int(round(min_diff * unit))
    while np_round(min_step_int / unit, 9) < min_diff:
        min_step_int += 1

    # Baseline spot = 50 * ln(p / reference). Reserve slightly more than
    # exp(-2) of each legal bucket's reference mass, rounding UP on the lattice.
    # The constrained projection redistributes only what the thin bins need.
    tail_floor = OPEN_BOUND_MIN_TAIL
    if protect_support:
        reference = (1 - 0.05 * (int(open_lower_bound) + int(open_upper_bound))) / inbound
        min_step_int = max(min_step_int, math.ceil(0.14 * reference * unit))
        tail_floor = 0.14 * 0.05

    max_diff = 0.2 * DEFAULT_INBOUND_OUTCOME_COUNT / inbound
    max_step_int = min(unit, int(math.floor(max_diff * unit)))
    while max_step_int > 0 and np_round(max_step_int / unit, 9) > max_diff:
        max_step_int -= 1

    if min_step_int > max_step_int:
        raise ValueError(f"Infeasible CDF constraints for inbound_outcome_count={inbound}")

    lo_min = math.ceil(tail_floor * unit) if open_lower_bound else 0
    hi_max = unit - math.ceil(tail_floor * unit) if open_upper_bound else unit

    if open_lower_bound:
        lo_int = max(lo_min, min(hi_max, int(math.ceil(standardized[0] * unit - 1e-12))))
    else:
        lo_int = 0

    if open_upper_bound:
        hi_int = min(hi_max, max(lo_min, int(math.floor(standardized[-1] * unit + 1e-12))))
    else:
        hi_int = unit

    min_total_mass_int = inbound * min_step_int
    max_total_mass_int = inbound * max_step_int

    if hi_max - lo_min < min_total_mass_int:
        raise ValueError(f"Available mass [{lo_min}, {hi_max}] cannot satisfy {inbound} steps of {min_step_int}")

    # Expand inbound span minimally when 9-decimal floor rounding makes M * min_diff slightly > 0.01
    # (e.g., M=29 constant input where 29 * 0.000344828 = 0.010000012 > 0.01).
    if hi_int - lo_int < min_total_mass_int:
        deficit = min_total_mass_int - (hi_int - lo_int)
        lo_slack = lo_int - lo_min
        hi_slack = hi_max - hi_int
        take_lo = min(lo_slack, (deficit + 1) // 2)
        take_hi = min(hi_slack, deficit - take_lo)
        lo_int -= take_lo
        hi_int += take_hi
        rem_def = deficit - take_lo - take_hi
        if rem_def > 0:
            extra_lo = min(lo_int - lo_min, rem_def)
            lo_int -= extra_lo
            rem_def -= extra_lo
        if rem_def > 0:
            extra_hi = min(hi_max - hi_int, rem_def)
            hi_int += extra_hi
            rem_def -= extra_hi
        if rem_def > 0:
            raise ValueError("Could not satisfy minimum CDF step mass within open/closed bounds")

    target_mass_int = hi_int - lo_int
    if target_mass_int > max_total_mass_int:
        raise ValueError("Target inbound mass exceeds total PMF cap capacity")

    # Step 3: Exact box-constrained continuous scaling into [min_f, max_f] summing to target_f
    min_f = min_step_int / unit
    max_f = max_step_int / unit
    target_f = target_mass_int / unit

    if not any(x > 0.0 for x in inbound_pmf) or target_mass_int == min_total_mass_int:
        w = [target_f / inbound] * inbound
    else:
        def _clamped_bins(scale: float) -> list[float]:
            return [min(max_f, max(min_f, scale * x)) for x in inbound_pmf]

        s_at_1 = sum(_clamped_bins(1.0))
        if abs(s_at_1 - target_f) <= 1e-13:
            w = _clamped_bins(1.0)
        else:
            if s_at_1 < target_f:
                lo_s, hi_s = 1.0, 1.0
                for _ in range(120):
                    if sum(_clamped_bins(hi_s)) >= target_f:
                        break
                    hi_s *= 2.0
                else:
                    raise ValueError("Could not find scale restoring target inbound mass under PMF cap")
            else:
                lo_s, hi_s = 0.0, 1.0

            for _ in range(90):
                mid_s = 0.5 * (lo_s + hi_s)
                if sum(_clamped_bins(mid_s)) < target_f:
                    lo_s = mid_s
                else:
                    hi_s = mid_s
            w = _clamped_bins(0.5 * (lo_s + hi_s))

    # Step 4: Exact integer rounding onto 1e-9 steps summing strictly to target_mass_int
    scaled_w = [wi * unit for wi in w]
    steps = [max(min_step_int, min(max_step_int, int(round(sw)))) for sw in scaled_w]
    residual = target_mass_int - sum(steps)

    while residual > 0:
        eligible = [i for i in range(inbound) if steps[i] < max_step_int]
        if not eligible:
            raise ValueError("No eligible CDF bin with headroom below max_step_int")
        eligible.sort(key=lambda i: (scaled_w[i] - steps[i], max_step_int - steps[i]), reverse=True)
        n_apply = min(residual, len(eligible))
        for i in eligible[:n_apply]:
            steps[i] += 1
        residual -= n_apply

    while residual < 0:
        eligible = [i for i in range(inbound) if steps[i] > min_step_int]
        if not eligible:
            raise ValueError("No eligible CDF bin with slack above min_step_int")
        eligible.sort(key=lambda i: (scaled_w[i] - steps[i], -(steps[i] - min_step_int)))
        n_apply = min(-residual, len(eligible))
        for i in eligible[:n_apply]:
            steps[i] -= 1
        residual += n_apply

    # Step 5: Exact cumulative sum on the 1e-9 grid
    out_cdf: list[float] = []
    acc = lo_int
    out_cdf.append(0.0 if not open_lower_bound else np_round(acc / unit, 10))
    for step_int in steps:
        acc += step_int
        out_cdf.append(np_round(acc / unit, 10))

    if not open_lower_bound:
        out_cdf[0] = 0.0
    if not open_upper_bound:
        out_cdf[-1] = 1.0

    # Defense-in-depth: verify exact Metaculus server equations before returning
    return validate_cdf_server_exact(
        out_cdf,
        open_lower_bound=open_lower_bound,
        open_upper_bound=open_upper_bound,
        inbound_outcome_count=inbound,
    )


# --- Exact Special Functions for Student-t Fat-Tail CDF (Pure Stdlib) ---


def _betacf(a: float, b: float, x: float, max_iter: int = 200, eps: float = 3e-14) -> float:
    """Modified Lentz's continued fraction for regularized incomplete beta I_x(a, b)."""
    fpmin = 1e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def regularized_incomplete_beta(a: float, b: float, x: float) -> float:
    """Regularized incomplete beta function I_x(a, b) accurate to ~1e-13."""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    ln_bt = (
        math.lgamma(a + b)
        - math.lgamma(a)
        - math.lgamma(b)
        + a * math.log(x)
        + b * math.log(1.0 - x)
    )
    bt = math.exp(ln_bt)
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def student_t_cdf(x: float, df: float = 4.0) -> float:
    """Exact Student-t CDF for arbitrary df > 0 (fast exact closed form at df=4)."""
    if df <= 0.0:
        raise ValueError(f"df must be > 0, got {df}")
    if x == 0.0:
        return 0.5
    if df == 4.0:
        u = x / math.sqrt(4.0 + x * x)
        return 0.5 + 0.25 * u * (3.0 - u * u)
    t2 = x * x
    ib = regularized_incomplete_beta(0.5 * df, 0.5, df / (df + t2))
    return 1.0 - 0.5 * ib if x > 0.0 else 0.5 * ib


def student_t_ppf_approx(q: float, df: float = 4.0) -> float:
    """High-precision Student-t inverse CDF via bracketed bisection."""
    if not (0.0 < q < 1.0):
        raise ValueError(f"q must be in (0, 1), got {q}")
    if abs(q - 0.5) < 1e-15:
        return 0.0
    lo, hi = -1.0, 1.0
    while student_t_cdf(lo, df) > q:
        lo *= 2.0
    while student_t_cdf(hi, df) < q:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if student_t_cdf(mid, df) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# --- Fritsch-Carlson Monotone PCHIP Interpolation (Pure Stdlib) ---


def pchip_slopes(xs: Sequence[float], ys: Sequence[float]) -> list[float]:
    """Compute Fritsch-Carlson shape-preserving monotone slopes at knots (xs, ys)."""
    n = len(xs)
    if n < 2 or len(ys) != n:
        raise ValueError("xs and ys must have equal length >= 2")
    h = [xs[i + 1] - xs[i] for i in range(n - 1)]
    if any(dx <= 0.0 for dx in h):
        raise ValueError("xs must be strictly increasing")
    delta = [(ys[i + 1] - ys[i]) / h[i] for i in range(n - 1)]
    if n == 2:
        return [delta[0], delta[0]]

    d = [0.0] * n
    for k in range(1, n - 1):
        if delta[k - 1] * delta[k] > 0.0:
            w1 = 2.0 * h[k] + h[k - 1]
            w2 = h[k] + 2.0 * h[k - 1]
            d[k] = (w1 + w2) / (w1 / delta[k - 1] + w2 / delta[k])
        else:
            d[k] = 0.0

    d0 = ((2.0 * h[0] + h[1]) * delta[0] - h[0] * delta[1]) / (h[0] + h[1])
    if d0 * delta[0] <= 0.0:
        d0 = 0.0
    elif delta[0] * delta[1] < 0.0 and abs(d0) > abs(3.0 * delta[0]):
        d0 = 3.0 * delta[0]
    d[0] = d0

    dn = ((2.0 * h[-1] + h[-2]) * delta[-1] - h[-1] * delta[-2]) / (h[-1] + h[-2])
    if dn * delta[-1] <= 0.0:
        dn = 0.0
    elif delta[-1] * delta[-2] < 0.0 and abs(dn) > abs(3.0 * delta[-1]):
        dn = 3.0 * delta[-1]
    d[-1] = dn
    return d


def pchip_eval(
    xs: Sequence[float],
    ys: Sequence[float],
    slopes: Sequence[float],
    x: float,
) -> float:
    """Evaluate Fritsch-Carlson PCHIP interpolant at scalar x (clamped at endpoints)."""
    if x <= xs[0]:
        return ys[0]
    if x >= xs[-1]:
        return ys[-1]
    lo, hi = 0, len(xs) - 2
    while lo <= hi:
        mid = (lo + hi) // 2
        if xs[mid] <= x <= xs[mid + 1]:
            k = mid
            break
        if x < xs[mid]:
            hi = mid - 1
        else:
            lo = mid + 1
    else:
        k = len(xs) - 2

    h = xs[k + 1] - xs[k]
    t = (x - xs[k]) / h
    t2 = t * t
    t3 = t2 * t
    h00 = 2.0 * t3 - 3.0 * t2 + 1.0
    h10 = t3 - 2.0 * t2 + t
    h01 = -2.0 * t3 + 3.0 * t2
    h11 = t3 - t2
    return h00 * ys[k] + h10 * h * slopes[k] + h01 * ys[k + 1] + h11 * h * slopes[k + 1]


def synthesize_fat_tail_cdf(
    quantiles: Sequence[tuple[float, float]],
    scaling: ScalingSpec,
    protective_weight: float = 0.05,
    student_t_df: float = 4.0,
    spread_inflation: float = 1.0,
    protective_scale_mult: float = 1.75,
) -> list[float]:
    """Mix the shape-preserving interpolant with local Gaussian and broad Student-t kernels."""
    if not all(math.isfinite(x) and x > 0 for x in (student_t_df, spread_inflation, protective_scale_mult)):
        raise ValueError("Kernel parameters must be finite and positive")
    if len(quantiles) < 2:
        raise ValueError("At least 2 (prob, value) quantiles are required")
    if not (0.0 <= protective_weight <= 0.5):
        raise ValueError(f"protective_weight must be in [0, 0.5], got {protective_weight}")

    pairs = sorted(
        ((_ensure_finite_float(p, "quantile_p"), _ensure_finite_float(x, "quantile_x")) for p, x in quantiles),
        key=lambda t: t[0],
    )
    ps = [p for p, _ in pairs]
    if any(p <= 0.0 or p >= 1.0 for p in ps):
        raise ValueError("Quantile probabilities must lie strictly in (0, 1)")
    for i in range(1, len(ps)):
        if ps[i] <= ps[i - 1]:
            raise ValueError("Quantile probabilities must be strictly increasing")

    us = [scaled_to_unscaled(x, scaling) for _, x in pairs]
    for i in range(1, len(us)):
        if us[i] < us[i - 1]:
            raise ValueError("Quantiles must be non-decreasing")
    for i in range(1, len(us)):
        if us[i] <= us[i - 1]:
            us[i] = us[i - 1] + 1e-6

    def _interp_u_at(target_p: float) -> float:
        if target_p <= ps[0]:
            return us[0]
        if target_p >= ps[-1]:
            return us[-1]
        for i in range(len(ps) - 1):
            if ps[i] <= target_p <= ps[i + 1]:
                frac = (target_p - ps[i]) / (ps[i + 1] - ps[i])
                return us[i] + frac * (us[i + 1] - us[i])
        return us[-1]

    u50 = _interp_u_at(0.50)
    u25 = _interp_u_at(0.25)
    u75 = _interp_u_at(0.75)
    iqr = max(u75 - u25, 0.02)

    if spread_inflation != 1.0:
        us = [u50 + spread_inflation * (u - u50) for u in us]
        iqr *= spread_inflation

    t75 = student_t_ppf_approx(0.75, df=student_t_df)
    sigma_core = max(iqr / (2.0 * t75), 0.015)
    sigma_prot = max(sigma_core * protective_scale_mult, 0.12)

    knot_u = list(us)
    knot_p = list(ps)

    u_low_ext = min(0.0, us[0]) - 3.5 * sigma_core
    p_low_ext = min(ps[0] * 0.15, student_t_cdf((u_low_ext - u50) / sigma_core, df=student_t_df))
    if not scaling.open_lower_bound:
        if knot_u[0] > 0.0:
            knot_u.insert(0, 0.0)
            knot_p.insert(0, 0.0)
    else:
        if u_low_ext < knot_u[0]:
            knot_u.insert(0, u_low_ext)
            knot_p.insert(0, max(1e-5, p_low_ext))

    u_hi_ext = max(1.0, us[-1]) + 3.5 * sigma_core
    p_hi_ext = max(1.0 - (1.0 - ps[-1]) * 0.15, student_t_cdf((u_hi_ext - u50) / sigma_core, df=student_t_df))
    if not scaling.open_upper_bound:
        if knot_u[-1] < 1.0:
            knot_u.append(1.0)
            knot_p.append(1.0)
    else:
        if u_hi_ext > knot_u[-1]:
            knot_u.append(u_hi_ext)
            knot_p.append(min(1.0 - 1e-5, p_hi_ext))

    clean_u: list[float] = [knot_u[0]]
    clean_p: list[float] = [knot_p[0]]
    for u_val, p_val in zip(knot_u[1:], knot_p[1:]):
        if u_val > clean_u[-1] + 1e-9:
            clean_u.append(u_val)
            clean_p.append(max(clean_p[-1], p_val))

    slopes = pchip_slopes(clean_u, clean_p)

    inbound = scaling.inbound_outcome_count
    raw_cdf: list[float] = []
    for i in range(inbound + 1):
        u_grid = i / inbound
        p_pchip = pchip_eval(clean_u, clean_p, slopes, u_grid)
        p_prot = student_t_cdf((u_grid - u50) / sigma_prot, df=student_t_df)
        gaussian = 0.5 * math.erfc((u50 - u_grid) / (math.sqrt(2) * max(sigma_core, 1 / inbound)))
        p_mix = (1.0 - protective_weight) * p_pchip + protective_weight * (0.7 * p_prot + 0.3 * gaussian)
        p_mix = min(max(p_mix, 0.0), 1.0)
        if raw_cdf and p_mix < raw_cdf[-1]:
            p_mix = raw_cdf[-1]
        raw_cdf.append(p_mix)

    return standardize_cdf(
        raw_cdf,
        open_lower_bound=scaling.open_lower_bound,
        open_upper_bound=scaling.open_upper_bound,
        expected_cdf_size=scaling.cdf_size,
        protect_support=True,
    )


def synthesize_naive_quantile_cdf(
    quantiles: Sequence[tuple[float, float]],
    scaling: ScalingSpec,
) -> list[float]:
    """Naive piecewise-linear quantile-to-CDF baseline (no fat-tail protection)."""
    pairs = sorted(
        ((_ensure_finite_float(p, "quantile_p"), _ensure_finite_float(x, "quantile_x")) for p, x in quantiles),
        key=lambda t: t[0],
    )
    ps = [p for p, _ in pairs]
    us = [scaled_to_unscaled(x, scaling) for _, x in pairs]
    for i in range(1, len(us)):
        if us[i] <= us[i - 1]:
            us[i] = us[i - 1] + 1e-6

    inbound = scaling.inbound_outcome_count
    raw_cdf: list[float] = []
    for i in range(inbound + 1):
        u = i / inbound
        if u <= us[0]:
            span = max(us[-1] - us[0], 0.05)
            p = max(0.0, ps[0] * max(0.0, 1.0 - (us[0] - u) / (0.25 * span)))
        elif u >= us[-1]:
            span = max(us[-1] - us[0], 0.05)
            p = min(1.0, ps[-1] + (1.0 - ps[-1]) * min(1.0, (u - us[-1]) / (0.25 * span)))
        else:
            p = ps[-1]
            for j in range(len(us) - 1):
                if us[j] <= u <= us[j + 1]:
                    frac = (u - us[j]) / (us[j + 1] - us[j])
                    p = ps[j] + frac * (ps[j + 1] - ps[j])
                    break
        if raw_cdf and p < raw_cdf[-1]:
            p = raw_cdf[-1]
        raw_cdf.append(p)

    return standardize_cdf(
        raw_cdf,
        open_lower_bound=scaling.open_lower_bound,
        open_upper_bound=scaling.open_upper_bound,
        expected_cdf_size=scaling.cdf_size,
    )


def synthesize_uniform_cdf(scaling: ScalingSpec) -> list[float]:
    """Exact Metaculus uniform baseline CDF (matches baseline score ~0.0)."""
    inbound = scaling.inbound_outcome_count
    lower = 0.05 if scaling.open_lower_bound else 0.0
    upper_tail = 0.05 if scaling.open_upper_bound else 0.0
    in_mass = 1.0 - lower - upper_tail
    raw = [lower + in_mass * (i / inbound) for i in range(inbound + 1)]
    return standardize_cdf(
        raw,
        open_lower_bound=scaling.open_lower_bound,
        open_upper_bound=scaling.open_upper_bound,
        expected_cdf_size=scaling.cdf_size,
    )
