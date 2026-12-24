"""X314 independent binary-arm warning arithmetic and paired numerical witnesses."""

from __future__ import annotations

import math
from itertools import pairwise
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import norm, t

from cleverly._inference_status import DRTMLE_SPARSE_REASON


def calibrated_inverse(
    raw: np.ndarray, bounded: np.ndarray, member: np.ndarray, bounds: tuple[float, float] | None
) -> np.ndarray:
    """Independent integer-count PAVA for the unit-weight, unstratified laws.

    Work with endpoints into cumulative counts. Equal scores cannot be split.
    After the initial PAVA, adjacent pooling preserves monotonicity. Distinct
    fractions at these sample sizes differ by at least 1/n**2, above 1e-12.
    """
    order = np.argsort(raw, kind="stable")
    size = len(order)
    counts = np.r_[0, np.cumsum(member[order])]
    ends = [0]

    def rate(i: int, j: int) -> float:
        return float(counts[j] - counts[i]) / (j - i)

    def cost(index: int) -> float:
        i, j, k = ends[index - 1 : index + 2]
        return (j - i) * (k - j) / (k - i) * (rate(i, j) - rate(j, k)) ** 2

    for stop in [*np.flatnonzero(np.diff(raw[order]) != 0) + 1, size]:
        ends.append(int(stop))
        while len(ends) > 2:
            i, j, k = ends[-3:]
            if rate(i, j) < rate(j, k):
                break
            ends.pop(-2)
    while len(ends) > 2:
        small = np.flatnonzero(np.diff(counts[ends]) < 20)
        if not len(small):
            break
        left = int(small[0])
        choices = [p for p in (left, left + 1) if 0 < p < len(ends) - 1]
        ends.pop(min(choices, key=cost))
    calibrated = bounded.copy()
    for i, j in pairwise(ends):
        rows = order[i:j]
        scale = np.sum(1 / bounded[rows[member[rows]]]) / (j - i)
        if scale:
            calibrated[rows] *= scale
    if bounds is None:
        return 1 / np.minimum(calibrated, np.nextafter(1.0, 0.0))
    return 1 / np.clip(calibrated, *bounds)


def _count(x: np.ndarray) -> float:
    if not x.size or not np.isfinite(x).all() or not np.any(x):
        raise ValueError("unavailable arm support vector")
    squares = (x / np.max(np.abs(x))) ** 2
    return float(squares.sum() ** 2 / (squares @ squares))


def _vectors(setting: str, frame: pd.DataFrame, result: Any) -> tuple[dict, dict]:
    mean = result.repeats[0].fluctuations["mean"]
    record = mean.reduction
    prop = result.nuisance.propensity
    if mean.variance_mechanism is not None or tuple(prop.arms) != (0.0, 1.0):
        raise AssertionError("expected uncalibrated binary DR fit")
    expected = {"g"} if setting in ("SW", "W") else {"Q", "g"}
    if record.reduced.reduction != "univariate" or set(record.guard) != expected:
        raise AssertionError("wrong guard or reduction")
    for values in (prop.values, record.reduced.gr1, record.reduced.gr2):
        if not np.isfinite(values).all():
            raise ValueError("nonfinite nuisance or reduced regression")
    initial = np.clip(prop.arm(1.0), *record.bounds)
    solved = initial
    if "Q" in record.guard:
        if not np.isfinite(mean.mechanism.propensity).all():
            raise ValueError("nonfinite solved mechanism")
        solved = np.clip(mean.mechanism.propensity, *record.bounds)
    checks = {}
    changes = {}
    for arm in (0, 1):
        member = frame.A.to_numpy() == arm
        raw = prop.arm(float(arm))
        bounded = initial if arm else 1 - initial
        g = solved if arm else 1 - solved
        j = record.reduced.arms.index(float(arm))
        b = record.reduced.gr2[:, j] / np.clip(record.reduced.gr1[:, j], *record.bounds)
        k = 1 / g - b
        h = calibrated_inverse(raw, bounded, member, record.bounds if setting == "L" else None)
        m = int(member.sum())
        ck, ch = _count(k[member]), _count(h[member])
        checks[str(arm)] = {
            "m": m,
            "raw": _count(1 / bounded[member]),
            "calibrated": ch,
            "coefficient": ck,
            "t_calibrated": math.sqrt(max(0, 1 / ch - 1 / m)),
            "t_coefficient": math.sqrt(max(0, 1 / ck - 1 / m)),
        }
        if setting == "W":
            # Replace only the main denominator. Keep the entire solved correction.
            changes[arm] = member * (h - 1 / g) * (frame.Y.to_numpy() - mean.targeted.arms[arm])
    return checks, changes


def _limits(point: float, se: float, critical: float, margin: float) -> tuple[float, float]:
    half = (critical * se + margin) / (point * (1 - point))
    return float(expit(logit(point) - half)), float(expit(logit(point) + half))


def control_reports(
    covariance: np.ndarray,
    *,
    factor: float,
    points: tuple[float, float],
    multipliers: tuple[float, float],
    dfs: tuple[float | None, ...],
    margins: tuple[float, float],
    alpha: float = 0.05,
    mover: bool = True,
) -> dict[str, dict[str, float]]:
    """Scale the full raw covariance (EY1, EY0), then apply each report's leverage once.

    Multipliers and margins are for EY1 and ATE, respectively. The references
    are for EY1, the identity fallback, and the ATE's two raw components.
    """

    def critical(df: float | None) -> float:
        return float(norm.ppf(1 - alpha / 2) if df is None else t.ppf(1 - alpha / 2, df))

    one, zero = points
    v = np.asarray(covariance, float) * factor**2
    se = math.sqrt(v[0, 0] * multipliers[0])
    lower, upper = _limits(one, se, critical(dfs[0]), margins[0])
    v11, v00, v10 = v[0, 0] * multipliers[1], v[1, 1] * multipliers[1], v[0, 1] * multipliers[1]
    variance = v11 + v00 - 2 * v10
    difference = one - zero
    rho = float(np.clip((v11 + v00 - variance) / (2 * math.sqrt(v11 * v00)), -1, 1))
    if mover:
        l1, u1 = _limits(one, math.sqrt(v11), critical(dfs[2]), 0)
        l0, u0 = _limits(zero, math.sqrt(v00), critical(dfs[3]), 0)

        def side(x: float, y: float) -> float:
            return math.sqrt(max(0, x * x + y * y - 2 * rho * x * y)) + margins[1]

        down, up = side(one - l1, u0 - zero), side(u1 - one, zero - l0)
    else:
        down = up = critical(dfs[1]) * math.sqrt(variance) + margins[1]
    return {
        "EY1": {"se": se, "lower": lower, "upper": upper},
        "ATE": {
            "se": math.sqrt(variance),
            "lower": float(difference - down),
            "upper": float(difference + up),
            "correlation": rho,
        },
    }


def control_inputs(result: Any) -> dict[str, Any]:
    ey, ate = result["ey1"], result["ate"]
    # Recover both raw curves even when the bounded-difference check declined MOVER.
    first = ey.influence_curve
    second = first - ate.influence_curve
    if ate.components is not None:
        first, second = (part.influence_curve for part in ate.components)
        if any(part.leverage is not None for part in ate.components):
            raise AssertionError("expected raw fitted components")
    covariance = np.cov([first, second], ddof=1) / ey.n
    component_df = (
        (None, None)
        if ate.components is None
        else tuple(ate._mover_arm_df(arm) for arm in ate.components)
    )
    points = (
        (ey.psi, ey.psi - ate.psi)
        if ate.components is None
        else tuple(arm.psi for arm in ate.components)
    )
    return {
        "covariance": covariance.tolist(),
        "points": list(points),
        "multipliers": [ey.leverage.multiplier, ate.leverage.multiplier],
        "dfs": [ey._curve_df(), ate._test_df(), *component_df],
        "margins": [ey.residual_margin, ate.residual_margin],
        "alpha": ey.alpha,
        "mover": ate.interval_scale == "mover",
    }


def scaled_reports(result: Any, factor: float) -> dict[str, dict[str, float]]:
    return control_reports(**control_inputs(result), factor=factor)


def _report(item: Any) -> dict[str, Any]:
    low, high = item.ci
    return {
        "point": float(item.psi),
        "se": float(item.std_error),
        "lower": float(low),
        "upper": float(high),
        "status": item.inference,
        "support": item.support.label,
        "interval": item.interval_scale,
        "df": item._test_df(),
        "margin": float(item.residual_margin),
        "multiplier": float(item.leverage.multiplier),
        "label_count": float(item.leverage.label_count),
    }


def _same(x: Any, y: Any) -> None:
    a, b = np.asarray(x), np.asarray(y)
    if a.shape != b.shape or a.dtype != b.dtype or a.tobytes() != b.tobytes():
        raise AssertionError("paired numerical discrepancy")


def _identical(left: Any, right: Any) -> None:
    a, b = _report(left), _report(right)
    for key in ("point", "se", "lower", "upper", "margin"):
        _same(a[key], b[key])
    _same(left.variance, right.variance)
    _same(left.influence_curve, right.influence_curve)
    if (
        left.leverage != right.leverage
        or left.reference_df != right.reference_df
        or a["df"] != b["df"]
        or a["interval"] != b["interval"]
        or left.propensity_calibration is not None
        or right.propensity_calibration is not None
    ):
        raise AssertionError("changed leverage, reference or variance calibration")


def compare_fits(result: Any, baseline: Any, before: dict) -> None:
    """The paired witness actually re-solves the fit without the DR postprocessor."""
    _same(result.covariance(), baseline.covariance())
    for name, item in result.estimates.items():
        _identical(item, baseline[name])
        if (
            before[name].inference != baseline[name].inference
            or before[name].support != baseline[name].support
        ):
            raise AssertionError("bypass failed to reproduce the ordinary report")
    left, right = (fit.repeats[0].fluctuations["mean"] for fit in (result, baseline))
    for a, b in (
        (left, right),
        (left.reduction, right.reduction),
        (left.mechanism, right.mechanism),
    ):
        if a is None and b is None:
            continue
        _same(a.score, b.score)
        _same(a.epsilon, b.epsilon)
    if getattr(result.simultaneous, "bands", None) != getattr(baseline.simultaneous, "bands", None):
        raise AssertionError("changed simultaneous limits")


def decisions(arms: dict, floor: int) -> dict[str, bool]:
    """Unit weights imply both old leverage moments are the reciprocal raw count."""
    raw = min(a["raw"] for a in arms.values())
    old = raw < floor or 1 - 1 / raw < 0.5
    calibrated = old or any(a["calibrated"] < floor for a in arms.values())
    floors = calibrated or any(a["coefficient"] < floor for a in arms.values())
    final = floors or any(
        1 / min(a["coefficient"], a["calibrated"]) - 1 / a["m"] > 0.07**2 for a in arms.values()
    )
    return {"old": old, "calibrated": calibrated, "floors": floors, "final": final}


def validate_interval(target: str, interval: str) -> None:
    """Check the reported construction both at fit time and on audit replay."""
    allowed = {"EY1": ("range_logit",), "ATE": ("identity", "mover")}
    if interval not in allowed[target]:
        raise ValueError(f"unexpected {target} interval: {interval!r}")


def readings(setting: str, frame: pd.DataFrame, result: Any, before: dict, truth: dict) -> dict:
    checks, changes = _vectors(setting, frame, result)
    floor = 160 if setting == "L" else 20
    output = {}
    for target in ("EY1", "ATE"):
        item, prior = result[target.lower()], before[target.lower()]
        _identical(item, prior)
        arms = {"1": checks["1"]} if target == "EY1" else checks
        rules = decisions(arms, floor)
        np.testing.assert_allclose(
            item.leverage.label_count, min(x["raw"] for x in arms.values()), rtol=1e-11, atol=1e-12
        )
        for key, estimate in (("old", prior), ("final", item)):
            if rules[key] != (estimate.inference == "sparse_arm_plugin"):
                raise AssertionError(f"{key} label mismatch on {target}")
        additional = any(
            min(a["calibrated"], a["coefficient"]) < floor
            or max(a["t_calibrated"], a["t_coefficient"]) > 0.07
            for a in arms.values()
        )
        if additional != (DRTMLE_SPARSE_REASON in item.support.reason):
            raise AssertionError(f"missing or spurious DR warning on {target}")
        validate_interval(target, item.interval_scale)
        if target == "EY1" and item.bounds != (0.0, 1.0):
            raise AssertionError("unexpected mean bounds")
        output[target] = {
            **_report(item),
            **rules,
            "before": _report(prior),
            "scale": "logit" if target == "EY1" else "identity",
            "superseded": item.inference not in ("influence_curve", "sparse_arm_plugin"),
            "truth": truth[target],
            "arms": arms,
        }
        if setting == "W":
            delta = changes[1] if target == "EY1" else changes[1] - changes[0]
            output[target]["main_only_se"] = math.sqrt(
                np.var(item.influence_curve + delta, ddof=1) / len(frame) * item.leverage.multiplier
            )
    if setting == "Dnegative":
        inputs = control_inputs(result)
        output["ATE"]["control_inputs"] = inputs
        unit = control_reports(**inputs, factor=1.0)
        negative = control_reports(**inputs, factor=0.70)
        for name, values in unit.items():
            for field in ("se", "lower", "upper"):
                np.testing.assert_allclose(
                    values[field], output[name][field], atol=1e-12, rtol=1e-10
                )
            output[name]["negative"] = negative[name]
        np.testing.assert_allclose(
            unit["ATE"]["correlation"], negative["ATE"]["correlation"], atol=1e-12, rtol=1e-10
        )
    return output
