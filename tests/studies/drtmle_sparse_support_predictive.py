"""X314 rev 2 sizing on a complete, independently verified extension summary.

Pure projections only. No fitting, resampling, pilot selection or registration.
The caller must first verify the manifests, complete records and paired audits
and establish equivalence of D and Dprimary on the original reporting scale.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from functools import cache
from pathlib import Path

import numpy as np
from scipy.stats import beta, betabinom, binom, chi2, norm, t

from tests.studies.drtmle_sparse_support import PROVISIONAL
from tests.studies.drtmle_sparse_support_metrics import BOOTSTRAPS, TARGETS, Record
from tests.studies.drtmle_sparse_support_sizing import _check_pilot_counts
from tests.studies.evidence.inference import clopper_pearson

BANDS = {
    "detection": (0.99, None),
    "incremental": (0.50, None),
    "yield": (0.99, None),
    "coverage": (0.92, 0.98),
    "primary": (0.90, None),
    "negative": (None, 0.92),
}
PANELS = 2048


@cache
def cutoffs(n: int, kind: str) -> tuple[int, int]:
    """Inclusive integer endpoints. Invert, then check the actual CP comparisons."""
    lower, upper = BANDS[kind]

    def accepts(k: int, *, left: bool) -> bool:
        ci = clopper_pearson(k, n, confidence_level=0.99)
        if left:
            return lower is None or ci.low >= lower
        return upper is None or (ci.high < upper if kind == "negative" else ci.high <= upper)

    low = 0 if lower is None else int(binom.isf(0.005, n, lower)) + 1
    high = n if upper is None else int(binom.ppf(0.005, n, upper)) - 1
    # The discrete quantile convention can differ by one at equality.
    while low > 0 and accepts(low - 1, left=True):
        low -= 1
    while low <= n and not accepts(low, left=True):
        low += 1
    while high < n and accepts(high + 1, left=False):
        high += 1
    while high >= 0 and not accepts(high, left=False):
        high -= 1
    return low, high


def _mass(n: int, start: int, end: int, x: int, pilot_n: int) -> float:
    """Sum the requested inclusive range directly, even for a rare upper tail."""
    if end < start:
        return 0.0
    p = betabinom.pmf(np.arange(start, end + 1), n, x + 0.5, pilot_n - x + 0.5)
    return min(float(p.sum()), 1.0)


@cache
def _tails(n: int, kind: str, x: int, pilot_n: int, rate: float | None) -> tuple:
    low, high = cutoffs(n, kind)
    # Split overlapping failures into disjoint events when the set is empty.
    split = max(high, low - 1)
    if rate is None:
        left = _mass(n, 0, low - 1, x, pilot_n)
        right = _mass(n, split + 1, n, x, pilot_n)
    else:
        left = float(binom.cdf(low - 1, n, rate))
        right = float(binom.sf(split, n, rate))
    return (1.0 if low > high else min(left + right, 1.0)), left, right, low, high


def count_miss(
    first_n: int, last_n: int, kind: str, x: int, pilot_n: int, rate: float | None = None
) -> Record:
    if first_n > last_n:
        return {"miss": 1.0, "unavailable": True, "first_n": first_n, "last_n": last_n}
    if not (0 <= x <= pilot_n and pilot_n > 0 and (rate is None or 0 <= rate <= 1)):
        raise ValueError("invalid count inputs")
    candidates = ((_tails(n, kind, x, pilot_n, rate), n) for n in range(first_n, last_n + 1))
    (miss, left, right, low, high), n = max(candidates, key=lambda item: item[0][0])
    return {
        "miss": miss,
        "worst_n": n,
        "first_n": first_n,
        "last_n": last_n,
        "left": left,
        "right": right,
        "low": low,
        "high": high,
        "x": x,
        "pilot_n": pilot_n,
        "rate": rate,
    }


def count_limit(kind: str, x: int, pilot_n: int, rate: float | None = None) -> Record:
    low, high = BANDS[kind]
    if rate is None:
        shapes = (x + 0.5, pilot_n - x + 0.5)
        left = 0.0 if low is None else float(beta.cdf(low, *shapes))
        right = 0.0 if high is None else float(beta.sf(high, *shapes))
    else:
        left = 0.0 if low is None or rate > low else (0.995 if rate == low else 1.0)
        right = 0.0 if high is None or rate < high else (0.995 if rate == high else 1.0)
    return {
        "miss": min(left + right, 1.0),
        "left": left,
        "right": right,
        "low": low,
        "high": high,
        "x": x,
        "pilot_n": pilot_n,
        "rate": rate,
    }


def pair(x1: float, v1: float, x2: float, v2: float) -> Record:
    """Two logs and their floored pilot variances, in D then W order."""
    total = v1 + v2
    q20, q50 = map(float, chi2.ppf([0.2, 0.5], 1))
    h = 0.5 * max(0.0, total * (q50 / q20 - 1), (x1 - x2) ** 2 / q20 - total)
    variance = 1 / (1 / (h + v1) + 1 / (h + v2))
    m = variance * (x1 / (h + v1) + x2 / (h + v2))
    pooled = []
    for x, v in ((x1, v1), (x2, v2)):
        w = h / (h + v)
        pooled.append((w * x + (1 - w) * m, w * v + (1 - w) ** 2 * variance))
    average = (x1 + x2) / 2
    return {
        "H": h,
        "M": variance,
        "m": m,
        "pooled": pooled,
        "historical": (average, total / 4 + h),
        "logs": (x1, x2),
        "variances": (v1, v2),
        "arm_flags": (
            abs(x1) > 2.576 * math.sqrt(v1) + 0.01,
            abs(x2) > 2.576 * math.sqrt(v2) + 0.01,
        ),
        "average_flag": abs(average) >= 0.015,
    }


@cache
def _grid() -> tuple[np.ndarray, np.ndarray]:
    if BOOTSTRAPS != 10_000:
        raise ValueError("review order statistics for changed bootstrap count")
    grid = (np.arange(PANELS + 1) / PANELS) ** 2
    return norm.isf(beta.ppf(grid, 50, 9951)), np.diff(grid)


def ratio_tail(distance: float, a: float, s: float) -> tuple[float, float]:
    z, weights = _grid()
    y = norm.cdf((s * z - distance) / math.sqrt(a + s * s))
    return float(np.sum(y[:-1] * weights)), float(np.sum(y[1:] * weights))


def ratio_limit(distance: float, a: float) -> tuple[float, float]:
    if a == distance == 0:
        return 9951 / 10001, ratio_tail(0, 0, 1)[0]
    tail = float(norm.cdf(-distance / math.sqrt(a))) if a else float(distance < 0)
    return tail, tail + (1 - tail) / PANELS**2


def ratio_miss(
    first_n: int,
    last_n: int,
    b: float,
    a: float,
    c: float,
    low: float | None = 0.93,
    high: float = 1.07,
    limit: str | None = None,
) -> Record:
    result: Record = {"b": b, "a": a, "c": c, "low": low, "high": high}
    distances = {"right": math.log(high) - b}
    if low is not None:
        distances["left"] = b - math.log(low)
    if limit is not None:
        for side, distance in distances.items():
            analytic, grid = ratio_limit(distance, a)
            result[side] = analytic if limit == "analytic" else grid
        result["miss"] = min(math.fsum(result[k] for k in distances), 1.0)
        return result
    result.update(first_n=first_n, last_n=last_n)
    if first_n > last_n:
        return {**result, "miss": 1.0, "unavailable": True}
    # At the last (right-sum only) endpoint the integrand is identically zero.
    interior = min(distances.values()) >= 0 and _grid()[0][-2] >= 0
    best = -1.0
    for n in range(first_n, (first_n if interior else last_n) + 1):
        s = c / math.sqrt(n)
        tails = {key: ratio_tail(d, a, s) for key, d in distances.items()}
        miss = min(math.fsum(u for u, _ in tails.values()), 1.0)
        if miss > best:
            best = miss
            result.update(miss=miss, worst_n=n, s=s)
            result["right_sum"] = min(math.fsum(l for _, l in tails.values()), 1.0)
            for key, (upper, lower) in tails.items():
                result[key] = upper
                result[key + "_right_sum"] = lower
    return result


def bias_miss(
    delta: float, pilot_n: int, n: int, negative: bool = False, fixed: bool = False
) -> Record:
    sd = math.sqrt((1 + delta**2 / 2) * ((0 if fixed else 1 / pilot_n) + 1 / n))
    half = float(t.ppf(0.995, n - 1)) / math.sqrt(n)
    left = 0.0 if negative else float(norm.cdf((-0.25 + half - delta) / sd))
    right = float(norm.sf(((-0.25 if negative else 0.25) - half - delta) / sd))
    return {
        "miss": min(left + right, 1.0) if negative or half < 0.25 else 1.0,
        "left": left,
        "right": right,
        "delta": delta,
        "pilot_n": pilot_n,
        "n": n,
        "sd": sd,
        "half": half,
    }


def _measured(group: Record, scale: str, leg: str) -> tuple[float, float, float]:
    values = group[scale]
    pilot_n = group["share"]["count"]
    if not (pilot_n >= 2 and values.get("resolved") is True and 0 < values["sd"] < math.inf):
        raise ValueError(f"unresolved {scale} {leg}")
    boot = values["bootstrap"]
    if boot["attempted"] != BOOTSTRAPS or boot["valid"] != BOOTSTRAPS:
        raise ValueError("incomplete bootstrap")
    ratio = values[leg]
    tau = boot[leg]["tau"]
    if not (0 < ratio < math.inf and 0 < tau < math.inf):
        raise ValueError("invalid ratio or dispersion")
    return math.log(ratio), max(0.80, tau) ** 2 / pilot_n, tau


def validate(pilots: Record) -> None:
    """Check sizing inputs after complete-record verification by the evidence reader."""
    if pilots.keys() != PROVISIONAL.keys():
        raise ValueError("incomplete pilot settings")
    for law, row in pilots.items():
        phase, size = ("extension", 6400) if law in ("D", "W") else ("pilot", 400)
        if (
            row["setting"],
            row["phase"],
            row["n"],
            row["draws"],
            row["bypasses"],
            row["numerical_failures"],
        ) != (law, phase, PROVISIONAL[law][0], size, 20, 0):
            raise ValueError(f"wrong pilot or audit failure in {law}")
        _check_pilot_counts(row)
        for target in TARGETS:
            report = row[target]
            groups = report["groups"]
            sparse = groups["final_sparse"]["share"]["count"]
            eligible = groups["final_unlabelled"]["share"]["count"]
            excluded = size - sparse - eligible
            superseded = report["superseded"]
            if (superseded["count"], superseded["denominator"], superseded["fraction"]) != (
                excluded,
                size,
                excluded / size,
            ):
                raise ValueError("inconsistent superseded count")
            if law in ("D", "W", "Dnegative"):
                required = (
                    [report["negative"]]
                    if law == "Dnegative"
                    else [groups["all"], groups["final_unlabelled"]]
                )
                for group in required:
                    if law == "Dnegative" and group["share"]["count"] != size:
                        raise ValueError("wrong negative denominator")
                    for leg in ("mean", "median"):
                        _measured(group, "inference", leg)
            if law in ("Dprimary", "D") or (law == "L" and target == "ATE"):
                scale = "inference" if law == "L" else "original"
                group = groups["all"]
                if law != "L":
                    _measured(group, scale, "mean")
                if not (
                    group[scale].get("resolved") is True
                    and 0 < group[scale]["sd"] < math.inf
                    and math.isfinite(group[scale]["standardized_bias"])
                ):
                    raise ValueError("unresolved pilot bias")


def resample_miss(r: int, k: int) -> float:
    return min(BOOTSTRAPS * float(binom.cdf(1, r, k / r)), 1.0) if k <= r else 1.0


def _activation(r: int, k: int, x: int, pilot_n: int, rate: float | None) -> float:
    """Detection passes but nonlabels (including superseded) could reach 3,000."""
    end = r - 3000
    if k > end:
        return 0.0
    if rate is None:
        return _mass(r, k, end, x, pilot_n)
    return float(binom.pmf(np.arange(k, end + 1), r, rate).sum())


def _aggregate(cells: Record, calibration: list[str]) -> Record:
    legs = {
        f"{name}/{key}": leg["miss"]
        for name, cell in cells.items()
        for key, leg in cell["legs"].items()
    }
    if (
        len(cells),
        len(calibration),
        len(legs),
        sum("resample" in cell["legs"] for cell in cells.values()),
    ) != (21, 8, 51, 4):
        raise ValueError("incomplete prediction")

    def bound(names: list[str]) -> float:
        misses = [leg["miss"] for name in names for leg in cells[name]["legs"].values()]
        if not all(0 <= miss <= 1 for miss in misses):
            raise ValueError("invalid projected miss")
        return max(0.0, 1 - math.fsum(misses))

    for name, cell in cells.items():
        cell["pass_lower"] = bound([name])
    family = bound(calibration)
    joint = bound(list(cells))
    minimum = min(cells[name]["pass_lower"] for name in calibration)
    return {
        "cells": cells,
        "calibration_lower": family,
        "joint_lower": joint,
        "minimum_cell": minimum,
        "below_90": [name for name, cell in cells.items() if cell["pass_lower"] < 0.90],
        "passes": minimum >= 0.90 and family >= 0.95 and joint >= 0.90,
        "limiting_legs": sorted(legs, key=legs.get, reverse=True)[:8],
    }


BINDING = ("pooled", "unpooled", "target")
MODES = (*BINDING, "plugin", "historical", "centered", "centered_unpooled")


def project(
    pilots: Record, r: int, mode: str, *, separate: bool = False, limit: str | None = None
) -> Record:
    """One joint reading. Limiting bounds exclude unresolved sparse activation."""
    if mode not in MODES or limit not in (None, "analytic", "grid"):
        raise ValueError("unknown projection")
    target = mode == "target"
    fixed = target or mode == "plugin"
    cells: Record = {}
    calibration = []
    pairs: Record = {}
    activation: Record = {}
    k = cutoffs(r, "yield")[0]
    source = "Dprimary" if separate or mode == "plugin" else "D"

    def count(
        observed: Record, kind: str, design: float, n: int, first: int | None = None
    ) -> Record:
        x, p = observed["count"], observed["denominator"]
        rate = design if target else (x / p if fixed else None)
        if limit and kind not in ("negative", "primary"):
            return count_limit(kind, x, p, rate)
        return count_miss(n if first is None else first, n, kind, x, p, rate)

    def ratio(group: Record, leg: str, law: str, first: int, model: Record | None = None) -> Record:
        primary = law == "Dprimary"
        negative = law == "Dnegative"
        scale = "original" if primary else "inference"
        x, v, tau = _measured(group, scale, leg)
        b, a = x, v
        if fixed:
            a = 0.0
            if target:
                b = math.log(0.70) if negative else 0.0
        elif model is not None:
            if mode in ("pooled", "centered"):
                b, a = model["pooled"][int(law == "W")]
            elif mode == "historical":
                b, a = model["historical"]
            if mode.startswith("centered"):
                b = 0.0
        low, high = (None, 0.93) if negative else ((0.8, 1.2) if primary else (0.93, 1.07))
        result = ratio_miss(
            first, r if model else first, b, a, max(tau, 0.80), low, high, limit if model else None
        )
        result.update(
            tau=tau,
            pilot_ratio=group[scale][leg],
            pilot_n=group["share"]["count"],
            scale=scale,
            v=v,
        )
        return result

    def bias(group: Record, negative: bool) -> Record:
        scale = "inference" if negative else "original"
        observed = group[scale]["standardized_bias"]
        delta = (-0.60 if negative else 0.0) if target else observed
        result = bias_miss(
            delta, group["share"]["count"], 3200 if negative else 1200, negative, fixed
        )
        return {**result, "scale": scale, "pilot_bias": observed}

    for estimand in TARGETS:
        for law in ("S", "SW"):
            report = pilots[law][estimand]
            groups = report["groups"]
            label = groups["final_sparse"]["share"]
            detection = count(label, "detection", 0.999, r)
            key = f"{law}/{estimand}"
            if limit:
                activation[key] = {
                    "observed_eligible": groups["final_unlabelled"]["share"],
                    "eventual": "unknown (one if eligible probability positive, zero otherwise)",
                }
            else:
                charge = _activation(
                    r, detection["low"], label["count"], label["denominator"], detection["rate"]
                )
                activation[key] = {
                    "max_nonlabels_on_pass": r - detection["low"] if k <= r else None,
                    "additional_miss_bound": charge,
                }
                detection["miss"] = min(detection["miss"] + charge, 1.0)
            legs = {"detection": detection}
            if law == "S":
                legs["incremental"] = count(report["incremental"], "incremental", 0.70, r)
            cells[key] = {"legs": legs}

        for law in ("D", "W"):
            eligible = pilots[law][estimand]["groups"]["final_unlabelled"]["share"]
            cells[f"{law}/{estimand}/yield"] = {
                "legs": {"yield": count(eligible, "yield", 0.999, r)}
            }

        for name in ("all", "final_unlabelled"):
            groups = {law: pilots[law][estimand]["groups"][name] for law in ("D", "W")}
            subset = name != "all"
            first = k if subset else r
            models = {}
            for leg in ("mean", "median"):
                d = _measured(groups["D"], "inference", leg)
                w = _measured(groups["W"], "inference", leg)
                models[leg] = pair(d[0], d[1], w[0], w[1])
                pairs[f"{estimand}/{name}/{leg}"] = models[leg]
            for law, group in groups.items():
                key = f"{law}/{estimand}/{name}"
                calibration.append(key)
                legs = {"coverage": count(group["coverage"], "coverage", 0.95, r, first)}
                for leg, model in models.items():
                    legs[leg] = ratio(group, leg, law, first, model)
                if subset:
                    legs["resample"] = {"miss": 0.0 if limit else resample_miss(r, k)}
                cells[key] = {"legs": legs}

        primary = pilots[source][estimand]["groups"]["all"]
        cells[f"Dprimary/{estimand}"] = {
            "source": source,
            "legs": {
                "coverage": count(primary["coverage"], "primary", 0.95, 1200),
                "mean": ratio(primary, "mean", "Dprimary", 1200),
                "bias": bias(primary, False),
            },
        }
        neg = pilots["Dnegative"][estimand]["negative"]
        nominal = float(2 * norm.cdf(0.70 * norm.ppf(0.975)) - 1)
        cells[f"Dnegative/{estimand}"] = {
            "legs": {
                "coverage": count(neg["coverage"], "negative", nominal, 1200),
                "mean": ratio(neg, "mean", "Dnegative", 1200),
                "median": ratio(neg, "median", "Dnegative", 1200),
            }
        }
    cells["L/ATE"] = {"legs": {"bias": bias(pilots["L"]["ATE"]["groups"]["all"], True)}}
    return {
        **_aggregate(cells, calibration),
        "mode": mode,
        "r": None if limit else r,
        "limit": limit,
        "primary_source": source,
        "pairs": pairs,
        "activation": activation,
        "excludes_conditional_activation": limit is not None,
    }


def _readings(pilots: Record, r: int, limit: str | None = None) -> Record:
    results = {mode: project(pilots, r, mode, limit=limit) for mode in MODES}
    for mode in (*BINDING, "historical"):
        results[f"separate_{mode}"] = project(pilots, r, mode, separate=True, limit=limit)
    return results


def _compact(projection: Record) -> Record:
    return {
        k: projection[k]
        for k in (
            "passes",
            "minimum_cell",
            "calibration_lower",
            "joint_lower",
            "below_90",
            "limiting_legs",
        )
    }


def search(pilots: Record) -> Record:
    """Return the first arithmetic candidate only. Diagnosis and review remain required."""
    validate(pilots)
    details = {"4400": _readings(pilots, 4400)}
    candidate = None
    steps = []
    for r in range(400, 20_001, 400):
        row = {mode: _compact(project(pilots, r, mode)) for mode in BINDING}
        passes = all(row[mode]["passes"] for mode in BINDING)
        steps.append({"r": r, "passes": passes, **row})
        if passes:
            candidate = r
            break
    for r in [20_000] if candidate is None else [candidate - 400, candidate]:
        if str(r) not in details:
            details[str(r)] = _readings(pilots, r)
    result = {
        "candidate": candidate,
        "steps": steps,
        "details": details,
        "binding": BINDING,
        "search_ceiling": 20_000,
        "reviewed_shortfalls": [],
        "plugin_below_90": {r: modes["plugin"]["below_90"] for r, modes in details.items()},
        "conditioning": (
            "Numerical reports, identity, rule agreement, correct provenance and positive "
            "finite SEs and spreads given sufficient observations. All numerical exits retained."
        ),
        "dependence": (
            "Union lower bounds over 47 legs and four subset resample charges. "
            "Maximize conditional misses over admitted counts. No independence between verdicts."
        ),
        "interpretation": (
            "A failed bound does not establish impossibility. No automatic fallback, expansion "
            "or registration. Centered sensitivities retain measured pilot variances while "
            "setting calibration log centers to zero."
        ),
    }
    if candidate is None:
        analytic = _readings(pilots, 20_000, "analytic")
        grid = _readings(pilots, 20_000, "grid")
        result["limits"] = {"analytic": analytic, "grid": grid}
        result["quadrature_loss"] = {
            mode: {
                "calibration": item["calibration_lower"] - grid[mode]["calibration_lower"],
                "joint": item["joint_lower"] - grid[mode]["joint_lower"],
                "changes_pass": item["passes"] and not grid[mode]["passes"],
            }
            for mode, item in analytic.items()
        }
        result["limit_scope"] = (
            "Detection-only extrapolation for S and SW. Eventual conditional activation "
            "depends on eligible probability. These bounds cannot certify the whole study."
        )
    return result


def report(summary: Record) -> Record:
    """Read only the complete extension format, never the historical power projection."""
    original, fresh = summary["original"], summary["fresh"]
    if original.keys() != PROVISIONAL.keys() or fresh.keys() != {"D", "W"}:
        raise ValueError("wrong development blocks")
    if summary["pooled"].keys() != {"D", "W"}:
        raise ValueError("missing descriptive pool")
    for law in ("D", "W"):
        for row, phase, n in (
            (original[law], "pilot", 400),
            (summary["pooled"][law], "pooled", 6800),
        ):
            if (row["setting"], row["phase"], row["draws"], row["numerical_failures"]) != (
                law,
                phase,
                n,
                0,
            ):
                raise ValueError("invalid descriptive evidence")
    expected = {
        f"{law}/{target}/{group}"
        for law in ("D", "W")
        for target in TARGETS
        for group in ("all", "final_unlabelled")
    }
    if summary["diagnostics"].keys() != expected:
        raise ValueError("incomplete extension diagnostics")
    pilots = {**original, **fresh}
    result = search(pilots)
    result["inputs"] = {
        "run": summary["run"],
        "draws_sha256": summary["draws_sha256"],
        "settings": {
            name: {
                key: row[key]
                for key in (
                    "phase",
                    "draws",
                    "bootstrap_seed",
                    "numerical_failures",
                    "converged",
                    "exits",
                    "warned",
                    "warnings",
                )
            }
            for name, row in pilots.items()
        },
        "excluded_from_D_W_sizing": ["selected 400", "descriptive 6800 pool"],
        "eligibility": {
            f"{law}/{target}": {
                "superseded": pilots[law][target]["superseded"],
                "labelled": pilots[law][target]["groups"]["final_sparse"]["share"],
                "eligible": pilots[law][target]["groups"]["final_unlabelled"]["share"],
            }
            for law in ("D", "W", "S", "SW")
            for target in TARGETS
        },
    }
    result["extension_flags"] = {k: v["flags"] for k, v in summary["diagnostics"].items()}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--sha256", required=True, help="Verified raw summary file hash")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    raw = args.summary.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    if args.sha256 != digest:
        parser.error("summary SHA-256 mismatch")
    result = report(json.loads(raw))
    result["summary_sha256"] = digest
    encoded = json.dumps(result, sort_keys=True, allow_nan=False, indent=2)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        handle.write(encoded + "\n")


if __name__ == "__main__":
    main()
