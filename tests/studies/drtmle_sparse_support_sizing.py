"""Prospective X314 sizing. No fitted data, resampling or random seeds are generated here.

For a 400-draw pilot use the small-pilot at-target rule. Combine marginal
miss probabilities by a union bound, including repeated views of the same
draws. Condition on numerical success and the deterministic audit invariants.
The plug-in reading retains every observed departure. Neither reading grants
a shortfall exemption. An unmeasurable pilot leg has zero projected power.
"""

from __future__ import annotations

import math
from functools import cache

import numpy as np
from scipy.stats import beta, binom, norm, t

from tests.studies.drtmle_sparse_support_metrics import (
    BOOTSTRAPS,
    EXTENSION_DRAWS,
    REGISTERED,
    TARGETS,
    Record,
)

TAIL = 0.005
Z = float(norm.isf(TAIL))


def minimum(r: int, p: float) -> int:
    """First success count with two-sided 99% exact lower endpoint >= p."""
    return int(binom.isf(TAIL, r, p)) + 1


@cache
def _coverage_range(r: int, subset: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sizes = np.arange(minimum(r, 0.99) if subset else r, r + 1)
    return sizes, binom.isf(TAIL, sizes, 0.92) + 1, binom.ppf(TAIL, sizes, 0.98) - 1


def coverage_miss(r: int, p: float, *, subset: bool) -> Record:
    """Worst conditional miss across all sample sizes allowed by the yield gate."""
    sizes, lo, hi = _coverage_range(r, subset)
    if sizes.size == 0:
        return {"miss": 1.0}
    misses = binom.cdf(lo - 1, sizes, p) + binom.sf(hi, sizes, p)
    i = int(np.argmax(misses))
    return {
        "miss": min(1.0, float(misses[i])),
        "worst_n": int(sizes[i]),
        "first_n": int(sizes[0]),
        "last_n": r,
        "low": int(lo[i]),
        "high": int(hi[i]),
    }


@cache
def _endpoint_z() -> np.ndarray:
    """Bound each linear-interpolated tail by its more extreme order statistic.

    Under the log-normal approximation, tail probability at the 50th
    bootstrap order statistic has law Beta(50,9951). Integrate its effect
    with an upper sum. Resolve small tail probabilities on a squared grid.
    """
    k = math.floor((BOOTSTRAPS - 1) * TAIL) + 1
    grid = (np.arange(2048) / 2048) ** 2
    return norm.isf(beta.ppf(grid, k, BOOTSTRAPS + 1 - k))


def _tail(distance: float) -> float:
    return float(np.sum(norm.cdf(_endpoint_z() - distance) * np.diff(np.linspace(0, 1, 2049) ** 2)))


def ratio_miss(
    r: int, ratio: float, tau: float, low: float | None = 0.93, high: float = 1.07
) -> float:
    if r < 2 or not (0 < ratio < math.inf and 0 < tau < math.inf):
        return 1.0
    scale = math.sqrt(r) / tau
    miss = _tail(scale * math.log(high / ratio))
    if low is not None:
        miss += _tail(scale * math.log(ratio / low))
    return min(1.0, miss)


def _probability(misses: list[float]) -> float:
    return max(0.0, 1.0 - math.fsum(misses))


def _project(pilots: dict[str, Record] | None, r: int, *, observed: bool) -> Record:
    """Plug-in power or power at design alternatives with pilot-estimated spread."""
    cells: Record = {}
    calibration = []
    all_misses = []

    def add(name: str, legs: Record, *, calibrates: bool = False) -> None:
        misses = [v["miss"] for v in legs.values()]
        cells[name] = {"pass_lower": _probability(misses), "legs": legs}
        all_misses.extend(misses)
        if calibrates:
            calibration.extend(misses)

    def select(design: float, estimate: float) -> float:
        return estimate if observed else design

    def success(rate: Record, threshold: float, assumed: float) -> Record:
        p = select(assumed, rate.get("fraction", 0.0))
        k = minimum(r, threshold)
        return {"r": r, "p": p, "required": k, "miss": float(binom.cdf(k - 1, r, p))}

    def ratio(
        group: Record, leg: str, size: int, *, negative: bool = False, primary: bool = False
    ) -> Record:
        inference = group.get("inference", {})
        tau = inference.get("bootstrap", {}).get(leg, {}).get("tau")
        estimate = inference.get(leg, 0.0)
        value = select(0.70 if negative else 1.0, estimate)
        spread = max(0.80, tau or 0.0)
        low, high = (None, 0.93) if negative else ((0.8, 1.2) if primary else (0.93, 1.07))
        miss = ratio_miss(size, value, spread, low, high)
        if pilots is not None and (not tau or not math.isfinite(tau)):
            miss = 1.0
        return {
            "r": size,
            "ratio": value,
            "pilot_ratio": estimate if pilots else None,
            "tau": spread,
            "pilot_tau": tau,
            "miss": miss,
        }

    def bias(group: Record, size: int, negative: bool) -> Record:
        estimate = group.get("inference", {}).get("standardized_bias")
        value = select(-0.60 if negative else 0.0, estimate or 0.0)
        factor = math.sqrt(1 + value**2 / 2)
        critical = t.ppf(0.995, size - 1)
        if negative:
            miss = norm.cdf((critical + (0.25 + value) * math.sqrt(size)) / factor)
        else:
            miss = sum(
                norm.cdf((critical + (-0.25 + sign * value) * math.sqrt(size)) / factor)
                for sign in (-1, 1)
            )
        return {
            "r": size,
            "bias": value,
            "sd_factor": factor,
            "miss": 1.0 if pilots and estimate is None else min(1.0, float(miss)),
        }

    for target in TARGETS:
        for law in ("S", "SW", "D", "W"):
            report = pilots[law][target] if pilots else {}
            groups = report.get("groups", {})
            if law in ("S", "SW"):
                legs = {
                    "detection": success(
                        groups.get("final_sparse", {}).get("share", {}), 0.99, 0.999
                    )
                }
                if law == "S":
                    legs["incremental"] = success(report.get("incremental", {}), 0.50, 0.70)
                add(f"{law}/{target}", legs)
                continue
            add(
                f"{law}/{target}/yield",
                {
                    "yield": success(
                        groups.get("final_unlabelled", {}).get("share", {}), 0.99, 0.999
                    )
                },
            )
            for name in ("all", "final_unlabelled"):
                group = groups.get(name, {})
                subset = name != "all"
                size = minimum(r, 0.99) if subset else r
                p = select(0.95, group.get("coverage", {}).get("fraction") or 0.0)
                add(
                    f"{law}/{target}/{name}",
                    {
                        "coverage": {"p": p, **coverage_miss(r, p, subset=subset)},
                        "mean": ratio(group, "mean", size),
                        "median": ratio(group, "median", size),
                    },
                    calibrates=True,
                )

        for law in ("Dprimary", "Dnegative"):
            size = REGISTERED[law]
            negative = law == "Dnegative"
            group = {}
            if pilots:
                report = pilots[law][target]
                group = report["negative"] if negative else report["groups"]["all"]
            nominal = float(2 * norm.cdf(0.70 * norm.ppf(0.975)) - 1) if negative else 0.95
            p = select(nominal, group.get("coverage", {}).get("fraction") or 0.0)
            if negative:
                # Strict upper endpoint < .92.
                maximum = int(binom.ppf(TAIL, size, 0.92)) - 1
                coverage = {
                    "r": size,
                    "p": p,
                    "maximum": maximum,
                    "miss": float(binom.sf(maximum, size, p)),
                }
                other = {"median": ratio(group, "median", size, negative=True)}
            else:
                k = minimum(size, 0.90)
                coverage = {
                    "r": size,
                    "p": p,
                    "required": k,
                    "miss": float(binom.cdf(k - 1, size, p)),
                }
                other = {"bias": bias(group, size, False)}
            add(
                f"{law}/{target}",
                {
                    "coverage": coverage,
                    "mean": ratio(group, "mean", size, negative=negative, primary=not negative),
                    **other,
                },
            )
    group = pilots["L"]["ATE"]["groups"]["all"] if pilots else {}
    add("L/ATE", {"bias": bias(group, REGISTERED["L"], True)})
    family = _probability(calibration)
    joint = _probability(all_misses)
    weak = [name for name, cell in cells.items() if cell["pass_lower"] < 0.90]
    return {
        "main_r": r,
        "cells": cells,
        "calibration_lower": family,
        "joint_lower": joint,
        "below_90": weak,
        "meets_target": not weak and family >= 0.95 and joint >= 0.90,
    }


def _check_pilot_counts(row: Record) -> None:
    def check(rate: Record, n: int) -> int:
        count = rate["count"]
        if not (
            0 <= count <= n
            and rate["denominator"] == n
            and rate["fraction"] == (count / n if n else None)
        ):
            raise ValueError("invalid pilot denominator")
        return count

    total = row["draws"]
    check(row["converged"], total)
    for target in TARGETS:
        report = row[target]
        groups = report["groups"]
        labelled = check(groups["final_sparse"]["share"], total)
        unlabelled = check(groups["final_unlabelled"]["share"], total)
        if labelled + unlabelled > total or check(report["incremental"], total) > labelled:
            raise ValueError("inconsistent pilot subsets")
        for name, group in groups.items():
            n = check(group["share"], total)
            if name == "all" and n != total:
                raise ValueError("incomplete pilot denominator")
            check(group["coverage"], n)
        if row["setting"] == "Dnegative":
            check(report["negative"]["coverage"], total)


def power(summaries: dict[str, Record] | None = None, *, extension: bool = False) -> Record:
    """Assess the proposed declaration, without changing any sample size or gate."""
    if extension and (summaries is None or REGISTERED["D"] != 4400):
        raise ValueError("extension requires pilot settings and R=4400")
    if summaries is not None:
        if summaries.keys() != REGISTERED.keys():
            raise ValueError("incomplete pilot settings")
        for name, row in summaries.items():
            fresh = extension and name in ("D", "W")
            if (row["setting"], row["phase"], row["draws"], row["numerical_failures"]) != (
                name,
                "extension" if fresh else "pilot",
                EXTENSION_DRAWS if fresh else 400,
                0,
            ):
                raise ValueError("invalid pilot denominator or numerical failure")
            _check_pilot_counts(row)
    planned = REGISTERED["D"]
    at_target = _project(summaries, planned, observed=False)
    first = None
    for r in range(800, 20_001, 400):
        candidate = _project(summaries, r, observed=False)
        if candidate["meets_target"]:
            first = r
            break
    result: Record = {
        "at_target": at_target,
        "first_400_step": first,
        "conditioning": "All fits return numerical reports and pass paired audits. Nonconverged numerical exits stay in every denominator.",
        "dependence": "Union lower bounds over all legs, conditional worst case over every admitted yield.",
        "bootstrap_order": math.floor((BOOTSTRAPS - 1) * TAIL) + 1,
        "reviewed_shortfalls": [],
        "search_ceiling": 20_000,
    }
    if summaries is not None:
        plugin = _project(summaries, planned, observed=True)
        result.update(
            plugin=plugin,
            extend_or_diagnose=plugin["below_90"],
            convergence={k: v["converged"] for k, v in summaries.items()},
        )
    return result
