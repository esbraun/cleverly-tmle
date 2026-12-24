"""Checks repeated at launch and merge, and paired statistics shared with the witnesses."""

import math

import numpy as np
from scipy.stats import beta, binom, norm

from tests.diagnostics.x315_block_noise.records import Record, finite, parity, require
from tests.studies import sparse_arm_support as sparse


def arithmetic() -> Record:
    require(
        sparse.B == 2000
        and sparse.CONFIDENCE == 0.99
        and sparse.CONTROL_WIDTH_BAR == 0.95
        and sparse.RATIO_BAR == sparse.COVERAGE_BAR == 0.92,
        "S thresholds",
    )
    checks: Record = {}
    for n, j in ((400, 18), (3420, 233), (3600, 246), (5700, 403)):
        require(binom.cdf(j, n, 0.08) <= 0.005 < binom.cdf(j + 1, n, 0.08), "binomial cutoff")
        require(sparse.cp(n - j, n)[0] >= 0.92 > sparse.cp(n - j - 1, n)[0], "S cutoff")
        checks[str(n)] = {
            "misses": j,
            "coverage_pass": float(binom.cdf(j, n, 0.05)),
            "log_ratio_pass": float(norm.cdf(math.log(1 / 0.92) * math.sqrt(n) / 0.9 - 2.57583)),
        }
    p = float(binom.sf(99, 400, 0.3))
    support = float(binom.cdf(379, 400, 0.99))
    se = math.sqrt(0.004 / 3600)
    bernstein = math.exp(-3600 * 0.005**2 / (2 * (0.004 + 0.005 / 3)))
    tail = float(binom.cdf(3599, 16000, 0.3))
    z = [(0.95 - t) / 0.01 for t in (0.839, 0.844)] + [
        (0.95 - t) / (d * math.sqrt(1 / 400 + 1 / 6000))
        for t, d in ((0.83874, 0.05855), (0.83338, 0.05994))
    ]
    family = (
        1
        - sum(
            k * (2 - checks[n]["coverage_pass"] - checks[n]["log_ratio_pass"] + support)
            for n, k in (("3420", 8), ("5700", 2))
        )
        - float(norm.sf(z).sum())
    )
    require(
        abs(p - 0.98838) < 5e-6
        and 1 - 4 * (1 - p) > 0.9535
        and support < 1.36e-9
        and abs(checks["400"]["coverage_pass"] - 0.3771) < 5e-5,
        "pilot arithmetic",
    )
    require(
        min(z[:2]) > 10.59999 and min(z[2:]) > 36 and family > 0.98,
        "control or calibration arithmetic",
    )
    require(
        abs(se - 0.001054) < 1e-6 and bernstein < 0.00036 and tail < 1e-70, "changed arithmetic"
    )
    return {
        "cutoffs": checks,
        "control_z": z,
        "calibration_bound": family,
        "signed_se": se,
        "bernstein": bernstein,
        "changed_tail": tail,
        "support_miss": support,
        "changed_100": p,
        "joint_bound": 1 - 4 * (1 - p),
        "zero_loss": 0.998**120,
    }


def paired(rows: list[tuple[bool, bool]]) -> Record:
    """Order of every table is both, baseline alone, comparator alone, neither."""
    require(all(type(x) is bool and type(y) is bool for x, y in rows), "missing cover")
    n = len(rows)
    both, lost, gained, _neither = cells = [
        rows.count(pair) for pair in ((True, True), (True, False), (False, True), (False, False))
    ]
    if not n:
        return {"n": 0, "cells": cells, "loss": None, "se": None, "ci": None, "coverage": None}
    delta = (lost - gained) / n
    require(math.isclose(delta, sum(int(x) - int(y) for x, y in rows) / n), "discordance direction")

    def interval(k: int) -> tuple[float, float]:
        return (
            float(beta.ppf(0.0025, k, n - k + 1)) if k else 0.0,
            float(beta.isf(0.0025, k + 1, n - k)) if k < n else 1.0,
        )

    ll, lh = interval(lost)
    gl, gh = interval(gained)
    se = math.sqrt(max(0.0, (lost + gained) / n - delta**2) / (n - 1)) if n > 1 else None
    return {
        "n": n,
        "cells": cells,
        "loss": delta,
        "se": se,
        "ci": [ll - gh, lh - gl],
        "coverage": [
            {"k": k, "fraction": k / n, "ci": sparse.cp(k, n)} for k in (both + lost, both + gained)
        ],
    }


def width_ratio(pairs: list[list[float]]) -> float:
    require(
        bool(pairs) and all(finite(a) and finite(b) and a > 0 and b > 0 for a, b in pairs),
        "invalid width pair",
    )
    a, b = np.asarray(pairs).T
    return float(a.sum() / b.sum())


def check_pair(base: Record, alternate: Record) -> None:
    parity(alternate["center"], base["center"], "changed center")
    parity(alternate["truth"], base["truth"], "changed truth")


def versions(law, i, smoke):
    names = ["guarded"]
    if smoke or i < 20 or law >= 16:
        names.append("20")
    if law >= 21:
        names.append("160")
    if law == 11:
        names.append("M1")
    if law == 15:
        names.append("uncal")
    return tuple(names)


def check_versions(law: int, i: int, draw: Record, *, failed: bool = False) -> None:
    expected = {"guarded"}
    if i < 20 or law >= 16 or failed:
        expected.add("20")
    if law >= 21:
        expected.add("160")
    if law in (11, 15):
        expected.add("M1" if law == 11 else "uncal")
    require(set(draw) == expected, "missing or unexpected fit")


def check_mutations() -> None:
    witness = {"center": 0.2, "truth": 0.3}
    for mutate in (
        lambda: check_pair(witness, {**witness, "center": 0.21}),
        lambda: check_versions(11, 0, {"guarded": {}, "20": {}}),
        lambda: width_ratio([[0.1, 0.0]]),
        lambda: width_ratio([]),
    ):
        try:
            mutate()
        except ValueError:
            continue
        raise ValueError("ineffective control")
    table = paired([(True, False), (True, False), (False, True), (False, False)])
    require(table["cells"] == [0, 2, 1, 1] and table["loss"] == 0.25, "discordance direction")
