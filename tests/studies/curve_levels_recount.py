"""Reconstruct the historical G14 three-arm width evidence without running a fit.

The only input is the verified paired census. No candidate here changes a support
label. A red gate leaves a diagnostic report for review and stops registration.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Sequence
from typing import Any

from cleverly._design_width import RegressionWidth
from cleverly._support_rows import DESIGN_WIDTH_LIMIT, STUDIED_DESIGNS
from tests.studies import longitudinal_width_counts as counts

ROW = "G14.three_arm"
SOURCE = (
    "point-treatment-survival",
    "interval_calibration/three_arm_t3__correctly_specified",
    "ate_regimen[arm2 vs arm0 @ t=3]",
)
N = 1600
CAPS: tuple[counts.Design, ...] = (
    ("outcome", "events", 2, 3, 15, 432.61),
    ("outcome", "events", 3, 3, 23, 164.0),
    ("outcome", "plan_rows", 2, 3, 15, 448.0),
    ("outcome", "plan_rows", 3, 3, 23, 348.0),
)
Record = dict[str, Any]
# None denotes a recorded loss or an entirely constant target, never an inside draw.
Draw = dict[counts.Group, float] | None


def check_history() -> None:
    """Check the historical owner slice and the four deployed caps."""
    with counts.CELLS.open(encoding="utf-8") as rows:
        cells = [tuple(x) for x in csv.reader(rows) if x[0] == ROW]
    with counts.DESIGNS.open(encoding="utf-8") as rows:
        designs = [tuple(x) for x in csv.reader(rows) if x[0] == ROW]
    shown = (ROW, "wald", "wald")
    live = tuple(
        (p.role, p.unit, p.visit, p.horizon, p.columns, p.units)
        for p in STUDIED_DESIGNS[ROW]
        if (p.kind, p.interval) == shown[1:]
    )
    if (
        cells != [(*shown, *SOURCE, str(N), "0.0", "0.995")]
        or designs != [(*shown, *map(str, d)) for d in CAPS]
        or live != CAPS
        or DESIGN_WIDTH_LIMIT != 0.02
    ):
        raise ValueError("historical source or deployed boundary changed")


def _read(fit: Record, final: int) -> tuple[RegressionWidth, ...]:
    """Check both plans and every node before grouping any read ratios."""
    if fit["loss"] is not None:
        if not fit["loss"] or fit["ratios"] or fit["constants"]:
            raise ValueError("invalid whole-vector loss")
        return ()
    expected = {(p, t, u) for p in (0, 2) for t in (1, 2, 3) for u in ("plan_rows", "events")}
    for c in fit["constants"]:
        if not c["reason"]:
            raise ValueError("unexplained constant")
        for unit in ("plan_rows", "events"):
            key = c["plan"], c["visit"], unit
            if key not in expected:
                raise ValueError("unexpected constant")
            expected.remove(key)
    items = []
    for r in fit["ratios"]:
        key = r["plan"], r["visit"], r["unit"]
        if (
            key not in expected
            or r["role"] != "outcome"
            or r["horizon"] != 3
            or r["columns"] != {1: 7, 2: 15, 3: final}[r["visit"]]
            or not math.isfinite(r["units"])
            or r["units"] < 0
            or r.get("limit", 0.02) != 0.02
            or r.get("lower_bound")
            or r.get("unread")
        ):
            raise ValueError(f"invalid historical read {key}")
        expected.remove(key)
        items.append(
            RegressionWidth(
                "outcome",
                f"arm{r['plan']}",
                None,
                r["visit"],
                3,
                False,
                r["columns"],
                r["units"],
                r["unit"],
                0.02,
                False,
                ROW,
                False,
                "",
            )
        )
    if expected:
        raise ValueError(f"missing historical reads {sorted(expected)}")
    return tuple(items)


def _past(items: tuple[RegressionWidth, ...], *, historical: bool = False) -> Draw:
    if not items:
        return None
    if historical:
        ratios = [
            (
                x.role,
                x.plan,
                x.cause,
                x.visit,
                x.horizon,
                x.columns,
                round(x.units, 3),
                x.unit,
                x.limit,
                x.lower_bound,
            )
            for x in items
        ]
        return counts.past(ratios, range(len(ratios)))
    result: dict[counts.Group, float] = {}
    for x in items:
        if x.excess > 1 + 1e-9:
            g = ("outcome", x.unit, x.visit, 3, x.columns)
            result[g] = min(result.get(g, math.inf), x.units)
    return result


def _floor(draw: Draw) -> bool:
    return draw is not None and all(g[1] != "events" or u >= 4 * g[4] for g, u in draw.items())


def _answers(g: counts.Group, u: float, d: counts.Design) -> bool:
    return (
        g[:2] == d[:2] and g[2] >= d[2] and g[3] >= d[3] and g[4] <= d[4] and u >= d[5] * (1 - 1e-9)
    )


def _open(draw: Draw, designs: Sequence[counts.Design]) -> list[counts.Design]:
    return [
        (*g, u)
        for g, u in sorted((draw or {}).items())
        if not any(_answers(g, u, d) for d in designs)
    ]


def _kept(draw: Draw, designs: Sequence[counts.Design]) -> bool:
    return _floor(draw) and not _open(draw, designs)


def _enough(draws: Sequence[Draw], designs: Sequence[counts.Design]) -> bool:
    return bool(draws) and sum(not _kept(x, designs) for x in draws) <= len(draws) // 200


def derive(draws: Sequence[Draw]) -> tuple[list[counts.Design], list[int]]:
    """One positive in original replicate order, with the exact study event floor."""
    eligible = [i for i, x in enumerate(draws) if _floor(x)]
    spare = len(draws) // 200 - (len(draws) - len(eligible))
    if spare < 0 or _enough(draws, ()):
        return [], []
    groups = sorted({g for i in eligible for g in draws[i]})
    # Stable ranks start at one. Missing groups tie with the last possible rank.
    rank = dict.fromkeys(eligible, len(eligible))
    for g in groups:
        present = [i for i in eligible if g in draws[i]]
        for k, i in enumerate(sorted(present, key=lambda i: draws[i][g]), 1):
            rank[i] = min(rank[i], k)
    ordered = sorted(eligible, key=rank.__getitem__)
    held = ordered[spare:]
    pairs = []
    for g in groups:
        units = [draws[i][g] for i in held if g in draws[i]]
        if units:
            minimum = math.floor(min(units) * 100) / 100
            if g[1] == "events" and minimum < 4 * g[4]:
                raise ValueError("candidate below event floor")
            pairs.append((*g, minimum))
    for d in sorted(pairs, key=lambda d: (-d[2], -d[3], d[5])):
        rest = [p for p in pairs if p != d]
        if _enough(draws, rest):
            pairs = rest
    return pairs, ordered[:spare]


def dominates(pair: counts.Design, cap: counts.Design) -> bool:
    """Within this row and Wald scope every answer of cap is an answer of pair.

    Visit and horizon lower bounds can only decrease, the column ceiling can only
    increase and the units minimum can only decrease. Multiplication by the same
    positive tolerance factor preserves the last inequality. Both event designs
    must themselves be admissible. The study's observation floor depends only on
    the actual width, so it is unchanged for every such input.
    """
    return (
        pair[:2] == cap[:2]
        and pair[2] <= cap[2]
        and pair[3] <= cap[3]
        and pair[4] >= cap[4]
        and pair[5] <= cap[5]
        and all(p[1] != "events" or p[5] >= 4 * p[4] for p in (pair, cap))
    )
