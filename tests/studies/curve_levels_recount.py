"""Reconstruct the historical G14 three-arm width evidence without running a fit.

The only input is the verified paired census. No candidate here changes a support
label. A red gate leaves a diagnostic report for review and stops registration.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from cleverly._design_width import RegressionWidth, longitudinal_advice, open_regressions
from cleverly._support import Support, with_width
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
            or r["fitted_horizon"] != 3
            or r["cause"] is not None
            or r["cause_index"] != 0
            or r["shared"] is not False
            or r["limit"] != 0.02
            or r["lower_bound"] is not False
            or r["unread"] is not None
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


def _decision(draw: Draw, designs: Sequence[counts.Design], *, old: bool = False) -> Record:
    unanswered = _open(draw, designs)
    floor = [(*g, u) for g, u in sorted((draw or {}).items()) if g[1] == "events" and u < 4 * g[4]]
    answered = draw is not None and not unanswered
    if old and draw is not None and answered != counts.answered(draw, designs):
        raise ValueError("historical matcher drift")
    return {
        "inside": draw == {},
        "open": unanswered,
        "below_floor": floor,
        "answered": answered,
        "kept": answered and (old or not floor),
    }


def _check_live(items: tuple[RegressionWidth, ...], decision: Record) -> None:
    pending = open_regressions([x for x in items if x.excess > 1 + 1e-9], "wald", "wald")
    if _past(pending) != ({p[:5]: p[5] for p in decision["open"]} or None):
        raise ValueError("live matcher disagrees with deployed reconstruction")


def proposed(pairs: Sequence[counts.Design]) -> list[counts.Design]:
    """Diagnostic only for this exact difference and its reverse at horizon three.

    All old designs stay. At visit three only, the proposed additional answers
    cap columns at 31 and use the larger minimum in each unit. They cannot be
    used outside this census via row-wide later-visit matching.
    """
    result = []
    for cap in CAPS:
        if cap[2] == 3:
            earned = [d[5] for d in pairs if d[:4] == cap[:4] and d[4] == 31]
            if len(earned) != 1:
                return []
            result.append((*cap[:4], 31, max(cap[5], earned[0])))
    return result


def _scope(view: Record) -> bool:
    t = view["target"]
    return (
        view["before"]["row"] == ROW
        and (view["kind"], view["interval"]) == ("wald", "wald")
        and (t["statistic"], t["cause"], t["visit"]) == ("difference", 0, 3)
        and t["regimens"] in (["2", "0"], ["0", "2"])
        and view["plans"] == [int(p) for p in t["regimens"]]
    )


def _overlay(
    view: Record, catalog: list[Record], extra: Sequence[counts.Design], *, reverse: bool = False
) -> Record:
    """Apply extra answers only to exact reads, then use the live support writer.

    Reversing a measured difference preserves target coverage and pre-width
    conditions. Reverse contributor order too, for ties in the width sentence.
    """
    kind, interval = view["kind"], view["interval"]
    before = Support(**view["before"])
    ids = view["reads"]
    if reverse:
        plans = view["plans"][::-1]
        view = {
            **view,
            "plans": plans,
            "target": {**view["target"], "regimens": view["target"]["regimens"][::-1]},
        }
        ids = [i for p in plans for i in ids if catalog[i]["plan"] == p]
    scoped = _scope(view)
    items = {}
    for i in ids:
        r = catalog[i]
        x = RegressionWidth(
            r["role"],
            f"arm{r['plan']}",
            r["cause"],
            r["visit"],
            r["horizon"],
            r["shared"],
            r["columns"],
            r["units"],
            r["unit"],
            r["limit"],
            r["lower_bound"],
            ROW,
            False,
            longitudinal_advice("tmle", needs_bounds=False),
            r["unread"],
        )
        if x.excess <= 1 + 1e-9:
            continue
        if (
            scoped
            and r["plan"] in (0, 2)
            and x.cause is None
            and r["cause_index"] == 0
            and not (x.lower_bound or x.unread or x.shared)
            and (x.role, x.visit, x.horizon, r["fitted_horizon"]) == ("outcome", 3, 3, 3)
            and x.unit in ("plan_rows", "events")
            and any(
                d[:5] == ("outcome", x.unit, 3, 3, 31)
                and x.columns <= 31
                and x.units >= d[5] * (1 - 1e-9)
                for d in extra
            )
        ):
            continue
        items[i] = x
    pending = open_regressions(items.values(), kind, interval)
    after = with_width(before, tuple(items.values()), kind, interval)
    return {
        "label": after.label,
        "reason": after.reason,
        "open": [i for i, x in items.items() if x in pending],
    }


def _recorded(view: Record) -> Record:
    return {
        "label": view["after"]["label"],
        "reason": view["after"]["reason"],
        "open": [i for i in view["reads"] if view["decisions"].get(str(i), {}).get("open")],
    }


def _compare_views(pair: Record, extra: Sequence[counts.Design], row: Record) -> Record:
    """Retain changes once per view without adding draws to the census."""
    changes = []
    checked = 0
    matched = 0
    for phase in ("report", "repeat"):
        for name, new in pair["head"]["views"][phase].items():
            old = pair["base"]["views"][phase][name]
            for j, (a, b) in enumerate(
                zip([old, *old["components"]], [new, *new["components"]], strict=True)
            ):
                for reverse in (False, True) if _scope(b) else (False,):
                    checked += 1
                    states = {}
                    for side, view in (("base", a), ("head", b)):
                        states[side] = _overlay(view, pair[side]["catalog"], (), reverse=reverse)
                        if not reverse and states[side] != _recorded(view):
                            raise ValueError(f"captured support drift in {phase} {name}")
                    proposed_state = _overlay(b, pair["head"]["catalog"], extra, reverse=reverse)
                    if _scope(b):
                        matched += 1
                        for reading, state in (
                            ("former_raw", states["base"]),
                            ("deployed", states["head"]),
                            ("proposal" if extra else "deployed", proposed_state),
                        ):
                            if bool(row[reading]["open"]) != bool(state["open"]):
                                raise ValueError("scoped open reads disagree with census")
                    if not _scope(b) and states["head"] != proposed_state:
                        raise ValueError("proposal changed an unrelated view")
                    if states["base"] != states["head"] or states["head"] != proposed_state:
                        changes.append(
                            {
                                "phase": phase,
                                "name": name,
                                "component": j - 1 if j else None,
                                "reverse_projection": reverse,
                                **states,
                                "proposal": proposed_state,
                            }
                        )
    if matched != 4:
        raise ValueError("missing measured view or reverse projection")
    return {"checked": checked, "changes": changes}


def _json(value: Any) -> bytes:
    return (
        json.dumps(value, sort_keys=True, allow_nan=False, separators=(",", ":")) + "\n"
    ).encode()


def audit(records: Sequence[Record]) -> Record:
    """Reduce only verified_draws output. Never select replicates by their outcomes."""
    from tests.studies.curve_levels_replay import seed

    check_history()
    ordered = sorted(records, key=lambda x: x["index"])
    if (
        [r["index"] for r in ordered] != list(range(N))
        or len({r["seed"] for r in ordered}) != N
        or any(r["seed"] != seed(i) for i, r in enumerate(ordered))
    ):
        raise ValueError("incomplete or duplicated original manifest")
    before = [_read(r["base"], 23) for r in ordered]
    after = [_read(r["head"], 31) for r in ordered]
    for r, b, h in zip(ordered, before, after, strict=True):
        if (
            r["base"]["loss"] != r["head"]["loss"]
            or r["base"]["constants"] != r["head"]["constants"]
            or {(x.plan, x.visit, x.unit): x.units for x in b}
            != {(x.plan, x.visit, x.unit): x.units for x in h}
        ):
            raise ValueError(f"unpaired units or paths at {r['index']}")

    old = [_past(b, historical=True) for b in before]
    # X237 would omit a lost fit. The original slice has N complete records.
    # Even if reproduction fails, keep all losses in every reported denominator.
    complete = [d for d in old if d is not None]
    original = counts.pruned([complete]) if complete else []
    actual = [_past(h) for h in after]
    pairs, tail = derive(actual)
    extra = proposed(pairs)
    scenarios = ["historical", "former_raw", "empirical", "deployed"]
    if extra:
        scenarios.append("proposal")
    ledger = []
    for i, r in enumerate(ordered):
        base = _past(before[i])
        raw = actual[i]
        terminal = {x.plan: x.units for x in after[i] if x.visit == 3 and x.unit == "plan_rows"}
        if sum(terminal.values()) > 2000 + 1e-9:
            raise ValueError("disjoint final masks exceed sample")
        row = {
            "index": i,
            "seed": r["seed"],
            "loss": r["head"]["loss"],
            "constants": r["head"]["constants"],
            "terminal_rows": terminal,
            "tail": i in tail,
            "historical": _decision(old[i], original, old=True),
            "former_raw": _decision(base, CAPS),
            "empirical": _decision(raw, pairs),
            "deployed": _decision(raw, CAPS),
        }
        if extra:
            row["proposal"] = _decision(raw, (*CAPS, *extra))
        _check_live(before[i], row["former_raw"])
        _check_live(after[i], row["deployed"])
        if len(terminal) == 2 and row["deployed"]["answered"]:
            raise ValueError("two active final masks cannot clear the deployed cap")
        # Compare one change at a time. Each changed bit has both open sets above.
        row["changes"] = [
            reason
            for a, b, reason in (
                ("historical", "former_raw", "raw units and exact event floor"),
                ("former_raw", "deployed", "corrected width under frozen caps"),
                ("deployed", "empirical", "recomputed thresholds and columns"),
                ("deployed", "proposal", "restricted extension"),
            )
            if b in row and row[a]["kept"] != row[b]["kept"]
        ]
        ledger.append(row)

    required = N - N // 200
    results = {}
    for name in scenarios:
        decisions = [r[name] for r in ledger]
        kept = sum(x["kept"] for x in decisions)
        results[name] = {
            "inside": sum(x["inside"] for x in decisions),
            "answered": sum(x["answered"] for x in decisions),
            "event_failures": sum(bool(x["below_floor"]) for x in decisions),
            "kept": kept,
            "share": kept / N,
            "shortfall": max(required - kept, 0),
            "failed": [r["index"] for r in ledger if not r[name]["kept"]],
        }
    blockers = []
    if (
        len(complete) != N
        or tuple(original) != CAPS
        or results["historical"]["inside"] != 0
        or results["historical"]["kept"] != 1592
    ):
        blockers.append("historical CSV reproduction")
    for name in ("former_raw", "empirical", "deployed"):
        if results[name]["shortfall"]:
            blockers.append(name)
    earned = [] if results["empirical"]["shortfall"] else pairs
    links = [{"cap": cap, "earned": [p for p in earned if dominates(p, cap)]} for cap in CAPS]
    if any(not link["earned"] for link in links):
        blockers.append("cap domination")
    return {
        "version": 2,
        "source": SOURCE,
        "row": ROW,
        "kind": "wald",
        "interval": "wald",
        "draws": N,
        "required": required,
        "records_sha256": hashlib.sha256(_json(ordered)).hexdigest(),
        "historical_designs": original,
        "empirical_candidates": pairs,
        "cap_links": links,
        "proposal": {
            "additions": extra,
            "directions": [[2, 0], [0, 2]],
            "cause": 0,
            "visit": 3,
            "horizon": 3,
            "role": "outcome",
            "authorized": False,
        },
        "losses": sum(r["loss"] is not None for r in ledger),
        "no_regressions": sum(not h for h in after),
        "constant_paths": sum(len(r["constants"]) for r in ledger),
        "both_final": sum(len(r["terminal_rows"]) == 2 for r in ledger),
        "results": results,
        "blockers": blockers,
        "ledger": ledger,
    }


def main() -> None:
    """Write once or verify from scratch, preserving any adverse result."""
    from tests.studies.curve_levels_replay import verified_draws

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    hashes = {}
    for path in (counts.CELLS, counts.DESIGNS):
        source = subprocess.check_output(
            ["git", "show", f"db5a9683934db995ba3cf55a94ab8915f22b5108:tests/studies/{path.name}"],
            cwd=path.parent,
        )
        if source != path.read_bytes():
            raise ValueError(f"changed historical table {path.name}")
        hashes[path.name] = hashlib.sha256(source).hexdigest()
    records = verified_draws(args.root)
    report = audit(records)
    # Stream the paired captures once thresholds are known. Never hold the full
    # fit evidence in memory or use an unverified projection to issue a label.
    views = []

    def observe(i: int, pair: Record) -> None:
        if i != len(views):
            raise ValueError("view manifest order")
        views.append(_compare_views(pair, report["proposal"]["additions"], report["ledger"][i]))

    if verified_draws(args.root, observe=observe) != records or len(views) != N:
        raise ValueError("view census changed")
    for row, diff in zip(report["ledger"], views, strict=True):
        row["views"] = diff
    data = _json({**report, "tables_sha256": hashes})
    if args.verify:
        if args.report.read_bytes() != data:
            raise ValueError("recount verification failed")
    else:
        with args.report.open("xb") as out:
            out.write(data)
    if report["blockers"]:
        raise SystemExit(f"Stop registration and adaptive work: {report['blockers']}")


if __name__ == "__main__":
    main()
