"""Count joint Wald outcomes on original replicate IDs, before taking exact limits."""

import math
from collections import Counter
from fractions import Fraction
from itertools import product

import numpy as np

from tests.studies import asymmetric_wald_properties as asym

H1 = "ho_sparse_treat"
OWNER = H1 + "_ate"
SWAP = "mover_swap_witness"
POOL = "d1_ate+d2_ate"
LOST = "lost"


def outcomes(reader, block, mutation=False):
    """Retain the comparator bit with the interval outcome for joint translations."""
    if mutation:
        limits = reader.candidate_interval(block, "mover_swap")
    elif reader is asym:
        limits = reader.candidate_interval(block, reader._reader(block))
    else:
        limits = reader._reader(block)(reader.study.ALPHA)
    hit = reader._covers(block, *limits)
    if not mutation and not np.array_equal(hit, block.covered.to_numpy(dtype=bool)):
        raise ValueError("interval disagrees with stored Wald coverage")
    identity = reader._covers(block, *reader.candidate_interval(block, "identity_normal"))
    shown = reader.withheld_triggers(block) == ""
    truth = block.truth.to_numpy(dtype=float)
    low, high = limits
    if np.any(shown & (~np.isfinite(low) | ~np.isfinite(high) | (low > high))):
        raise ValueError("invalid shown Wald interval")
    states = np.select(
        [~shown, hit, high < truth, low > truth],
        ["withheld", "hit", "below", "above"],
        default="invalid",
    )
    if "invalid" in states:
        raise ValueError("unclassified Wald outcome")
    return {
        int(i): str(state) + ("+" if other else "-")
        for i, state, other in zip(block.replicate, states, identity, strict=True)
    }


def totals(counts):
    def n(name):
        return counts.get(name + "+", 0) + counts.get(name + "-", 0)

    return {
        "requested": sum(counts.values()),
        "lost": counts.get(LOST, 0),
        "withheld": n("withheld"),
        "shown": n("hit") + n("above") + n("below"),
        "hits": n("hit"),
        "above": n("above"),
        "below": n("below"),
        "wins": counts.get("hit-", 0),
        "losses": counts.get("below+", 0) + counts.get("above+", 0),
    }


def endpoints(reader, cell, phases):
    """Read first-phase legs and pooled tails/gain with the declared loss fills."""
    first = totals(phases[0])
    all_rows = totals(sum(phases, Counter()))
    out = {}

    def add(name, value, op, limit):
        if not math.isfinite(value):
            value = None
        out[name] = clause(value, op, limit)

    if cell not in (SWAP, POOL):
        add(
            "lower_leg_ci_lower", reader._interval(first["hits"], first["requested"])[0], ">=", 0.92
        )
        add(
            "leg_shown_ci_upper" if reader is asym else "shown_ci_upper",
            reader._interval(first["hits"], first["shown"])[1],
            "<=",
            0.98,
        )
    if reader is asym and cell != POOL:
        fill = 0 if "__" in cell or cell == SWAP else all_rows["lost"]
        for side in ("below", "above"):
            add(
                side + "_ci_lower",
                reader.tail_lower(all_rows[side] + fill, all_rows["shown"] + fill),
                "<=",
                0.04,
            )
    if reader is asym and cell in (OWNER, POOL):
        b, c = all_rows["wins"], all_rows["losses"]
        observed = b + c
        if cell == OWNER:
            c += all_rows["lost"]
        else:
            b, c = c, b
        add(
            "gain_lower",
            reader.gain_lower(b, c) if observed else math.nan,
            ">" if cell == OWNER else "<=",
            0.5,
        )
    return out


def clause(value, op, limit):
    slack = None if value is None else float((limit - value) if op == "<=" else (value - limit))
    passed = None if slack is None else (slack > 0 if op == ">" else slack >= 0)
    return {
        "value": None if value is None else float(value),
        "relation": op,
        "boundary": limit,
        "slack": slack,
        "passed": passed,
    }


def verdict(cell, readings):
    flags = [c["passed"] for c in readings.values()]
    if False in flags:
        return cell == SWAP
    if None in flags:
        return None
    return not all(flags) if cell == SWAP else all(flags)


def falsifiers(reader, readings):
    def failed(cell, key):
        passed = readings[cell][key]["passed"]
        return None if passed is None else not passed

    if reader is asym:
        return {
            "mover/d2_ate": any(
                failed("d2_ate", k)
                for k in ("lower_leg_ci_lower", "above_ci_lower", "below_ci_lower")
            ),
            "means/d2_ey0": not verdict("d2_ey0", readings["d2_ey0"]),
            "mover against identity/" + POOL: failed(POOL, "gain_lower"),
        }
    return {
        name + "/" + cell: failed(cell, "lower_leg_ci_lower")
        and verdict(cell + "__" + control, readings[cell + "__" + control])
        for name, _, cell, _, control in reader.FALSIFIERS
        if cell.startswith(H1)
    }


def adjacent(anchor, before, head):
    """Round a translated joint table both ways subject to feasibility and fixed R."""
    r, n = sum(anchor.values()), sum(before.values())
    if n != sum(head.values()) or not n:
        raise ValueError("unpaired or empty phase")
    keys = sorted(set(anchor) | set(before) | set(head))
    options = []
    for key in keys:
        projected = anchor[key] + Fraction((head[key] - before[key]) * r, n)
        options.append(range(max(0, math.floor(projected)), math.ceil(projected) + 1))
    return [
        Counter(dict(zip(keys, values, strict=True)))
        for values in product(*options)
        if sum(values) == r
    ]


def switches(reader, before, head):
    """Directional 99% exact intervals, with unchanged attempts in the denominator."""
    if len(before) != len(head):
        raise ValueError("unpaired Wald transitions")
    changes = Counter((x, y) for x, y in zip(before, head, strict=True) if x != y)
    out = {"transitions": {x + " to " + y: count for (x, y), count in sorted(changes.items())}}
    for key in ("lost", "withheld", "shown", "hits", "above", "below", "wins", "losses"):
        for direction in (-1, 1):
            n = sum(
                count
                for (x, y), count in changes.items()
                if totals({y: 1})[key] - totals({x: 1})[key] == direction
            )
            out[key + ("_up" if direction == 1 else "_down")] = {
                "count": n,
                "trials": len(before),
                "interval": list(map(float, reader._interval(n, len(before)))),
            }
    return out


def project(reader, cell, registered, before, head):
    """Each list contains one ordered vector per phase, all on the same mask."""
    x, y = [list(map(Counter, side)) for side in (before, head)]
    old, new = [endpoints(reader, cell, side) for side in (x, y)]
    baseline = endpoints(reader, cell, registered)
    translated = {}
    for k, base in baseline.items():
        a, b = old[k]["value"], new[k]["value"]
        value = None if None in (a, b) else base["value"] + (b - a)
        translated[k] = clause(value, base["relation"], base["boundary"])
    cases = []
    for phases in product(*(adjacent(*p) for p in zip(registered, x, y, strict=True))):
        limits = endpoints(reader, cell, phases)
        cases.append({"counts": list(phases), "limits": limits, "passed": verdict(cell, limits)})
    decision = verdict(cell, translated)
    return {
        "before": old,
        "head": new,
        "translated": translated,
        "passed": decision,
        "phases": [
            {"before": totals(a), "head": totals(b), "switches": switches(reader, u, v)}
            for a, b, u, v in zip(x, y, before, head, strict=True)
        ],
        "count_sensitivity": cases,
        "review": not cases
        or any(
            item["passed"] is None
            or any(case["limits"][key]["passed"] != item["passed"] for case in cases)
            for key, item in translated.items()
        ),
        "nonlinear_uncertainty": "unresolved",
    }
