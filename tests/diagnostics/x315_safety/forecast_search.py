"""Factorized deterministic sizing search for X315.

Each law/rung stores all probabilities before taking cross-law products.
For any vector, including pruned vectors, vector_report(grid, sizes) restores
the paired comparison and solves the residual rate by monotone bisection.
The independent sensitivity illustrations use the same exposure counts.
"""

from bisect import bisect_left
from itertools import product
from math import prod

from .forecast_clauses import union

LAWS = (11, 12, 13, 14, 15, 16, 17, 21, 22)
CAL = LAWS[:5]
REST = LAWS[5:]
P = 5e-7
KNOWN = 1e-9
RATES = (0.0, 1e-8, 1e-7, P, 1e-6, 1e-5, 1e-4)
EPS = 1e-8
REFERENCE = "0.95/0.004/0"
CHECKS = ("ratio", "finite", "finite_upper", "log", "benchmark", "inflated", "tail")


def exposure(law, r):
    # Actual primary draw and additional prefix exposures. A forced check
    # contributes only 20 observations to zero-stop prediction.
    return [r] + ([20] if law in CAL else []) + {11: [2000], 15: [6000]}.get(law, [])


def charge(law, r):
    x = exposure(law, r)
    return {
        "exposures": sum(x),
        "prefixes": x[1:],
        "known": sum(x) * KNOWN,
        "zero_event_miss": [
            1 - prod((m + 0.5 + i) / (m + 1 + i) for i in range(size))
            for size, m in zip(x, [400] + ([20] if law in CAL else []) + [400], strict=False)
        ],
        "independent": {str(p): (1 - p) ** sum(x) for p in RATES},
    }


def design(score, key="ratio", scenario=REFERENCE, p=P):
    base = score["model"][key] if key in score["model"] else score["model"][scenario]
    return max(0.0, base - score["known"] - p * score["exposures"])


def _front(options):
    """Keep cost/draw/lex tie order and strict improvements in success."""
    front = []
    for item in sorted(options):
        if not front or item[-1] > front[-1][-1]:
            front.append(item)
    return front


def _options(grid, laws, keys, scenario):
    # For the two simultaneous calibration requirements form separate
    # products, then take the minimum. All later laws share one factor.
    candidates = []
    for law in laws:
        single = []
        for r, row in grid[law].items():
            if min(row["floor"].get(k, 1.0) for k in keys) < 0.90 + EPS:
                continue
            single.append((r, row["seconds"], [design(row, k, scenario) for k in keys]))
        candidates.append(single)
    for group in product(*candidates):
        joint = min(prod(item[2][i] for item in group) for i in range(len(keys)))
        sizes = tuple(item[0] for item in group)
        yield sum(item[1] for item in group), sum(sizes), sizes, joint


def solve(grid, keys=("ratio", "finite"), scenario=REFERENCE, save=False):
    """Prune only within families. Join along the increasing success frontier."""
    cal = _front(_options(grid, CAL, keys, scenario))
    rest = _front(_options(grid, REST, keys, scenario))
    winner = None
    success = [item[-1] for item in rest]
    for cost, count, sizes, c in cal:
        if c < 0.95 + EPS:
            continue
        index = bisect_left(success, (0.90 + EPS) / c)
        if index < len(rest):
            other, m, t, prob = rest[index]
            candidate = cost + other, count + m, sizes + t, c, c * prob
            if winner is None or candidate < winner:
                winner = candidate
    return {
        "winner": winner,
        **({"calibration_front": cal, "remaining_front": rest} if save else {}),
    }


def _joint(rows, p, scenario=REFERENCE):
    c = min(prod(design(s, key, p=p) for s in rows[:5]) for key in ("ratio", "finite"))
    return c, c * prod(design(s, scenario=scenario, p=p) for s in rows[5:])


def vector_report(grid, sizes):
    """Recover a vector from the complete rung table, including after JSON roundtrip."""
    rows = [
        grid[str(l)][str(r)] if str(l) in grid else grid[l][r]
        for l, r in zip(LAWS, sizes, strict=True)
    ]
    floor = min(min(s["floor"].get(key, 1.0) for key in ("ratio", "finite")) for s in rows)

    def clears(rate):
        c, w = _joint(rows, rate)
        return floor >= 0.90 + EPS and c >= 0.95 + EPS and w >= 0.90 + EPS

    pmax = None
    if clears(0.0):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if clears(mid):
                lo = mid
            else:
                hi = mid
        pmax = lo
    forecasts = {}
    for key in ("plugin", "observed", "with_stops"):
        forecasts[key] = [prod(s[key] for s in rows[:stop]) for stop in (5, 9)]
    for key in CHECKS:
        forecasts["design_" + key] = [prod(design(s, key) for s in rows[:stop]) for stop in (5, 9)]
    return {
        "sizes": sizes,
        "seconds": sum(row["seconds"] for row in rows),
        "min_reading": floor,
        "p_max": pmax,
        "calibration_whole": forecasts,
        "risk": {str(rate): _joint(rows, rate) for rate in RATES},
        "independent_no_stop": {
            str(rate): (1 - rate) ** sum(row["exposures"] for row in rows) for rate in RATES
        },
        "discordance": {name: _joint(rows, P, name)[1] for name in rows[-1]["model"]},
    }


def family_check(grid, mode, keys, *, optimistic=False):
    """Centered feasibility uses only the ten readings and support."""
    floor = 0.90 - EPS if optimistic else 0.90 + EPS
    choices = []
    for law in CAL:
        choices.append(
            [
                tuple(
                    union(*(v[mode]["joint"][key] for v in row["readings"].values()))
                    for key in keys
                )
                for row in grid[law].values()
                if all(
                    v[mode]["joint"][key] >= floor for v in row["readings"].values() for key in keys
                )
            ]
        )
    return max(
        (min(prod(p) for p in zip(*combo, strict=True)) for combo in product(*choices)), default=0.0
    )
