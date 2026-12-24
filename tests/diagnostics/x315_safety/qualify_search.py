"""X315 pre-extension design optimization. No empirical triggers enter the objective."""

from bisect import bisect_left
from itertools import product
from math import prod

from . import forecast_search as fs

ORIGINAL = ("ratio", "finite")
AMENDED = (*ORIGINAL, "envelope", "envelope_finite")
UPPER = ("ratio", "finite_upper", "envelope", "envelope_finite_upper")
REQUIRED = (fs.P, 1e-6)


def products(rows, keys, p, scenario=fs.REFERENCE):
    """Take the minimum only after forming each complete calibration product."""
    c = min(prod(fs.design(row, key, p=p) for row in rows[:5]) for key in keys)
    return c, c * prod(fs.design(row, scenario=scenario, p=p) for row in rows[5:])


def minimum(rows, keys):
    return min(row["floor"][key] for row in rows[:5] for key in keys)


def clears(reading, calibration, whole, margin=fs.EPS):
    return reading >= 0.90 + margin and calibration >= 0.95 + margin and whole >= 0.90 + margin


def p_max(rows, keys):
    floor = minimum(rows, keys)
    if not clears(floor, *products(rows, keys, 0.0)):
        return None
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if clears(floor, *products(rows, keys, mid)):
            lo = mid
        else:
            hi = mid
    return lo


def _options(grid, laws, keys, margin):
    # All charges are monotone in p. Each remaining-law factor is common to
    # every calibration calculation, so the worst complete product suffices.
    choices = []
    for law in laws:
        choices.append(
            [
                (size, row["seconds"], [fs.design(row, key, p=max(REQUIRED)) for key in keys])
                for size, row in grid[law].items()
                if law not in fs.CAL or min(row["floor"][k] for k in keys) >= 0.90 + margin
            ]
        )
    for group in product(*choices):
        sizes, costs, factors = zip(*group, strict=True)
        yield sum(costs), sum(sizes), sizes, min(map(prod, zip(*factors, strict=True)))


def _solve(grid, keys, margin):
    cal = fs._front(_options(grid, fs.CAL, keys, margin))
    rest = fs._front(_options(grid, fs.REST, (fs.REFERENCE,), margin))
    winner = None
    for cost, count, sizes, c in cal:
        if c < 0.95 + margin:
            continue
        # Test the product directly, including at a floating-point tie.
        i = bisect_left(rest, 0.90 + margin, key=lambda x, c=c: c * x[-1])
        if i < len(rest):
            seconds, draws, other, prob = rest[i]
            candidate = (cost + seconds, count + draws, sizes + other, c, c * prob)
            if winner is None or candidate < winner:
                winner = candidate
    return {"winner": winner, "calibration_front": cal, "remaining_front": rest}


def search(grid):
    lower = _solve(grid, AMENDED, fs.EPS)
    upper = _solve(grid, UPPER, -fs.EPS)
    a, b = lower["winner"], upper["winner"]
    if a is None and b is None:
        status = "infeasible"
    elif a is None or b is None or a[2] != b[2]:
        status = "unresolved"
    else:
        status = "frozen_for_review"
    return {
        "status": status,
        "frozen_vector": a[2] if status == "frozen_for_review" else None,
        "conservative": lower,
        "optimistic": upper,
    }
