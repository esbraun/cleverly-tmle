"""Predeclared comparisons, controls and stopping boundaries."""

from copy import deepcopy
from math import isclose

from scipy.stats import binomtest, fisher_exact

ALPHA = 0.0005


def rates(row, other, n):
    if "exact" in other:
        return {
            "failed": float(row["failed"] == 0),
            "withheld": float(row["withheld"] == 0),
            "shown": float(row["shown"] == n),
            "covered": binomtest(row["covered"], n, other["exact"]).pvalue,
        }
    tests = {}
    for key in ("failed", "withheld", "shown", "covered", "conditional"):
        field = "covered" if key == "conditional" else key
        table = []
        for sample in (row, other):
            total = sample["shown"] if key == "conditional" else n
            table.append([sample[field], total - sample[field]])
        if all(map(sum, table)):
            tests[key] = float(fisher_exact(table, alternative="two-sided").pvalue)
    return tests


def compare(actual, reference, n):
    problems = []
    if actual["groups"] != reference["groups"]:
        problems.append("groups")
    if list(actual["rows"]) != list(reference["rows"]):
        return [*problems, "rows"]
    for label, row in actual["rows"].items():
        other = reference["rows"][label]
        if not isclose(row["truth"], other["truth"], abs_tol=1e-10, rel_tol=0):
            problems.append("truth")
        problems.extend(k for k, p in rates(row, other, n).items() if p <= ALPHA)
    return problems


def controls(actual, reference, n, size):
    """Grid must detect each fault through its intended comparison."""
    flat = deepcopy(actual)
    for row in flat["rows"].values():
        row["truth"] = actual["rows"]["as fitted"]["truth"]
    everyone = dict(actual, groups=[list(range(size))])
    loss = deepcopy(actual)
    for row in loss["rows"].values():
        row["withheld"] += row["shown"] // 2
        row["shown"] -= row["shown"] // 2
        row["covered"] //= 2
    for change, key in ((flat, "truth"), (everyone, "groups"), (loss, "shown")):
        if key not in compare(change, reference, n):
            raise ValueError(f"Undetected control {key}")


def flags(rows):
    low = any(10 * r["covered"] < 9 * r["shown"] for r in rows)
    return low, low or any(10 * r["shown"] < 9 * r["requested"] for r in rows)


def decision(part, hits, total):
    if part == "B" and total == 60:
        if 42 <= hits <= 47:
            return "extend"
        ok = hits >= 48
    elif part == "B" and total == 120:
        ok = hits >= 96
    elif part == "C" and total == 60:
        ok = hits <= 6
    else:
        raise ValueError("Incomplete or unexpected batch")
    return "met" if ok else "miss"
