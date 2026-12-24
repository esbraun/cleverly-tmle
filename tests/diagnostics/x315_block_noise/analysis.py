"""One paired development look, separate selection audit, and descriptive controls."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from functools import cache
from statistics import fmean, stdev

from scipy.stats import binom, nct, norm, t

from .records import OWNERS, PRIMARY, Record, components, finite, parity, require
from .seeds import DRAWS

R = DRAWS[2]
MIN_PAIRS = 144
MIN_CHANGED = 80


def sizing(sd: float = 0.060, availability: float = 0.99, guard_sd: float = 0.030) -> Record:
    """Planning only. Primary availability is assumed complete, sign tail normal."""
    critical = float(t.ppf(0.99, R - 1))
    power = float(nct.sf(critical, R - 1, 0.020 * math.sqrt(R) / sd))
    missing = float(binom.cdf(MIN_PAIRS - 1, R, availability))
    unchanged = float(binom.cdf(MIN_CHANGED - 1, R, 0.70))
    sign = float(norm.cdf(-0.010 * math.sqrt(MIN_PAIRS) / guard_sd))
    joint = 1 - 2 * (1 - power)
    return {
        "critical": critical,
        "power": power,
        "mechanism_lower": max(0.0, joint),
        "numeric_miss": missing,
        "change_miss": unchanged,
        "sign_miss": sign,
        "progression_lower": max(0.0, joint - 12 * (missing + unchanged + sign)),
    }


@cache
def _critical(n: int, probability: float) -> float:
    return float(t.ppf(probability, n - 1))


def describe(xs: list[float]) -> Record:
    n = len(xs)
    require(all(map(finite, xs)), "nonfinite comparison")
    if not n:
        return {"n": 0, "empty": True}
    mean = fmean(xs)
    result: Record = {
        "n": n,
        "mean": mean,
        "positive": sum(x > 0 for x in xs),
        "negative": sum(x < 0 for x in xs),
        "zero": xs.count(0),
        "minimum": min(xs),
        "maximum": max(xs),
    }
    if n > 1:
        sd = stdev(xs)
        mcse = sd / math.sqrt(n)
        width = _critical(n, 0.995) * mcse
        result.update(
            sd=sd,
            mcse=mcse,
            interval99=[mean - width, mean + width],
            lower99=mean - _critical(n, 0.99) * mcse,
        )
    return result


def _tails(xs: list[float]) -> Record:
    biggest = max(range(len(xs)), key=lambda i: abs(xs[i]))
    absolute = math.fsum(map(abs, xs))
    ordered = sorted(xs)
    return dict(
        **describe(xs),
        largest_replicate=biggest + 1,
        largest_contribution=xs[biggest] / len(xs),
        largest_absolute_share=abs(xs[biggest]) / absolute if absolute else None,
        bottom=ordered[:5],
        top=ordered[-5:],
    )


def mechanism(draws: list[Record]) -> Record:
    require(len(draws) == R, "mechanism draw count")

    def contrast(prefix: str) -> list[float]:
        return [
            math.log(d[prefix + "20"]["targets"]["ey0"]["se"])
            - math.log(d[prefix + "160"]["targets"]["ey0"]["se"])
            for d in draws
        ]

    observed, conditional, population = map(contrast, ("", "q", "p"))

    def minus(x: list[float], y: list[float]) -> list[float]:
        return [a - b for a, b in zip(x, y, strict=True)]

    contrasts = {
        "D_I": observed,
        "D_q": conditional,
        "D_p": population,
        "assignment": minus(observed, conditional),
        "composition": minus(conditional, population),
        "frequency": minus(observed, population),
    }
    summaries = {name: _tails(values) for name, values in contrasts.items()}
    tests = [summaries[name] for name in ("D_I", "frequency")]
    require(all(test["sd"] > 0 for test in tests), "zero primary variance")
    return {"contrasts": summaries, "pass": all(test["lower99"] > 0 for test in tests)}


def selection(draws: list[Record]) -> Record:
    values: dict[str, dict[str, list[float]]] = {}
    for k in ("20", "160"):
        parts = {
            name: [draw[k]["selection"][name] for draw in draws] for name in ("own", "transfer")
        }
        parts["difference"] = [a - b for a, b in zip(parts["own"], parts["transfer"], strict=True)]
        values[k] = parts
    values["20_minus_160"] = {
        name: [a - b for a, b in zip(xs, values["160"][name], strict=True)]
        for name, xs in values["20"].items()
    }

    def excludes_zero(summary: Record) -> bool:
        lo, hi = summary["interval99"]
        return lo > 0 or hi < 0

    table = {k: {name: describe(x) for name, x in row.items()} for k, row in values.items()}
    audit = any(excludes_zero(row["transfer"]) for row in table.values())
    return {
        "audit_required": audit,
        "H": table,
        "selection_witness": {
            k: not audit and excludes_zero(row["difference"]) for k, row in table.items()
        },
    }


def _pairs(draws: list[Record], target: str, version: str, names: tuple[str, ...]) -> Record:
    numeric: list[float] = []
    supported: list[float] = []
    shifts: dict[str, list[float]] = defaultdict(list)
    changes = Counter(dict.fromkeys(names, 0))
    transitions: Counter[str] = Counter()
    changed = 0
    for draw in draws:
        a = draw["20"]["targets"][target]
        b = draw[version]["targets"][target]
        transitions[f"{a['refusal'] or a['status']} -> {b['refusal'] or b['status']}"] += 1
        if a["refusal"] or b["refusal"]:
            continue
        fallback = version == "guarded" and draw[version]["branch"] == "20"
        if fallback:
            parity(b, a, "fallback")
        if version == "guarded" and not fallback:
            moved = set(names).intersection(draw[version]["changed"])
            changes.update(moved)
            changed += bool(moved)
        if a["critical"] is None or b["critical"] is None:
            require(a["critical"] is b["critical"], "critical value type changed")
            for part, value in a["component_criticals"].items():
                shifts["critical_" + part].append(
                    0.0 if fallback else math.log(value) - math.log(b["component_criticals"][part])
                )
        else:
            shifts["critical"].append(
                0.0 if fallback else math.log(a["critical"]) - math.log(b["critical"])
            )
        for field in ("se", "pre_se", "multiplier"):
            shifts[field].append(0.0 if fallback else math.log(a[field]) - math.log(b[field]))
        numeric.append(shifts["se"][-1])
        if a["supported"] and b["supported"]:
            supported.append(numeric[-1])
    answer: Record = {
        "numeric": describe(numeric),
        "joint_support": describe(supported),
        "transitions": dict(transitions),
        "log_changes": {field: describe(xs) for field, xs in shifts.items() if field != "se"},
    }
    if version == "guarded":
        answer.update(changed=changed, components=dict(changes))
    return answer


def screen(draws: list[Record], route: str, target: str) -> Record:
    require(len(draws) == R, "screen draw count")
    result = _pairs(draws, target, "guarded", components(route)[target])
    minimum = R if (route, target) == (PRIMARY, "ey0") else MIN_PAIRS
    result["pass"] = (
        result["numeric"]["n"] >= minimum
        and result["changed"] >= MIN_CHANGED
        and result["numeric"]["mean"] > 0
    )
    return result


def _aggregate(rows: list[Record]) -> Record:
    """Average per-draw diagnostics. RMS is rooted after averaging second moments."""
    result: Record = {}
    for key in sorted(set().union(*(row.keys() for row in rows))):
        xs = [row[key] for row in rows if row.get(key) is not None]
        if not xs:
            result[key] = {"n": 0}
        elif isinstance(xs[0], dict):
            result[key] = _aggregate(xs)
        elif all(finite(x) or type(x) is bool for x in xs):
            value = math.sqrt(fmean(x * x for x in xs)) if key.startswith("rms_") else fmean(xs)
            result[key] = {"n": len(xs), "value": value, "min": min(xs), "max": max(xs)}
        elif isinstance(xs[0], str):
            result[key] = dict(Counter(xs))
    return result


def summarize(routes: dict[str, list[Record]]) -> Record:
    require(set(routes) == set(OWNERS), "incomplete routes")
    summary: Record = {}
    decisions: Record = {}
    for route, draws in routes.items():
        require(len(draws) == R, "incomplete draws")
        targets: Record = {}
        for target, names in components(route).items():
            paired = {
                v: _pairs(draws, target, v, names) for v in draws[0] if v not in ("20", "guarded")
            }
            guarded = screen(draws, route, target)
            if target in OWNERS[route]:
                decisions[f"{route}/{target}"] = guarded["pass"]
            else:
                del guarded["pass"]
            paired["guarded"] = guarded
            targets[target] = {
                "all_version_numeric": sum(
                    all(f["targets"][target]["refusal"] is None for f in draw.values())
                    for draw in draws
                ),
                "baseline_minus": paired,
            }
        summary[route] = {
            "targets": targets,
            "branches": dict(
                Counter(f"{d['guarded']['branch']}/{d['guarded']['reason']}" for d in draws)
            ),
            "no_changed_partition": sum(not d["guarded"]["changed"] for d in draws),
            "versions": {v: _aggregate([d[v] for d in draws]) for v in draws[0]},
        }
    test = mechanism(routes[PRIMARY])
    audit = selection(routes[PRIMARY])
    passed = test["pass"] and all(decisions.values())
    return {
        "routes": summary,
        "mechanism": test,
        "owners": decisions,
        "selection": audit,
        "verdict": "redesign"
        if not passed
        else "audit_required"
        if audit["audit_required"]
        else "development_only",
    }
