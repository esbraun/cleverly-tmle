"""One event across both vectors, then its intersection with fixed-design renewal."""

from math import prod

import numpy as np
from scipy.stats import binom

from ..x315_safety import forecast_search as fs
from ..x315_safety import qualify_search as qs
from ..x315_safety.forecast_clauses import union
from . import certify_math as cm
from .certify_power import SIZES, STRESS, kl

EXPOSURES = sum(SIZES.values()) + 4


def thresholds(vectors):
    result = {}
    for law, R in SIZES.items():
        result[law] = {}
        for changed in (False, True):

            def find(r, R=R, changed=changed):
                return cm.crossing(
                    cm.MINIMUM,
                    R,
                    lambda m: cm.success(R, m, r, changed, False),
                    lambda p: p >= 0.90 + fs.EPS,
                )

            witnesses = {name: find(sizes[law]) for name, sizes in vectors.items()}
            limits = [w["first"] for w in witnesses.values()]
            result[law]["changed" if changed else "cells"] = {
                "b": None if None in limits else max(limits),
                "crossings": witnesses,
            }
    return result


def renewal(rows, base, t):
    """Use the original calibration and control factors, replacing only 21/22."""
    rows = list(rows)
    probabilities, required = {}, {}
    for index, law in enumerate(SIZES, 7):
        required[law] = {}
        probabilities[law] = {}
        r = rows[index]["exposures"]
        for name, b in base[law].items():
            m = b + (t * (SIZES[law] - b) + 9999) // 10000
            required[law][name] = m
            probabilities[law][name] = cm.success(SIZES[law], m, r, name.endswith("/changed"), True)
        rows[index] = {**rows[index], "model": {fs.REFERENCE: union(*probabilities[law].values())}}
    results = {}
    for p in qs.REQUIRED:
        for key in qs.AMENDED:
            floor = qs.minimum(rows, (key,))
            c, w = qs.products(rows, (key,), p)
            results[f"{p}/{key}"] = {
                "minimum_reading": floor,
                "calibration": c,
                "whole": w,
                "clears": qs.clears(floor, c, w),
                "slack": min(floor - 0.90, c - 0.95, w - 0.90) - fs.EPS,
            }
    return {
        "t": t,
        "b": required,
        "design": probabilities,
        "products": results,
        "binding": min(results, key=lambda k: results[k]["slack"]),
        "clears": all(v["clears"] for v in results.values()),
    }


def combine(readings):
    laws = {law: union(*(v["success"] for v in table.values())) for law, table in readings.items()}
    joint = prod(laws.values())
    adjusted = max(0, joint - fs.EPS)
    misses = {
        f"{law}/{name}": v["failure"]
        for law, table in readings.items()
        for name, v in table.items()
    }
    return {
        "readings": readings,
        "laws": laws,
        "joint": joint,
        "after_margin": adjusted,
        "clears": joint >= 0.90 + fs.EPS,
        "binding": max(misses, key=misses.get),
        "after_execution": {
            str(p): max(0, adjusted - EXPOSURES * (p + fs.KNOWN)) for p in fs.RATES
        },
    }


def probabilities(pilot, cutoffs):
    readings = {s: {} for s in ("fixed", "predictive", "stress")}
    precision = {}
    for law, R in SIZES.items():
        for table in readings.values():
            table[law] = {}
        for name, k in pilot[law].items():
            changed = name.endswith("/changed")
            for scenario, table in readings.items():
                p = cm.counts(
                    R,
                    round(400 * STRESS[law]) if changed and scenario == "stress" else k,
                    400,
                    scenario == "predictive",
                )
                b = cutoffs[law][name]
                table[law][name] = (
                    cm.failure(p, b, changed, first=cm.MINIMUM)
                    if b is not None
                    else {"b": None, "failure": 1.0, "success": 0.0}
                )
                if changed:
                    m = np.arange(cm.MINIMUM, R + 1)
                    short = p[: cm.MINIMUM].sum()
                    nominal = p[cm.MINIMUM :] @ np.exp(-m * kl(0.00285, 0.002))
                    precision.setdefault(scenario, {})[f"{law}/{name}"] = {
                        "pilot_k": k,
                        "count_miss": short,
                        "interval_miss_bound": short + nominal,
                    }
    return {
        "models": {s: combine(v) for s, v in readings.items()},
        "precision": {
            s: {
                "targets": v,
                **{
                    key: min(1, sum(d[key] for d in v.values()))
                    for key in ("count_miss", "interval_miss_bound")
                },
            }
            for s, v in precision.items()
        },
    }


def stress(vectors):
    result = {}
    for law, p in STRESS.items():
        R = SIZES[law]
        m = round(R * p)
        result[law] = {}
        for name, sizes in vectors.items():
            r = sizes[law]
            result[law][name] = {
                "share": p,
                "mean": r * p,
                "minimum": cm.gate(r),
                "fixed_ceiling": binom.sf(cm.gate(r) - 1, r, p),
                "mixed_ceiling_at_mean_m": cm.counts(r, m, R, True)[cm.gate(r) :].sum(),
            }
    return result


def joint(q, vectors):
    pilot = {
        law: {name: sum(row["cells"]) for name, row in q["pilot"][str(law)].items()}
        for law in SIZES
    }
    cm.check(
        all(
            len(pilot[law]) == size
            and sum(k.endswith("/changed") for k in pilot[law]) == 2
            and all(0 < k <= 400 for k in pilot[law].values())
            for law, size in ((21, 7), (22, 4))
        ),
        "pilot reading inventory",
    )
    thresholds_by_type = thresholds(vectors)
    base = {
        law: {name: thresholds_by_type[law][name.split("/")[-1]]["b"] for name in table}
        for law, table in pilot.items()
    }
    result = {
        "thresholds": thresholds_by_type,
        "holds": probabilities(pilot, base),
        "future_count_stress": stress(vectors),
        "execution_exposures": EXPOSURES,
        "execution_debit": {str(p): EXPOSURES * (p + fs.KNOWN) for p in fs.RATES},
        "numerical_margin": fs.EPS,
        "conditional_clearance": False,
    }
    if any(None in table.values() for table in base.values()):
        result["reason"] = "no simultaneous count cutoff"
        return result
    rows = [q["grid"][str(law)][str(vectors["Vstar"][law])] for law in fs.LAWS]
    result["at_base"] = renewal(rows, base, 0)
    witness = cm.crossing(0, 10000, lambda t: renewal(rows, base, t), lambda d: d["clears"])
    result["renewal"] = witness
    if witness["at"] is None:
        result["reason"] = "no requalification certificate"
        return result
    result["intersection"] = probabilities(pilot, witness["at"]["b"])
    result["conditional_clearance"] = all(
        result[event]["models"][model]["clears"]
        for event in ("holds", "intersection")
        for model in ("fixed", "predictive")
    )
    if not result["conditional_clearance"]:
        result["reason"] = "joint lower bound short or ambiguous"
    return result
