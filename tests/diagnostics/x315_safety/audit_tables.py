"""Reconstruct pilot tables. No bootstrapping or simulation in this reader."""

import math
from collections import Counter

import numpy as np
from scipy.stats import skew

from tests.diagnostics.x315_block_noise.records import finite, parity, require
from tests.diagnostics.x315_block_noise.run import digest

from .aggregate import comparison, describe, version
from .audit_fits import observe
from .controls import width_ratio
from .records import CALIBRATION, CHANGED, _critical, canonical
from .seeds import TARGETS


def half_width(row):
    h = (row["upper"] - row["lower"]) / (2 * _critical(row["df"]))
    require(finite(h) and h > 0, "finite pair")
    parity(h, row["h"], "stored h")
    return h


def control_pair(g, c, derived):
    parity(c["center"], g["center"], "paired center")
    a, b = half_width(c), half_width(g)
    if derived:
        shift = g["shift"]
        require(abs(shift - 1) > 1e-10 + 1e-9, "no-op shift")
        factor = math.sqrt(shift)
        for field in (
            "df",
            "shift",
            "uncalibrated_variance",
            "correction",
            "status",
            "supported",
            "sparse",
        ):
            parity(c[field], g[field], field)
        parity(c["se"], g["se"] / factor, "derived SE")
        mid = (g["lower"] + g["upper"]) / 2
        for field in ("lower", "upper"):
            parity(c[field], mid + (g[field] - mid) / factor, "derived endpoint")
        parity(a, b / factor, "derived h")
        a = b * ((c["upper"] - c["lower"]) / (g["upper"] - g["lower"]))
    else:
        require(c["shift"] is None and c["uncalibrated_variance"] is None, "M1 bypass")
    return [a, b]


def bootstrap_control(saved):
    summary, sd = saved["bootstrap"], saved["bootstrap_sd"]
    q = summary["min_p05_median_p95_max"]
    require(
        summary["n"] == 2000
        and len(q) == 5
        and sorted(q) == q
        and all(finite(x) and x > 0 for x in q)
        and q[0] < summary["mean"] < q[-1]
        and finite(sd)
        and 0 < sd <= (q[-1] - q[0]) * math.sqrt(2000 / 1999) / 2,
        "stored bootstrap summary",
    )
    return {"bootstrap": summary, "bootstrap_sd": sd}


def control(law, g, c, saved, inputs, meta):
    pairs, supported, joint = [], [], []
    keys = {}
    for i, (base, other) in enumerate(zip(g, c, strict=True)):
        pair = control_pair(base, other, law == 15)
        pairs.append(pair)
        if base["supported"]:
            supported.append(pair)
            if other["supported"]:
                joint.append(pair)
        key = f"draw-{law}-{i + 1:03}.json"
        observe(keys, "shift", base["shift"], key)
        for name, value in zip(("control_h", "shipped_h"), pair, strict=True):
            observe(keys, name, value, key)
    require(
        len(pairs) == 400 and any(abs(x - y) > 1e-10 + 1e-9 * abs(y) for x, y in pairs),
        "control completeness/no-op",
    )
    parity(pairs, inputs["pairs"], "forecast pairs")
    t = width_ratio(pairs)
    a, b = np.array(pairs).T
    influence = (a - t * b) / b.mean()
    deletion = (a.sum() - a) / (b.sum() - b)
    d = float(influence.std(ddof=1))
    require(d > 0 and t <= 0.95, "absent control signal")
    for i, (x, y) in enumerate(zip(influence, deletion, strict=True)):
        key = f"draw-{law}-{i + 1:03}.json"
        observe(keys, "influence", float(x), key)
        observe(keys, "leave_one_out", float(y), key)
    stored = bootstrap_control(saved)
    rebuilt = {
        "pairs": pairs,
        "paired": len(pairs),
        "missing": len(g) - len(pairs),
        "supported": len(supported),
        "joint": len(joint),
        "width_ratio": t,
        "supported_ratio": width_ratio(supported) if supported else None,
        "joint_ratio": width_ratio(joint) if joint else None,
        "skew": float(skew(influence)),
        "influence_sd": d,
        "influence": describe(influence.tolist()),
        "leave_one_out": describe(deletion.tolist()),
        **stored,
    }
    parity(rebuilt, saved, "control")
    for field, value in (("n", len(pairs)), ("d", d), ("t", t)):
        parity(value, meta[field], "control forecast")
    rebuilt.pop("pairs")
    return {
        **rebuilt,
        **keys,
        "influence_se": d / math.sqrt(len(pairs)),
        "bootstrap_to_influence_se": stored["bootstrap_sd"] * math.sqrt(len(pairs)) / d,
        "bootstrap_source": "pinned summary only",
    }


def calibration(rows, saved, inputs, meta):
    supported = [row for row in rows if row["supported"]]
    n = len(supported)
    covers = sum(row["cover"] for row in supported)
    point = float(
        np.mean([half_width(r) for r in supported])
        / np.std([r["center"] for r in supported], ddof=1)
    )
    parity(point, saved["ratio"], "ratio")
    values = saved["bootstrap"]
    require(
        len(values) == 2000 and saved["invalid"] == 0 and all(finite(x) and x > 0 for x in values),
        "calibration bootstrap",
    )
    q = np.quantile(values, [0.005, 0.995]).tolist()
    parity(q, saved["ratio_ci"], "calibration quantiles")
    c = float(np.std(values, ddof=1) * math.sqrt(n))
    require(c > 0, "degenerate dispersion")
    result = {
        "center": point,
        "covers": covers,
        "n": n,
        "c": c,
        "log_c": float(np.std(np.log(values), ddof=1) * math.sqrt(n)),
        "empirical_tail": (point - q[0]) * math.sqrt(n) / c,
    }
    if inputs is not None:
        require(digest(values) == digest(inputs["bootstrap"]), "bootstrap link")
        for field, value in (("support", n), ("covers", covers), ("ratio", point)):
            parity(value, inputs[field], field)
        for field, value in result.items():
            parity(value, meta[field], field)
    return {
        **result,
        "quantiles": q,
        "bootstrap": describe(values),
        "bootstrap_sha256": digest(values),
    }


def reconcile(law, draws, summary, projection):
    label = str(law)
    saved = summary["laws"][label]
    inputs = summary["forecast_inputs"][label]
    guards = [d["guarded"] for d in draws]
    selected = [g["branch"] == "160" for g in guards]
    require(
        saved["errors"] == 0
        and not saved["error_share_over_005"]
        and saved["planned"] == len(draws) == 400,
        "pilot denominator",
    )
    require(
        sum(selected) == saved["activation"] == inputs["activation"]
        and sum(g["eligible"] for g in guards) == saved["eligibility"] == inputs["eligibility"]
        and sum(g["guard"].get("separated_low", False) for g in guards) == saved["separated_low"]
        and dict(Counter(str(g["guard"]["reason"]) for g in guards)) == saved["guard_reasons"],
        "guard totals",
    )
    floor = 20 if law <= 15 else 160
    report = {}
    for name in TARGETS[law]:
        target = saved["targets"][name]
        rows = {
            v: [d[v]["targets"][name] for d in draws if v in d]
            for v, fit in draws[0].items()
            if name in fit["targets"]
        }
        g = rows["guarded"]
        baseline = [d.get("20", d["guarded"])["targets"][name] for d in draws]
        table = canonical(
            {
                "versions": {v: version(sample, floor, len(sample)) for v, sample in rows.items()},
                "baseline_refits": len(rows["20"]),
                "baseline_identity": len(g) - len(rows["20"]),
                "20_vs_guarded": comparison(baseline, g, selected, floor),
            }
        )
        require(
            inputs["support_counts"][name] == table["versions"]["guarded"]["support"],
            "support count",
        )
        if "160" in rows:
            table["20_vs_160"] = canonical(
                comparison(baseline, rows["160"], [True] * len(g), floor)
            )
            for group in ("supported", "changed") if name in CHANGED[law] else ("supported",):
                field = "cells" if group == "supported" else group
                parity(
                    table["20_vs_guarded"][group]["cells"],
                    inputs["targets"][name][field],
                    "paired cells",
                )
        parity(
            table,
            {k: v for k, v in target.items() if k not in ("control", "ratio")},
            "published support tables",
        )
        if law <= 15:
            data = inputs["targets"].get(name)
            meta = projection["pilot"][label].get(name)
            require(
                name not in CALIBRATION or (data is not None and meta is not None),
                "calibration inputs",
            )
            table["ratio"] = calibration(g, target["ratio"], data, meta)
            if law in (11, 15) and name in CALIBRATION:
                table["control"] = control(
                    law,
                    g,
                    rows["M1" if law == 11 else "uncal"],
                    target["control"],
                    data,
                    meta["control"],
                )
        report[name] = table
    return report
