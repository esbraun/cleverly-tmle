"""Aggregate verified paired draws. All rates use their own explicit denominators."""

from collections import Counter

import numpy as np
from scipy.stats import skew

from tests.diagnostics.x315_block_noise.records import Record, finite, require
from tests.studies import sparse_arm_support as sparse

from .controls import paired, width_ratio
from .records import CALIBRATION, CHANGED
from .seeds import DRAWS, TARGETS, words


def describe(values):
    xs = [x for x in values if finite(x)]
    if not xs:
        return None
    return {
        "n": len(xs),
        "mean": float(np.mean(xs)),
        "min_p05_median_p95_max": np.quantile(xs, [0, 0.05, 0.5, 0.95, 1]).tolist(),
    }


def version(rows: list[Record], floor: int, planned: int) -> Record:
    support = [r for r in rows if r["supported"]]
    n = len(support)
    k = sum(r["cover"] for r in support)
    mask = [r for r in rows if r["safety_mask"]]
    counts = [r["label_count"] for r in mask]
    return {
        "successful": len(rows),
        "support": n,
        "covers": k,
        "share_planned": n / planned,
        "share_successful": n / len(rows),
        "coverage": k / n if n else None,
        "coverage_ci": sparse.cp(k, n) if n else None,
        "status": dict(Counter(r["status"] for r in rows)),
        "floor": floor,
        "below": sum(x < floor for x in counts),
        "above_or_equal": sum(x >= floor for x in counts),
        "boundary": sum(floor <= x < 2 * floor for x in counts),
        "near": sum(floor <= x < 4 * floor / 3 for x in counts),
        "safety": {
            "fits": len(mask),
            "excluded": len(rows) - len(mask),
            "mismatches": sum(r["safety_mismatch"] for r in rows),
            "outranked_below_floor": sum(r["outranks"] and r["label_count"] < floor for r in mask),
            "concentrated": sum(r["concentrated"] for r in mask),
            "concentrated_above": sum(
                r["concentrated"] and r["label_count"] >= floor for r in mask
            ),
        },
        "label_exact": {
            "fits": sum(r.get("label_mask", False) for r in rows),
            "excluded": sum(not r.get("label_mask") for r in rows),
            "mismatches": sum(r.get("label_mismatch", False) for r in rows),
        },
        **{
            field: describe(r[field] for r in rows)
            for field in (
                "label_count",
                "factor_count",
                "carrier_count",
                "shift",
                "width",
                "h",
                "se",
                "parity",
            )
        },
    }


def comparison(base: list[Record], other: list[Record], selected: list[bool], floor: int) -> Record:
    pairs = list(zip(base, other, strict=True))
    supported = [(a, b) for a, b in pairs if a["supported"] and b["supported"]]
    # Form the target-specific selection without inspecting widths, SEs or covers.
    activated = [
        (a, b)
        for (a, b), use in zip(pairs, selected, strict=True)
        if use and a["supported"] and b["supported"] and floor <= a["label_count"] < 2 * floor
    ]
    moved = [(a, b) for a, b in activated if b["membership_changed"]]
    changed = [(a, b) for a, b in moved if b["weight_changed"]]
    groups = {
        "supported": supported,
        "changed": changed,
        "changed_near": [(a, b) for a, b in changed if a["label_count"] < 4 * floor / 3],
        "finite": [(a, b) for a, b in pairs if a["cover"] is not None and b["cover"] is not None],
    }
    return {
        **{
            field: dict(Counter(f"{a[field]} -> {b[field]}" for a, b in pairs))
            for field in ("status", "refusal", "sparse")
        },
        "support_transitions": dict(
            Counter(f"{a['supported']} -> {b['supported']}" for a, b in pairs)
        ),
        "common_support_boundary": sum(floor <= a["label_count"] < 2 * floor for a, b in supported),
        "activated_boundary": len(activated),
        "membership_boundary": len(moved),
        "weight_boundary": sum(b["weight_changed"] for a, b in activated),
        "changed_share": len(changed) / len(base),
        "delta": {
            field: describe(b[field] - a[field] for a, b in groups["finite"])
            for field in ("lower", "upper", "width", "se")
        },
        **{
            key: paired([(a["cover"], b["cover"]) for a, b in group])
            for key, group in groups.items()
        },
    }


def ratio(supported: list[Record], rng: np.random.Generator) -> Record:
    """S se_ratio, retaining each bootstrap value for predictive sensitivity."""
    n = len(supported)
    if n < 3:
        return {"ratio": None, "bootstrap": [], "invalid": None}
    psi = np.array([r["center"] for r in supported])
    hw = np.array([r["h"] for r in supported])
    m = rng.multinomial(n, np.full(n, 1.0 / n), size=sparse.B).astype(np.float32)
    s1, s2, h = m @ psi, m @ (psi * psi), m @ hw
    with np.errstate(invalid="ignore", divide="ignore"):
        rb = (h / n) / np.sqrt((s2 - s1 * s1 / n) / (n - 1))
        point = float(hw.mean() / psi.std(ddof=1))
    valid = np.isfinite(rb)
    rb[~valid] = np.nan
    a = (1 - sparse.CONFIDENCE) / 2
    return {
        "ratio": point if finite(point) else None,
        "bootstrap": [float(x) if np.isfinite(x) else None for x in rb],
        "invalid": int((~valid).sum()),
        "ratio_ci": np.nanquantile(rb, [a, 1 - a]).tolist() if valid.any() else None,
    }


def control(
    base: list[Record], other: list[Record], derived: bool, rng: np.random.Generator | None
) -> Record:
    pairs = []
    supported = []
    joint = []
    for g, c in zip(base, other, strict=True):
        if not finite(g["h"]) or not finite(c["h"]):
            continue
        a = g["h"] * (c["width"] / g["width"]) if derived else c["h"]
        pair = [a, g["h"]]
        pairs.append(pair)
        if g["supported"]:
            supported.append(pair)
            if c["supported"]:
                joint.append(pair)
    t = width_ratio(pairs)
    require(any(abs(a - b) > 1e-10 + 1e-9 * abs(b) for a, b in pairs), "no-op calibration control")
    result = {
        "pairs": pairs,
        "width_ratio": t,
        "paired": len(pairs),
        "missing": len(base) - len(pairs),
        "supported": len(supported),
        "joint": len(joint),
        "supported_ratio": width_ratio(supported) if supported else None,
        "joint_ratio": width_ratio(joint) if joint else None,
    }
    if rng is not None:
        a, b = np.asarray(pairs).T
        influence = (a - t * b) / b.mean()
        require(len(pairs) > 2 and np.ptp(influence) > 0, "degenerate calibration control")
        m = rng.multinomial(len(a), np.full(len(a), 1 / len(a)), size=sparse.B)
        boot = (m @ a) / (m @ b)
        result.update(
            {
                "bootstrap": describe(boot.tolist()),
                "bootstrap_sd": float(boot.std(ddof=1)),
                "influence_sd": float(influence.std(ddof=1)),
                "skew": float(skew(influence)),
                "influence": describe(influence.tolist()),
                "leave_one_out": describe(((a.sum() - a) / (b.sum() - b)).tolist()),
            }
        )
    return result


def summarize(phase: int, law: int, draws: list[Record]) -> tuple[Record, Record]:
    planned = DRAWS[phase]
    require(len(draws) == planned, "draw count")
    floor = 20 if law <= 15 else 160
    guards = [d["guarded"] for d in draws]
    by_version = {name: [d[name] for d in draws if name in d] for name in sorted(draws[0])}
    resources = {}
    for name, fits in by_version.items():
        resources[name] = {
            "count": len(fits),
            "cpu_seconds": sum(f["seconds"] for f in fits),
            "bytes": sum(f["bytes"] for f in fits),
            "wall_seconds": sum(f["wall_seconds"] for f in fits),
            "nuisance": {
                k: describe(f["nuisance"][k] for f in fits)
                for k in (
                    "weight_min",
                    "weight_max",
                    "weight_ess",
                    "g_rmse",
                    "bounded_rmse",
                    "q_rmse",
                    "g_min",
                    "truncated_rows",
                    "empty_cells",
                )
            },
        }
    prefix = {"20": 20} if law <= 15 else {}
    if law == 11:
        prefix["M1"] = 2000
    if law == 15:
        prefix["uncal"] = 6000
    seconds = sum(r["cpu_seconds"] for v, r in resources.items() if v not in prefix) / planned
    prefix_seconds = sum(
        n * resources[v]["cpu_seconds"] / resources[v]["count"] for v, n in prefix.items()
    )
    selected = [fit["branch"] == "160" for fit in guards]
    forecast: Record = {
        "seconds": seconds,
        "prefix_seconds": prefix_seconds,
        "stops": 0,
        "prefix_stops": 0,
        "eligibility": sum(g["eligible"] for g in guards),
        "activation": sum(selected),
        "targets": {},
        "support_counts": {},
    }
    report: Record = {
        "planned": planned,
        "errors": 0,
        "error_share_over_005": False,
        "resources": resources,
        "guard_reasons": dict(Counter(str(g["guard"].get("reason")) for g in guards)),
        "separated_low": sum(g["guard"].get("separated_low", False) for g in guards),
        "activation": sum(selected),
        "eligibility": forecast["eligibility"],
        "targets": {},
    }
    for j, name in enumerate(TARGETS[law]):
        rows = {
            v: [f["targets"][name] for f in fits]
            for v, fits in by_version.items()
            if name in fits[0]["targets"]
        }
        g = rows["guarded"]
        base = [d.get("20", d["guarded"])["targets"][name] for d in draws]
        out: Record = {
            "versions": {v: version(sample, floor, len(sample)) for v, sample in rows.items()},
            "baseline_refits": len(rows["20"]),
            "baseline_identity": planned - len(rows["20"]),
            "20_vs_guarded": comparison(base, g, selected, floor),
        }
        forecast["support_counts"][name] = sum(r["supported"] for r in g)
        if "160" in rows:
            out["20_vs_160"] = comparison(base, rows["160"], [True] * planned, floor)
            tab = out["20_vs_guarded"]
            inputs = {"cells": tab["supported"]["cells"]}
            if name in CHANGED[law]:
                inputs["changed"] = tab["changed"]["cells"]
            forecast["targets"][name] = inputs
        if law <= 15:
            supported = [r for r in g if r["supported"]]
            rng = np.random.default_rng(words(phase, law, j, 3)) if phase == 3 else None
            if rng is not None:
                out["ratio"] = ratio(supported, rng)
            if name in CALIBRATION:
                arg = {"support": len(supported), "covers": sum(r["cover"] for r in supported)}
                if law in (11, 15):
                    key = "M1" if law == 11 else "uncal"
                    out["control"] = control(g, rows[key], law == 15, rng)
                    arg["pairs"] = out["control"]["pairs"]
                if rng is not None:
                    arg.update({k: out["ratio"][k] for k in ("ratio", "bootstrap")})
                    forecast["targets"][name] = arg
        report["targets"][name] = out
    return report, forecast


def blockers(laws: Record) -> list[str]:
    """Empty required sets and unusable forecast data stop sizing. No pilot coverage gate."""
    stops = []
    for key, law in laws.items():
        for name, row in law["targets"].items():
            if "cells" in row:
                for field in row:
                    if not sum(row[field]):
                        stops.append(f"{key}/{name}/empty {field}")
            elif (
                not finite(row["ratio"])
                or row["ratio"] <= 0
                or len(row["bootstrap"]) != sparse.B
                or any(not finite(x) or x <= 0 for x in row["bootstrap"])
            ):
                stops.append(f"{key}/{name}/invalid ratio or resample")
    return stops


def stopped_readings(law: int, draws: list[Record]) -> Record:
    """Keep transition directions and S success denominators even on an invalid run."""
    report = {}
    for target in TARGETS[law]:

        def reading(draw, version, name=target):
            fit = draw.get(version, {})
            return fit.get("targets", {}).get(name, {})

        out = {}
        samples = {"guarded": [d.get("guarded") for d in draws]}
        baseline = [
            d.get("20") if law >= 16 or i < 20 or "20" in d else d.get("guarded")
            for i, d in enumerate(draws)
        ]
        samples["20"] = baseline[:20] if law <= 15 else baseline
        if law <= 15:
            samples["20_discrepancy"] = [d["20"] for d in draws[20:] if "20" in d]
            samples["20_full_baseline"] = baseline
        if law >= 21:
            samples["160"] = [d.get("160") for d in draws]
        if law in (11, 15) and target in CALIBRATION:
            control = "M1" if law == 11 else "uncal"
            samples[control] = [d.get(control) for d in draws]
        for v, sample in samples.items():
            planned = len(sample)
            fits = [fit for fit in sample if fit is not None]
            ok = [
                f["targets"][target]
                for f in fits
                if not f["errors"] and target in f.get("targets", {})
            ]
            supported = [r for r in ok if r["supported"]]
            out[v] = {
                "planned": planned if v != "20_discrepancy" else None,
                "attempted": len(fits),
                "successful": len(ok),
                "supported": len(supported),
                "share_planned": len(supported) / planned if v != "20_discrepancy" else None,
                "share_successful": len(supported) / len(ok) if ok else None,
                "covers": sum(r["cover"] for r in supported),
                "error_share_over_005": (planned - len(ok)) / planned > 0.005 if planned else None,
            }
        for v in ("guarded", "160") if law >= 21 else ("guarded",):
            table = {}
            for field in ("status", "refusal", "supported"):
                counts = Counter()
                for i, d in enumerate(draws):
                    base = "guarded" if law <= 15 and i >= 20 and "20" not in d else "20"
                    left = reading(d, base).get(field, "unavailable")
                    right = reading(d, v).get(field, "unavailable")
                    counts[f"{left} -> {right}"] += 1
                table[field] = dict(counts)
            out["20_vs_" + v] = table
        report[target] = out
    return report
