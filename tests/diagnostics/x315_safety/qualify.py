"""Read-only X315 sizing amendment. The archived forecast remains the rev 2 record.

The output grid adds envelope columns to fallback readings, floors and models.
vector_report reconstructs arbitrary fixed vectors from this grid, including
after JSON roundtrip. Neither diagnostics nor later counts can invoke a search.
"""

from copy import deepcopy

import numpy as np

from tests.diagnostics.x315_block_noise.run import digest

from . import forecast as f
from . import forecast_clauses as fc
from . import forecast_search as fs
from . import qualify_search as qs
from .records import canonical

PILOT = "063ca47ffe0ab1a74c5bc7c6dbb12da6bdd5954734bd14a6c2271c600fdf4bd2"
FORECAST = "e1853a93afee43d33aa582e997baa42b914b867f43aff176585422fc05768804"
V0 = (2400, 3200, 2400, 2400, 6000, 2000, 2000, 4000, 6400)
EXTRA = ("envelope", "envelope_finite", "envelope_finite_upper")


def _augment(options, targets):
    N = np.arange(max(options) + 1).clip(1)
    controls = []
    for name, data in targets.items():
        n = data["n"]
        data["c_star"] = max(0.90, 1.10 * data["c"])
        if "control" in data:
            controls.append(data["control"]["predictive"])
        args = n, N, 0.08, data["c_star"], False
        curves = dict(zip(EXTRA, (fc.ratio(*args), *fc.ratio(*args, finite=True)), strict=True))
        for size, row in options.items():
            target = row["readings"][name]["fallback"]
            probs = fc.integrate(size, n, size - size // 20, curves)
            if abs(probs.pop("count") - target["count"]) > 1e-12:
                raise ValueError("support prediction changed")
            target.update(probs)
            for key, value in probs.items():
                target["joint"][key] = max(0.0, value + target["cover"] - target["count"])
    for row in options.values():
        for key in EXTRA:
            values = [v["fallback"]["joint"][key] for v in row["readings"].values()]
            row["floor"][key] = min(values)
            row["model"][key] = fc.union(*values, *controls)


def _bindings(row, targets, p, calibration):
    misses = {"execution": row["known"] + p * row["exposures"]}
    for name, reading in row["readings"].items():
        if calibration:
            for key in qs.AMENDED:
                misses[name + "/" + key] = 1 - reading["fallback"]["joint"][key]
            if "control" in targets[name]:
                misses[name + "/control"] = 1 - targets[name]["control"]["predictive"]
        else:
            misses[name] = 1 - f._pair_design(reading, fs.REFERENCE)
    return max(misses.items(), key=lambda x: x[1])


def _tables(projection):
    grid = {}
    meta = {}
    for law in fs.LAWS:
        targets = meta[law] = deepcopy(projection["pilot"][str(law)])
        options = grid[law] = {
            int(r): deepcopy(row) for r, row in projection["grid"][str(law)].items()
        }
        if set(options) != set(f.sizes(law)):
            raise ValueError("unexpected grid")
        if law in fs.CAL:
            _augment(options, targets)
        for r, row in options.items():
            if row["exposures"] != sum(fs.exposure(law, r)):
                raise ValueError("unexpected exposure")
            row["largest_amended_miss"] = {
                str(p): _bindings(row, targets, p, law in fs.CAL) for p in qs.REQUIRED
            }
    return grid, meta


def _rate(rows, p):
    results = {}
    for key in (*fs.CHECKS, *EXTRA):
        c, w = qs.products(rows, (key,), p)
        floor = qs.minimum(rows, (key,))
        results[key] = {
            "minimum_reading": floor,
            "calibration": c,
            "whole": w,
            "clears": qs.clears(floor, c, w),
        }
    return {
        "calculations": results,
        "original": qs.products(rows, qs.ORIGINAL, p),
        "amended": qs.products(rows, qs.AMENDED, p),
        "binding_calculation": min(qs.AMENDED, key=lambda k: results[k]["calibration"]),
        "clears": all(results[k]["clears"] for k in qs.AMENDED),
        "independent_no_stop": (1 - p) ** sum(row["exposures"] for row in rows),
    }


def _lookup(table, key):
    return table[key] if key in table else table[str(key)]


def vector_report(grid, sizes):
    """Pure fixed-vector evaluation. No optimizer, even on a failed design."""
    rows = [_lookup(_lookup(grid, l), r) for l, r in zip(fs.LAWS, sizes, strict=True)]
    rates = {str(p): _rate(rows, p) for p in fs.RATES}
    adverse = {
        str(p): {s: qs.products(rows, qs.AMENDED, p, s)[1] for s in rows[-1]["model"]}
        for p in qs.REQUIRED
    }
    return {
        "rev2": fs.vector_report(grid, sizes),
        "sizes": sizes,
        "draws": sum(sizes),
        "calibration_exposures": sum(row["exposures"] for row in rows[:5]),
        "total_exposures": sum(row["exposures"] for row in rows),
        "rates": rates,
        "p_max": {
            "original": qs.p_max(rows, qs.ORIGINAL),
            "amended": qs.p_max(rows, qs.AMENDED),
        },
        "adverse_whole": adverse,
        "passes_design": all(rates[str(p)]["clears"] for p in qs.REQUIRED),
    }


def _selected(grid, meta, sizes):
    result = vector_report(grid, sizes)
    result["preceding"] = [
        vector_report(grid, (*sizes[:i], size - 400, *sizes[i + 1 :]))
        for i, (law, size) in enumerate(zip(fs.LAWS, sizes, strict=True))
        if size - 400 in grid[law]
    ]
    result["independent_extension_required"] = f._selected(grid, meta, sizes)[
        "independent_extension_required"
    ]
    result["departure_flags"] = f._flags(meta)
    result["sensitivity_shortfalls"] = {
        str(p): [k for k, v in result["rates"][str(p)]["calculations"].items() if not v["clears"]]
        for p in qs.REQUIRED
    }
    result["adverse_shortfalls"] = {
        p: [k for k, value in scenarios.items() if value < 0.90 + fs.EPS]
        for p, scenarios in result["adverse_whole"].items()
    }
    result["predictive_shortfalls"] = [
        [law, name, value]
        for law, size in zip(fs.LAWS, sizes, strict=True)
        for name, reading in grid[law][size]["readings"].items()
        if (
            value := reading["observed"]["joint"]["ratio"] if law in fs.CAL else reading["observed"]
        )
        < 0.90 + fs.EPS
    ]
    return result


def calculate(summary: dict, projection: dict) -> dict:
    """Only the two pre-extension payloads can determine a new vector."""
    if (
        digest(summary) != PILOT
        or digest({"pilot_sha256": PILOT, "projection": projection}) != FORECAST
    ):
        raise ValueError("qualification requires the pinned pilot and forecast")
    if projection["mode"] != "fallback" or tuple(projection["search"]["winner"][2]) != V0:
        raise ValueError("unexpected original sizing decision")
    grid, meta = _tables(projection)
    decision = qs.search(grid)
    original = _selected(grid, meta, V0)
    frozen = decision["frozen_vector"]
    selected = _selected(grid, meta, frozen) if frozen else None
    if selected and (
        not selected["passes_design"] or any(v["passes_design"] for v in selected["preceding"])
    ):
        raise ArithmeticError("search disagrees with fixed-vector verification")
    report = canonical(
        {
            **decision,
            "acceptance_authorized": False,
            "extension_authorized": False,
            "pilot_sha256": PILOT,
            "forecast_sha256": FORECAST,
            "assumptions": {
                **projection["assumptions"],
                "required_rates": qs.REQUIRED,
                "required_calculations": qs.AMENDED,
                "optimistic_calculations": qs.UPPER,
                "floors": {"reading": 0.90, "calibration": 0.95, "whole": 0.90},
                "winner_columns": ["seconds", "draws", "sizes", "calibration", "whole"],
            },
            "mode": projection["mode"],
            "calibration_screen": projection["calibration_screen"],
            "original_review_flags": projection["review_flags"],
            "review_required": projection["review_required"],
            "pilot": meta,
            "grid": grid,
            "original": original,
            "selected": selected,
        }
    )
    return {**report, "comparison_sha256": digest(report)}
