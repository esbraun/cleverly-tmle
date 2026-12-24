"""Sizing only, X315 rev 2. Consume the verified pilot aggregate on GCP.

Read grid[law][size] for each size, including unselected and failed rungs.
'model' precedes execution charges. 'observed' is the unrestricted forecast
without stops, 'with_stops' includes them. Paired columns are in order
both, 20 only, Guarded only, neither. Joint bounds debit each random
count once. Reconstruct any Cartesian vector with forecast_search.vector_report.
"""

from math import isfinite

import numpy as np

from . import forecast_clauses as fc
from . import forecast_math as fm
from . import forecast_search as fs

A3 = ("ey[0.0]", "ey[1.0]", "ey[2.0]", "ate[1.0 vs 0.0]", "ate[2.0 vs 0.0]")
CHANGED = (A3[2], A3[4], "att", "atc")


def sizes(law):
    if law in fs.CAL:
        return range(6000 if law == 15 else 2000, (12000 if law == 14 else 6000) + 1, 400)
    return (2000,) if law < 21 else range(3600, 16001, 400)


def _check(laws):
    if set(laws) != set(fs.LAWS):
        raise ValueError("missing or extra laws")
    for law, source in laws.items():
        if source["stops"] != 0 or source["prefix_stops"] != 0:
            raise ValueError(f"execution stop on {law}")
        if (
            not isfinite(source["seconds"])
            or not isfinite(source["prefix_seconds"])
            or source["seconds"] <= 0
            or source["prefix_seconds"] < 0
        ):
            raise ValueError("fit time")
        names = ("ey1", "ate") if law in fs.CAL else {21: A3, 22: ("att", "atc")}.get(law, ())
        if set(source["targets"]) != set(names):
            raise ValueError(f"incorrect target set on {law}")
        if law >= 16 and not 0 <= source["activation"] <= source["eligibility"] <= 400:
            raise ValueError("guard counts")
        if law >= 21:
            for name, target in source["targets"].items():
                if name in CHANGED and (
                    sum(target["changed"]) > source["activation"]
                    or any(a > b for a, b in zip(target["changed"], target["cells"], strict=True))
                ):
                    raise ValueError("changed is not a subset")


def _prediction(n, k):
    if not isinstance(k, int) or not 0 <= k <= 400:
        raise ValueError("pilot count")
    pmf = fm.mass(n, k + 0.5, 400 - k + 0.5)
    return {
        "k": k,
        "mean": n * (k + 0.5) / 401,
        "central99": np.searchsorted(np.cumsum(pmf), [0.005, 0.995]).tolist(),
    }


def _tables(laws):
    j = fm.cutoffs(16000)
    alternatives = fc.alternatives(j)
    grid = {}
    meta = {}
    for law in fs.LAWS:
        source = laws[law]
        counts = {}
        if law >= 16:
            counts = {k: source[k] for k in ("activation", "eligibility")}
        counts.update(source.get("support_counts", {}))
        meta[law] = {}
        grid[law] = {}
        for name, target in source["targets"].items():
            if law < 16:
                prefix = {11: 2000, 15: 6000}.get(law)
                info, values = fc.calibration(target, sizes(law), j[: max(sizes(law)) + 1], prefix)
                counts[name] = info["n"]
                if prefix:
                    info["control"]["prediction"] = _prediction(prefix, info["control"]["n"])
                meta[law][name] = info
                for r, reading in values.items():
                    grid[law].setdefault(r, {})[name] = reading
            else:
                for kind in ("cells", "changed") if name in CHANGED else ("cells",):
                    label = f"{name}/{kind}"
                    info, values = fc.comparison(
                        target[kind], sizes(law), j, kind == "changed", alternatives
                    )
                    counts[label] = sum(info["cells"])
                    meta[law][label] = info
                    for r, reading in values.items():
                        grid[law].setdefault(r, {})[label] = reading
        for r in sizes(law):
            grid[law][r] = {
                "readings": grid[law].get(r, {}),
                "predicted_counts": {key: _prediction(r, k) for key, k in counts.items()},
                "seconds": r * source["seconds"] + source["prefix_seconds"],
                **fs.charge(law, r),
            }
    return grid, meta, tuple(alternatives)


def _pair_design(reading, scenario):
    table = reading["sensitivity"]
    if scenario not in table:  # full support uses equal nominal cover
        scenario = scenario.split("/")[0] + "/0.004/0"
    return table[scenario]["joint"]


def _combine(grid, meta, mode, scenarios):
    for law, options in grid.items():
        controls = [v["control"] for v in meta[law].values() if "control" in v]
        for row in options.values():
            readings = row["readings"].values()
            row["floor"] = {}
            row["model"] = {}
            if law in fs.CAL:
                for key in fs.CHECKS:
                    values = [v[mode]["joint"][key] for v in readings]
                    row["floor"][key] = min(values)
                    row["model"][key] = fc.union(*values, *(v["predictive"] for v in controls))
                for key, ctype in (("observed", "predictive"), ("plugin", "plugin")):
                    row[key] = fc.union(
                        *(v[key]["joint"]["ratio"] for v in readings), *(v[ctype] for v in controls)
                    )
            else:
                for name in scenarios:
                    row["model"][name] = fc.union(*(_pair_design(v, name) for v in readings))
                for key in ("observed", "plugin"):
                    row[key] = fc.union(*(v[key] for v in readings))
            row["with_stops"] = max(0.0, row["observed"] - sum(row["zero_event_miss"]))
            row["design"] = {key: fs.design(row, key) for key in ("ratio", "finite")}
            bindings = {"execution": row["known"] + fs.P * row["exposures"]}
            for target, v in row["readings"].items():
                bindings[target] = 1 - (
                    min(v[mode]["joint"][key] for key in ("ratio", "finite"))
                    if law in fs.CAL
                    else _pair_design(v, fs.REFERENCE)
                )
                if "control" in meta[law][target]:
                    bindings[target + "/control"] = 1 - meta[law][target]["control"]["predictive"]
            row["largest_miss"] = max(bindings.items(), key=lambda item: item[1])


def _flags(meta):
    flags = []
    for law, targets in meta.items():
        for name, data in targets.items():
            for key in ("low_cover_p", "total_p", "direction_p"):
                if key in data and np.min(data[key]) <= 0.05:
                    flags.append([law, name, key])
            for key in ("adverse_imbalance", "excess_discordance"):
                if data.get(key):
                    flags.append([law, name, key])
            if "control" in data and data["control"]["t"] > 0.95:
                flags.append([law, name, "control lacks signal"])
    return flags


def _selected(grid, meta, vector):
    """Record all one-step predecessors without selecting around a trigger."""
    extension = []
    prior = []
    for i, (law, r) in enumerate(zip(fs.LAWS, vector, strict=True)):
        if r - 400 in grid[law]:
            prior.append(fs.vector_report(grid, (*vector[:i], r - 400, *vector[i + 1 :])))
        for name, reading in grid[law][r]["readings"].items():
            value = reading["plugin"]["joint"]["ratio"] if law in fs.CAL else reading["plugin"]
            if value < 0.90 + fs.EPS:
                extension.append([law, name, "reading", value])
            control = meta[law][name].get("control")
            if control and control["plugin"] < 0.90 + fs.EPS:
                extension.append([law, name, "control", control["plugin"]])
    return {
        "comparison": fs.vector_report(grid, vector),
        "preceding": prior,
        "independent_extension_required": extension,
    }


def _precision(grid, flags):
    """Only a clear ordinary failure and clear fixed-center pass permit switching.

    Relax each reading floor for upper screens. An uncertain ordinary result
    or a finite-bootstrap reversal cannot establish pilot imprecision.
    """
    screen = {}
    status = {}
    for mode in ("centered", "fallback"):
        values = screen[mode] = {
            "ratio": fs.family_check(grid, mode, ("ratio",), optimistic=True),
            "finite": fs.family_check(grid, mode, ("ratio", "finite")),
            "finite_upper": fs.family_check(grid, mode, ("ratio", "finite_upper"), optimistic=True),
        }
        if values["finite"] >= 0.95 + fs.EPS:
            status[mode] = "pass"
        elif max(values["ratio"], values["finite_upper"]) < 0.95 - fs.EPS:
            status[mode] = "fail"
        else:
            status[mode] = "unresolved"
            flags.append([mode, "precision screen unresolved"])
            if values["ratio"] >= 0.95 + fs.EPS and values["finite_upper"] < 0.95 - fs.EPS:
                flags.append([mode, "finite bootstrap changes precision screen"])
    if "unresolved" in status.values():
        return screen, "unresolved"
    if status["centered"] == "fail" and status["fallback"] == "pass":
        return screen, "fallback"
    return screen, "observed"


def forecast(laws):
    """Both forecasts and plug-in stress test. Never authorize an acceptance run."""
    _check(laws)
    grid, meta, scenarios = _tables(laws)
    flags = _flags(meta)
    screen, mode = _precision(grid, flags)
    # Preserve diagnostic tables in an unresolved screen, without choosing a vector.
    _combine(grid, meta, "observed" if mode == "unresolved" else mode, scenarios)
    solution = fs.solve(grid, save=True)
    if mode == "unresolved":
        solution["winner"] = None
    winner = solution["winner"]
    checks = {
        key: fs.solve(grid, keys=("ratio", key) if key == "finite_upper" else (key,))["winner"]
        for key in fs.CHECKS
    }
    if (
        mode != "unresolved"
        and checks["finite_upper"] != winner
        and (
            winner is None
            or checks["finite_upper"] is None
            or checks["finite_upper"][2] != winner[2]
        )
    ):
        flags.append(["finite bootstrap changes optimal size within numerical bracket"])
    for key in ("log", "benchmark", "inflated", "tail"):
        if mode != "unresolved" and (checks[key] is None) != (winner is None):
            flags.append([key, "feasibility differs"])
    if mode != "unresolved" and not winner:
        flags.append(["no feasible design"])
    chosen = _selected(grid, meta, winner[2]) if winner else None
    if chosen:
        if chosen["independent_extension_required"]:
            flags.append(["independent precision extension required"])
        for key in ("log", "benchmark", "inflated", "tail"):
            c, w = chosen["comparison"]["calibration_whole"]["design_" + key]
            if c < 0.95 + fs.EPS or w < 0.90 + fs.EPS:
                flags.append([key, "selected vector sensitivity"])
    return {
        "acceptance_authorized": False,
        "review_required": [
            "execution mechanisms and residual rate",
            "control bootstrap, shifts and extremes",
            "pilot departures and sensitivity",
            "resources and separate declaration",
        ],
        "assumptions": {
            "residual": fs.P,
            "analytic_bound_per_exposure": fs.KNOWN,
            "numerical_margin": fs.EPS,
            "order_statistic_interval_gap": float(fc._weights()[-1]),
            "paired_reference": fs.REFERENCE,
            "sensitivity_key": "mean marginal cover / total discordance / signed loss",
            "law_order": fs.LAWS,
            "front_columns": ["seconds", "draws", "sizes", "success_bound"],
        },
        "pilot": meta,
        "grid": grid,
        "calibration_screen": screen,
        "mode": mode,
        "search": solution,
        "calibration_checks": checks,
        "selected": chosen,
        "review_flags": flags,
    }
