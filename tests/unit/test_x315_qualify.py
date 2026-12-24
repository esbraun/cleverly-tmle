"""Analytic and small deterministic controls for pre-extension qualification."""

from itertools import product
from math import exp, log, prod, sqrt

import pytest
from scipy.stats import binom, norm

from tests.diagnostics.x315_safety import forecast_math as fm
from tests.diagnostics.x315_safety import forecast_search as fs
from tests.diagnostics.x315_safety import qualify as q
from tests.diagnostics.x315_safety import qualify_search as qs


def test_amended_analytic_witness():
    c = 0.975 / 1.10
    star = max(0.90, 1.10 * c)
    assert star == pytest.approx(0.975)
    assert fm.mass(6000, 398.5, 2.5)[:5700].sum() < 2.1e-7
    assert binom.sf(9, 2000, 0.001) < 0.00004584
    assert norm.cdf(3.091 - 0.08 * sqrt(5700) / star) < 0.00095547
    assert 0.00004584 + 0.00095547 + q.fc._weights()[-1] < 0.001005
    for p, limit in ((0.08, 0.000095), (0.05, 0.0000042)):
        assert exp(-5700 * (0.065 * log(0.065 / p) + 0.935 * log(0.935 / (1 - p)))) < limit
    for prefix in (2000, 6000):
        assert fm.mass(prefix, 400.5, 0.5)[: prefix // 2].sum() < 1e-10
        assert (0.95 - 0.844) / (0.08 * sqrt(1 / 400 + 2 / prefix)) > 22
    assert fm.mass(16000, 360.5, 40.5)[:3600].sum() < 1e-10
    assert fm.mass(16000, 120.5, 280.5)[:3600].sum() < 0.000296
    assert exp(-3600 * 0.005**2 / (2 * (0.004 + 0.005 / 3))) < 0.00036
    assert 38100 * 1.001e-6 + 10 * (0.001005 + 0.000005 + 2.1e-7) + 4e-9 < 0.04825
    assert 0.04825 + 36000 * 1.001e-6 + 22 * 0.000402 + 4 * (0.000296 + 0.00036) + 7e-10 < 0.096


def row(law, size):
    keys = (*fs.CHECKS, *q.EXTRA) if law in fs.CAL else (fs.REFERENCE, "adverse")
    return {
        "floor": dict.fromkeys(keys, 1.0) if law in fs.CAL else {},
        "model": dict.fromkeys(keys, 1.0),
        "readings": {},
        "seconds": float(size),
        "observed": 0.7,
        "plugin": 0.8,
        "with_stops": 0.0,
        **fs.charge(law, size),
    }


def small():
    return {law: {size: row(law, size)} for law, size in zip(fs.LAWS, q.V0, strict=True)}


def exhaustive(grid, keys, margin):
    eligible = []
    for sizes in product(*grid.values()):
        rows = [options[r] for options, r in zip(grid.values(), sizes, strict=True)]
        if min(v["floor"][k] for v in rows[:5] for k in keys) < 0.90 + margin:
            continue
        passes = True
        for p, key in product((5e-7, 1e-6), keys):
            values = [
                max(
                    0,
                    v["model"].get(key, v["model"].get(fs.REFERENCE)) - (1e-9 + p) * v["exposures"],
                )
                for v in rows
            ]
            passes &= prod(values[:5]) >= 0.95 + margin and prod(values) >= 0.90 + margin
        if passes:
            eligible.append((sum(v["seconds"] for v in rows), sum(sizes), sizes))
    return min(eligible, default=None)


def test_frontier_and_ties_against_enumeration():
    grid = small()
    for law in (11, 13, 21, 22):
        (size,) = grid[law]
        grid[law][size + 400] = row(law, size + 400)
        for key in grid[law][size]["model"]:
            grid[law][size]["model"][key] = 0.98 if law in fs.CAL else 0.96
    result = qs.search(grid)
    for name, keys, margin in (("conservative", qs.AMENDED, 1e-8), ("optimistic", qs.UPPER, -1e-8)):
        assert result[name]["winner"][:3] == exhaustive(grid, keys, margin)
    assert result["frozen_vector"] == (2400, 3200, 2800, 2400, 6000, 2000, 2000, 4000, 6800)
    grid[11][2800]["seconds"] -= 1
    assert qs.search(grid)["frozen_vector"][0] == 2800


def test_mixed_stresses_and_maximum_rate():
    grid = small()
    for law, key in ((11, "benchmark"), (13, "inflated")):
        model = grid[law][2400]["model"]
        model[key] = model["envelope"] = model["envelope_finite"] = model[
            "envelope_finite_upper"
        ] = 0.98
    report = q.vector_report(q.canonical(grid), q.V0)
    assert report["calibration_exposures"] == 24500
    assert report["total_exposures"] == 38900
    assert len(report["rates"]) == 7
    rates = report["rates"]["1e-06"]
    assert rates["independent_no_stop"] == (1 - 1e-6) ** 38900
    assert all(rates["calculations"][k]["clears"] for k in ("benchmark", "inflated"))
    assert not rates["clears"]
    assert qs.search(grid)["status"] == "infeasible"
    assert report["p_max"]["original"] == report["rev2"]["p_max"]
    assert 0 < report["p_max"]["amended"] < fs.P
    grid[11][2400]["floor"]["envelope"] = 0.89
    assert q.vector_report(grid, q.V0)["p_max"]["amended"] is None


@pytest.mark.parametrize("alternate", [False, True])
def test_bracket_reversal_stops(alternate):
    grid = small()
    grid[11][2400]["model"]["envelope_finite"] = 0.90
    if alternate:
        grid[11][2800] = row(11, 2800)
    result = qs.search(grid)
    assert result["optimistic"]["winner"][2] == q.V0
    assert bool(result["conservative"]["winner"]) == alternate
    assert result["status"] == "unresolved"
    assert result["frozen_vector"] is None


def test_smaller_hazard_only():
    grid = small()
    grid[11][2400]["model"]["ratio"] = 0.967
    report = q.vector_report(grid, q.V0)
    assert report["rates"][str(fs.P)]["clears"]
    assert not report["passes_design"]
    assert qs.search(grid)["status"] == "infeasible"
    rows = [next(iter(g.values())) for g in grid.values()]
    p = report["p_max"]["amended"]
    assert fs.P < p < 1e-6
    assert qs.products(rows, qs.AMENDED, p)[0] >= 0.95 + fs.EPS
    assert qs.products(rows, qs.AMENDED, p + 1e-15)[0] < 0.95 + fs.EPS


def test_only_pinned_inputs_can_optimize(monkeypatch):
    monkeypatch.setattr(qs, "search", lambda _: pytest.fail("unexpected optimization"))
    with pytest.raises(ValueError, match="pinned"):
        q.calculate({"extension": True}, {})
    assert q.vector_report(small(), q.V0)["passes_design"]


def test_synthetic_payload_retains_triggers_and_predecessors(monkeypatch):
    grid = small()
    meta = {law: {} for law in fs.LAWS}
    grid[11][5600] = row(11, 5600)
    grid[11][5600]["model"]["ratio"] = 0.9
    for law in fs.CAL:
        grid[law][6000] = row(law, 6000)
        for name, c in (("ate", 0.75), ("ey1", 0.975 / 1.10)):
            target = meta[law][name] = {"n": 398, "c": c}
            if law in (11, 15):
                target["control"] = {"plugin": 0.88, "predictive": 0.99999, "t": 0.844}
            for size, reading in grid[law].items():
                count = float(fm.mass(size, 398.5, 2.5)[size - size // 20 :].sum())
                reading["readings"][name] = {
                    "fallback": {
                        "count": count,
                        "cover": count - 1e-5,
                        "joint": dict.fromkeys(fs.CHECKS, 1.0),
                    },
                    "plugin": {"joint": {"ratio": 0.85}},
                    "observed": {"joint": {"ratio": 0.84}},
                }
    meta[22]["att/changed"] = {"adverse_imbalance": True}
    grid[22][6400]["readings"]["att/changed"] = {
        "sensitivity": {fs.REFERENCE: {"joint": 1.0}},
        "plugin": 0.3,
        "observed": 0.55,
    }
    grid[22][6400]["model"]["adverse"] = 0.5
    projection = q.canonical(
        {
            "mode": "fallback",
            "search": {"winner": [0, 0, q.V0]},
            "grid": grid,
            "pilot": meta,
            "assumptions": {},
            "calibration_screen": {},
            "review_flags": [["old"]],
            "review_required": [],
        }
    )
    monkeypatch.setattr(q.f, "sizes", lambda law: tuple(grid[law]))
    monkeypatch.setattr(q, "PILOT", q.digest({}))
    pin = q.digest({"pilot_sha256": q.PILOT, "projection": projection})
    monkeypatch.setattr(q, "FORECAST", pin)
    report = q.calculate({}, projection)
    assert report.pop("comparison_sha256") == q.digest(report)
    assert report["original_review_flags"] == [["old"]]
    assert not report["extension_authorized"] and not report["acceptance_authorized"]
    assert not report["original"]["passes_design"]
    assert report["frozen_vector"][:5] == [6000] * 5
    selected = report["selected"]
    assert selected["passes_design"]
    assert len(selected["independent_extension_required"]) == 15
    assert selected["departure_flags"] == [[22, "att/changed", "adverse_imbalance"]]
    assert selected["adverse_shortfalls"]["1e-06"] == ["adverse"]
    assert not selected["preceding"][0]["passes_design"]
    assert report["pilot"]["11"]["ate"]["c_star"] == 0.90
    assert report["pilot"]["11"]["ey1"]["c_star"] == pytest.approx(0.975)
    reading = report["grid"]["11"]["2400"]
    joint = reading["readings"]["ey1"]["fallback"]
    assert joint["joint"]["envelope"] == pytest.approx(joint["envelope"] - 1e-5)
    assert joint["envelope_finite"] <= joint["envelope_finite_upper"]
    assert reading["model"]["envelope"] == pytest.approx(
        sum(r["fallback"]["joint"]["envelope"] for r in reading["readings"].values()) - 1 - 2e-5
    )
    assert selected["rates"] == q.canonical(
        q.vector_report(report["grid"], report["frozen_vector"])["rates"]
    )
    assert q.digest({"pilot_sha256": q.PILOT, "projection": projection}) == pin
    projection["pilot"]["11"]["ate"]["n"] += 1
    with pytest.raises(ValueError, match="pinned"):
        q.calculate({}, projection)


def test_minimum_of_complete_products_not_lawwise_minima():
    grid = small()
    grid[11][2400]["model"]["envelope"] = 0.98
    grid[13][2400]["model"].update(envelope_finite=0.98, envelope_finite_upper=0.98)
    grid[13][2800] = row(13, 2800)
    factors = [
        {key: entry["model"][key] - entry["exposures"] * 1.001e-6 for key in qs.AMENDED}
        for law, size in zip(fs.CAL, q.V0[:5], strict=True)
        for entry in [grid[law][size]]
    ]
    expected = min(prod(values[key] for values in factors) for key in qs.AMENDED)
    assert prod(min(values.values()) for values in factors) < 0.95 < expected
    assert q.vector_report(grid, q.V0)["rates"]["1e-06"]["amended"][0] == pytest.approx(expected)
    result = qs.search(grid)
    assert result["frozen_vector"] == q.V0
    for bracket in ("conservative", "optimistic"):
        assert result[bracket]["winner"][3] == pytest.approx(expected)
