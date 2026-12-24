"""X315 rev 2 deterministic sizing checks, no pilot draws or forecast runs."""

from math import exp, log, sqrt

import numpy as np
import pytest
from scipy.stats import betabinom, binom, multinomial, norm

from tests.diagnostics.x315_safety import forecast_math as fm


def test_feasibility_counterexamples():
    for n, p in zip((2000, 3600, 6000, 16000), (0.40835, 0.31632, 0.25007, 0.15622), strict=True):
        assert fm.mass(n, 0.5, 400.5)[0] == pytest.approx(p, abs=6e-6)
    assert norm.cdf(0.08 / 0.045) ** 5 < 0.826
    for m, expected in ((3600, 0.13699), (4800, 0.13683)):
        d = np.arange(m + 1)
        miss = np.maximum(0, d - (d + m // 200) // 2) / (d + 1)
        assert fm.mass(m, 1, 121) @ miss == pytest.approx(expected, abs=6e-6)


def test_conditional_benchmark_global_union():
    """Independent of optimizer. P(at least one family failure) by summation."""
    assert norm.cdf(0.08 * sqrt(398) / 0.90) ** 5 < 0.824
    for r in (5200, 6000):
        assert fm.mass(r, 398.5, 2.5)[: 19 * r // 20].sum() < 2.1e-7
    assert binom.sf(9, 2000, 0.001) + norm.cdf(3.091 - 0.08 * sqrt(4940) / 0.9) < 0.0009
    for prefix in (2000, 6000):
        assert fm.mass(prefix, 400.5, 0.5)[: prefix // 2].sum() < 1e-10
        assert (0.95 - 0.844) / (0.08 * sqrt(1 / 400 + 2 / prefix)) > 22
    for p, max_tail in ((0.08, 0.00288), (0.05, 0.000401)):
        assert exp(-3600 * (0.065 * log(0.065 / p) + 0.935 * log(0.935 / (1 - p)))) < max_tail
    assert fm.mass(16000, 360.5, 40.5)[:3600].sum() < 1e-10
    assert fm.mass(16000, 120.5, 280.5)[:3600].sum() < 0.00029509
    assert exp(-3600 * 0.005**2 / (2 * (0.004 + 0.005 / 3))) < 0.00036
    assert (5200 * 4 + 6000 + 8100) * 5.01e-7 < 0.0175
    assert 1 - 0.0175 - 10 * (0.0009 + 0.000402 + 0.00000021) - 4e-9 > 0.969
    assert (16000 * 2 + 4000) * 5.01e-7 < 0.0181
    assert 0.969 - 0.0181 - 22 * 0.000402 - 4 * (0.000296 + 0.00036) - 7e-10 > 0.939


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("changed", [False, True])
def test_pair_union_by_enumeration(mixed, changed):
    # Artificial gate changes at 198,199,200 including simultaneous h and j.
    j = np.r_[np.full(198, -1), 0, 1, 2, 2]
    cells = np.array([15, 3, 1, 2]) + 0.5 * mixed
    got = fm.paired(j, cells, mixed, changed)
    for n in range(198, 202):
        table = [
            [n - x - y - z, x, y, z]
            for x in range(3)
            for y in range(3)
            for z in range(3)
            if max(x, y) + z <= j[n] and (not changed or x - y <= n // 200)
        ]
        if mixed:
            # Independent decomposition from rev 2 via D, L|D, both|n-D.
            a, b, c, d = cells
            both, left, right, _ = np.asarray(table).T
            discordant = left + right
            ref = (
                betabinom.pmf(discordant, n, b + c, a + d)
                * betabinom.pmf(left, discordant, b, c)
                * betabinom.pmf(both, n - discordant, a, d)
            )
        else:
            ref = multinomial.pmf(table, n, cells / cells.sum())
        np.testing.assert_allclose(got[n], ref.sum(), rtol=1e-9)


def test_single_gates():
    j = fm.cutoffs(400)
    assert j[0] == -1
    assert fm.cover(j, 20.5, 380.5, True)[400] == pytest.approx(
        betabinom.cdf(j[400], 400, 20.5, 380.5)
    )
    assert fm.cover(j, 20, 380, False)[400] == pytest.approx(0.3771, abs=0.0001)
    assert fm.paired(j, [1, 0, 0, 0], False, True)[400] == 1
    assert fm.paired(j, [1, 1, 0, 0], False, True)[200] == pytest.approx(
        binom.cdf(1, 200, 0.5), abs=1e-55
    )
    assert fm.loss_pass(200, 0.005, 0.0)[-1] == pytest.approx(binom.cdf(1, 200, 0.005))


def test_count_gate_and_control_dispersion():
    from tests.diagnostics.x315_safety import forecast_clauses as fc

    p = fc.integrate(3, 100, 2, {"a": np.full(4, 0.6)})
    assert p["count"] == pytest.approx(betabinom.sf(1, 3, 100.5, 300.5))
    assert p["a"] == pytest.approx(0.6 * p["count"])
    info = fc.control([[1.0, 2.0], [2.0, 2.0]], 2)
    assert info["t"] == 0.75
    assert info["d"] == pytest.approx(sqrt(0.125))
    with pytest.raises(ValueError):
        fc.control([[1.0, 2.0], [2.0, 4.0]], 2)


def test_center_precision_and_bootstrap_bracket():
    from scipy.integrate import quad
    from scipy.special import ndtr
    from scipy.stats import beta

    from tests.diagnostics.x315_safety import forecast_clauses as fc

    N = np.array([3420, 6000])
    p = fc.ratio(400, N, 0.08, 0.9, True)
    np.testing.assert_allclose(p, norm.cdf([0.849, 1.077]), atol=0.0002)
    lo, hi = fc.ratio(400, N, 0.08, 0.9, True, finite=True)
    for i, size in enumerate(N):
        f = 0.9 / sqrt(size)

        def integrand(z, f=f):
            return (
                ndtr((0.08 + z * f) / sqrt(0.045**2 + f**2))
                * beta.pdf(ndtr(z), 10, 1991)
                * norm.pdf(z)
            )

        ref = quad(integrand, -6, -1)[0]
        assert lo[i] < ref < hi[i] < lo[i] + 3e-6


def test_factorized_search_and_recovery():
    import json

    from tests.diagnostics.x315_safety import forecast_search as fs

    def row(law, size, p):
        model = dict.fromkeys(fs.CHECKS, p) if law < 21 else {fs.REFERENCE: p}
        return {
            **fs.charge(law, size),
            "seconds": size,
            "model": model,
            "floor": {},
            "plugin": p,
            "observed": p,
            "with_stops": 0.0,
        }

    grid = {law: {2000: row(law, 2000, 1.0)} for law in fs.LAWS}
    grid[11][2000]["model"]["finite"] = 0.94  # whole may pass despite calibration failure
    grid[11][2400] = row(11, 2400, 0.99)
    grid[11][2400]["model"]["finite"] = 0.98
    grid[12][2000]["model"]["ratio"] = 0.995  # opposite binding direction
    grid[21][2000] = row(21, 2000, 0.9)
    grid[21][2400] = row(21, 2400, 0.96)
    grid[22][2400] = row(22, 2400, 1.0)  # dominated after charging execution
    for law in fs.REST:
        for option in grid[law].values():
            option["model"]["adverse"] = (
                0.88 if law == 22 else option["model"].get(fs.REFERENCE, 1.0)
            )
    result = fs.solve(grid, save=True)
    assert result["winner"][2] == (2400, 2000, 2000, 2000, 2000, 2000, 2000, 2400, 2000)
    assert len(result["remaining_front"]) == 2
    report = fs.vector_report(json.loads(json.dumps(grid)), result["winner"][2])
    assert report["p_max"] > fs.P
    assert report["discordance"][fs.REFERENCE] == result["winner"][-1]
    assert report["discordance"][fs.REFERENCE] < report["calibration_whole"]["design_ratio"][1]
    assert report["discordance"]["adverse"] == pytest.approx(
        result["winner"][-1] * (0.88 - 2000 * (fs.P + fs.KNOWN)) / (1 - 2000 * (fs.P + fs.KNOWN))
    )
    assert report["risk"][str(fs.P)] == result["winner"][3:]
    assert fs.vector_report(grid, [2000] * 9)["p_max"] is None
    grid[11][2400]["floor"]["ratio"] = 0.8999
    assert fs.solve(grid)["winner"] is None


def test_input_stops_and_tail_flags():
    from tests.diagnostics.x315_safety import forecast as f

    assert [len(f.sizes(law)) for law in f.fs.LAWS] == [11, 11, 11, 26, 1, 1, 1, 32, 32]
    inputs = {}
    for law in f.fs.LAWS:
        names = {21: f.A3, 22: ("att", "atc"), 16: (), 17: ()}.get(law, ("ate", "ey1"))
        inputs[law] = {
            "seconds": 1.0,
            "prefix_seconds": 0.0,
            "targets": {key: {"cells": [360, 0, 0, 0], "changed": [120, 0, 0, 0]} for key in names},
            "stops": 0,
            "prefix_stops": 0,
            "eligibility": 400,
            "activation": 121,
        }
    f._check(inputs)
    inputs[22]["targets"]["atc"]["changed"] = [119, 0, 0, 1]
    with pytest.raises(ValueError, match="subset"):
        f._check(inputs)
    inputs[11]["prefix_stops"] = 1
    with pytest.raises(ValueError, match="execution stop"):
        f._check(inputs)
    assert f._flags(
        {22: {"att": {"low_cover_p": [0.06, 0.05], "total_p": 0.01, "direction_p": 0.2}}}
    ) == [[22, "att", "low_cover_p"], [22, "att", "total_p"]]


def test_pair_design_and_prefix_observations():
    from tests.diagnostics.x315_safety import forecast as f

    alternatives = f.fc.alternatives(f.fm.cutoffs(80))
    assert len(alternatives) == 2 * (2 + 2 + 3 + 3)  # loss cannot exceed total
    assert f.fs.REFERENCE in alternatives
    assert [sum(f.fs.exposure(law, 0)) for law in f.fs.CAL] == [2020, 20, 20, 20, 6000 + 20]
    assert f.fs.charge(11, 2000)["zero_event_miss"][1] == pytest.approx(
        1 - betabinom.pmf(0, 20, 0.5, 20.5)
    )
    assert (
        f._pair_design({"sensitivity": {f.fs.REFERENCE: {"joint": 0.99}}}, "0.95/0.016/0.005")
        == 0.99
    )


@pytest.mark.parametrize(
    ("centered", "fixed", "expected"),
    [
        ((0.950000005,) * 3, (0.99,) * 3, "unresolved"),
        ((0.96, 0.94, 0.94), (0.99,) * 3, "unresolved"),
        ((0.96, 0.94, 0.96), (0.99,) * 3, "unresolved"),
        ((0.94,) * 3, (0.950000005,) * 3, "unresolved"),
        ((0.94,) * 3, (0.99,) * 3, "fallback"),
        ((0.96,) * 3, (0.99,) * 3, "observed"),
        ((0.94,) * 3, (0.94,) * 3, "observed"),
    ],
)
def test_precision_decision(centered, fixed, expected):
    from tests.diagnostics.x315_safety import forecast as f

    def reading(values):
        return {"joint": dict(zip(("ratio", "finite", "finite_upper"), values, strict=True))}

    perfect = reading((1.0,) * 3)
    grid = {}
    for law in f.fs.CAL:
        target = {"centered": reading(centered), "fallback": reading(fixed)}
        other = {"centered": perfect, "fallback": perfect}
        grid[law] = {2000: {"readings": {"ate": target if law == 11 else other, "ey1": other}}}
    flags = []
    _, mode = f._precision(grid, flags)
    assert mode == expected
    assert bool(flags) == (expected == "unresolved")


def test_extension_flags_on_selected_vector():
    from tests.diagnostics.x315_safety import forecast as f

    grid = {}
    meta = {}
    for law in f.fs.LAWS:
        readings = {}
        meta[law] = {}
        if law == 11:
            readings["ate"] = {"plugin": {"joint": {"ratio": 0.88}}}
            meta[law]["ate"] = {"control": {"plugin": 0.89}}
        if law == 22:
            readings["att/changed"] = {"plugin": 0.86}
            meta[law]["att/changed"] = {}
        model = dict.fromkeys(f.fs.CHECKS, 1.0) if law in f.fs.CAL else {f.fs.REFERENCE: 1.0}
        grid[law] = {
            2000: {
                "readings": readings,
                "seconds": 1.0,
                "floor": {},
                "model": model,
                "plugin": 0.8,
                "observed": 0.7,
                "with_stops": 0.0,
                **f.fs.charge(law, 2000),
            }
        }
    selected = f._selected(grid, meta, (2000,) * 9)
    assert selected["independent_extension_required"] == [
        [11, "ate", "reading", 0.88],
        [11, "ate", "control", 0.89],
        [22, "att/changed", "reading", 0.86],
    ]
