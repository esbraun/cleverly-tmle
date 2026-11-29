"""The declared constants of ``mediation-static`` (plan X5 5.1-5.3), recomputed.

Every truth, efficient SD and large-n limit of the study is recomputed here from the law's
quadrature (:func:`tests.studies._mediation_static_law.grid`) with the shipped engine: an
in-sample fit at the declared limits of the nuisances, truncated at the study's bound
``5 / (sqrt(n) log n)``, with the exact conditional mean as the correct pseudo-regression.
Every tilt of every such fit must solve its score below 1e-10.  The sizing figures of 5.1 are
computed, never copied.  The checks that read the engine pilot's tables
(``tests/studies/mediation_static_pilot*.csv``) skip until that pilot has run on a cloud
runner.  The declared seeds are only computed, never drawn from.
"""

from __future__ import annotations

import functools
import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from tests.studies import _mediation_static_law as law
from tests.studies import mediation_static as study
from tests.studies import mediation_static_pilot as pilot
from tests.studies import mediation_static_properties as properties
from tests.studies import mediation_static_sizing as sizing
from tests.studies.evidence.property_verdicts import (
    design_power,
    power_cell_pass_probability,
)
from tests.studies.evidence.registry import registered

#: Plan 5.2: the blocks of each law, to five decimals.
BLOCKS_52 = {
    "S": (0.76679, 0.65659, 0.50148),
    "Sv": (0.72369, 0.62347, 0.47807),
    "S0": (0.63577, 0.52797, 0.40548),
    "S_cont": (0.76679, 0.65659, 0.50148),
    "null_iie": (0.62936, 0.62936, 0.50148),
    "null_ide": (0.57494, 0.50148, 0.50148),
}
#: Plan 5.2: each effect's efficient SD at n = 2000, to five decimals.
SD_52 = {
    "S": (0.03030, 0.01867, 0.02332),
    "Sv": (0.02602, 0.01412, 0.02259),
    "S0": (0.02449, 0.01294, 0.02271),
    "S_cont": (0.01383, 0.01041, 0.01241),
    "null_iie": (0.02332, 0.00775, 0.02456),
    "null_ide": (0.02835, 0.01480, 0.02480),
}
#: The plan's limits are printed to two decimals.
LIMIT_TOLERANCE = 0.006
#: The tilt score bar of every population fit (plan appendix A.2).
SCORE_BAR = 1e-10


@functools.cache
def _grid(name: str) -> tuple[law.Law, object, np.ndarray]:
    model = law.LAWS[name]
    frame = law.grid(model)
    weights = frame["weight"].to_numpy()
    return model, law.mediation_data(model, frame), weights / weights.sum()


def _fit(name: str, cell: str) -> tuple[object, object]:
    model, data, _ = _grid(name)
    estimator = law.engine(model, cell, seed=0, population=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data), estimator


@functools.cache
def _truth_fit(name: str) -> object:
    return _fit(name, "truth")[0]


def _sd(name: str, ic: np.ndarray, n: int = study.N) -> float:
    return float(np.sqrt(np.sum(_grid(name)[2] * ic**2) / n))


@functools.cache
def _effect_sds(name: str) -> np.ndarray:
    result = _truth_fit(name)
    return np.array(
        [_sd(name, result[e].influence_curve) for e in law.effect_names(law.LAWS[name])]
    )


# ----------------------------------------------------------------------------- the laws (5.2)


@pytest.mark.parametrize("name", list(BLOCKS_52))
def test_the_quadrature_gives_the_truths_of_5_2(name: str) -> None:
    np.testing.assert_allclose(law.truth(law.LAWS[name]), BLOCKS_52[name], atol=6e-6)


@pytest.mark.parametrize("name", list(BLOCKS_52))
def test_the_engine_at_the_truth_is_the_truth_and_its_curve_gives_the_sds(name: str) -> None:
    result = _truth_fit(name)
    np.testing.assert_allclose(
        [result[b].psi for b in law.block_names()], law.truth(law.LAWS[name]), atol=1e-10
    )
    assert max(result.scores.values()) < SCORE_BAR
    np.testing.assert_allclose(_effect_sds(name), SD_52[name], atol=6e-6)


def test_the_declared_efficiency_bounds_are_the_curves_at_the_truth() -> None:
    for label, bound in study.EFFICIENCY_BOUNDS.items():
        name, short = next(
            (n, label[len(n) + 1 :])
            for n in sorted(study.CALIBRATION_LAWS, key=len, reverse=True)
            if label.startswith(f"{n}_")
        )
        result = _truth_fit(name)
        if short in law.RATIOS:
            i, j = law.RATIOS[short]
            blocks = law.block_names()
            psi = [result[b].psi for b in blocks]
            ic = (
                result[blocks[i]].influence_curve / psi[i]
                - result[blocks[j]].influence_curve / psi[j]
            )
        else:
            names = dict(zip(study.BLOCK_LABELS, law.block_names(), strict=True))
            ic = result[names.get(short, short)].influence_curve
        assert _sd(name, ic, 1) == pytest.approx(bound, abs=1e-6), label
    for label, bound in study.NULL_BOUNDS.items():
        name, effect = label.rsplit("_", 1)
        assert _sd(name, _truth_fit(name)[effect].influence_curve, 1) == pytest.approx(
            bound, abs=1e-6
        )


def test_the_null_laws_hold_their_nulls_and_the_truths_are_the_quadrature() -> None:
    assert study.truths("null_iie")["iie"] == pytest.approx(0.0, abs=1e-15)
    assert study.truths("null_ide")["ide"] == pytest.approx(0.0, abs=1e-15)
    blocks = law.truth(law.LAWS["S"])
    assert study.truths("S")["ide_rr"] == pytest.approx(blocks[1] / blocks[2], rel=1e-14)


def test_a_draw_matches_the_law() -> None:
    """A large draw's means agree with the quadrature: the sampler is the law."""
    for name in ("S", "S0", "S_cont"):
        model = law.LAWS[name]
        frame = model.draw(400_000, 7)
        grid = law.grid(model)
        for column in ("A", "M1", "M2", "Y", *(("Z",) if model.has_z else ())):
            expected = float(np.average(grid[column], weights=grid["weight"]))
            assert frame[column].mean() == pytest.approx(expected, abs=5e-3), (name, column)


def test_the_power_cells_clear_their_floor_at_the_exact_law() -> None:
    expected = {"S": (0.999, 1.000), "S0": (0.999, 1.000)}
    for name, effects in study.POWER.items():
        names = law.effect_names(law.LAWS[name])
        truths = study.truths(name)
        for effect, plan in zip(effects, expected[name], strict=True):
            sd = _effect_sds(name)[names.index(effect)] * math.sqrt(study.N)
            power = design_power(truths[effect], sd, study.N)
            assert round(power, 3) == plan
            assert power_cell_pass_probability(power, study.POWER_REPLICATES) > 0.999


# ----------------------------------------------------------------------------- the limits (5.3)

ROBUSTNESS = [(name, cell) for name in ("S", "S0") for cell in study.CELLS[name]]


@pytest.mark.parametrize(("name", "cell"), ROBUSTNESS, ids=[f"{n}:{c}" for n, c in ROBUSTNESS])
def test_every_cell_limit_is_the_plan_s_with_every_tilt_solved(name: str, cell: str) -> None:
    parent = study.SHARED_FITS.get(cell, cell)
    result, estimator = _fit(name, parent)
    assert max(result.scores.values()) < SCORE_BAR
    effects = law.effect_names(law.LAWS[name])
    if cell in study.SHARED_FITS:
        blocks, relative = law.lemma1_blocks(result, estimator)
        assert relative < SCORE_BAR
        values = law.effects(blocks)
    else:
        values = np.array([result[e].psi for e in effects])
    truths = study.truths(name)
    limit = (values - np.array([truths[e] for e in effects])) / _effect_sds(name)
    expected = study.LIMITS[name].get(cell, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(limit, expected, atol=LIMIT_TOLERANCE)
    if cell in study.CONSISTENT[name]:
        assert np.max(np.abs(limit)) <= 0.01
    if cell in study.MUST_FAIL[name]:
        declared = effects.index(study.MUST_FAIL[name][cell])
        assert abs(limit[declared]) >= sizing.MUST_FAIL_BOUND


@pytest.mark.parametrize("name", ["S", "S0"])
def test_the_plug_in_on_the_b3_draws_is_the_plan_s(name: str) -> None:
    result, estimator = _fit(name, study.NECESSITY_CELL)
    effects = law.effect_names(law.LAWS[name])
    truths = study.truths(name)
    plug_in = law.effects(law.plug_in(result, estimator))
    limit = (plug_in - np.array([truths[e] for e in effects])) / _effect_sds(name)
    np.testing.assert_allclose(limit, study.PLUG_IN_LIMITS[name], atol=LIMIT_TOLERANCE)
    for effect in study.NECESSITY[name]:
        assert abs(limit[effects.index(effect)]) > 1.0


def test_the_perturbed_g_stays_inside_the_bound() -> None:
    """``g1`` on the continuous W support: within [0.083, 0.973] (plan 5.3)."""
    oracle = law.Oracle("S", "g", "g1").fit(None, None)
    w = np.linspace(-1.0, 1.0, 401)
    w1, w2, w3 = (a.ravel() for a in np.meshgrid(w, w, [0.0, 1.0], indexing="ij"))
    g1 = oracle.probability(np.column_stack([w1, w2, w3]))
    assert g1.min() == pytest.approx(0.083, abs=1e-3)
    assert g1.max() == pytest.approx(0.973, abs=1e-3)
    assert g1.min() > law.BOUND


# ----------------------------------------------------------------------------- sizing (5.1)


def test_the_calibration_family_needs_4000_at_the_plan_s_constant() -> None:
    table = {3_600: (0.9971, 0.966, 0.938, 0.924), 4_000: (0.9990, 0.988, 0.977, 0.972)}
    for replicates, (one, twelve, twenty_two, twenty_seven) in table.items():
        p = sizing.calibration_row_pass(replicates, sizing.C_PLAN)
        assert round(p, 4) == one
        assert [round(p**k, 3) for k in (12, 22, 27)] == [twelve, twenty_two, twenty_seven]
    assert sizing.calibration_replicates(sizing.C_PLAN, 27) == study.CALIBRATION_REPLICATES
    assert len(study.CALIBRATION_LABELS) == 27


def _largest(predicate: object, replicates: int) -> float:
    grid = np.arange(0.0, 0.6, 0.001)
    return float(max(b for b in grid if predicate(b, replicates)))  # type: ignore[operator]


def test_the_bias_rules_reproduce_the_plan_s_table() -> None:
    assert round(sizing.p_equivalent(0.05, 1_000), 5) == 0.99991
    assert round(sizing.p_equivalent(0.10, 1_000), 3) == 0.985
    assert round(sizing.p_equivalent(0.15, 1_000), 2) == 0.72
    assert round(sizing.p_equivalent(0.15, 2_000), 3) == 0.971
    for replicates, largest in ((1_000, 0.071), (2_000, 0.123)):
        found = _largest(lambda b, r: sizing.p_equivalent(b, r) >= 0.999, replicates)
        assert found == pytest.approx(largest, abs=1e-3)
    assert (
        pytest.approx(_largest(lambda b, r: sizing.p_equivalent(b, r) >= 0.999, 2_000), abs=1e-3)
        == sizing.FLAG
    )
    for replicates, at_90, at_999 in ((1_000, 0.372, 0.429), (2_000, 0.336, 0.377)):
        for level, expected in ((0.90, at_90), (0.999, at_999)):
            # The smallest |b| with P(discriminated) >= level, in closed form, then checked.
            smallest = sizing.MARGIN + (sizing.Z99 + norm.ppf(level)) / math.sqrt(replicates)
            assert round(smallest, 3) == expected
            assert sizing.p_discriminated(smallest + 1e-9, replicates) >= level
            assert sizing.p_discriminated(smallest - 1e-3, replicates) < level
    assert pytest.approx(0.377, abs=1e-3) == sizing.MUST_FAIL_BOUND


def _rows(means: list[float], draws: int = sizing.PILOT_DRAWS) -> list[sizing.PilotRow]:
    return [sizing.PilotRow(("S", f"c{k}", "ide"), m, draws) for k, m in enumerate(means)]


def test_a_clean_family_runs_at_the_floor() -> None:
    family = sizing.size_family(_rows([0.0] * 105), 35, sizing.SHARE_FLOOR, study.R_MAX)
    assert family.replicates == sizing.R_FLOOR
    assert not family.drivers and not family.read_by_bound


def test_a_row_whose_upper_bound_reaches_the_margin_is_read() -> None:
    rows = _rows([0.0] * 104 + [0.17])
    family = sizing.size_family(rows, 35, sizing.SHARE_FLOOR, study.R_MAX)
    assert family.read_by_bound == [("S", "c104", "ide")]
    assert sizing.upper_bound(0.17, 1_000) >= sizing.MARGIN


def test_the_fixed_path_takes_drivers_then_ends_within_r_max() -> None:
    rows = _rows([0.0] * 100 + [0.165, 0.16, 0.15, 0.14, 0.14])
    owed = sizing.size_family(rows, 35, sizing.SHARE_FLOOR, study.R_MAX)
    assert owed.replicates is None and owed.drivers and owed.extended == owed.drivers
    assert owed.drivers[0] == ("S", "c100", "ide")
    same = {key: {r.key: r.mean for r in rows}[key] for key in owed.drivers}
    done = sizing.size_family(
        rows, 35, sizing.SHARE_FLOOR, study.R_MAX, extended_means=same, extended_share=0.005
    )
    assert done.replicates is not None and done.replicates <= study.R_MAX
    assert set(done.read_by_path) <= set(owed.drivers)


def test_the_share_has_its_floor_and_is_read_per_pilot() -> None:
    assert sizing.share_of({"a": (0, 1_000)}) == sizing.SHARE_FLOOR
    assert sizing.share_of({"a": (4, 1_000), "b": (16, 4_000)}) == 0.004


def test_a_must_fail_cell_moves_only_to_a_reading() -> None:
    # S h2+b3 iie (plan pilot +0.44 at R_p = 1,000) holds; S0 h2+b3 nie (+0.41) would not.
    assert sizing.must_fail_holds(0.40, 1.0, 0.44, 1_000)
    assert not sizing.must_fail_holds(0.41, 1.0, 0.41, 1_000)
    assert not sizing.must_fail_holds(0.30, 1.0, 1.00, 1_000)


def test_a_must_fail_control_on_the_wrong_side_of_its_limit_is_read() -> None:
    assert sizing.must_fail_holds(0.40, 1.0, 0.44, 1_000)
    assert not sizing.must_fail_holds(0.40, 1.0, -0.44, 1_000)
    assert not sizing.must_fail_holds(-0.40, 1.0, 0.44, 1_000)


def test_the_calibration_r_reads_each_row_at_its_own_constant() -> None:
    assert sizing.calibration_replicates_of([0.50] * 27) == study.CALIBRATION_REPLICATES
    assert sizing.calibration_replicates_of([]) == sizing.calibration_replicates(sizing.C_PLAN, 0)
    # One dispersed row raises R where a mean over the rows would not.
    assert sizing.calibration_replicates_of([2.0] + [0.5] * 26) > study.CALIBRATION_REPLICATES


def test_the_designed_calibration_pass_is_the_declared_table() -> None:
    for tau, declared in study.CALIBRATION_DESIGNED_PASS.items():
        computed = sizing.tau_family_pass(tau, 27, study.CALIBRATION_REPLICATES, sizing.C_PLAN)
        assert computed == pytest.approx(declared, abs=0.0015)
    assert sizing.row_pass(0.94, 4_000, sizing.C_PLAN) == pytest.approx(0.041, abs=0.001)


def _calibration(
    ratios: list[float], coverage: float = 0.95, sd: float = 0.024, draws: int = 1_000
) -> list[sizing.CalibrationPilot]:
    laws = ("S", "Sv", "S0", "S_cont")
    return [
        sizing.CalibrationPilot(laws[i % 4], f"r{i}", ratio, sd, coverage, draws, draws * sd**2)
        for i, ratio in enumerate(ratios)
    ]


def test_the_calibration_screen_reads_every_row_alone() -> None:
    def screen(rows: list[sizing.CalibrationPilot]) -> sizing.CalibrationScreen:
        return sizing.calibration_screen(rows, study.CALIBRATION_REPLICATES)

    # A row at 1.06 predicts a run pass of 0.04: no pooling hides it, and it owes the extension.
    edge = screen(_calibration([1.0] * 26 + [1.06]))
    assert edge.diagnose == [] and list(edge.below) == ["S0_r26"]
    assert edge.below["S0_r26"] == pytest.approx(0.959, abs=0.002)
    # B2 of review 1: the interval excludes 1 (z = 3.56 over 27 rows).
    assert screen(_calibration([1.0] * 26 + [1.15])).diagnose == ["S0_r26"]
    assert screen(_calibration([1.0] * 27, coverage=0.92)).diagnose[:1] == ["S_r0"]
    # On the extended pilot (SD 0.012) 1.05 is a departure to diagnose, and 1.0 is clean.
    extended = _calibration([1.0] * 26 + [1.05], sd=0.012, draws=4_000)
    assert screen(extended).diagnose == ["S0_r26"]
    clean = screen(_calibration([1.0] * 27, sd=0.012, draws=4_000))
    assert clean.diagnose == [] and clean.below == {}


def _outcome(**changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "calibration_flags": [],
        "calibration_owed": [],
        "over_limit": [],
        "family": sizing.FamilySize(2_000),
        "flagged": [],
    }
    return {**out, **changes}


def test_ready_refuses_until_every_pre_declaration_step_is_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pilot.ready(_outcome())
    for changes, match in (
        ({"calibration_flags": ["S_iie"]}, "calibration rows"),
        ({"calibration_owed": ["S_iie"]}, "truth-cell pilot owed"),
        ({"over_limit": ["S/truth"]}, "refusal limit"),
        ({"flagged": [("S", "g1", "ide")]}, "no recorded diagnosis"),
    ):
        with pytest.raises(RuntimeError, match=match):
            pilot.ready(_outcome(**changes))
    monkeypatch.setattr(study, "DIAGNOSED", {("S", "g1", "ide"): "a finite-sample bias"})
    pilot.ready(_outcome(flagged=[("S", "g1", "ide")]))


def _pilot_tables(truth_refused: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    base = {"draws": 1_000, "mean": 0.0, "difference_low": -0.05, "difference_high": 0.05}
    base |= {"limit": 0.0, "own_over_efficient": 1.0}
    rows = [
        {**base, "law": "S", "cell": "truth", "effect": "ide", "refused": truth_refused},
        {**base, "law": "S", "cell": "g1", "effect": "ide", "refused": 0, "refused_union": 0},
    ]
    calibration = pd.DataFrame(
        [vars(r) | {"se_ratio_bootstrap_sd": r.bootstrap_sd} for r in _calibration([1.0] * 27)]
    )
    return pd.DataFrame(rows), calibration


def test_classify_sees_truth_refusals_and_owes_the_extended_truth_pilot() -> None:
    table, calibration = _pilot_tables(truth_refused=10)
    outcome = pilot.classify(table, calibration)
    assert outcome["over_limit"] == ["S/truth"]
    assert outcome["share"] == sizing.SHARE_FLOOR  # the consistent share reads no truth cell
    # At R_p = 1,000 a perfect row's plug-in pass is 0.999, so nothing is owed here ...
    assert outcome["calibration_owed"] == []
    # ... but a row at 0.97 owes the extension, and after it is reported at its red probability.
    calibration.loc[4, "se_ratio"] = 0.97
    owed = pilot.classify(table, calibration)
    assert owed["calibration_owed"] == ["S_r4"] and owed["calibration_reported"] == {}
    extended = calibration.assign(se_ratio_bootstrap_sd=0.012, draws=4_000, refused=0)
    extended.loc[4, "se_ratio"] = 0.975
    done = pilot.classify(table, calibration, calibration_extended=extended)
    assert done["calibration_owed"] == [] and done["calibration_flags"] == []
    assert done["calibration_reported"]["S_r4"] == pytest.approx(0.120, abs=0.002)


def test_a_ratio_calibration_row_reads_its_log_on_the_scale_of_its_se() -> None:
    model = law.LAWS["S"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = law.fit(model, model.draw(500, 1), "truth", seed=0)
    key = (("S", "truth", "calibration", 0, 500, 500, 0, 0),)
    truth = study.truths("S")["iie_rr"]
    row = properties.calibration_row("S_iie_rr__positive", key, "iie_rr", truth, result)
    ratio = result.ratio(*(law.block_names()[i] for i in law.RATIOS["iie_rr"]))
    assert row["estimate"] == pytest.approx(math.log(ratio.psi))
    assert row["truth"] == pytest.approx(math.log(truth))
    assert row["std_error"] == pytest.approx(ratio.std_error)
    low, high = ratio.ci
    assert row["covered"] == int(low <= truth <= high)


def test_the_necessity_arm_follows_its_b3_row(monkeypatch: pytest.MonkeyPatch) -> None:
    assert study.necessity_effects("S") == ("ide", "iie")
    monkeypatch.setattr(study, "PILOT_READINGS", (("S", "b3", "ide"),))
    assert study.necessity_effects("S") == ("iie",)
    assert study.necessity_effects("S0") == ("nde", "nie")


def test_the_engine_fits_h_and_r_with_the_fixed_penalty_on_their_own_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: list[tuple[int, int, float, set[float]]] = []
    fit = law.SplineLogistic.fit

    def record(self: Any, X: Any, y: Any, sample_weight: Any = None) -> Any:
        out = fit(self, X, y, sample_weight)
        x = np.asarray(X, dtype=float)
        seen.append((self.interact, x.shape[1], out.model_.C, set(np.unique(x[:, self.interact]))))
        return out

    monkeypatch.setattr(law.SplineLogistic, "fit", record)
    model = law.LAWS["S"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        law.fit(model, model.draw(400, 2), "truth", seed=0)
    assert {interact for interact, *_ in seen} == {0, 1}
    for _, _, penalty, values in seen:
        assert penalty == law.SPLINE_C == 1.0
        assert values <= {0.0, 1.0}  # the interacted column is M1
    # h is P(A | M1, M2, W): five columns, M1 first, and no A among them.
    assert {columns for interact, columns, *_ in seen if interact == 0} == {5}


def test_a_consistent_row_is_flagged_by_its_interval_or_its_difference() -> None:
    assert not sizing.flagged(sizing.PilotRow(("S", "g1", "ide"), 0.13, 1_000))
    assert sizing.flagged(sizing.PilotRow(("S", "g1", "ide"), 0.21, 1_000))
    assert sizing.flagged(sizing.PilotRow(("S", "g1", "ide"), 0.0, 1_000, (0.13, 0.2)))


# ----------------------------------------------------------------------------- the design


def test_the_cells_cover_the_plan_s_families() -> None:
    assert sum(len(c) for c in study.CONSISTENT.values()) == 35
    assert len(study.PROPERTY_CELLS["mediation_robustness"]) == 105 + 12
    assert len(study.PROPERTY_CELLS["interval_calibration"]) == 27 * 3
    for name in ("S", "S0"):
        assert set(study.LIMITS[name]) == set(study.MUST_FAIL[name]) | set(study.READING[name])
        assert len(set(study.CELLS[name])) == len(study.CELLS[name])
    # Every failing pair of 2.4 has a must-fail cell, or a reading cell and the exact-law pin.
    pairs = {"".join(sorted(t[0] for t in law.tags(c) if t != "L1u")) for c in study.MUST_FAIL["S"]}
    assert {"gq", "bg", "gp", "bq", "bh", "br"} <= pairs
    assert "q3+p1" in study.READING["S"]


def test_the_seeds_are_fresh_and_the_streams_distinct() -> None:
    used = {r.seed for r in registered()} | {r.resampling_seed for r in registered()}
    assert study.SEED not in used and study.RESAMPLING_SEED not in used
    assert len(set(study.STREAMS.values())) == len(study.STREAMS)
    seeds = {
        study.sample_seed(study.STREAMS[group], name, cell, 0)
        for group in (
            "calibration",
            "robustness",
            "rate",
            "type_i",
            "power",
            "pilot",
            "calibration_pilot",
        )
        for name in ("S", "S0")
        for cell in ("truth", "g1")
    }
    assert len(seeds) == 28
    assert study.SLUG not in {r.slug for r in registered()}


def test_the_property_phase_refuses_until_the_family_is_sized() -> None:
    if study.CONSISTENT_REPLICATES is not None:
        assert sizing.R_FLOOR <= study.CONSISTENT_REPLICATES <= study.R_MAX
        return
    with pytest.raises(RuntimeError, match="engine pilot"):
        properties.payloads()
    assert len(properties.payloads(cap=1)) == 4 + 49 + 3 + 2 + 2


# ----------------------------------------------------------------------------- the pilot

needs_pilot = pytest.mark.skipif(
    not pilot.PILOT_CSV.exists(), reason="the engine pilot runs on a cloud runner first"
)


@needs_pilot
def test_the_pilot_covers_every_cell_at_its_size() -> None:
    table = pd.read_csv(pilot.PILOT_CSV)
    for name in ("S", "S0"):
        cells = set(table.loc[table["law"] == name, "cell"])
        assert cells == {"truth", *study.CELLS[name]}
    assert (table["draws"] + table["refused"] == sizing.PILOT_DRAWS).all()


@needs_pilot
def test_the_declared_counts_are_the_pilot_s() -> None:
    extended = (
        pd.read_csv(pilot.CALIBRATION_EXTENDED_CSV)
        if pilot.CALIBRATION_EXTENDED_CSV.exists()
        else None
    )
    outcome = pilot.classify(calibration_extended=extended)
    pilot.ready(outcome)
    assert outcome["calibration_reported"] == pytest.approx(
        study.CALIBRATION_REPORTED or {}, abs=1e-3
    )
    assert outcome["calibration_replicates"] == study.CALIBRATION_REPLICATES
    family = outcome["family"]
    assert family.replicates == study.CONSISTENT_REPLICATES
    read = set(family.read_by_bound) | set(family.read_by_path)
    assert read == set(study.PILOT_READINGS)
    assert set(outcome["demoted"]) == set(study.PILOT_DEMOTED)
