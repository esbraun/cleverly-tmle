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

import dataclasses
import functools
import json
import math
import warnings
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from cleverly.utils.quantiles import beta_quantile
from tests.studies import _mediation_static_law as law
from tests.studies import mediation_static as study
from tests.studies import mediation_static_pilot as pilot
from tests.studies import mediation_static_properties as properties
from tests.studies import mediation_static_sizing as sizing
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.property_verdicts import (
    design_power,
    power_cell_pass_probability,
)
from tests.studies.evidence.registry import registered
from tests.studies.evidence.seeds import stream_seed
from tests.unit._source_mutation import mutate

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
        blocks, relative = law.lemma1_blocks(result, estimator, name, parent)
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


@pytest.mark.parametrize("name", ["S", "S0"])
def test_the_population_class_reproduces_the_true_pseudo_regressions_on_the_grid(
    name: str,
) -> None:
    """Plan review 12, major 1 and minor 5: the population mode fits the declared class.

    Weighted by the grid's cell masses, the class fitted to each true pseudo-regression on the
    grid reproduces it to rounding, and the static-1 spline class (per-arm additive cubic
    splines on ``W``, the first mutation) misses it by more than 1e-3.  In a ``b``-wrong cell
    the class's limit is a projection, not the exact conditional mean, so swapping in
    :class:`law.GroupMean` (the second mutation) moves S0 ``g1+b4``'s ``nie`` limit by more than
    0.5 efficient SD and flips its sign.
    """
    model, data, weights = _grid(name)
    frame = law.grid(model)
    X = frame[["A", *law.COVARIATES]].to_numpy(dtype=float)
    features = law.true_pseudo_features(model, X)
    for column in features.T:
        fitted = law.TruePseudoRegression(name).fit(X, column, weights)
        assert np.max(np.abs(fitted.predict(X) - column)) < 1e-9
        spline_error = 0.0
        for arm in (0.0, 1.0):
            rows = X[:, 0] == arm
            spline = make_pipeline(SplineTransformer(n_knots=5, degree=3), LinearRegression())
            spline.fit(X[rows, 1:], column[rows], linearregression__sample_weight=weights[rows])
            error = np.max(np.abs(spline.predict(X[rows, 1:]) - column[rows]))
            spline_error = max(spline_error, float(error))
        assert spline_error > 1e-3
    learners = law.learners(model, "truth", population=True)
    assert isinstance(learners["pseudo_learner"], law.TruePseudoRegression)
    if name != "S0":
        return
    effects = law.effect_names(model)
    truths = np.array([study.truths(name)[e] for e in effects])

    def nie(pseudo: Any) -> float:
        estimator = law.engine(model, "g1+b4", seed=0, population=True)
        estimator.pseudo_learner = pseudo
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = estimator.fit(data)
        values = np.array([result[e].psi for e in effects])
        return float(((values - truths) / _effect_sds(name))[effects.index("nie")])

    declared, mutant = nie(law.TruePseudoRegression(name)), nie(law.GroupMean())
    assert declared > 0.0 > mutant and declared - mutant > 0.5


def test_the_lemma_1_arm_fits_its_own_class() -> None:
    """Plan 5.3 (rev 8.6): the M19 arm's class gives its exact limit, and wrong classes do not.

    On the grid the arm's own class, at the ``q3`` cell's nuisance limits, reads the exact
    limit (the weighted conditional mean, :class:`law.GroupMean`, to 1e-6).  Two mutations
    move ``ide`` by more than 0.2 efficient SD and fail the ``q3+L1u`` limit pin: the
    pseudo-learner's class, and the arm's class built from the true-nuisance feature (the true
    ``q`` in place of the cell's ``q3``, plan review 13).  The block-blind and z-swapped
    classes move the effects too little for the pin to see, so they have their own controls:
    they break the ``GroupMean`` equality (here) and the feature-level residual check
    (:func:`test_the_lemma_1_class_is_per_block_and_per_z`).  A cell with a wrong nuisance
    other than a perturbed ``q`` is refused.
    """
    name = "S"
    result, estimator = _fit(name, "q3")
    effects = law.effect_names(law.LAWS[name])
    truths = np.array([study.truths(name)[e] for e in effects])

    def limit(learner: Any = None) -> np.ndarray:
        blocks, relative = law.lemma1_blocks(result, estimator, name, "q3", learner=learner)
        assert relative < SCORE_BAR
        return (law.effects(blocks) - truths) / _effect_sds(name)

    declared = limit()
    np.testing.assert_allclose(declared, study.LIMITS[name]["q3+L1u"], atol=LIMIT_TOLERANCE)
    np.testing.assert_allclose(declared, limit(lambda *_: law.GroupMean()), atol=1e-6)
    pseudo = limit(lambda *_: law.TruePseudoRegression(name))
    true_q = limit(lambda *a: law.Lemma1Regression(name, *a, q_version=""))
    for mutant in (pseudo, true_q):
        assert abs(mutant[0] - declared[0]) > 0.2
        # The control: the swapped class fails the q3+L1u limit pin.
        with pytest.raises(AssertionError):
            np.testing.assert_allclose(mutant, study.LIMITS[name]["q3+L1u"], atol=LIMIT_TOLERANCE)
    assert law.lemma1_q_version("q3") == "q3" and law.lemma1_q_version("truth") == ""
    for cell in ("g1+q3", "q3+p1", "b1"):
        with pytest.raises(ValueError, match="perturbed q"):
            law.lemma1_q_version(cell)
    # The block-blind (a* := a') and z-swapped mutations each break the exact grid mean.
    exact = law.lemma1_blocks(result, estimator, name, "q3")[0]
    mutations = {
        "block_blind": lambda t, c, z, b: law.Lemma1Regression(name, t, t, z, b, "q3"),
        "swap_z": lambda t, c, z, b: law.Lemma1Regression(name, t, c, 1 - z, b, "q3"),
    }
    for kind, learner in mutations.items():
        blocks = law.lemma1_blocks(result, estimator, name, "q3", learner=learner)[0]
        assert np.max(np.abs(blocks - exact)) > 5e-6, kind


@pytest.mark.parametrize("z", [0, 1])
def test_the_lemma_1_class_is_per_block_and_per_z(z: int) -> None:
    """Impl review 7, m3: the feature-level residual check of the Lemma-1 class.

    On the grid's ``W`` cells, weighted by their mass, each block's declared class reproduces its
    own feature at level ``z`` to 1e-9.  The block-blind class (the ``(a', a')`` feature for the
    ``(1, 0)`` block) leaves a residual above 0.05, and the z-swapped class (the feature at
    ``1 - z``) above 0.2, on every block.
    """
    name = "S"
    model = law.LAWS[name]
    frame = law.grid(model)
    cells, inverse = np.unique(
        frame[list(law.COVARIATES)].to_numpy(dtype=float), axis=0, return_inverse=True
    )
    mass = np.bincount(inverse.reshape(-1), frame["weight"].to_numpy())
    design = np.column_stack([np.ones(len(cells)), cells])

    def residual(block: tuple[int, int], target_z: int, fitted: law.Lemma1Regression) -> float:
        feature = law.lemma1_features(model, design, *block, target_z, law.BOUND, "q3")[:, 0]
        return float(np.max(np.abs(fitted.fit(design, feature, mass).predict(design) - feature)))

    for block in law.BLOCKS:
        own = law.Lemma1Regression(name, *block, z, law.BOUND, "q3")
        assert residual(block, z, own) < 1e-9
        swapped = law.Lemma1Regression(name, *block, 1 - z, law.BOUND, "q3")
        assert residual(block, z, swapped) > 0.2, block
    blind = law.Lemma1Regression(name, 1, 1, z, law.BOUND, "q3")
    assert residual((1, 0), z, blind) > 0.05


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


def test_the_calibration_family_runs_at_8000_and_keeps_its_pass_to_c_1_21() -> None:
    table = {3_600: (0.9971, 0.966, 0.938, 0.924), 4_000: (0.9990, 0.988, 0.977, 0.972)}
    for replicates, (one, twelve, twenty_two, twenty_seven) in table.items():
        p = sizing.calibration_row_pass(replicates, sizing.C_PLAN)
        assert round(p, 4) == one
        assert [round(p**k, 3) for k in (12, 22, 27)] == [twelve, twenty_two, twenty_seven]
    # 4,000 is the smallest R at the plan's constant; rev 8.2 declares 8,000 for headroom.
    assert sizing.calibration_replicates(sizing.C_PLAN, 27) == 4_000
    assert study.CALIBRATION_REPLICATES == sizing.CALIBRATION_R == 8_000
    assert sizing.calibration_row_pass(8_000, 1.21) ** 27 >= 0.95
    assert sizing.calibration_row_pass(8_000, 1.22) ** 27 < 0.95
    assert sizing.calibration_replicates_of([1.21] * 27) == 8_000
    assert sizing.calibration_replicates_of([1.25] * 27) == 8_400
    assert len(study.CALIBRATION_LABELS) == 27


def test_r_max_is_the_larger_of_the_plan_s_pilot_need_and_the_extended_pilot() -> None:
    assert sizing.r_max() == study.R_MAX == 4_000
    assert sizing.r_max(4_400) == 4_400
    assert sizing.r_max(2_000) == sizing.EXTENDED_DRAWS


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
    family = sizing.size_family(_rows([0.0] * 111), 37, sizing.SHARE_FLOOR, study.R_MAX)
    assert family.replicates == sizing.R_FLOOR
    assert not family.drivers and not family.read_by_bound


def test_a_row_whose_upper_bound_reaches_the_margin_is_read() -> None:
    rows = _rows([0.0] * 104 + [0.17])
    family = sizing.size_family(rows, 37, sizing.SHARE_FLOOR, study.R_MAX)
    assert family.read_by_bound == [("S", "c104", "ide")]
    assert sizing.upper_bound(0.17, 1_000) >= sizing.MARGIN


def test_the_fixed_path_takes_drivers_then_ends_within_r_max() -> None:
    rows = _rows([0.0] * 100 + [0.165, 0.16, 0.15, 0.14, 0.14])
    owed = sizing.size_family(rows, 37, sizing.SHARE_FLOOR, study.R_MAX)
    assert owed.replicates is None and owed.drivers and owed.extended == owed.drivers
    assert owed.drivers[0] == ("S", "c100", "ide")
    same = {key: {r.key: r.mean for r in rows}[key] for key in owed.drivers}
    done = sizing.size_family(
        rows, 37, sizing.SHARE_FLOOR, study.R_MAX, extended_means=same, extended_share=0.005
    )
    assert done.replicates is not None and done.replicates <= study.R_MAX
    assert set(done.read_by_path) <= set(owed.drivers)


def test_the_share_has_its_floor_and_is_read_per_pilot() -> None:
    assert sizing.share_of({"a": (0, 1_000)}) == sizing.SHARE_FLOOR
    assert sizing.share_of({"a": (4, 1_000), "b": (16, 4_000)}) == 0.004


def test_a_must_fail_cell_moves_only_to_a_reading() -> None:
    # A pilot mean of 0.44 at R_p = 1,000 holds; 0.41 below a prediction of 0.41 does not.
    assert sizing.must_fail_holds(0.40, 1.0, 0.44, 1_000)
    assert not sizing.must_fail_holds(0.41, 1.0, 0.41, 1_000)
    assert not sizing.must_fail_holds(0.30, 1.0, 1.00, 1_000)


def test_a_must_fail_control_on_the_wrong_side_of_its_limit_is_read() -> None:
    assert sizing.must_fail_holds(0.40, 1.0, 0.44, 1_000)
    assert not sizing.must_fail_holds(0.40, 1.0, -0.44, 1_000)
    assert not sizing.must_fail_holds(-0.40, 1.0, 0.44, 1_000)


def test_the_calibration_r_reads_each_row_at_its_own_constant() -> None:
    assert sizing.calibration_replicates_of([0.50] * 27) == study.CALIBRATION_REPLICATES
    assert sizing.calibration_replicates_of([]) == sizing.CALIBRATION_R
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


def test_departures_read_every_row_alone() -> None:
    # B2 of review 1: the interval excludes 1 (z = 3.56 over 27 rows); no pooling hides a row.
    assert sizing.departures(_calibration([1.0] * 26 + [1.15])) == ["S0_r26"]
    assert sizing.departures(_calibration([1.0] * 27, coverage=0.92))[:1] == ["S_r0"]
    assert sizing.departures(_calibration([1.0] * 27, sd=0.012, draws=4_000)) == []


def test_the_two_stage_rule_follows_up_the_zone_and_confirms_beyond_the_family_bound() -> None:
    def rows(ratio: float, sd: float, draws: int) -> list[sizing.CalibrationPilot]:
        return _calibration([1.0] * 26 + [ratio], sd=sd, draws=draws)

    def decide(first: float, second: float) -> tuple[list[str], list[str], list[str]]:
        decision = sizing.calibration_decision(
            rows(first, 0.012, 4_000), lambda laws: rows(second, 0.006, 16_000)
        )
        return decision.confirmed, decision.refused, decision.followup

    assert decide(1.02, 1.0) == ([], [], [])  # inside 2.576 SD: cleared, no follow-up
    assert decide(1.035, 1.01) == ([], [], ["S0"])  # the zone: followed up, then cleared
    assert decide(1.035, 1.03) == (["S0_r26"], [], ["S0"])  # confirmed on 16,000 draws
    assert decide(1.05, 1.0) == (["S0_r26"], [], [])  # beyond 3.56 SD: confirmed at once
    # Refused only when the family-wise interval lies wholly beyond 0.952 or 1.092.
    assert decide(1.15, 1.0) == (["S0_r26"], ["S0_r26"], [])
    assert decide(0.90, 1.0) == (["S0_r26"], ["S0_r26"], [])
    assert decide(0.95, 1.0) == (["S0_r26"], [], [])
    # Each is read at the stage that confirmed it: a stage-1 row is not re-read, and a
    # followed-up row's 16,000 draws narrow its interval past 1.092.
    assert decide(1.11, 1.12) == (["S0_r26"], [], [])
    assert decide(1.035, 1.12) == (["S0_r26"], ["S0_r26"], ["S0"])


def test_the_coverage_leg_of_the_refusal_has_its_own_witness() -> None:
    """At SE ratio 1, a coverage wholly below 0.9279 refuses, at either stage (review 5, M2)."""

    def decide(first: float, second: float | None = None) -> tuple[list[str], list[str], list[str]]:
        def rows(coverage: float, sd: float, draws: int) -> list[sizing.CalibrationPilot]:
            out = _calibration([1.0] * 27, sd=sd, draws=draws)
            out[26] = dataclasses.replace(out[26], coverage=coverage)
            return out

        decision = sizing.calibration_decision(
            rows(first, 0.012, 4_000), lambda laws: rows(second or 0.95, 0.006, 16_000)
        )
        return decision.confirmed, decision.refused, decision.followup

    # 0.912 + 3.56 sqrt(0.95 0.05 / 4,000) = 0.9243 lies below 0.9279; 0.918 reaches 0.9303.
    assert decide(0.912) == (["S0_r26"], ["S0_r26"], [])
    assert decide(0.918) == (["S0_r26"], [], [])
    # 0.94 is in the zone at 4,000; 0.92 on 16,000 draws reaches only 0.9261.
    assert decide(0.94, 0.92) == (["S0_r26"], ["S0_r26"], ["S0"])
    assert decide(0.94, 0.925) == (["S0_r26"], [], ["S0"])
    # Coverage has the same zone: 0.0089 to 0.0123 off 0.95 at 4,000 draws.
    off = _calibration([1.0] * 27, sd=0.012, draws=4_000)
    off[26] = dataclasses.replace(off[26], coverage=0.94)
    assert sizing.followup_laws(off) == ["S0"] and sizing.departures(off) == []
    off[26] = dataclasses.replace(off[26], coverage=0.935)
    assert sizing.followup_laws(off) == [] and sizing.departures(off) == ["S0_r26"]


def simulate_ready(
    truth: np.ndarray, rho: float, sims: int, seed: int = 20261329
) -> tuple[float, float]:
    """``(P(no refusing departure), P(a follow-up is owed))`` of the two-stage rule.

    Each row's SE-ratio and coverage readings are drawn around the truth and the coverage it
    implies, ``2 Phi(1.96 r) - 1``, with binomial-scale noise; the errors have within-law
    correlation 0.5 and within-row ratio-coverage correlation ``rho`` (the shared empirical SD
    makes it about 0.7).  The readings go through
    :func:`~tests.studies.mediation_static_sizing.calibration_decision` itself.
    """
    labels = list(study.CALIBRATION_LABELS)
    laws = [
        next(n for n in ("S_cont", "Sv", "S0", "S") if label.startswith(f"{n}_"))
        for label in labels
    ]
    index = np.array([study.CALIBRATION_LAWS.index(name) for name in laws])
    rng = np.random.default_rng(seed)
    c = sizing.C_PLAN
    coverage = 2.0 * norm.cdf(1.96 * truth) - 1.0

    def errors() -> tuple[np.ndarray, np.ndarray]:
        def pair(size: int) -> tuple[np.ndarray, np.ndarray]:
            one = rng.normal(size=size)
            return one, rho * one + math.sqrt(1.0 - rho**2) * rng.normal(size=size)

        shared, own = pair(len(study.CALIBRATION_LAWS)), pair(len(labels))
        return tuple(  # type: ignore[return-value]
            math.sqrt(0.5) * shared[k][index] + math.sqrt(0.5) * own[k] for k in (0, 1)
        )

    def pilots(ratios: np.ndarray, covers: np.ndarray, draws: int) -> list[sizing.CalibrationPilot]:
        sd = math.sqrt(c / draws)
        return [
            sizing.CalibrationPilot(laws[i], labels[i], float(r), sd, float(q), draws, c)
            for i, (r, q) in enumerate(zip(ratios, covers, strict=True))
        ]

    passed = followed = 0
    binomial = math.sqrt(0.95 * 0.05)
    for _ in range(sims):
        (ratio_one, cover_one), (ratio_more, cover_more) = errors(), errors()
        ratio_one, ratio_more = ratio_one * math.sqrt(c / 4_000), ratio_more * math.sqrt(c / 12_000)
        cover_one, cover_more = (
            cover_one * binomial / math.sqrt(4_000),
            cover_more * binomial / math.sqrt(12_000),
        )
        first = pilots(truth + ratio_one, coverage + cover_one, 4_000)
        second = pilots(
            truth + (ratio_one + 3.0 * ratio_more) / 4.0,
            coverage + (cover_one + 3.0 * cover_more) / 4.0,
            16_000,
        )
        decision = sizing.calibration_decision(first, lambda _, s=second: s)
        passed += not decision.refused
        followed += bool(decision.followup)
    return passed / sims, followed / sims


def test_ready_passes_a_clean_family_and_refuses_at_the_screen_s_rates() -> None:
    """The two-stage rule with coverage modelled, at ratio-coverage correlation 0.5.

    A clean family is never refused and owes a follow-up at the declared rate; with ``S`` iie
    alone off, the family is refused at about that row's own rate in plan 5.1's table.
    """
    iie = list(study.CALIBRATION_LABELS).index("S_iie")
    for ratio in (1.0, 0.92, 0.90):
        truth = np.ones(len(study.CALIBRATION_LABELS))
        truth[iie] = ratio
        passed, followed = simulate_ready(truth, 0.5, 10_000)
        if ratio == 1.0:
            assert passed == 1.0
            assert followed == pytest.approx(study.CALIBRATION_CLEAN_FOLLOWUP, abs=0.02)
        else:
            refused = study.CALIBRATION_SCREEN_RATES[ratio][0]
            assert 1.0 - passed == pytest.approx(refused, abs=0.03)


def test_the_screen_and_the_run_reproduce_the_plan_s_operating_characteristic() -> None:
    """Plan 5.1's table, by one row's true SE ratio, through ``calibration_decision`` itself."""
    for ratio, (refused, confirmed, suspect) in study.CALIBRATION_SCREEN_RATES.items():
        rates = sizing.screen_rates(ratio, sims=4_000)
        assert rates["refused"] == pytest.approx(refused, abs=0.02)
        assert rates["confirmed"] == pytest.approx(confirmed, abs=0.02)
        assert rates["defect_suspect"] == pytest.approx(suspect, abs=0.03)
    for ratio, (calibrated, conservative) in study.CALIBRATION_READINGS.items():
        rates = sizing.screen_rates(ratio, sims=4_000)
        assert rates["calibrated"] == pytest.approx(calibrated, abs=0.03)
        assert rates["conservative"] == pytest.approx(conservative, abs=0.03)


def test_the_refusal_region_is_the_plan_s() -> None:
    below, above, coverage = sizing.refusal_bounds(sizing.C_PLAN, study.CALIBRATION_REPLICATES)
    assert (round(below, 3), round(above, 3), round(coverage, 4)) == (0.952, 1.092, 0.9279)
    # The coverage point is where the run's exact 99% lower end reaches 0.92.
    hits = round(coverage * study.CALIBRATION_REPLICATES)
    replicates = study.CALIBRATION_REPLICATES
    assert beta_quantile(0.005, hits, replicates - hits + 1) >= 0.92
    assert beta_quantile(0.005, hits - 1, replicates - hits + 2) < 0.92
    # A row's own c widens its region, as it widens the run's interval.
    assert sizing.refusal_bounds(1.0, replicates)[0] > below


@pytest.mark.parametrize(
    ("ratio", "coverage", "reading"),
    [
        ((0.93, 1.07), (0.92, 0.98), "calibrated"),
        ((0.95, 1.05), (0.93, 0.97), "calibrated"),
        ((1.01, 1.06), (0.93, 0.97), "calibrated"),  # wholly above 1, inside the band
        ((0.94, 0.99), (0.93, 0.97), "calibrated"),  # wholly below 1, the band test holds
        ((1.0001, 1.07), (0.92, 0.99), "conservative"),  # coverage above the band
        ((1.04, 1.10), (0.94, 0.96), "conservative"),
        ((1.07, 1.12), (0.92, 0.95), "conservative"),  # lower end at 1.07
        ((1.0701, 1.12), (0.93, 0.96), "defect_suspect"),  # lower end past 1.07
        ((1.03, 1.09), (0.9199, 0.95), "defect_suspect"),  # coverage below the floor
        ((1.0, 1.09), (0.91, 0.95), "finite_sample"),  # contains 1, reaches 0.95
        ((0.92, 1.01), (0.92, 0.95), "finite_sample"),
        ((0.92, 1.01), (0.90, 0.9499), "defect_suspect"),  # does not reach 0.95
        ((0.90, 0.99), (0.93, 0.96), "defect_suspect"),  # excludes 1 below
    ],
)
def test_the_run_reads_a_gated_row_at_its_band_edges(
    ratio: tuple[float, float], coverage: tuple[float, float], reading: str
) -> None:
    assert sizing.run_reading(ratio, coverage) == reading


def _calibration_rows(family: str, cell: str, role: str, se_ratio: float, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    sd = 0.02
    return [
        properties._bias_row(
            family,
            cell,
            role,
            (("calibration", "S", "truth", r, study.N, 4_000, 0, 0),),
            0.0,
            float(rng.normal(0.0, sd)),
            se_ratio * sd,
        )
        for r in range(4_000)
    ]


def test_the_summary_reads_the_gated_rows_and_the_readings() -> None:
    """``calibration_reading`` on the gated rows only; readings get their SE-ratio intervals."""
    rows = pd.DataFrame(
        _calibration_rows("interval_calibration", "S_iie__correctly_specified", "positive", 1.0, 1)
        + _calibration_rows(
            "interval_calibration", "S_ide__correctly_specified", "positive", 1.06, 4
        )
        + _calibration_rows(study.CALIBRATION_READING, "S_iie__n_8000", "diagnostic", 1.06, 2)
    )
    summary, _ = property_verdicts.apply_shared_verdicts(
        rows, study.STUDY, rate_labels=(), efficiency_bounds=study.EFFICIENCY_BOUNDS
    )
    property_verdicts.calibration_reading_verdicts(
        summary,
        rows,
        study.STUDY,
        positive_suffix=study.POSITIVE,
        families=properties.READING_FAMILIES,
        efficiency_bounds=study.EFFICIENCY_BOUNDS,
    )
    reading = dict(zip(summary["cell"], summary["calibration_reading"], strict=True))
    assert reading["S_iie__correctly_specified"] == "calibrated"
    assert reading["S_ide__correctly_specified"] == "conservative"
    # A reading has no colour, so it carries no calibration reading.
    assert pd.isna(reading["S_iie__n_8000"])
    large = summary.loc[summary["cell"] == "S_iie__n_8000"].iloc[0]
    assert 1.0 < large["se_ratio_ci_lower"] < large["se_ratio"] < large["se_ratio_ci_upper"]
    assert np.isfinite(large["efficiency_reported_ratio"])
    gated = summary.loc[summary["cell"] == "S_iie__correctly_specified"].iloc[0]
    assert bool(gated["passed"])


def test_the_summary_reads_a_gated_row_at_its_least_favourable_split() -> None:
    """Review 6, m1: the summary passes each row's stamped lost draws to the reading.

    Two gated rows, each 7,920 survivors with 7,350 covered and an SE ratio near 1.06: with
    no lost draw the row reads conservative, and with 80 stamped it reads a defect suspect.
    """
    frames = []
    for cell, seed, lost in (("S_theta11", 6, 80), ("S_theta10", 7, 0)):
        rows = pd.DataFrame(
            _calibration_rows(
                "interval_calibration", f"{cell}__correctly_specified", "positive", 1.06, seed
            )
            * 2
        ).iloc[:7_920]
        rows = rows.assign(
            replicate=range(len(rows)),
            requested_replicates=7_920 + lost,
            failed_replicates=lost,
            covered=[1] * 7_350 + [0] * (len(rows) - 7_350),
        )
        frames.append(rows)
    rows = pd.concat(frames, ignore_index=True)
    summary, _ = property_verdicts.apply_shared_verdicts(
        rows, study.STUDY, rate_labels=(), efficiency_bounds=study.EFFICIENCY_BOUNDS
    )
    property_verdicts.calibration_reading_verdicts(
        summary, rows, study.STUDY, positive_suffix=study.POSITIVE, families=()
    )
    reading = dict(zip(summary["cell"], summary["calibration_reading"], strict=True))
    lost = summary.loc[summary["cell"] == "S_theta11__correctly_specified"].iloc[0]
    assert int(lost["failed_replicates"]) == 80 and int(lost["replicates"]) == 7_920
    assert 1.0 < lost["se_ratio_ci_lower"] <= 1.07
    assert reading["S_theta11__correctly_specified"] == "defect_suspect"
    assert reading["S_theta10__correctly_specified"] == "conservative"


def test_a_lost_draw_cannot_move_a_row_to_a_more_convenient_reading() -> None:
    """Review 5, m3: the reading is the later one over the extreme splits of the lost draws.

    On its 7,920 survivors, 7,350 covered, the row reads conservative (exact 99% lower end
    0.9202).  Had none of its 80 lost draws covered, the lower end would be 0.9106: the row
    publishes as a defect suspect, though every lost draw covering would leave it conservative.
    """
    margins = study.STUDY.margins
    ratio = property_verdicts.Interval(1.04, 1.09)  # wholly above 1, past the band

    def read(lost: int) -> str:
        return property_verdicts.least_favourable_reading(
            ratio, survivors=7_920, covered=7_350, lost=lost, margins=margins
        )

    assert read(0) == "conservative"
    assert read(80) == "defect_suspect"
    assert beta_quantile(0.005, 7_430, 8_000 - 7_430 + 1) >= 0.92  # all 80 covered


def _outcome(**changes: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "calibration_replicates": 8_000,
        "calibration_flags": [],
        "calibration_refused": [],
        "rung_owed": [],
        "calibration_owed": [],
        "over_limit": [],
        "family": sizing.FamilySize(2_000),
        "flagged": [],
    }
    return {**out, **changes}


def test_ready_refuses_until_every_pre_declaration_step_is_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(study, "DIAGNOSED", {})  # the synthetic outcome flags nothing
    pilot.ready(_outcome())
    departure = ("S", "truth", "iie")
    for changes, match in (
        ({"calibration_replicates": None}, "no calibration R"),
        ({"calibration_refused": [departure]}, "defect-suspect region"),
        ({"calibration_flags": [departure]}, "no recorded diagnosis"),
        ({"calibration_owed": ["S: the 12,000-draw follow-up is owed"]}, "calibration pilots"),
        ({"over_limit": ["S/truth"]}, "refusal limit"),
        ({"rung_owed": ["the gated n = 500 rung"]}, "engine pilot readings owed"),
        ({"flagged": [("S", "g1", "ide")]}, "no recorded diagnosis"),
    ):
        with pytest.raises(RuntimeError, match=match):
            pilot.ready(_outcome(**changes))
    monkeypatch.setattr(study, "DIAGNOSED", {("S", "g1", "ide"): "a finite-sample bias"})
    pilot.ready(_outcome(flagged=[("S", "g1", "ide")]))
    with pytest.raises(RuntimeError, match="stale"):  # the pilot no longer flags g1
        pilot.ready(_outcome())
    # A note admits a non-refusing confirmed departure, never a refusing one, and is stale
    # once the pilot no longer confirms it.
    notes = {("S", "g1", "ide"): "a finite-sample bias", departure: "an SE too large, S0 h"}
    monkeypatch.setattr(study, "DIAGNOSED", notes)
    flagged = [("S", "g1", "ide")]
    pilot.ready(_outcome(flagged=flagged, calibration_flags=[departure]))
    with pytest.raises(RuntimeError, match="defect-suspect region"):
        pilot.ready(
            _outcome(
                flagged=flagged, calibration_flags=[departure], calibration_refused=[departure]
            )
        )
    with pytest.raises(RuntimeError, match="stale"):
        pilot.ready(_outcome(flagged=flagged))
    monkeypatch.setattr(study, "DIAGNOSED", {("S", "g1", "ide"): "", departure: "noted"})
    with pytest.raises(RuntimeError, match="empty"):
        pilot.ready(_outcome(flagged=flagged, calibration_flags=[departure]))


def _robustness_table(truth_refused: int = 0) -> pd.DataFrame:
    base = {"draws": 1_000, "mean": 0.0, "difference_low": -0.05, "difference_high": 0.05}
    base |= {"limit": 0.0, "own_over_efficient": 1.0}
    return pd.DataFrame(
        [
            {**base, "law": "S", "cell": "truth", "effect": "ide", "refused": truth_refused},
            {**base, "law": "S", "cell": "g1", "effect": "ide", "refused": 0, "refused_union": 0},
        ]
    )


def _calibration_table(
    ratios: dict[str, float] | None = None,
    *,
    draws: int = 1_000,
    stage: int = 1,
    laws: Any = None,
    coverages: dict[str, float] | None = None,
    c: float = sizing.C_PLAN,
) -> pd.DataFrame:
    """Calibration rows of every label of ``laws`` (all four by default) at ``draws``."""
    sd = math.sqrt(c / draws)
    rows = []
    for name in laws or study.CALIBRATION_LAWS:
        for label in study.labels(name):
            short = label.removeprefix(f"{name}_")
            ratio = (ratios or {}).get(label, 1.0)
            coverage = (coverages or {}).get(label, 0.95)
            rows.append(
                {"law": name, "label": short, "draws": draws, "refused": 0, "se_ratio": ratio}
                | {"se_ratio_bootstrap_sd": sd, "c": c, "coverage": coverage}
                | {"stage": stage}
            )
    return pd.DataFrame(rows)


def test_classify_sees_truth_refusals_and_always_owes_the_extended_truth_pilot() -> None:
    table, engine = _robustness_table(truth_refused=10), _calibration_table()
    outcome = pilot.classify(table, engine)
    assert outcome["over_limit"] == ["S/truth"]
    assert outcome["share"] == sizing.SHARE_FLOOR  # the consistent share reads no truth cell
    assert outcome["calibration_owed"] == ["the extended truth-cell pilot of every law"]
    clean = pilot.classify(table, engine, calibration_extended=_calibration_table(draws=4_000))
    assert clean["calibration_owed"] == [] and clean["calibration_flags"] == []
    assert clean["calibration_refused"] == []
    assert clean["calibration_replicates"] == study.CALIBRATION_REPLICATES
    # A stage-1 row wholly past 1.092 is confirmed and refuses, and so does one whose coverage
    # interval lies wholly below 0.9279.
    iie = [("S", "truth", "iie")]
    far = _calibration_table({"S_iie": 1.15}, draws=4_000)
    outcome = pilot.classify(table, engine, calibration_extended=far)
    assert outcome["calibration_flags"] == outcome["calibration_refused"] == iie
    low = _calibration_table(draws=4_000, coverages={"S_iie": 0.912})
    outcome = pilot.classify(table, engine, calibration_extended=low)
    assert outcome["calibration_flags"] == outcome["calibration_refused"] == iie


def test_a_raised_r_reads_the_refusals_at_the_run_s_r() -> None:
    """At c = 1.5 the run's R is 10,000, where the region above starts at 1.1015, not 1.1053.

    A row whose family-wise lower end is 1.1031 refuses at the run's R and not at 8,000.
    """
    table, engine = _robustness_table(), _calibration_table()
    extended = _calibration_table({"S_iie": 1.172}, draws=4_000, c=1.5)
    outcome = pilot.classify(table, engine, calibration_extended=extended)
    assert outcome["calibration_replicates"] == 10_000
    assert outcome["calibration_flags"] == outcome["calibration_refused"] == [("S", "truth", "iie")]
    rows = pilot._calibration_pilots(extended)
    at_declared = sizing.calibration_decision(rows, lambda laws: [], len(rows))
    assert at_declared.confirmed == ["S_iie"] and at_declared.refused == []


def test_an_incomplete_extended_pilot_does_not_clear_the_gate() -> None:
    table, engine = _robustness_table(), _calibration_table()
    smoke = _calibration_table(draws=3)  # a --draws 3 smoke summarized into the tree
    owed = pilot.classify(table, engine, calibration_extended=smoke)["calibration_owed"]
    assert len(owed) == 4 and all("incomplete" in item for item in owed)
    missing = _calibration_table(draws=4_000)
    missing = missing[~((missing["law"] == "Sv") & (missing["label"] == "theta10"))]
    owed = pilot.classify(table, engine, calibration_extended=missing)["calibration_owed"]
    assert owed == ["Sv: the extended truth-cell pilot is incomplete"]


def test_the_follow_up_is_owed_complete_and_read_on_its_pooled_draws() -> None:
    table, engine = _robustness_table(), _calibration_table()
    first = _calibration_table({"S_iie": 1.035}, draws=4_000)  # 2.9 SD: the zone
    owed = pilot.classify(table, engine, calibration_extended=first)
    assert owed["calibration_followup"] == ["S"]
    assert owed["calibration_owed"] == ["S: the 12,000-draw follow-up is owed"]
    for ratio, flags in ((1.01, []), (1.03, [("S", "truth", "iie")])):
        second = _calibration_table({"S_iie": ratio}, draws=16_000, stage=2, laws=("S",))
        done = pilot.classify(table, engine, calibration_extended=pd.concat([first, second]))
        assert done["calibration_owed"] == [] and done["calibration_flags"] == flags
        assert done["calibration_refused"] == []
    uncalled = _calibration_table(draws=16_000, stage=2, laws=("Sv",))
    with pytest.warns(UserWarning, match="did not call for"):
        pilot.classify(table, engine, calibration_extended=pd.concat([first, uncalled]))
    short = _calibration_table({"S_iie": 1.01}, draws=9_000, stage=2, laws=("S",))
    partial = pilot.classify(table, engine, calibration_extended=pd.concat([first, short]))
    assert partial["calibration_owed"] == ["S: the 12,000-draw follow-up is owed"]


def test_the_engine_pilot_fits_and_reads_the_gated_n_500_rung(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    """Review 5, M3: the rung is fitted at n = 500 and summarized."""
    todo = pilot.tasks(3, 0, 1)
    assert [t for t in todo if t[0] == "rung"] == [("rung", "S", r) for r in range(3)]
    calls: list[tuple[int, tuple[str, ...]]] = []

    def fit_cells(name: str, cells: Any, frame: pd.DataFrame, seed: int) -> Any:
        calls.append((len(frame), tuple(cells)))
        return {"truth": {"error": "stub"}}

    monkeypatch.setattr(pilot, "fit_cells", fit_cells)
    record = pilot.one(("rung", "S", 0))
    assert record["mode"] == "rung" and calls == [(pilot.RUNG_N, ("truth",))]
    rng = np.random.default_rng(5)
    truths = study.truths("S")
    lines = []
    for replicate in range(40):
        readings = {}
        for label in study.labels("S"):
            short = label.removeprefix("S_")
            sd = study.efficient_sd(label, pilot.RUNG_N)
            value = truths[short] + rng.normal(0.0, sd)
            readings[short] = [math.exp(value) if short in law.RATIOS else value, sd]
        fits = {"truth": {"readings": readings}} if replicate else {"truth": {"error": "x"}}
        lines.append(json.dumps({"mode": "rung", "law": "S", "replicate": replicate, "fits": fits}))
    (tmp_path / "rung.jsonl").write_text("\n".join(lines) + "\n")
    table = pilot.summarize_rung([tmp_path], write=False)
    assert set(table["label"]) == {label.removeprefix("S_") for label in study.labels("S")}
    assert (table["draws"] == 39).all() and (table["refused"] == 1).all()
    assert (table["n"] == pilot.RUNG_N).all()
    iie = table.loc[table["label"] == "iie"].iloc[0]
    assert iie["se_over_efficient"] == pytest.approx(1.0)
    # classify owes the rung until it is complete, and counts its refusals.
    base, engine = _robustness_table(), _calibration_table()
    assert pilot.classify(base, engine, rung=table)["rung_owed"]
    full = table.assign(draws=pilot.PILOT_DRAWS - 10, refused=10)
    outcome = pilot.classify(base, engine, rung=full)
    assert outcome["rung_owed"] == [] and "rung S/truth n 500" in outcome["over_limit"]


def test_extended_pilot_refusals_reach_the_refusal_limit() -> None:
    table, engine = _robustness_table(), _calibration_table()
    extended = _calibration_table(draws=4_000)
    extended.loc[extended["law"] == "Sv", ["draws", "refused"]] = (3_970, 30)
    outcome = pilot.classify(table, engine, calibration_extended=extended)
    assert outcome["over_limit"] == ["calibration pilot Sv/truth stage 1"]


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


def test_every_property_group_fits_the_correctly_specified_learners(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Plan 5.3: every truth-cell fit of every group uses the correctly specified set.

    ``h`` and ``r`` are :class:`TrueLogit` and ``u`` and ``v`` :class:`TruePseudoRegression` of
    the fit's own law, so no group runs on a class that excludes the truth.  The S readings at
    n = 8000 are the only diagnostic rows these groups write.
    """
    seen: set[tuple[str, str]] = set()
    engine = law.engine

    def recording(model: law.Law, cell: str, **kwargs: Any) -> Any:
        estimator = engine(model, cell, **kwargs)
        seen.add(current)
        assert isinstance(estimator.mediated_treatment_learner, law.TrueLogit)
        assert estimator.mediated_treatment_learner.law == model.name
        intermediate = estimator.mediated_intermediate_learner
        assert intermediate is None or isinstance(intermediate, law.TrueLogit)
        assert isinstance(estimator.pseudo_learner, law.TruePseudoRegression)
        assert estimator.pseudo_learner.law == model.name
        return estimator

    monkeypatch.setattr(law, "engine", recording)
    groups = {"calibration", "rate", "type_i", "power"}
    keys = [k for k in properties.payloads(cap=1) if k[0][0] in groups]
    derived = {c for cells in properties.DERIVED_CELLS.values() for c in cells}
    for key in keys:
        current = (key[0][0], key[0][1])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            rows = properties._replication(key, properties._draw(key))
        written = {f"{row['property']}/{row['cell']}" for row in rows}
        assert written == set(properties._cells_of(key)) - derived
        for row in rows:
            if row["property"] in properties.READING_FAMILIES:
                assert row["role"] == "diagnostic" and key[0][4] == study.CALIBRATION_READING_N
            else:
                assert row["role"] in ("positive", "control")
    expected = {
        *(("calibration", name) for name in study.CALIBRATION_LAWS),
        ("rate", "S"),
        *(("type_i", name) for name in study.TYPE_I),
        *(("power", name) for name in study.POWER),
    }
    assert seen == expected


@pytest.mark.parametrize("name", ["S", "S0"])
def test_a_robustness_cell_replaces_only_its_declared_versions(name: str) -> None:
    """Impl review 7, m4: every untagged role of every cell keeps the correctly specified class.

    Each tagged role is its declared wrong version: a perturbed oracle of that version, a
    declared GLM, the intercept (``p1``) or main-effects least squares (``p2``).
    """
    model = law.LAWS[name]
    correct = law.learners(model, "truth")
    for cell in (c for c in study.CELLS[name] if c not in study.SHARED_FITS):
        out = law.learners(model, cell)
        assert set(out) == set(correct)
        tagged = {law.ROLE_KEYWORDS[law.VERSION_ROLES[tag]]: tag for tag in law.tags(cell)}
        for keyword, learner in out.items():
            if keyword not in tagged:
                assert type(learner) is type(correct[keyword]), (cell, keyword)
                assert learner.get_params() == correct[keyword].get_params(), (cell, keyword)
                if hasattr(learner, "law"):
                    assert learner.law == name
                continue
            tag = tagged[keyword]
            if tag in law.PERTURBATIONS:
                assert isinstance(learner, law.Oracle) and learner.version == tag
                assert learner.law == name
            elif tag in law.WRONG_GLMS:
                assert learner is law.WRONG_GLMS[tag]
            elif tag == "p1":
                assert isinstance(learner, law.Intercept)
            else:
                assert tag == "p2" and isinstance(learner, LinearRegression)


def test_the_true_logit_recovers_the_identity_recalibration() -> None:
    """A nonzero witness of the correct arm: on draws from the true ``h``, ``(a, b) ~ (0, 1)``.

    A feature read off the wrong nuisance would leave ``b`` far from 1.
    """
    rng = np.random.default_rng(11)
    size = 40_000
    X = np.column_stack(
        [rng.integers(0, 2, size), rng.integers(0, 2, size), rng.normal(size=(size, 3))]
    ).astype(float)
    oracle = law.Oracle("S", "h")
    y = (rng.random(size) < oracle.probability(X)).astype(float)
    fitted = law.TrueLogit("S", "h").fit(X, y)
    a, b = fitted.glm_.coef_
    assert abs(a) < 0.08 and abs(b - 1.0) < 0.08
    assert np.allclose(fitted.predict(X), fitted.predict_proba(X)[:, 1])
    wrong = law.TrueLogit("S", "g").fit(X[:, 2:], y)
    assert abs(wrong.glm_.coef_[1] - 1.0) > 0.2
    learners = law.learners(law.LAWS["S"], "truth")
    assert isinstance(learners["mediated_treatment_learner"], law.TrueLogit)
    assert isinstance(learners["mediated_intermediate_learner"], law.TrueLogit)
    assert isinstance(learners["pseudo_learner"], law.TruePseudoRegression)
    witness = law.learners(law.LAWS["S"], law.WITNESS_CELL)
    assert isinstance(witness["mediated_treatment_learner"], law.Oracle)
    assert isinstance(witness["pseudo_learner"], law.TruePseudoRegression)


def _engine_slopes(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[float]]:
    """Every fold's fitted ``b`` of ``h`` and ``r`` on one n = 2000 draw of ``S``."""
    slopes: dict[str, list[float]] = {"h": [], "r": []}
    fit = law.TrueLogit.fit

    def recording(self: law.TrueLogit, X: Any, y: Any, sample_weight: Any = None) -> Any:
        out = fit(self, X, y, sample_weight)
        slopes[self.role].append(float(self.glm_.coef_[1]))
        return out

    monkeypatch.setattr(law.TrueLogit, "fit", recording)
    model = law.LAWS["S"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        law.fit(model, model.draw(study.N, 3), "truth", seed=0)
    return slopes


def test_the_engine_s_true_logit_sees_the_true_logit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Review 5, m7: through the engine, each fold's ``h`` and ``r`` slope is near 1.

    A column permutation in the design (the mutant reads ``X`` reversed) leaves the gated arm a
    misspecified two-parameter GLM, and its slopes fall outside 0.85 to 1.15.
    """
    slopes = _engine_slopes(monkeypatch)
    for role in ("h", "r"):
        assert len(slopes[role]) >= 10
        assert all(0.85 <= b <= 1.15 for b in slopes[role]), (role, slopes[role])
    feature = law.TrueLogit._feature
    monkeypatch.setattr(
        law.TrueLogit,
        "_feature",
        lambda self, X: feature(self, np.asarray(X, dtype=float)[:, ::-1]),
    )
    mutant = _engine_slopes(monkeypatch)
    assert not all(0.85 <= b <= 1.15 for role in ("h", "r") for b in mutant[role])


def test_the_necessity_arm_follows_its_b3_row(monkeypatch: pytest.MonkeyPatch) -> None:
    assert study.necessity_effects("S") == ("ide", "iie")
    monkeypatch.setattr(study, "PILOT_READINGS", (("S", "b3", "ide"),))
    assert study.necessity_effects("S") == ("iie",)
    assert study.necessity_effects("S0") == ("nde", "nie")


def _monte_carlo_pseudo(
    model: law.Law, rows: np.ndarray, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """The engine's ``u`` and ``v`` targets averaged over simulated ``(Z, M)`` at each row.

    Independent of the quadrature of :func:`law.true_pseudo_features`: the mediators are drawn
    as :meth:`law.Law.draw` draws them.  Returns the means and their Monte Carlo SEs.
    """
    a, w1, w2, w3 = (np.repeat(rows[:, j], draws) for j in range(4))
    if model.has_z:
        z = (rng.random(a.size) < model.q1(a, w1, w3)).astype(float)
    else:
        z = np.zeros(a.size)
    m1 = (rng.random(a.size) < model.m1_one(a, z, w2)).astype(float)
    m2 = model.m2_mean(a, z, m1, w1) + rng.normal(size=a.size)
    columns = []
    for treated in (1.0, 0.0):
        one = model.b(treated, 1.0, m1, m2, w1, w2, w3)
        zero = model.b(treated, 0.0, m1, m2, w1, w2, w3)
        qt = model.q1(treated, w1, w3)
        columns += [one - zero, qt * one + (1.0 - qt) * zero] if model.has_z else [zero]
    targets = np.column_stack(columns).reshape(len(rows), draws, -1)
    return targets.mean(axis=1), targets.std(axis=1) / np.sqrt(draws)


@pytest.mark.parametrize("name", ["S", "S0"])
def test_the_true_pseudo_features_are_the_law_s_pseudo_regressions(name: str) -> None:
    """Plan 5.3: each feature is ``E[target | A, W]`` of the engine's ``u`` or ``v`` target.

    Against a Monte Carlo of the targets over simulated mediators at 40 rows, the law's own
    features agree within 4.5 Monte Carlo SE; the features of the law with ``A`` dropped from
    the mean of ``M2`` (the mutation) are far outside.
    """
    model = law.LAWS[name]
    rows = model.draw(40, 5)[["A", *law.COVARIATES]].to_numpy(dtype=float)
    mean, se = _monte_carlo_pseudo(model, rows, 100_000, np.random.default_rng(3))
    own = law.true_pseudo_features(model, rows)
    assert own.shape == mean.shape == (40, 4 if model.has_z else 2)
    assert np.max(np.abs(own - mean) / se) < 4.5
    mutant = dataclasses.replace(model, m2=(0.0, *model.m2[1:]))
    other = law.true_pseudo_features(mutant, rows)
    assert np.max(np.abs(other - mean) / se) > 50.0


@pytest.mark.parametrize(("name", "wrong"), [("S", "Sv"), ("S0", "null_iie")])
def test_the_true_pseudo_regression_contains_the_truth_and_a_wrong_class_does_not(
    name: str, wrong: str
) -> None:
    """The mutation control of the ``u`` and ``v`` class (plan 5.3).

    Fitted to each true pseudo-regression on 4,000 rows with no noise, the class recovers it to
    rounding at every row of both arms; a main-effects least squares on ``(A, W)`` and the
    class built from another law's features both miss it by more than 5e-4 somewhere.
    """
    model = law.LAWS[name]
    X = model.draw(4_000, 9)[["A", *law.COVARIATES]].to_numpy(dtype=float)
    features = law.true_pseudo_features(model, X)
    for column in features.T:
        fitted = law.TruePseudoRegression(name).fit(X, column)
        assert set(fitted.coef_) == {0.0, 1.0}
        assert np.max(np.abs(fitted.predict(X) - column)) < 1e-9
        linear = LinearRegression().fit(X, column)
        assert np.max(np.abs(linear.predict(X) - column)) > 5e-4
        other = law.TruePseudoRegression(wrong).fit(X, column)
        assert np.max(np.abs(other.predict(X) - column)) > 5e-4
    one_arm = law.TruePseudoRegression(name).fit(X[X[:, 0] == 1.0], features[X[:, 0] == 1.0, 0])
    with pytest.raises(ValueError, match="not seen"):
        one_arm.predict(X)


def test_the_pseudo_feature_cache_changes_no_value() -> None:
    model = law.LAWS["S"]
    X = model.draw(300, 4)[["A", *law.COVARIATES]].to_numpy(dtype=float)
    law._PSEUDO_CACHE.pop("S", None)
    first = law._cached_pseudo_features("S", X[:200])
    again = law._cached_pseudo_features("S", X[::-1])
    assert np.array_equal(first, law.true_pseudo_features(model, X[:200]))
    assert np.array_equal(again, law.true_pseudo_features(model, X[::-1]))
    # Impl review 7, n2: every engine starts from an empty cache, so a worker never holds
    # earlier draws' rows.
    assert law._PSEUDO_CACHE["S"]
    law.engine(model, "truth", seed=0)
    assert not law._PSEUDO_CACHE


def test_a_consistent_row_is_flagged_by_its_interval_or_its_difference() -> None:
    assert not sizing.flagged(sizing.PilotRow(("S", "g1", "ide"), 0.13, 1_000))
    assert sizing.flagged(sizing.PilotRow(("S", "g1", "ide"), 0.21, 1_000))
    assert sizing.flagged(sizing.PilotRow(("S", "g1", "ide"), 0.0, 1_000, (0.13, 0.2)))


# ----------------------------------------------------------------------------- the design


def test_the_cells_cover_the_plan_s_families() -> None:
    assert sum(len(c) for c in study.CONSISTENT.values()) == 37
    assert len(study.PROPERTY_CELLS["mediation_robustness"]) == 111 + 8
    assert len(study.PROPERTY_CELLS["interval_calibration"]) == 27 * 3
    for name in ("S", "S0"):
        assert set(study.LIMITS[name]) == set(study.MUST_FAIL[name]) | set(study.READING[name])
        assert len(set(study.CELLS[name])) == len(study.CELLS[name])
    # Every failing pair of 2.4 has a must-fail cell, or a reading cell and the exact-law pin.
    pairs = {"".join(sorted(t[0] for t in law.tags(c) if t != "L1u")) for c in study.MUST_FAIL["S"]}
    assert {"bg", "gp", "bq", "bh", "br"} <= pairs
    assert {"g1+q3", "q3+p1", "q3+L1u"} <= set(study.READING["S"])
    # q+h and q+r each have a cell whose q stays wrong after the q tilt (review 8, minor 2).
    assert {"q3+h1", "q3+r1"} <= set(study.CONSISTENT["S"])
    assert study.PROPERTY_CELLS["submodel_witness"] == ("S_iie__shipped", "S_iie__pooled")
    assert all(
        c.endswith("__correctly_specified")
        for c in study.PROPERTY_CELLS["interval_calibration"][::3]
    )
    # The readings: the nine S rows at n = 8000, and no default-library or other arm.
    assert study.PROPERTY_CELLS[study.CALIBRATION_READING] == tuple(
        f"{label}__n_8000" for label in study.labels("S")
    )
    # Every calibration reading carries its declared prediction (review 5, m2).
    assert set(study.READING_PREDICTIONS) == set(study.PROPERTY_CELLS[study.CALIBRATION_READING])
    assert all(0.85 < r < 1.15 and 0.90 < c < 0.99 for r, c in study.READING_PREDICTIONS.values())


def test_the_seeds_are_fresh_and_the_streams_distinct() -> None:
    others = [r for r in registered() if r.slug != study.SLUG]
    used = {r.seed for r in others} | {r.resampling_seed for r in others}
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
            "witness",
            "pilot",
            "calibration_pilot",
        )
        for name in ("S", "S0")
        for cell in ("truth", "g1")
    }
    assert len(seeds) == 32
    # The pilots' bootstrap roots are distinct from each other.
    tags = pilot.BOOTSTRAP_TAGS
    assert len({stream_seed(study.STUDY, tag, "S", "iie") for tag in tags}) == len(tags) == 4
    assert not set(tags) & set(study.STREAMS.values())
    assert [r.slug for r in registered()].count(study.SLUG) == 1


def test_no_pilot_draw_reuses_a_static_1_seed() -> None:
    """Plan 5.3: the fresh pilot runs under :data:`PILOT_SEED_ROOT`, not static-1's labels.

    Every sample and fit seed of every pilot mode, law and replicate differs from the seed that
    static-1's unrooted labels give the same law and replicate; so do the bootstrap roots.
    """
    assert study.PILOT_SEED_ROOT == "static-2"

    def static_1(stream: str, name: str, tag: str, replicate: int) -> tuple[int, int]:
        sample = stream_seed(study.STUDY, stream, name, tag, replicate)
        fit = stream_seed(study.STUDY, f"{stream}-fit", name, tag, replicate) % (2**31)
        return sample, fit

    draws = [
        (study.STREAMS["pilot"], name, "pilot")
        for name in (*pilot.ROBUSTNESS_LAWS, *pilot.TRUTH_ONLY_LAWS)
    ]
    draws.append((study.STREAMS["pilot"], pilot.RUNG_LAW, pilot.RUNG_TAG))
    draws += [(study.STREAMS["extended_pilot"], "S", cell) for cell in study.CELLS["S"][:3]]
    draws += [
        (study.STREAMS["calibration_pilot"], name, "truth") for name in study.CALIBRATION_LAWS
    ]
    for stream, name, tag in draws:
        for replicate in (0, 1, 999, 3_999, 15_999):
            fresh, old = (
                pilot.seeds(stream, name, tag, replicate),
                static_1(stream, name, tag, replicate),
            )
            assert fresh[0] != old[0] and fresh[1] != old[1], (stream, name, tag, replicate)
    for tag in pilot.BOOTSTRAP_TAGS:
        assert stream_seed(study.STUDY, pilot.rooted(tag), "S", "iie") != stream_seed(
            study.STUDY, tag, "S", "iie"
        )


def test_the_property_phase_refuses_until_the_family_is_sized() -> None:
    if study.CONSISTENT_REPLICATES is not None:
        assert sizing.R_FLOOR <= study.CONSISTENT_REPLICATES <= study.R_MAX
        return
    with pytest.raises(RuntimeError, match="engine pilot"):
        properties.payloads()
    # calibration, robustness, witness, rate, type I, power
    assert len(properties.payloads(cap=1)) == 4 + 51 + 1 + 3 + 2 + 2


# ----------------------------------------------------------------------------- the pilot

needs_pilot = pytest.mark.skipif(
    not pilot.PILOT_CSV.exists(), reason="the engine pilot runs on a cloud runner first"
)


@needs_pilot
def test_the_pilot_covers_every_cell_at_its_size() -> None:
    table = pd.read_csv(pilot.PILOT_CSV)
    for name in ("S", "S0"):
        cells = set(table.loc[table["law"] == name, "cell"])
        # The b3 cell's untagged plug-in arm shares its draws (targeting_necessity).
        assert cells == {"truth", *study.CELLS[name], pilot.PLUG_IN}
    assert (table["draws"] + table["refused"] == sizing.PILOT_DRAWS).all()


@pytest.mark.skipif(
    not pilot.CALIBRATION_EXTENDED_CSV.exists(), reason="the extended truth-cell pilot runs first"
)
def test_the_extended_truth_cell_pilot_covers_every_row_at_its_size() -> None:
    table = pd.read_csv(pilot.CALIBRATION_EXTENDED_CSV)
    first = table[table["stage"] == 1]
    assert len(first) == len(study.CALIBRATION_LABELS)
    assert (first["draws"] + first["refused"] == pilot.CALIBRATION_PILOT_DRAWS).all()
    second = table[table["stage"] == 2]
    assert (second["draws"] + second["refused"] == pilot.CALIBRATION_FOLLOWUP_DRAWS).all()
    for name in set(second["law"]):
        assert len(second[second["law"] == name]) == len(study.labels(name))


@needs_pilot
def test_the_declared_counts_are_the_pilot_s() -> None:
    extended = (
        pd.read_csv(pilot.CALIBRATION_EXTENDED_CSV)
        if pilot.CALIBRATION_EXTENDED_CSV.exists()
        else None
    )
    outcome = pilot.classify(calibration_extended=extended)
    pilot.ready(outcome)
    assert outcome["calibration_replicates"] == study.CALIBRATION_REPLICATES
    family = outcome["family"]
    assert family.replicates == study.CONSISTENT_REPLICATES
    read = set(family.read_by_bound) | set(family.read_by_path)
    assert read == set(study.PILOT_READINGS)
    assert set(outcome["demoted"]) == set(study.PILOT_DEMOTED)


# ----------------------------------------------------------------------------- the witness (M20)


def _witness_summary(shipped: tuple[float, float], pooled: tuple[float, float]) -> pd.DataFrame:
    rows = [
        ("S_iie__shipped", "positive", shipped),
        ("S_iie__pooled", "control", pooled),
    ]
    return pd.DataFrame(
        {
            "property": [properties.WITNESS] * 2,
            "cell": [cell for cell, _, _ in rows],
            "role": [role for _, role, _ in rows],
            "coverage_ci_lower": [low for _, _, (low, _) in rows],
            "coverage_ci_upper": [high for _, _, (_, high) in rows],
            "coverage": [(low + high) / 2.0 for _, _, (low, high) in rows],
            "replicates": [study.WITNESS_REPLICATES] * 2,
            "failed_replicates": [0.0, 0.0],
            "passed": [False, False],
            "property_passed": pd.Series([None, None], dtype=object),
        }
    )


def _witness(shipped: tuple[float, float], pooled: tuple[float, float]) -> tuple[bool, ...]:
    summary = _witness_summary(shipped, pooled)
    property_verdicts.coverage_witness_verdicts(
        summary, family=properties.WITNESS, margins=study.STUDY.margins
    )
    return (*map(bool, summary["passed"]), bool(summary["property_passed"].iloc[0]))


def test_the_witness_needs_the_shipped_arm_inside_and_the_mutation_arm_not() -> None:
    """Review 8, minor 1: one two-arm claim, read at the readings of ``remedy.md``."""
    inside, below, straddling = (0.940, 0.956), (0.896, 0.924), (0.921, 0.940)
    assert _witness(inside, below) == (True, True, True)
    # A mutation arm whose interval straddles the floor is not directional evidence, but it is
    # not inside the band either: the pair still passes.
    assert _witness(inside, (0.905, 0.925)) == (True, True, True)
    assert _witness(inside, straddling) == (True, False, False)
    assert _witness(below, (0.880, 0.900)) == (False, True, False)


def test_a_mutation_arm_above_the_shipped_arm_fails() -> None:
    """Plan 5.3: the mutation arm's coverage must also lie below the shipped arm's, so an arm
    that over-covers is not read as the mutation's failure (implementation review 3)."""
    inside = (0.940, 0.956)
    assert _witness(inside, (0.982, 0.990)) == (True, False, False)
    assert _witness(inside, (0.975, 0.985)) == (True, False, False)
    # Not inside and below: the declared reading still passes.
    assert _witness(inside, (0.896, 0.924)) == (True, True, True)


def test_a_directional_or_swapped_witness_rule_fails_the_declared_pair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The verdict's mutation controls.

    Read as a ``COVERAGE_CONTROLS`` entry (interval wholly below the floor), the pair whose
    mutation arm straddles the floor fails although the study resolves the band; with the arms'
    rules swapped, the declared readings fail too.
    """
    inside, straddle, below = (0.940, 0.956), (0.905, 0.925), (0.896, 0.918)
    assert _witness(inside, straddle)[-1]
    shipped = 'summary.loc[index, "passed"] = bool(inside if positive else not inside and below)'
    directional = (
        'summary.loc[index, "passed"] = bool(\n'
        "            inside if positive"
        ' else summary_interval(summary, index, "coverage").high < low\n'
        "        )"
    )
    with monkeypatch.context() as patch:
        mutate(
            patch,
            property_verdicts,
            property_verdicts,
            "coverage_witness_verdicts",
            [(shipped, directional)],
        )
        assert _witness(inside, below)[-1]
        assert _witness(inside, straddle) == (True, False, False)
    with monkeypatch.context() as patch:
        swapped = shipped.replace(
            "inside if positive else not inside and below", "not inside if positive else inside"
        )
        mutate(
            patch,
            property_verdicts,
            property_verdicts,
            "coverage_witness_verdicts",
            [(shipped, swapped)],
        )
        assert _witness(inside, below) == (False, False, False)
    with monkeypatch.context() as patch:
        # The comparison dropped: an over-covering mutation arm passes the pair.
        mutate(
            patch,
            property_verdicts,
            property_verdicts,
            "coverage_witness_verdicts",
            [("else not inside and below)", "else not inside)")],
        )
        assert _witness(inside, (0.982, 0.990)) == (True, True, True)
    assert _witness(inside, straddle)[-1]
    assert not _witness(inside, (0.982, 0.990))[-1]


def test_the_witness_rule_reads_each_arm_s_clause() -> None:
    rule = properties.PROPERTY_RULES[-1]
    assert rule.families == {properties.WITNESS}
    assert rule.shared == "coverage_witness_verdicts"
    summary = _witness_summary((0.940, 0.956), (0.896, 0.924))
    ctx = SimpleNamespace(
        margins=study.STUDY.margins,
        summary=summary,
        k=lambda row: int(row["failed_replicates"]),
    )
    for clause, index in zip(rule.clauses, (0, 1, 1), strict=True):
        row = summary.iloc[index]
        assert clause.applies(ctx, row)
        assert not rule.clauses[1 - index].applies(ctx, row)
        assert clause.read(ctx, row).passed  # type: ignore[arg-type]
    below = rule.clause("mutation coverage below shipped coverage")
    assert below.reads(ctx, summary.iloc[1]) == [(properties.WITNESS, "S_iie__shipped")]  # type: ignore[misc,arg-type]
    above = summary.iloc[1].copy()
    above[["coverage_ci_lower", "coverage_ci_upper", "coverage"]] = (0.982, 0.990, 0.986)
    assert not below.read(ctx, above).passed  # type: ignore[arg-type]
    assert rule.clauses[1].read(ctx, above).passed  # type: ignore[arg-type]
    lost = summary.iloc[1].copy()
    lost["replicates"], lost["failed_replicates"] = 3_990, 10.0
    candidates = below.candidates(ctx, lost)  # type: ignore[misc,arg-type]
    assert len(candidates) == 11
    assert all(judged.passed for _, judged in candidates)
    # The shipped arm's lost draws are imputed too, at both extremes of their split: the
    # control at 0.948 lies below the shipped arm only if its 40 lost draws all covered.
    near = _witness_summary((0.940, 0.956), (0.940, 0.956))
    near.loc[0, ["replicates", "failed_replicates"]] = (3_960, 40.0)
    near.loc[1, ["replicates", "failed_replicates"]] = (4_000, 0.0)
    shipped_lost = SimpleNamespace(
        margins=study.STUDY.margins, summary=near, k=lambda row: int(row["failed_replicates"])
    )
    split = below.candidates(shipped_lost, near.iloc[1])  # type: ignore[misc,arg-type]
    assert [(label, judged.passed) for label, judged in split] == [
        ("j=0 covered; shipped i=0 covered", False),
        ("j=0 covered; shipped i=40 covered", True),
    ]
    shipped_outside = summary.iloc[0].copy()
    shipped_outside["coverage_ci_lower"] = 0.91
    assert not rule.clauses[0].read(ctx, shipped_outside).passed  # type: ignore[arg-type]


def test_a_witness_draw_writes_both_arms_on_the_same_fits() -> None:
    """One ``submodel_witness`` draw: oracle ``h`` and ``r``, both arms solved, both rows written."""
    key = next(k for k in properties.payloads(cap=1) if k[0][0] == "witness")
    assert key[0][2] == law.WITNESS_CELL
    learners = law.learners(law.LAWS["S"], law.WITNESS_CELL)
    assert isinstance(learners["mediated_treatment_learner"], law.Oracle)
    assert isinstance(learners["mediated_intermediate_learner"], law.Oracle)
    assert isinstance(learners["treatment_learner"], law.Glm)
    rows = properties._replication(key, properties._draw(key))
    assert [row["cell"] for row in rows] == list(study.PROPERTY_CELLS[properties.WITNESS])
    assert [row["role"] for row in rows] == ["positive", "control"]
    assert {row["truth"] for row in rows} == {study.truths("S")["iie"]}
    shipped, pooled = (row["estimate"] for row in rows)
    assert shipped != pooled
    assert abs(shipped - pooled) < 0.02
    assert properties._cells_of(key) == [
        f"{properties.WITNESS}/{cell}" for cell in study.PROPERTY_CELLS[properties.WITNESS]
    ]


def _cost_rows(readings: dict[str, float]) -> pd.DataFrame:
    """Synthetic robustness rows whose empirical SD is ``ratio`` efficient SDs."""
    rows = []
    for cell, ratio in readings.items():
        head, effect = cell.split("__")
        name = head.split("_", 1)[0]
        rows.append(
            {
                "property": "mediation_robustness",
                "cell": cell,
                "role": "positive",
                "empirical_se": ratio * study.efficient_sd(f"{name}_{effect}"),
            }
        )
    return pd.DataFrame(rows)


def test_the_efficiency_cost_reads_the_largest_consistent_g_or_r_row_rounded_down() -> None:
    """Plan 5.3: the cost sentence takes the largest own SD / efficient SD of the g and r cells."""
    rows = _cost_rows({"S_g1+r1__iie": 1.87, "S0_g1__nie": 1.2, "S_h1__iie": 2.5, "S_b2__ide": 3.0})
    assert study.efficiency_cost(rows) == pytest.approx(1.8)
    assert "reached 1.8 times the efficient SD" in study.efficiency_cost_sentence(rows)
    # A must-fail control and a reading are not consistent cells, whatever their spread.
    control = _cost_rows({"S_g2+p1__iie": 4.0}).assign(role="control")
    assert study.efficiency_cost(pd.concat([rows, control])) == pytest.approx(1.8)
    with pytest.raises(ValueError, match="no consistent g or r row"):
        study.efficiency_cost(_cost_rows({"S_h1__iie": 1.5}))


def test_the_evidence_page_states_the_efficiency_cost_of_the_committed_run() -> None:
    """The method-evidence page carries the sentence the module generates from the run."""
    summary = pd.read_csv(study.STUDY.artifact("properties.csv"))
    page = (study.ROOT / study.STUDY.document).read_text(encoding="utf-8")
    assert study.efficiency_cost_sentence(summary) in " ".join(page.split())


#: The shared binding's tolerances (``TRUTH_BINDING_TOLERANCE`` and its absolute floor).
TRUTH_RELATIVE_TOLERANCE = 1e-12
TRUTH_ABSOLUTE_FLOOR = 1e-15


def _replicate_truths() -> pd.DataFrame:
    return pd.read_parquet(
        study.STUDY.artifact("property-replicates.parquet"), columns=["property", "cell", "truth"]
    )


def _truth_findings(rows: pd.DataFrame) -> list[str]:
    """Every committed replicate truth that is not its law's quadrature value.

    The rows are grouped by ``(property, cell)``, and each cell must carry one truth on every
    row.  A cell is ``<law>_<label>__<suffix>`` or ``<law>_<cell>__<effect>``: the label is the
    part after the law's name when the law reports it, and the suffix otherwise.  A ratio is
    read on the log scale.
    """
    truths = {name: study.truths(name) for name in law.LAWS}
    findings = []
    for (prop, cell), selected in rows.groupby(["property", "cell"], sort=True):
        distinct = selected["truth"].unique()
        if len(distinct) != 1:
            findings.append(f"{prop}/{cell} carries {len(distinct)} truths across its rows")
            continue
        head, suffix = str(cell).split("__", 1)
        name = next(
            name
            for name in sorted(law.LAWS, key=len, reverse=True)
            if head == name or head.startswith(f"{name}_")
        )
        rest = head[len(name) + 1 :]
        label = rest if rest in truths[name] else suffix
        if label not in truths[name]:
            findings.append(f"{prop}/{cell} names no parameter of law {name}")
            continue
        value = truths[name][label]
        expected = math.log(value) if label in law.RATIOS else value
        published = float(distinct[0])
        if not math.isclose(
            published, expected, rel_tol=TRUTH_RELATIVE_TOLERANCE, abs_tol=TRUTH_ABSOLUTE_FLOOR
        ):
            findings.append(f"{prop}/{cell} publishes {published!r}, law {expected!r}")
    return findings


def test_every_committed_property_truth_is_its_law_s_own() -> None:
    """Every replicate row's truth is the quadrature's, read back through the cell names.

    The shared truth-binding test reads ``dgp.truth()[estimand]``, which a mediation cell
    does not have (one robustness cell's fit writes a row for each effect), so this test binds
    the truths instead, row by row and at the shared tolerance.  The summary's rate rows (an
    SD or SE at each size) have no truth and no replicate rows.
    """
    assert _truth_findings(_replicate_truths()) == []


def test_a_perturbed_committed_truth_is_found() -> None:
    """The deliberate-mutation controls of the binding.

    One row's truth moved by 1e-9 relative splits its cell, and the whole cell moved by 1e-9
    relative is found against the law: three orders above the tolerance.
    """
    rows = _replicate_truths()
    cell = rows["cell"] == "S_iie__correctly_specified"
    one = rows.copy()
    one.loc[one.index[cell][0], "truth"] *= 1.0 + 1e-9
    assert _truth_findings(one) == [
        "interval_calibration/S_iie__correctly_specified carries 2 truths across its rows"
    ]
    whole = rows.copy()
    whole.loc[cell, "truth"] *= 1.0 + 1e-9
    moved = float(whole.loc[cell, "truth"].iloc[0])
    assert abs(moved - study.truths("S")["iie"]) > 10 * TRUTH_ABSOLUTE_FLOOR
    assert _truth_findings(whole) == [
        f"interval_calibration/S_iie__correctly_specified publishes {moved!r}, "
        f"law {study.truths('S')['iie']!r}"
    ]


@pytest.mark.parametrize("scenario", ["S", "S0"])
def test_the_static_engine_still_reproduces_the_committed_primary_fits(scenario: str) -> None:
    """The first three primary replicates of each law refit to their committed rows.

    The incremental engine shares ``_mediation_targeting.py`` with the static path, so this
    shows the static fits did not move and ``mediation-static`` needs no rerun. The tolerance
    admits rounding from floating library versions only.

    The limits of the indirect effect are the exception: its two blocks share rows, and its
    interval is a skew-widened ``t`` since X352 (``tests/canonical/recorded-before.md``). Its
    estimate and standard error are unchanged, and its interval is wider than the
    committed one, on the lower side most.
    """
    record = study.STUDY
    committed = pd.read_parquet(record.artifacts / "replicates.parquet")
    committed = committed[committed["implementation"] == record.implementation]
    columns = ["estimate", "std_error", "ci_lower", "ci_upper"]
    for replicate in range(3):
        key = (scenario, replicate, study.N)
        refit = pd.DataFrame(study._primary(record, key, study._sample(record, key)))
        expected = committed[
            (committed["scenario"] == scenario) & (committed["replicate"] == replicate)
        ]
        refit = refit.set_index("estimand").loc[expected["estimand"], columns]
        expected = expected.set_index("estimand")[columns]
        indirect = {"S": "iie", "S0": "nie"}[scenario]
        np.testing.assert_allclose(
            refit[columns[:2]].to_numpy(), expected[columns[:2]].to_numpy(), rtol=1e-9, atol=1e-12
        )
        np.testing.assert_allclose(
            refit.drop(index=indirect).to_numpy(),
            expected.drop(index=indirect).to_numpy(),
            rtol=1e-9,
            atol=1e-12,
        )
        width = [rows["ci_upper"] - rows["ci_lower"] for rows in (refit, expected)]
        assert width[0][indirect] > (1 + 1e-6) * width[1][indirect]
        lower, upper = refit.loc[indirect, ["ci_lower", "ci_upper"]]
        centre = refit.at[indirect, "estimate"]
        assert centre - lower > (1 + 1e-6) * (upper - centre)
