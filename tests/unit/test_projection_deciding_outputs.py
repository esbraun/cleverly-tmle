"""What the diagnostics, bounds and plots read on a projection that few rows decide (X319).

``test_projection_deciding_units.py`` holds the estimates themselves and the fits these tests
share.
"""

from __future__ import annotations

import importlib
import re
from dataclasses import replace
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, MSMProjection, PointTreatment, RegimeMean
from cleverly._inference_status import DECIDING_ROWS_NOTE, status_record
from cleverly._summary import vocabulary
from cleverly._summary._effect_curve import coefficients_by_count
from cleverly._support import Classification, Support, experimental_for, registered_rows
from cleverly.bases import Linear, Modifiers
from cleverly.effect_modification import EffectModification
from cleverly.estimators import DRTMLE, TMLE
from cleverly.exceptions import CapabilityError, DataWarning
from cleverly.inference import influence as influence_module
from cleverly.inference._projection_leverage import (
    UNESTIMABLE_SHARE,
    DecidingCombination,
    DecidingDesign,
    ScorePiece,
    correct,
    pooled_covariance,
)
from cleverly.inference.influence import deciding_reference, sparse_rows_note
from cleverly.interventions import Static
from cleverly.longitudinal.estimator import _warn_parameter_statuses
from cleverly.msm import working_model_means
from cleverly.plotting import _core, curve, forest, influence, notes
from cleverly.sensitivity import (
    marginal_sensitivity_bounds,
    omitted_variable_bounds,
    truncation_curve,
)
from tests.unit.test_projection_deciding_units import (
    ONE,
    ROWS,
    V,
    X,
    dose_frame,
    draw,
    fit,
    level_basis,
    working_model,
)

LONE = (9,)
THIN_LEVEL = "ate[V=1.0]"


@pytest.fixture(scope="module")
def thin() -> Any:
    return fit(draw())


@pytest.fixture(scope="module")
def withheld() -> Any:
    """``V`` is 1 on one row, so its coefficient has no interval."""
    return fit(draw(LONE))


@pytest.fixture(autouse=True)
def _closed_figures() -> Any:
    yield
    plt.close("all")


# ------------------------------------------------------------------------ the thresholds


@pytest.mark.parametrize(
    ("units", "status", "df"),
    [
        (2.99, "few_deciding_units_plugin", None),
        (3.01, None, 2.01),
        (39.4, None, 38.4),
        (39.6, None, None),
    ],
)
def test_the_reference_changes_at_three_and_at_forty_units(
    units: float, status: str | None, df: float | None
) -> None:
    class Part:
        deciding_df = units - 1.0

    found = deciding_reference([Part(), Part()])  # type: ignore[list-item]
    assert found[0] == status
    assert found[1] is None if df is None else found[1] == pytest.approx(df)


class _Design:
    """A design whose combination has a given unestimable share and 11 deciding units."""

    def __init__(self, share: float) -> None:
        self.share = share

    def unestimable_shares(self, coefficients: np.ndarray) -> np.ndarray:
        return np.array([self.share])

    def silent_shares(self, coefficients: np.ndarray) -> np.ndarray:
        return np.zeros(1)

    def withheld(self, coefficients: np.ndarray, silent: np.ndarray) -> np.ndarray:
        return DecidingDesign.withheld(self, coefficients, silent)  # type: ignore[arg-type]

    def deciding_dfs(self, coefficients: np.ndarray) -> np.ndarray:
        return np.array([10.0])


def test_the_share_rule_reads_both_sides_of_its_bound() -> None:
    def df(share: float) -> float:
        design: Any = _Design(share)
        return DecidingCombination(design, np.ones(1)).deciding_df

    assert df(UNESTIMABLE_SHARE * 0.99) == 10.0
    assert df(UNESTIMABLE_SHARE * 1.01) == 0.0


@pytest.mark.parametrize(("cross_fitted", "floor"), [(True, 24), (False, 40)])
def test_the_label_changes_at_the_floor_of_the_fit(cross_fitted: bool, floor: int) -> None:
    """Equal rows with a balanced sign: the count is a little under their number."""

    def count(rows: int) -> tuple[float, bool]:
        level = np.zeros((ROWS, 1, 1))
        level[:rows, 0, 0] = np.tile([1.0, -1.0], rows)[:rows]
        piece = ScorePiece(
            level,
            np.ones((ROWS, 1)),
            np.ones((ROWS, 1)),
            np.zeros((ROWS, 1)),
            pooled_covariance(np.ones((ROWS, 1)), np.ones((ROWS, 1)), np.ones(ROWS)),
            np.eye(1),
        )
        design = correct([piece], np.eye(1), ROWS, cross_fitted=cross_fitted).design
        part = DecidingCombination(design, np.ones(1))
        return part.row_count, part.sparse

    counts = {rows: count(rows) for rows in (floor - 2, floor + 2)}
    assert counts[floor - 2][0] < floor <= counts[floor + 2][0]
    assert counts[floor - 2][1] and not counts[floor + 2][1]


def test_one_rare_event_moves_no_deciding_df() -> None:
    """An event at a fitted 0.0001 has a squared residual 10,000 times its variance."""
    rng = np.random.default_rng(5)
    mean = np.where(np.arange(ROWS) < 30, 1e-4, rng.uniform(0.2, 0.8, ROWS))
    design = np.column_stack([np.ones(ROWS), np.arange(ROWS) < 30, rng.normal(size=ROWS)])
    events = (rng.uniform(size=ROWS) < mean).astype(float)
    events[:30] = 0.0
    spread = np.sqrt(mean * (1.0 - mean))[:, None]
    other = rng.normal(scale=0.3, size=(ROWS, 1))

    def dfs(outcome: np.ndarray, *, own: bool) -> np.ndarray:
        residual = (outcome - mean)[:, None]
        piece = ScorePiece(
            design[:, None, :],
            np.ones((ROWS, 1)),
            spread**2,
            residual,
            pooled_covariance(residual, np.ones((ROWS, 1)), np.ones(ROWS), spread=spread, unit=own),
            np.eye(3),
        )
        # A second piece, because the scale of a lone piece cancels from its counts.
        second = ScorePiece(
            np.abs(design[:, None, :]) ** 1.5,
            np.ones((ROWS, 1)),
            np.ones((ROWS, 1)),
            other,
            pooled_covariance(other, np.ones((ROWS, 1)), np.ones(ROWS)),
            np.eye(3),
        )
        jacobian = design.T @ design / ROWS
        return np.asarray(correct([piece, second], jacobian, ROWS).design.deciding_dfs(np.eye(3)))

    rare = events.copy()
    rare[0] = 1.0
    np.testing.assert_allclose(dfs(rare, own=True), dfs(events, own=True), rtol=0.01)
    # Control: with its scale read from the standardized residuals the one event moves the counts.
    assert np.abs(dfs(rare, own=False) / dfs(events, own=False) - 1.0).max() > 0.01


# ------------------------------------------------------------ what a saturated model says


def test_a_saturated_projection_is_the_two_stratum_effects() -> None:
    """The values agree. The references do not, because the two estimates count other rows.

    The projection has one contrast column, which pools the arms, and reads a t reference for the
    rows that decide it. The stratum effect counts the rows of each arm, is labelled when an arm
    holds few, and keeps the normal reference.
    """
    frame = draw(tuple(range(0, 60, 3)))
    model = fit(frame, ("V",))
    level = model.contrast(lambda t: t[0] + t[1], [V, ONE])
    strata = (
        TMLE(
            estimands=("ate",),
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(tol=1e-10, max_iter=1000),
            n_folds=5,
            q_bounds=(-12.0, 14.0),
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W", "X", "V"], strata=["V"])
        .single()
    )
    one, zero = strata.estimates[THIN_LEVEL], strata.estimates["ate[V=0.0]"]
    assert level.psi == pytest.approx(one.psi, abs=0.02 * one.std_error)
    assert model.estimates[ONE].psi == pytest.approx(zero.psi, abs=0.02 * zero.std_error)
    assert level.std_error == pytest.approx(one.std_error, rel=0.1)
    assert level.inference == one.inference == "sparse_arm_plugin"
    assert 16.0 < level.stamped_df < 19.0 and one.stamped_df is None


# --------------------------------------------------------------- the corrections of DR-TMLE


def test_the_mechanism_corrections_are_small_beside_the_priced_pieces(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reduced corrections enter unpriced. With a declared mechanism they are a small part.

    ``correct`` takes them as ``fixed``, so they change no deciding count.
    """
    seen: list[np.ndarray] = []
    shipped = influence_module.correct

    def spy(*args: Any, **settings: Any) -> Any:
        seen.append(settings["fixed"])
        return shipped(*args, **settings)

    monkeypatch.setattr(influence_module, "correct", spy)
    frame = draw(tuple(range(0, ROWS, 3)))
    frame["p0"], frame["p1"] = 0.5, 0.5
    result = (
        DRTMLE(
            outcome_learner=LinearRegression(),
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(),
            guard=("Q", "g"),
            cross_fit=False,
            random_state=0,
            effect_modification=EffectModification(
                Linear(["V", "X"]), Modifiers(["V", "X"]), "difference"
            ),
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W", "X", "V"],
            treatment_probabilities={0: "p0", 1: "p1"},
        )
        .single()
    )
    (fixed,) = [value for value in seen if value is not None]
    assert np.abs(fixed).max() > 0.0
    for column, name in enumerate((ONE, V, X)):
        assert np.std(fixed[:, column]) < 0.35 * np.std(result.estimates[name].influence_curve)


# --------------------------------------------------------------- sensitivity and the sweep


def test_a_zero_strength_confounder_gives_the_reported_interval() -> None:
    result = working_model(draw())
    estimate = result.estimates["msm[V]"]
    assert estimate.stamped_df is not None and estimate.stamped_df < 8.0
    # The bound's two one-sided limits at level 0.975 are the ends of the 95% interval.
    bound = omitted_variable_bounds(result, estimand="msm[V]", cf_y=0.0, cf_d=0.0, level=0.975)
    np.testing.assert_allclose([bound._ci_lower, bound._ci_upper], estimate.ci, rtol=1e-9)
    normal = replace(estimate, deciding_df=None).ci
    assert normal[1] - normal[0] < 0.8 * (bound._ci_upper - bound._ci_lower)


def test_the_marginal_bounds_refuse_a_projection(thin: Any) -> None:
    with pytest.raises(CapabilityError, match="bounds arm means and their difference"):
        marginal_sensitivity_bounds(thin, estimand=V, gamma=1.5)


def test_a_truncation_sweep_recomputes_what_decides_each_row(thin: Any, withheld: Any) -> None:
    sweep = truncation_curve(thin)
    fitted = sweep[sweep["is_fitted_bound"]].set_index("estimand")
    for name, estimate in thin.estimates.items():
        found = fitted.loc[name, ["ci_lower", "ci_upper"]].to_numpy(dtype=float)
        np.testing.assert_allclose(found, estimate.ci, rtol=1e-6)
    held = truncation_curve(withheld)
    rows = held[held["estimand"] == V]
    assert np.isfinite(rows["psi"]).all() and rows["ci_lower"].isna().all()
    assert np.isfinite(held.loc[held["estimand"] == X, "ci_lower"]).all()


def test_the_score_check_reads_the_equation_the_fit_solved(thin: Any) -> None:
    """The correction moves the mean of a curve, which the score offset takes out again."""
    estimate = thin.estimates[V]
    assert abs(estimate.score) < 1e-8
    assert abs(float(np.mean(estimate.influence_curve))) > 1e-6


def test_a_refit_gives_the_same_fit(thin: Any) -> None:
    again = fit(draw())
    pd.testing.assert_frame_equal(again.to_frame(), thin.to_frame())


# --------------------------------------------------------------------------------- plots


def _drawn(figure: Any, gid: str) -> int:
    """The finite artists that a figure's first axes draws under ``gid``."""
    axis = figure.axes[0]
    found = 0
    for item in (*axis.lines, *axis.collections):
        if item.get_gid() != gid:
            continue
        paths = [item.get_path()] if hasattr(item, "get_path") else item.get_paths()
        found += sum(path.vertices.size > 0 and np.isfinite(path.vertices).all() for path in paths)
    return found


def test_a_withheld_coefficient_draws_as_a_point(thin: Any, withheld: Any) -> None:
    intervals = [_drawn(forest(result), _core.GID_INTERVAL) for result in (thin, withheld)]
    points = [_drawn(forest(result), _core.GID_POINT) for result in (thin, withheld)]
    assert intervals == [3, 2] and points == [3, 3]
    assert influence(thin) is not None and influence(withheld) is not None


def test_the_effect_curve_draws_a_thin_and_a_withheld_point(thin: Any, withheld: Any) -> None:
    for result, level, drawn in ((thin, 1.0, True), (withheld, 0.0, True), (withheld, 1.0, False)):
        effect = result.effect_curve()
        grid = pd.DataFrame({"V": np.full(3, level), "X": [-0.5, 0.0, 0.5]})
        frame = effect.predict(grid, interval=True)
        assert np.isfinite(frame["ci_lower"]).all() == drawn
        figure = effect.plot(modifier="X", at={"V": level})
        assert _drawn(figure, "cleverly-curve") == 1
        assert bool(_drawn(figure, _core.GID_INTERVAL)) == drawn
        said = " ".join(notes(figure))
        assert ("Fewer than 40 rows decide the curve at X from" in said) == (level and drawn)
        assert ("No interval is drawn at X from" in said) == (not drawn)
        assert ("although the fit holds more, or one of them" in said) == (not drawn)


def test_a_curve_reports_what_its_few_rows_withhold(thin: Any, withheld: Any) -> None:
    grid = pd.DataFrame({"V": [0.0, 0.0, 1.0], "X": [0.0, 0.5, 0.0]})
    curve = thin.effect_curve(grid=grid)
    assert curve.band is None
    printed = curve.summary()
    assert printed.note("curve_no_band").text == curve.band_reason
    assert "the coefficient of V" in printed.note("curve_few_units").text
    assert "another kind of interval" not in str(printed)
    assert any(curve.band_reason in line for line in notes(curve.plot(modifier="X", at={"V": 0})))
    lone = thin.effect_curve(grid=grid.iloc[2:])
    assert "every grid point" in lone.band_reason and "Leave such" not in lone.band_reason

    # A coefficient without an interval makes the curve experimental on a row that a study covers.
    curve = withheld.effect_curve()
    assert curve.status == "experimental"
    assert "fewer than 3 units decide it" in curve.status_reason
    printed = curve.summary()
    assert "the coefficient of V" in printed.note("curve_withheld").text
    (row,) = [line for line in str(printed).splitlines() if line.strip().startswith("V ")]
    assert row.split()[-1] == "-"
    with pytest.raises(CapabilityError, match=r"reads the withheld cate_projection\[V\]"):
        withheld.heterogeneity_test()


def test_a_supported_row_is_not_supported_with_a_withheld_coefficient() -> None:
    """The curve takes the label of a coefficient's interval and not of its point estimate."""
    from tests.unit import test_projection_deciding_units as units

    result = units.fit(units.draw((2,)), ("V", "X"))
    supported = Support("supported", "A study covers it.", ("study",), row="R")
    estimates = {name: replace(e, support=supported) for name, e in result.estimates.items()}
    assert replace(result, estimates=estimates).effect_curve().status == "experimental"


def _tails(seed: int) -> Any:
    """The curve over one modifier with heavy tails, so that few rows decide both of its ends."""
    frame = draw(rows=100)
    frame["X"] = np.random.default_rng(seed).standard_t(1.5, 100)
    return fit(frame, ("X",)).effect_curve()


def test_the_plot_names_each_end_that_few_rows_decide() -> None:
    curve = _tails(3)
    said = " ".join(notes(curve.plot(modifier="X")))
    for words, column in (("rows decide the curve at X", "few"), ("is drawn at X", "gone")):
        found = re.search(rf"{words} from (\S+) to (\S+) and from (\S+) to (\S+)\. ", said)
        assert found is not None, said
        ends = [float(end) for end in found.groups()]
        pad = 0.35 * (ends[2] - ends[1])  # wider than one step of the grid
        read = curve.model.references({"X": np.linspace(ends[1] + pad, ends[2] - pad, 5)})
        assert not (np.isfinite(read.df) if column == "few" else read.withheld).any()


def test_the_plot_draws_the_interval_that_predict_returns() -> None:
    """One coefficient is withheld and few rows decide the other, but not every point."""
    curve = _tails(3)
    assert curve.inference_status == "few_deciding_units_plugin"
    assert curve.model.inference == "influence_curve"
    assert np.isfinite(curve.predict({"X": [0.0]}, interval=True)["ci_lower"][0])
    figure = curve.plot(modifier="X")
    assert _drawn(figure, _core.GID_INTERVAL)
    assert not any("No interval is drawn. " in line for line in notes(figure))


def test_a_curve_that_few_rows_decide_keeps_the_reason_of_its_fit() -> None:
    curve = fit(draw((3,), rows=36), ("X",), cross_fit=False).effect_curve()
    assert coefficients_by_count(curve.model) == (["(intercept)", "X"], [])
    printed = curve.summary()
    assert "No validation study covers" in printed.note("curve_experimental").text
    assert "holds more" not in printed.note("curve_few_units").text


def test_the_note_on_the_t_reference_names_rows_or_clusters(thin: Any) -> None:
    assert thin.summary().note("t_reference").text == DECIDING_ROWS_NOTE
    clustered = fit(draw(), cluster="C").summary().note("t_reference").text
    assert clustered == vocabulary.NOTE_TEXTS["t_reference"].format(threshold=40)


def test_a_curve_names_its_thin_coefficient_and_not_the_fit(thin: Any) -> None:
    supported = Support("supported", "A study covers it.", ("study",), row="R")
    few = experimental_for(supported, sparse_rows_note(thin.estimates[V].deciding))
    estimates = {
        name: replace(estimate, support=few if name == V else supported)
        for name, estimate in thin.estimates.items()
    }
    curve = replace(thin, estimates=estimates).effect_curve()
    assert curve.status == "experimental"
    printed = curve.summary()
    assert "curve_experimental" not in printed.note_codes
    assert "the coefficient of V" in printed.note("curve_few_units").text
    for level, subject in ((1.0, "the curve at X from"), (0.0, "the coefficient of V")):
        said = notes(curve.plot(modifier="X", at={"V": level}))
        assert any(f"rows decide {subject}" in line for line in said)
        assert not any("other outcome types" in line for line in said)


def test_the_longitudinal_warning_names_the_status_and_its_alternative(withheld: Any) -> None:
    record = status_record("few_deciding_units_plugin")
    with pytest.warns(DataWarning) as caught:
        _warn_parameter_statuses(withheld.estimates)
    (text,) = [str(item.message) for item in caught]
    assert V in text and X not in text
    assert record.reason in text and text.endswith(record.alternative)
    assert "constant_node" not in text and "horizons" not in text


def test_an_unsolved_node_score_keeps_the_t_reference_of_each_estimate(
    thin: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The longitudinal fit stamps its estimates again once it has read its score equations."""
    module = importlib.import_module("cleverly.longitudinal.estimator")
    scores = importlib.import_module("cleverly.validation.longitudinal")
    failed = scores.LongitudinalScoreRow(
        regimen=ONE,
        cause=None,
        horizon=None,
        time=1,
        component=None,
        kind="solver",
        score=0.2,
        relative_score=0.1,
        converged=False,
        passed=False,
        n_iter=1,
        failure="A score is unsolved.",
    )
    check = scores.LongitudinalScoreDiagnostics(rows=(failed,), tolerance=0.01)
    monkeypatch.setattr(scores, "_fitted_scores", lambda *args, **settings: check)
    monkeypatch.setattr(module, "floor_reason", lambda check: None)
    monkeypatch.setattr(module, "longitudinal_score_reason", lambda check: "A score is unsolved.")
    row = next(row for row in registered_rows() if row.id == "G01")
    # About 31 rows decide this one: enough for no label, and it still reads a t reference.
    some = replace(thin.estimates[ONE], deciding_df=30.0)
    # A draw is not labelled for its few rows yet: the report is, after the median.
    own = replace(thin.estimates[V], inference="influence_curve")
    pair = replace(thin.estimates[X], components=(own, some))
    given = thin.estimates | {X: pair, ONE: some, V: own}
    _, _, stamped = module._with_score_verdict(
        Classification(row.key, row=row), "tmle", None, None, None, (), given, policy=False
    )
    parts = dict(zip((V, ONE), stamped[X].components, strict=True))
    for name, estimate in [*stamped.items(), *parts.items()]:
        reason = estimate.support.reason
        assert "A score is unsolved." in reason
        assert any(c.code == "not_solved" and c.count == 0.1 for c in estimate.cautions)
        assert ("Student t" in reason) == (name != X)
        assert "inverse-propensity" not in reason


def test_the_working_model_curve_draws_a_withheld_level_as_a_point() -> None:
    study = CausalStudy(
        dose_frame(2), design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    )
    settings = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(),
        "cross_fit": False,
        "q_bounds": (-12.0, 14.0),
        "random_state": 0,
    }
    regimes = tuple(Static(float(level), name=f"a{level}") for level in range(3))
    means = study.identify(RegimeMean(regimes)).estimate(**settings)
    model = study.identify(MSMProjection(level_basis())).estimate(**settings)
    fitted = working_model_means(model)
    assert np.isnan(fitted.lower[2]) and np.isfinite(fitted.lower[:2]).all()
    # No coefficient is withheld, so the reason comes from the level.
    assert all(estimate.supplies_inference for estimate in model.estimates.values())

    figure = curve(means, msm=model)
    reported = sum(estimate.supplies_inference for estimate in means.estimates.values())
    assert _drawn(figure, _core.GID_POINT) == 6
    assert _drawn(figure, _core.GID_INTERVAL) == reported + 2
    reason = status_record("few_deciding_units_plugin").plain_reason
    assert any(reason in line for line in notes(figure))
