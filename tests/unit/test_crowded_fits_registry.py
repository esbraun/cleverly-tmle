"""The registry rows whose bias grows with the covariates over the square root of ``n`` (X328).

The ends of an omitted-variable bound, the value of the optimal rule, a tilted interval and a
global calibration test each carry a bias of second order in the nuisance errors. In standard
errors it grows as ``d / sqrt(n)``, with ``d`` the columns of a nuisance model. So each of their
rows caps ``p**2 / n`` and ``d**2 / n`` at what its own cells ran.
Each test names the rule it holds and has a control that breaks it.
"""

from __future__ import annotations

import math
import pickle
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import replace
from functools import cache
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cleverly import plotting
from cleverly.estimators import TMLE
from cleverly.interventions import LearnedRule
from cleverly.sensitivity import omitted_variable as ov
from cleverly.sensitivity.missingness import missingness_tilt
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    CROWDING_CLAUSES,
    VERDICT_EVIDENCE,
    CalibrationScope,
    FitConfiguration,
    StudiedTilts,
    VerdictEvidence,
    fit_configuration,
    plain_mismatches,
)
from tests.studies import _learned_rule_law as rule_law
from tests.studies import missingness_tilt_inference as tilt_study
from tests.studies import missingness_tilt_law as tilt_law
from tests.unit import test_learned_rule_ovb_limits_registry as learned
from tests.unit import test_sensitivity_limit_coverage_registry as in_sample

pytestmark = pytest.mark.xdist_group("crowded_fits_registry")

SQUARES = ("covariates_squared_per_row_max", "columns_squared_per_row_max")
#: Why a row that a study licenses has no cap on ``p**2 / n``, by instrument.
UNCAPPED = {
    "placebo": "an estimate over its standard error: its remainder is a product of errors",
    "negative_control_outcome": "an estimate over its standard error, as a placebo",
    "subset": "an estimate over its standard error, as a placebo",
    "evalue_limit": "a fixed function of the estimate's own interval",
    "msm_bound_limit": "its drift is outward, so the limits cover more",
    "censored_pit_local": (
        "a one-sided test of whether held-out residuals can be predicted: the estimation noise of a "
        "correct model gives nothing to predict (measured)"
    ),
    "path_step": "the same one-sided test on held-out rows (assumed from censored_pit_local)",
}


def _name(row: VerdictEvidence) -> str:
    return f"{row.instrument}-{row.rule}-{'-'.join(sorted(row.scope.methods or ()))}"


#: The rows this change caps. The bounds with no feature hold the caps of their own studies.
ROWS = [
    row
    for row in VERDICT_EVIDENCE
    if row.scope.covariates_squared_per_row_max is not None
    and row.rule not in (interpretation.PLAIN_BOUND, interpretation.PLUGIN_BOUND)
]


def _inside(scope: CalibrationScope) -> FitConfiguration:
    """A fit with no covariates that lies inside a scope on every axis."""

    def one(values: Iterable[Any] | None, default: Any = None) -> Any:
        return default if values is None else min(values, key=str)

    def middle(bounds: tuple[float, float] | None) -> float | None:
        return None if bounds is None else sum(bounds) / 2.0

    return FitConfiguration(
        method=one(scope.methods),
        estimand_kind=one(scope.estimand_kinds),
        outcome_family=one(scope.outcome_families),
        treatment_kind=one(scope.treatment_kinds),
        learners=(),
        cross_fitting=one(scope.cross_fitting),
        inference=one(scope.inference),
        known_mechanism=one(scope.known_mechanism, False),
        n=scope.n_min,
        covariates_per_row=0.0,
        min_event_count=scope.min_event_count_min,
        clusters=None,
        arms=one(scope.arms, 2),
        nodes=one(scope.nodes),
        decisions=one(scope.decisions),
        horizon=one(scope.horizons),
        survival_model=one(scope.survival_models),
        regimens=one(scope.regimens),
        procedure=one(scope.procedures),
        target=one(scope.targets),
        causes=one(scope.causes),
        variance=one(scope.variances),
        rule_learner=one(scope.rule_learners),
        weighted=one(scope.weighted, False),
        targeting=one(scope.targeting_schemes),
        strength=scope.strength_max,
        tilt=one(scope.tilts),
        level=one(scope.levels),
        observed_share=middle(scope.observed_share_range),
        ratio_route=one(scope.ratio_routes),
    )


def _at(scope: CalibrationScope, n: int, p: int, columns: float | None = None) -> FitConfiguration:
    return replace(_inside(scope), n=n, covariates_per_row=p / n, fitted_columns=columns)


# --------------------------------------------------------------------------------- the registry


def test_the_change_caps_the_rows_it_names() -> None:
    found: dict[str, int] = {}
    for row in ROWS:
        found[row.instrument] = found.get(row.instrument, 0) + 1
    assert found == {
        "ovb_limit": 13,
        "missingness_tilt_interval": 17,
        "censored_pit": 2,
        "path_pit": 4,
    }


def _unexplained(
    rows: Iterable[VerdictEvidence], reasons: Iterable[str]
) -> tuple[set[str], set[str]]:
    """The instruments with an uncapped row and no reason, and the reasons that explain none."""
    uncapped = {
        row.instrument
        for row in rows
        if not row.exact
        and row.scope.covariates_squared_per_row_max is None
        and row.scope.n_max is None
    }
    return uncapped - set(reasons), set(reasons) - uncapped


def test_every_row_without_a_cap_has_a_reason() -> None:
    assert _unexplained(VERDICT_EVIDENCE, UNCAPPED) == (set(), set())
    # An instrument with a reason has no capped row, so its reason speaks for all of them.
    assert not {row.instrument for row in ROWS} & set(UNCAPPED)
    # Controls: a missing reason, a stale one, and a row that lost its cap.
    fewer = {name: text for name, text in UNCAPPED.items() if name != "msm_bound_limit"}
    assert _unexplained(VERDICT_EVIDENCE, fewer) == ({"msm_bound_limit"}, set())
    assert _unexplained(VERDICT_EVIDENCE, {**UNCAPPED, "ovb_limit": ""}) == (set(), {"ovb_limit"})
    bare = replace(ROWS[0], scope=replace(ROWS[0].scope, covariates_squared_per_row_max=None))
    assert _unexplained([*VERDICT_EVIDENCE, bare], UNCAPPED) == ({ROWS[0].instrument}, set())


def test_every_row_that_caps_its_covariates_caps_its_columns() -> None:
    """A row without the second cap would cover any number of products of a few covariates."""
    assert [_name(row) for row in ROWS if row.scope.columns_squared_per_row_max is None] == []


@pytest.mark.parametrize("row", ROWS, ids=_name)
def test_a_fit_with_many_columns_is_past_that_cap_alone(row: VerdictEvidence) -> None:
    """The covariates of the row's cells, and models with many products of them (X344)."""
    scope = row.scope
    cap = scope.columns_squared_per_row_max
    assert cap is not None
    held = math.floor(math.sqrt(cap * scope.n_min) + 1e-9)
    for columns, licensed in ((None, True), (float(held), True), (held + 1.0, False)):
        assert scope.covers(_at(scope, scope.n_min, 0, columns)) == licensed
    for columns in (held + 1.0, math.inf):
        fit = _at(scope, scope.n_min, 0, columns)
        assert len(scope.mismatches(fit)) == len(plain_mismatches(scope, fit)) == 1
        # Control: without the cap the row covers it.
        assert replace(scope, columns_squared_per_row_max=None).covers(fit)


@pytest.mark.parametrize("row", ROWS, ids=_name)
def test_a_crowded_fit_is_past_that_cap_alone(row: VerdictEvidence) -> None:
    """Twenty covariates pass ``p / n`` at a large ``n``, and not ``p**2 / n``."""
    scope = row.scope
    assert scope.covariates_per_row_max is not None
    assert scope.covariates_squared_per_row_max is not None
    n = max(scope.n_min, math.ceil(20 / scope.covariates_per_row_max))
    fit = _at(scope, n, 20)
    assert [text.rsplit(" ", 1)[0] for text in scope.mismatches(fit)] == [
        "squared covariates per row"
    ]
    assert plain_mismatches(scope, fit) == ["more covariates for this number of rows than studied"]
    # Control: without the cap the row covers it.
    assert replace(scope, covariates_squared_per_row_max=None).covers(fit)


def _boundary(cap: float, n_min: int) -> Iterator[tuple[int, int]]:
    """Every ``(n, k)`` with ``k**2 / n`` equal to the cap, for ``n`` up to 100,000 rows."""
    for k in range(1, 100):
        n = round(k**2 / cap)
        if n_min <= n <= 100_000 and math.isclose(k**2 / n, cap, rel_tol=1e-12):
            yield n, k


@pytest.mark.parametrize("axis", SQUARES)
def test_the_boundary_is_covered_and_one_step_past_it_is_not(axis: str) -> None:
    """The caps are closed, and rounding of ``(p / n)**2 * n`` moves no fit across them."""
    slack = 0
    for row in ROWS:
        scope, cap = row.scope, getattr(row.scope, axis)
        if cap is None:
            continue
        pairs = list(_boundary(cap, scope.n_min))
        assert pairs, _name(row)
        for n, k in pairs:
            if axis == SQUARES[0]:
                at, past = _at(scope, n, k), _at(scope, n, k + 1)
                slack += interpretation._covariates_squared_per_row(at) > cap
            else:
                at, past = _at(scope, n, 0, float(k)), _at(scope, n, 0, float(k + 1))
            assert scope.mismatches(at) == [], (_name(row), n, k)
            assert plain_mismatches(scope, at) == []
            assert not scope.covers(past), (_name(row), n, k)
    if axis == SQUARES[0]:
        assert slack, "no pair rounds past its cap, so the slack has no witness"


@pytest.mark.parametrize("row", ROWS, ids=_name)
def test_a_square_one_rounding_step_above_the_column_cap_is_inside(
    row: VerdictEvidence, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No integer pair on some of the caps rounds above them, so this gives the slack its witness."""
    scope, cap = row.scope, row.scope.columns_squared_per_row_max
    assert cap is not None
    fit = _at(scope, scope.n_min, 0, 1.0)
    monkeypatch.setattr(
        interpretation, "_columns_squared_per_row", lambda fit: math.nextafter(cap, math.inf)
    )
    assert scope.mismatches(fit) == [] == plain_mismatches(scope, fit)
    # Mutation control: a comparison with no slack refuses it.
    monkeypatch.setattr(interpretation, "exceeds_studied", lambda value, limit: value > limit)
    assert len(scope.mismatches(fit)) == len(plain_mismatches(scope, fit)) == 1


def test_the_survival_calibration_page_states_the_boundary() -> None:
    """The page gives 25 covariates at 20,000 rows, where ``p / n`` alone admits 80."""
    rows = [row for row in ROWS if row.instrument == "censored_pit"]
    assert len(rows) == 2
    for row in rows:
        assert row.scope.covers(_at(row.scope, 20_000, 25))
        assert not row.scope.covers(_at(row.scope, 20_000, 26))


def test_the_cells_of_the_strata_law_need_the_slack(monkeypatch: pytest.MonkeyPatch) -> None:
    (row,) = [row for row in ROWS if row.rule == "learned_rule+fold_evaluated_strata"]
    cell = _at(row.scope, 2000, 3, 9.0)
    assert row.scope.covers(cell)
    monkeypatch.setattr(interpretation, "exceeds_studied", lambda value, limit: value > limit)
    assert row.scope.mismatches(cell) == ["squared covariates per row 0.0045"]


# ----------------------------------------------------------------- the caps are those of the cells


@cache
def _tilt_fit(scenario: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        frame = tilt_study.draw_scenario(scenario, _tilt_size(scenario), 0)[0]
        return tilt_study.fit(frame, scenario)


@cache
def _tilt_size(scenario: str) -> int:
    """The rows of a scenario's committed cells."""
    table = pd.read_csv(tilt_study.STUDY.artifacts / "summary.csv")
    (size,) = set(table.loc[table["scenario"] == scenario, "n"])
    return int(size)


def _recorded_sizes(row: VerdictEvidence) -> set[int]:
    """The rows of the committed cells that a coverage row's caps are read from."""
    if row.instrument == "missingness_tilt_interval":
        return {_tilt_size(cell.split("/")[1]) for cell in row.cells if cell.startswith("primary/")}
    study, cells = (
        (learned.study.STUDY, learned._cited(row))
        if row in learned._rows()
        else (in_sample.ovb_study.STUDY, in_sample._cited(row).cells)
    )
    table = pd.read_csv(study.artifacts / "properties.csv")
    return set(table.loc[(table["property"] + "/" + table["cell"]).isin(cells), "n"].astype(int))


def _fits(row: VerdictEvidence) -> list[FitConfiguration]:
    """What a declared fit of each cell of a row records."""
    if row.instrument == "missingness_tilt_interval":
        names = {tuple(cell.split("/")[1:]) for cell in row.cells if cell.startswith("primary/")}
        return [
            fit_configuration(_tilt_fit(scenario), estimand.split("[gamma")[0])
            for scenario, estimand in sorted(names)
        ]
    if row in learned._rows():
        return [learned._configuration(*cell) for cell in learned._cells(row)]
    shipped = in_sample._shipped(in_sample._cited(row).study)
    labels = {
        cell.split("/", 1)[1].split("__")[0].rsplit("_", 1)[0]
        for cell in in_sample._cited(row).cells
    }
    return [shipped[label] for label in sorted(labels)]


def _measured(fits: list[FitConfiguration]) -> tuple[float, float]:
    return (
        max(fit.covariates_per_row**2 * fit.n for fit in fits),
        max((fit.fitted_columns or 0.0) ** 2 / fit.n for fit in fits),
    )


@pytest.mark.parametrize(
    "row", [row for row in ROWS if row.instrument not in ("censored_pit", "path_pit")], ids=_name
)
def test_each_cap_is_the_largest_of_its_cells(row: VerdictEvidence) -> None:
    """The coverage rows have no size and power cells, so containment does not read them.

    The calibration tests hold the caps of the other rows in their own modules.
    """
    fits, scope = _fits(row), row.scope
    assert fits
    largest = _measured(fits)
    for axis, value in zip(SQUARES, largest, strict=True):
        cap = getattr(scope, axis)
        assert cap == pytest.approx(value, rel=1e-9), axis
        assert cap * 1.01 != pytest.approx(value, rel=1e-9), "a cap raised by 1% must fail"
    assert scope.covariates_per_row_max == pytest.approx(
        max(fit.covariates_per_row for fit in fits), rel=1e-12
    )
    # Each fit is at the size of its committed cell, and the smallest of those is the row's floor.
    assert {fit.n for fit in fits} == _recorded_sizes(row)
    assert min(fit.n for fit in fits) == scope.n_min
    for fit in fits:
        found = scope.mismatches(fit)
        assert not [text for text in found if "per row" in text], found


def test_control_the_larger_cells_alone_do_not_support_the_caps() -> None:
    """At 4,000 rows the same models are a quarter as crowded, so those cells carry no such cap."""
    (row,) = [
        row
        for row in ROWS
        if row.rule == "contrast" and row.instrument == "missingness_tilt_interval"
    ]
    (record,) = row.studies
    cells = tuple(cell for cell in record.cells if "/in_sample_4k/" in cell)
    alone = replace(row, studies=(replace(record, cells=cells),))
    assert cells and _recorded_sizes(alone) == {4000}
    largest = _measured(_fits(alone))
    assert largest == pytest.approx((0.001, 0.00625))
    assert largest[0] < row.scope.covariates_squared_per_row_max
    assert largest[1] < row.scope.columns_squared_per_row_max


# ----------------------------------------------------------------------------- the tilt, end to end


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=np.inf, solver="newton-cholesky", max_iter=200)


def _boosting() -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(max_iter=20, max_leaf_nodes=4, random_state=0)


@cache
def _tilted(
    covariates: int, folds: int = 10, products: bool = False, boosted: str | None = None
) -> Any:
    """A cross-fitted ATE at n = 5,000 on the tilt study's law, with noise covariates.

    ``boosted`` names the one model that boosting fits.
    """
    n = 5_000
    frame = tilt_law.sample(n, 328)
    names = [f"X{index}" for index in range(covariates - 2)]
    noise = np.random.default_rng(328).normal(size=(n, len(names)))
    frame = pd.concat([frame, pd.DataFrame(noise, columns=names)], axis=1)
    outcome: Any = _logistic()
    if products:
        # Two covariates at degree 4 give 14 terms, and the treatment 9 products with those of
        # degree 3 or less. A power of a binary treatment repeats it, so 23 columns count.
        outcome = make_pipeline(PolynomialFeatures(4, include_bias=False), LogisticRegression())
    learners = {
        "outcome_learner": outcome,
        "treatment_learner": _logistic(),
        "missingness_learner": _logistic(),
    }
    if boosted is not None:
        learners[boosted] = _boosting()
    estimator = TMLE(estimands=("ate",), n_folds=folds, random_state=0, **learners)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(
            frame, outcome="Y", treatment="A", covariates=["W1", "W2", *names], delta="Delta"
        ).single()
    assert fit["ate"].support.label == "supported"
    return fit


def _warned(tilt: Any) -> list[str]:
    return [item.code for item in tilt.summary().notes if item.kind == "warning"]


def _uncapped(monkeypatch: pytest.MonkeyPatch, *axes: str) -> None:
    """Drop caps from every row of the registry."""
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        tuple(
            replace(row, scope=replace(row.scope, **dict.fromkeys(axes))) if row in ROWS else row
            for row in VERDICT_EVIDENCE
        ),
    )


@pytest.mark.parametrize(
    ("fit", "axis", "cause"),
    [
        ({"covariates": 10}, SQUARES[0], "covariates"),
        ({"covariates": 2, "products": True}, SQUARES[1], "columns"),
    ],
    ids=["covariates", "columns"],
)
def test_a_crowded_tilt_says_so_in_the_summary_and_the_figure(
    fit: dict[str, Any], axis: str, cause: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _warned(missingness_tilt(_tilted(2), [1.0])) == []
    recorded = fit_configuration(_tilted(**fit), "ate").fitted_columns
    assert recorded == (23.0 if fit.get("products") else 10.0)
    tilt = missingness_tilt(_tilted(**fit), [1.0])
    assert tilt.descriptive == (("ate", 1.0),)
    assert _warned(tilt) == ["tilt_descriptive_crowding"]
    text = tilt.summary().note("tilt_descriptive_crowding").text
    assert CROWDING_CLAUSES[cause] in text
    figure = tilt.plot(estimand="ate")
    assert text in plotting.notes(figure)
    plt.close(figure)
    # The other causes print beside it, and never instead of it.
    beside = missingness_tilt(_tilted(**fit), [5.0])
    assert _warned(beside) == ["tilt_descriptive_crowding", "tilt_descriptive_gamma"]
    copied = pickle.loads(pickle.dumps(tilt))
    assert (copied.studied, copied.readings) == (tilt.studied, tilt.readings)
    # Control: that cap alone withdraws the interval.
    _uncapped(monkeypatch, axis)
    assert missingness_tilt(_tilted(**fit), [1.0]).descriptive == ()


@pytest.mark.parametrize(("fitted", "later", "columns"), [(4, 1, 23.0), (1, 4, 2.0)])
def test_a_learner_changed_after_the_fit_changes_no_reading(
    fitted: int, later: int, columns: float
) -> None:
    """The result keeps its own copy of the pipeline, and the count that the fit recorded."""
    learner = make_pipeline(
        PolynomialFeatures(fitted, include_bias=False), LogisticRegression(max_iter=1000)
    )
    estimator = TMLE(
        estimands=("ate",),
        outcome_learner=learner,
        treatment_learner=_logistic(),
        missingness_learner=_logistic(),
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(
            tilt_law.sample(5_000, 328),
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            delta="Delta",
        ).single()
    before = missingness_tilt(fit, [1.0]).readings
    assert before[0][2].licensed == (fitted == 1)
    learner.set_params(polynomialfeatures__degree=later)
    kept = fit.estimator.outcome_learner
    assert kept is not learner
    assert kept.get_params()["polynomialfeatures__degree"] == fitted
    # A user may change the result's own learner, to refit it on purpose.
    kept.set_params(polynomialfeatures__degree=later)
    fit.assessment_cache.clear()
    for result in (fit, pickle.loads(pickle.dumps(fit))):
        assert fit_configuration(result, "ate").fitted_columns == columns
        assert missingness_tilt(result, [1.0]).readings == before


def _reads(monkeypatch: pytest.MonkeyPatch, instrument: str, models: set[str] | None) -> None:
    """Mutation: the counted rows of one instrument ask for a count of these models instead."""
    counted = None if models is None else frozenset(models)
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        tuple(
            replace(row, scope=replace(row.scope, counted_models=counted))
            if row.instrument == instrument and row.scope.counted_models is not None
            else row
            for row in VERDICT_EVIDENCE
        ),
    )


def test_a_tilt_needs_a_column_count_for_its_outcome_model_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The remainder squares the error of that model; the other two enter through products (X341)."""
    fits = {
        name: _tilted(2, boosted=f"{name}_learner")
        for name in ("outcome", "treatment", "missingness")
    }

    def descriptive() -> set[str]:
        return {name for name, fit in fits.items() if missingness_tilt(fit, [1.0]).descriptive}

    assert descriptive() == {"outcome"}
    tilt = missingness_tilt(fits["outcome"], [1.0])
    assert _warned(tilt) == ["tilt_descriptive_crowding"]
    text = tilt.summary().note("tilt_descriptive_crowding").text
    assert text == (
        "No validation study licenses the interval off a gamma of zero for ate: the outcome model "
        "has no column count to check, as with a tree, a forest, boosting, isotonic calibration or "
        "the default library. "
        "This can add a bias that a tilted interval leaves out, so read those rows as descriptive."
    )
    # Mutation controls: a row that reads another model, and one that reads none.
    with monkeypatch.context() as patch:
        _reads(patch, "missingness_tilt_interval", {"treatment"})
        assert descriptive() == {"treatment"}
    _reads(monkeypatch, "missingness_tilt_interval", None)
    assert descriptive() == set()


def test_the_covariates_are_no_cause_where_another_axis_differs() -> None:
    """Twenty folds have no row, so a fit with ten covariates gets the general note."""
    tilt = missingness_tilt(_tilted(10, folds=20), [1.0])
    assert tilt.studied == () and _warned(tilt) == ["limits_descriptive"]


def _tipping_detail(result: Any) -> tuple[float, str]:
    null = float(result["ate"].psi) - 0.03
    arguments = {
        "estimand": "ate",
        "null_hypothesis": null,
        "search": (-1.0, 2.0),
        "use_ci": True,
    }
    result.assessment_cache.clear()
    crossing = result.sensitivity.tipping_gamma(
        "ate", null_hypothesis=null, search=(-1.0, 2.0), use_ci=True
    )
    report = result.sensitivity.run_all(
        include_retargets=True, arguments={"tipping_gamma": arguments}
    )
    return crossing, report["tipping_gamma"].detail


def test_the_tipping_row_names_the_covariates(monkeypatch: pytest.MonkeyPatch) -> None:
    few, many = _tipping_detail(_tilted(2)), _tipping_detail(_tilted(10))
    for crossing, _ in (few, many):
        assert crossing is not None and crossing != 0.0
    assert "descriptive" not in few[1]
    assert CROWDING_CLAUSES["covariates"] in many[1]
    flexible = _tipping_detail(_tilted(2, boosted="outcome_learner"))[1]
    assert CROWDING_CLAUSES["flexible_outcome"] in flexible
    _uncapped(monkeypatch, SQUARES[0])
    assert "descriptive" not in _tipping_detail(_tilted(10))[1]
    _tilted(10).assessment_cache.clear()


# --------------------------------------------------------------- the optimal rule, end to end

OPTIMAL = "ey_optimal_rule[learned rule]"


@cache
def _optimal(covariates: int, products: bool = False, boosted: bool = False) -> Any:
    """The value of the optimal rule at n = 8,000 on the study's law, with noise covariates.

    No fit of that value reads ``supported`` (X331), and the label alone would make every limit
    descriptive. The estimate is relabeled ``supported``, so the caps alone decide.
    """
    n = 8_000
    frame = rule_law.draw("non_exceptional", n, 328)
    names = [f"X{index}" for index in range(covariates - 2)]
    noise = np.random.default_rng(328).normal(size=(n, len(names)))
    frame = pd.concat([frame, pd.DataFrame(noise, columns=names)], axis=1)
    g = rule_law.g0(frame["W1"].to_numpy(), frame["W2"].to_numpy())
    outcome: Any = _boosting() if boosted else _logistic()
    if products:
        # Four covariates and the treatment: 15 columns, 14 without the treatment.
        outcome = make_pipeline(
            PolynomialFeatures(2, interaction_only=True, include_bias=False), _logistic()
        )
    estimator = TMLE(
        learned_rule=LearnedRule(),
        n_folds=10,
        cv_evaluation=True,
        g_bounds="auto",
        estimands=["ey_optimal_rule"],
        outcome_learner=outcome,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2", *names],
            treatment_probabilities=np.column_stack([1 - g, g]),
        ).single()
    estimate = fit[OPTIMAL]
    assert estimate.support.label == "experimental"
    reading = ov.omitted_variable_bounds(fit, OPTIMAL).limit_reading
    assert reading is not None and not reading.licensed
    fit.assessment_cache.clear()
    supported = replace(estimate, support=replace(estimate.support, label="supported", reason=""))
    return replace(fit, estimates={**fit.estimates, OPTIMAL: supported})


def _optimal_licences(fit: Any) -> tuple[bool, ...]:
    """The limits, and the robustness value on either side of the estimate."""
    bound = ov.omitted_variable_bounds(fit, OPTIMAL)
    assert bound.limit_reading is not None
    psi = float(fit[OPTIMAL].psi)
    values = [
        ov.robustness_value(fit, OPTIMAL, null_hypothesis=psi + shift)["limit_licensed"]
        for shift in (-0.05, 0.05)
    ]
    return (bound.limit_reading.licensed, *values)


def test_the_optimal_rule_needs_few_covariates_for_its_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _optimal_licences(_optimal(4)) == (True, True, True)
    assert _optimal_licences(_optimal(5)) == (False, False, False)
    assert _optimal_licences(_optimal(4, products=True)) == (False, False, False)
    reading = ov.omitted_variable_bounds(_optimal(5), OPTIMAL).limit_reading
    assert CROWDING_CLAUSES["covariates"] in reading.sentence
    copied = pickle.loads(pickle.dumps(_optimal(5)))
    assert ov.omitted_variable_bounds(copied, OPTIMAL).limit_reading == reading
    # Controls: each cap alone withdraws its fit.
    with monkeypatch.context() as patch:
        _uncapped(patch, SQUARES[0])
        assert _optimal_licences(_optimal(5)) == (True, True, True)
        assert _optimal_licences(_optimal(4, products=True)) == (False, False, False)
    _uncapped(monkeypatch, SQUARES[1])
    assert _optimal_licences(_optimal(4, products=True)) == (True, True, True)
    assert _optimal_licences(_optimal(5)) == (False, False, False)


def test_the_optimal_rule_needs_a_column_count_for_its_outcome_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The regret of the learned rule follows the error of that model where the rule switches."""
    fit = _optimal(2, boosted=True)
    assert _optimal_licences(fit) == (False, False, False)
    reading = ov.omitted_variable_bounds(fit, OPTIMAL).limit_reading
    assert reading.causes == interpretation.LimitCauses(crowding="flexible_outcome")
    # Mutation control: the models that the other bounds name.
    _reads(monkeypatch, "ovb_limit", {"treatment"})
    assert _optimal_licences(fit) == (True, True, True)


@pytest.mark.parametrize(
    ("width", "crowding", "stated"),
    [
        (None, "columns", "columns"),
        ("wide", "columns", None),
        ("unread", "uncounted", None),
        ("unread", "flexible_outcome", None),
        ("wide", "covariates", "covariates"),
    ],
)
def test_a_width_hides_the_columns_and_not_the_covariates(
    width: Any, crowding: Any, stated: str | None
) -> None:
    """The width already says that a model has too many columns."""
    studied = StudiedTilts((-1.0, 1.0), (0.95,), True, width, crowding)
    causes = studied.causes((1.0,), 0.95)
    assert (causes.width, causes.crowding) == (width, stated)


def test_a_capped_row_says_which_models_it_leaves_out() -> None:
    """A sentence that covers another learner names the columns that its cap refuses."""
    for row in ROWS:
        # The calibration tests ask for no count: the covariate caps answer for a tree there.
        interval = row.instrument in ("ovb_limit", "missingness_tilt_interval")
        assert (row.scope.counted_models is not None) == interval, _name(row)
        # A node of a panel can take a tree, which has no count, and its row covers it.
        panel = row.scope.methods == {"LTMLE"}
        assert ("on covariates alone" in row.sentence) == panel, _name(row)
        unread = "cleverly cannot read is not" if panel else "cannot be counted is not"
        assert unread in row.sentence, _name(row)
        inside = _inside(row.scope)
        assert row.scope.covers(replace(inside, fitted_columns=None)), _name(row)
        assert not row.scope.covers(replace(inside, fitted_columns=math.inf)), _name(row)
