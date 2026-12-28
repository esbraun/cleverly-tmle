"""The columns that hazard, node and dose models build, as a fit counts and records them (X344).

A global calibration test of a survival curve and the bound of a dose shift each carry a bias that
grows with the columns of a model over the square root of ``n``. Their registry rows cap
``d**2 / n``, and these tests hold the count ``d`` to the models that the fits really ran.
"""

from __future__ import annotations

import itertools
import math
import warnings
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import (
    PolynomialFeatures,
    PowerTransformer,
    QuantileTransformer,
    SplineTransformer,
    StandardScaler,
)

import cleverly
from cleverly._design_width import _countable, hazard_columns, model_columns, node_columns
from cleverly.data.causal_data import CausalData
from cleverly.datasets import make_longitudinal_survival
from cleverly.estimators import TMLE
from cleverly.interventions import JointPolicy, Shift
from cleverly.learners import SuperLearner
from cleverly.longitudinal import LTMLE
from cleverly.sensitivity.omitted_variable import omitted_variable_bounds
from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard, StratifiedNelsonAalen
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.cox import default_library
from cleverly.survival.diagnostics import censored_pit
from cleverly.validation._interpretation import (
    VERDICT_EVIDENCE,
    censored_pit_configuration,
    fit_configuration,
    path_calibration_configuration,
    resolve,
)
from tests.studies import longitudinal_calibration as path_study
from tests.studies import survival_calibration_continuous as pit_study

pytestmark = pytest.mark.xdist_group("model_columns")

TERMS = ("treatment", "main", "interaction")


def _quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


@contextmanager
def _designs(cls: Any) -> Iterator[list[np.ndarray]]:
    """The designs that every ``fit`` of ``cls`` reads inside the block."""
    seen: list[np.ndarray] = []
    original = cls.fit

    def fit(self: Any, X: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(np.asarray(X, dtype=float).copy())
        return original(self, X, *args, **kwargs)

    cls.fit = fit
    try:
        yield seen
    finally:
        cls.fit = original


@contextmanager
def _cox_widths() -> Iterator[list[int]]:
    """The coefficients of every Cox model fitted inside the block, less the treatment's."""
    seen: list[int] = []
    original = CoxHazard._fit_standardized  # the one fit behind every entry point

    def fit(self: Any, *args: Any, **kwargs: Any) -> Any:
        fitted = original(self, *args, **kwargs)
        seen.append(int(np.size(fitted.center_)) - 1)
        return fitted

    CoxHazard._fit_standardized = fit  # type: ignore[method-assign]
    try:
        yield seen
    finally:
        CoxHazard._fit_standardized = original  # type: ignore[method-assign]


# ---------------------------------------------------------------------- the two Cox estimators


@cache
def _survival_frame(covariates: int, n: int = 240) -> pd.DataFrame:
    rng = np.random.default_rng([344, covariates])
    W = rng.normal(size=(n, covariates))
    A = rng.integers(2, size=n)
    event = rng.exponential(np.exp(-0.3 * W[:, 0] + 0.2 * A))
    censored = rng.exponential(1.5, size=n)
    names = [f"W{index}" for index in range(covariates)]
    return pd.DataFrame(W, columns=names).assign(
        A=A, time=np.minimum(event, censored), event=(event <= censored).astype(int)
    )


def _survival_fit(covariates: int, hazard: Any, censoring: Any, folds: int = 2) -> Any:
    frame = _survival_frame(covariates)
    estimator = ContinuousSurvivalTMLE(
        (0.8,),
        hazard_library=hazard,
        censoring_library=censoring,
        treatment_learner=LogisticRegression(),
        cross_fit=True,
        n_folds=folds,
        random_state=0,
    )
    return _quiet(
        lambda: estimator.fit(
            frame,
            time="time",
            event="event",
            treatment="A",
            baseline=[name for name in frame if name.startswith("W")],
        )
    )


@pytest.mark.parametrize("covariates", [1, 2, 3, 4, 5])
def test_the_count_of_a_cox_member_is_its_coefficients(covariates: int) -> None:
    frame = _survival_frame(covariates)
    X = frame[["A", *(name for name in frame if name.startswith("W"))]].to_numpy(dtype=float)
    built = []
    for terms in TERMS:
        with _cox_widths() as widths:
            CoxHazard(terms, penalty=0.1).fit(X, frame["time"], frame["event"])  # type: ignore[arg-type]
        built.append(hazard_columns([CoxHazard(terms)], covariates))  # type: ignore[arg-type]
        assert [built[-1]] == widths
    assert built == [0, covariates, 2 * covariates]
    # A library counts its widest member, whatever its order.
    assert hazard_columns(default_library(), covariates) == 2 * covariates
    assert hazard_columns(default_library()[::-1], covariates) == 2 * covariates


def test_a_survival_fit_records_the_widest_model_of_each_library() -> None:
    with _cox_widths() as widths:
        fit = _survival_fit(3, None, None)
    assert fit.record.hazard_columns == fit.record.censoring_columns == max(widths) == 6
    fit = _survival_fit(3, [CoxHazard("main")], [CoxHazard("treatment")])
    assert (fit.record.hazard_columns, fit.record.censoring_columns) == (3, 0)


@cache
def _visits() -> pd.DataFrame:
    frame: pd.DataFrame = path_study.draw("CT", 400, 7).frame
    return frame


def _visit_fit(**libraries: Any) -> Any:
    """The nuisance fits of a continuous-time longitudinal fit, as a result-shaped object."""
    original = path_study.ct_estimator

    def estimator(cell: Any, seed: int) -> Any:
        built = original(cell, seed)
        built.n_folds = 2
        for name, library in libraries.items():
            setattr(built, name, tuple(library))
        return built

    path_study.ct_estimator = estimator
    try:
        return path_study.ct_fit(path_study.CELLS["CF1"], _visits(), 3)
    finally:
        path_study.ct_estimator = original


@pytest.mark.parametrize("terms", TERMS)
def test_a_visit_fit_records_the_columns_of_its_models(terms: Any) -> None:
    """Three covariates, and four columns that the models read of the visits."""
    with _cox_widths() as widths:
        fit = _visit_fit(
            hazard_library=[CoxHazard(terms)],
            censoring_library=[CoxHazard(terms)],
            visit_library=[CoxHazard("treatment")],
        )
    assert fit.record.hazard_columns == fit.record.censoring_columns == max(widths)
    assert max(widths) == {"treatment": 0, "main": 7, "interaction": 14}[terms]


def test_the_full_visit_fit_records_the_same_columns() -> None:
    cell = path_study.CELLS["CF1"]
    estimator = path_study.ct_estimator(cell, 3)
    estimator.n_folds = 2
    estimator.censoring_library = default_library()
    fit = _quiet(lambda: estimator.fit(_visits(), **path_study.laws.CT_COLUMNS))
    assert (fit.record.hazard_columns, fit.record.censoring_columns) == (7, 14)


# --------------------------------------------------------------------- classes of other origins


class NarrowerCox(CoxHazard):
    """A subclass, whose fit may differ from its parent's."""


class Declared(CoxHazard):
    """A user's class that says how many columns it builds."""

    def __init__(self, columns: Callable[[int], int]) -> None:
        super().__init__("main")
        self.columns = columns

    def cleverly_design_columns(self, inputs: int) -> int:
        return self.columns(inputs)


class Undeclared:
    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> Undeclared:
        return self


class Broken(Declared):
    def cleverly_design_columns(self, inputs: int) -> int:
        raise RuntimeError("no count")


@pytest.mark.parametrize(
    ("member", "count"),
    [
        (StratifiedNelsonAalen(by=(0,)), 0),
        (StratifiedNelsonAalen(by=(0, 1)), math.inf),
        (StratifiedNelsonAalen(by=(1,)), math.inf),
        (NarrowerCox("main"), math.inf),
        (Undeclared(), math.inf),
        (Broken(int), math.inf),
        # The declaration gives the columns for the treatment and four covariates, and for the four
        # covariates alone. Inputs and squares: 5 and 5 less 1, against 4 and 4.
        (Declared(lambda inputs: 2 * inputs), 9),
        # The covariates and all products of two inputs.
        (Declared(lambda inputs: inputs * (inputs + 1) // 2), 14),
        # No column of the treatment's own to leave out: the count without the treatment governs.
        (Declared(lambda inputs: 12), 12),
    ],
    ids=[
        "strata of the treatment",
        "strata of a covariate too",
        "strata of a covariate",
        "subclass",
        "unknown class",
        "broken declaration",
        "squares",
        "products",
        "no treatment column",
    ],
)
def test_a_class_counts_only_what_it_states(member: Any, count: float) -> None:
    assert hazard_columns([member], 4) == count
    # One unread member makes the library unread, and a narrow one never hides a wide one.
    assert hazard_columns([CoxHazard("main"), member], 4) == max(4, count)


def test_an_empty_library_reads_infinite() -> None:
    assert hazard_columns([], 4) == math.inf


# ---------------------------------------------------------------------------------- the panel


def _products(degree: int = 2, *, squares: bool = False) -> Any:
    return make_pipeline(
        PolynomialFeatures(degree, interaction_only=not squares, include_bias=False),
        StandardScaler(),
        LogisticRegression(max_iter=500),
    )


@cache
def _panel() -> Any:
    return path_study.draw("LD", 500, 23)


def _panel_fit(settings: dict[str, Any]) -> Any:
    estimator = path_study.ltmle(path_study.CELLS["LF1"], 3)
    estimator.n_folds = 2
    for name, value in settings.items():
        setattr(estimator, name, value)
    drawn = _panel()
    return _quiet(lambda: estimator.fit(drawn.frame, **drawn.columns))


def _widest(designs: Sequence[np.ndarray]) -> int:
    return max(np.linalg.matrix_rank(design) for design in designs)


def test_a_panel_fit_records_the_widest_node() -> None:
    """The last node reads all seven covariates, and the first one two of them."""
    with _designs(LogisticRegression) as designs:
        fit = _panel_fit({})
    # The treatment's own column is one of each design's.
    assert fit.config.hazard_columns == fit.config.censoring_columns == _widest(designs) - 1 == 7
    data = fit.data
    assert data.history_width(1, include_current=True) - 1 == 2


def test_a_panel_fit_counts_products_in_the_model_that_builds_them() -> None:
    with _designs(LogisticRegression) as designs:
        fit = _panel_fit({"censoring_learner": _products()})
    assert (fit.config.hazard_columns, fit.config.censoring_columns) == (7, 28 + 7)
    # The scaled columns are centred, so their rank counts no intercept.
    assert _widest([design for design in designs if design.shape[1] > 8]) - 1 == 28 + 7


def test_a_square_of_the_treatment_adds_no_column() -> None:
    """It repeats the indicator of a treatment that is decided once."""
    with _designs(LogisticRegression) as designs:
        fit = _panel_fit({"outcome_learner": _products(squares=True)})
    assert fit.config.hazard_columns == 28 + 7 + 7
    assert _widest([design for design in designs if design.shape[1] > 8]) - 1 == 28 + 7 + 7


def test_a_second_decision_counts_the_columns_beside_both_treatments() -> None:
    """The last node reads three covariates and two treatments, and their ten products."""
    frame, _ = make_longitudinal_survival(500, seed=1)
    estimator: Any = LTMLE(
        {"always": 1, "never": 0},
        outcome_learner=_products(),
        treatment_learner=_logistic(),
        censoring_learner=_logistic(),
        pseudo_learner=LinearRegression(),
        survival_model="hazard",
        targeting="one_step",
        n_folds=2,
        random_state=0,
    )
    with _designs(LogisticRegression) as designs:
        fit = _quiet(
            lambda: estimator.fit(
                frame,
                outcome=["Y1", "Y2"],
                treatment=["A1", "A2"],
                baseline=["W1", "W2"],
                time_varying=[[], ["L2"]],
                censoring=["C1", "C2"],
            )
        )
    assert (fit.config.hazard_columns, fit.config.censoring_columns) == (5 + 10 - 2, 3)
    assert _widest(designs) - 2 == 5 + 10 - 2


@pytest.mark.parametrize(("degree", "columns"), [(1, 3), (2, 9)])
def test_a_pooled_fit_counts_the_time_of_the_node(degree: int, columns: int) -> None:
    drawn = path_study.draw("LT1", 500, 5)
    estimator = path_study.ltmle(path_study.CELLS["LF1"], 3)
    estimator.n_folds, estimator.pseudo_learner = 2, None
    estimator.hazard_pooling, estimator.outcome_learner = "pooled", _products(degree)
    data = path_study.LongitudinalData.from_time_to_event(drawn.frame, **drawn.columns)
    with _designs(LogisticRegression) as designs:
        fit = _quiet(lambda: estimator.fit(data))
    assert fit.config.hazard_columns == _widest(designs) - 1 == columns


def test_a_panel_that_cannot_be_read_is_infinite() -> None:
    assert node_columns(LogisticRegression(), object()) == math.inf


def test_a_repeated_panel_fit_with_no_censoring_learner_stays_licensed() -> None:
    """Its first split is read, and the treatment learner that fits its censoring is counted."""
    settings = {"n_folds": 10, "repeats": 2, "censoring_learner": None}
    fit = _panel_fit(settings)
    assert len(fit.repeats) == 2
    for name, clock in survival_diagnostics._path_clocks(fit).items():
        read = path_calibration_configuration(fit, clock, step=False)
        assert read.fitted_columns == 7
        # The fit is small for its speed. At the size of the study's cells it is inside the row.
        at = replace(read, n=2_000, covariates_per_row=7 / 2_000)
        (row,) = [
            row
            for row in VERDICT_EVIDENCE
            if (row.instrument, row.rule) == ("path_pit", name) and row.scope.methods == {"LTMLE"}
        ]
        assert row.scope.mismatches(at) == []
        assert not row.scope.covers(replace(at, fitted_columns=8.0))


def test_an_unset_censoring_learner_reads_the_treatment_learner() -> None:
    data = _panel_fit({}).data
    estimator = path_study.ltmle(path_study.CELLS["LF1"], 3)
    estimator.censoring_learner, estimator.treatment_learner = None, _products()
    assert estimator._curve_columns(data) == (7, 35)
    estimator.outcome_learner = RandomForestClassifier()
    assert estimator._curve_columns(data) == (None, 35)
    estimator.joint_learner = object()
    assert estimator._curve_columns(data) == (math.inf, math.inf)


@pytest.mark.parametrize(
    "learner",
    [
        make_pipeline(ColumnTransformer([("a", "passthrough", [0])]), LogisticRegression()),
        Undeclared(),
    ],
    ids=["column transformer", "unknown class"],
)
def test_a_node_learner_that_cannot_be_read_is_infinite(learner: Any) -> None:
    assert node_columns(learner, _panel_fit({}).data) == math.inf


def test_a_collaborative_or_iterated_fit_reads_infinite() -> None:
    drawn = path_study.draw("LT1", 300, 5)
    cell = path_study.CELLS["LF6"]
    fit = _quiet(
        lambda: path_study.ltmle(cell, 3).fit(
            path_study.LongitudinalData.from_time_to_event(drawn.frame, **drawn.columns)
        )
    )
    assert (fit.config.hazard_columns, fit.config.censoring_columns) == (math.inf, math.inf)
    iterated = _panel_fit({"survival_model": "iterated_mean", "targeting": "iterative"})
    assert iterated.config.hazard_columns == iterated.config.censoring_columns == "unread"
    clock = survival_diagnostics._path_clocks(iterated)["censoring"]
    read = path_calibration_configuration(iterated, clock, step=False)
    assert read.fitted_columns == math.inf


# ----------------------------------------------------------------------------- one clock at a time


def _clock_columns(fit: Any) -> dict[str, float | None]:
    if hasattr(fit.record, "clocks"):
        clocks = survival_diagnostics._path_clocks(fit)
        return {
            name: path_calibration_configuration(fit, clock, step=False).fitted_columns
            for name, clock in clocks.items()
        }
    return {
        curve: censored_pit_configuration(fit, curve).fitted_columns
        for curve in ("survival", "censoring")
    }


def test_each_clock_reads_the_columns_of_its_own_library() -> None:
    wide, narrow = [CoxHazard("interaction")], [CoxHazard("main")]
    assert _clock_columns(_survival_fit(3, narrow, wide)) == {"survival": 3, "censoring": 6}
    assert _clock_columns(_survival_fit(3, wide, narrow)) == {"survival": 6, "censoring": 3}
    fit = _visit_fit(hazard_library=narrow, censoring_library=narrow, visit_library=wide)
    assert _clock_columns(fit) == {"survival": 7, "censoring": 7, "visit": None}
    fit = _visit_fit(hazard_library=narrow, censoring_library=wide, visit_library=narrow)
    assert _clock_columns(fit) == {"survival": 7, "censoring": 14, "visit": None}


def test_the_record_outlives_a_changed_learner(tmp_path: Path) -> None:
    """The predictions of a result are those of the fit, whatever happens to its learners later."""
    fit = _survival_fit(3, [CoxHazard("main")], [CoxHazard("main")])
    before = censored_pit(fit)
    for library in (fit.estimator.hazard_library, fit.estimator.censoring_library):
        library[0].terms = "interaction"
    assert hazard_columns(fit.estimator.hazard_library, 3) == 6
    path = tmp_path / "fit.cleverly"
    fit.save(path)
    for result in (fit, cleverly.load(path)):
        assert _clock_columns(result) == {"survival": 3, "censoring": 3}
        assert censored_pit(result) == before


class CosineCox(BaseEstimator):
    """Main terms of the treatment, the covariates and ``added`` bounded functions of them."""

    #: A class outside the package names its family before its count is read.
    cleverly_learner_family = "donsker"

    def __init__(self, added: int) -> None:
        self.added = added

    def cleverly_design_columns(self, inputs: int) -> int:
        return inputs + self.added

    def _wide(self, X: Any) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        rng = np.random.default_rng(344)
        turned = X[:, 1:] @ rng.normal(scale=12.0, size=(X.shape[1] - 1, self.added))
        return np.hstack([X, np.cos(turned + rng.uniform(0, 2 * np.pi, self.added))])

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> CosineCox:
        self.model_ = CoxHazard("main").fit(self._wide(X), time, event, entry)
        return self

    def cumulative_hazard(self, X: Any, times: Any) -> np.ndarray:
        return self.model_.cumulative_hazard(self._wide(X), times)


@pytest.mark.parametrize(("added", "columns"), [(0, 3), (42, 45)])
def test_a_wide_fit_of_few_covariates_reads_descriptive(added: int, columns: int) -> None:
    """45 columns of three covariates at 2,000 rows: a correct model fails the test too often."""
    frame = pit_study.draw("C", 0, pit_study.SMOKE_STREAM, "columns")
    estimator: Any = pit_study.estimator("C", 1)
    estimator.hazard_library = estimator.censoring_library = (CosineCox(added),)
    fit = _quiet(
        lambda: estimator.fit(
            frame,
            time="time",
            event="event",
            treatment=pit_study.laws.TREATMENT,
            baseline=list(pit_study.laws.COVARIATES),
        )
    )
    for curve, reading in censored_pit(fit).items():
        row = resolve("censored_pit", curve, censored_pit_configuration(fit, curve))
        assert (fit.record.hazard_columns, fit.record.censoring_columns) == (columns, columns)
        assert reading.p_value is not None and row.licensed == (added == 0)
        if added:
            assert reading.passed is None and reading.reason is not None
            assert "This fit differs on squared fitted columns per row" in reading.reason


# ------------------------------------------------------------------------------------ the dose


def _logistic(degree: int = 1) -> Any:
    model = LogisticRegression(C=1e8, max_iter=3000, solver="newton-cholesky")
    return (
        model
        if degree == 1
        else make_pipeline(
            PolynomialFeatures(degree, interaction_only=True, include_bias=False), model
        )
    )


def _dose_frame(atoms: int, n: int = 2_000) -> pd.DataFrame:
    rng = np.random.default_rng([344, atoms])
    W = rng.integers(2, size=(n, 2)).astype(float)
    A = np.linspace(0, 3, atoms)[rng.integers(atoms, size=n)] if atoms else rng.uniform(0, 3, n)
    Y = rng.binomial(1, 1 / (1 + np.exp(0.6 - 0.4 * A - 0.3 * W[:, 0]))).astype(float)
    return pd.DataFrame(W, columns=["W0", "W1"]).assign(A=A, Y=Y)


def _dose_fit(atoms: int, outcome: int, mechanism: int, **settings: Any) -> Any:
    """A fit with the settings of the dose cell of ``ovb-limit-coverage``."""
    declared = {"dose_atoms": tuple(np.linspace(0, 3, atoms))} if atoms else {}
    estimator = TMLE(
        outcome_learner=_logistic(outcome),
        treatment_learner=_logistic(mechanism),
        cross_fit=False,
        simultaneous=False,
        g_bounds=(0.01, 0.99),
        random_state=0,
        policies=[Shift(0.0, cap=3.0, name="natural course"), Shift(1.0, cap=3.0, name="+1")],
        **settings,
    )
    return _quiet(
        lambda: estimator.fit(
            _dose_frame(atoms), outcome="Y", treatment="A", covariates=["W0", "W1"], **declared
        ).single()
    )


def _rank_beyond(design: np.ndarray, held: int) -> int:
    """The rank of a design with its intercept, less the columns that the arms span."""
    ones = np.ones((len(design), 1))
    return int(np.linalg.matrix_rank(np.hstack([ones, design]))) - held


@pytest.mark.parametrize(("atoms", "outcome", "count"), [(4, 2, 9), (13, 2, 27), (13, 1, 2)])
def test_a_dose_on_atoms_counts_like_arms(atoms: int, outcome: int, count: int) -> None:
    with _designs(LogisticRegression) as designs:
        fit = _dose_fit(atoms, outcome, 1, density_bins=atoms)
    # The outcome model reads the treatment beside the covariates; the mechanism does not.
    wide = [design for design in designs if design.shape[1] > 2]
    narrow = [design for design in designs if design.shape[1] <= 2]
    assert wide and narrow
    assert max(_rank_beyond(design, atoms) for design in wide) == count
    assert max(_rank_beyond(design, 1) for design in narrow) == 2
    assert fit.config.fitted_columns == count


def _basis(degree: Any, *, products: bool = True) -> PolynomialFeatures:
    return PolynomialFeatures(degree, interaction_only=products, include_bias=False)


@pytest.mark.parametrize("degree", [(2, 2), (2, 3), (3, 3), (4, 4)])
@pytest.mark.parametrize("products", [True, False], ids=["products", "squares"])
@pytest.mark.parametrize(
    "front", [(), (_basis(1),), (StandardScaler(),), (QuantileTransformer(),)], ids=repr
)
def test_products_above_the_first_degree_are_not_counted(
    degree: tuple[int, int], products: bool, front: tuple[Any, ...]
) -> None:
    """Which treatment columns they hold depends on the steps in front and on the treatment."""
    basis = _basis(degree, products=products)
    learner = make_pipeline(*front, basis, LinearRegression())
    for indicators, treatment in ((True, 1), (True, 3), (False, 2)):
        columns = treatment + 3
        assert _countable(learner, columns, treatment, indicators=indicators) == math.inf
        mixed = SuperLearner([LinearRegression(), learner])
        assert _countable(mixed, columns, treatment, indicators=indicators) == math.inf
    # A model of the covariates alone has no treatment column to subtract.
    assert _countable(learner, 3, 0) != math.inf
    # The panel and the dose read the same rule.
    assert node_columns(learner, _panel_fit({}).data) == math.inf
    data = CausalData.from_frame(
        _dose_frame(4),
        outcome="Y",
        treatment="A",
        covariates=["W0", "W1"],
        treatment_kind="continuous",
    ).with_dose_declarations(dose_atoms=(0.0, 1.0, 2.0, 3.0))
    estimator = TMLE(outcome_learner=learner, treatment_learner=LinearRegression())
    assert model_columns(estimator, data, "density")[0] == math.inf


@pytest.mark.parametrize("bend", [QuantileTransformer(), PowerTransformer()], ids=repr)
@pytest.mark.parametrize(
    "expansion", [_basis(2), _basis(2, products=False), SplineTransformer()], ids=repr
)
def test_a_bend_after_an_expansion_is_not_counted(expansion: Any, bend: Any) -> None:
    """It can part the columns that the count leaves out as repeats of others."""
    for steps in ((expansion, bend), (expansion, StandardScaler(), bend), (bend, expansion, bend)):
        for treatment in (0, 1, 3):
            learner = make_pipeline(*steps, LinearRegression())
            assert _countable(learner, treatment + 3, treatment, indicators=True) == math.inf
    for steps in ((bend, expansion), (expansion, StandardScaler()), (bend,)):
        assert _countable(make_pipeline(*steps, LinearRegression()), 4, 1, indicators=True) < 60


@pytest.mark.parametrize("steps", [1, 2, 3])
def test_no_count_is_below_the_rank_of_its_design(steps: int) -> None:
    """Every order of the steps, for two groups, four groups and a dose on four atoms."""
    parts = (
        _basis(1),
        _basis(2),
        _basis((2, 2)),
        StandardScaler(),
        PowerTransformer(),
        SplineTransformer(n_knots=3, degree=2),
    )
    rng = np.random.default_rng(344)
    W, held = rng.normal(size=(300, 1)), np.eye(4)[np.arange(300) % 4]
    dose = np.column_stack([held @ np.arange(4.0), held])
    counted = 0
    for treatment, A in ((1, held[:, :2].sum(1)[:, None]), (3, held[:, 1:]), (3, dose)):
        beside = np.column_stack([np.ones(300), A])
        for chosen in itertools.product(parts, repeat=steps):
            learner = make_pipeline(*chosen, LinearRegression())
            count = _countable(learner, treatment + 1, treatment, indicators=True)
            if count is None or count > 100:
                continue
            design = make_pipeline(*chosen).fit_transform(np.hstack([A, W]))
            scale = np.maximum(np.linalg.norm(design, axis=0), 1e-12)
            full = np.column_stack([beside, design / scale])
            rank = np.linalg.matrix_rank(full, tol=1e-7) - np.linalg.matrix_rank(beside)
            assert count >= rank, (treatment, chosen)
            counted += 1
    assert counted >= 10


def test_a_wide_mechanism_of_a_dose_counts_its_covariate_columns() -> None:
    """A table of 13 bins by those columns would be 25, past the cap of 9 at 2,000 rows."""
    fit = _dose_fit(13, 1, 2, density_bins=13)
    assert fit.config.fitted_columns == 3
    bounds = omitted_variable_bounds(fit, "ey_policy[+1]", cf_y=0.3, cf_d=0.2, level=0.95)
    assert bounds.limit_reading is not None and bounds.limit_reading.licensed
    # The classifier route stacks the dose beside the covariates, which this count does not read.
    default = _dose_fit(13, 1, 2)
    assert default.config.ratio_route.route == "classifier"
    assert default.config.fitted_columns == math.inf


def test_a_joint_treatment_with_a_dose_fits_and_records_no_count() -> None:
    frame = _dose_frame(0).assign(B=lambda table: (table["W0"] > 0).astype(float))
    data = CausalData.from_frame(
        frame,
        outcome="Y",
        treatment=["B", "A"],
        covariates=["W1"],
        continuous_treatment=["A"],
    )
    policy = JointPolicy("up", components={"A": Shift(0.5, cap=None)}, policy_kind="known")
    fit = _quiet(
        lambda: (
            TMLE(
                outcome_learner=_logistic(),
                treatment_learner=_logistic(),
                policies=[policy],
                ratio="classifier",
                n_folds=3,
                random_state=0,
            )
            .fit(data)
            .single()
        )
    )
    assert fit.config.fitted_columns is None
    assert fit.config.uncounted_models == frozenset()


def test_a_dose_with_a_continuous_part_reads_infinite() -> None:
    frame = _dose_frame(0)
    estimator = TMLE(outcome_learner=_logistic(), treatment_learner=_logistic())
    plain = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W0", "W1"], treatment_kind="continuous"
    )
    assert plain.is_continuous_treatment
    assert model_columns(estimator, plain, "density")[0] == math.inf
    mixed = frame.assign(A=np.where(frame["W0"] == 1.0, 0.0, frame["A"]))
    held = CausalData.from_frame(
        mixed,
        outcome="Y",
        treatment="A",
        covariates=["W0", "W1"],
        treatment_kind="continuous",
    ).with_dose_declarations(dose_atoms=(0.0,))
    assert model_columns(estimator, held, "density")[0] == math.inf
    whole = CausalData.from_frame(
        _dose_frame(4),
        outcome="Y",
        treatment="A",
        covariates=["W0", "W1"],
        treatment_kind="continuous",
    ).with_dose_declarations(dose_atoms=tuple(np.linspace(0, 3, 4)))
    assert model_columns(estimator, whole, "density")[0] == 2
    assert model_columns(estimator, whole, "classifier")[0] == math.inf
    assert model_columns(estimator, whole, None)[0] == math.inf
    # A tree has no count, and the row of the dose bound asks for that of the mechanism.
    tree = TMLE(outcome_learner=_logistic(), treatment_learner=RandomForestClassifier())
    assert model_columns(tree, whole, "density") == (2, {"treatment"})
    (row,) = [row for row in VERDICT_EVIDENCE if row.rule == "shift"]
    assert row.scope.counted_models == {"treatment"}


def test_a_wide_outcome_model_beside_a_narrow_dose_model_reads_descriptive() -> None:
    """At 20,000 rows the products of three inputs hold every covariate cap (X344, finding 7)."""
    n = 20_000
    names = [f"W{index}" for index in range(6)]
    rng = np.random.default_rng(344)
    frame = pd.DataFrame(rng.normal(size=(n, 6)), columns=names)
    frame = frame.assign(A=rng.integers(4, size=n).astype(float), Y=rng.integers(2, size=n))
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=names, treatment_kind="continuous"
    ).with_dose_declarations(dose_atoms=(0.0, 1.0, 2.0, 3.0))
    counts = [
        model_columns(
            TMLE(outcome_learner=_logistic(degree), treatment_learner=_logistic()), data, "density"
        )[0]
        for degree in (1, 3)
    ]
    assert counts == [6, 104]
    fit = fit_configuration(_dose_fit(4, 2, 2, density_bins=4), "ey_policy[+1]")
    for columns, licensed in zip(counts, (True, False), strict=True):
        wide = replace(
            fit, n=n, covariates_per_row=6 / n, fitted_columns=columns, strength=0.2, level=0.95
        )
        (row,) = [row for row in VERDICT_EVIDENCE if row.rule == "shift"]
        assert row.scope.covers(wide) == licensed, row.scope.mismatches(wide)
    assert [text.rsplit(" ", 1)[0] for text in row.scope.mismatches(wide)] == [
        "squared fitted columns per row"
    ]
