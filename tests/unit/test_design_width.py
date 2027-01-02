r"""The width of an in-sample outcome regression: its loss, its count, its units and its label.

An in-sample fit reads training residuals, so with ``d`` columns on ``m`` effective units its
standard error falls short of the true spread by about ``1 - d/m``. The first class derives that
loss from hat matrices. The others hold :mod:`cleverly._design_width` to the columns a learner
fits, the units the data has, and the text each kind of interval carries.

:data:`CASES` states the reading of one design per rule. :data:`MUTATIONS` breaks one rule at a
time and names the cases that must then read differently, so no rule can be dropped unseen.
``test_design_width_studies.py`` checks the registered studies.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, randint
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    BaggingClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
    VotingClassifier,
)
from sklearn.linear_model import (
    LinearRegression,
    LogisticRegression,
    RANSACRegressor,
    Ridge,
    SGDClassifier,
)
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    PolynomialFeatures,
    SplineTransformer,
    StandardScaler,
)
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeRegressor

from cleverly import _design_width, _support, _support_rows
from cleverly import load as cleverly_load
from cleverly._design_width import (
    DesignColumns,
    DesignWidth,
    StudiedDesign,
    design_columns,
    design_width,
    design_width_reason,
    fitted_columns,
    uncounted_models,
)
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import classify, support_for
from cleverly.data import CausalData, ReplicateDesign
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.estimators.iptw import AdaptiveIPTW
from cleverly.inference import cluster as cluster_module
from cleverly.interventions import LearnedRule
from cleverly.learners import GLM, ParametricOutcome, SuperLearner
from cleverly.plotting._core import estimate_interval

NARROW = "the interval too narrow"


# -------------------------------------------------------------------------------- the designs


def frame_of(n: int, covariates: int, *, family: str = "binomial", seed: int = 0) -> pd.DataFrame:
    """``n`` rows of independent normal covariates, treatment alternating by row."""
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.normal(size=(n, covariates)), columns=[f"W{j}" for j in range(covariates)]
    )
    frame["A"] = np.arange(n) % 2.0
    frame["Y"] = (
        rng.binomial(1, 0.4, n).astype(float) if family == "binomial" else rng.normal(size=n)
    )
    return frame


def data_of(frame: pd.DataFrame, **roles: Any) -> CausalData:
    """``frame`` with its ``W`` columns as covariates."""
    covariates = [name for name in frame if str(name).startswith("W")]
    return CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=covariates, **roles)


def plain(n: int, covariates: int, **options: Any) -> CausalData:
    """Independent rows of equal weight."""
    return data_of(frame_of(n, covariates, **options))


def clustered(
    clusters: int, size: int, covariates: int, *, whole: bool = False, switched: Any = ()
) -> CausalData:
    """Equal clusters, treated by row in equal shares or whole, with ``switched`` rows flipped."""
    n = clusters * size
    frame = frame_of(n, covariates)
    frame["g"] = np.arange(n) // size
    if whole:
        frame["A"] = frame["g"] % 2.0
    rows = np.asarray(switched, dtype=int)
    frame.loc[rows, "A"] = 1.0 - frame.loc[rows, "A"]
    return data_of(frame, id="g")


def tmle(**settings: Any) -> TMLE:
    """An in-sample ATE fit with GLM nuisances, unless ``settings`` say otherwise."""
    return TMLE(
        **{
            "outcome_learner": GLM(),
            "treatment_learner": GLM(),
            "cross_fit": False,
            "estimands": ("ate",),
            "simultaneous": False,
            "random_state": 0,
            **settings,
        }
    )


def quiet(estimator: Any, data: Any) -> Any:
    """The single result of a fit, without its warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(data).single()


class DeclaredLogistic(LogisticRegression):
    """A learner class that declares its family and the columns it fits."""

    cleverly_learner_family: ClassVar[str] = "parametric"

    def cleverly_design_columns(self, columns: int) -> int:
        """The inputs and their pairwise products."""
        return columns * (columns + 1) // 2


class UndeclaredLogistic(LogisticRegression):
    """A learner class that declares its family alone."""

    cleverly_learner_family: ClassVar[str] = "parametric"


class BrokenDeclaration(LogisticRegression):
    """A learner class whose declared width cannot be read."""

    cleverly_learner_family: ClassVar[str] = "parametric"

    def cleverly_design_columns(self, columns: int) -> None:
        """No count."""


def products() -> Any:
    """A degree-2 basis with a logistic regression."""
    return make_pipeline(PolynomialFeatures(2), LogisticRegression())


# -------------------------------------------------------------------------------- the loss


@dataclass(frozen=True)
class Loss:
    """Expected squared standard errors of a fixed design, over the coefficient's variance."""

    trained: float
    true_errors: float
    formula: float
    curve: np.ndarray
    residual_maker: np.ndarray
    coefficient: np.ndarray


def loss(covariates: int, *, weighted: bool, n: int = 500) -> Loss:
    """The loss of a linear outcome regression with ``covariates`` columns beside the treatment.

    With errors of variance 1, the residuals are ``M e`` and the coefficient of the treatment
    moves by ``c' e``. The influence curve weights residual ``i`` by ``v_i``.
    """
    rng = np.random.default_rng(3)
    w = rng.normal(size=(n, covariates))
    a = (rng.permutation(n) < n // 2).astype(float)
    weights = np.exp(0.7 * rng.normal(size=n)) if weighted else np.ones(n)
    x = np.column_stack([np.ones(n), a, w])
    fit = np.linalg.solve((x.T * weights) @ x, x.T * weights)
    maker = np.eye(n) - x @ fit
    share = np.average(a, weights=weights)
    curve = weights / weights.mean() * (a / share - (1.0 - a) / (1.0 - share))
    variance = float(np.sum(fit[1] ** 2))
    m = weights.sum() ** 2 / np.sum(weights**2)
    return Loss(
        float(np.sum(curve**2 * np.sum(maker**2, axis=1))) / n**2 / variance,
        float(np.sum(curve**2)) / n**2 / variance,
        (1.0 - (covariates + 1) / m) ** 2,
        curve,
        maker,
        fit[1],
    )


class TestTheLoss:
    """The squared standard error over the variance is ``(1 - d/m)^2``."""

    @pytest.mark.parametrize(
        ("columns", "weighted", "tolerance"),
        [(10, False, 0.02), (125, False, 0.05), (10, True, 0.02)],
    )
    def test_the_formula_matches_the_hat_matrix(
        self, columns: int, weighted: bool, tolerance: float
    ) -> None:
        exact = loss(columns - 1, weighted=weighted)
        assert exact.trained == pytest.approx(exact.formula, abs=tolerance)

    def test_the_limit_costs_half_a_point_by_the_formula(self) -> None:
        """Two columns per 100 rows lose under half a point of coverage, and three lose more."""

        def lost(ratio: float) -> float:
            return 0.95 - (2.0 * norm.cdf(norm.ppf(0.975) * (1.0 - ratio)) - 1.0)

        assert lost(_support_rows.DESIGN_WIDTH_LIMIT) == pytest.approx(0.0048, abs=5e-5)
        assert lost(_support_rows.DESIGN_WIDTH_LIMIT + 0.01) > 0.005

    def test_true_errors_would_hide_the_loss(self) -> None:
        """The control: a curve of true errors misses the formula by far at a wide design."""
        exact = loss(124, weighted=False)
        assert exact.true_errors - exact.formula > 0.1

    @pytest.mark.parametrize("weighted", [False, True])
    def test_the_hat_matrix_form_is_the_sampling_ratio(self, weighted: bool) -> None:
        """At a wide weighted design the exact form holds where the short formula does not."""
        exact = loss(124, weighted=weighted)
        errors = np.random.default_rng(4).normal(size=(20_000, 500))
        squared = np.sum((errors @ exact.residual_maker.T * exact.curve) ** 2, axis=1) / 500**2
        ratio = squared.mean() / (errors @ exact.coefficient).var()
        assert ratio == pytest.approx(exact.trained, rel=0.05)
        if weighted:
            assert exact.trained - exact.formula > 0.03

    @pytest.mark.parametrize("covariates", [9, 124])
    def test_a_fit_reports_the_hat_matrix_form(self, covariates: int) -> None:
        """The reported error is the training residuals', up to its finite-sample factors."""
        data = plain(500, covariates, family="gaussian")
        fit = quiet(
            tmle(
                outcome_learner=LinearRegression(),
                treatment_learner=DummyClassifier(strategy="prior"),
            ),
            data,
        )["ate"]
        a, y = np.asarray(data.treatment), np.asarray(data.outcome)
        x = np.column_stack([np.ones(500), a, np.asarray(data.covariates)])
        residuals = y - x @ np.linalg.lstsq(x, y, rcond=None)[0]
        expected = np.sqrt(np.sum((2.0 * residuals) ** 2)) / 500
        assert fit.std_error == pytest.approx(expected, rel=0.01)


# -------------------------------------------------------------------------------- the count


def rank(design: np.ndarray) -> int:
    """The columns of ``design`` that vary, counted beside an intercept."""
    centered = design - design.mean(axis=0)
    return int(np.linalg.matrix_rank(centered, tol=1e-8 * np.linalg.norm(centered)))


#: Learners whose fitted model exposes the design it regresses on.
FITTED: dict[str, Callable[[], Any]] = {
    "linear": LinearRegression,
    "ridge": Ridge,
    "scaled": lambda: make_pipeline(StandardScaler(), LinearRegression()),
    "glm": lambda: GLM(family="gaussian"),
    "glm_products": lambda: GLM(family="gaussian", interactions=2),
    "main_terms": lambda: ParametricOutcome("main_terms"),
    "arm_interactions": lambda: ParametricOutcome("arm_interactions"),
    "degree_2": lambda: make_pipeline(PolynomialFeatures(2), LinearRegression()),
    "products_only": lambda: make_pipeline(
        PolynomialFeatures(2, interaction_only=True), LinearRegression()
    ),
    "degree_3": lambda: make_pipeline(PolynomialFeatures(3), LinearRegression()),
    "second_degree_only": lambda: make_pipeline(PolynomialFeatures((2, 2)), LinearRegression()),
    "spline": lambda: make_pipeline(SplineTransformer(n_knots=4), LinearRegression()),
    "spline_no_bias": lambda: make_pipeline(
        SplineTransformer(n_knots=4, include_bias=False), LinearRegression()
    ),
}


#: Pipelines whose second step expands a transformed design: the count is an upper bound there.
CHAINED: dict[str, Callable[[], Any]] = {
    "scaled_high_degrees": lambda: make_pipeline(
        StandardScaler(), PolynomialFeatures((2, 3)), LinearRegression()
    ),
    "scaled_products_only": lambda: make_pipeline(
        StandardScaler(), PolynomialFeatures((2, 2), interaction_only=True), LinearRegression()
    ),
    "spline_products": lambda: make_pipeline(
        SplineTransformer(n_knots=3, degree=1), GLM(family="gaussian", interactions=2)
    ),
    "spline_interactions": lambda: make_pipeline(
        SplineTransformer(n_knots=3, degree=2),
        PolynomialFeatures(2, interaction_only=True),
        LinearRegression(),
    ),
    "two_splines": lambda: make_pipeline(
        SplineTransformer(n_knots=4), SplineTransformer(n_knots=4), LinearRegression()
    ),
}

#: The learners whose own arm argument these tests set for two arms.
_TWO_ARMS = frozenset({"main_terms", "arm_interactions"})


def fitted_design(learner: Any, x: np.ndarray) -> np.ndarray:
    """The columns the fitted ``learner`` regresses on, a constant one left out."""
    if isinstance(learner, GLM):
        design = np.asarray(learner.full_design(x))
    elif isinstance(learner, ParametricOutcome):
        design = np.asarray(learner.design_matrix(x))
    elif hasattr(learner, "steps"):
        design = np.asarray(learner[:-1].fit_transform(x))
    else:
        design = x
    return design[:, np.ptp(design, axis=0) > 0.0]


class TestTheCount:
    """The count of a learner is the column count of the model it fits."""

    @pytest.mark.parametrize("name", FITTED)
    def test_the_count_is_the_fitted_models(self, name: str) -> None:
        learner = FITTED[name]()
        rng = np.random.default_rng(1)
        w = rng.normal(size=(2_000, 4))
        a = np.arange(2_000) % 2.0
        counted = design_columns(learner, 5, 1, indicators=True)
        design = fitted_design(learner, np.column_stack([a, w]))
        assert counted.total == rank(design)
        assert counted.within_arm == rank(design[a == 1.0])
        # Continuous inputs alone, or a dose, repeat nothing but the intercept.
        assert design_columns(learner, 4).total == rank(fitted_design(FITTED[name](), w))
        crossed = "products" in name or "interactions" in name or "degree" in name
        assert counted.treatment_products == crossed
        assert not counted.lower_bound

    @pytest.mark.parametrize("arms", [3, 5])
    @pytest.mark.parametrize("name", [name for name in FITTED if name not in _TWO_ARMS])
    def test_products_of_arm_indicators_do_not_count(self, name: str, arms: int) -> None:
        rng = np.random.default_rng(1)
        codes = np.arange(3_000) % arms
        indicators = (codes[:, None] == np.arange(1, arms)).astype(float)
        x = np.column_stack([indicators, rng.normal(size=(3_000, 2))])
        learner = FITTED[name]()
        counted = design_columns(learner, arms + 1, arms - 1, indicators=True)
        design = fitted_design(learner, x)
        assert counted.total == rank(design)
        assert counted.within_arm == rank(design[codes == 1])

    @pytest.mark.parametrize("arms", [0, 2, 5], ids=["dose", "two_arms", "five_arms"])
    @pytest.mark.parametrize("name", CHAINED)
    def test_a_chained_basis_is_never_counted_below_its_rank(self, name: str, arms: int) -> None:
        rng = np.random.default_rng(2)
        codes = np.arange(4_000) % max(arms, 1)
        treatment = (
            (codes[:, None] == np.arange(1, arms)).astype(float)
            if arms
            else rng.uniform(size=(4_000, 1))
        )
        x = np.column_stack([treatment, rng.uniform(size=(4_000, 2))])
        learner, held = CHAINED[name](), treatment.shape[1]
        counted = design_columns(learner, held + 2, held, indicators=bool(arms))
        design = np.asarray(learner[:-1].fit_transform(x))
        if isinstance(learner[-1], GLM):
            design = PolynomialFeatures(2, interaction_only=True).fit_transform(design)
        design = design[:, np.ptp(design, axis=0) > 1e-12]
        assert counted.total >= rank(design)
        if arms:
            assert counted.within_arm >= rank(design[codes == 1])

    def test_a_scaler_changes_no_ordinary_count(self) -> None:
        for basis in (PolynomialFeatures(2), PolynomialFeatures(2, interaction_only=True)):
            bare = make_pipeline(basis, LinearRegression())
            scaled = make_pipeline(StandardScaler(), basis, LinearRegression())
            assert design_columns(scaled, 5, 2, indicators=True) == design_columns(
                bare, 5, 2, indicators=True
            )

    def test_a_wide_basis_is_counted_without_being_built(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def built(*args: Any, **kwargs: Any) -> Any:
            raise AssertionError("the expanded design was built")

        monkeypatch.setattr(PolynomialFeatures, "transform", built)
        monkeypatch.setattr(PolynomialFeatures, "fit_transform", built)
        assert design_columns(products(), 250).total == 250 + 250 * 251 // 2

    def test_constant_and_ensemble_learners(self) -> None:
        assert design_columns(DummyRegressor(), 9, 1) == DesignColumns(0, 0)
        library = [("small", GLM()), ("wide", products()), ("mean", DummyClassifier())]
        assert design_columns(SuperLearner(library), 5, 1) == design_columns(products(), 5, 1)

    def test_a_declaration_is_read_and_its_absence_is_a_lower_bound(self) -> None:
        assert design_columns(DeclaredLogistic(), 3, 1) == DesignColumns(6, 3, True)
        assert design_columns(UndeclaredLogistic(), 3, 1) == DesignColumns(3, 2, lower_bound=True)

    def test_an_unread_learner_and_a_misfit_are_refused(self) -> None:
        with pytest.raises(TypeError, match="DecisionTreeRegressor"):
            design_columns(DecisionTreeRegressor(), 3, 1)
        with pytest.raises(ValueError, match="do not fit"):
            design_columns(GLM(), 3, 4)


# -------------------------------------------------------------------------------- the readings


@dataclass(frozen=True)
class Case:
    """One design and its reading: columns, units, unit and whether it is past its limit."""

    data: Callable[[], Any]
    columns: int
    units: float
    unit: str
    past: bool
    settings: Mapping[str, Any] = field(default_factory=dict)
    row: str | None = None

    def read(self) -> DesignWidth:
        """The width of the design."""
        width = design_width(tmle(**self.settings), self.data(), ("ate",), row=self.row)
        assert width is not None
        return width


def missing_outcomes() -> CausalData:
    """900 rows whose outcome is observed in the first 450."""
    frame = frame_of(900, 9)
    frame["Delta"] = (np.arange(900) < 450).astype(float)
    frame.loc[450:, "Y"] = np.nan
    return data_of(frame, delta="Delta")


def weighted(zero: int = 0) -> CausalData:
    """600 rows with weights .5 and 1.5 in turn by pairs (Kish size .8 n), the last ``zero`` at 0."""
    frame = frame_of(600 + zero, 9)
    frame["w"] = np.where(np.arange(600 + zero) // 2 % 2 == 0, 0.5, 1.5)
    frame.loc[600:, "w"] = 0.0
    return data_of(frame, weights="w")


def rare_arm(covariates: int) -> CausalData:
    """1,000 rows, 100 of them treated."""
    frame = frame_of(1_000, covariates)
    frame["A"] = (np.arange(1_000) % 10 == 0).astype(float)
    return data_of(frame)


def dose(clusters: int | None = None) -> CausalData:
    """400 rows with a continuous treatment, on ``clusters`` clusters when given."""
    frame = frame_of(400, 4)
    frame["A"] = np.random.default_rng(2).normal(size=400)
    roles: dict[str, Any] = {"treatment_kind": "continuous"}
    if clusters is not None:
        frame["g"] = np.arange(400) % clusters
        roles["id"] = "g"
    return data_of(frame, **roles)


def rare(
    events: int,
    *,
    treated: int | None = None,
    flip: bool = False,
    covariates: int = 3,
    **roles: Any,
) -> CausalData:
    """2,000 rows with ``events`` events, ``treated`` of them (half) treated."""
    frame = frame_of(2_000, covariates)
    own = events // 2 if treated is None else treated
    arm = np.arange(2_000) // 2
    frame["Y"] = np.where(frame["A"] == 1.0, arm < own, arm < events - own).astype(float)
    if flip:
        frame["Y"] = 1.0 - frame["Y"]
    if "weights" in roles:
        # Weight 3 on half of the events gives them an effective count of 0.8 of their number.
        frame["w"] = np.where((frame["Y"] == 1.0) & (arm % 2 == 0), 3.0, 1.0)
    if "id" in roles:
        frame["g"] = np.arange(2_000) // 20
    return data_of(frame, **roles)


def zero_weight_shares() -> CausalData:
    """100 clusters of 20 with equal shares, beside rows of weight 0 that are all treated."""
    frame = frame_of(2_400, 9)
    frame["g"] = np.where(np.arange(2_400) < 2_000, np.arange(2_400) // 20, 0)
    frame["w"] = (np.arange(2_400) < 2_000).astype(float)
    frame.loc[2_000:, "A"] = 1.0
    return data_of(frame, id="g", weights="w")


def replicate_file(covariates: int = 2, *, whole: bool = False) -> CausalData:
    """A JK1 file on 40 equal PSUs with weights rounded to two decimals."""
    frame = frame_of(800, covariates)
    psu = np.arange(800) // 20
    if whole:
        frame["A"] = psu % 2.0
    base = np.round(np.random.default_rng(5).uniform(1.0, 2.0, 40), 2)[psu]
    frame["w"] = base
    names = []
    for g in range(40):
        names.append(f"r{g}")
        frame[names[-1]] = np.round(np.where(psu == g, 0.0, base * 40 / 39), 2)
    design = ReplicateDesign(columns=names, type="JK1", combined=True)
    return data_of(frame, weights="w", replicates=design)


def five_percent() -> np.ndarray:
    """The rows of a 5% switch of 2,000."""
    return np.random.default_rng(6).choice(2_000, 100, replace=False)


def learned(learner: Any) -> dict[str, Any]:
    """The settings of an in-sample learned-rule fit with ``learner``."""
    return {"outcome_learner": learner, "learned_rule": LearnedRule(), "estimands": None}


def _psu_kish() -> float:
    base = np.round(np.random.default_rng(5).uniform(1.0, 2.0, 40), 2)
    return float(base.sum() ** 2 / np.sum(base**2))


def _switched_kish() -> float:
    """The effective clusters of the arm that lost 10 of its 50 rows in one of 20 clusters."""
    return (19 * 50 + 40) ** 2 / (19 * 50**2 + 40**2)


CASES: dict[str, Case] = {
    # The edge: exactly .02 is inside, one more column is not.
    "edge": Case(lambda: plain(500, 9), 10, 500, "rows", False),
    "past_edge": Case(lambda: plain(500, 10), 11, 500, "rows", True),
    # The columns, after the basis.
    "basis": Case(
        lambda: plain(500, 4), 14, 250, "arm_rows", True, {"outcome_learner": products()}
    ),
    "spline": Case(
        lambda: plain(500, 1),
        6,
        500,
        "rows",
        False,
        {"outcome_learner": make_pipeline(SplineTransformer(n_knots=4), LogisticRegression())},
    ),
    "declared": Case(
        lambda: plain(500, 4), 10, 250, "arm_rows", True, {"outcome_learner": DeclaredLogistic()}
    ),
    # The rows that count.
    "missing": Case(missing_outcomes, 10, 450, "rows", True),
    "kish": Case(weighted, 10, 480, "rows", True),
    "zero_weights": Case(lambda: weighted(400), 10, 480, "rows", True),
    # The smallest arm.
    "by_arm": Case(lambda: rare_arm(3), 3, 100, "arm_rows", True, {"outcome_by_arm": True}),
    "rare_arm": Case(lambda: rare_arm(3), 4, 1_000, "rows", False),
    "rare_arm_products": Case(
        lambda: rare_arm(3), 6, 100, "arm_rows", True, {"outcome_learner": GLM(interactions=2)}
    ),
    # The events of a binary outcome: 4 columns need 50.
    "events": Case(lambda: rare(50), 4, 200, "events", False),
    "few_events": Case(lambda: rare(48), 4, 192, "events", True),
    "few_non_events": Case(lambda: rare(48, flip=True), 4, 192, "events", True),
    "weighted_events": Case(lambda: rare(60, weights="w"), 4, 192, "events", True),
    "clustered_events": Case(lambda: rare(48, id="g"), 4, 192, "events", True),
    # Three columns in each regression, 70 events treated and 30 not.
    "events_by_arm": Case(
        lambda: rare(100, treated=70), 3, 120, "arm_events", True, {"outcome_by_arm": True}
    ),
    "events_products": Case(
        lambda: rare(100, treated=90),
        6,
        40,
        "arm_events",
        True,
        {"outcome_learner": GLM(interactions=2)},
    ),
    "events_by_arm_treated": Case(
        lambda: rare(100, treated=30), 3, 120, "arm_events", True, {"outcome_by_arm": True}
    ),
    # 15 of the 30 events have weight 3, so they count for 24.
    "weighted_events_by_arm": Case(
        lambda: rare(100, treated=70, weights="w"),
        3,
        96,
        "arm_events",
        True,
        {"outcome_by_arm": True},
    ),
    # The three columns on every event are nearer the limit than the one within each arm.
    "events_products_pooled": Case(
        lambda: rare(30, covariates=1),
        3,
        120,
        "events",
        True,
        {"outcome_learner": GLM(interactions=2)},
    ),
    "learned_events_by_arm": Case(
        lambda: rare(100, treated=90, covariates=2),
        3,
        40,
        "arm_events",
        True,
        learned(GLM(interactions=2)),
    ),
    # Past the size its studies ran, that is what the reason names.
    "learned_wide_events": Case(
        lambda: rare(48, covariates=19), 20, 2_000, "learned_rule", True, learned(GLM())
    ),
    "learned_events": Case(lambda: rare(48), 4, 192, "events", True, learned(GLM())),
    # A dose has no arms, and its clusters are its units.
    "dose": Case(dose, 5, 400, "rows", False),
    "dose_clusters": Case(lambda: dose(40), 5, 40, "clusters", True),
    # Clusters treated whole, by row, and between.
    "whole": Case(lambda: clustered(100, 20, 2, whole=True), 3, 100, "clusters", True),
    "one_mixed": Case(
        lambda: clustered(100, 20, 2, whole=True, switched=range(10)), 3, 100, "clusters", True
    ),
    "five_percent": Case(
        lambda: clustered(100, 20, 2, whole=True, switched=five_percent()),
        3,
        100,
        "clusters",
        True,
    ),
    "by_row": Case(lambda: clustered(100, 20, 9), 10, 100, "equal_clusters", False),
    "zero_weight_shares": Case(zero_weight_shares, 10, 100, "equal_clusters", False),
    "replicates": Case(replicate_file, 3, _psu_kish(), "equal_clusters", False),
    # The cap.
    "cap": Case(lambda: clustered(100, 20, 19), 20, 100, "equal_clusters", False),
    "past_cap": Case(lambda: clustered(100, 20, 20), 21, 100, "equal_clusters", True),
    "past_both_rows": Case(lambda: clustered(100, 5, 20), 21, 500, "rows", True),
    "past_both_cap": Case(lambda: clustered(10, 40, 8), 9, 10, "equal_clusters", True),
    "arm_cap": Case(
        lambda: clustered(20, 100, 5, switched=range(0, 20, 2)),
        5,
        _switched_kish(),
        "arm_equal_clusters",
        True,
        {"outcome_by_arm": True},
    ),
    # The studied pairs.
    "studied_cap": Case(lambda: clustered(10, 40, 2), 3, 400, "rows", False, row="T11.in_sample"),
    "past_studied_cap": Case(
        lambda: clustered(10, 40, 3), 4, 10, "equal_clusters", True, row="T11.in_sample"
    ),
    "cap_pair_treated_whole": Case(
        lambda: clustered(10, 40, 2, whole=True), 3, 10, "clusters", True, row="T11.in_sample"
    ),
    # The pair answers the clusters, which leaves the 286 events.
    "studied_whole": Case(
        lambda: clustered(40, 20, 2, whole=True), 3, 1_144, "events", False, row="T11.in_sample"
    ),
    "studied_columns": Case(
        lambda: clustered(40, 20, 3, whole=True), 4, 40, "clusters", True, row="T11.in_sample"
    ),
    "studied_clusters": Case(
        lambda: clustered(39, 20, 2, whole=True), 3, 39, "clusters", True, row="T11.in_sample"
    ),
    "same_ratio": Case(
        lambda: clustered(200, 20, 14, whole=True), 15, 200, "clusters", True, row="T12"
    ),
    # The pair answers the pooled 3 on 40; the smallest arm stands at 1 on 20.
    "studied_products": Case(
        lambda: clustered(40, 20, 1, whole=True),
        1,
        20,
        "arm_clusters",
        True,
        {"outcome_learner": GLM(interactions=2)},
        row="T11.in_sample",
    ),
    # A learned rule reads the studied design and no ratio.
    "learned": Case(
        lambda: plain(2_000, 2), 6, 2_000, "learned_rule", False, learned(DeclaredLogistic())
    ),
    "learned_pipeline": Case(
        lambda: plain(2_000, 2),
        6,
        2_000,
        "learned_rule",
        False,
        learned(
            make_pipeline(
                PolynomialFeatures(2, interaction_only=True, include_bias=False),
                LogisticRegression(),
            )
        ),
    ),
    "learned_wide": Case(lambda: plain(2_000, 19), 20, 2_000, "learned_rule", True, learned(GLM())),
    "learned_undeclared": Case(
        lambda: plain(2_000, 2), 3, 2_000, "learned_rule", True, learned(UndeclaredLogistic())
    ),
    "learned_declared_wide": Case(
        lambda: plain(2_000, 5), 21, 2_000, "learned_rule", True, learned(DeclaredLogistic())
    ),
    "learned_few_rows": Case(
        lambda: plain(1_999, 2), 6, 1_999, "learned_rule", True, learned(DeclaredLogistic())
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_the_reading_of_each_design(name: str) -> None:
    case = CASES[name]
    width = case.read()
    assert (width.columns, width.unit, width.past) == (case.columns, case.unit, case.past)
    assert width.units == pytest.approx(case.units)
    assert width.unread is None


# -------------------------------------------------------------------------------- the mutations


class _Seen(SimpleNamespace):
    """Prepared data with some attributes replaced."""

    def __getattr__(self, name: str) -> Any:
        return getattr(self.prepared, name)


def _patched_candidates(change: Callable[[list[Any]], list[Any]]) -> Callable[..., Any]:
    original = _design_width._candidates

    def mutated(data: Any, design: DesignColumns, *, by_arm: bool) -> list[Any]:
        return change(original(data, design, by_arm=by_arm))

    return mutated


def _patched_data(**seen: Callable[[Any], Any]) -> Callable[..., Any]:
    original = _design_width._candidates

    def mutated(data: Any, design: DesignColumns, *, by_arm: bool) -> list[Any]:
        view = _Seen(prepared=data, **{name: read(data) for name, read in seen.items()})
        return original(view, design, by_arm=by_arm)

    return mutated


def _arm_on_all(candidates: list[Any]) -> list[Any]:
    """Every arm ratio read against the units of the pooled ratio of its unit."""
    pooled = {item.unit: item.units for item in candidates}
    return [
        replace(item, units=pooled[item.unit.removeprefix("arm_")])
        if item.unit.startswith("arm_")
        else item
        for item in candidates
    ]


def _constant_within(arms: Any, codes: Any, rows: Any) -> bool:
    """The gate a test of constancy would use."""
    shares = [np.bincount(codes, weights=np.asarray(arm, float)) / rows for arm in arms]
    return bool(all(np.all((share == 0.0) | (share == 1.0)) for share in shares))


def _all_bases(
    step: Any, design: DesignColumns, treatment: int, indicators: bool, transformed: bool
) -> Any:
    if isinstance(step, SplineTransformer):
        bases = step.n_knots + step.degree - 1
        return replace(design, total=bases * design.total), bases * treatment
    return _EXPANDED(step, design, treatment, indicators, transformed)


_EXPANDED = _design_width._expanded
_INPUTS = _design_width._input_columns
_ANSWERS = _design_width._answers

#: One broken rule each: the object, its name, the wrong version, and the cases it must move.
MUTATIONS: dict[str, tuple[Any, str, Callable[[], Any], tuple[str, ...]]] = {
    "covariates for columns": (
        _design_width,
        "_expanded",
        lambda: lambda step, design, treatment, *flags: (design, treatment),
        ("basis", "spline", "learned_pipeline"),
    ),
    "n for the Kish size": (
        _design_width,
        "_kish",
        lambda: lambda weights: float(np.sum(weights > 0.0)),
        ("kish", "zero_weights", "replicates"),
    ),
    "rows for clusters": (
        _design_width,
        "_candidates",
        lambda: _patched_data(cluster=lambda data: None, replicates=lambda data: None),
        ("whole", "one_mixed", "five_percent", "dose_clusters", "past_cap", "past_studied_cap"),
    ),
    "constant within every cluster for the gate": (
        cluster_module,
        "arms_vary_by_cluster",
        lambda: _constant_within,
        ("one_mixed", "five_percent"),
    ),
    "no cluster cap": (
        _support_rows,
        "CLUSTER_WIDTH_CAP",
        lambda: float("inf"),
        ("past_cap", "past_both_cap", "past_studied_cap", "arm_cap"),
    ),
    "the cap read against .02": (
        _support_rows,
        "CLUSTER_WIDTH_CAP",
        lambda: 0.02,
        ("cap", "by_row", "replicates"),
    ),
    "all of a spline's bases": (_design_width, "_expanded", lambda: _all_bases, ("spline",)),
    "inputs for declared columns": (
        _design_width,
        "_declared",
        lambda: lambda learner, design, treatment: design,
        ("declared", "learned", "learned_declared_wide"),
    ),
    "all rows for the smallest arm": (
        _design_width,
        "_candidates",
        lambda: _patched_candidates(_arm_on_all),
        ("by_arm", "rare_arm_products", "studied_products"),
    ),
    "no treatment columns": (
        _design_width,
        "_input_columns",
        lambda: lambda data, *, by_arm: (_INPUTS(data, by_arm=True)[0], 0),
        ("edge", "past_edge", "rare_arm_products", "dose"),
    ),
    "missing outcomes counted": (
        _design_width,
        "_candidates",
        lambda: _patched_data(observed=lambda data: np.ones(data.n, dtype=bool)),
        ("missing",),
    ),
    "the prevalent class alone": (
        _design_width,
        "rarest_class",
        lambda: lambda target, weights: _design_width.event_units(weights * target, weights),
        ("few_non_events",),
    ),
    "events without their weights": (
        _design_width,
        "rarest_class",
        lambda: lambda target, weights: float(min(target.sum(), (1.0 - target).sum())),
        ("weighted_events",),
    ),
    "events of both arms together": (
        _design_width,
        "_candidates",
        lambda: _patched_candidates(
            lambda found: [item for item in found if item.unit != "arm_events"]
        ),
        ("events_by_arm", "events_products"),
    ),
    "no events": (
        _design_width,
        "_candidates",
        lambda: _patched_candidates(
            lambda found: [item for item in found if not item.unit.endswith("events")]
        ),
        ("few_events", "few_non_events", "clustered_events", "learned_events"),
    ),
    "a studied ratio for a studied pair": (
        _design_width,
        "_answers",
        lambda: lambda studied, columns, units: columns / units <= studied[0] / studied[1],
        ("same_ratio",),
    ),
    "the row allowance on a learned rule": (
        _design_width,
        "_answers",
        lambda: (
            lambda studied, columns, units: (
                columns / units <= _support_rows.DESIGN_WIDTH_LIMIT
                if studied == _support_rows.LEARNED_RULE_DESIGN
                else _ANSWERS(studied, columns, units)
            )
        ),
        ("learned_wide", "learned_few_rows"),
    ),
    "zero-weight rows in the gate": (
        _design_width,
        "_candidates",
        lambda: _patched_data(weights=lambda data: np.where(data.weights > 0, data.weights, 1e-12)),
        ("zero_weight_shares",),
    ),
}


@pytest.mark.parametrize("name", MUTATIONS)
def test_each_broken_rule_moves_its_cases(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    target, attribute, wrong, moved = MUTATIONS[name]
    monkeypatch.setattr(target, attribute, wrong())
    for case in moved:
        with pytest.raises(AssertionError):
            test_the_reading_of_each_design(case)


# -------------------------------------------------------------------------------- the label


def label_of(estimator: Any, data: Any, *, row: str | None = None, **options: Any) -> Any:
    """The support of the interval of a fit, read from its classification."""
    classification = classify(estimator, data, ("ate",))
    if row is not None:
        assert classification.row is not None
        assert classification.row.id == row
    return support_for(classification, "influence_curve", None, **options)


class TestTheLabel:
    """A width past its limit makes a matched row experimental, and nothing else moves."""

    @pytest.mark.parametrize(
        ("covariates", "label"), [(9, "supported"), (10, "experimental")], ids=["inside", "past"]
    )
    def test_the_edge_decides_the_label(self, covariates: int, label: str) -> None:
        support = label_of(tmle(), plain(500, covariates), row="T01.binary")
        assert support.label == label
        assert (NARROW in support.reason) == (label == "experimental")

    def test_no_condition_leaves_the_fit_supported(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The mutation: without the width the wide fit reads supported."""
        monkeypatch.setattr(_support, "design_width", lambda *args, **kwargs: None)
        assert label_of(tmle(), plain(500, 100)).label == "supported"

    def test_a_shared_cap_prints_its_own_text(self) -> None:
        """At 100 clusters T12 matches, and the text claims no narrow interval."""
        support = label_of(tmle(), clustered(100, 20, 20), row="T12")
        assert support.label == "experimental"
        assert "21 columns to 100 effective clusters (0.210 per cluster)" in support.reason
        assert "This label extends to 0.20 per cluster." in support.reason
        assert "narrow" not in support.reason
        assert label_of(tmle(), clustered(100, 20, 19), row="T12").label == "supported"

    def test_a_studied_cap_names_its_design(self) -> None:
        data = clustered(10, 40, 3)
        classification = classify(tmle(), data, ("ate",))
        assert classification.row is not None
        assert classification.row.id == "T11.in_sample"
        reason = design_width_reason(classification, "wald_t")
        assert reason is not None
        assert "4 columns to 10 effective clusters (0.400 per cluster)" in reason
        assert (
            "This label extends to 0.20 per cluster, or to 3 columns on 10 effective clusters."
            in reason
        )

    def test_few_events_name_the_rule(self) -> None:
        support = label_of(tmle(), rare(48), row="T01.binary")
        assert support.label == "experimental"
        assert (
            "The outcome model fits 4 columns to 48 effective events, or non-events if fewer "
            "(0.083 per event) and is evaluated on the same rows. This label needs at least 12.5 "
            "events per column. With fewer the residuals the interval reads can be too small, and "
            "the interval too narrow. Cross-fit (cross_fit=True)"
        ) in support.reason
        assert label_of(tmle(), rare(50), row="T01.binary").label == "supported"
        classification = classify(tmle(), rare(48), ("ate",))
        refit = design_width_reason(classification, "bootstrap")
        assert refit is not None
        assert "events per column for this kind of interval." in refit
        assert "narrow" not in refit
        assert design_width_reason(classification, "point") is None

    def test_a_learned_rule_with_few_events_keeps_its_own_advice(self) -> None:
        classification = classify(tmle(**learned(GLM())), rare(48), ("value",))
        reason = str(design_width_reason(classification, "wald"))
        assert "4 columns to 48 effective events" in reason
        assert reason.endswith("the cross-fitted learned-rule value, a different target.")

    def test_a_studied_design_names_its_events(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pair = {"T01.binary": (StudiedDesign(3, 160, "events"),)}
        monkeypatch.setattr(_support_rows, "STUDIED_DESIGNS", pair)
        reason = label_of(tmle(), rare(48), row="T01.binary").reason
        assert "at least 12.5 events per column, or at most 3 columns on 40 events." in reason
        assert label_of(tmle(), rare(40, covariates=2), row="T01.binary").label == "supported"

    def test_an_arm_without_events_prints_no_ratio(self) -> None:
        classification = classify(tmle(outcome_by_arm=True), rare(70, treated=70), ("ate",))
        reason = str(design_width_reason(classification, "wald"))
        assert "3 columns to 0 effective events" in reason
        assert "inf" not in reason.split(" and is evaluated")[0]

    def test_the_summary_names_the_events(self) -> None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            printed = " ".join(quiet(tmle(), rare(48)).summary().split())
        assert "too many columns for the rows, clusters or events it was both fitted" in printed

    def test_a_continuous_outcome_counts_no_events(self) -> None:
        frame = frame_of(2_000, 3, family="gaussian")
        frame["Y"] = np.where(np.arange(2_000) < 10, frame["Y"], 0.0)
        width = design_width(tmle(), data_of(frame), ("ate",))
        assert width is not None
        assert (width.unit, width.past) == ("rows", False)

    def test_an_arm_names_its_events(self) -> None:
        classification = classify(tmle(outcome_by_arm=True), rare(100, treated=70), ("ate",))
        reason = design_width_reason(classification, "wald")
        assert reason is not None
        assert (
            "3 columns to 30 effective events, or non-events if fewer, in the treatment group "
            "with the fewest (0.100 per event)"
        ) in reason

    def test_a_ratio_that_rounds_to_its_limit_prints_more_digits(self) -> None:
        reason = label_of(tmle(), plain(1_049, 20)).reason
        assert "(0.02002 per row)" in reason

    @pytest.mark.parametrize("kind", ["bootstrap", "bootstrap_bca", "bootstrap_band"])
    def test_a_refit_interval_carries_the_neutral_text(self, kind: Any) -> None:
        classification = classify(tmle(), plain(500, 20), ("ate",))
        reason = design_width_reason(classification, kind)
        assert reason is not None
        assert "This label extends to 0.02 for this kind of interval." in reason
        assert "narrow" not in reason

    @pytest.mark.parametrize("route", ["linearized", "refit"])
    def test_a_replicate_refit_carries_the_neutral_text(self, route: Any) -> None:
        """One replicate file, wide on rows treated whole: only the linearized text says narrow."""
        data = replicate_file(9, whole=True)
        classification = classify(tmle(replicate_variance=route), data, ("ate",))
        reason = design_width_reason(classification, "wald_t")
        assert reason is not None
        assert "10 columns to 38.3 effective clusters (0.261 per cluster)" in reason
        assert (NARROW in reason) == (route == "linearized")
        assert ("This label extends to 0.02 for this kind of interval." in reason) == (
            route == "refit"
        )

    def test_the_point_of_an_ordinary_fit_keeps_its_label(self) -> None:
        classification = classify(tmle(), plain(500, 20), ("ate",))
        assert design_width_reason(classification, "point") is None
        assert design_width_reason(classification, "wald") is not None

    @pytest.mark.parametrize("kind", ["point", "wald"])
    def test_a_learned_rule_loses_its_point_label_too(self, kind: Any) -> None:
        estimator = tmle(**learned(DeclaredLogistic()))
        classification = classify(estimator, plain(2_000, 5), ("value",))
        reason = design_width_reason(classification, kind)
        assert reason is not None
        assert "at most 6 columns on at least 2,000 rows" in reason
        assert "a different target" in reason
        assert "does not declare" not in reason

    def test_an_undeclared_learned_rule_says_why(self) -> None:
        estimator = tmle(**learned(UndeclaredLogistic()))
        classification = classify(estimator, plain(2_000, 2), ("value",))
        reason = str(design_width_reason(classification, "wald"))
        assert "at least 3 columns" in reason
        assert "does not declare how many columns it fits (cleverly_design_columns)" in reason

    def test_a_transform_that_cannot_be_read_names_its_error(self) -> None:
        rejecting = make_pipeline(
            SplineTransformer(knots=np.array([[0.0, 0.0], [0.5, 0.5], [1.0, 1.0]])),
            LogisticRegression(),
        )
        support = label_of(tmle(outcome_learner=rejecting), plain(500, 3), row="T01.binary")
        assert support.label == "experimental"
        assert "could not be read (ValueError)" in support.reason

    @pytest.mark.parametrize("declared", [False, True])
    def test_the_advice_follows_the_outcomes_scale(self, declared: bool) -> None:
        settings = {"q_bounds": (-10.0, 10.0)} if declared else {}
        estimator = tmle(outcome_learner=LinearRegression(), **settings)
        reason = label_of(estimator, plain(500, 20, family="gaussian")).reason
        assert ("declared as q_bounds" in reason) == (not declared)
        assert ("Cross-fit (cross_fit=True), or" in reason) == declared


class TestNotCounted:
    """Fits whose outcome regression is not evaluated on its own training rows, or is not read."""

    @pytest.mark.parametrize(
        "settings",
        [
            {"cross_fit": True},
            {"cross_fit": True, "cv_evaluation": True},
            {"cross_fit": True, "targeting_scheme": "fold"},
        ],
        ids=["stacked", "fold_evaluated", "fold_targeted"],
    )
    def test_a_cross_fitted_fit_has_no_width(self, settings: dict[str, Any]) -> None:
        assert design_width(tmle(**settings), plain(500, 100), ("ate",)) is None

    def test_adaptive_iptw_has_no_width(self) -> None:
        estimator = AdaptiveIPTW(treatment_learner=GLM(), estimands=("ate",), cross_fit=False)
        assert design_width(estimator, plain(500, 100), ("ate",)) is None

    def test_a_retarget_that_reads_no_outcome_has_no_width(self) -> None:
        assert design_width(tmle(), plain(500, 100), ("ate",), fits_outcome=False) is None

    def test_an_adaptive_learner_keeps_its_own_reason(self) -> None:
        estimator = tmle(outcome_learner=DecisionTreeRegressor())
        assert design_width(estimator, plain(500, 100), ("ate",)) is None

    def test_a_wide_mechanism_and_reduced_regression_do_not_count(self) -> None:
        wide = make_pipeline(PolynomialFeatures(3), LogisticRegression())
        settings: dict[str, Any] = {"treatment_learner": wide}
        for estimator in (
            tmle(**settings),
            DRTMLE(
                outcome_learner=GLM(),
                reduced_outcome_learner=products(),
                cross_fit=False,
                estimands=("ate",),
                **settings,
            ),
        ):
            width = design_width(estimator, plain(500, 9), ("ate",))
            assert width is not None
            assert (width.columns, width.past) == (10, False)

    def test_a_constant_regression_beside_a_wide_mechanism(self) -> None:
        width = design_width(
            tmle(outcome_learner=DummyClassifier(strategy="prior")), plain(500, 100), ("ate",)
        )
        assert width is not None
        assert (width.columns, width.past) == (0, False)


# -------------------------------------------------------------------------------- the surfaces


@pytest.fixture(scope="module")
def wide() -> Any:
    """A 500-row fit with 21 columns, a bootstrap and a band."""
    return quiet(
        tmle(estimands=("ate", "ey1", "ey0"), simultaneous=True, n_bootstrap=20, n_jobs=1),
        plain(500, 20),
    )


OPENING = "The outcome model fits 21 columns to 500 effective rows (0.042 per row)"


def flat(text: str) -> str:
    """``text`` on one line."""
    return " ".join(text.split())


class TestSurfaces:
    """The reason appears once wherever an estimate is read."""

    def test_the_two_intervals_of_one_fit_word_it_apart(self, wide: Any) -> None:
        estimate = wide["ate"]
        assert estimate.support.label == "experimental"
        assert estimate.support.reason.count(OPENING) == 1
        assert NARROW in estimate.support.reason
        resampled = estimate.bootstrap.support
        assert resampled.reason.count(OPENING) == 1
        assert NARROW not in resampled.reason

    @pytest.mark.parametrize("band", ["simultaneous", "bootstrap"])
    def test_a_band_states_the_width_once(self, wide: Any, band: str) -> None:
        if band == "simultaneous":
            support = wide.simultaneous.support
        else:
            estimates = [wide[name].support for name in ("ate", "ey1", "ey0")]
            classification = classify(tmle(), plain(500, 20), ("ate",))
            support = _support.band_support(
                classification, "influence_curve", estimates, kind="bootstrap_band"
            )
        assert support.label == "experimental"
        assert support.reason.count(OPENING) == 1

    @pytest.mark.parametrize("detail", ["standard", "full"])
    def test_a_summary_states_it_once(self, wide: Any, detail: str) -> None:
        summary = wide.summary() if detail == "standard" else wide.summary(detail="full")
        assert "wide_design" in summary.note_codes
        assert "in_sample_flexible" not in summary.note_codes
        text = flat(summary.as_text())
        assert text.count("The outcome model has too many columns") == 1
        assert "This label extends" not in text
        estimates = summary.note("interval_assumptions").text
        assert "† Read the caution for this interval." in estimates
        assert estimates.count("ate, ey1, ey0: see the warning about too many columns.") == 1
        assert "interval of ate, ey1 and ey0. Cross-fit" in summary.note("wide_design").text
        assert (
            "The cautions above apply to the band too." in summary.note("simultaneous_bands").text
        )
        assert (
            "The cautions above apply to the bootstrap too."
            in summary.note("bootstrap_cautions").text
        )
        assert "Try cross-fitting." not in text

    def test_the_band_keeps_distinct_gaps_around_the_width(self, wide: Any) -> None:
        from cleverly._cautions import Caution

        band = wide.simultaneous
        own = Caution("thin_data", "few_clusters", 8, 40, "clusters")
        reason = f"Unmeasured family. {band.support.reason} Unmeasured level."
        gaps = ("The family is fixed in advance.", "The level is fixed in advance.")
        changed = replace(
            band,
            support=replace(band.support, reason=reason),
            cautions=(*band.cautions, own),
            assumptions=(*band.assumptions, *gaps),
        )
        result = replace(wide, simultaneous=changed)
        for detail in ("short", "full"):
            text = result.summary(detail=detail).note("simultaneous_bands").text
            alone = changed.summary(detail=detail).note("interval_assumptions").text
            assert "The cautions above apply to the band too." in text
            assert "fitted and evaluated on the same rows" not in text
            assert alone.count("fitted and evaluated on the same rows") == 1
            for shown in (text, alone):
                assert all(shown.count(gap) == 1 for gap in gaps)
                assert shown.count("about 8 effective clusters") == 1
                assert own.advice() in shown
                assert OPENING not in shown and NARROW not in shown
                assert "Unmeasured family" not in shown and "Unmeasured level" not in shown
        assert changed.support.reason == reason

    def test_a_flexible_mechanism_keeps_its_own_advice(self) -> None:
        """Fewer covariates do not help the mechanism, so both notes are printed."""
        forest = RandomForestClassifier(n_estimators=5, min_samples_leaf=50, random_state=0)
        fit = quiet(tmle(treatment_learner=forest), plain(500, 20))
        assert {"wide_design", "in_sample_flexible"} <= set(fit.summary().note_codes)
        basis = quiet(tmle(outcome_learner=products()), plain(500, 5))
        assert "wide_design" in basis.summary().note_codes
        assert "in_sample_flexible" not in basis.summary().note_codes

    def test_an_unread_width_does_not_claim_too_many_columns(self) -> None:
        fit = quiet(tmle(outcome_learner=BrokenDeclaration()), plain(2_000, 2))
        note = fit.summary().note("wide_design").text
        assert "could not count the columns" in note
        assert "too many columns" not in note
        assert "see the warning about columns that could not be counted" in str(fit.summary())

    def test_exported_rows_and_the_plot_carry_it(self, wide: Any) -> None:
        exported = wide.to_frame()
        assert "support" not in exported
        assert exported["cautions"].str.contains("same_rows").all()
        notes = " ".join(estimate_interval(wide["ate"]).notes)
        assert "evaluated on the same rows" in notes

    def test_the_assessment_carries_it(self, wide: Any) -> None:
        report = wide.assess()
        items = [*report.validation.items, *report.diagnostics.items, *report.sensitivity.items]
        item = next(item for item in items if item.name == "nuisance_models")
        assert "fitted and evaluated on the same rows" in item.detail

    def test_a_contrast_and_a_loaded_result_carry_it(self, wide: Any, tmp_path: Any) -> None:
        loaded = cleverly_load(wide.save(tmp_path / "fit.cleverly"))
        assert loaded["ate"].support == wide["ate"].support
        assert OPENING in plain_support_reason(loaded["ate"].support.reason)
        derived = wide.contrast(lambda p: p[0] - p[1], ["ey1", "ey0"])
        assert derived.support.label == "experimental"
        assert derived.support.reason.count(OPENING) == 1

    def test_a_retarget_carries_it(self, wide: Any) -> None:
        estimator, data = tmle(), plain(500, 20)
        estimates, _ = estimator.retarget(
            data, wide.repeats[0].nuisance, estimands=("ate",), g_bounds=(0.1, 0.9)
        )
        assert estimates["ate"].support.reason.count(OPENING) == 1

    def test_a_collaborative_fit_carries_it(self) -> None:
        estimator = CTMLE(
            outcome_learner=GLM(),
            treatment_learner=GLM(),
            cross_fit=False,
            estimands=("ate",),
            simultaneous=False,
        )
        width = design_width(estimator, plain(500, 20), ("ate",))
        assert width is not None
        assert width.past


# -------------------------------------------------------------------------------- the audited draws

#: The audit's cells: rows, columns and the penalty at 500 rows.
AUDITED = {
    "w125": (0, 500, 125, 1.0),
    "w250": (0, 500, 250, 1.0),
    "strong": (0, 500, 250, 50.0),
    "larger": (1, 1_000, 250, 1.0),
}


@pytest.mark.parametrize("cell", AUDITED)
def test_the_audited_draws_name_their_width(cell: str) -> None:
    """Stage 1, draws 0 to 19, of the audit that found the label (row X237) read past the limit."""
    block, n, p, penalty = AUDITED[cell]
    estimator = tmle(
        outcome_learner=Ridge(alpha=penalty * (n / 500) ** 0.75),
        treatment_learner=DummyClassifier(strategy="prior"),
    )
    for index in range(20):
        seed = [20261219, 505, 1, block, index]
        rng = np.random.default_rng(np.random.SeedSequence([*seed, 0]))
        x = rng.normal(size=(n, 250))[:, :p] * (25 / (25 + np.arange(p)))
        frame = pd.DataFrame(x, columns=[f"W{k + 1}" for k in range(p)])
        frame["A"] = rng.binomial(1, 0.5, n).astype(float)
        frame["Y"] = x[:, 0] + 0.25 * frame["A"] + rng.normal(size=n)
        support = label_of(estimator, data_of(frame), row="T01.continuous")
        assert support.label == "experimental"
        assert f"fits {p + 1} columns to {n:,} effective rows" in support.reason
        assert NARROW in support.reason


# ------------------------------------------------------------ the columns of a cross-fitted fit


def _products(learner: Any) -> Any:
    return make_pipeline(PolynomialFeatures(2, include_bias=False), learner)


def _hidden(learner: Any) -> Any:
    """``learner`` behind a step whose columns the count does not read."""
    basis = ColumnTransformer([("products", PolynomialFeatures(2), slice(0, 4))])
    return make_pipeline(basis, learner)


def _isotonic(learner: Any) -> Any:
    """``learner`` calibrated by a step function whose steps the data choose."""
    return CalibratedClassifierCV(learner, method="isotonic")


class SubclassedLogistic(LogisticRegression):
    """A linear model whose class the count does not know."""


class HoldsAModel(BaseEstimator):
    """A class of the user's own around a model with products."""

    def __init__(self) -> None:
        self.model = _products(LogisticRegression())


def _search(learner: Any) -> Any:
    return GridSearchCV(learner, {})


def _swapping(models: list[Any]) -> Any:
    """A search over the last model of a pipeline whose template holds a forest."""
    template = Pipeline([("scaler", StandardScaler()), ("model", RandomForestClassifier())])
    return GridSearchCV(template, {"model": models})


@pytest.mark.parametrize(
    ("outcome", "treatment", "count"),
    [
        (LogisticRegression(), LogisticRegression(), 4.0),
        # Four covariates have ten squares and products, and four products with the treatment.
        (_products(LogisticRegression()), LogisticRegression(), 4.0 + 10.0 + 4.0),
        (LogisticRegression(), _products(LogisticRegression()), 14.0),
        (RandomForestClassifier(), LogisticRegression(), 4.0),
        (RandomForestClassifier(), RandomForestClassifier(), None),
        (None, None, None),
        (
            RandomForestClassifier(),
            SuperLearner([RandomForestClassifier(), GLM(interactions=2)]),
            10.0,
        ),
        (LogisticRegression(), DeclaredLogistic(), 10.0),
        (LogisticRegression(), BrokenDeclaration(), float("inf")),
        # A declared family without a declared width gives a lower bound and not a count.
        (LogisticRegression(), UndeclaredLogistic(), float("inf")),
        # A step that rescales its columns one by one does not hide the products after it.
        (LogisticRegression(), make_pipeline(MinMaxScaler(), LogisticRegression()), 4.0),
        (
            LogisticRegression(),
            make_pipeline(MinMaxScaler(), PolynomialFeatures(2), LogisticRegression()),
            14.0,
        ),
        # Products from the second degree on leave out the treatment column that a count subtracts.
        (
            make_pipeline(PolynomialFeatures((2, 2), interaction_only=True), LogisticRegression()),
            LogisticRegression(),
            float("inf"),
        ),
        (LogisticRegression(), _hidden(LogisticRegression()), float("inf")),
        (LogisticRegression(), _hidden(SGDClassifier()), float("inf")),
        (LogisticRegression(), _hidden(RandomForestClassifier()), 4.0),
        (LogisticRegression(), _search(_products(LogisticRegression())), float("inf")),
        (LogisticRegression(), _search(LogisticRegression()), 4.0),
        (LogisticRegression(), SGDClassifier(), 4.0),
        (
            LogisticRegression(),
            SuperLearner([RandomForestClassifier(), _hidden(LogisticRegression())]),
            float("inf"),
        ),
        # A Super Learner behind products fits them, and so does a linear model with no count here.
        (
            LogisticRegression(),
            make_pipeline(
                PolynomialFeatures(2), SuperLearner([RandomForestClassifier(), GLM()], n_folds=2)
            ),
            14.0,
        ),
        (LogisticRegression(), _products(SGDClassifier()), 14.0),
        (LogisticRegression(), _products(SuperLearner()), float("inf")),
        (LogisticRegression(), SuperLearner(), 4.0),
        (LogisticRegression(), _search(RandomForestClassifier()), 4.0),
        (LogisticRegression(), _hidden(MLPClassifier()), 4.0),
        # A search can raise the order of a GLM, and some networks and boosters hold a linear model.
        (LogisticRegression(), GridSearchCV(GLM(), {"interactions": [2]}), float("inf")),
        (LogisticRegression(), _products(MLPClassifier(activation="identity")), float("inf")),
        (LogisticRegression(), _products(MLPClassifier(())), float("inf")),
        (LogisticRegression(), _products(_search(MLPClassifier())), float("inf")),
        (
            LogisticRegression(),
            _products(GradientBoostingClassifier(init=LogisticRegression())),
            float("inf"),
        ),
        (LogisticRegression(), _products(GradientBoostingClassifier()), 4.0),
        # A search counts only where no setting that it tries puts a linear model in the tree's place.
        (LogisticRegression(), _swapping([_products(LogisticRegression())]), float("inf")),
        (LogisticRegression(), _swapping([RandomForestClassifier(), GLM()]), float("inf")),
        (LogisticRegression(), _swapping([RandomForestClassifier(max_depth=2)]), 4.0),
        (
            LogisticRegression(),
            GridSearchCV(RandomForestClassifier(), {"min_samples_leaf": [5, 50]}),
            4.0,
        ),
        (
            LogisticRegression(),
            _products(
                GridSearchCV(GradientBoostingClassifier(), {"init": ["zero", LogisticRegression()]})
            ),
            float("inf"),
        ),
        # Every other class and wrapper is unknown, and never passes for a narrow one.
        (LogisticRegression(), _products(LinearSVC()), float("inf")),
        (LogisticRegression(), _products(SubclassedLogistic()), float("inf")),
        (LogisticRegression(), HoldsAModel(), float("inf")),
        (LogisticRegression(), CalibratedClassifierCV(), float("inf")),
        (LogisticRegression(), CalibratedClassifierCV(LogisticRegression()), 4.0),
        (LogisticRegression(), _isotonic(LogisticRegression()), 4.0),
        (LogisticRegression(), _isotonic(GLM(interactions=2)), float("inf")),
        (LogisticRegression(), BaggingClassifier(_products(LogisticRegression())), float("inf")),
        (LogisticRegression(), VotingClassifier([("a", LogisticRegression())]), float("inf")),
        (_products(TransformedTargetRegressor()), LogisticRegression(), float("inf")),
        (_products(RANSACRegressor()), LogisticRegression(), float("inf")),
    ],
    ids=str,
)
def test_the_columns_that_a_cross_fitted_fit_builds(
    outcome: Any, treatment: Any, count: float | None
) -> None:
    data = CausalData.from_frame(frame_of(200, 4), outcome="Y", treatment="A")
    estimator = SimpleNamespace(outcome_learner=outcome, treatment_learner=treatment)
    assert fitted_columns(estimator, data) == count


#: Learners that hold a part with no column count, whatever a search sets.
FLEXIBLE: tuple[Any, ...] = (
    None,
    RandomForestClassifier(),
    GradientBoostingClassifier(),
    MLPClassifier(),
    SuperLearner(),
    SuperLearner([RandomForestClassifier(), GLM(interactions=2)]),
    SuperLearner([RandomForestClassifier(), _hidden(LogisticRegression())]),
    make_pipeline(
        PolynomialFeatures(2), SuperLearner([RandomForestClassifier(), GLM()], n_folds=2)
    ),
    _hidden(RandomForestClassifier()),
    _products(GradientBoostingClassifier()),
    _products(SuperLearner()),
    _search(RandomForestClassifier()),
    _swapping([RandomForestClassifier(max_depth=2)]),
    GridSearchCV(RandomForestClassifier(), {"min_samples_leaf": [5, 50]}),
    CalibratedClassifierCV(RandomForestClassifier()),
    # The calibrator's steps have no count, whatever model it calibrates.
    _isotonic(LogisticRegression()),
    _isotonic(GLM()),
    _products(_isotonic(LogisticRegression())),
    SuperLearner([LogisticRegression(), _isotonic(LogisticRegression())]),
)
#: Learners with a count, and learners whose columns cannot be read, which every cap refuses.
NOT_FLEXIBLE: tuple[Any, ...] = (
    LogisticRegression(),
    _products(LogisticRegression()),
    SGDClassifier(),
    DeclaredLogistic(),
    SuperLearner([LogisticRegression(), GLM(interactions=2)]),
    _search(LogisticRegression()),
    DummyClassifier(),
    BrokenDeclaration(),
    UndeclaredLogistic(),
    _hidden(LogisticRegression()),
    _search(_products(LogisticRegression())),
    _swapping([RandomForestClassifier(), GLM()]),
    MLPClassifier(activation="identity"),
    GradientBoostingClassifier(init=LogisticRegression()),
    HoldsAModel(),
    CalibratedClassifierCV(),
    CalibratedClassifierCV(LogisticRegression()),
    BaggingClassifier(_products(LogisticRegression())),
    LinearSVC(),
)


@pytest.mark.parametrize(
    ("learner", "flexible"),
    [*((item, True) for item in FLEXIBLE), *((item, False) for item in NOT_FLEXIBLE)],
    ids=str,
)
def test_the_models_with_no_column_count(learner: Any, flexible: bool) -> None:
    """A model is named by its own learner alone, and only a part known to have no count names it."""
    data = CausalData.from_frame(frame_of(200, 4), outcome="Y", treatment="A")
    plain = LogisticRegression()
    for name in ("outcome", "treatment"):
        chosen = {"outcome_learner": plain, "treatment_learner": plain, f"{name}_learner": learner}
        estimator = SimpleNamespace(**chosen)
        assert uncounted_models(estimator, data) == ({name} if flexible else set())


def test_the_response_and_intermediate_models_are_named_too() -> None:
    """Each falls back to the treatment learner, and a model that does not run is not named."""
    forest, plain = RandomForestClassifier(), LogisticRegression()
    frame = frame_of(200, 4)
    seen = (np.arange(len(frame)) % 10 != 0).astype(float)
    missing = CausalData.from_frame(
        frame.assign(Seen=seen, Y=frame["Y"].where(seen == 1.0)),
        outcome="Y",
        treatment="A",
        delta="Seen",
    )
    held = CausalData.from_frame(
        frame.assign(Z=(frame.index % 2).astype(float)),
        outcome="Y",
        treatment="A",
        intermediate="Z",
    )
    recorded = CausalData.from_frame(
        frame.assign(DeltaA=seen, A=frame["A"].where(seen == 1.0)),
        outcome="Y",
        treatment="A",
        treatment_delta="DeltaA",
    )
    whole = CausalData.from_frame(frame, outcome="Y", treatment="A")
    for data, name, learner in (
        (missing, "response", "missingness_learner"),
        (held, "intermediate", "intermediate_learner"),
        (recorded, "response", "missingness_learner"),
    ):
        fallback = SimpleNamespace(outcome_learner=plain, treatment_learner=forest)
        assert uncounted_models(fallback, data) == {"treatment", name}
        # A declared mechanism fits no treatment model, and the other still falls back to it.
        assert uncounted_models(fallback, data, known_mechanism=True) == {name}
        own = SimpleNamespace(**vars(fallback), **{learner: plain})
        assert uncounted_models(own, data) == {"treatment"}
        only = SimpleNamespace(outcome_learner=plain, treatment_learner=plain, **{learner: forest})
        assert uncounted_models(only, data) == {name}
        assert uncounted_models(only, whole) == set()


@pytest.mark.parametrize(
    "step",
    [(1, False), ((1, 1), False), (1, True), ((1, 1), True), ((0, 1), False), ((0, 1), True)],
    ids=str,
)
@pytest.mark.parametrize(
    ("rest", "bound"),
    [
        ([SplineTransformer(n_knots=2, degree=1), LogisticRegression()], 20),
        ([SplineTransformer(n_knots=5, degree=3), LogisticRegression()], 70),
        ([PolynomialFeatures(2, include_bias=False), LogisticRegression()], 65),
        ([GLM(interactions=2)], 65),
    ],
    ids=["two knots", "cubic", "products", "GLM"],
)
def test_a_step_that_returns_its_input_adds_no_column(
    step: Any, rest: list[Any], bound: int
) -> None:
    """The count is the rank that the model spans beside its intercept, as without the step."""
    degree, bias = step
    first = PolynomialFeatures(degree, include_bias=bias)
    x = np.random.default_rng(0).uniform(size=(400, 10))
    alone = design_columns(make_pipeline(*rest), 10).total
    built = np.asarray(make_pipeline(*rest[:-1]).fit_transform(x)) if rest[:-1] else x
    if isinstance(rest[-1], GLM):
        built = PolynomialFeatures(2, interaction_only=True).fit_transform(x)
    rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(x)), built])) - 1
    assert alone == rank
    counted = design_columns(make_pipeline(first, *rest), 10).total
    # Any other form is read as an expansion, whose count stays the upper bound that it was.
    skipped = not bias and degree in (1, (1, 1))
    assert counted == (rank if skipped else bound) and rank <= bound


def test_a_step_that_returns_its_input_keeps_the_treatment_columns() -> None:
    """The indicators stay indicators, so a spline of one still spans a single column."""
    spline = SplineTransformer(n_knots=5, degree=3)
    step = PolynomialFeatures(1, include_bias=False)
    for learner in (LogisticRegression(), GLM(interactions=2)):
        plain, behind = (
            design_columns(make_pipeline(*front, spline, learner), 6, 2, indicators=True)
            for front in ([], [step])
        )
        assert behind == plain


def test_a_random_search_that_draws_numbers_keeps_a_forest_without_columns() -> None:
    """Apart from the cases above, because a distribution has no stable name for a test."""
    data = CausalData.from_frame(frame_of(200, 4), outcome="Y", treatment="A")
    search = RandomizedSearchCV(RandomForestClassifier(), {"max_depth": randint(2, 9)})
    learners = {"outcome_learner": LogisticRegression(), "treatment_learner": search}
    assert fitted_columns(SimpleNamespace(**learners), data) == 4.0
    assert uncounted_models(SimpleNamespace(**learners), data) == {"treatment"}


def test_a_regression_per_arm_reads_no_treatment_column() -> None:
    data = CausalData.from_frame(frame_of(200, 4), outcome="Y", treatment="A")
    estimator = SimpleNamespace(
        outcome_learner=_products(LogisticRegression()),
        treatment_learner=LogisticRegression(),
        outcome_by_arm=True,
    )
    assert fitted_columns(estimator, data) == 14.0


def test_the_response_and_intermediate_models_count_too() -> None:
    """Both read the treatment beside the covariates, and default to the treatment learner.

    Neither reads the intermediate variable, and nor does the treatment model.
    """
    frame = frame_of(200, 4).assign(Z=lambda f: (f.index % 2).astype(float))
    frame["Seen"] = (np.arange(len(frame)) % 10 != 0).astype(float)
    frame.loc[frame["Seen"] == 0.0, "Y"] = np.nan
    plain = {"outcome_learner": LogisticRegression(), "treatment_learner": LogisticRegression()}
    wide = _products(LogisticRegression())
    whole = CausalData.from_frame(frame_of(200, 4), outcome="Y", treatment="A")
    missing = CausalData.from_frame(
        frame.drop(columns="Z"), outcome="Y", treatment="A", delta="Seen"
    )
    held = CausalData.from_frame(
        frame_of(200, 4).assign(Z=frame["Z"]), outcome="Y", treatment="A", intermediate="Z"
    )
    unread = frame_of(200, 4).assign(DeltaA=lambda f: (f.index % 10 != 0).astype(float))
    unread.loc[unread.index % 10 == 0, "A"] = np.nan
    recorded = CausalData.from_frame(unread, outcome="Y", treatment="A", treatment_delta="DeltaA")
    # Four covariates give 14 columns with squares and products, and 4 products with the treatment.
    for data, name, narrow, built in (
        (missing, "missingness_learner", 4.0, 18.0),
        (held, "intermediate_learner", 5.0, 18.0),
        (recorded, "missingness_learner", 4.0, 14.0),
    ):
        assert fitted_columns(SimpleNamespace(**plain), data) == narrow
        chosen = SimpleNamespace(**plain, **{name: wide})
        assert fitted_columns(chosen, data) == built
        # A declared treatment mechanism leaves the learner that the other model falls back to.
        fallback = SimpleNamespace(**{**plain, "treatment_learner": wide})
        assert fitted_columns(fallback, data, known_mechanism=True) == built
        # The treatment model reads the covariates alone, and the other learner stays narrow.
        assert (
            fitted_columns(SimpleNamespace(**vars(fallback), **{name: LogisticRegression()}), data)
            == 14.0
        )
        # Control: a fit that runs no such model does not count its learner.
        assert fitted_columns(chosen, whole) == 4.0


def test_the_treatment_model_counts_the_covariates_declared_for_it() -> None:
    wide = _products(LogisticRegression())
    plain = {"outcome_learner": LogisticRegression(), "treatment_learner": LogisticRegression()}
    frame = frame_of(200, 4)
    names = [name for name in frame.columns if name not in ("Y", "A")]
    frame["Seen"] = 1.0
    frame.loc[::10, "Seen"], frame.loc[::10, "Y"] = 0.0, np.nan
    # Squares and products of 0, 1, 2 and 4 covariates. The outcome model has the four main terms.
    for declared, count in (([], 4.0), (names[:1], 4.0), (names[:2], 5.0), (None, 14.0)):
        data = CausalData.from_frame(
            frame,
            outcome="Y",
            treatment="A",
            covariates=names,
            delta="Seen",
            treatment_covariates=declared,
        )
        treatment = SimpleNamespace(
            **{**plain, "treatment_learner": wide}, missingness_learner=LogisticRegression()
        )
        assert fitted_columns(treatment, data) == count
        # The response model reads every covariate and the treatment, whatever is declared.
        response = SimpleNamespace(**plain, missingness_learner=wide)
        assert fitted_columns(response, data) == 18.0


def test_a_declared_mechanism_fits_no_columns() -> None:
    data = CausalData.from_frame(frame_of(200, 4), outcome="Y", treatment="A")
    estimator = SimpleNamespace(
        outcome_learner=LogisticRegression(), treatment_learner=_products(LogisticRegression())
    )
    assert fitted_columns(estimator, data, known_mechanism=True) == 4.0
