"""The one learner reading the support labels use (X129 PR 1).

:func:`cleverly._support.nuisance_class` reads a learner's class, or a marker it declares, as
``parametric``, ``donsker``, ``known`` or ``adaptive``. It certifies no learner: it states what the
theory can say of the class. :func:`~cleverly._support.donsker` is the theory gate, and
:func:`~cleverly._support.learner_family` the stacked-score reading. Each value has a witness on
both sides, so a reading that collapsed two values fails here.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.ensemble import (
    GradientBoostingRegressor,
    HistGradientBoostingClassifier,
    RandomForestRegressor,
)
from sklearn.feature_selection import SelectKBest
from sklearn.linear_model import (
    LassoCV,
    LinearRegression,
    LogisticRegression,
    LogisticRegressionCV,
    RidgeCV,
)
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from cleverly._support import (
    density_bins_reading,
    density_learner_family,
    density_learner_kind,
    donsker,
    learner_family,
    nuisance_class,
    nuisance_family,
    registered_rows,
)
from cleverly.learners import GLM, SuperLearner
from cleverly.survival import CoxHazard
from cleverly.survival.cox import StratifiedNelsonAalen


class _Marked(BaseEstimator, RegressorMixin):
    """A user class that declares its reading."""

    cleverly_learner_family = "donsker"


class _MarkedParametric(BaseEstimator, RegressorMixin):
    cleverly_learner_family = "parametric"


class _KnownDensity(BaseEstimator):
    cleverly_density = "known"


class _SubclassedLinear(LinearRegression):
    """A subclass is not the exact class, so it reads adaptive without a marker."""


@pytest.mark.parametrize(
    ("learner", "expected"),
    [
        (LinearRegression(), "parametric"),
        (LogisticRegression(), "parametric"),
        (GLM(), "parametric"),
        (_MarkedParametric(), "parametric"),
        (LassoCV(), "donsker"),
        (RidgeCV(), "donsker"),
        (LogisticRegressionCV(), "donsker"),
        (_Marked(), "donsker"),
        (make_pipeline(PolynomialFeatures(2), LogisticRegression()), "donsker"),
        (make_pipeline(StandardScaler(), SplineTransformer(), RidgeCV()), "donsker"),
        (SuperLearner(library=[LinearRegression(), LassoCV()]), "donsker"),
        (
            SuperLearner(library=[LinearRegression(), SuperLearner(library=[RidgeCV()])]),
            "donsker",
        ),
        ((CoxHazard("main"), StratifiedNelsonAalen()), "donsker"),
        (_KnownDensity(), "known"),
        (None, "adaptive"),
        (SuperLearner(), "adaptive"),
        (SuperLearner(library=[LinearRegression(), RandomForestRegressor()]), "adaptive"),
        (
            SuperLearner(
                library=[LinearRegression(), SuperLearner(library=[RandomForestRegressor()])]
            ),
            "adaptive",
        ),
        (RandomForestRegressor(), "adaptive"),
        (GradientBoostingRegressor(), "adaptive"),
        (HistGradientBoostingClassifier(), "adaptive"),
        (MLPRegressor(), "adaptive"),
        (DecisionTreeClassifier(), "adaptive"),
        (GridSearchCV(LinearRegression(), {"fit_intercept": [True, False]}), "adaptive"),
        (make_pipeline(SelectKBest(k=2), LinearRegression()), "adaptive"),
        (make_pipeline(PolynomialFeatures(2), RandomForestRegressor()), "adaptive"),
        (_SubclassedLinear(), "adaptive"),
        ((), "adaptive"),
        ((CoxHazard("main"), RandomForestRegressor()), "adaptive"),
    ],
    ids=lambda value: type(value).__name__ if not isinstance(value, str) else value,
)
def test_each_learner_reads_its_class(learner: Any, expected: str) -> None:
    assert nuisance_class(learner) == expected
    assert donsker(learner) is (expected != "adaptive")
    assert learner_family(learner) == ("parametric" if expected == "parametric" else "adaptive")


def test_a_donsker_learner_has_no_stacked_score() -> None:
    """The theory gate passes a penalized fit; the stacked-score reading does not."""
    assert donsker(LassoCV()) and learner_family(LassoCV()) == "adaptive"
    assert donsker(LinearRegression()) and learner_family(LinearRegression()) == "parametric"


def test_a_pipeline_of_parametric_steps_reads_donsker_not_parametric() -> None:
    """A fixed basis keeps the class Donsker, but only the exact class stacks its score."""
    pipeline = make_pipeline(PolynomialFeatures(2), LinearRegression())
    assert nuisance_class(pipeline) == "donsker"
    assert learner_family(pipeline) == "adaptive"
    assert isinstance(pipeline, Pipeline)


def test_the_shipped_hazard_learners_declare_donsker() -> None:
    for cls in (CoxHazard, StratifiedNelsonAalen):
        assert cls.cleverly_learner_family == "donsker"


@pytest.mark.parametrize(
    ("learner", "family", "kind"),
    [
        (_KnownDensity(), "known", "known"),
        (LogisticRegression(), "donsker", "learned"),
        (LogisticRegressionCV(), "donsker", "learned"),
        (HistGradientBoostingClassifier(), "adaptive", "learned"),
        (None, "adaptive", "learned"),
    ],
    ids=["known", "parametric", "penalized", "booster", "default"],
)
def test_the_density_readings(learner: Any, family: str, kind: str) -> None:
    """In sample a density reads known, donsker or adaptive; out of fold, known or learned."""
    assert density_learner_family(learner) == family
    assert density_learner_kind(learner) == kind


def test_the_bin_reading() -> None:
    assert density_bins_reading(SimpleNamespace(density_bins=None)) == "rule"
    assert density_bins_reading(SimpleNamespace(density_bins=40)) == 40
    assert density_bins_reading(SimpleNamespace()) == "rule"


def test_the_few_cluster_reading_stays_frozen() -> None:
    """The ``t``-tier reader keeps its own list: widening the Donsker reading does not move it."""
    for learner in (
        LassoCV(),
        make_pipeline(StandardScaler(), SplineTransformer(), LinearRegression()),
    ):
        assert donsker(learner)
        assert nuisance_family(learner) == "adaptive"
    assert nuisance_family(make_pipeline(PolynomialFeatures(2), LinearRegression())) == (
        "parametric"
    )


def test_only_the_g29_rows_stack_a_learner_score() -> None:
    """No other row names a learner (X129): ``stacked_score_learners`` is the G29 jackknife's."""
    stacked = {row.id for row in registered_rows() if row.stacked_score_learners}
    assert stacked
    assert all(row_id.startswith("G29.") for row_id in stacked), sorted(stacked)
