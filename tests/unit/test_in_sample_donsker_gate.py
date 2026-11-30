"""B2: the Donsker gate on every in-sample fit (X129 PR 2).

An in-sample fit fits and predicts each nuisance on the same rows, so its interval's remainder
vanishes only when each nuisance learner lies in a Donsker class (:func:`cleverly._support.donsker`).
On every dependence tier, an in-sample key whose learners include one outside those classes
carries the soft qualifier ``in_sample_adaptive``: the row still matches, and every kind but the
point reads experimental with :data:`cleverly._support.IN_SAMPLE_ADAPTIVE_REASON`. The point
estimate keeps its label, and B2 cites no study. On the ``t`` tier the few-cluster reason takes
precedence, and an in-sample learned rule reads its learners itself (condition C5a).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from cleverly import _support
from cleverly._support import (
    IN_SAMPLE_ADAPTIVE,
    IN_SAMPLE_ADAPTIVE_REASON,
    adaptive_nuisance_shortfall,
    classify,
)
from cleverly.datasets import make_longitudinal
from cleverly.estimators import DRTMLE, TMLE
from cleverly.longitudinal import LTMLE, SDR
from tests.studies import support_cases

pytestmark = pytest.mark.xdist_group("in_sample_donsker_gate")


def _forest_q() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)


def _point(estimator: Any, clusters: int | None = None) -> Any:
    frame = support_cases.frame(400, clusters=clusters)
    return classify(*support_cases._build(estimator, frame, ("ate",)))


# ------------------------------------------------------------------------------ point keys


@pytest.mark.parametrize(
    ("learners", "adaptive"),
    [
        ({"outcome_learner": _forest_q(), "treatment_learner": LogisticRegression()}, True),
        ({"outcome_learner": LogisticRegression(), "treatment_learner": _forest_q()}, True),
        ({}, True),
        (
            {"outcome_learner": LogisticRegression(), "treatment_learner": LogisticRegression()},
            False,
        ),
        (
            {
                "outcome_learner": make_pipeline(SplineTransformer(), LogisticRegression()),
                "treatment_learner": LogisticRegression(),
            },
            False,
        ),
    ],
    ids=["forest_q", "forest_g", "default", "logistic", "spline_pipeline"],
)
def test_an_in_sample_point_fit_reads_its_learners(
    learners: dict[str, Any], adaptive: bool
) -> None:
    classification = _point(TMLE(cross_fit=False, simultaneous=False, **learners))
    assert classification.row is not None, "the qualifier is soft: the row still matches"
    assert (IN_SAMPLE_ADAPTIVE in classification.key.qualifiers) is adaptive
    expected = IN_SAMPLE_ADAPTIVE_REASON.format(row=classification.row.id) if adaptive else None
    assert adaptive_nuisance_shortfall(classification, "wald") == expected
    # The point estimate keeps its label: the gate reads the interval's remainder.
    assert adaptive_nuisance_shortfall(classification, "point") is None


def test_a_cross_fitted_fit_keeps_its_row_with_a_forest() -> None:
    classification = _point(
        TMLE(
            cross_fit=True,
            n_folds=3,
            simultaneous=False,
            outcome_learner=_forest_q(),
            treatment_learner=_forest_q(),
        )
    )
    assert classification.row is not None
    assert IN_SAMPLE_ADAPTIVE not in classification.key.qualifiers
    assert adaptive_nuisance_shortfall(classification, "wald") is None


def test_drtmle_reads_its_explicit_reduced_regressions() -> None:
    """Mutation control: dropping the reduced regressions from the list fails this case."""
    estimator = DRTMLE(
        cross_fit=False,
        simultaneous=False,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        reduced_outcome_learner=RandomForestRegressor(n_estimators=10, random_state=0),
    )
    classification = _point(estimator)
    assert IN_SAMPLE_ADAPTIVE in classification.key.qualifiers
    plain = DRTMLE(
        cross_fit=False,
        simultaneous=False,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        reduced_outcome_learner=LinearRegression(),
    )
    assert IN_SAMPLE_ADAPTIVE not in _point(plain).key.qualifiers


def test_on_the_t_tier_the_few_cluster_reason_takes_precedence() -> None:
    classification = _point(
        TMLE(cross_fit=False, simultaneous=False, outcome_learner=_forest_q()), clusters=20
    )
    assert classification.key.dependence == "t"
    assert IN_SAMPLE_ADAPTIVE in classification.key.qualifiers
    reason = adaptive_nuisance_shortfall(classification, "wald_t")
    assert reason == _support.ADAPTIVE_IN_SAMPLE_REASON.format(row=classification.row.id)


def test_mutation_a_gate_restricted_to_the_t_tier_misses_the_iid_forest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: without the B2 qualifier, an iid in-sample forest fit reads supported."""
    estimator = TMLE(cross_fit=False, simultaneous=False, outcome_learner=_forest_q())
    assert adaptive_nuisance_shortfall(_point(estimator), "wald") is not None
    monkeypatch.setattr(_support, "donsker", lambda learner: True)
    assert adaptive_nuisance_shortfall(_point(estimator), "wald") is None


# ------------------------------------------------------------------------------ labels


def _frame() -> Any:
    rng = np.random.default_rng(0)
    w = rng.normal(size=(500, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])))
    y = rng.binomial(1, 1 / (1 + np.exp(-(0.5 * a + w[:, 1]))))
    import pandas as pd

    return pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})


def test_an_in_sample_forest_tmle_reads_experimental_with_its_interval_shown() -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = TMLE(
            cross_fit=False,
            simultaneous=False,
            outcome_learner=_forest_q(),
            treatment_learner=LogisticRegression(),
            random_state=0,
        ).fit(_frame(), outcome="Y", treatment="A", covariates=["W1", "W2"])
    estimate = result.single()["ate"]
    assert estimate.support.label == "experimental"
    assert "outside the Donsker classes" in estimate.support.reason
    assert "F28" not in estimate.support.evidence
    assert np.all(np.isfinite(estimate.ci))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = TMLE(
            cross_fit=False,
            simultaneous=False,
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
        ).fit(_frame(), outcome="Y", treatment="A", covariates=["W1", "W2"])
    assert "outside the Donsker classes" not in plain.single()["ate"].support.reason


# ------------------------------------------------------------------------- longitudinal


def _longitudinal(estimator: Any) -> Any:
    frame, _ = make_longitudinal(n=400, seed=3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def _sequential(cls: type, outcome: Any) -> Any:
    common: dict[str, Any] = {
        "outcome_learner": outcome,
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
        "n_folds": 1,
        "random_state": 0,
        "simultaneous": False,
    }
    return cls({"always": 1, "never": 0}, reference="never", **common)


@pytest.mark.parametrize("cls", [LTMLE, SDR], ids=["ltmle", "sdr"])
def test_an_in_sample_longitudinal_fit_reads_its_learners(cls: type) -> None:
    forest = RandomForestRegressor(n_estimators=10, max_depth=3, random_state=0)
    adaptive = _longitudinal(_sequential(cls, forest))
    reasons = [estimate.support.reason for _, estimate in adaptive.items()]
    assert reasons and all("outside the Donsker classes" in reason for reason in reasons)
    plain = _longitudinal(_sequential(cls, LinearRegression()))
    assert not any(
        "outside the Donsker classes" in estimate.support.reason for _, estimate in plain.items()
    )
