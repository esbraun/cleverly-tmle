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

import dataclasses
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LassoCV, LinearRegression, LogisticRegression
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
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.interventions import LearnedRule
from cleverly.longitudinal import LTMLE, SDR, SequentialGComputation
from cleverly.validation import _interpretation as interpretation
from tests.studies import support_cases

pytestmark = pytest.mark.xdist_group("in_sample_donsker_gate")


def _forest_q() -> RandomForestClassifier:
    return RandomForestClassifier(n_estimators=10, max_depth=3, random_state=0)


def _point(estimator: Any, clusters: int | None = None, *, known: bool = False) -> Any:
    frame = support_cases.frame(400, clusters=clusters, known=known)
    return classify(*support_cases._build(estimator, frame, ("ate",)))


class _DuckClassifier:
    """A learner with only ``fit`` and ``predict_proba``: no ``get_params``, no tags."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _DuckClassifier:
        self.p_ = float(np.mean(y))
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        p = np.full(len(X), self.p_)
        return np.column_stack([1 - p, p])


class _DeclaredDuckClassifier(_DuckClassifier):
    """The same learner, declared Donsker by the analyst."""

    cleverly_learner_family = "donsker"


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
            n_folds=10,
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


def test_drtmle_reads_its_reduced_treatment_regression_under_a_known_mechanism() -> None:
    """An inherited forest triggers ordinary targeting and leaves the primary gate.

    An explicit empty request still reads its unused learner. A simple explicit
    reduction overrides the forest and retains both guards.
    """
    common = {
        "cross_fit": False,
        "simultaneous": False,
        "outcome_learner": LogisticRegression(),
        "reduced_outcome_learner": LinearRegression(),
        "reduced_mechanism_residual_learner": LinearRegression(),
    }
    forest = DRTMLE(treatment_learner=_forest_q(), **common)
    screened = _point(forest, known=True).key
    assert dict(screened.options)["guard"] == ()
    assert IN_SAMPLE_ADAPTIVE not in screened.qualifiers
    empty = DRTMLE(guard=(), treatment_learner=_forest_q(), **common)
    assert IN_SAMPLE_ADAPTIVE in _point(empty, known=True).key.qualifiers
    assert IN_SAMPLE_ADAPTIVE in _point(forest).key.qualifiers
    explicit = DRTMLE(
        treatment_learner=_forest_q(), reduced_treatment_learner=LogisticRegression(), **common
    )
    assert dict(_point(explicit, known=True).key.options)["guard"] == ("Q", "g")
    assert IN_SAMPLE_ADAPTIVE not in _point(explicit, known=True).key.qualifiers
    plain = DRTMLE(treatment_learner=LogisticRegression(), **common)
    assert IN_SAMPLE_ADAPTIVE not in _point(plain, known=True).key.qualifiers


def test_a_derivative_ctmle_reads_its_own_l1_mechanism() -> None:
    """C-TMLE0 fits its treatment mechanism on the package's L1 path and reads no treatment
    learner, so only its outcome learner can trip the gate (the tutorial's C10 fit)."""
    plain = CTMLE(strategy="derivative", cross_fit=False, outcome_learner=LogisticRegression())
    assert IN_SAMPLE_ADAPTIVE not in _point(plain).key.qualifiers
    forest = CTMLE(strategy="derivative", cross_fit=False, outcome_learner=_forest_q())
    assert IN_SAMPLE_ADAPTIVE in _point(forest).key.qualifiers


def test_a_duck_typed_learner_reads_adaptive_unless_declared() -> None:
    adaptive = TMLE(
        cross_fit=False,
        simultaneous=False,
        outcome_learner=LogisticRegression(),
        treatment_learner=_DuckClassifier(),
    )
    assert IN_SAMPLE_ADAPTIVE in _point(adaptive).key.qualifiers
    declared = TMLE(
        cross_fit=False,
        simultaneous=False,
        outcome_learner=LogisticRegression(),
        treatment_learner=_DeclaredDuckClassifier(),
    )
    assert IN_SAMPLE_ADAPTIVE not in _point(declared).key.qualifiers


def test_a_learned_rule_key_reads_its_learners_itself() -> None:
    """B2 adds no second reason to an in-sample learned rule, which reads C5a in its key."""
    estimator = TMLE(
        cross_fit=False,
        simultaneous=False,
        learned_rule=LearnedRule(),
        estimands=("ey_optimal_rule",),
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
    )
    frame = support_cases.frame(400, known=True)
    classification = classify(*support_cases._build(estimator, frame))
    # No learned-rule fit has a row (X331, X332), and a key without one has no shortfall. The
    # row of another fit is planted, so the key alone decides.
    assert classification.row is None
    assert "outcome_learner_family" in dict(classification.key.options)
    plain = _point(TMLE(cross_fit=False, simultaneous=False, outcome_learner=_forest_q()))
    assert plain.row is not None and adaptive_nuisance_shortfall(plain, "wald") is not None
    forced = dataclasses.replace(
        classification,
        key=dataclasses.replace(
            classification.key, qualifiers=classification.key.qualifiers | {IN_SAMPLE_ADAPTIVE}
        ),
        row=plain.row,
    )
    assert adaptive_nuisance_shortfall(forced, "wald") is None


def test_on_the_t_tier_a_donsker_selecting_learner_takes_the_regime_reason() -> None:
    """LassoCV is Donsker, so in sample it reads the few-cluster reason, not the theory one."""
    classification = _point(
        TMLE(
            cross_fit=False,
            simultaneous=False,
            outcome_learner=LogisticRegression(),
            treatment_learner=LassoCV(),
        ),
        clusters=25,
    )
    assert classification.key.dependence == "t"
    assert IN_SAMPLE_ADAPTIVE not in classification.key.qualifiers
    reason = adaptive_nuisance_shortfall(classification, "wald_t")
    assert reason == _support.ADAPTIVE_UNMEASURED_REASON.format(row=classification.row.id)


def test_on_the_t_tier_the_few_cluster_reason_takes_precedence() -> None:
    classification = _point(
        TMLE(cross_fit=False, simultaneous=False, outcome_learner=_forest_q()), clusters=25
    )
    assert classification.key.dependence == "t"
    assert IN_SAMPLE_ADAPTIVE in classification.key.qualifiers
    reason = adaptive_nuisance_shortfall(classification, "wald_t")
    assert reason == _support.ADAPTIVE_IN_SAMPLE_REASON.format(row=classification.row.id)


def test_mutation_an_iid_forest_reads_supported_without_the_donsker_reading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The control: with every learner read as Donsker, an iid in-sample forest fit is supported.

    Before B2 only the ``t`` tier read the learner, so this is the label the gate moves.
    """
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


# ------------------------------------------------------------------------------- registry


def test_no_registered_study_label_moves() -> None:
    """Every observed study fit keeps each kind its row licenses; a built case that carries the
    qualifier does so only through the default library, which its builder leaves unset."""
    for case in support_cases.CASES:
        built = case.build()
        classification = support_cases.classification(case)
        if classification.row is None or IN_SAMPLE_ADAPTIVE not in classification.key.qualifiers:
            continue
        if isinstance(built, support_cases.Observed):
            moved = [
                kind
                for kind in sorted(classification.row.kinds)
                if adaptive_nuisance_shortfall(classification, kind)
            ]
            assert not moved, f"{case.row} ({case.slug}) moves {moved}"
            continue
        estimator, data, _ = built
        adaptive = [
            learner
            for learner in _support._in_sample_learners(estimator, data)
            if not _support.donsker(learner)
        ]
        assert adaptive and all(learner is None for learner in adaptive), (
            f"{case.row} ({case.slug}) reads {adaptive}"
        )


def test_an_unset_intermediate_learner_reads_the_treatment_learner() -> None:
    """Witness (X129 PR 4): the intermediate's mechanism falls back to the treatment learner,
    as ``TMLE`` resolves it, so an unset one beside a logistic treatment learner is Donsker.
    Read raw, ``None`` is the default library and reads adaptive."""
    from types import SimpleNamespace

    treatment = LogisticRegression()
    estimator = SimpleNamespace(
        outcome_learner=LinearRegression(), treatment_learner=treatment, intermediate_learner=None
    )
    data = SimpleNamespace(
        known_treatment=None,
        has_missing_outcome=False,
        has_missing_treatment=False,
        has_intermediate=True,
    )
    used = _support._point_nuisance_learners(estimator, data)
    assert used[-1] is treatment
    assert all(_support.donsker(learner) for learner in used)
    assert not _support.donsker(None), "control: the raw None would read adaptive"


# ------------------------------------------------------------- verdict rows (X129 PR 4)


def _point_fit(n: int, **learners: Any) -> Any:
    rng = np.random.default_rng(3)
    w = rng.normal(size=(n, 3))
    a = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])))
    y = rng.binomial(1, 1 / (1 + np.exp(-(w[:, 0] + a - 0.5))))
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "W3": w[:, 2], "A": a, "Y": y})
    options = {"n_folds": 5, "random_state": 0, "simultaneous": False, **learners}
    return TMLE(**options).fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3"])


def _placebo_row() -> Any:
    """The binary TMLE placebo row of the point refuter study."""
    (row,) = (
        row
        for row in interpretation.VERDICT_EVIDENCE
        if row.instrument == "placebo"
        and row.scope.methods == frozenset({"TMLE"})
        and row.scope.outcome_families == frozenset({"binomial"})
        and row.scope.nodes == frozenset({None})
    )
    return row


def _as_placebo(result: Any, row: Any) -> Any:
    """The configuration ``refute`` reads for a placebo at the row's replicate count."""
    configuration = interpretation.fit_configuration(result.single(), "ate")
    return dataclasses.replace(
        configuration,
        replicates=next(iter(row.scope.replicates)),
        placebo_draw=next(iter(row.scope.placebo_draws)),
    )


@pytest.mark.parametrize(
    "learner",
    [
        _forest_q(),
        make_pipeline(SplineTransformer(n_knots=4), LogisticRegression(max_iter=1000)),
    ],
    ids=["forest", "spline pipeline"],
)
def test_a_cross_fitted_fit_reads_the_verdict_with_any_learner(learner: Any) -> None:
    """A cross-fitted fit with a forest, or a pipeline no study ran, reads the row's verdict: the
    rows pin no learner, and another learner is covered under the rate condition. A learner with
    no ``get_params`` never reaches a verdict: the fit refuses it as a template it cannot clone."""
    row = _placebo_row()
    fit = _as_placebo(_point_fit(2000, outcome_learner=learner, treatment_learner=learner), row)
    assert row.scope.mismatches(fit) == []
    assert interpretation.resolve("placebo", row.rule, fit).licensed
    # Nonzero witness: the same fit in sample has its own mismatches.
    in_sample = dataclasses.replace(fit, cross_fitting="off", in_sample_adaptive=True)
    assert "in-sample learner outside the Donsker classes" in row.scope.mismatches(in_sample)


def test_an_in_sample_forest_mismatches_and_lasso_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An in-sample fit reads the Donsker condition from its learners: a forest is outside the
    classes and ``LassoCV`` inside. The mutation control makes every learner Donsker."""
    frame = support_cases.frame(400, y="continuous")

    def reading(outcome: Any) -> bool:
        result = TMLE(
            outcome_learner=outcome,
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=False,
            random_state=0,
            simultaneous=False,
        ).fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
        return interpretation.fit_configuration(result.single(), "ate").in_sample_adaptive

    forest = RandomForestRegressor(n_estimators=10, max_depth=3, random_state=0)
    assert reading(forest)
    assert not reading(LassoCV(cv=3))
    monkeypatch.setattr(interpretation, "donsker", lambda learner: True)
    assert not reading(forest), "control: the flag reads donsker"


def test_an_in_sample_sequential_g_computation_stays_descriptive_by_its_inference() -> None:
    """``SequentialGComputation`` in sample with ``LassoCV`` is Donsker, so no Donsker mismatch
    reads it; its plug-in inference status keeps every longitudinal row off it."""
    result = _longitudinal(_sequential(SequentialGComputation, LassoCV(cv=3)))
    for name, estimate in result.items():
        configuration = interpretation.fit_configuration(result, name)
        assert not configuration.in_sample_adaptive
        assert estimate.inference != "influence_curve"
        rows = [
            row
            for row in interpretation.VERDICT_EVIDENCE
            if row.scope.nodes is not None and None not in row.scope.nodes
        ]
        assert rows
        for row in rows:
            assert any(
                item.startswith("inference status") for item in row.scope.mismatches(configuration)
            )


def test_marginal_bounds_with_a_caller_quantile_learner_match_their_row() -> None:
    """A caller's quantile and pseudo-outcome learners leave the continuous bound's row
    covering the fit (X129 PR 4 removed the ``custom_learners`` feature)."""
    from sklearn.ensemble import GradientBoostingRegressor

    from cleverly.sensitivity import marginal_sensitivity_bounds

    rng = np.random.default_rng(0)
    n = 8000
    w = rng.normal(size=(n, 2))
    a = rng.binomial(1, 1 / (1 + np.exp(-w[:, 0])))
    y = w[:, 0] + a + rng.normal(size=n)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    fit = (
        TMLE(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(),
            random_state=0,
            q_bounds=(-12.0, 12.0),
            n_folds=5,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2"])
        .single()
    )
    bounds = marginal_sensitivity_bounds(
        fit,
        1.5,
        quantile_learner=lambda tau: GradientBoostingRegressor(
            loss="quantile", alpha=tau, n_estimators=20, max_depth=2, random_state=0
        ),
        pseudo_outcome_learner=RandomForestRegressor(n_estimators=10, max_depth=3, random_state=0),
    )
    (row,) = bounds.rows
    assert row.limit_reading is not None
    assert row.limit_reading.licensed, row.limit_reading.plain
