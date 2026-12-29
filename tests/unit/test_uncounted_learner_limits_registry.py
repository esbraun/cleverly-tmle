"""The sensitivity rows that need a column count for the models they name (X341).

The one-sided limits of a cross-fitted omitted-variable bound carry the squared error of the
treatment model, and a tilted interval that of the outcome model. The rows cap that error through
the columns a model builds. A tree, boosting, a network and the default library build none that
can be counted, so a fit with one of them for a named model is outside the row. Each witness here
has a mutation control that takes one part of the rule away.
"""

from __future__ import annotations

import pickle
import warnings
from collections.abc import Iterable
from dataclasses import replace
from functools import cache
from typing import Any

import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import cleverly.sensitivity.omitted_variable as ov
from cleverly.assessment import _robustness_item
from cleverly.estimators import TMLE
from cleverly.learners import SuperLearner
from cleverly.sensitivity._summaries import _limit_notes
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    CROWDING_CLAUSES,
    PLAIN_BOUND,
    VERDICT_EVIDENCE,
    CalibrationScope,
    FitConfiguration,
    LimitCauses,
    VerdictEvidence,
    fit_configuration,
    limit_causes,
    plain_mismatches,
    plain_scope,
    read_limits,
    resolve,
)
from tests.studies import ovb_limit_plain as study
from tests.unit.test_crowded_fits_registry import _inside

pytestmark = pytest.mark.xdist_group("uncounted_learner_limits_registry")

MODELS = ("treatment", "intermediate", "outcome", "response")
#: The intervals with a cap on columns. The global calibration tests cap them too, and there the
#: covariate caps answer for a model with no count.
CAPPED = [
    row
    for row in VERDICT_EVIDENCE
    if row.scope.columns_squared_per_row_max is not None
    and row.instrument in ("ovb_limit", "missingness_tilt_interval")
]


def _named(row: VerdictEvidence) -> set[str]:
    """The models that a row must name, from the theory of its instrument (plan, section 2)."""
    parts = set(row.rule.split("+"))
    if row.instrument == "missingness_tilt_interval" or "optimal_rule" in parts:
        return {"outcome"}
    # The representer of a bound is a product of these models.
    return {"treatment"} | (parts & {"intermediate", "response"})


def _faults(rows: Iterable[VerdictEvidence]) -> list[str]:
    """The rows whose scope does not follow the rule."""
    found = []
    for row in rows:
        scope, base = row.scope, _inside(row.scope)
        named = _named(row)
        if scope.counted_models != named or scope.methods is None or scope.arms is None:
            found.append(f"{row.instrument}/{row.rule}")
            continue
        assert scope.mismatches(base) == []
        for model in MODELS:
            fit = replace(base, uncounted_models=frozenset({model}))
            expected = [f"no column count for the {model} model"] if model in named else []
            assert scope.mismatches(fit) == expected, (row.rule, model)
            assert len(plain_mismatches(scope, fit)) == len(expected)
    return found


def test_every_row_that_caps_columns_names_its_models() -> None:
    counts: dict[str, int] = {}
    for row in CAPPED:
        counts[row.instrument] = counts.get(row.instrument, 0) + 1
    # Three plain rows, the plug-in row, eight learned rules and five in-sample features; 17 tilts.
    assert counts == {"ovb_limit": 17, "missingness_tilt_interval": 17}
    assert _faults(CAPPED) == []
    assert all(row.scope.counted_models is None for row in VERDICT_EVIDENCE if row not in CAPPED), (
        "no other row asks for a count"
    )
    for row in CAPPED:
        for models in (None, frozenset(MODELS) - _named(row)):
            loose = replace(row, scope=replace(row.scope, counted_models=models))
            assert _faults([loose]) == [f"{row.instrument}/{row.rule}"]


def test_a_scope_says_which_models_it_counts() -> None:
    scope = CalibrationScope(counted_models=frozenset({"intermediate", "treatment"}))
    text = "a column count for the treatment and intermediate models"
    assert text in scope.describe() and text in plain_scope(scope)
    fit = replace(_inside(CAPPED[0].scope), uncounted_models=frozenset(MODELS))
    assert scope.mismatches(fit) == ["no column count for the treatment and intermediate models"]


@pytest.mark.parametrize("row", CAPPED, ids=lambda row: f"{row.instrument}-{row.rule}")
def test_a_cross_fitted_sentence_leaves_out_the_models_it_counts(row: VerdictEvidence) -> None:
    clause = interpretation._uncounted_clause(_named(row))
    crossed = "off" not in (row.scope.cross_fitting or ())
    assert (clause in row.sentence) == crossed
    if not crossed:
        assert "in the Donsker classes is covered" in row.sentence


# ------------------------------------------------------------------------------- the bound


def _logistic() -> LogisticRegression:
    return LogisticRegression(max_iter=2000)


def _forest(**settings: Any) -> RandomForestClassifier:
    return RandomForestClassifier(20, min_samples_leaf=30, random_state=0, **settings)


#: Treatment learners with no column count.
TREATMENTS = {
    "boosting": lambda: HistGradientBoostingClassifier(
        max_iter=20, max_leaf_nodes=4, random_state=0
    ),
    "forest": _forest,
    "network": lambda: make_pipeline(
        StandardScaler(), MLPClassifier((4,), alpha=1.0, max_iter=60, random_state=0)
    ),
    "default library": lambda: None,
    "Super Learner": lambda: SuperLearner([_logistic(), _forest()], n_folds=2),
    "search": lambda: GridSearchCV(_forest(), {"max_depth": [2, 4]}, cv=2),
    "isotonic calibration": lambda: CalibratedClassifierCV(_logistic(), method="isotonic"),
}
#: Treatment learners with a count, beside the plain logistic model.
COUNTED = {"sigmoid calibration": lambda: CalibratedClassifierCV(_logistic())}
OUTCOMES = {
    "boosting": lambda: HistGradientBoostingRegressor(
        max_iter=20, max_leaf_nodes=4, random_state=0
    ),
    "default library": lambda: None,
}


COVARIATES = [name for name in study.draw("C5", 10, 0) if name not in ("Y", "A")]


@cache
def _fit(outcome: str = "linear", treatment: str = "logistic") -> Any:
    """The study's fit of its cell C5, with other learners."""
    estimator = TMLE(
        outcome_learner=OUTCOMES.get(outcome, LinearRegression)(),
        treatment_learner={**TREATMENTS, **COUNTED}.get(treatment, _logistic)(),
        n_folds=5,
        q_bounds=study.Q_BOUNDS,
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )
    # The default library is slow, and two covariates show the same rule.
    slow = "default library" in (outcome, treatment)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(
            study.draw("C5", 2000, 11),
            outcome="Y",
            treatment="A",
            covariates=COVARIATES[:2] if slow else COVARIATES,
        ).single()
    assert fit["ate"].support.label == "supported"
    return fit


def _rows_with(
    monkeypatch: pytest.MonkeyPatch, models: frozenset[str] | None, rule: str = PLAIN_BOUND
) -> None:
    """Mutation: the rows of one rule name other models."""
    monkeypatch.setattr(
        interpretation,
        "VERDICT_EVIDENCE",
        tuple(
            replace(row, scope=replace(row.scope, counted_models=models))
            if row in CAPPED and row.rule == rule
            else row
            for row in VERDICT_EVIDENCE
        ),
    )


@pytest.mark.parametrize("treatment", TREATMENTS)
def test_a_flexible_treatment_model_withdraws_the_limits(
    treatment: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    fit = _fit(treatment=treatment)
    assert fit.config.uncounted_models == {"treatment"}
    bound = ov.omitted_variable_bounds(fit, "ate")
    assert bound.limit_reading is not None and bound.rva_reading is not None
    assert bound.limit_reading.causes == LimitCauses(crowding="flexible_treatment")
    clause = CROWDING_CLAUSES["flexible_treatment"]
    assert bound.limit_reading.sentence == f"These limits are descriptive: {clause}."
    record = bound.to_dict()
    assert record["limit_licensed"] is False and clause in record["limit_sentence"]
    assert record["rva_limit_licensed"] is False
    # The limits and the robustness value share the cause, so one note states it.
    summary = bound.summary()
    assert summary.note_codes.count("limits_descriptive_crowding") == 1
    assert "limits_descriptive" not in summary.note_codes
    assert clause in summary.note("limits_descriptive_crowding").text
    value = ov.robustness_value(fit, "ate")
    assert value["limit_licensed"] is False and clause in value["limit_sentence"]
    assert "limits_descriptive_crowding" in value.summary().note_codes
    assert clause in _robustness_item(value, fit).detail
    # Mutation control: without the rule the row licenses the same limits.
    _rows_with(monkeypatch, None)
    loose = ov.omitted_variable_bounds(fit, "ate")
    assert loose.limit_reading is not None and loose.limit_reading.licensed
    assert (loose.ci_lower, loose.ci_upper) == (bound.ci_lower, bound.ci_upper)


def test_a_sigmoid_calibrated_logistic_model_keeps_the_limits() -> None:
    """A sigmoid adds two coefficients and no part without a count, so only the isotonic one loses."""
    fit = _fit(treatment="sigmoid calibration")
    assert fit.config.uncounted_models == frozenset()
    assert ov.omitted_variable_bounds(fit, "ate").limit_reading.licensed


@pytest.mark.parametrize("outcome", OUTCOMES)
def test_a_flexible_outcome_model_keeps_the_limits(
    outcome: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its squared error pushes both ends out, so the limits cover more."""
    fit = _fit(outcome=outcome)
    assert fit.config.uncounted_models == {"outcome"}
    assert ov.omitted_variable_bounds(fit, "ate").limit_reading.licensed
    # Mutation control: a row that names the outcome model withdraws them.
    _rows_with(monkeypatch, frozenset({"treatment", "outcome"}))
    assert ov.omitted_variable_bounds(fit, "ate").limit_descriptive


@pytest.mark.parametrize("flexible_first", [True, False])
def test_a_learner_changed_after_the_fit_changes_no_reading(flexible_first: bool) -> None:
    """The fit records its uncounted models, because the result keeps the caller's estimator."""
    pair = (_forest(), _logistic())
    fitted, later = pair if flexible_first else pair[::-1]
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=fitted,
        n_folds=5,
        q_bounds=study.Q_BOUNDS,
        estimands=("ate",),
        simultaneous=False,
        random_state=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(study.draw("C5", 2000, 11), outcome="Y", treatment="A").single()
    expected = {"treatment"} if flexible_first else set()
    fit.estimator.treatment_learner = later
    fit.assessment_cache.clear()
    for result in (fit, pickle.loads(pickle.dumps(fit))):
        assert fit_configuration(result, "ate").uncounted_models == expected
        reading = ov.omitted_variable_bounds(result, "ate").limit_reading
        assert reading is not None and reading.licensed is not flexible_first
    # Control: a result with no record reads the learner that it holds now.
    unread = replace(fit, config=replace(fit.config, uncounted_models="unread"))
    assert bool(fit_configuration(unread, "ate").uncounted_models) is not flexible_first


def test_a_width_fault_stands_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    """The label of an in-sample fit already states a width past its limit, or an unread one."""
    row = next(
        row for row in CAPPED if row.rule == PLAIN_BOUND and "off" in row.scope.cross_fitting
    )
    fit = replace(
        _inside(row.scope), uncounted_models=frozenset(MODELS), fitted_columns=float("inf")
    )

    def causes(width: Any) -> LimitCauses:
        return limit_causes("ovb_limit", PLAIN_BOUND, fit, width=width)

    for width in ("wide", "unread"):
        assert causes(width) == LimitCauses(width=width)
    assert causes(None) == LimitCauses(crowding="flexible_treatment")
    # Mutation control: a width that clears the count alone leaves the models.
    monkeypatch.setattr(
        interpretation,
        "without_columns",
        lambda item, width: item if width is None else replace(item, fitted_columns=None),
    )
    assert causes("wide").crowding == "flexible_treatment"


# ------------------------------------------------------------------------ the cause of a limit


def _covered(rule: str, **changes: Any) -> FitConfiguration:
    row = next(row for row in CAPPED if (row.instrument, row.rule) == ("ovb_limit", rule))
    return replace(_inside(row.scope), **changes)


#: What makes each kind of crowding on a row that names the model.
KINDS: dict[str, tuple[str, dict[str, Any]]] = {
    "covariates": (PLAIN_BOUND, {"covariates_per_row": 0.5}),
    "flexible_treatment": (PLAIN_BOUND, {"uncounted_models": frozenset({"treatment"})}),
    "flexible_intermediate": (
        "intermediate+learned_rule",
        {"uncounted_models": frozenset({"intermediate"})},
    ),
    "flexible_outcome": (
        "learned_rule+optimal_rule",
        {"uncounted_models": frozenset({"outcome"})},
    ),
    "flexible_response": ("response", {"uncounted_models": frozenset({"response"})}),
    "columns": (PLAIN_BOUND, {"fitted_columns": 900.0}),
    "uncounted": (PLAIN_BOUND, {"fitted_columns": float("inf")}),
}


def _notes(causes: LimitCauses, **beside: Any) -> list[tuple[str, str]]:
    found = _limit_notes("limits", causes, "ovb_limit", 0.95, **beside)
    return [(item.code, item.text) for item in found]


@pytest.mark.parametrize("kind", KINDS)
def test_each_kind_of_crowding_is_named_on_a_bound(kind: Any) -> None:
    rule, change = KINDS[kind]
    fit = _covered(rule, **change)
    assert set(KINDS) == set(CROWDING_CLAUSES)
    alone = limit_causes("ovb_limit", rule, fit)
    assert alone == LimitCauses(crowding=kind)
    assert _notes(alone) == [
        (
            "limits_descriptive_crowding",
            f"No validation study licenses the limits: {CROWDING_CLAUSES[kind]}. This can make "
            "these limits too short, so read them as descriptive.",
        )
    ]
    assert _notes(alone, beside=alone) == []
    # Another cause of the same row prints beside it.
    level = limit_causes("ovb_limit", rule, replace(fit, level=0.8))
    assert (level.levels, level.crowding) == ((0.95, 0.975), kind)
    strong = limit_causes("ovb_limit", rule, replace(fit, strength=5.0))
    assert strong.strength is not None and strong.crowding == kind
    assert [code for code, _ in _notes(level)] == [
        "limits_descriptive_level",
        "limits_descriptive_crowding",
    ]
    assert [code for code, _ in _notes(strong)] == [
        "limits_descriptive_strength",
        "limits_descriptive_crowding",
    ]
    # A fit that no row covers on another axis keeps the general note alone.
    other = limit_causes("ovb_limit", rule, replace(fit, arms=3))
    assert other == LimitCauses(configuration=True)
    assert [code for code, _ in _notes(other)] == ["limits_descriptive"]


def test_the_first_model_with_no_count_is_named_before_the_columns() -> None:
    rule = "intermediate+learned_rule"
    both = _covered(
        rule,
        uncounted_models=frozenset({"intermediate", "treatment"}),
        fitted_columns=float("inf"),
    )
    assert limit_causes("ovb_limit", rule, both).crowding == "flexible_treatment"
    wide = replace(both, covariates_per_row=0.5)
    assert limit_causes("ovb_limit", rule, wide).crowding == "covariates"
    # An in-sample fit outside the Donsker classes is another kind of fit, whichever model it is.
    response = _covered("response", uncounted_models=frozenset({"response"}))
    adaptive = replace(response, in_sample_adaptive=True)
    assert limit_causes("ovb_limit", "response", adaptive) == LimitCauses(configuration=True)


@pytest.mark.parametrize("instrument", ["evalue_limit", "msm_bound_limit"])
def test_the_other_instruments_name_no_crowding(instrument: str) -> None:
    """Their intervals have no such bias, so a crowded fit is another kind of fit, as before."""
    row = next(row for row in VERDICT_EVIDENCE if row.instrument == instrument)
    flexible = replace(_inside(row.scope), uncounted_models=frozenset(MODELS))
    assert limit_causes(instrument, row.rule, flexible) == LimitCauses()
    crowded = replace(flexible, covariates_per_row=0.5)
    assert limit_causes(instrument, row.rule, crowded) == LimitCauses(configuration=True)
    assert crowded.level is not None
    reading = read_limits(instrument, row.rule, crowded, crowded.level)
    assert reading.sentence == resolve(instrument, row.rule, crowded).sentence
