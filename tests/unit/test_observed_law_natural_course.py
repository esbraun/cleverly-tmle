"""The complete-outcome natural-course mean reads the observed law alone and fits no learner.

``ey_obs`` with complete outcomes is the weighted empirical mean of ``Y``, with the curve
``w (Y - psi)``. Its fit runs no outcome or treatment learner and plans none (X152-F1), and
it reports the numbers the fitted route reported. The controls show that the same estimand
beside an arm target, and the missing-outcome natural course, still fit their learners, and
that a reader that needs a nuisance refuses by name.

A binary outcome with one value on every row the outcome learner fits is refused before any
learner (X152-F3), while the learner-free natural-course mean of such an outcome reports the
constant. The attributable fraction refuses a zero observed risk with a ``DataError``, and a
zero score with a zero threshold is a solved equation.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

import cleverly
from cleverly import (
    CapabilityError,
    CausalStudy,
    DataError,
    NaturalCourseMean,
    PointTreatment,
    PopulationAttributableRisk,
)
from cleverly._support import score_reason
from cleverly.estimators import TMLE
from cleverly.targets.builtin import BUILTIN_TARGETS

COVARIATES = ("w0", "w1", "w2")


class Tripwire(BaseEstimator, ClassifierMixin):
    """A classifier that fails the test if any fit reaches it."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Tripwire:
        raise AssertionError("a learner was fitted for an estimand that reads no nuisance")

    def predict_proba(self, X: Any) -> Any:  # pragma: no cover - fit fails first
        raise AssertionError("a learner was asked to predict")


class Counting(LogisticRegression):
    """A logistic regression that counts its fits across clones."""

    calls: ClassVar[int] = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Counting:
        type(self).calls += 1
        return super().fit(X, y, sample_weight=sample_weight)


def _frame(n: int = 240, *, seed: int = 152, constant: float | None = None) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 3))
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.6 * w[:, 0])))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(-0.3 + 0.7 * a + 0.8 * w[:, 1]))))
    frame = pd.DataFrame(w, columns=list(COVARIATES))
    frame["A"] = a
    frame["Y"] = y.astype(float) if constant is None else constant
    frame["wt"] = rng.uniform(0.5, 2.0, size=n)
    frame["cl"] = np.repeat(np.arange(n // 4), 4)
    return frame


def _fit(frame: pd.DataFrame, learner: Any, **options: Any) -> Any:
    fit_options = {key: options.pop(key) for key in ("weights", "id") if key in options}
    estimands = options.pop("estimands", ("ey_obs",))
    estimator = TMLE(
        outcome_learner=learner,
        treatment_learner=learner,
        random_state=1,
        estimands=estimands,
        **options,
    )
    return estimator.fit(
        frame, outcome="Y", treatment="A", covariates=list(COVARIATES), **fit_options
    ).single()


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"cross_fit": False},
        {"weights": "wt"},
        {"id": "cl"},
        {"repeats": 3},
        {"cv_evaluation": True},
    ],
    ids=["stacked", "in_sample", "weighted", "clustered", "repeats", "fold_evaluated"],
)
def test_complete_natural_course_fits_no_learner_and_reports_the_weighted_mean(
    options: dict[str, Any],
) -> None:
    frame = _frame()
    result = _fit(frame, Tripwire(), **options)
    estimate = result.estimates["ey_obs"]
    weights = frame["wt"].to_numpy() if "weights" in options else None
    expected = float(np.average(frame["Y"].to_numpy(), weights=weights))
    assert estimate.psi == pytest.approx(expected, abs=1e-12)
    assert not result.nuisance.fits_outcome
    assert not result.nuisance.fits_treatment
    assert result.fluctuations == {}
    assert not result.config.fits_outcome and not result.config.fits_treatment


def test_complete_natural_course_curve_is_the_empirical_curve() -> None:
    frame = _frame()
    result = _fit(frame, Tripwire(), weights="wt")
    estimate = result.estimates["ey_obs"]
    y = frame["Y"].to_numpy()
    w = frame["wt"].to_numpy()
    w = w / w.mean()
    psi = float(np.average(y, weights=w))
    np.testing.assert_allclose(estimate.influence_curve, w * (y - psi), atol=1e-12)


def test_complete_natural_course_matches_the_fitted_learner_route() -> None:
    """The numbers equal those of a fit that does run its learners on the same rows.

    The ``ey_obs`` row of a joint ``ey_obs`` and ``ey`` fit is read from the same
    construction (``observed_mean``) after both learners ran, so the learner-free fit must
    report the same estimate, standard error and interval.
    """
    frame = _frame()
    alone = _fit(frame, Tripwire(), weights="wt").estimates["ey_obs"]
    joint = _fit(frame, LogisticRegression(), weights="wt", estimands=("ey_obs", "ey"))
    beside = joint.estimates["ey_obs"]
    assert alone.psi == pytest.approx(beside.psi, abs=1e-12)
    assert alone.std_error == pytest.approx(beside.std_error, rel=1e-10)
    assert alone.ci == pytest.approx(beside.ci, rel=1e-10)


@pytest.mark.parametrize("cross_fit", [True, False])
def test_complete_natural_course_plans_no_fits(cross_fit: bool) -> None:
    study = CausalStudy(
        _frame(), design=PointTreatment(outcome="Y", treatment="A", adjustment=COVARIATES)
    )
    effect = study.identify(NaturalCourseMean())
    plan = effect.planned_fits(
        outcome_learner=Counting(), treatment_learner=Counting(), cross_fit=cross_fit
    )
    assert plan.total_fits == 0
    Counting.calls = 0
    result = effect.estimate(
        outcome_learner=Counting(), treatment_learner=Counting(), cross_fit=cross_fit
    )
    assert Counting.calls == 0
    assert set(result.keys()) == {"ey_obs"}


@pytest.mark.parametrize(
    "estimands", [("ey_obs", "ate"), ("par",)], ids=["beside_ate", "attributable_risk"]
)
def test_natural_course_beside_an_arm_target_still_fits_its_learners(
    estimands: tuple[str, ...],
) -> None:
    """Mutation control: widening the skip to any request that reads ``ey_obs`` fails here."""
    Counting.calls = 0
    result = _fit(_frame(), Counting(), estimands=estimands)
    assert Counting.calls > 0
    assert result.nuisance.fits_outcome and result.nuisance.fits_treatment
    with pytest.raises(AssertionError, match="was fitted"):
        _fit(_frame(), Tripwire(), estimands=estimands)


def test_attributable_risk_plans_its_fits() -> None:
    study = CausalStudy(
        _frame(), design=PointTreatment(outcome="Y", treatment="A", adjustment=COVARIATES)
    )
    plan = study.identify(PopulationAttributableRisk(reference=0)).planned_fits(
        outcome_learner=Counting(), treatment_learner=Counting()
    )
    assert plan.total_fits > 0


def test_missing_outcome_natural_course_still_fits_the_outcome_regression() -> None:
    frame = _frame()
    rng = np.random.default_rng(7)
    frame["D"] = rng.binomial(1, 0.8, size=len(frame))
    frame.loc[frame["D"] == 0, "Y"] = np.nan
    Counting.calls = 0
    result = (
        TMLE(
            outcome_learner=Counting(),
            treatment_learner=Tripwire(),
            missingness_learner=Counting(),
            estimands=("ey_obs",),
            cross_fit=False,
            random_state=1,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=list(COVARIATES), delta="D")
        .single()
    )
    assert Counting.calls == 2
    assert result.nuisance.fits_outcome and not result.nuisance.fits_treatment


def test_readers_of_the_learner_free_fit(tmp_path: Any) -> None:
    result = _fit(_frame(), Tripwire())
    text = str(result.summary())
    assert "Outcome model" not in text and "Treatment model" not in text
    path = tmp_path / "ey_obs.cleverly"
    result.save(path)
    loaded = cleverly.load(path)
    assert loaded.to_frame()["psi"].tolist() == result.to_frame()["psi"].tolist()
    assert result.diagnostics.score_equations().passed
    assert result.validate() is not None
    assert result.assess() is not None
    for operation in ("support", "truncation_curve", "learners", "nuisance_models"):
        with pytest.raises(CapabilityError, match="reads the observed law alone"):
            getattr(result.diagnostics, operation)()
    with pytest.raises(CapabilityError, match="fitted no outcome regression"):
        result.estimator.retarget(result.data, result.nuisance, estimands=("ate",))


@pytest.mark.parametrize("cross_fit", [True, False])
@pytest.mark.parametrize("value", [0.0, 1.0])
def test_constant_binary_outcome_is_refused_before_any_learner(
    cross_fit: bool, value: float
) -> None:
    frame = _frame(constant=value)
    with pytest.raises(DataError) as raised:
        _fit(frame, Tripwire(), estimands=("ate",), cross_fit=cross_fit)
    message = str(raised.value)
    if not cross_fit:
        # The cross-fitted preflight states its own contract; the in-sample fit names the
        # column and the value.
        assert "'Y'" in message and f"is {value:g} on every row" in message


@pytest.mark.parametrize("estimands", [("paf",), ("par",), ("ey_obs", "ate")])
def test_constant_binary_outcome_refuses_every_fit_that_reads_a_regression(
    estimands: tuple[str, ...],
) -> None:
    with pytest.raises(DataError, match="on every row the outcome regression"):
        _fit(_frame(constant=0.0), Tripwire(), estimands=estimands, cross_fit=False)


def test_zero_constant_outcome_names_the_undefined_fraction_first() -> None:
    """A zero outcome leaves the fraction undefined; a constant one leaves it defined."""
    with pytest.raises(DataError) as raised:
        _fit(_frame(constant=0.0), Tripwire(), estimands=("paf",), cross_fit=False)
    assert str(raised.value).startswith("paf is undefined: the observed outcome risk E[Y] is zero")
    # Witnesses: the clause is absent for the risk difference and for an outcome of one.
    for constant, estimands in ((0.0, ("par",)), (1.0, ("paf",))):
        with pytest.raises(DataError) as raised:
            _fit(_frame(constant=constant), Tripwire(), estimands=estimands, cross_fit=False)
        assert "paf is undefined" not in str(raised.value)


@pytest.mark.parametrize("cross_fit", [True, False])
def test_constant_binary_outcome_natural_course_reports_the_constant(cross_fit: bool) -> None:
    result = _fit(_frame(constant=0.0), Tripwire(), cross_fit=cross_fit)
    estimate = result.estimates["ey_obs"]
    assert estimate.psi == 0.0
    assert estimate.plugin_std_error == 0.0
    # No fluctuation ran, so no score condition can make the label experimental.
    frame = result.to_frame()
    assert "support" not in frame and estimate.support.label == "supported"
    from tests.unit.test_outcome_tail import BINARY

    row = "T02.binary" if cross_fit else "T01.binary"
    assert estimate.support.reason == f"Row {row} covers this configuration. {BINARY}"


def test_attributable_fraction_refuses_zero_observed_risk_with_a_data_error() -> None:
    build = next(target for target in BUILTIN_TARGETS if target.name == "paf").build
    context = SimpleNamespace(
        observed_mean=SimpleNamespace(psi=0.0, influence_curve=np.zeros(3)),
        means={0.0: SimpleNamespace(psi=0.0, influence_curve=np.zeros(3))},
        reference=0.0,
    )
    with pytest.raises(DataError, match="paf is undefined"):
        build(context)
    # A DataError is a ValueError, which the fold-evaluated drop path catches.
    assert issubclass(DataError, ValueError)


def test_zero_score_with_zero_threshold_is_solved() -> None:
    solved = SimpleNamespace(
        name="mean", kind="fluctuation", passed=False, score=0.0, threshold=0.0
    )
    assert score_reason(SimpleNamespace(rows=(solved,))) is None
    # Witness: a nonzero score against a zero threshold is still a failure, and the sentence
    # says why the ratio is undefined.
    unsolved = SimpleNamespace(
        name="mean", kind="fluctuation", passed=False, score=1e-3, threshold=0.0
    )
    reason = score_reason(SimpleNamespace(rows=(unsolved,)))
    assert reason is not None
    assert "far its threshold" not in reason
    assert "above its threshold, which is zero" in reason
    finite = SimpleNamespace(name="ate", kind="fluctuation", passed=False, score=4.0, threshold=1.0)
    assert "4 times its threshold" in str(score_reason(SimpleNamespace(rows=(finite,))))


def _stratified_frame() -> pd.DataFrame:
    frame = _frame()
    frame["s"] = np.random.default_rng(31).binomial(1, 0.5, size=len(frame))
    return frame


def _fit_stratified(learner: Any, estimands: tuple[str, ...]) -> Any:
    return (
        TMLE(
            outcome_learner=learner,
            treatment_learner=learner,
            estimands=estimands,
            simultaneous=True,
            random_state=1,
        )
        .fit(
            _stratified_frame(),
            outcome="Y",
            treatment="A",
            covariates=[*COVARIATES, "s"],
            strata=["s"],
        )
        .single()
    )


def test_stratified_natural_course_keeps_its_stratum_rows() -> None:
    """Baseline strata add per-stratum estimates and a band, so the fit stays on the learner route.

    Mutation control for the strata condition of ``_reads_observed_law_only``: without it
    the fit drops ``ey_obs[s=0]``, ``ey_obs[s=1]`` and the simultaneous band silently.
    """
    with pytest.raises(AssertionError, match="was fitted"):
        _fit_stratified(Tripwire(), ("ey_obs",))
    alone = _fit_stratified(LogisticRegression(), ("ey_obs",)).to_frame().set_index("estimand")
    assert {"ey_obs", "ey_obs[s=0]", "ey_obs[s=1]"} <= set(alone.index)
    joint = _fit_stratified(LogisticRegression(), ("ey_obs", "ey")).to_frame().set_index("estimand")
    for name in ("ey_obs[s=0]", "ey_obs[s=1]"):
        assert alone.loc[name, "psi"] == pytest.approx(joint.loc[name, "psi"], abs=1e-12)


@pytest.mark.parametrize(
    ("case", "refusal"),
    [
        ("intermediate", "do not yet support intermediate="),
        ("missing_treatment", r"A is missing on \d+ row\(s\)"),
        ("two_phase", "the two-phase augmentation cannot be read off it"),
        ("case_control", "the two-phase augmentation cannot be read off it"),
    ],
)
def test_other_natural_course_compositions_never_reach_the_learner_free_route(
    case: str, refusal: str
) -> None:
    """Each composition the gate excludes is refused before any learner runs.

    The gate's own conditions guard the route if one of these refusals is lifted; until
    then the refusal, not a learner-free estimate, is the contract.
    """
    frame = _frame()
    rng = np.random.default_rng(5)
    options: dict[str, Any] = {}
    if case == "intermediate":
        frame["Z"] = rng.binomial(1, 0.5, size=len(frame))
        options["intermediate"] = "Z"
    elif case == "missing_treatment":
        frame["R"] = rng.binomial(1, 0.9, size=len(frame))
        frame.loc[frame["R"] == 0, "A"] = np.nan
        options["treatment_delta"] = "R"
    elif case == "two_phase":
        frame["P2"] = rng.binomial(1, 0.7, size=len(frame))
        frame["pi"] = 0.7
        options.update(phase_two="P2", sampling_probability="pi")
    else:
        options["case_control"] = cleverly.CaseControl(prevalence=0.5)
    estimator = TMLE(
        outcome_learner=Tripwire(),
        treatment_learner=Tripwire(),
        missingness_learner=Tripwire(),
        estimands=("ey_obs",),
        cross_fit=False,
        random_state=1,
    )
    with pytest.raises(CapabilityError, match=refusal):
        estimator.fit(frame, outcome="Y", treatment="A", covariates=list(COVARIATES), **options)


def test_learner_free_summary_has_no_folds_or_repeat_note() -> None:
    text = str(_fit(_frame(), Tripwire(), repeats=3).summary())
    assert "Out-of-fold predictions:            no" in text
    assert "random splits" not in text


def test_adaptive_iptw_missing_outcome_natural_course_still_reports_its_folds() -> None:
    """Control for the folds fact: a fit that skips only the outcome regression has folds."""
    from cleverly.estimators import AdaptiveIPTW

    frame = _frame()
    rng = np.random.default_rng(7)
    frame["D"] = rng.binomial(1, 0.8, size=len(frame))
    frame.loc[frame["D"] == 0, "Y"] = np.nan
    result = (
        AdaptiveIPTW(
            treatment_learner=LogisticRegression(),
            missingness_learner=LogisticRegression(),
            estimands=("ey_obs",),
            random_state=1,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=list(COVARIATES), delta="D")
        .single()
    )
    assert not result.config.fits_no_learner
    assert f"{result.config.n_folds} folds" in str(result.summary())


def test_learner_free_fit_has_no_nuisance_model_report() -> None:
    result = _fit(_frame(), Tripwire())
    with pytest.raises(CapabilityError, match="reads the observed law alone"):
        result.diagnostics.nuisance_models()


def test_an_infinite_score_against_a_positive_threshold_is_not_called_a_zero_threshold() -> None:
    row = SimpleNamespace(
        name="mean", kind="fluctuation", passed=False, score=np.inf, threshold=1.0
    )
    reason = str(score_reason(SimpleNamespace(rows=(row,))))
    assert "which is zero" not in reason
    assert "not finite" in reason


@pytest.mark.parametrize("cross_fit", [True, False])
def test_submodel_alpha_follows_the_actual_natural_course_solve(cross_fit: bool) -> None:
    options = {"cross_fit": cross_fit, "alpha": 0.65}
    observed = _fit(_frame(), LogisticRegression(), **options)
    assert observed["ey_obs"].support.row == ("T02.binary" if cross_fit else "T01.binary")
    assert observed["ey_obs"].support.label == "supported", observed["ey_obs"].support.reason
    assert "submodel_alpha" not in dict(observed.config.support_key.options)

    joint = _fit(_frame(), LogisticRegression(), estimands=("ey_obs", "ate"), **options)
    assert dict(joint.config.support_key.options)["submodel_alpha"] == 0.65
    richer, _ = joint.estimator.retarget(joint.data, joint.nuisance, estimands=("ey_obs",))
    for estimate in (joint["ey_obs"], richer["ey_obs"]):
        assert estimate.support.label == "experimental" and estimate.support.row is None
        assert "submodel_alpha" in estimate.support.reason
