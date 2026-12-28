"""A rejected inner return must stop the complete-data targeting transaction."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cleverly.data import CausalData
from cleverly.estimators import _treatment_dispatch as dispatch
from cleverly.estimators import reduced as reductions
from cleverly.estimators import targeting
from cleverly.estimators._nuisance import (
    CompanionEstimates,
    InnerDesigns,
    NuisanceEstimates,
    Propensity,
    _EvaluationBatch,
)
from cleverly.estimators._treatment_policy import TreatmentPolicy
from cleverly.estimators.reduced import ReducedSet
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.fluctuation.iterative import InitialFit
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler
from tests.unit.test_treatment_raw_predictions import _data, _primary

ARMS = (0.0, 1.0)
BOUNDS = (0.01, 0.99)
ORDERS = ("drtmle", "benkeser")


def _alternate(order, *, evaluation=False, poison=None, refits=None, weighted=None, residuals=None):
    # Each fold has the full W x A x Y table. Both outcome scores are exactly
    # zero at .5. The only nonzero treatment column is constant and takes
    # .375 to .5, so the closing equation is already solved.
    w = np.repeat([0, 1, 0, 1], 4)
    frame = pd.DataFrame({"W": w, "A": [0, 0, 1, 1] * 4, "Y": [0, 1] * 8})
    data = CausalData.from_frame(frame, treatment="A", outcome="Y", covariates=["W"])
    guard = ("Q", "g") if weighted is None else ("Q",)
    policy = TreatmentPolicy("complete", guard, "auto", "free", None, BOUNDS, BOUNDS, data.n)
    folds = Folds(np.repeat([0, 1], 8), 2)
    q = InitialFit(np.full(16, 0.5), {a: np.full(16, 0.5) for a in ARMS})
    entry = 0.125 if poison == "wall" else 0.375
    g = Propensity(np.tile([1 - entry, entry], (16, 1)), ARMS)
    reduced = ReducedSet(
        qr=np.tile([0.0, 0.125], (16, 1)),
        gr1=np.full((16, 2), 0.5),
        gr2=np.column_stack([w - 0.5, 0.5 - w]),
        arms=ARMS,
        g_bounds=BOUNDS,
        treatment_policy=policy,
    )

    def copies(population):
        # Fold 1 trains on the first eight rows. Magnify one design only
        # there (or on an excluded row) without changing its incoming g.
        qr = reduced.qr.copy()
        # H = qr/.375 stays finite, while H times the production
        # coefficient 3 log(5/3) overflows only on an active carry.
        invalid = 0.3 * np.finfo(float).max
        if poison == population:
            qr[0, 1] = invalid
        if poison == "overshoot" and population == "training":
            qr[0, 1] = 100.0
        if population == "training" and poison == "excluded":
            qr[8, 1] = invalid
        return reduced, replace(reduced, qr=qr)

    slab_g = g
    if weighted is not None:
        q = q.map_arms(lambda x: x / 2)
        slab_g = Propensity(np.tile([0.75, 0.25], (16, 1)), ARMS)
    inner = InnerDesigns((q, q), (slab_g, slab_g), copies("training"))
    companion = None
    if evaluation:
        companion = CompanionEstimates(data, (q, q), (g, g), (8, 8), copies("evaluation"))
    nuisance = NuisanceEstimates(
        g, q, OutcomeScaler(0.0, 1.0), folds, reduced=reduced, inner=inner, companion=companion
    )

    def refit(current, families):
        if refits is not None:
            refits.append((families, current.companion is not None))
        if residuals is not None:
            assert families == ("qr",)
            for k in range(2):
                own = (np.arange(16) // 8 != k) & (data.treatment == 1)
                _, residual = reductions._roles(
                    current,
                    1.0,
                    scaled=data.outcome,
                    indicator=data.treatment,
                    g_bounds=None,
                    reduction="univariate",
                    inner=current.inner,
                    fold=k,
                )["qr"]
                residuals.append(residual[own])
        at_eval = () if current.companion is None else current.companion.reduced
        return reduced, at_eval, current.inner.reduced

    _, fit = targeting.solve_with_reduction(
        data,
        nuisance,
        "mean",
        targeting.TargetingSpec(
            target_weights=weighted is not None, fluctuation=weighted or "logistic"
        ),
        reduction=targeting.ReductionSpec(refit=refit, order=order, guard=guard),
        bounds=BOUNDS,
        nuisance_bound=1e-8,
        scaled=data.outcome,
        weights=data.weights,
        observed=data.observed,
        warn=False,
        max_outer=3,
    )
    return fit


def _keep_score_open(monkeypatch):
    """Force an unsolved restatement while leaving every inner solve intact."""
    score = targeting._reduced_mechanism_score

    def open_score(*args, **kwargs):
        values, scale = score(*args, **kwargs)
        return np.full_like(values, 0.125), scale

    monkeypatch.setattr(targeting, "_reduced_mechanism_score", open_score)


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize(
    ("step", "equation", "previous"),
    [
        ("prime", "(8)", "entry"),
        ("outer:1", "(8)", "prime"),
        ("outer:1", "(10)", "prime"),
        ("outer:1", "(9)", "prime"),
        ("outer:2", "(9)", "outer:1"),
        ("closing:1", "(9)", "outer:1"),
        ("closing:2", "(8) and (10)", "closing:1"),
    ],
)
def test_failed_small_score_is_never_consumed(monkeypatch, order, step, equation, previous):
    if step == "outer:2":
        _keep_score_open(monkeypatch)
    refits = []
    outcome = targeting.solve_submodel
    treatment = dispatch.solve_treatment
    calls = {"outcome": 0, "treatment": 0}
    component = "treatment" if equation == "(9)" else "outcome"
    if component == "treatment":
        index = 1 if step == "outer:1" else 2
    elif step == "prime":
        index = 1
    elif step == "closing:2":
        index = 4
    else:
        index = 2 if (order == "benkeser") == (equation == "(8)") else 3
    rejected_at = []

    def forbidden(*args, **kwargs):
        pytest.fail("targeting used a rejected endpoint")

    def inject(kind, fit):
        calls[kind] += 1
        if kind != component or calls[kind] != index:
            return fit
        assert fit.converged and fit.failure is None
        assert np.max(np.abs(fit.score)) <= targeting.TargetingSpec().tol
        rejected_at.append(len(refits))
        for name in (
            "solve_submodel",
            "_outcome_objective",
            "_column_block",
            "_reduced_mechanism_score",
            "_restated_outcome_score",
        ):
            monkeypatch.setattr(targeting, name, forbidden)
        monkeypatch.setattr(dispatch, "solve_treatment", forbidden)
        monkeypatch.setattr(dispatch, "apply_treatment", forbidden)
        monkeypatch.setattr(targeting._Companion, "take_outcome", forbidden)
        monkeypatch.setattr(targeting._Companion, "take_mechanism", forbidden)
        return replace(fit, converged=False, failure="max_iter_reached")

    def solve_outcome(*args, **kwargs):
        return inject("outcome", outcome(*args, **kwargs))

    def solve_treatment(*args, **kwargs):
        fit, diagnostics = treatment(*args, **kwargs)
        return inject("treatment", fit), diagnostics

    monkeypatch.setattr(targeting, "solve_submodel", solve_outcome)
    monkeypatch.setattr(dispatch, "solve_treatment", solve_treatment)
    with pytest.raises(TreatmentFailure, match="max_iter_reached") as raised:
        _alternate(order, evaluation=True, refits=refits)
    assert rejected_at == [len(refits)]
    detail = raised.value.detail
    assert (detail["step"], detail["equation"], detail["component"]) == (step, equation, component)
    assert detail["stage"] == "solve" and not detail["converged"]
    assert np.isfinite(detail["proposal"]).all()
    assert max(map(abs, detail["score"])) <= targeting.TargetingSpec().tol
    safe = detail["last_safe"]
    assert safe["step"] == previous
    assert ("fluctuation" in safe) == (previous != "entry")
    if previous in ("outer:1", "closing:1"):
        assert safe["rounds"] == 1
        assert safe["vintage"] == dict.fromkeys(("qr", "gr1", "gr2"), "outer:1")
        assert safe["last_trace"][0] == 1
        assert safe["last_trace"][-1] == pytest.approx(-32 * np.log(2))
        if previous == "closing:1":
            assert safe["closing_step"] == 1
        else:
            assert safe["joint"] == safe["last_trace"][-1]
    else:
        assert safe["vintage"] == {} and "rounds" not in safe
    assert all(row["step"] != step for row in detail["committed"])
    rejected = detail["rejected"]
    assert all(row["step"] == step for row in rejected)
    if component == "treatment":
        assert [row["population"] for row in rejected] == ["production"]
    elif step == "outer:1" and order == "drtmle":
        assert [row["population"] for row in rejected] == [
            "production",
            "training",
            "training",
            "evaluation",
            "evaluation",
        ]
    else:
        assert not rejected


@pytest.mark.parametrize("order", ORDERS)
def test_required_carry_aborts_but_optional_carry_disables_only_evaluation(order):
    with pytest.raises(TreatmentFailure) as raised:
        _alternate(order, evaluation=True, poison="training")
    detail = raised.value.detail
    assert (detail["population"], detail["fold"], detail["stage"]) == ("training", 1, "carry")
    assert detail["reason"] == "nonfinite treatment logit increment"
    assert detail["last_safe"]["step"] == "prime"
    assert [row["population"] for row in detail["rejected"]] == [
        "production",
        "training",
        "training",
    ]

    plain = _alternate(order)
    assert plain.reduction.exit_reason == "tolerance" and plain.reduction.converged
    np.testing.assert_allclose(plain.mechanism.propensity, 0.5, atol=1e-9, rtol=0)
    refits = []
    failed = _alternate(order, evaluation=True, poison="evaluation", refits=refits)
    record = failed.reduction
    assert record.evaluation is None
    failure = record.evaluation_failure
    assert (failure["step"], failure["population"], failure["fold"]) == ("outer:1", "evaluation", 1)
    assert failure["reason"] == detail["reason"]
    assert [row["fold"] for row in failure["rejected"]] == [0, 1]
    assert not any(
        row["population"] == "evaluation" and row["step"] != "entry"
        for row in record.treatment_audit
    )
    assert [present for _, present in refits] == [order == "benkeser"] * 2
    excluded = _alternate(order, evaluation=True, poison="excluded")
    assert excluded.reduction.evaluation_failure is None
    assert excluded.reduction.evaluation is not None
    overshoot = _alternate(order, poison="overshoot")
    proposal = next(
        row
        for row in overshoot.reduction.treatment_audit
        if row["step"] == "outer:1" and row["population"] == "training" and row["fold"] == 1
    )
    assert proposal["blocks"][0]["fraction"] == 1
    assert proposal["blocks"][0]["max_increment"] > 100
    assert any(g.get("unavailable") == "saturated_proposal" for g in proposal["former_groups"])
    for fit in (failed, excluded, overshoot):
        assert fit.reduction.trace == plain.reduction.trace
        np.testing.assert_array_equal(fit.mechanism.propensity, plain.mechanism.propensity)
        np.testing.assert_array_equal(fit.targeted.observed, plain.targeted.observed)


@pytest.mark.parametrize("order", ORDERS)
def test_ordinary_stall_and_closing_cap_survive_successful_inner_solves(monkeypatch, order):
    _keep_score_open(monkeypatch)
    close = targeting._close_at_frozen_reductions

    def one_step(*args, **kwargs):
        return close(*args, max_steps=1, **kwargs)

    monkeypatch.setattr(targeting, "_close_at_frozen_reductions", one_step)
    record = _alternate(order).reduction
    assert record.exit_reason == "stall" and record.rounds == 2
    assert record.closing_capped and record.closing == 2
    assert not record.converged and record.failure == "max_iter_reached"
    assert record.treatment_audit[-1]["step"] == "final"


@pytest.mark.parametrize("order", ORDERS)
def test_fixed_entry_wall_allows_refit_without_clearing_equation(monkeypatch, order):
    close = targeting._close_at_frozen_reductions

    def one_step(*args, **kwargs):
        return close(*args, max_steps=1, **kwargs)

    monkeypatch.setattr(targeting, "_close_at_frozen_reductions", one_step)
    fit = _alternate(order, poison="wall", evaluation=True)
    # A constant .125 entry limits the upper probability to .3 while
    # the free intercept still targets .5 after each denominator refresh.
    np.testing.assert_allclose(fit.mechanism.propensity, 0.3, atol=1e-15, rtol=0)
    record = fit.reduction
    assert record.exit_reason == "stall" and record.closing_capped
    assert not record.converged and record.failure == "max_iter_reached"
    assert not fit.mechanism.converged and fit.mechanism.segment_valid
    steps = [
        row
        for row in record.treatment_audit
        if row["population"] == "production" and "fractions" in row
    ]
    assert [row["fractions"] for row in steps] == [(1.0,), (0.0,), (0.0,)]
    for row in steps:
        assert row["segment_valid"] and not row["fixed_converged"]
        assert row["after_update"]["score"][1] == pytest.approx(0.125 / 0.3 * 0.2)
        assert any(group["failure"] == "treatment_ratio_high" for group in row["former_groups"])
        assert all(group["failure"] is None for group in row["groups"])
    assert steps[0]["round_exit"] == steps[0]["after_update"]


@pytest.mark.parametrize("order", ORDERS)
@pytest.mark.parametrize("weighted", ["logistic", "linear"])
def test_weighted_prime_reaches_qr_training_residuals(order, weighted):
    residuals = []
    _alternate(order, weighted=weighted, residuals=residuals)
    assert len(residuals) == 2
    # Both logits move from the same shrunk .25 to .5 along +1. Linear
    # carries instead multiply the production increment by H_slab/H_fit.
    expected = 0.5 if weighted == "logistic" else 0.25 + 0.25 * 0.375 / 0.25
    for residual in residuals:
        np.testing.assert_allclose(residual, np.array([0, 1, 0, 1]) - expected, atol=1e-10)


@pytest.mark.parametrize(
    ("family", "stage", "equation", "component"),
    [
        ("Q", "primary", "(8)", "outcome"),
        ("g", "primary", "(9)", "treatment"),
        ("gr1", "reduction", "(10)", "outcome"),
        ("gr2", "reduction", "(10)", "outcome"),
        ("qr", "reduction", "(9)", "treatment"),
    ],
)
def test_entry_prediction_failure_keeps_its_equation(
    monkeypatch, family, stage, equation, component
):
    record = _EvaluationBatch.record

    def fail_fold(batch, fold, reason, *, propensity=False):
        if fold == 1 and (batch.family or ("g" if propensity else "Q")) == family:
            reason = "failed prediction"
        record(batch, fold, reason, propensity=propensity)

    monkeypatch.setattr(_EvaluationBatch, "record", fail_fold)
    data = _data()
    nuisance = _primary(data, reduced_crossfit="pooled", evaluation=data)
    detail = nuisance.reduced.evaluation_failure
    assert detail["family"] == family and detail["component"] == component
    tx = targeting.Transaction(nuisance.reduced.treatment_policy, data, nuisance.folds)
    tx.discard(detail)
    failure = tx.evaluation_failure
    assert failure["step"] == "entry" and failure["stage"] == stage
    assert failure["component"] == component and failure["equation"] == equation
    assert failure["fold"] == 1 and failure["reason"] == "failed prediction"


@pytest.mark.parametrize(("order", "after"), [("drtmle", 1), ("drtmle", 2), ("benkeser", 2)])
def test_design_failure_after_refit_belongs_to_outcome(monkeypatch, order, after):
    refits = []
    build = targeting.build_submodel

    def fail_design(*args, **kwargs):
        if len(refits) == after:
            raise ValueError("failed design")
        return build(*args, **kwargs)

    monkeypatch.setattr(targeting, "build_submodel", fail_design)
    with pytest.raises(TreatmentFailure, match="failed design") as exc:
        _alternate(order, refits=refits)
    failure = exc.value.detail
    assert failure["step"] == "outer:1" and failure["stage"] == "targeting"
    assert failure["component"] == "outcome" and failure["equation"] == "(8)"
    assert failure["last_safe"]["step"] == "prime"


def test_moving_closing_checkpoint_restates_both_outcome_equations(monkeypatch):
    # In each half P(A=1 | Y=1) = .75 and P(A=1 | Y=0) = .25.
    # The outer treatment design is constant. The qr refit supplies a
    # signed direction whose real closing solve reaches these two rates.
    a = np.tile([0, 0, 0, 1, 0, 1, 1, 1], 2)
    y = np.tile([0.0, 1.0], 8)
    w = np.repeat([0, 1], 8)
    data = CausalData.from_arrays(y, a, w[:, None])
    policy = TreatmentPolicy("complete", ("Q", "g"), "auto", "free", None, BOUNDS, BOUNDS, data.n)
    gr = np.where(w == 0, 0.375, 0.625)
    reduced = ReducedSet(
        qr=np.tile([0.0, 0.125], (16, 1)),
        gr1=np.column_stack([gr, gr]),
        gr2=np.full((16, 2), np.nan),
        arms=ARMS,
        g_bounds=BOUNDS,
        treatment_policy=policy,
        reduction="bivariate",
    )
    q = InitialFit(np.full(16, 0.5), {arm: np.full(16, 0.5) for arm in ARMS})
    nuisance = NuisanceEstimates(
        Propensity(np.full((16, 2), 0.5), ARMS),
        q,
        OutcomeScaler(0.0, 1.0),
        Folds(w, 2),
        reduced=reduced,
    )

    def refit(current, families):
        if families == ("qr",):
            return replace(reduced, qr=reduced.qr * (2 * y - 1)[:, None]), (), ()
        return reduced, (), ()

    solve = targeting.solve_submodel

    def fail_joint(scaled, initial, submodel, *args, **kwargs):
        if submodel.dim == 4:
            raise TreatmentFailure("joint failure", "solve")
        return solve(scaled, initial, submodel, *args, **kwargs)

    monkeypatch.setattr(targeting, "solve_submodel", fail_joint)
    with pytest.raises(TreatmentFailure, match="joint failure") as exc:
        targeting.solve_with_reduction(
            data,
            nuisance,
            "mean",
            targeting.TargetingSpec(),
            reduction=targeting.ReductionSpec(refit=refit, order="drtmle"),
            bounds=BOUNDS,
            nuisance_bound=1e-8,
            scaled=data.outcome,
            weights=data.weights,
            observed=data.observed,
            warn=False,
            max_outer=1,
        )
    safe = exc.value.detail["last_safe"]
    assert safe["step"] == "closing:1"
    p = 0.25 + 0.5 * y
    predicted = 0.25 + 0.5 * a
    indicators = np.column_stack([1 - a, a])
    h = indicators / np.column_stack([1 - p, p])
    for key, design in (("fluctuation", h), ("extra", h - indicators / gr[:, None])):
        expected = np.mean(design * (y - predicted)[:, None], axis=0)
        assert np.all(np.abs(expected) > 0.01)
        np.testing.assert_allclose(safe[key]["score"], expected, atol=1e-9)
        np.testing.assert_allclose(safe[key]["scale"], np.mean(np.abs(design), axis=0), atol=1e-9)
    outcome = np.log(np.where(y, predicted, 1 - predicted)).sum()
    treatment = np.log(np.where(a, p, 1 - p)).sum()
    assert safe["joint"] == pytest.approx(outcome + treatment, abs=1e-9)
    assert safe["joint"] > safe["last_trace"][-1]


@pytest.mark.parametrize("extra", [None, 0, 1])
@pytest.mark.parametrize("start", [0.7, 0.5])
def test_clipped_score_keeps_pinned_residual_and_checks_gain(
    start: float, extra: int | None
) -> None:
    from cleverly.fluctuation.iterative import InitialFit, _solve_fluctuation_ruled
    from cleverly.fluctuation.submodel import Submodel

    # The first row stays pinned and contributes -50 * .0005. The other
    # two must average .4875, a likelihood loss if already at .5.
    p = np.array([1 - 0.9995, start, start])
    x = np.array([[50.0], [1.0], [1.0]])
    initial = InitialFit(p, {1.0: p})
    if extra is not None:
        x = np.column_stack((x, extra * x))
    design = Submodel(x, {1.0: x}, ("h", "extra")[: x.shape[1]], "mean")
    fit = _solve_fluctuation_ruled(
        np.array([0.0, 0.0, 1.0]),
        initial,
        design,
        np.ones(3),
        None,
        kind="logistic",
        target_weights=False,
        alpha=0.9995,
        max_iter=20,
        tol=1e-10,
        warn=False,
        carry=(initial,),
        stopping="relative",
        stop=None,
        coupled=True,
    )
    assert fit.refinement_gains is not None
    gain, bernoulli = fit.refinement_gains
    assert gain >= 0
    if start == 0.5:
        assert bernoulli < 0
    if extra == 0:
        assert fit.epsilon[1] == 0
    assert fit.converged and fit.relative_score_norm <= 1e-10
    np.testing.assert_allclose(fit.targeted.observed, [0.0005, 0.4875, 0.4875], atol=1e-10, rtol=0)
    np.testing.assert_array_equal(fit.carried[0].observed, fit.targeted.observed)


def test_clipped_objective_has_the_score_even_past_asymmetric_walls() -> None:
    from cleverly.fluctuation.iterative import _clipped_terms

    eta = np.array([-9.0, -0.8, 0.2, 8.0])
    y = np.array([1.0, 0.35, 0.0, 1.0])
    h = 1e-5
    derivative = (_clipped_terms(eta + h, y, 0.1, 0.7) - _clipped_terms(eta - h, y, 0.1, 0.7)) / (
        2 * h
    )
    expected = y - np.clip(1 / (1 + np.exp(-eta)), 0.1, 0.7)
    np.testing.assert_allclose(derivative, expected, atol=1e-9, rtol=0)
