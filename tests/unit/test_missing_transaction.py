"""Rollback at each inner boundary on fixed, balanced missing-data designs."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cleverly.data import CausalData
from cleverly.estimators import _missing_dispatch as dispatch
from cleverly.estimators import targeting
from cleverly.estimators._nuisance import NuisanceEstimates, Propensity
from cleverly.estimators.composite import composite_view
from cleverly.estimators.reduced import MissingOutcomeReducedSet, ReducedSet
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.fluctuation.iterative import InitialFit
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler


def _fit(route, order, calls, *, guard=("Q", "g"), zero_extra=False):
    # In both strata each arm has two observed responses (0, 1) and two misses.
    # All scores vanish at entry, with nonzero, redundant drift columns.
    w = np.repeat([0, 1], 8)
    delta = np.tile([1, 1, 0, 0], 4)
    frame = pd.DataFrame(
        {
            "W": w,
            "A": np.tile(np.repeat([0, 1], 4), 2),
            "D": delta,
            "Y": np.where(delta, np.tile([0.0, 1.0], 8), np.nan),
        }
    )
    data = CausalData.from_frame(frame, treatment="A", outcome="Y", delta="D", covariates=["W"])
    arms = (0.0, 1.0)
    bounds = (0.0625, 0.875)
    half = np.full((16, 2), 0.5)
    drift = half / 4
    q = InitialFit(half[:, 0], {a: half[:, j] for j, a in enumerate(arms)})
    if route == "composite":
        data = composite_view(data)
        g = Propensity(half / 2, arms, simplex=False)
        m = None
        reduced = ReducedSet(
            qr=drift,
            gr1=half / 2,
            gr2=np.zeros_like(drift) if zero_extra else drift,
            arms=arms,
            g_bounds=bounds,
        )
    else:
        g = Propensity(half, arms)
        m = half
        reduced = MissingOutcomeReducedSet(
            gamma_a=half,
            gamma_m=half,
            r_a=drift,
            r_m=drift,
            e=drift,
            arms=arms,
            g_bounds=bounds,
            missingness_bound=0.125,
        )
    nuisance = NuisanceEstimates(
        g, q, OutcomeScaler(0.0, 1.0), Folds.single(data.n), reduced=reduced, missingness=m
    )

    def refit(current, *args):
        calls.append("refit")
        return reduced, (), ()

    return targeting.solve_with_reduction(
        data,
        nuisance,
        "mean",
        targeting.TargetingSpec(target_weights=False),
        reduction=targeting.ReductionSpec(
            refit=refit, missing_refit=refit, order=order, guard=guard
        ),
        bounds=bounds,
        nuisance_bound=0.125,
        scaled=np.where(delta, data.outcome, 0.0),
        weights=data.weights,
        observed=data.observed,
        max_outer=3,
        warn=False,
        blocks=targeting.StratumBlocks(w, (0.5, 0.5), ("low", "high")),
    )[1]


@pytest.mark.parametrize("order", ["drtmle", "benkeser"])
@pytest.mark.parametrize(
    ("route", "component", "step", "equation", "previous"),
    [
        ("composite", "outcome", "prime", "(8)", "entry"),
        ("composite", "outcome", "outer:1", "(8)", "prime"),
        ("composite", "outcome", "outer:1", "(10)", "prime"),
        ("composite", "composite", "outer:1", "(9)", "prime"),
        ("composite", "composite", "closing:1", "(9)", "outer:1"),
        ("composite", "outcome", "closing:2", "(8) and (10)", "closing:1"),
        ("randomized_missing", "outcome", "outer:1", "stacked outcome", "entry"),
        ("randomized_missing", "observation", "outer:1", "observation", "entry"),
        ("randomized_missing", "treatment", "outer:1", "treatment", "entry"),
    ],
)
def test_required_return_precedes_every_consumer(
    monkeypatch, order, route, component, step, equation, previous
):
    calls = []
    outcome = targeting.solve_submodel
    mechanism = dispatch.solve_missing_step
    if step == "prime" or route == "randomized_missing":
        outcome_index = 1
    elif step == "closing:2":
        outcome_index = 4
    else:
        outcome_index = 2 if (order == "benkeser") == (equation == "(8)") else 3

    def forbidden(*args, **kwargs):
        pytest.fail("a rejected return reached another targeting operation")

    def reject(fit):
        assert fit.converged and fit.failure is None
        np.testing.assert_allclose(fit.score, 0.0, atol=1e-14)
        for name in (
            "_outcome_objective",
            "_column_block",
            "_reduced_mechanism_score",
            "_restated_outcome_score",
            "solve_submodel",
        ):
            monkeypatch.setattr(targeting, name, forbidden)
        monkeypatch.setattr(dispatch, "solve_missing_step", forbidden)
        calls.append("rejected")
        # Exercise the two vetoes separately, despite an exactly zero returned score.
        return replace(
            fit,
            score=np.zeros_like(fit.score),
            converged=order == "drtmle",
            failure="max_iter_reached" if order == "drtmle" else None,
        )

    def solve_outcome(*args, **kwargs):
        calls.append("outcome")
        fit = outcome(*args, **kwargs)
        if component == "outcome" and calls.count("outcome") == outcome_index:
            return reject(fit)
        return fit

    def solve_mechanism(*args, **kwargs):
        name = kwargs["component"]
        calls.append(name)
        fit, diagnostics = mechanism(*args, **kwargs)
        if (
            name == component
            and kwargs["indicator"] == 1.0
            and calls.count(name) == (4 if step == "closing:1" else 1 if name == "treatment" else 2)
        ):
            fit = reject(fit)
        return fit, diagnostics

    monkeypatch.setattr(targeting, "solve_submodel", solve_outcome)
    monkeypatch.setattr(dispatch, "solve_missing_step", solve_mechanism)
    with pytest.raises(TreatmentFailure) as error:
        _fit(route, order, calls)
    assert calls[-1] == "rejected"
    detail = error.value.detail
    assert (detail["route"], detail["component"], detail["step"], detail["equation"]) == (
        route,
        component,
        step,
        equation,
    )
    assert detail["reason"] == (
        "max_iter_reached" if order == "drtmle" else "inner solve did not converge"
    )
    assert detail["stage"] == "solve" and not any(detail["score"])
    if component != "outcome":
        assert detail["arm"] == 1.0
    safe = detail["last_safe"]
    assert safe["step"] == previous
    if previous in ("outer:1", "closing:1"):
        assert safe["rounds"] == safe["last_trace"][0] == 1
        assert safe["vintage"] == dict.fromkeys(("gr1", "gr2", "qr"), "outer:1")
    else:
        assert "rounds" not in safe and safe["vintage"] == {}
    assert all(row["step"] != step for row in detail["committed"])
    assert all(row["step"] == step for row in detail["rejected"])


@pytest.mark.parametrize(
    "route,guard",
    [
        ("composite", ("Q",)),
        ("composite", ("g",)),
        ("composite", ("Q", "g")),
        ("randomized_missing", ("Q", "g")),
    ],
)
def test_balanced_paths_reach_readout(route, guard):
    fit = _fit(route, "drtmle", [], guard=guard)
    record = fit.reduction
    assert record.converged and record.rounds == 1
    audit = record.treatment_audit
    assert audit[0]["phase"] == "entry" and audit[-1]["phase"] == "readout"
    entry = audit[0]["probabilities"]
    assert {item["component"] for item in entry} == (
        {"composite"} if route == "composite" else {"treatment", "observation", "joint_product"}
    )
    assert all(item["raw_range"] == item["effective_range"] for item in entry)
    solves = [row for row in audit if "positive_rows" in row]
    if route == "randomized_missing":
        assert [
            (row["component"], row["positive_rows"], row["required_rows"]) for row in solves
        ] == [("observation", 4, 8)] * 4 + [("treatment", 8, 8)] * 2
        assert not record.closing
    elif "Q" in guard:
        assert [(row["arm"], row["stratum"]) for row in solves] == [
            (0.0, 0),
            (0.0, 1),
            (1.0, 0),
            (1.0, 1),
        ] * 2
    else:
        assert not solves


def test_no_information_outcome_prices_the_actual_endpoint(monkeypatch):
    solve = targeting.solve_submodel
    shortcuts = []

    def observe(*args, **kwargs):
        fit = solve(*args, **kwargs)
        if np.isnan(fit.loglik):
            assert fit.converged and not fit.epsilon.any()
            shortcuts.append(fit)
        return fit

    monkeypatch.setattr(targeting, "solve_submodel", observe)
    fit = _fit("composite", "benkeser", [], guard=("g",), zero_extra=True)
    assert len(shortcuts) == 1
    # The extra step is last in this order. Eight recorded binary responses at .5.
    assert fit.reduction.trace[0][-1] == pytest.approx(-8 * np.log(2))


def test_informative_outcome_cannot_erase_invalid_objective(monkeypatch):
    solve = targeting.solve_submodel

    def corrupt(*args, **kwargs):
        fit = solve(*args, **kwargs)
        assert np.isfinite(fit.loglik)
        return replace(fit, loglik=np.nan)

    monkeypatch.setattr(targeting, "solve_submodel", corrupt)
    monkeypatch.setattr(targeting, "_outcome_objective", lambda *a: pytest.fail("repriced"))
    with pytest.raises(TreatmentFailure, match="objective") as error:
        _fit("composite", "drtmle", [], guard=("g",))
    assert error.value.detail["last_safe"]["step"] == "entry"


@pytest.mark.parametrize("name", ["observation", "treatment"])
def test_wrong_assembled_likelihood_stops_before_refit(monkeypatch, name):
    boundary = f"_solve_missing_{name}_mechanism"
    solve = getattr(targeting, boundary)
    calls = []

    def corrupt(*args, **kwargs):
        fit = solve(*args, **kwargs)
        return replace(fit, loglik=fit.loglik + 1.0)

    monkeypatch.setattr(targeting, boundary, corrupt)
    with pytest.raises(TreatmentFailure, match="inconsistent endpoint") as error:
        _fit("randomized_missing", "drtmle", calls)
    assert not calls
    assert error.value.detail["component"] == name
    assert error.value.detail["last_safe"]["step"] == "entry"


@pytest.mark.parametrize(
    "field", ["propensity", "epsilon", "score", "score_initial", "score_scale", "loglik"]
)
@pytest.mark.parametrize("assembled", [False, True])
def test_finite_corruption_cannot_reach_next_operation(monkeypatch, field, assembled):
    calls = []
    owner, name = (
        (targeting, "_solve_missing_observation_mechanism")
        if assembled
        else (dispatch, "solve_missing_step")
    )
    solve = getattr(owner, name)

    def forbidden(*args, **kwargs):
        pytest.fail("consumed an inconsistent arm")

    def corrupt(*args, **kwargs):
        result = solve(*args, **kwargs)
        fit = result if assembled else result[0]
        if field == "loglik":
            changed = fit.loglik + 1
        else:
            changed = getattr(fit, field).copy()
            # Row 4 belongs to arm one. Changing its arm-zero prediction
            # preserves every within-arm likelihood and score.
            index = (4, 0) if assembled else 4
            changed[index if field == "propensity" else 0] += 0.125
        monkeypatch.setattr(dispatch, "solve_missing_step", forbidden)
        monkeypatch.setattr(targeting, "_solve_missing_treatment_mechanism", forbidden)
        bad = replace(fit, **{field: changed})
        return bad if assembled else (bad, result[1])

    monkeypatch.setattr(owner, name, corrupt)
    with pytest.raises(TreatmentFailure, match="inconsistent") as error:
        _fit("randomized_missing", "drtmle", calls)
    assert not calls
    assert error.value.detail["component"] == "observation"
    if not assembled:
        assert error.value.detail["arm"] == 0.0


@pytest.mark.parametrize("component", ["observation", "treatment"])
def test_second_randomized_round_retains_all_five_vintages(monkeypatch, component):
    calls = []
    score = targeting._missing_treatment_score
    solve = dispatch.solve_missing_step
    seen = 0

    def hold_outer_open(*args, **kwargs):
        values, scale = score(*args, **kwargs)
        return np.full_like(values, 0.125), scale

    def reject_second(*args, **kwargs):
        nonlocal seen
        fit, details = solve(*args, **kwargs)
        if kwargs["component"] == component and kwargs["indicator"] == 1.0:
            seen += 1
            if seen == 2:
                assert fit.converged and not fit.score.any()
                fit = replace(fit, converged=False)
        return fit, details

    monkeypatch.setattr(targeting, "_missing_treatment_score", hold_outer_open)
    monkeypatch.setattr(dispatch, "solve_missing_step", reject_second)
    with pytest.raises(TreatmentFailure) as error:
        _fit("randomized_missing", "drtmle", calls)
    detail = error.value.detail
    assert calls == ["refit"]
    assert detail["step"] == "outer:2" and detail["component"] == component
    assert all(row["step"] == "outer:2" for row in detail["rejected"])
    assert all(row["step"] != "outer:2" for row in detail["committed"])
    safe = detail["last_safe"]
    assert safe["step"] == "outer:1" and safe["rounds"] == 1
    assert safe["vintage"] == dict.fromkeys(("gamma_a", "gamma_m", "r_a", "r_m", "e"), "outer:1")
    assert safe["observation_fit"]["objective"] == pytest.approx(-16 * np.log(2))
    assert safe["observation_fit"]["score"] == (0.0,) * 4
    assert safe["observation_fit"]["scale"] == pytest.approx((0.25,) * 4)
    assert safe["joint"] == safe["last_trace"][-1] == pytest.approx(-40 * np.log(2))
