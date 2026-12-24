"""Complete fixed-g rollback, with independent training and evaluation carries."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from cleverly.data import CausalData
from cleverly.estimators import targeting
from cleverly.estimators._nuisance import (
    CompanionEstimates,
    InnerDesigns,
    NuisanceEstimates,
    Propensity,
)
from cleverly.estimators.reduced import ReducedSet
from cleverly.fluctuation._treatment_fit import TreatmentFailure
from cleverly.fluctuation.iterative import InitialFit
from cleverly.learners.crossfit import Folds
from cleverly.utils.bounds import OutcomeScaler


def _fit(order, kind, *, evaluate=True, rounds=1, calls=None):
    # Within each arm and fold the two W groups have means .25 and .75.
    # (8) has column 2 and (10) has column +W or -W within arm. In either
    # order the second solve moves Q and reopens the first equation.
    w = np.tile(np.repeat([0.0, 1.0], 4), 4)
    frame = pd.DataFrame(
        {"W": w, "A": np.tile(np.repeat([0, 1], 8), 2), "Y": np.tile([0, 0, 0, 1, 0, 1, 1, 1], 4)}
    )
    data = CausalData.from_frame(frame, treatment="A", outcome="Y", covariates=["W"])
    arms = (0.0, 1.0)
    bounds = (0.05, 0.95)
    half = np.full((32, 2), 0.5)
    q = InitialFit(half[:, 0], {a: half[:, j] for j, a in enumerate(arms)})
    g = Propensity(half.copy(), arms)
    reduced = ReducedSet(
        qr=np.zeros_like(half),
        gr1=half if kind == "univariate" else half - w[:, None] / 6,
        gr2=half * w[:, None] if kind == "univariate" else np.full_like(half, np.nan),
        arms=arms,
        g_bounds=bounds,
        reduction=kind,
    )
    inner = InnerDesigns((q, q), (g, g), (reduced, reduced))
    companion = (
        CompanionEstimates(data, (q, q), (g, g), (16, 16), (reduced, reduced)) if evaluate else None
    )
    nuisance = NuisanceEstimates(
        g,
        q,
        OutcomeScaler(0.0, 1.0),
        Folds(np.repeat([0, 1], 16), 2),
        reduced=reduced,
        inner=inner,
        companion=companion,
    )

    def refit(current, families):
        if calls is not None:
            calls.append("refit")
        assert "qr" not in families
        np.testing.assert_array_equal(current.propensity.values, half)
        for slab in current.inner.propensity:
            np.testing.assert_array_equal(slab.values, half)
        return (
            reduced,
            () if current.companion is None else current.companion.reduced,
            current.inner.reduced,
        )

    try:
        return targeting.solve_with_reduction(
            data,
            nuisance,
            "mean",
            targeting.TargetingSpec(target_weights=False),
            reduction=targeting.ReductionSpec(refit=refit, order=order, guard=("g",)),
            bounds=bounds,
            nuisance_bound=0.05,
            scaled=data.outcome,
            weights=data.weights,
            observed=data.observed,
            max_outer=rounds,
            warn=False,
        )[1]
    finally:
        np.testing.assert_array_equal(g.values, half)


@pytest.mark.parametrize("order", ["drtmle", "benkeser"])
@pytest.mark.parametrize("kind", ["univariate", "bivariate"])
@pytest.mark.parametrize("boundary", ["(8)", "(10)", "joint"])
def test_rejection_retains_the_same_committed_pair(monkeypatch, order, kind, boundary):
    calls = []
    endpoints = []
    solve = targeting.solve_submodel
    closing = boundary == "joint"
    index = 4 if closing or ((boundary == "(8)") == (order == "benkeser")) else 5

    def forbidden(*args, **kwargs):
        pytest.fail("consumed rejected outcome or moved fixed g")

    def reject(y, initial, design, *args, **kwargs):
        fit = solve(y, initial, design, *args, **kwargs)
        assert fit.converged and fit.failure is None
        endpoints.append((y, fit.targeted.observed, design.observed))
        if len(endpoints) != index:
            return fit
        for name in (
            "solve_submodel",
            "_outcome_objective",
            "_column_block",
            "_restated_outcome_score",
        ):
            monkeypatch.setattr(targeting, name, forbidden)
        calls.append("rejected")
        return replace(fit, score=np.zeros_like(fit.score), converged=False)

    monkeypatch.setattr(targeting, "_solve_reduced_mechanism", forbidden)
    monkeypatch.setattr(targeting, "solve_submodel", reject)
    with pytest.raises(TreatmentFailure) as error:
        _fit(order, kind, rounds=1 if closing else 2, calls=calls)
    assert calls[-1] == "rejected"
    detail = error.value.detail
    assert detail["route"] == "complete_g" and not any(detail["score"])
    assert detail["step"] == ("closing:1" if closing else "outer:2")
    assert detail["equation"] == ("(8) and (10)" if closing else boundary)
    safe = detail["last_safe"]
    assert safe["step"] == "outer:1" and safe["rounds"] == 1
    assert safe["vintage"] == dict.fromkeys(
        ("gr1", "gr2") if kind == "univariate" else ("gr1",), "outer:1"
    )
    y, q, _ = endpoints[2]
    assert np.max(np.abs(q - endpoints[1][1])) > 0.05
    price = np.sum(y * np.log(q) + (1 - y) * np.log1p(-q))
    assert safe["last_trace"][-1] == pytest.approx(price)
    standard, extra = (1, 2) if order == "benkeser" else (2, 1)
    for name, j in (("fluctuation", standard), ("extra", extra)):
        assert safe[name]["objective"] == pytest.approx(price)
        design = endpoints[j][2]
        np.testing.assert_allclose(safe[name]["score"], design.T @ (y - q) / len(y), atol=1e-14)


@pytest.mark.parametrize("order", ["drtmle", "benkeser"])
@pytest.mark.parametrize("kind", ["univariate", "bivariate"])
@pytest.mark.parametrize("population", ["training", "excluded", "evaluation"])
def test_fixed_g_carry_isolation(monkeypatch, order, kind, population):
    baseline = _fit(order, kind, evaluate=False)
    solve = targeting.solve_submodel
    count = 0

    def poison(*args, **kwargs):
        nonlocal count
        fit = solve(*args, **kwargs)
        count += 1
        # Target (10) in the first round. Fold one trains on rows 0:16.
        if count != (2 if order == "drtmle" else 3):
            return fit
        carried = list(fit.carried)
        assert len(carried) == 4
        index = 3 if population == "evaluation" else 1
        item = carried[index]
        arm = item.arms[1.0].copy()
        arm[16 if population == "excluded" else 0] = np.nan
        carried[index] = replace(item, arms={**item.arms, 1.0: arm})
        return replace(fit, carried=tuple(carried))

    monkeypatch.setattr(targeting, "solve_submodel", poison)
    if population == "training":
        with pytest.raises(TreatmentFailure) as error:
            _fit(order, kind)
        detail = error.value.detail
        assert (detail["step"], detail["equation"], detail["fold"]) == ("outer:1", "(10)", 1)
        assert detail["population"] == "training"
        assert detail["last_safe"]["step"] == "prime"
        assert count == (2 if order == "drtmle" else 3)
        return
    result = _fit(order, kind)
    record = result.reduction
    assert result.mechanism is None and record.trace == baseline.reduction.trace
    np.testing.assert_array_equal(result.targeted.observed, baseline.targeted.observed)
    for arm in (0.0, 1.0):
        np.testing.assert_array_equal(result.targeted.arms[arm], baseline.targeted.arms[arm])
    if population == "evaluation":
        assert record.evaluation is None and not result.carried
        issue = record.evaluation_failure
        assert (issue["population"], issue["fold"], issue["equation"]) == ("evaluation", 1, "(10)")
    else:
        assert record.evaluation is not None and record.evaluation_failure is None
