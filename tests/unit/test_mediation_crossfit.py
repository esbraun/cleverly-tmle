"""The fold rule of a cross-fitted mediation fit (plan X5 2.3), with mutations M9 and M10.

Fold ``j``'s pseudo-regression ``v_j`` is fitted on its training rows ``T_j`` to a
pseudo-outcome built from fold ``j``'s own initial models.  Given the pooled tilt
coefficients, it therefore reads no outcome of a validation row of fold ``j``: changing those
outcomes leaves ``v_j`` unchanged (the conditional argument of step 6).  Building the
pseudo-outcome from each row's own out-of-fold models instead reads ``V_j`` through the other
folds' outcome regressions (M10).  The tilts are fitted on the out-of-fold predictions, so the
``q`` score is solved on them; a tilt fitted on one fold's training predictions is not (M9).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from cleverly.data.mediation_data import MediationData
from cleverly.estimators import _mediation_nuisance, _mediation_targeting, mediation
from cleverly.estimators._mediation_nuisance import (
    MediationNuisance,
    draw_folds,
    fit_nuisances,
)
from cleverly.estimators._mediation_targeting import StaticTargeting, _Columns
from cleverly.estimators.mediation import MediationResult, MediationTMLE
from cleverly.fluctuation._score import relative_score, score_columns, score_scale
from cleverly.utils.bounds import expit, logit, shrink_probabilities
from tests.unit import _capability_sweep_support as sweep
from tests.unit._source_mutation import mutate

BLOCKS = ((1, 1), (1, 0), (0, 0))
_SHIPPED_SOLVE: Callable[..., Any] = _mediation_targeting.solve_tilt


def _data(changes: dict[str, np.ndarray] | None = None) -> MediationData:
    frame = sweep._mediation_frame()
    for column, values in (changes or {}).items():
        frame[column] = values
    return MediationData.from_design(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder="Z",
    )


def _fit(data: MediationData) -> MediationResult:
    return MediationTMLE(
        functional="interventional", n_folds=3, random_state=0, **sweep._mediation_learners()
    ).fit(data)


def _pinned(monkeypatch: pytest.MonkeyPatch, coefficients: list[np.ndarray]) -> None:
    """Hold the ``q`` and ``b`` tilts of the next fit at ``coefficients`` (step 6)."""
    shipped = _SHIPPED_SOLVE
    calls = {"n": 0}

    def solve(offset: Any, columns: Any, y: Any, weights: Any, **kwargs: Any) -> Any:
        solved = shipped(offset, columns, y, weights, **kwargs)
        calls["n"] += 1
        if calls["n"] <= len(coefficients):
            from dataclasses import replace

            return replace(solved, coefficients=coefficients[calls["n"] - 1])
        return solved

    monkeypatch.setattr(_mediation_targeting, "solve_tilt", solve)


def _v_coefficients(targeting: StaticTargeting, fold: int) -> np.ndarray:
    return np.concatenate([np.ravel(model.coef_) for model in targeting.folds_v[fold]])


def _validation_changes() -> dict[str, np.ndarray]:
    """``Y`` and ``M`` changed on the validation rows of fold 0."""
    frame = sweep._mediation_frame()
    rows = np.flatnonzero(draw_folds(_data(), 3, True, 0).assignment == 0)
    changes = {column: frame[column].to_numpy(dtype=float).copy() for column in ("Y", "M1", "M2")}
    changes["Y"][rows] = 1.0 - changes["Y"][rows]
    changes["M1"][rows] = 1.0 - changes["M1"][rows]
    changes["M2"][rows] = changes["M2"][rows] + 1.0
    return changes


def _fold_dependency(monkeypatch: pytest.MonkeyPatch, *, pin: bool = True) -> float:
    """How far ``v_0`` moves when ``Y`` and ``M`` on the validation rows of fold 0 change.

    Fold 0's ``u`` reads neither, so its predictions on the unchanged covariates must stay
    bitwise equal whatever the targeting does.
    """
    data = _data()
    reference, _ = _target(data)
    pinned = [reference.tilts[name].coefficients for name in ("q", "b")]
    if pin:
        _pinned(monkeypatch, pinned)
    before, before_nuisance = _target(data)
    if pin:
        _pinned(monkeypatch, pinned)
    after, after_nuisance = _target(_data(_validation_changes()))
    np.testing.assert_array_equal(before_nuisance.du[0], after_nuisance.du[0])
    assert before_nuisance.models[0].u.keys() == after_nuisance.models[0].u.keys()
    return float(np.max(np.abs(_v_coefficients(before, 0) - _v_coefficients(after, 0))))


def _target(data: MediationData) -> tuple[StaticTargeting, MediationNuisance]:
    """The targeting step of :func:`_fit`, run without the fit's refusal of an unsolved score.

    Pinned coefficients leave the scores of changed data unsolved, which the fit refuses; the
    fold rule is a property of the step itself.
    """
    engine = MediationTMLE(
        functional="interventional", n_folds=3, random_state=0, **sweep._mediation_learners()
    )
    y = engine._outcome(data)
    folds = draw_folds(data, 3, True, 0)
    nuisance = fit_nuisances(data, y, engine._learners(data), folds, BLOCKS)
    targeting = mediation.target_static(
        data, y, nuisance, BLOCKS, bound=0.01, alpha=0.9995, tol=1e-12
    )
    return targeting, nuisance


def test_a_fold_pseudo_regression_reads_no_validation_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert _fold_dependency(monkeypatch) == 0.0


def test_unpinned_tilts_move_the_fold_pseudo_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control: re-solved on the changed data, the tilts move ``v_0`` through its target."""
    assert _fold_dependency(monkeypatch, pin=False) > 1e-6


def test_a_fold_u_fitted_on_every_row_reads_the_validation_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The witness of the ``u`` half: ``u_0`` fitted on ``V_0`` too moves with its ``M``."""
    mutate(
        monkeypatch,
        _mediation_nuisance,
        _mediation_nuisance,
        "fit_fold",
        [
            (
                "_fit(learners.pseudo, design, target, weights, train)",
                "_fit(learners.pseudo, design, target, weights, np.arange(data.n))",
            )
        ],
    )
    with pytest.raises(AssertionError, match="not equal"):
        _fold_dependency(monkeypatch)


def test_m10_row_own_out_of_fold_pseudo_outcomes_read_the_validation_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutate(
        monkeypatch,
        _mediation_targeting,
        mediation,
        "target_static",
        [
            (
                "target = _pseudo_outcome(fold_tilted[fold], treated, has_z)",
                "target = _pseudo_outcome(tilted, treated, has_z)",
            )
        ],
    )
    assert _fold_dependency(monkeypatch) > 1e-6


def _out_of_fold_q_score(result: MediationResult) -> float:
    """The ``q`` score at the stored coefficients, recomputed on the out-of-fold predictions."""
    data, nuisance = result.data, result.nuisance
    treatment = np.asarray(data.treatment, dtype=float)
    rows = np.arange(data.n)
    columns = _Columns(nuisance.oof, nuisance.oof_du, BLOCKS, result.targeting.bound, True)
    h = columns.z_columns(treatment)
    offset = logit(shrink_probabilities(nuisance.oof.q[rows, treatment.astype(int)], 0.9995))
    fitted = expit(offset + h @ result.targeting.tilts["q"].coefficients)
    weights = np.asarray(data.weights, dtype=float)
    mask = np.ones(data.n, dtype=bool)
    z = np.asarray(data.confounder, dtype=float)
    score = score_columns(z, fitted, h, weights, mask)
    return relative_score(score, score_scale(h, weights, mask))


def test_the_tilts_solve_the_out_of_fold_score() -> None:
    assert _out_of_fold_q_score(_fit(_data())) < 1e-10


def test_m9_a_tilt_on_one_fold_s_training_predictions_leaves_it_unsolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutate(
        monkeypatch,
        _mediation_targeting,
        mediation,
        "target_static",
        [("    view = nuisance.oof\n", "    view = nuisance.views[0]\n")],
    )
    assert _out_of_fold_q_score(_fit(_data())) > 1e-6
