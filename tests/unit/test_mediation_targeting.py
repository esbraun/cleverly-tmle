"""The tilts of a static mediation fit: the rank-revealed solve, its tolerance and its codes.

The tolerance witness reads ``mediation_fixtures/s0_p1_rep37_gtilt.npz``: the offset, the five
columns, the outcome and the weights of a full-rank tilt whose smallest singular value is
8.5e-7 of its largest (plan X5 4.1).  At the rounding-level tolerance of
:func:`~cleverly.estimators._mediation_targeting.rank_revealed_basis` all five directions are
kept and every score is solved; a relative tolerance of 1e-6 drops one and leaves a score
unsolved.  The Newton solve records ``singular_hessian`` on the way, which is not a failure.
"""

from __future__ import annotations

import functools
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from cleverly.data.mediation_data import MediationData
from cleverly.estimators import _mediation_targeting
from cleverly.estimators._mediation_targeting import _Columns, rank_revealed_basis, solve_tilt
from cleverly.estimators.mediation import MediationResult, MediationTMLE
from cleverly.exceptions import DataError
from cleverly.fluctuation import iterative
from cleverly.utils.bounds import logit, shrink_probabilities
from tests import discrete_law_mediation as law_module
from tests.unit._mediation_support import CellMean, Shifted, oracle_learners
from tests.unit._source_mutation import mutate

FIXTURE = Path(__file__).parent / "mediation_fixtures" / "s0_p1_rep37_gtilt.npz"
BLOCKS = ((1, 1), (1, 0), (0, 0))


@functools.cache
def _fixture() -> dict[str, np.ndarray]:
    with np.load(FIXTURE) as stored:
        arrays = {name: np.asarray(stored[name]) for name in stored.files}
    # The engine's weights have mean one; the fixture's sum to one.
    arrays["weights"] = arrays["weights"] * arrays["weights"].size
    return arrays


@functools.cache
def _data(name: str) -> MediationData:
    law = {"with_z": law_module.draw, "iie_null": law_module.iie_null}[name]()
    return MediationData.from_design(
        law.frame(),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder="Z",
    )


def _fit(name: str, wrong: str = "", **learners: object) -> MediationResult:
    return MediationTMLE(
        functional="interventional",
        cross_fit=False,
        g_bounds=1e-6,
        **{**oracle_learners(wrong), **learners},
    ).fit(_data(name))


def _solve(**kwargs: object) -> _mediation_targeting.TiltSolve:
    arrays = _fixture()
    return solve_tilt(
        arrays["offset"], arrays["columns"], arrays["y"], arrays["weights"], tol=1e-12, **kwargs
    )


def test_the_rounding_level_basis_keeps_every_direction_and_solves_every_score() -> None:
    solved = _solve()
    assert solved.kept == 5
    assert solved.converged
    assert solved.failure == "singular_hessian"
    assert solved.relative < 1e-10


def test_a_relative_tolerance_of_one_in_a_million_leaves_a_score_unsolved(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mutate(
        monkeypatch,
        _mediation_targeting,
        _mediation_targeting,
        "rank_revealed_basis",
        [
            (
                "keep = singular > max(columns.shape) * np.finfo(float).eps * singular[0]",
                "keep = singular > 1e-6 * singular[0]",
            )
        ],
    )
    solved = _solve()
    assert solved.kept == 4
    assert solved.relative > 1e-10


def test_an_inner_code_is_recorded_and_is_not_a_failure() -> None:
    result = _fit("with_z")
    tilts = dict(result.targeting.tilts, b=_solve())
    recorded = replace(result, targeting=replace(result.targeting, tilts=tilts))
    assert recorded.inner_codes == {"b": {"singular_hessian": 1}}
    assert recorded.validate().passed


def test_zero_columns_are_dropped_from_the_basis() -> None:
    assert rank_revealed_basis(np.zeros((6, 3)))[0].shape == (3, 0)
    arrays = _fixture()
    columns = np.column_stack([arrays["columns"][:, :2], np.zeros(arrays["y"].size)])
    solved = solve_tilt(arrays["offset"], columns, arrays["y"], arrays["weights"], tol=1e-12)
    assert solved.kept == 2
    assert solved.failure is None
    assert solved.relative < 1e-10


def test_scaling_a_column_leaves_the_solved_score_unchanged() -> None:
    arrays = _fixture()
    scaled = arrays["columns"] * np.array([1.0, 1e3, 1.0, 1e-3, 1.0])
    solved = solve_tilt(arrays["offset"], scaled, arrays["y"], arrays["weights"], tol=1e-12)
    assert solved.relative < 1e-10


def test_coincident_confounder_columns_are_solved_in_one_direction() -> None:
    """On the iie-null law the ``H_Z`` columns of ``theta(1, 1)`` and ``theta(1, 0)`` agree."""
    result = _fit("iie_null", "q")
    solve = result.targeting.tilts["q"]
    assert solve.kept == 2
    assert solve.relative < 1e-10
    data = _data("iie_null")
    nuisance = result.nuisance
    columns = _Columns(nuisance.oof, nuisance.oof_du, BLOCKS, 1e-6, True)
    treatment = np.asarray(data.treatment, dtype=float)
    z = columns.z_columns(treatment)
    np.testing.assert_allclose(z[:, 0], z[:, 1], atol=1e-12)
    offset = logit(
        shrink_probabilities(nuisance.oof.q[np.arange(data.n), treatment.astype(int)], 0.9995)
    )
    dropped = solve_tilt(offset, z[:, [0, 2]], np.asarray(data.confounder), data.weights, tol=1e-12)
    np.testing.assert_allclose(solve.score[[0, 2]], dropped.score, atol=1e-15)
    full = solve_tilt(
        offset, z, np.asarray(data.confounder), data.weights, tol=1e-12, basis=np.eye(3)
    )
    assert full.failure == "singular_hessian"


def test_a_strong_confounder_error_is_solved(monkeypatch: pytest.MonkeyPatch) -> None:
    """The damping witness: ``logit q + 4 (2 A - 1)`` is solved by the backtracking step.

    With the line search replaced by one full Newton step the same tilt is not solved.  On
    this finite law a shift of 2, the plan's error on law S, is solved by full steps too, so
    the witness takes 4, the smallest integer shift at which the full step fails.
    """
    strong = Shifted(CellMean(), lambda x: 4.0 * (2.0 * x[:, 0] - 1.0))
    result = _fit("with_z", intermediate_learner=strong)
    assert result.targeting.tilts["q"].converged
    assert max(result.scores.values()) < 1e-10
    mutate(
        monkeypatch,
        iterative,
        _mediation_targeting,
        "_newton_logistic",
        [("if candidate_loglik >= loglik - slack:", "if True:")],
    )
    with pytest.raises(DataError, match="not solved"):
        _fit("with_z", intermediate_learner=strong)


def test_no_truncation_at_the_truth_under_the_default_bound() -> None:
    data = _data("with_z")
    result = MediationTMLE(functional="interventional", cross_fit=False, **oracle_learners()).fit(
        data
    )
    support = result.diagnostics.support()
    assert support.at_bound == 0
    np.testing.assert_allclose(
        [result[name].psi for name in list(result.estimates)[:3]],
        law_module.truth(law_module.draw()),
        atol=1e-12,
    )
