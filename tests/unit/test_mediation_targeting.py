"""The tilts of a static mediation fit: the weighted per-block submodel, and the shared solver.

Each block's ``q`` and ``b`` tilt is a single column with the clever covariate's magnitude in
the regression weight (plan X5 2.3 steps 3 and 4).  Its weighted score is the clever-covariate
score, which the tests check off the truth, where both scores are nonzero along a wrong column.

The multi-column solve of :func:`~cleverly.estimators._mediation_targeting.solve_tilt` is kept
for the tilts that share one basis.  Its tolerance witness reads ``mediation_fixtures/s0_p1_rep37_gtilt.npz``: the offset, the five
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
from cleverly.estimators._mediation_targeting import _Clever, rank_revealed_basis, solve_tilt
from cleverly.estimators.mediation import MediationResult, MediationTMLE
from cleverly.exceptions import DataError
from cleverly.fluctuation import iterative
from cleverly.fluctuation._score import score_columns
from cleverly.utils.bounds import OutcomeFloor, expit, logit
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
    tilts = {**result.targeting.tilts, "b[0]": _solve()}
    recorded = replace(result, targeting=replace(result.targeting, tilts=tilts))
    assert recorded.inner_codes == {"b[0]": {"singular_hessian": 1}}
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


def test_every_iie_null_block_solves_its_own_confounder_tilt() -> None:
    """On the iie-null law the ``H_Z`` of ``theta(1, 1)`` and ``theta(1, 0)`` coincide.

    A pooled tilt over both columns is singular; each block's own single-column tilt is not.
    """
    result = _fit("iie_null", "q")
    nuisance = result.nuisance
    np.testing.assert_allclose(nuisance.oof_du[:, 0], nuisance.oof_du[:, 1], atol=1e-12)
    for k in range(3):
        solve = result.targeting.tilts[f"q[{k}]"]
        assert solve.converged
        assert solve.failure is None
        assert solve.relative < 1e-10
        assert result.targeting.final[f"q[{k}]"] < 1e-10


def _block_arrays(result: MediationResult, name: str, k: int) -> dict[str, np.ndarray]:
    """Block ``k``'s ``name`` tilt: its offset, column, outcome, weight and clever covariate."""
    data, nuisance = result.data, result.nuisance
    treated, control = BLOCKS[k]
    treatment = np.asarray(data.treatment, dtype=float)
    index = treatment.astype(int)
    rows = np.arange(data.n)
    z = np.asarray(data.confounder, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    clever = _Clever(nuisance.oof, nuisance.oof_du, result.targeting.bound, True)
    indicator = (index == treated).astype(float)
    if name == "q":
        h_z = clever.z(k, treated, treatment)
        return {
            "offset": logit(OutcomeFloor.fixed(0.9995).start(nuisance.oof.q[rows, index])),
            "column": indicator * np.sign(nuisance.oof_du[:, k]),
            "y": z,
            "weight": weights * np.abs(h_z),
            "clever": h_z,
        }
    beta_q = result.targeting.tilts[f"q[{k}]"].coefficients[0]
    q = np.array(nuisance.oof.q, copy=True)
    q[:, treated] = expit(
        logit(OutcomeFloor.fixed(0.9995).start(q[:, treated]))
        + beta_q * np.sign(nuisance.oof_du[:, k])
    )
    h_y = clever.y(treated, control, treatment, z, q)
    b = nuisance.oof.b[rows, index, z.astype(int)]
    return {
        "offset": logit(OutcomeFloor.fixed(0.9995).start(b)),
        "column": indicator,
        "y": np.asarray(result.data.outcome, dtype=float),
        "weight": weights * h_y,
        "clever": h_y,
    }


@functools.cache
def _off_truth() -> MediationResult:
    return _fit("with_z", "gqb")


@pytest.mark.parametrize("name", ["q", "b"])
@pytest.mark.parametrize("k", range(3))
def test_the_weighted_score_is_the_clever_covariate_score(name: str, k: int) -> None:
    """At perturbed ``g``, ``q`` and ``b`` each block's tilt moves, and solves both scores."""
    result = _off_truth()
    solve = result.targeting.tilts[f"{name}[{k}]"]
    assert abs(solve.coefficients[0]) > 1e-3
    arrays = _block_arrays(result, name, k)
    fitted = expit(arrays["offset"] + solve.coefficients[0] * arrays["column"])
    mask = np.ones(fitted.size, dtype=bool)
    weighted = score_columns(arrays["y"], fitted, arrays["column"][:, None], arrays["weight"], mask)
    clever = score_columns(
        arrays["y"], fitted, arrays["clever"][:, None], result.data.weights, mask
    )
    np.testing.assert_allclose(weighted, solve.score, rtol=0, atol=1e-15)
    np.testing.assert_allclose(weighted, clever, rtol=0, atol=1e-12)
    # Away from the solution the two scores still agree, and are not zero.
    away = expit(arrays["offset"])
    start = score_columns(arrays["y"], away, arrays["column"][:, None], arrays["weight"], mask)
    np.testing.assert_allclose(
        start,
        score_columns(arrays["y"], away, arrays["clever"][:, None], result.data.weights, mask),
        rtol=1e-12,
    )
    assert abs(start[0]) > 1e-6
    assert result.targeting.final[f"{name}[{k}]"] < 1e-10


@pytest.mark.parametrize("scale", [1e-3, 1e3])
def test_scaling_a_static_tilt_s_weight_leaves_the_solved_score_unchanged(scale: float) -> None:
    result = _off_truth()
    for name in ("q", "b"):
        arrays = _block_arrays(result, name, 1)
        column = arrays["column"][:, None]
        shipped = solve_tilt(arrays["offset"], column, arrays["y"], arrays["weight"], tol=1e-12)
        scaled = solve_tilt(
            arrays["offset"], column, arrays["y"], scale * arrays["weight"], tol=1e-12
        )
        assert shipped.relative < 1e-10
        assert scaled.relative < 1e-10
        np.testing.assert_allclose(scaled.coefficients, shipped.coefficients, atol=1e-9)
        np.testing.assert_allclose(scaled.score, scale * shipped.score, atol=1e-12 * scale)


def test_a_zero_weighted_column_is_skipped() -> None:
    """With a ``u`` difference of zero on every row the ``q`` tilts have nothing to solve."""
    result = _fit("with_z", "gqb")
    data, nuisance = result.data, result.nuisance
    flat = replace(
        nuisance,
        oof_du=np.zeros_like(nuisance.oof_du),
        du=tuple(np.zeros_like(du) for du in nuisance.du),
    )
    skipped = _mediation_targeting.target_static(
        data,
        np.asarray(data.outcome, dtype=float),
        flat,
        BLOCKS,
        bound=result.targeting.bound,
        alpha=0.9995,
        tol=1e-12,
    )
    for k in range(3):
        solve = skipped.tilts[f"q[{k}]"]
        assert (solve.kept, solve.converged, solve.failure, solve.relative) == (0, True, None, 0.0)
        assert solve.coefficients.tolist() == [0.0]
        assert skipped.tilts[f"b[{k}]"].relative < 1e-10
        assert result.targeting.tilts[f"q[{k}]"].kept == 1


def test_a_strong_confounder_error_is_solved(monkeypatch: pytest.MonkeyPatch) -> None:
    """The damping witness: ``logit q + 4 (2 A - 1)`` is solved by the backtracking step.

    With the line search replaced by one full Newton step the same tilt is not solved.  On
    this finite law a shift of 2, the plan's error on law S, is solved by full steps too, so
    the witness takes 4, the smallest integer shift at which the full step fails.
    """
    strong = Shifted(CellMean(), lambda x: 4.0 * (2.0 * x[:, 0] - 1.0))
    result = _fit("with_z", intermediate_learner=strong)
    assert all(result.targeting.tilts[f"q[{k}]"].converged for k in range(3))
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
