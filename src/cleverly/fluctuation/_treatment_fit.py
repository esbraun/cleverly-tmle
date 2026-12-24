"""Certified equation (9) fits and application of the selected production tilt."""

from __future__ import annotations

import math

import numpy as np

from .._typing import FloatArray, IntArray
from ._treatment_step import (
    TreatmentBlock,
    _increment,
    _tilt,
    check_probability,
    has_subnormal_weight,
)
from .mechanism import MechanismFluctuation, mechanism_score, solve_bounded_mechanism

_Bounds = tuple[float, float] | None
_Detail = dict[str, object]


class TreatmentFailure(ValueError):
    """A rejected treatment proposal, with diagnostics for transaction rollback."""

    def __init__(self, reason: str, stage: str, **detail: object) -> None:
        super().__init__(reason)
        self.detail: _Detail = {"indicator": None, "stratum": None, **detail}
        self.detail.update(reason=reason, stage=stage)


def _layout(
    propensity: FloatArray, covariate: FloatArray, arms: tuple[float, ...], bounds: _Bounds
) -> tuple[FloatArray, tuple[float, ...]]:
    # H is stratum-major, then term-major, then arm. The solver record is
    # arm-major. Binary complements share all columns and a single coefficient vector.
    binary = propensity.ndim == 1
    indicators = arms[1:] if binary else arms
    p = propensity[:, None] if binary else propensity
    if (
        (binary and len(arms) != 2)
        or not indicators
        or p.ndim != 2
        or p.shape[1] != len(indicators)
        or covariate.ndim != 2
        or len(covariate) != len(p)
        or not covariate.shape[1]
        or covariate.shape[1] % len(indicators)
        or (bounds is not None and not 0 < bounds[0] < bounds[1] < 1)
    ):
        raise TreatmentFailure("invalid treatment layout or bounds", "design")
    return np.array(p, dtype=float, copy=True), indicators


def _check_entry(p: FloatArray, bounds: _Bounds) -> None:
    check_probability(p)
    if bounds is not None and np.any((p < bounds[0]) | (p > bounds[1])):
        raise ValueError("incoming treatment probability outside resolved bounds")


def apply_treatment(
    propensity: FloatArray,
    covariate: FloatArray,
    epsilon: FloatArray,
    arms: tuple[float, ...],
    *,
    bounds: _Bounds,
) -> FloatArray:
    """Tilt only the required carry rows, with their own blocked design and offset."""
    p, indicators = _layout(propensity, covariate, arms, bounds)
    if epsilon.shape != (covariate.shape[1],):
        raise TreatmentFailure("invalid carry coefficient shape", "carry")
    coefficients = epsilon.reshape(len(indicators), -1)
    for j, indicator in enumerate(indicators):
        detail: _Detail = {"indicator": indicator}
        try:
            _check_entry(p[:, j], bounds)
            change = _increment(covariate[:, j :: len(indicators)], coefficients[j])
            raw = _tilt(p[:, j], change)
            s = raw if bounds is None else np.clip(raw, *bounds)
            clipped = raw != s
            detail.update(
                max_increment=float(np.max(np.abs(change), initial=0.0)),
                max_clipped_increment=float(np.max(np.abs(change[clipped]), initial=0.0)),
                clipped=int(clipped.sum()),
            )
            check_probability(s)
            if np.any(np.abs(change[clipped]) > math.log(3.0)):
                raise ValueError("clipped treatment logit increment exceeds log(3)")
            p[:, j] = s
        except (ValueError, ArithmeticError) as exc:
            raise TreatmentFailure(str(exc), "carry", **detail) from exc
    return p[:, 0] if propensity.ndim == 1 else p


def _fit_block(
    a: FloatArray,
    p: FloatArray,
    h: FloatArray,
    w: FloatArray,
    n: int,
    tol: float,
    bounds: _Bounds,
    detail: _Detail,
) -> tuple[FloatArray, FloatArray, float, int]:
    stage = "design"
    block = None
    try:
        _check_entry(p, bounds)
        if not len(w):
            detail.update(mass=0.0, rank=0, objective=0.0, updates=0, information=False)
            return np.zeros(h.shape[1]), p, 0.0, 0
        block = TreatmentBlock(a, p, h, w, n, tol)
        stage = "solve"
        if bounds is None:
            epsilon = block.solve_free()
            updates = block.updates
        else:
            # Only design diagnostics belong to every trial. A failed return
            # can retain an earlier proposal after a recovery candidate misses.
            detail.update(block.diagnostics)
            fit = solve_bounded_mechanism(
                a, p, h, w, bounds=bounds, tol=tol, qualify=lambda e: block.qualifies(e, bounds)
            )
            detail.update(
                solver_failure=fit.failure,
                solver_updates=fit.n_iter,
                solver_score=tuple(map(float, fit.score)),
                proposal=tuple(map(float, fit.epsilon)),
            )
            if not fit.converged or fit.failure is not None:
                raise ValueError(fit.failure or "bounded treatment solve failed")
            if fit.loglik is None or not math.isfinite(fit.loglik):
                raise ValueError("bounded treatment objective unavailable")
            epsilon, updates = fit.epsilon, fit.n_iter
        stage = "finish"
        detail["proposal"] = tuple(map(float, epsilon))
        result = block.finish(epsilon, bounds)
        detail.update(result.diagnostics)
        detail.update(
            epsilon=tuple(map(float, result.epsilon)), information=bool(block.design.rank)
        )
        objective = result.diagnostics["objective"]
        if not isinstance(objective, float) or not math.isfinite(objective):
            raise ValueError("treatment objective unavailable")
        return result.epsilon, result.prediction, objective, updates
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        if block is not None and (bounds is None or stage == "finish"):
            detail.update(block.diagnostics)
        raise TreatmentFailure(str(exc), stage, **detail) from exc


def solve_treatment(
    response: FloatArray,
    propensity: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    arms: tuple[float, ...],
    *,
    bounds: _Bounds,
    tol: float,
    strata: IntArray | None = None,
    n_strata: int = 1,
) -> tuple[MechanismFluctuation, tuple[_Detail, ...]]:
    """Solve independent indicator and stratum blocks, then restate full-sample scores."""
    p, indicators = _layout(propensity, covariate, arms, bounds)
    n, k = p.shape
    codes = np.zeros(n, dtype=np.int64) if strata is None else strata
    if (
        not n
        or n_strata < 1
        or covariate.shape[1] % (k * n_strata)
        or codes.shape != (n,)
        or not np.all((codes >= 0) & (codes < n_strata))
        or response.shape != (n,)
        or weights.shape != (n,)
        or not np.all(np.isfinite(weights) & (weights >= 0))
    ):
        raise TreatmentFailure("invalid treatment rows or strata", "design")
    width = covariate.shape[1] // (k * n_strata)
    epsilon = np.zeros((k, width * n_strata))
    initial, score, scale = (np.empty_like(epsilon) for _ in range(3))
    diagnostics: list[_Detail] = []
    objectives: list[float] = []
    iterations = 0
    if has_subnormal_weight(weights):
        raise TreatmentFailure("subnormal treatment weight", "design")
    try:
        mass = math.fsum(weights)
    except OverflowError as exc:
        raise TreatmentFailure("nonfinite treatment mass", "design") from exc
    threshold = tol * min(n, mass) / n
    if not math.isfinite(threshold):
        raise TreatmentFailure("nonfinite treatment score tolerance", "design")
    active = weights > 0
    for j, indicator in enumerate(indicators):
        a = response if propensity.ndim == 1 else (response == indicator).astype(float)
        h = covariate[:, j::k]
        incoming = p[:, j].copy()
        for code in range(n_strata):
            rows = active & (codes == code)
            columns = slice(code * width, (code + 1) * width)
            detail: _Detail = {
                "indicator": indicator,
                "stratum": None if strata is None else code,
                "positive_rows": int(rows.sum()),
            }
            e, s, objective, updates = _fit_block(
                a[rows], incoming[rows], h[rows, columns], weights[rows], n, tol, bounds, detail
            )
            epsilon[j, columns], p[rows, j] = e, s
            diagnostics.append(detail)
            objectives.append(objective)
            iterations = max(iterations, updates)
        # Preserve the original sample divisor and reduction order. Rows of
        # zero mass cannot contribute even when their designs are placeholders.
        masked = np.where(active[:, None], h, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            initial[j], _ = mechanism_score(a, incoming, masked, weights)
            score[j], scale[j] = mechanism_score(a, p[:, j], masked, weights)
        if not all(np.isfinite(x[j]).all() for x in (initial, score, scale)):
            raise TreatmentFailure("nonfinite treatment score", "score", indicator=indicator)
        # Strided summation can differ from the local reduction even for an
        # exact root. Check the actual reported means before consumption.
        misses = np.flatnonzero(np.abs(score[j]) > threshold)
        if misses.size:
            column = int(misses[0])
            raise TreatmentFailure(
                "assembled treatment score exceeds tolerance",
                "score",
                indicator=indicator,
                stratum=None if strata is None else column // width,
                column=column,
                score=tuple(map(float, score[j])),
                threshold=threshold,
            )
    try:
        loglik = math.fsum(objectives)
    except OverflowError as exc:
        raise TreatmentFailure("nonfinite treatment objective", "objective") from exc
    fit = MechanismFluctuation(
        propensity=p[:, 0] if propensity.ndim == 1 else p,
        epsilon=epsilon.ravel(),
        score=score.ravel(),
        score_scale=scale.ravel(),
        score_initial=initial.ravel(),
        n_iter=iterations,
        loglik=loglik,
    )
    return fit, tuple(diagnostics)
