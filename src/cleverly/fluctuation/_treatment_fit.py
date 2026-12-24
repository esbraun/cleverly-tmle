"""Certified equation (9) fits and application of the selected production tilt."""

from __future__ import annotations

import math

import numpy as np

from .._typing import FloatArray, IntArray
from ._treatment_segment import TreatmentBox, carry_segment, freeze_box, solve_segment
from ._treatment_step import (
    TreatmentBlock,
    TreatmentResult,
    _increment,
    _tilt,
    check_probability,
    has_subnormal_weight,
)
from .mechanism import MechanismFluctuation, mechanism_score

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


def _interval(
    p: FloatArray, bounds: _Bounds, box: TreatmentBox | None, binary: bool
) -> TreatmentBox:
    if box is None:
        box = freeze_box(p, bounds, binary)
    if box.entry.shape != p.shape:
        raise ValueError("invalid treatment box shape")
    box.check(p)
    return box


def _former(raw: FloatArray, change: FloatArray, bounds: _Bounds, detail: _Detail) -> FloatArray:
    """The former clipping comparison precedes any envelope or fraction."""
    endpoint = raw if bounds is None else np.clip(raw, *bounds)
    clipped = raw != endpoint
    maximum = float(np.max(np.abs(change[clipped]), initial=0.0))
    detail.update(
        max_increment=float(np.max(np.abs(change), initial=0.0)),
        max_clipped_increment=maximum,
        clipped=int(clipped.sum()),
        former_increment_exceeded=maximum > math.log(3.0),
    )
    return endpoint


def _contacts(p: FloatArray, bounds: _Bounds, box: TreatmentBox, detail: _Detail) -> None:
    """Keep explicit contacts distinct even when both limits coincide."""
    detail.update(
        explicit_lower_contacts=None if bounds is None else int((p == bounds[0]).sum()),
        explicit_upper_contacts=None if bounds is None else int((p == bounds[1]).sum()),
        lower_contacts=int((p == box.lower).sum()),
        upper_contacts=int((p == box.upper).sum()),
    )


def apply_treatment(
    propensity: FloatArray,
    covariate: FloatArray,
    epsilon: FloatArray,
    arms: tuple[float, ...],
    *,
    bounds: _Bounds,
    fractions: FloatArray,
    box: TreatmentBox | None = None,
    strata: IntArray | None = None,
    n_strata: int = 1,
    diagnostics: list[_Detail] | None = None,
    former: FloatArray | None = None,
) -> FloatArray:
    """Apply the production fraction to each carry's own projected direction."""
    p, indicators = _layout(propensity, covariate, arms, bounds)
    n, k = p.shape
    codes = np.zeros(n, dtype=np.int64) if strata is None else strata
    if (
        epsilon.shape != (covariate.shape[1],)
        or n_strata < 1
        or covariate.shape[1] % (k * n_strata)
        or codes.shape != (n,)
        or not np.all((codes >= 0) & (codes < n_strata))
        or fractions.shape != (k * n_strata,)
        or not np.all((fractions >= 0) & (fractions <= 1))
    ):
        raise TreatmentFailure("invalid treatment carry layout or fractions", "carry")
    coefficients = epsilon.reshape(k, n_strata, -1)
    width = coefficients.shape[2]
    binary = propensity.ndim == 1
    for j, indicator in enumerate(indicators):
        for code in range(n_strata):
            rows = codes == code
            alpha = float(fractions[j * n_strata + code])
            detail: _Detail = {
                "indicator": indicator,
                "stratum": None if strata is None else code,
                "fraction": alpha,
            }
            if diagnostics is not None:
                diagnostics.append(detail)
            if not rows.any():
                continue
            try:
                incoming = p[rows, j]
                _check_entry(incoming, bounds)
                local = None if box is None else (box[rows] if binary else box[rows, j])
                interval = _interval(incoming, bounds, local, binary)
                if alpha == 0:
                    # Even finite production coefficients can overflow on a
                    # carry. A zero step does not extrapolate them at all.
                    change = np.zeros_like(incoming)
                    previous = np.full_like(incoming, np.nan)
                    detail.update(
                        former_increment_exceeded=None, former_unavailable="zero_fraction"
                    )
                else:
                    columns = slice(code * width, (code + 1) * width)
                    change = _increment(covariate[:, j::k][rows, columns], coefficients[j, code])
                    previous = _former(_tilt(incoming, change), change, bounds, detail)
                if former is not None:
                    former.reshape(n, k)[rows, j] = previous
                prediction, audit = carry_segment(incoming, change, interval, alpha)
                detail.update(audit)
                _contacts(prediction, bounds, interval, detail)
                p[rows, j] = prediction
            except (ValueError, ArithmeticError) as exc:
                raise TreatmentFailure(str(exc), "carry", **detail) from exc
    return p[:, 0] if binary else p


def _propose(
    a: FloatArray,
    p: FloatArray,
    h: FloatArray,
    w: FloatArray,
    n: int,
    tol: float,
    bounds: _Bounds,
    box: TreatmentBox | None,
    binary: bool,
    detail: _Detail,
) -> tuple[TreatmentBlock, TreatmentResult, TreatmentBox]:
    stage = "design"
    block = None
    try:
        _check_entry(p, bounds)
        interval = _interval(p, bounds, box, binary)
        block = TreatmentBlock(a, p, h, w, n, tol)
        stage = "solve"
        epsilon = block.solve_free()
        stage = "finish"
        detail["proposal"] = tuple(map(float, epsilon))
        free = block.finish(epsilon, None)
        # Only the proposal has a design certificate. Keep its likelihood
        # under "free" so unavailable segment checks cannot inherit it.
        for key in (
            "rank",
            "pivots",
            "scales",
            "condition",
            "mass",
            "threshold",
            "gradient",
            "updates",
            "method",
            "max_correction",
            "min_margin",
        ):
            detail[key] = free.diagnostics[key]
        detail.update(
            free=free.diagnostics,
            free_certified=True,
            epsilon=tuple(map(float, free.epsilon)),
            information=bool(block.design.rank),
        )
        objective = free.diagnostics.get("objective")
        if not isinstance(objective, float) or not math.isfinite(objective):
            raise ValueError("treatment objective unavailable")
        return block, free, interval
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        if block is not None:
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
    box: TreatmentBox | None = None,
    former: FloatArray | None = None,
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
    binary = propensity.ndim == 1
    fractions = np.zeros((k, n_strata))
    if box is not None and box.entry.shape == propensity.shape:
        box = box[active]
    if box is not None and box.entry.shape != propensity[active].shape:
        raise TreatmentFailure("invalid treatment box shape", "design")
    if former is not None:
        former[:] = propensity
    for j, indicator in enumerate(indicators):
        a = response if binary else (response == indicator).astype(float)
        a = np.where(active, a, 0.0)
        h = covariate[:, j::k]
        incoming = np.where(active, p[:, j], 0.0)
        proposal = incoming.copy()
        pending = []
        for code in range(n_strata):
            rows = active & (codes == code)
            columns = slice(code * width, (code + 1) * width)
            detail: _Detail = {
                "indicator": indicator,
                "stratum": None if strata is None else code,
                "positive_rows": int(rows.sum()),
            }
            diagnostics.append(detail)
            if not rows.any():
                detail.update(
                    mass=0.0,
                    rank=0,
                    objective=0.0,
                    updates=0,
                    information=False,
                    alpha=0.0,
                    fraction=0.0,
                    segment_reason="zero_mass",
                    identity=True,
                )
                continue
            selected = codes[active] == code
            local = None if box is None else (box[selected] if binary else box[selected, j])
            block, free, interval = _propose(
                a[rows],
                incoming[rows],
                h[rows, columns],
                weights[rows],
                n,
                tol,
                bounds,
                local,
                binary,
                detail,
            )
            epsilon[j, columns], proposal[rows] = free.epsilon, free.prediction
            iterations = max(iterations, block.updates)
            previous = _former(free.prediction, free.increment, bounds, detail)
            if former is not None:
                former.reshape(n, k)[rows, j] = previous
            pending.append((code, rows, block, free, interval, detail))
        # The local and assembled reductions can differ. Check the latter
        # before projection, retaining the full divisor and masking placeholders.
        masked = np.where(active[:, None], h, 0.0)
        with np.errstate(over="ignore", invalid="ignore"):
            initial[j], _ = mechanism_score(a, incoming, masked, weights)
            free_score, free_scale = mechanism_score(a, proposal, masked, weights)
        if not all(np.isfinite(x).all() for x in (initial[j], free_score, free_scale)):
            raise TreatmentFailure("nonfinite treatment score", "score", indicator=indicator)
        misses = np.flatnonzero(np.abs(free_score) > threshold)
        if misses.size:
            column = int(misses[0])
            raise TreatmentFailure(
                "assembled treatment score exceeds tolerance",
                "score",
                indicator=indicator,
                stratum=None if strata is None else column // width,
                column=column,
                score=tuple(map(float, free_score)),
                threshold=threshold,
            )
        for code, rows, block, free, interval, detail in pending:
            try:
                segment = solve_segment(block, free, interval, diagnostics=detail)
                if not math.isfinite(segment.objective):
                    raise ValueError("treatment segment objective unavailable")

                _contacts(segment.prediction, bounds, interval, detail)
                detail.update(fraction=segment.alpha, segment_valid=True)
                fractions[j, code], p[rows, j] = segment.alpha, segment.prediction
                objectives.append(segment.objective)
            except (ValueError, ArithmeticError) as exc:
                raise TreatmentFailure(str(exc), "segment", **detail) from exc
        with np.errstate(over="ignore", invalid="ignore"):
            score[j], scale[j] = mechanism_score(a, np.where(active, p[:, j], 0.0), masked, weights)
        if not all(np.isfinite(x[j]).all() for x in (score, scale)):
            raise TreatmentFailure(
                "nonfinite realized treatment score", "score", indicator=indicator
            )
        for code, detail in enumerate(diagnostics[-n_strata:]):
            columns = slice(code * width, (code + 1) * width)
            detail.update(
                free_score=tuple(map(float, free_score[columns])),
                score=tuple(map(float, score[j, columns])),
                score_scale=tuple(map(float, scale[j, columns])),
                score_passed=bool(np.all(np.abs(score[j, columns]) <= threshold)),
                score_threshold=threshold,
            )
    try:
        loglik = math.fsum(objectives)
    except OverflowError as exc:
        raise TreatmentFailure("nonfinite treatment objective", "objective") from exc
    fit = MechanismFluctuation(
        propensity=p[:, 0] if binary else p,
        epsilon=epsilon.ravel(),
        score=score.ravel(),
        score_scale=scale.ravel(),
        score_initial=initial.ravel(),
        n_iter=iterations,
        loglik=loglik,
        converged=bool(np.all(np.abs(score) <= threshold)),
        segment_valid=True,
        segment_fractions=fractions.ravel(),
    )
    return fit, tuple(diagnostics)
