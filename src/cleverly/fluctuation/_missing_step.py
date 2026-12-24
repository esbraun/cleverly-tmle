"""Certified bounded tilts for the missing-data DR-TMLE mechanisms."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import expit, logit

from .._typing import BoolArray, FloatArray, IntArray
from ._treatment_certificate import TreatmentCertificate
from ._treatment_design import TreatmentDesign
from ._treatment_fit import TreatmentFailure
from ._treatment_step import _SLACK, _increment, _product, _sum, has_subnormal_weight
from .mechanism import _LOGIT_GUARD, MechanismFluctuation, mechanism_score, solve_bounded_mechanism

_Bounds = tuple[float, float]
_Detail = dict[str, object]


def _range(values: FloatArray) -> tuple[float, float] | None:
    return (float(values.min()), float(values.max())) if values.size else None


def _tilt(
    offset: FloatArray, h: FloatArray, epsilon: FloatArray, bounds: _Bounds
) -> tuple[FloatArray, FloatArray, FloatArray]:
    change = _increment(h, epsilon)
    predictor = offset + change
    if not np.all(np.isfinite(predictor)):
        raise ValueError("nonfinite mechanism linear predictor")
    raw = expit(predictor)
    return change, raw, np.clip(raw, *bounds)


def _gain(
    z: FloatArray,
    p: FloatArray,
    s: FloatArray,
    change: FloatArray,
    v: FloatArray,
    mass: float,
    detail: _Detail,
) -> float:
    """Compare actual log probabilities, accounting directly for D=p=1 rows."""
    shift = max(0, -math.frexp(mass)[1]) if mass < 2.0**-512 else 0
    w = np.ldexp(v, shift) if shift else v
    interior = p < 1
    # At a certain observation the incoming log contribution is exactly zero.
    # Evaluate KL and the log-odds change only where both terms exist.
    lp, lq = np.log(p[interior]), np.log1p(-p[interior])
    ls, lt = np.log(s), np.log1p(-s)
    initial = _sum(_product(w[interior], np.where(z[interior] == 1, lp, lq)))
    contributions = _product(w, np.where(z == 1, ls, lt))
    objective = _sum(contributions)
    direct = _sum(contributions[~interior])
    ds, dt = ls[interior] - lp, lt[interior] - lq
    kl = _product(w[interior], s[interior] * ds + (1 - s[interior]) * dt)
    weighted = _product(w, z - s)
    actual = _product(weighted[interior], ds - dt)
    divergence, product = _sum(kl), _sum(actual)
    gain = objective - initial
    discrepancy = math.fsum((gain, -direct, -divergence, -product))
    scale = max(math.ldexp(mass, shift), abs(initial), abs(objective))
    slack = _SLACK * scale
    identity_slack = _SLACK * max(scale, _sum(np.abs(kl)), _sum(np.abs(actual)))
    stats = {
        "initial_objective": initial,
        "objective": objective,
        "gain": gain,
        "kl": divergence,
        "actual_product": product,
        "direct_gain": direct,
        "linear_product": _sum(_product(weighted, change)),
        "discrepancy": discrepancy,
        "gain_slack": slack,
        "identity_slack": identity_slack,
    }
    detail.update({key: math.ldexp(value, -shift) for key, value in stats.items()})
    if gain < -slack:
        raise ValueError("negative mechanism likelihood gain")
    if abs(discrepancy) > identity_slack:
        raise ValueError("mechanism likelihood identity discrepancy exceeds tolerance")
    result = math.ldexp(objective, -shift)
    if abs(result) < 2.0**-1022:
        raise ValueError("underflow reporting mechanism objective")
    return result


def _block(
    a: FloatArray,
    source: FloatArray,
    p: FloatArray,
    h: FloatArray,
    w: FloatArray,
    bounds: _Bounds,
    n: int,
    tol: float,
    detail: _Detail,
) -> tuple[FloatArray, FloatArray, float, int]:
    """Select on positive solve weights. Apply once to all required prediction rows."""
    active = w > 0
    mass = _sum(w)
    threshold = tol * min(mass, n)
    lower, upper = bounds
    detail.update(
        positive_rows=int(active.sum()),
        required_rows=len(w),
        mass=mass,
        threshold=threshold,
        bounds=bounds,
        source_range=_range(source),
        incoming_range=_range(p),
        changed=int((source != p).sum()),
        changed_mass=_sum(w[source != p]),
        incoming_lower_contacts=int((p == lower).sum()),
        incoming_upper_contacts=int((p == upper).sum()),
    )
    if not (
        np.all((source >= 0) & (source <= 1))
        and np.all(
            (p >= lower) & ((p <= upper) | ((p == 1) & (detail["component"] == "observation")))
        )
        and np.all(np.isfinite(1.0 / p))
        and np.all(np.isfinite(h))
        and np.all((a[active] == 0) | (a[active] == 1))
        and math.isfinite(threshold)
    ):
        raise ValueError("invalid mechanism block inputs")
    if np.any(active & (p == 1) & (a == 0)):
        raise ValueError("positive-weight missed outcome at observation probability one")
    guarded = np.clip(source, _LOGIT_GUARD, 1.0 - _LOGIT_GUARD)
    offset = logit(guarded)
    detail.update(
        guarded_range=_range(guarded),
        guarded_rows=int((guarded != source).sum()),
        offset_range=_range(offset),
    )
    z, x, v, o = a[active], h[active], w[active], offset[active]
    design = TreatmentDesign(x)
    detail.update(
        rank=design.rank,
        pivots=design.pivots,
        scales=design.scales,
        condition=design.condition,
        information=bool(design.rank),
    )
    cert = TreatmentCertificate(x, design.c, z, v, n, tol)

    def solved(s: FloatArray, checks: _Detail) -> bool:
        gradient = ((v * (z - s))[:, None] * x).sum(axis=0)
        checks.update(
            gradient=tuple(map(float, gradient)),
            method="unchecked",
            max_correction=None,
            min_margin=None,
        )
        if not np.all(np.isfinite(gradient) & (np.abs(gradient) <= threshold)):
            return False
        passed = cert.check(s)
        checks.update(
            method=cert.method, max_correction=cert.max_correction, min_margin=cert.min_margin
        )
        return passed

    def qualify(theta: FloatArray) -> bool:
        try:
            epsilon = design.coefficient(theta)
            # Recovery can test a different coefficient than the one returned.
            return solved(_tilt(o, x, epsilon, bounds)[2], {})
        except (ValueError, ArithmeticError):
            return False

    updates = 0
    epsilon = np.zeros(h.shape[1])
    if design.rank:
        detail["check"] = "solve"
        fit = solve_bounded_mechanism(
            z, source[active], design.c, v, bounds=bounds, tol=tol, qualify=qualify
        )
        detail.update(
            solver_failure=fit.failure,
            solver_updates=fit.n_iter,
            solver_score=tuple(map(float, fit.score)),
            proposal=tuple(map(float, fit.epsilon)),
        )
        if not fit.converged or fit.failure is not None:
            raise ValueError(fit.failure or "bounded mechanism solve failed")
        if fit.loglik is None or not math.isfinite(fit.loglik):
            raise ValueError("bounded mechanism objective unavailable")
        epsilon, updates = design.coefficient(fit.epsilon), fit.n_iter

    detail.update(check="finish", epsilon=tuple(map(float, epsilon)), updates=updates)
    change, raw, s = _tilt(offset, h, epsilon, bounds)
    clipped = raw != s
    detail.update(
        predictor_range=_range(offset + change),
        preclip_range=_range(raw),
        prediction_range=_range(s),
        lower_contacts=int((s == lower).sum()),
        upper_contacts=int((s == upper).sum()),
        clipped=int(clipped.sum()),
        max_increment=float(np.max(np.abs(change), initial=0.0)),
        max_clipped_increment=float(np.max(np.abs(change[clipped]), initial=0.0)),
    )
    if not np.all(np.isfinite(1.0 / s)):
        raise ValueError("nonfinite mechanism reciprocal")
    if mass:
        if not solved(s[active], detail):
            raise ValueError("mapped mechanism gradient, correction or strict margin uncertified")
        objective = _gain(z, p[active], s[active], change[active], v, mass, detail)
    else:
        objective = 0.0
        detail.update(initial_objective=0.0, objective=0.0, gain=0.0)
    if np.any(np.abs(change[clipped]) > math.log(3.0)):
        raise ValueError("clipped mechanism logit increment exceeds log(3)")
    return epsilon, s, objective, updates


def solve_missing_step(
    response: FloatArray,
    source: FloatArray,
    incoming: FloatArray,
    covariate: FloatArray,
    weights: FloatArray,
    *,
    bounds: _Bounds,
    tol: float,
    indicator: float,
    component: str,
    strata: IntArray | None = None,
    n_strata: int = 1,
    required: BoolArray | None = None,
) -> tuple[MechanismFluctuation, tuple[_Detail, ...]]:
    """Solve one binary equation on its own strata with full-sample score divisors.

    Source supplies the guarded offset. Incoming is the effective probability
    already used for division. For response tilts, weights mask to the observed
    treatment arm but required includes predictions in the other arms too.
    """
    a, g, p, h, w = (
        np.asarray(x, dtype=float) for x in (response, source, incoming, covariate, weights)
    )
    n = a.size
    codes = np.zeros(n, dtype=np.int64) if strata is None else strata
    keep = np.ones(n, dtype=bool) if required is None else required
    base: _Detail = {"component": component, "indicator": indicator}
    if not (
        n
        and n_strata > 0
        and (n_strata == 1 or strata is not None)
        and a.shape == g.shape == p.shape == w.shape == codes.shape == keep.shape == (n,)
        and keep.dtype == bool
        and np.issubdtype(codes.dtype, np.integer)
        and h.ndim == 2
        and len(h) == n
        and h.shape[1]
        and h.shape[1] % n_strata == 0
        and np.all((codes[keep] >= 0) & (codes[keep] < n_strata))
        and np.all(np.isfinite(w) & (w >= 0))
        and not has_subnormal_weight(w)
        and np.all(keep | (w == 0))
        and 0 < bounds[0] < bounds[1] < 1
        and math.isfinite(tol)
        and tol >= 0
    ):
        raise TreatmentFailure(
            "invalid missing mechanism layout, weights or bounds", "design", **base
        )
    width = h.shape[1] // n_strata
    epsilon, prediction = np.zeros(h.shape[1]), p.copy()
    diagnostics: list[_Detail] = []
    objectives: list[float] = []
    iterations = 0
    detail = base.copy()
    try:
        for code in range(n_strata):
            detail = {**base, "stratum": None if strata is None else code, "check": "design"}
            rows = keep & (codes == code)
            columns = slice(code * width, (code + 1) * width)
            if np.any(h[keep & ~rows, columns] != 0):
                raise ValueError("mechanism columns must be blocked by stratum")
            with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
                e, s, objective, updates = _block(
                    a[rows], g[rows], p[rows], h[rows, columns], w[rows], bounds, n, tol, detail
                )
            epsilon[columns], prediction[rows] = e, s
            objectives.append(objective)
            iterations = max(iterations, updates)
            diagnostics.append(detail)

        detail = {**base, "check": "score"}
        active = w > 0
        z = np.where(active, a, 0.0)
        x = np.where(active[:, None], h, 0.0)
        with np.errstate(over="raise", invalid="raise"):
            initial, _ = mechanism_score(z, np.where(active, p, 0.0), x, w)
            score, scale = mechanism_score(z, np.where(active, prediction, 0.0), x, w)
        if not all(np.all(np.isfinite(value)) for value in (initial, score, scale)):
            raise ValueError("nonfinite assembled mechanism score or scale")
        for code, detail in enumerate(diagnostics):
            columns = slice(code * width, (code + 1) * width)
            threshold = tol * min(n, _sum(w[codes == code])) / n
            detail.update(score=tuple(map(float, score[columns])), score_threshold=threshold)
            if np.any(np.abs(score[columns]) > threshold):
                detail["check"] = "score"
                raise ValueError("assembled mechanism score exceeds tolerance")
        detail = {**base, "check": "objective"}
        objective = math.fsum(objectives)
    except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
        raise TreatmentFailure(str(exc), str(detail["check"]), **detail) from exc
    return MechanismFluctuation(
        propensity=prediction,
        epsilon=epsilon,
        score=score,
        score_scale=scale,
        score_initial=initial,
        n_iter=iterations,
        loglik=objective,
    ), tuple(diagnostics)
