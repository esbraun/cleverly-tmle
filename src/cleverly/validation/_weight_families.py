"""Inverse-weight members of the family fits (X132 Part C).

Each family's members reuse :func:`~cleverly.validation._weight_calibration.member` and join
the family's own calibration slopes in one Bonferroni family through
:func:`~cleverly.validation._weight_calibration.assemble`.

The augmented trial (``AdaptiveTMLE``) divides by the treatment probability ``g`` and its
complement in the trial-membership covariates, and by the outcome's missingness probability in
the augmented outcome. Nothing in its estimator divides by a trial-membership probability, so
those mechanisms keep their slopes only. ``tests/unit/test_weight_calibration.py`` pins the
divisions.
"""

from __future__ import annotations

import functools
from typing import Any, Final

import numpy as np

from .._typing import FloatArray, IntArray
from ..estimators._mediation_targeting import mechanism_margin
from ._weight_calibration import (
    IW_FLOOR,
    IW_IN_SAMPLE,
    InverseWeightCalibration,
    Mechanism,
    Spec,
    assemble,
    member,
)
from ._weight_longitudinal import RatioRows

__all__ = [
    "ATMLE_CONTROLS_ONLY",
    "ATMLE_PAIR_UNITS",
    "IW_COMPATIBILITY",
    "IW_MEDIATION_TILT",
    "IW_MEDIATION_WEIGHTED",
    "atmle_weight_reading",
    "family_weight_reading",
    "mediation_weight_reading",
]

#: The arm-1 member of an augmented trial whose external data hold controls only (R-C4).
ATMLE_CONTROLS_ONLY: Final = (
    "the external data hold controls only, so the trial-membership covariate of the treated "
    "arm is 0 and nothing divides by the probability of treatment"
)

#: What the cross-validated working-model form's reading does not see (plan C 2.5).
ATMLE_PAIR_UNITS: Final = (
    "In the cross-validated working-model form the members read the out-of-fold "
    "probabilities the evaluation rows divide by; the training units of each fold divide by "
    "their own refitted probabilities, which are not stored and are not tested."
)


def family_weight_reading(
    result: Any, seed: int | None = None, draws: int | None = None
) -> InverseWeightCalibration:
    """A family fit's members, in one family with the slopes of its calibration check.

    The answer is cached on the fit, so the calibration check and
    :func:`~cleverly.validation.inverse_weight_calibration` read the same redraws, on an
    unseeded fit too.

    Parameters
    ----------
    result : object
        An augmented-trial, mediation, continuous-time survival or continuous-time
        longitudinal fit.
    seed : int or None
        An explicit seed, or ``None`` for the fit's.
    draws : int or None
        ``draws=``.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    from .._assessment_cache import _cached
    from ._learner_assessment import _family_tested
    from ._learner_families import is_augmented_trial

    def compute() -> InverseWeightCalibration:
        from ._learner_families import is_continuous_longitudinal, is_continuous_survival
        from ._weight_cl import cl_weight_reading
        from ._weight_survival import cs_weight_reading

        _, tested, _ = _family_tested(result)
        build = (
            atmle_weight_reading
            if is_augmented_trial(result)
            else cs_weight_reading
            if is_continuous_survival(result)
            else cl_weight_reading
            if is_continuous_longitudinal(result)
            else mediation_weight_reading
        )
        return build(result, slopes=len(tested), seed=seed, draws=draws)

    return _cached(result, "diagnostics.family_weight_calibration", (seed, draws), {}, compute)


def atmle_weight_reading(
    result: Any,
    *,
    slopes: int,
    floor: float = IW_FLOOR,
    seed: int | None = None,
    draws: int | None = None,
    statistics: bool = True,
) -> InverseWeightCalibration:
    """The members of an augmented-trial fit, tested in one family with ``slopes`` slopes.

    The members read the cross-fitted probabilities before the estimator's bounds:
    ``treatment_probability`` for each arm (``1 - g`` for the controls, ``g`` for the
    treated, on every pooled row), and ``missingness_raw`` at the row's own trial membership
    and arm. When the seed is ``None``, the redraws use the fit's recorded seed.

    Parameters
    ----------
    result : AdaptiveTMLEResult
        The fit.
    slopes : int
        The calibration slopes of the family's nuisance report the members join.
    floor : float
        The expected-count floor of the groups.
    seed : int or None
        An explicit seed for the redraws.
    draws : int or None
        ``draws=`` of :func:`~cleverly.validation.inverse_weight_calibration`.
    statistics : bool
        ``False`` builds the eligibility only.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    fit, data = result.fit, result.data
    a = np.asarray(data.treatment, dtype=float)
    n = a.size
    every = np.ones(n, dtype=float)
    in_sample = bool(fit.folds.is_single)
    fitted = IW_IN_SAMPLE if in_sample else None
    low, high = (float(bound) for bound in fit.probability_bounds)
    raw_g = np.asarray(fit.treatment_probability, dtype=float)
    # Learned scores rank within their cross-fitting folds (fold_key).
    assignment = None if in_sample else np.asarray(fit.folds.assignment)
    specs: list[Spec] = []

    def add(
        name: str,
        mechanism: Mechanism,
        level: str,
        indicator: Any,
        score: Any,
        bound: tuple[float, float],
        omission: str | None,
    ) -> None:
        values = np.asarray(score, dtype=float)
        specs.append(
            functools.partial(
                member,
                name,
                mechanism,
                level,
                "estimated",
                np.asarray(indicator, dtype=float),
                values,
                every,
                None,
                bound=bound,
                clipped=(values < bound[0]) | (values > bound[1]),
                omission=omission,
                floor=floor,
                fold=assignment,
            )
        )

    labels = {arm: str(data.arm_label(arm)) for arm in (0.0, 1.0)}
    add(
        f"propensity[{labels[0.0]}]",
        "propensity",
        labels[0.0],
        a == 0.0,
        1.0 - raw_g,
        (1.0 - high, 1.0 - low),
        fitted,
    )
    add(
        f"propensity[{labels[1.0]}]",
        "propensity",
        labels[1.0],
        a == 1.0,
        raw_g,
        (low, high),
        ATMLE_CONTROLS_ONLY if fit.diagnostics.controls_only else fitted,
    )
    if fit.missingness_raw is not None:
        add(
            "missingness",
            "missingness",
            "recorded",
            np.asarray(data.observed, dtype=bool),
            fit.missingness_raw,
            (low, 1.0),
            fitted,
        )
    return assemble(
        result,
        specs,
        (),
        slopes=slopes,
        weights=every,
        clustered=False,
        in_sample=in_sample,
        n_repeats=1,
        floor=floor,
        seed=seed,
        draws=draws,
        statistics=statistics,
        backend=getattr(data, "backend", None),
        seed_root=int(result.provenance.random_state),
        notes=(ATMLE_PAIR_UNITS,) if fit.form == "cv" else (),
        balance_tables=False,
    )


# ------------------------------------------------------------------------------ mediation

#: The compatibility member's reference (plan C 2.1).
IW_COMPATIBILITY: Final = (
    "The h-g compatibility member tests h at the control arm on groups of the treatment "
    "model's score, weighted by 1/g there: summed over its rows, its moment is g's own residual "
    "moment less the gap between h averaged over the mediators and g, so with g's member it "
    "tests their compatibility; the gap itself has no reference that holds on fitted models."
)

#: The weighted members' condition (plan B 2.2, plan C 2.1).
IW_MEDIATION_WEIGHTED: Final = (
    "The mediated members weight each row by the rest of the clever covariate; under "
    "calibration alone they also need that weight to carry no information about the score's "
    "error within a group."
)

#: What an incremental mediation reading does not see (plan C 2.1).
IW_MEDIATION_TILT: Final = (
    "On an incremental fit the members read the initial out-of-fold treatment model; the "
    "estimator divides by the treatment model after its targeting tilt, shrunk to "
    "[{low:g}, {high:g}], which differs from it by a term of order one over root n and is "
    "not tested."
)


def _arm_rows(
    label: Any, probability: Any, weight: Any, stratifier: Any, clipped: Any
) -> RatioRows:
    """A weighted arm member in ratio form: label ``1{A = a}``, ratio ``1/h(a)`` at ``a``."""
    p = np.asarray(probability, dtype=float)
    n = p.size
    with np.errstate(divide="ignore"):
        inverse = np.where(p > 0.0, 1.0 / np.where(p > 0.0, p, 1.0), np.inf)
    return RatioRows(
        label=np.asarray(label, dtype=np.int64),
        probabilities=np.column_stack([1.0 - p, p]),
        ratios=np.column_stack([np.zeros(n), inverse]),
        weights=np.asarray(weight, dtype=float),
        stratifier=np.asarray(stratifier, dtype=float),
        unit=np.arange(n, dtype=np.int64),
        cluster=None,
        clipped=np.asarray(clipped, dtype=bool),
    )


def _log_ratio(numerator: FloatArray, denominator: FloatArray) -> FloatArray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(np.log(numerator / denominator), dtype=float)


def mediation_weight_reading(
    result: Any,
    *,
    slopes: int,
    floor: float = IW_FLOOR,
    seed: int | None = None,
    draws: int | None = None,
    statistics: bool = True,
) -> InverseWeightCalibration:
    """The members of a mediation fit, tested in one family with ``slopes`` slopes.

    A static fit reads ``g`` per compared arm (A's member), ``h`` at the treated arm weighted
    by ``h(control | M, W)/g(control | W)`` on the cross-arm block, ``r`` per compared arm and
    confounder level weighted by ``q``, and the h-g compatibility member. An incremental fit
    reads, per shift, the tilt ratio :math:`g_\\delta(A \\mid W)/g(A \\mid W)` and ``h`` per arm
    weighted by :math:`g_\\delta(a \\mid W)`, and ``r`` as the static fit. Every score is the
    unclipped out-of-fold initial fit (plan C 2.1).

    Parameters
    ----------
    result : MediationResult
        The fit.
    slopes : int
        The calibration slopes of the mediation family the members join.
    floor : float
        The expected-count floor of the groups.
    seed : int or None
        An explicit seed for the redraws.
    draws : int or None
        ``draws=`` of :func:`~cleverly.validation.inverse_weight_calibration`.
    statistics : bool
        ``False`` builds the eligibility only.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    from ._weight_longitudinal import ratio_member

    data = result.data
    view = result.nuisance.oof
    n = int(data.n)
    treatment = np.asarray(data.treatment, dtype=np.int64)
    codes = list(data.treatment_levels)
    levels = [str(data.arm_label(code)) for code in range(len(codes))]
    weights = np.asarray(data.weights, dtype=float)
    in_sample = not bool(result.cross_fitted)
    fitted = IW_IN_SAMPLE if in_sample else None
    assignment = None if in_sample else np.asarray(result.nuisance.folds.assignment)
    low = float(result.targeting.bound)
    bound = (low, 1.0)
    has_z = data.confounder is not None
    z = np.asarray(data.confounder, dtype=np.int64) if has_z else np.zeros(n, dtype=np.int64)
    g = np.asarray(view.g, dtype=float)
    h = np.asarray(view.h, dtype=float)
    q = np.asarray(view.q, dtype=float)
    r = np.asarray(view.r, dtype=float)
    specs: list[Spec] = []
    notes: list[str] = []
    incremental = result.functional == "incremental"
    if incremental:
        treated, control = 1, 0
    else:
        treated, control = codes.index(result.treated), codes.index(result.control)

    def ratio(
        name: str, mechanism: Mechanism, level: str, rows: RatioRows, bound_: tuple[float, float]
    ) -> None:
        specs.append(
            functools.partial(
                ratio_member,
                name,
                mechanism,
                level,
                "estimated",
                rows.in_folds(assignment),
                bound=bound_,
                omission=fitted,
                floor=floor,
            )
        )

    if not incremental:
        for arm in (control, treated):
            label = str(levels[arm])
            specs.append(
                functools.partial(
                    member,
                    f"treatment[{label}]",
                    "propensity",
                    label,
                    "estimated",
                    (treatment == arm).astype(float),
                    g[:, arm],
                    weights,
                    None,
                    bound=bound,
                    clipped=g[:, arm] < low,
                    omission=fitted,
                    floor=floor,
                    fold=assignment,
                )
            )
        # H_Y divides by h(a') only on the cross-arm block, where a' = treated, a* = control.
        c = h[:, control] / g[:, control]
        ratio(
            f"mediated_treatment[{levels[treated]}]",
            "propensity",
            str(levels[treated]),
            _arm_rows(
                treatment == treated,
                h[:, treated],
                weights * c,
                _log_ratio(c, h[:, treated]),
                (h[:, treated] < low) | (g[:, control] < low) | (h[:, control] < low),
            ),
            bound,
        )
    else:
        # The offsets of ``g`` are shrunk into [1 - alpha, alpha] (R's tmle convention). The
        # outcome sets the interval of the outcome fits only, so "auto" keeps 0.0005 here.
        margin = mechanism_margin(getattr(result.estimator, "submodel_alpha", "auto"))
        g1 = g[:, 1]
        notes.append(IW_MEDIATION_TILT.format(low=margin.lower, high=margin.upper))
        for delta in _mediation_deltas(result):
            shift = delta * g1 + 1.0 - g1
            word = f"{delta:g}"
            ratio(
                f"treatment tilt[delta={word}]",
                "propensity",
                "tilt",
                RatioRows(
                    label=treatment.astype(np.int64),
                    probabilities=np.column_stack([1.0 - g1, g1]),
                    ratios=np.column_stack([1.0 / shift, delta / shift]),
                    weights=weights,
                    stratifier=shift,
                    unit=np.arange(n, dtype=np.int64),
                    cluster=None,
                    clipped=np.zeros(n, dtype=bool),
                ),
                (margin.lower, margin.upper),
            )
            tilted = np.column_stack([(1.0 - g1) / shift, delta * g1 / shift])
            for arm in (0, 1):
                ratio(
                    f"mediated_treatment[{levels[arm]}, delta={word}]",
                    "propensity",
                    str(levels[arm]),
                    _arm_rows(
                        treatment == arm,
                        h[:, arm],
                        weights * tilted[:, arm],
                        _log_ratio(tilted[:, arm], h[:, arm]),
                        h[:, arm] < low,
                    ),
                    bound,
                )
    if has_z:
        labels = tuple(getattr(data, "confounder_levels", ()) or (0, 1))
        for arm in (control, treated) if not incremental else (0, 1):
            rows = treatment == arm
            for level in (0, 1):
                r_level = r[:, arm] if level == 1 else 1.0 - r[:, arm]
                q_level = q[:, arm] if level == 1 else 1.0 - q[:, arm]
                ratio(
                    f"mediated_intermediate[{levels[arm]}, {labels[level]}]",
                    "intermediate",
                    f"{labels[level]}",
                    _level_rows(z, level, r[:, arm], q_level, r_level, weights, low).subset(rows),
                    bound,
                )
    if not incremental:
        # sum w (1{A = a*} - h(a*)) / g(a*) on groups of g(a*): the gap sum w (h - g) / g is
        # g's residual moment less this one, so the pair tests compatibility, each with a
        # redraw reference (the gap's own moments read only the fits' errors).
        ratio(
            f"compatibility[{levels[control]}]",
            "compatibility",
            str(levels[control]),
            _arm_rows(
                treatment == control,
                h[:, control],
                weights * h[:, control] / g[:, control],
                g[:, control],
                (g[:, control] < low) | (h[:, control] < low),
            ),
            bound,
        )
        notes.append(IW_COMPATIBILITY)
    notes.append(IW_MEDIATION_WEIGHTED)
    return assemble(
        result,
        specs,
        (),
        slopes=slopes,
        weights=weights,
        clustered=False,
        in_sample=in_sample,
        n_repeats=1,
        floor=floor,
        seed=seed,
        draws=draws,
        statistics=statistics,
        backend=getattr(result, "backend", None),
        notes=tuple(notes),
        balance_tables=False,
    )


def _level_rows(
    z: IntArray,
    level: int,
    r1: FloatArray,
    q_level: FloatArray,
    r_level: FloatArray,
    row_weights: FloatArray,
    low: float,
) -> RatioRows:
    """The ``r`` member at confounder ``level``: ratio ``1{Z = z}/r(z)``, weight ``q(z)``
    times the row weight, in groups of ``log(q(z)/r(z))``."""
    n = z.size
    with np.errstate(divide="ignore"):
        inverse = np.where(r_level > 0.0, 1.0 / np.where(r_level > 0.0, r_level, 1.0), np.inf)
    ratios = np.zeros((n, 2))
    ratios[:, level] = inverse
    return RatioRows(
        label=z.astype(np.int64),
        probabilities=np.column_stack([1.0 - r1, r1]),
        ratios=ratios,
        weights=np.asarray(row_weights, dtype=float) * q_level,
        stratifier=_log_ratio(q_level, r_level),
        unit=np.arange(n, dtype=np.int64),
        cluster=None,
        clipped=r_level < low,
    )


def _mediation_deltas(result: Any) -> tuple[float, ...]:
    """Each incremental intervention's odds multiplier of the second treatment level."""
    data = result.data
    out = []
    for item in result.interventions:
        factors = item.factors(data.treatment_levels, subject=repr(data.treatment_name))
        out.append(float(factors[1] / factors[0]))
    return tuple(out)
