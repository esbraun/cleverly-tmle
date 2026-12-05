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

from ._weight_calibration import (
    IW_FLOOR,
    IW_IN_SAMPLE,
    InverseWeightCalibration,
    Mechanism,
    Spec,
    assemble,
    member,
)

__all__ = [
    "ATMLE_CONTROLS_ONLY",
    "ATMLE_PAIR_UNITS",
    "atmle_weight_reading",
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
