"""The diagnostics of a mediation fit: support, solved scores and nuisance fits.

``MediationResult.diagnostics()`` reads these through :mod:`cleverly.assessment`.  Every number
is read from the fit's stored nuisances and tilts; nothing is refitted.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .._typing import FloatArray
from ..utils.bounds import OutcomeFloor
from ..utils.frames import frame_from_dict
from ..validation.score import floor_columns

if TYPE_CHECKING:
    from ._mediation_targeting import MediationFloors
    from .mediation import MediationResult

__all__ = [
    "MediationScoreReport",
    "MediationSupportReport",
    "mediation_nuisance_report",
    "mediation_score_report",
    "mediation_support_report",
]


@dataclass(frozen=True)
class MediationSupportReport:
    """The positivity floors of each block's clever covariates.

    Parameters
    ----------
    names : tuple of str
        The blocks, in report order.
    min_g : ndarray
        Each block's smallest fitted ``g`` at its treated or control level.
    min_h : ndarray
        Each block's smallest fitted ``P(A = a' | M, W)`` at its treated level.
    min_r : ndarray
        Each block's smallest fitted ``P(Z = z | a', M, W)`` over both levels; ones without
        a confounder.
    kish : ndarray
        The Kish effective size of the ``g`` and ``h`` part of each block's outcome clever
        covariate, ``1{A = a'} h(a* | M, W) / {h(a' | M, W) g(a* | W)}``; the ``q / r``
        factor of a confounder is left out.  For an incremental block, the ``g`` and ``h``
        part of its ``b`` tilt column: ``g_delta(A | W) / g(A | W)`` for a shifted block and
        ``g_delta(A | W) / h(A | M, W)`` for a natural-mediator block.  An
        incremental block reads both arms, so its ``min_g`` and ``min_h`` are over both.
    bound : float
        The lower bound the fit applied to ``g``, ``h`` and ``r``; an incremental fit does
        not truncate ``g``.
    backend : str or None
        The dataframe library :meth:`to_frame` returns by default.
    """

    names: tuple[str, ...]
    min_g: FloatArray = field(compare=False)
    min_h: FloatArray = field(compare=False)
    min_r: FloatArray = field(compare=False)
    kish: FloatArray = field(compare=False)
    bound: float
    backend: str | None = None

    @property
    def at_bound(self) -> int:
        """The number of blocks whose smallest ``g``, ``h`` or ``r`` reaches the bound."""
        floors = np.minimum(np.minimum(self.min_g, self.min_h), self.min_r)
        return int(np.sum(floors <= self.bound))

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per block: its floors and the Kish size of its clever covariate.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the fit's.

        Returns
        -------
        DataFrame
            Columns ``name``, ``min_g``, ``min_h``, ``min_r``, ``kish`` and ``bound``.
        """
        return frame_from_dict(
            {
                "name": list(self.names),
                "min_g": np.asarray(self.min_g, dtype=float),
                "min_h": np.asarray(self.min_h, dtype=float),
                "min_r": np.asarray(self.min_r, dtype=float),
                "kish": np.asarray(self.kish, dtype=float),
                "bound": np.full(len(self.names), self.bound),
            },
            backend=backend or self.backend,
        )

    def __repr__(self) -> str:
        return (
            f"MediationSupportReport(blocks={len(self.names)}, "
            f"min_kish={float(np.min(self.kish)):.3g}, at_bound={self.at_bound})"
        )


@dataclass(frozen=True)
class MediationScoreReport:
    """Each tilt's largest relative score against the fit's bar.

    The fit refuses a tilt whose relative score exceeds its ``tol``, so a stored fit passes
    and the report restates convergence.

    Parameters
    ----------
    names : tuple of str
        The tilts (``q``, ``b``, ``v[k]``) and the final ``q`` and ``b`` scores.
    scores : ndarray
        Each one's largest relative score.
    tolerance : float
        The bar.
    floors : tuple of OutcomeFloor or None
        Each tilt's outcome floor, and ``None`` for a final score and for the treatment
        model's tilt, which has none.
    backend : str or None
        The dataframe library :meth:`to_frame` returns by default.
    """

    names: tuple[str, ...]
    scores: FloatArray = field(compare=False)
    tolerance: float
    floors: tuple[OutcomeFloor | None, ...]
    backend: str | None = None

    @property
    def passed(self) -> bool:
        """Whether every score is within the bar."""
        return bool(np.all(self.scores <= self.tolerance))

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per tilt: its relative score, the bar and the verdict.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the fit's.

        Returns
        -------
        DataFrame
            Columns ``name``, ``relative_score``, ``tolerance``, ``passed``, and the four
            outcome-floor columns of a score report (``outcome_lower``, ``outcome_upper``,
            ``effective_events`` and ``share_floored``).
        """
        return frame_from_dict(
            {
                "name": list(self.names),
                "relative_score": np.asarray(self.scores, dtype=float),
                "tolerance": np.full(len(self.names), self.tolerance),
                "passed": np.asarray(self.scores) <= self.tolerance,
                **floor_columns(self.floors),
            },
            backend=backend or self.backend,
        )

    def __repr__(self) -> str:
        worst = float(np.max(self.scores)) if len(self.names) else float("nan")
        return (
            f"MediationScoreReport(tilts={len(self.names)}, worst={worst:.3g}, "
            f"passed={self.passed})"
        )


def _blocks(result: MediationResult) -> tuple[tuple[str, int, int], ...]:
    labels = list(result.data.treatment_levels)
    t, c = labels.index(result.treated), labels.index(result.control)
    names = list(result.estimates)[:3]
    return tuple(zip(names, (t, t, c), (t, c, c), strict=True))


def mediation_support_report(result: MediationResult) -> MediationSupportReport:
    """The positivity floors of a mediation fit's blocks.

    Parameters
    ----------
    result : MediationResult
        The fit.

    Returns
    -------
    MediationSupportReport
        One row per block.
    """
    if result.functional == "incremental":
        return _incremental_support_report(result)
    view = result.nuisance.oof
    treatment = np.asarray(result.data.treatment, dtype=int)
    bound = float(result.targeting.bound)
    names, min_g, min_h, min_r, kish = [], [], [], [], []
    for name, treated, control in _blocks(result):
        names.append(name)
        min_g.append(float(min(view.g[:, treated].min(), view.g[:, control].min())))
        min_h.append(float(view.h[:, treated].min()))
        r = view.r[:, treated]
        min_r.append(float(np.minimum(r, 1.0 - r).min()) if result.data.has_confounder else 1.0)
        column = (
            (treatment == treated)
            * view.h[:, control]
            / (np.maximum(view.h[:, treated], bound) * np.maximum(view.g[:, control], bound))
        )
        total = float(np.sum(column))
        kish.append(total**2 / float(np.sum(column**2)) if total > 0 else 0.0)
    return MediationSupportReport(
        names=tuple(names),
        min_g=np.array(min_g),
        min_h=np.array(min_h),
        min_r=np.array(min_r),
        kish=np.array(kish),
        bound=bound,
        backend=result.backend,
    )


def _kish(column: FloatArray) -> float:
    total = float(np.sum(column))
    return total**2 / float(np.sum(column**2)) if total > 0 else 0.0


def _incremental_support_report(result: MediationResult) -> MediationSupportReport:
    """The support rows of an incremental fit, one per block, at the initial nuisances."""
    from ._mediation_targeting import incremental_blocks

    view = result.nuisance.oof
    treatment = np.asarray(result.data.treatment, dtype=int)
    rows = np.arange(treatment.size)
    bound = float(result.targeting.bound)
    labels = list(result.data.treatment_levels)
    deltas = [
        float(factors[1] / factors[0])
        for factors in (item.factors(labels) for item in result.interventions)
    ]
    g1 = view.g[:, 1]
    h = np.maximum(view.h, bound)
    min_r = float(np.minimum(view.r, 1.0 - view.r).min()) if result.data.has_confounder else 1.0
    names = list(result.estimates)[: 1 + 2 * len(deltas)]
    kish = []
    for delta, which in incremental_blocks(deltas):
        gd1 = delta * g1 / (delta * g1 + 1.0 - g1)
        gd = np.column_stack([1.0 - gd1, gd1])[rows, treatment]
        column = gd / (view.g[rows, treatment] if which == 1 else h[rows, treatment])
        kish.append(_kish(column))
    count = len(names)
    return MediationSupportReport(
        names=tuple(names),
        min_g=np.full(count, float(view.g.min())),
        min_h=np.full(count, float(view.h.min())),
        min_r=np.full(count, min_r),
        kish=np.array(kish),
        bound=bound,
        backend=result.backend,
    )


def mediation_score_report(result: MediationResult, *, tolerance: float) -> MediationScoreReport:
    """The solved scores of a mediation fit.

    Parameters
    ----------
    result : MediationResult
        The fit.
    tolerance : float
        The bar each relative score is read against.

    Returns
    -------
    MediationScoreReport
        One row per tilt and per final score.
    """
    scores = result.scores
    return MediationScoreReport(
        names=tuple(scores),
        scores=np.array([float(value) for value in scores.values()]),
        tolerance=float(tolerance),
        floors=tuple(_tilt_floor(result.targeting.floors, name) for name in scores),
        backend=result.backend,
    )


def _tilt_floor(floors: MediationFloors, name: str) -> OutcomeFloor | None:
    """The outcome floor the tilt ``name`` started in."""
    stage, _, block = name.partition("[")
    if stage in ("q", "b"):
        return floors.q if stage == "q" else floors.b
    if stage == "u":
        return floors.v[0]
    return floors.v[int(block.rstrip("]"))] if stage == "v" else None


#: Why a mediation fit's nuisance report carries no inverse-weight reading of its own.
MEDIATION_WEIGHTS = (
    "this report leaves them to inverse_weight_calibration(result) and the calibration check "
    "of diagnostics.learners(), which test them with the fit's pseudo-regression slopes in one "
    "family"
)


def mediation_nuisance_report(result: MediationResult) -> Any:
    """The fits of ``g``, ``h``, ``q``, ``r`` and ``b`` on the observed data.

    Each model is read at the observed treatment (one-vs-rest per arm for ``g`` and ``h``)
    and, for ``b``, at the observed confounder: out of fold on a cross-fitted fit, in sample
    otherwise.

    Parameters
    ----------
    result : MediationResult
        The fit.

    Returns
    -------
    NuisanceDiagnostics
        One report per model and arm.
    """
    from ..validation.nuisance import (
        EvaluationBasis,
        NuisanceDiagnostics,
        _binary_report,
        _continuous_report,
    )

    data = result.data
    view = result.nuisance.oof
    folds = result.nuisance.folds.assignment
    weights = np.asarray(data.weights, dtype=float)
    treatment = np.asarray(data.treatment, dtype=int)
    rows = np.arange(data.n)
    labels = list(data.treatment_levels)
    arms = range(1, len(labels)) if len(labels) == 2 else range(len(labels))
    reports = []
    for model, probabilities in (("treatment", view.g), ("mediated_treatment", view.h)):
        for arm in arms:
            suffix = "" if len(labels) == 2 else f"[{labels[arm]}]"
            reports.append(
                _binary_report(
                    f"{model}{suffix}",
                    probabilities[:, arm],
                    (treatment == arm).astype(float),
                    weights,
                    (),
                    folds=folds,
                    cluster=None,
                )
            )
    level = np.zeros(data.n, dtype=int)
    if data.confounder is not None:
        z = np.asarray(data.confounder, dtype=float)
        level = z.astype(int)
        for model, probabilities in (("intermediate", view.q), ("mediated_intermediate", view.r)):
            reports.append(
                _binary_report(
                    model, probabilities[rows, treatment], z, weights, (), folds=folds, cluster=None
                )
            )
    predicted = view.b[rows, treatment, level]
    y = np.asarray(data.outcome, dtype=float)
    if data.family == "binomial":
        reports.append(
            _binary_report("outcome", predicted, y, weights, (), folds=folds, cluster=None)
        )
    else:
        bounds = result.outcome_bounds
        reports.append(
            _continuous_report(
                "outcome", predicted, (y - bounds[0]) / (bounds[1] - bounds[0]), weights, ()
            )
        )
    evaluation: EvaluationBasis = "out_of_fold" if result.cross_fitted else "in_sample"
    return NuisanceDiagnostics(
        models=tuple(replace(report, evaluation=evaluation) for report in reports),
        evaluation=evaluation,
        backend=result.backend,
        weight_calibration_omission=MEDIATION_WEIGHTS,
    )
