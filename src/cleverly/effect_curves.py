r"""Fitted conditional effect curves, their intervals, and the assessment of a fixed score.

A projection TMLE of a :class:`cleverly.ConditionalContrast` reports coefficients
:math:`\hat\beta` of a declared basis :math:`\varphi(V)`.  The curve
:math:`v \mapsto \varphi(v)^\top\hat\beta` is linear in :math:`\hat\beta`, so its influence
curve at a point is :math:`\varphi(v)^\top D_\beta`.  Its pointwise interval is the skew-widened
t of that curve on an unclustered continuous outcome and Wald otherwise, and a band over a
declared finite grid is the shipped multiplier band of those curves, symmetric, so it need not
contain a skew-widened pointwise interval (see
``docs/technical-reference/conditional-effects.md``).  :class:`EffectCurveResult` holds that
curve, predicts it at new rows, and saves and loads like every result.

:func:`score_assessment` answers a different question: how good is a score :math:`s(V)`
that was fitted on other rows?  Its risk difference against the constant ATE and its
calibration projection onto :math:`(1, s)` are fixed-dimension parameters with intervals, and
so is the paired risk difference of two such scores.  All are TMLE substitution estimates from
one pooled fluctuation of the cross-fitted outcome regression of an ATE fit.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, NamedTuple

import numpy as np
from scipy.special import expit
from scipy.stats import chi2
from scipy.stats import f as f_distribution

from ._assessment_cache import AssessmentCache
from ._inference_status import (
    CONSTANT_ARM_CELL_STATUS,
    CONSTANT_OUTCOME_REASON,
    FEW_CLUSTER_THRESHOLD,
    FEW_DECIDING_UNITS_STATUS,
    MINIMUM_T_REFERENCE_CLUSTERS,
    NO_T_REFERENCE_BANDS,
    REPLICATE_DF_FLOOR,
    SPARSE_ROWS_REASON,
    STATUS_RECORDS,
    InferenceStatus,
    precedent_status,
    status_record,
    supplies_inference,
)
from ._interval import IntervalCheckMixin
from ._pooled_targeting import PooledFit, arm_span_basis, solve_pooled, span_basis
from ._score_cells import (
    BIAS_SHARE,
    SilentCells,
    constant_gap,
    outcome_room,
    risk_move,
    silent_cells,
)
from ._support import (
    CLUSTER_SIZE,
    REPLICATE_BELOW_FLOOR_REASON,
    Support,
    combine_support,
    experimental_for,
    fit_imbalance,
    option_covered,
    truncation_reason,
    with_cluster_condition,
)
from ._typing import BoolArray, FloatArray, IntArray
from .bases import Modifiers
from .data.known_mechanism import divides_by_declaration
from .estimators._arm_leverage import label_sparse_rows
from .estimators.base import treatment_arms
from .estimators.targeting import (
    _STALL_FACTOR,
    _UNSOLVED,
    DEFAULT_MAX_OUTER,
    fitted_shift,
)
from .exceptions import CapabilityError, DataError, RefusalReason, refuse_inference
from .fluctuation._score import StopContext, rule_ratio_at
from .inference._joint_reference import JointPValue, joint_p_value
from .inference._projection_leverage import (
    Corrected,
    DecidingCombination,
    PointLeverage,
    ScorePiece,
    Unread,
    correct,
    empty_cells,
    pooled_covariance,
)
from .inference._silent_outcomes import (
    LABELLED_SHARE,
    WITHHELD_SHARE,
    OutcomeRows,
    one_value_parts,
    outcome_block,
)
from .inference.cluster import (
    carrying_rows,
    cluster_inference_status,
    cluster_reference_df,
    effective_clusters,
    fewest_clusters,
    rounded_clusters,
)
from .inference.delta import reference_quantile
from .inference.influence import (
    ClusterReference,
    ParameterEstimate,
    deciding_reference,
    family_of,
    make_estimate,
    restamp_cluster_reference,
)
from .inference.multiplier import (
    MultiplierKind,
    _t_quantile,
    check_band_draws,
    covariance_units,
    multiplier_critical_value,
    replicate_critical_value,
)
from .inference.replicate import linearized_variance, replicate_estimates
from .inference.results import estimate_covariance
from .utils.frames import as_frame, backend_of, frame_from_dict, is_dataframe

if TYPE_CHECKING:
    from ._curve_assessment import CurveDiagnostics

__all__ = [
    "SCORE_ASSESSMENT_MEASURED",
    "SCORE_CLUSTER_COUNT",
    "SCORE_CLUSTER_LIMIT",
    "SCORE_COMPOSITIONS_MEASURED",
    "SCORE_MEASURED_FOLDS",
    "SCORE_PAIRED_MEASURED",
    "CurveBand",
    "EffectCurveResult",
    "HeterogeneityTest",
    "ProjectionCurve",
    "ProjectionDraw",
    "ScoreAssessment",
    "heterogeneity_test",
    "score_assessment",
    "score_assessment_codes",
    "score_assessment_support",
]

#: The prefix of the prediction column :meth:`EffectCurveResult.to_frame` writes.  The
#: assessment of an external score reads it as the mark of a score fitted on these rows.
PREDICTION_PREFIX = "effect_curve:"


@dataclass(frozen=True)
class HeterogeneityTest:
    r"""The joint Wald test that every non-constant coefficient of the projection is zero.

    It tests "no heterogeneity that the declared basis can express", not "no
    heterogeneity": a contrast that varies orthogonally to the basis leaves every
    coefficient but the intercept at zero.

    With one tested term the p-value is that coefficient's own.  With :math:`q \ge 2` the
    statistic :math:`T` is read against its own law under the fit's working variances, which
    counts how few rows or clusters the estimated covariance rests on.  On independent rows where
    no row holds much of that variance, the law is the chi-square on :math:`q` degrees of freedom.
    Elsewhere the p-value is a mean over simulated covariances with a fixed seed, and never less
    than the chi-square's.  A very small one is reported as an upper bound.

    On a clustered fit with fewer than
    :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` clusters the p-value is also at
    least that of the Hotelling law on :math:`\nu = J - 2` degrees of freedom:
    :math:`T(\nu - q + 1)/(\nu q)` against :math:`F(q, \nu - q + 1)`.  A basis with more tested
    terms than :math:`\nu` has no reference there and is refused.

    Parameters
    ----------
    statistic : float
        The Wald statistic.
    df : int
        The number of non-constant terms.
    p_value : float
        The upper-tail probability of the reference, or an upper bound of it
        (:attr:`p_value_is_bound`).
    terms : tuple of str
        The tested terms.
    scale : {"difference", "log_ratio"}
        The scale of the projected contrast.
    reference_df : float or None
        The degrees of freedom :math:`\nu = J - 2` that the fit's count of clusters gives, or a
        replicate design's.  ``None`` when neither applies.
    residual_margin : float
        Under a declared stopping rule, the remaining score of the tested coefficients in the
        statistic's units, :math:`m = (s^\top \Sigma^{-1} s)^{1/2}` for their scores
        :math:`s`; ``0.0`` otherwise.  The p-value then reads
        :math:`\max(0, \sqrt{T} - m)^2` in place of :math:`T`.
    reference : {"coefficient", "chi-square", "Hotelling F", "simulated covariance"}
        The law that gave the p-value: the coefficient's own at one term, and otherwise the one
        with the largest p-value of those that apply.
    deciding_units : float or None
        The effective number of rows, or clusters, that decide the tested term that rests on the
        fewest.  ``None`` when the fit holds no record of them.
    p_value_is_bound : bool
        Whether :attr:`p_value` is an upper bound, because the simulation cannot resolve a
        p-value this small.
    """

    statistic: float
    df: int
    p_value: float
    terms: tuple[str, ...]
    scale: str
    reference_df: float | None = None
    residual_margin: float = 0.0
    reference: str = "chi-square"
    deciding_units: float | None = None
    p_value_is_bound: bool = False

    def __str__(self) -> str:
        if self.reference == "coefficient":
            reference = ", the coefficient's own reference"
        elif self.reference == "Hotelling F":
            assert self.reference_df is not None
            reference = (
                f", Hotelling F reference on {self.df} and {self.reference_df - self.df + 1:g} df"
            )
        elif self.reference == "simulated covariance":
            reference = ", reference simulated from the units that decide the covariance"
        else:
            reference = f", chi-square reference on {self.df} df"
        units = (
            ""
            if self.reference != "simulated covariance" or self.deciding_units is None
            else f", about {self.deciding_units:.0f} of them for the thinnest term"
        )
        margin = (
            ""
            if self.residual_margin == 0.0
            else f", read at the stopping rule's residual {self.residual_margin:.3g}"
        )
        return (
            f"Wald statistic = {self.statistic:.3f}, "
            f"p {'<' if self.p_value_is_bound else '='} {self.p_value:.4g} "
            f"(terms {', '.join(self.terms)}{reference}{units}{margin})"
        )


def heterogeneity_test(
    estimates: dict[str, ParameterEstimate],
    names: tuple[str, ...],
    terms: tuple[str, ...],
    intercepts: tuple[int, ...],
    *,
    scale: str,
    cluster: IntArray | None = None,
    covariance: FloatArray | None = None,
) -> HeterogeneityTest:
    """The Wald test of the non-constant coefficients, from their joint covariance.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        The fit's estimates.
    names : tuple of str
        The reported name of each coefficient, in basis order.
    terms : tuple of str
        The basis terms, in the same order.
    intercepts : tuple of int
        The positions of the intercept, which the test leaves out.
    scale : str
        The scale of the projected contrast.
    cluster : ndarray or None
        Cluster codes, for the cluster-level covariance.
    covariance : ndarray or None
        The joint covariance of the tested (non-constant) coefficients, in basis order.
        ``None`` reads :func:`estimate_covariance` of their influence curves; a repeated fit
        passes the matrix rule over its draws.

    Returns
    -------
    HeterogeneityTest
        The statistic, its degrees of freedom and its p-value.

    Raises
    ------
    CapabilityError
        If the basis has no intercept column, or no non-constant term, if a tested coefficient
        has no inference, or if a clustered fit has more tested terms than the degrees of freedom
        of its Hotelling reference.
    DataError
        If the joint covariance of the tested coefficients is singular or not finite, as when
        the outcome is constant within each arm.
    """
    if not intercepts:
        raise CapabilityError(
            "the basis has no intercept column, so its coefficients being zero says the "
            "contrast is zero, not that it is constant; a test of heterogeneity needs the "
            "constant function to be one term of the basis, so that the other terms carry "
            "only the variation",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=(
                "Declare the basis with its intercept (the default), for example Linear(...) "
                "or Indicators(...) without intercept=False."
            ),
        )
    keep = [j for j in range(len(terms)) if j not in intercepts]
    if not keep:
        raise CapabilityError(
            "the basis has no non-constant term, so there is no heterogeneity to test",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative="Declare a basis with at least one term that varies with the modifiers.",
        )
    selected = tuple(names[j] for j in keep)
    df = len(keep)
    thin = [n for n in selected if estimates[n].inference == FEW_DECIDING_UNITS_STATUS]
    for name in selected:
        operation = "heterogeneity_test()"
        if thin and estimates[name].inference == FEW_DECIDING_UNITS_STATUS:
            operation += f", which reads the withheld {', '.join(thin)},"
        refuse_inference(estimates[name].inference, operation=operation)
    replicate = any(estimates[name].replicate is not None for name in selected)
    recorded = all(estimates[name].deciding for name in selected)
    # The df of the design: max(Kdf - 2, 1) below the few-cluster threshold, or a replicate
    # design's.  A coefficient that few units decide has a smaller reference_df of its own, which
    # the joint law reads through the units' variances and not as a df.
    stamped = [
        estimates[name].design_df if recorded else estimates[name].reference_df for name in selected
    ]
    reference_df = min((d for d in stamped if d is not None), default=None)
    if (cluster is not None or replicate) and reference_df is not None and df > reference_df:
        source = (
            f"a replicate design with {reference_df:g} degrees of freedom"
            if replicate
            else f"{reference_df + 2:.1f} effective clusters"
        )
        raise CapabilityError(
            f"the test reads the joint covariance of {df} coefficients from {source}; the "
            f"Hotelling reference on {reference_df:g} degrees of freedom needs at most "
            f"{reference_df:g} tested terms, and with more there is no reference law",
            reason=RefusalReason.INFERENCE_GAP,
            alternative=(
                "Declare a basis with at most as many non-constant terms as the design's "
                "degrees of freedom (K - 2 for K effective clusters), or read each coefficient's "
                "own "
                "interval."
            ),
        )
    if covariance is None:
        covariance = estimate_covariance(estimates, list(selected), cluster=cluster)
    covariance = np.atleast_2d(np.asarray(covariance, dtype=float))
    rank = int(np.linalg.matrix_rank(covariance)) if np.all(np.isfinite(covariance)) else -1
    if rank < df:
        raise DataError(
            f"the joint covariance of the {df} tested coefficients "
            + (
                "is not finite"
                if rank < 0
                else f"has rank {rank}, so the Wald statistic is undefined; their influence "
                "curves do not vary independently, as when the outcome is constant within "
                "each arm"
            ),
            alternative=(
                "Read each coefficient's own estimate, or check the outcome column: a test of "
                "heterogeneity needs outcomes that vary within the arms."
            ),
        )
    beta = np.array([estimates[name].psi for name in selected])
    statistic = float(beta @ np.linalg.solve(covariance, beta))
    # Under a declared stopping rule the coefficients' error is (P_n - P_0) D - s, with s the
    # scores the walk left.  In the norm the statistic reads, the triangle inequality gives
    # sqrt(T at the truth) <= sqrt(T of the noise) + m, so the test reads sqrt(T) - m.
    margin = 0.0
    if any(estimates[name].rule_widened for name in selected):
        scores = np.array([estimates[name].score for name in selected])
        margin = float(np.sqrt(max(0.0, float(scores @ np.linalg.solve(covariance, scores)))))
    # ``np.clip`` keeps a ``nan`` statistic ``nan``, where the builtin ``max`` would not.
    read = (
        statistic if margin == 0.0 else float(np.clip(np.sqrt(statistic) - margin, 0.0, None)) ** 2
    )
    is_bound = False
    units = None
    if recorded:
        units = 1.0 + min(
            part.deciding_df for name in selected for part in estimates[name].deciding
        )
    if df == 1 and (recorded or not replicate):
        reference, p_value = "coefficient", estimates[selected[0]].pvalue
    else:
        reference, p_value = "chi-square", float(chi2.sf(read, df))
        if recorded:
            joint = _joint_law(read, [estimates[name] for name in selected])
            if joint.value > p_value:
                reference, (p_value, is_bound) = "simulated covariance", joint
        if reference_df is not None:
            # Hotelling: T (nu - q + 1) / (nu q) ~ F(q, nu - q + 1), with nu = J - 2.
            denominator = reference_df - df + 1
            hotelling = float(
                f_distribution.sf(read * denominator / (reference_df * df), df, denominator)
            )
            if hotelling >= p_value:
                reference, p_value, is_bound = "Hotelling F", hotelling, False
    return HeterogeneityTest(
        statistic=statistic,
        df=df,
        p_value=p_value,
        terms=tuple(terms[j] for j in keep),
        scale=scale,
        reference_df=reference_df,
        residual_margin=margin,
        reference=reference,
        deciding_units=units,
        p_value_is_bound=is_bound,
    )


def _joint_law(statistic: float, tested: Sequence[ParameterEstimate]) -> JointPValue:
    """The largest p-value of the statistic's own law over the fit's splits."""
    out = []
    for split in range(len(tested[0].deciding)):
        parts = [estimate.deciding[split] for estimate in tested]
        design = parts[0].design
        if any(part.design is not design for part in parts):
            raise ValueError("the tested coefficients of one split must share one design record")
        try:
            out.append(
                joint_p_value(statistic, design, np.stack([part.coefficients for part in parts]))
            )
        except np.linalg.LinAlgError:
            raise DataError(
                "the working variance of the tested coefficients is singular, so their joint "
                "statistic has no reference law; their influence curves do not vary "
                "independently, as when the outcome is constant within each arm",
                alternative=(
                    "Read each coefficient's own estimate, or drop a basis term that repeats "
                    "another on the rows that are scored."
                ),
            ) from None
    return max(out)


@dataclass(frozen=True)
class CurveBand:
    """A simultaneous band of the projection curve over a declared finite grid.

    Parameters
    ----------
    grid : dict of str to ndarray
        The modifier values of each grid point.
    estimate : ndarray
        The curve at each point.
    lower : ndarray
        The lower end of the band.
    upper : ndarray
        The upper end of the band.
    critical_value : float
        The multiplier quantile of the max-t statistic.
    alpha : float
        The joint level is ``1 - alpha``.
    n_replicates : int
        Multiplier draws.
    kind : str
        The multiplier distribution.
    support : Support or None, default None
        The band's own support (:func:`cleverly._support.band_support`): ``supported`` only
        where the coefficients' row licenses the simultaneous band for this multiplier, the
        identity scale, the normal reference and at least the row's draws.  ``None`` for a band
        built outside a fit, by :meth:`ProjectionCurve.band`.
    """

    grid: dict[str, np.ndarray]
    estimate: FloatArray
    lower: FloatArray
    upper: FloatArray
    critical_value: float
    alpha: float
    n_replicates: int
    kind: str
    support: Support | None = None


@dataclass(frozen=True)
class ProjectionDraw:
    """One cross-fitting draw's projection coefficients, their covariance and their curves.

    Parameters
    ----------
    beta : ndarray
        ``(p,)`` the draw's coefficients.
    covariance : ndarray
        ``(p, p)`` the draw's joint covariance of the coefficients.
    influence : ndarray
        ``(n, p)`` the draw's influence curves of the coefficients.
    centring : ndarray or None, default=None
        As :attr:`ProjectionCurve.centring`, for the draw.
    """

    beta: FloatArray
    covariance: FloatArray
    influence: FloatArray
    centring: FloatArray | None = None


class PointReferences(NamedTuple):
    """What decides a projection curve at each of its points (:meth:`ProjectionCurve.references`).

    ``df`` is the degrees of freedom of the units that decide the point, or ``inf`` where at least
    40 do; ``withheld`` marks a point with fewer than 3 or that the data cannot estimate; and
    ``sparse`` marks one whose count of rows is under the support floor.  ``silent`` is the share
    of its variance that rows of one outcome value may leave out, whose larger values are among
    the withheld points.
    """

    df: FloatArray
    withheld: BoolArray
    sparse: BoolArray
    silent: FloatArray


@dataclass(frozen=True)
class ProjectionCurve:
    r"""The fitted projection :math:`v \mapsto \varphi(v)^\top\hat\beta` and its curves.

    Parameters
    ----------
    basis : Basis
        The resolved basis.
    modifiers : Modifiers
        The modifier schema the basis reads.
    scale : {"difference", "log_ratio"}
        The scale of the projected contrast.
    terms : tuple of str
        The basis terms.
    beta : ndarray
        ``(p,)`` coefficients on the outcome's own scale.
    covariance : ndarray
        ``(p, p)`` joint covariance of the coefficients.
    influence : ndarray
        ``(n, p)`` influence curves of the coefficients, which a band reads.
    cluster : ndarray or None
        Cluster codes of the fit, or ``None``.
    replicate : bool
        Whether :attr:`covariance` is a replicate-weight covariance (X2). A band then draws a
        Gaussian process with that covariance over the grid, not the cluster multiplier, and
        puts its critical value on :attr:`reference_df`, the design df, or on the smallest
        degrees of freedom of a grid point where that is less.
    reference_df : float or None
        Degrees of freedom of the t reference that every point reads: the fit's count of
        clusters, or a replicate design's. ``None`` when neither applies. A point that few rows
        or clusters decide reads its own smaller one (:meth:`references`).
    rule_widened : bool
        Whether the coefficients come from a fit under a declared stopping rule, so each
        interval and band adds :meth:`residual_margin` to its half-width.
    outcome_family : {"binomial", "gaussian"} or None, default=None
        The outcome family the coefficients record. On an unclustered difference-scale curve
        of a ``"gaussian"`` outcome with the normal reference, :meth:`interval` is the
        skew-widened t of the curve's influence curve at each row.
    covariance_rule : {"centered", "second_moment"}, default="centered"
        The coefficients' covariance rule, which centres the influence curve the skew-widened
        interval reads.
    draws : tuple of ProjectionDraw
        Each cross-fitting draw of a fit with ``repeats`` above 1, or ``()``.  With two or
        more draws the curve at a point is the median rule over the draws' values
        :math:`\varphi(v)^\top\beta_r` with variances
        :math:`\varphi(v)^\top\Sigma_r\varphi(v)`, and the band takes the median of the
        draws' critical values (P1 plan 2.3).  ``beta``, ``covariance`` and ``influence``
        then hold the reported median coefficients, their matrix-rule covariance and the
        central draw's curves.
    inference : str
        The inference status of the coefficients: a status that withholds inference in the
        reported coefficients or in any draw.  :meth:`std_error` and :meth:`band` refuse
        under a status that supplies no inference, and the curve's points stay available.
    centring : ndarray or None, default=None
        ``(n,)`` the centring mass of a clustered fit's coefficients, which all share it: the
        weights, on the stratum's rows for a stratum's curve. A band draws its cluster terms at
        this mass, as :attr:`covariance` does. ``None`` reads one per row.
    scores : ndarray or None, default=None
        ``(p,)`` the coefficients' scores that a declared stopping rule left. ``None`` reads the
        means of :attr:`influence`, which the leverage correction of the curves moves.
    deciding : tuple of tuple of DecidingCombination, default ()
        For each cross-fitting draw, what decides each coefficient. ``()`` for a fit without the
        leverage correction.
    supports : tuple of Support, default ()
        The support of the coefficients that enough rows decide, or of all when there is none.
        A point that enough rows decide carries it whatever the other coefficients rest on.
    """

    basis: Any
    modifiers: Modifiers
    scale: str
    terms: tuple[str, ...]
    beta: FloatArray
    covariance: FloatArray
    influence: FloatArray
    cluster: IntArray | None = None
    replicate: bool = False
    reference_df: float | None = None
    rule_widened: bool = False
    outcome_family: str | None = None
    covariance_rule: str = "centered"
    draws: tuple[ProjectionDraw, ...] = ()
    inference: str = "influence_curve"
    centring: FloatArray | None = None
    scores: FloatArray | None = None
    deciding: tuple[tuple[DecidingCombination, ...], ...] = ()
    supports: tuple[Support, ...] = ()

    def references(self, frame: Any) -> PointReferences:
        """What decides the curve at each row of ``frame``.

        A point is a linear combination of the coefficients, so it has its own count of deciding
        rows or clusters: more than its thinnest coefficient has, or fewer than any of them.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        PointReferences
            The degrees of freedom, the withheld points and the points that few rows decide.
        """
        return self._references(self.design(frame))

    def _references(self, phi: FloatArray) -> PointReferences:
        points = phi.shape[0]
        own = np.full(points, math.inf)
        sparse = np.zeros(points, dtype=bool)
        silent = np.zeros(points)
        # Repeated points, such as the cells of a categorical modifier, are read once.
        unique, back = np.unique(phi, axis=0, return_inverse=True)
        for split in self.deciding if points else ():
            design = split[0].design
            combined = unique @ np.stack([part.coefficients for part in split])
            share = design.silent_shares(combined)
            df = np.where(design.withheld(combined, share), 0.0, design.deciding_dfs(combined))
            # A repeated fit reads the draw in which the fewest units decide the point.
            own = np.minimum(own, df[back.reshape(-1)])
            sparse |= design.sparse(combined)[back.reshape(-1)]
            silent = np.maximum(silent, share[back.reshape(-1)])
        withheld = own + 1.0 < MINIMUM_T_REFERENCE_CLUSTERS
        thin = np.array([0 <= rounded_clusters(d + 1.0) < FEW_CLUSTER_THRESHOLD for d in own])
        return PointReferences(np.where(thin, own, math.inf), withheld, sparse, silent)

    def point_supports(self, frame: Any) -> tuple[Support, ...]:
        """The support of the curve at each row of ``frame``.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        tuple of Support
            One record per row, from the kind of reference the row reads, its count of
            deciding rows and the share of its variance in rows of one outcome value.
        """
        if not self.supports:
            return ()
        read = self.references(frame)
        t = self.reference_df is not None
        plain = combine_support(self.supports)
        thin = plain if t else combine_support(self.supports, kind="wald_t", interval="wald")
        reason = STATUS_RECORDS[FEW_DECIDING_UNITS_STATUS].reason
        withheld = experimental_for(plain, reason)

        def shown(df: float, few: bool, silent: bool) -> Support:
            own = thin if few or math.isfinite(df) else plain
            reasons = [SPARSE_ROWS_REASON] * few + [CONSTANT_OUTCOME_REASON] * silent
            return experimental_for(own, " ".join(reasons)) if reasons else own

        return tuple(
            withheld if gone else shown(df, bool(few), bool(share > LABELLED_SHARE))
            for df, gone, few, share in zip(*read, strict=True)
        )

    def band_refusal(self, grid: Any) -> str | None:
        """Why there is no band over ``grid``, or ``None`` when there is one.

        Parameters
        ----------
        grid : dataframe or mapping
            The grid points, one row each, holding the modifier columns.

        Returns
        -------
        str or None
            The reason, which names the points that too few rows or clusters decide.
        """
        read = self.references(grid)
        # The band of a replicate fit has a t reference, which covers a thin point too.
        thin = np.flatnonzero(read.withheld | (np.isfinite(read.df) & (not self.replicate)))
        if not thin.size:
            return None
        silent = thin[read.silent[thin] > WITHHELD_SHARE]
        if silent.size:
            at = ", ".join(str(int(i)) for i in silent[:5]) + (", ..." if silent.size > 5 else "")
            text = (
                "Rows that all have one outcome value, as with no event, decide the curve at grid "
                f"point {at} (counted from 0), so its variance cannot be read there."
            )
            others = np.setdiff1d(thin, silent)
            if others.size:
                at = ", ".join(map(str, others[:5].tolist())) + ", ..." * (others.size > 5)
                text += (
                    f" Few rows or clusters decide it at grid point {at}, which rules out a band."
                )
            if thin.size == read.df.size:
                return f"{text} No other grid point is left for a band."
            return f"{text} Leave such points out of the grid to get a band over the others."
        shown = ", ".join(str(int(i)) for i in thin[:5]) + (", ..." if thin.size > 5 else "")
        dense = thin.size < read.df.size
        if self.replicate:
            return (
                f"Fewer than {MINIMUM_T_REFERENCE_CLUSTERS:g} sampling units decide the curve at "
                + (
                    f"grid point {shown} (counted from 0). Leave such points out of the grid to "
                    "get a band over the others."
                    if dense
                    else "every grid point."
                )
            )
        return (
            f"{NO_T_REFERENCE_BANDS} Fewer than {FEW_CLUSTER_THRESHOLD} rows or clusters decide "
            + (
                f"the curve at grid point {shown} (counted from 0). Leave such points out of the "
                "grid to get a band over the others."
                if dense
                else "the curve at every grid point. Read the pointwise intervals."
            )
        )

    def skew_widened(self) -> bool:
        """Whether :meth:`interval` is the skew-widened t at each row."""
        return (
            self.outcome_family == "gaussian"
            and self.cluster is None
            and self.reference_df is None
            and self.scale == "difference"
        )

    def interval(self, frame: Any, *, alpha: float = 0.05) -> tuple[FloatArray, FloatArray]:
        """The pointwise interval of the curve at the rows of ``frame``.

        On a curve that :meth:`skew_widened` names, each row's interval is
        :func:`~cleverly.inference.skew_widened_ci` at ``max(satterthwaite_df, 5)`` and the
        acceleration of the row's influence curve :math:`\\varphi(v)^\\top \\mathrm{IC}`,
        over its non-zero terms, as a coefficient's own interval reads them. Otherwise it is
        the Wald interval at the reference the coefficients read. A row that few rows or clusters
        decide reads the smaller of those degrees of freedom and its own (:meth:`references`),
        and has no interval (``nan``) when fewer than 3 decide it. Each half-width adds
        :meth:`residual_margin`.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.
        alpha : float, default=0.05
            The interval holds at ``1 - alpha``.

        Returns
        -------
        tuple of ndarray
            The lower and upper limits, one per row.
        """
        from .inference.delta import skew_widened_ci
        from .inference.influence import curve_acceleration, satterthwaite_df

        estimate = self.predict(frame)
        se = self.std_error(frame)
        margin = self.residual_margin(frame)
        read = self.references(frame)
        # A withheld point has no degrees of freedom to read. Its standard error is ``nan``, so
        # both of its limits are.
        own = np.where(read.withheld, math.inf, read.df)
        if not self.skew_widened():
            design = math.inf if self.reference_df is None else self.reference_df
            dfs, back = np.unique(np.minimum(own, design), return_inverse=True)
            quantiles = np.array(
                [reference_quantile(alpha, float(d) if math.isfinite(d) else None) for d in dfs]
            )
            half = quantiles[back.reshape(-1)] * se + margin if dfs.size else se
            return estimate - half, estimate + half
        centered = self.covariance_rule == "centered"
        curves = self.influence @ self.design(frame).T
        lower = np.full(estimate.shape, np.nan)
        upper = np.full(estimate.shape, np.nan)
        for i in range(estimate.shape[0]):
            curve = np.asarray(curves[:, i], dtype=float)
            rows = carrying_rows(curve)
            if not rows.any() or not math.isfinite(se[i]):
                continue
            df = max(satterthwaite_df(curve, rows=rows, centered=centered), 5.0)
            df = min(df, float(own[i]))
            acceleration = curve_acceleration(curve, rows=rows, centered=centered)
            lower[i], upper[i] = skew_widened_ci(
                float(estimate[i]),
                float(se[i]),
                alpha,
                df=df,
                acceleration=acceleration,
                margin=float(margin[i]),
            )
        return lower, upper

    @property
    def repeated(self) -> bool:
        """Whether the curve combines two or more cross-fitting draws."""
        return len(self.draws) > 1

    def _median_rule(self, phi: FloatArray) -> tuple[FloatArray, FloatArray]:
        """The median point and the median-rule variance at each row of ``phi``."""
        values = np.column_stack([phi @ draw.beta for draw in self.draws])
        variances = np.column_stack(
            [np.einsum("ip,pq,iq->i", phi, draw.covariance, phi) for draw in self.draws]
        )
        point = np.median(values, axis=1)
        variance = np.median(variances + (values - point[:, None]) ** 2, axis=1)
        return point, variance

    def at_design(self, phi: FloatArray) -> FloatArray:
        """The curve at the rows of an evaluated basis design.

        Parameters
        ----------
        phi : ndarray
            ``(m, p)`` basis design.

        Returns
        -------
        ndarray
            One value per row.
        """
        design = np.asarray(phi, dtype=float)
        if self.repeated:
            return self._median_rule(design)[0]
        return np.asarray(design @ self.beta, dtype=float)

    def residual_margin(self, frame: Any) -> FloatArray:
        r"""What a declared stopping rule adds to the half-width at each row of ``frame``.

        The curve at :math:`v` is the linear functional :math:`\varphi(v)^\top\hat\beta`,
        so the score it leaves is :math:`\varphi(v)^\top s`, with :math:`s` the
        coefficients' scores (:attr:`scores`), and the margin is its absolute value.  Zero when
        :attr:`rule_widened` is false.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        ndarray
            ``(m,)`` margins.
        """
        phi = self.design(frame)
        if not self.rule_widened:
            return np.zeros(phi.shape[0])
        scores = np.mean(self.influence, axis=0) if self.scores is None else self.scores
        return np.asarray(np.abs(phi @ scores), dtype=float)

    def design(self, frame: Any) -> FloatArray:
        """The basis at the rows of ``frame``, checked against the modifier schema.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        ndarray
            ``(m, p)`` design.
        """
        return np.asarray(self.basis.evaluate(frame, self.modifiers), dtype=float)

    def predict(self, frame: Any) -> FloatArray:
        """The curve at the rows of ``frame``.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        ndarray
            One prediction per row.
        """
        return self.at_design(self.design(frame))

    def std_error(self, frame: Any) -> FloatArray:
        """The pointwise standard error of the curve at the rows of ``frame``.

        Parameters
        ----------
        frame : dataframe or mapping
            Rows holding the modifier columns.

        Returns
        -------
        ndarray
            One standard error per row, ``nan`` where too few rows or clusters decide the point.

        Raises
        ------
        CapabilityError
            If :attr:`inference` supplies no inference.
        """
        refuse_inference(self.inference, operation="the curve's standard error")
        phi = self.design(frame)
        variance = (
            self._median_rule(phi)[1]
            if self.repeated
            else np.einsum("ip,pq,iq->i", phi, self.covariance, phi)
        )
        return np.where(self._references(phi).withheld, np.nan, np.sqrt(variance))

    def band(
        self,
        grid: Any,
        *,
        alpha: float = 0.05,
        n_replicates: int = 1000,
        kind: MultiplierKind = "rademacher",
        random_state: int | None = None,
    ) -> CurveBand:
        """A simultaneous band over the declared grid ``grid``.

        Parameters
        ----------
        grid : dataframe or mapping
            The grid points, one row each, holding the modifier columns.
        alpha : float
            The band holds jointly at ``1 - alpha``.
        n_replicates : int
            Multiplier draws.
        kind : {"rademacher", "mammen", "normal"}
            The multiplier distribution.
        random_state : int or None
            Seed for the draws.

        Returns
        -------
        CurveBand
            The curve and its band at each grid point.

        Raises
        ------
        CapabilityError
            If :attr:`inference` supplies no inference, or few rows or clusters decide a grid
            point (:meth:`band_refusal`).
        ValueError
            As :func:`~cleverly.inference.multiplier.check_band_draws` refuses ``alpha`` and
            ``n_replicates``.
        """
        check_band_draws(n_replicates, alpha)
        refuse_inference(self.inference, operation="the curve's band")
        refusal = self.band_refusal(grid)
        if refusal is not None:
            raise CapabilityError(
                refusal,
                reason=RefusalReason.INFERENCE_GAP,
                alternative="Read the pointwise intervals with predict(..., interval=True).",
            )
        phi = self.design(grid)
        estimate = self.at_design(phi)
        se = self.std_error(grid)
        if np.any(se <= 0):
            raise DataError("a grid point has a zero standard error; drop it from the grid")

        def critical_value(
            influence: FloatArray,
            covariance: FloatArray,
            se_at: FloatArray,
            centring: FloatArray | None,
        ) -> float:
            curves = influence @ phi.T
            if self.replicate:
                # The grid's covariance is phi C phi', C the replicate (or refitted)
                # covariance of the coefficients; its draws are Gaussian (X2, plan 3.5).
                return replicate_critical_value(
                    covariance_units(phi @ covariance @ phi.T),
                    se_at,
                    alpha=alpha,
                    n_replicates=n_replicates,
                    random_state=random_state,
                )
            return float(
                multiplier_critical_value(
                    curves,
                    se_at,
                    n=int(curves.shape[0]),
                    cluster=self.cluster,
                    alpha=alpha,
                    n_replicates=n_replicates,
                    kind=kind,
                    random_state=random_state,
                    centring=centring,
                )
            )

        if self.repeated:
            # Each draw's critical value from its own curves and standard errors, with the
            # one seed, and their median around the median-rule curve (``median_bands``).
            critical = float(
                np.median(
                    [
                        critical_value(
                            draw.influence,
                            draw.covariance,
                            np.sqrt(np.einsum("ip,pq,iq->i", phi, draw.covariance, phi)),
                            draw.centring,
                        )
                        for draw in self.draws
                    ]
                )
            )
        else:
            critical = critical_value(self.influence, self.covariance, se, self.centring)
        if self.replicate and self.reference_df is not None:
            own = float(np.min(self.references(grid).df, initial=math.inf))
            critical = _t_quantile(critical, min(own, float(self.reference_df)))
        values = self.modifiers.values(grid, self.basis.columns)
        half = critical * se + self.residual_margin(grid)
        return CurveBand(
            grid={name: np.asarray(value) for name, value in values.items()},
            estimate=estimate,
            lower=estimate - half,
            upper=estimate + half,
            critical_value=float(critical),
            alpha=alpha,
            n_replicates=n_replicates,
            kind="normal" if self.replicate else str(kind),
        )


@dataclass(frozen=True)
class EffectCurveResult(IntervalCheckMixin):
    """A fitted conditional effect curve: its model, its predictions and how it was fitted.

    Two fits produce it.  A projection fit (``method="tmle"``) produces it through
    :meth:`cleverly.estimators.TMLEResult.effect_curve`: the curve is the projection of the
    conditional contrast onto the declared basis, with pointwise intervals and a band.  The
    EP learner (``method="ep"``) returns it directly: the curve has no interval, and with
    ``model=None`` it estimates the conditional contrast itself, approximated within the
    final learner's class.  It is not a :class:`cleverly.CausalResult`: it has no scalar
    estimate, and the coefficients with their intervals stay on the
    :class:`~cleverly.estimators.TMLEResult` of a projection fit.

    Parameters
    ----------
    estimand_name : str
        ``"cate"`` or ``"log_crr"``.
    modifiers : Modifiers
        The modifier schema.
    model : ProjectionCurve or EPCurve
        The fitted curve, which predicts at new rows.
    scale : {"difference", "log_ratio"}
        The scale of the contrast.
    in_sample : ndarray
        The curve at the rows of the fit.
    target_sentence : str
        What the curve estimates, in one sentence.
    inference_status : str
        The inference status of the coefficients.
    status : {"supported", "experimental"}
        The support label of the coefficients the curve is built from.
    status_reason : str
        Why the curve carries that label, in plain words.
    lower_bound : float
        The lower end of the range a contrast of means of the outcome can take.
    upper_bound : float
        The upper end of that range.
    band : CurveBand or None
        The simultaneous band over the grid the fit declared, or ``None``.
    band_reason : str
        Why a declared grid has no band, or ``""``.
    backend : str
        The dataframe backend of the fit's data.
    identified_effect : Any
        The identified effect the fit came from, or ``None`` for an engine fit.
    provenance : Provenance or None
        The producing fit's provenance record.
    fit : Any
        The producing fit, which the curve's assessment reads and refits: a
        :class:`~cleverly.estimators.TMLEResult`, or an
        :class:`~cleverly.estimators.ep.EPFit`.
    fitted_method : {"tmle", "collaborative_tmle", "drtmle", "ep"}
        The method that produced the curve.
    sieve : SieveRecord or None
        How an EP fit set its sieve size, and what its cross-validation read; ``None`` for a
        projection fit.
    clipped_share : float
        The share of in-sample predictions an EP fit with ``model=None`` clipped to the range
        of a contrast of means; 0 for every other curve.
    ep_clipped_share : float
        The share of in-sample rows at which an EP fit's declared log-ratio final learner put
        its class-1 probability outside the hull of the fractional labels, so the curve was
        clipped to it; 0 for every other curve.
    fit_warnings : tuple of FitWarning
        The warnings the fit raised, recorded as a point fit records them.
    """

    estimand_name: str
    modifiers: Modifiers
    model: Any
    scale: str
    in_sample: FloatArray
    target_sentence: str
    inference_status: str
    status: str
    status_reason: str
    lower_bound: float
    upper_bound: float
    band: CurveBand | None = None
    band_reason: str = ""
    backend: str = "pandas"
    identified_effect: Any = field(default=None, repr=False, compare=False)
    provenance: Any = field(default=None, repr=False, compare=False)
    fit: Any = field(default=None, repr=False, compare=False)
    fitted_method: str = "tmle"
    sieve: Any = None
    clipped_share: float = 0.0
    ep_clipped_share: float = 0.0
    fit_warnings: tuple[Any, ...] = field(default=(), compare=False)
    assessment_cache: AssessmentCache = field(
        default_factory=AssessmentCache, init=False, repr=False
    )

    #: The assessment family whose capability rows a curve reads.
    assessment_family: ClassVar[str] = "effect_modification"

    @property
    def fitted_learners(self) -> Any:
        """The fit's fitted fold learners under ``keep_learners=True``, else ``None``.

        Returns
        -------
        FittedLearners or None
            The reported draw's (:class:`~cleverly.learners.kept.FittedLearners`).
        """
        return getattr(self.fit, "fitted_learners", None)

    @property
    def diagnostics(self) -> CurveDiagnostics:
        """The curve's assessment: support, out-of-fold calibration, risk and stability.

        The summaries read the fit this curve came from and each refit reruns its estimator,
        so a curve that keeps neither refuses them through its replay gate.
        ``diagnostics.capabilities`` lists the rows.  On a controlled direct effect
        projection every row but ``learners`` refuses before any refit
        (``CDE_CURVE_TOOLS_REFUSAL``): the held-out checks build the total effect's
        pseudo-outcome.  ``learners`` reads the producing fit, which builds no curve
        pseudo-outcome.  On a curve of a per-arm C-TMLE projection the five
        held-out rows refuse (``CTMLE_CURVE_TOOLS_REFUSAL``), because its estimate reads the
        outcome-adaptive design.  On a curve of a DR-TMLE projection they refuse
        (``DRTMLE_CURVE_TOOLS_REFUSAL``), because its estimate also solves the reduced-regression
        equations, which the held-out checks would not reproduce.  In both cases the rows that
        read the producing fit still answer.
        """
        from ._curve_assessment import CurveDiagnostics

        return CurveDiagnostics(self)

    @property
    def sensitivity(self) -> Any:
        """The sensitivity-analysis facade, whose every row refuses on a curve.

        A curve reports no estimand of its own.  Each row redirects to the fit that answers
        it (the producing fit of a projection curve, or the projection on an EP curve's
        basis) where that fit's row runs, and carries that fit's own record where it refuses
        (:func:`cleverly.assessment.curve_sensitivity_record`).
        """
        from .assessment import SensitivityFacade

        return SensitivityFacade(self)

    @property
    def replayability(self) -> Any:
        """Which assessment operations survive from the stored curve and its producing fit."""
        from .assessment import replayability

        return replayability(self)

    def validate(self) -> Any:
        """Run the inexpensive default battery without refitting.

        Returns
        -------
        ValidationReport
            The producing fit's support, nuisance and score checks.
        """
        from .assessment import validate_result

        return validate_result(self)

    def assess(
        self,
        *,
        include_refits: bool = False,
        include_retargets: bool = False,
        arguments: Mapping[str, Mapping[str, Any]] | None = None,
        random_state: int | None = None,
    ) -> Any:
        """Run the applicable post-fit assessment battery.

        Every sensitivity row refuses on a curve, which reports no estimand of its own; each
        row names the fit that answers it, or that fit's own refusal.  The five curve
        operations refit the producing estimator, so they run only with
        ``include_refits=True``.

        Parameters
        ----------
        include_refits : bool
            Run requested operations that refit nuisance models.
        include_retargets : bool
            Include moderate retargets.
        arguments : mapping or None
            Per-operation keyword arguments.
        random_state : int or None
            Common seed for stochastic refit operations.

        Returns
        -------
        AssessmentReport
            Validation, diagnostics, and sensitivity in one report.
        """
        from .assessment import assess_result

        return assess_result(
            self,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

    @property
    def prediction_column(self) -> str:
        """The name of the prediction column :meth:`to_frame` writes."""
        return f"{PREDICTION_PREFIX}{self.estimand_name}"

    @property
    def outside_share(self) -> float:
        """The share of in-sample predictions outside the range of a contrast of means.

        A projection is a best approximation and can leave that range; it is not clipped.
        On the log ratio there is no such range and the share is 0.
        """
        if self.scale != "difference":
            return 0.0
        width = self.upper_bound - self.lower_bound
        outside = np.abs(self.in_sample) > width
        return float(np.mean(outside))

    def predict(self, data: Any, *, interval: bool = False, alpha: float = 0.05) -> Any:
        """The curve at new rows, with a pointwise Wald interval on request.

        The rows are checked against the modifier schema: a missing column, an
        undeclared level, or a value outside its domain under ``outside="refuse"`` raises,
        and ``outside="clip"`` clips.  A projection curve gives an interval; an EP curve
        refuses ``interval=True``, because its source proves no limit law for the curve.

        Parameters
        ----------
        data : dataframe or mapping
            Rows holding the modifier columns.
        interval : bool
            ``False`` returns the predictions.  ``True`` returns a frame with the
            estimate, its standard error and the interval, and the support label of each row
            with its reason. A row that fewer than 3 rows or clusters of the fit decide has a
            missing standard error and interval, and its reason says so.
        alpha : float
            The pointwise interval holds at ``1 - alpha``, against the coefficients' own
            reference: the normal, or t on a few-cluster fit.

        Returns
        -------
        ndarray or dataframe
            The predictions, or a frame in the input's backend.

        Raises
        ------
        CapabilityError
            If ``interval=True`` on an EP curve.

        See Also
        --------
        cleverly.estimators.TMLEResult.effect_curve : What returns this result.
        cleverly.estimators.TMLEResult.heterogeneity_test : The test of the non-constant
            terms.

        Examples
        --------
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LogisticRegression
        >>> from cleverly import CausalStudy, ConditionalContrast, PointTreatment
        >>> from cleverly.bases import Linear, Modifiers
        >>> rng = np.random.default_rng(0)
        >>> W = rng.uniform(-1, 1, 400)
        >>> A = rng.binomial(1, 0.5, 400)
        >>> Y = rng.binomial(1, 0.3 + 0.2 * A * (W > 0))
        >>> frame = pd.DataFrame({"Y": Y, "A": A, "W": W})
        >>> study = CausalStudy(
        ...     frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
        ... )
        >>> effect = study.identify(ConditionalContrast(Modifiers(["W"]), model=Linear(["W"])))
        >>> fit = effect.estimate(
        ...     outcome_learner=LogisticRegression(),
        ...     treatment_learner=LogisticRegression(),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> curve = fit.effect_curve()
        >>> curve.predict({"W": np.array([-0.5, 0.5])}).shape
        (2,)
        >>> list(curve.predict({"W": np.array([0.5])}, interval=True).columns)
        ['estimate', 'std_err', 'ci_lower', 'ci_upper', 'support', 'support_reason']
        """
        if interval and self.fitted_method == "ep":
            from .estimators.ep import EP_INTERVAL_REFUSAL

            raise CapabilityError.from_refusal(EP_INTERVAL_REFUSAL)
        estimate = self.model.predict(data)
        if not interval:
            return estimate
        se = self.model.std_error(data)
        # The interval the coefficients' own intervals read: t on a few-cluster fit, the
        # skew-widened t on an unclustered continuous outcome, and under a declared stopping
        # rule the score the curve leaves there added to each half-width.
        lower, upper = self.model.interval(data, alpha=alpha)
        backend = backend_of(as_frame(data)) if is_dataframe(data) else self.backend
        supports = self.model.point_supports(data)
        return frame_from_dict(
            {
                "estimate": estimate,
                "std_err": se,
                "ci_lower": lower,
                "ci_upper": upper,
                "support": [record.label for record in supports],
                "support_reason": [record.reason for record in supports],
            },
            backend=backend,
        )

    def plot(self, **kwargs: Any) -> Any:
        """Plot the conditional effect over one modifier.

        The curve is drawn over the modifier with its pointwise interval (a projection fit
        only; an EP curve carries none), a rug of the modifier's values, and the band at the
        grid points the fit declared. A difference-scale projection whose model includes a
        constant term also draws its average effect as a reference line: the mean of the
        curve over the fitted rows, which equals the fit's plug-in average effect only then.
        A curve that reads other modifiers is drawn with each held at a value you give in
        ``at=``.

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.curve`, which reads these for an effect
            curve: ``modifier=``, ``by=``, ``at=``, ``band=``, ``alpha=``,
            ``outcome_label=``, ``treatment_label=``, ``units=``, ``truth=``,
            ``max_rug_points=``, ``ax=``, and the shared ``title=``, ``subtitle=``,
            ``xlabel=``, ``ylabel=``, ``legend=`` and ``figsize=``.

        Returns
        -------
        Figure
            One panel, or one panel per level of ``by``.

        Raises
        ------
        ValueError
            When the curve reads modifiers that ``modifier=``, ``by=`` and ``at=`` leave
            undeclared.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> import numpy as np
        >>> import pandas as pd
        >>> from sklearn.linear_model import LogisticRegression
        >>> from cleverly import CausalStudy, ConditionalContrast, PointTreatment
        >>> from cleverly.bases import Linear, Modifiers
        >>> rng = np.random.default_rng(0)
        >>> W = rng.uniform(-1, 1, 400)
        >>> A = rng.binomial(1, 0.5, 400)
        >>> Y = rng.binomial(1, 0.3 + 0.2 * A * (W > 0))
        >>> frame = pd.DataFrame({"Y": Y, "A": A, "W": W})
        >>> study = CausalStudy(
        ...     frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
        ... )
        >>> effect = study.identify(ConditionalContrast(Modifiers(["W"]), model=Linear(["W"])))
        >>> curve = effect.estimate(
        ...     outcome_learner=LogisticRegression(),
        ...     treatment_learner=LogisticRegression(),
        ...     cross_fit=False,
        ...     random_state=0,
        ... ).effect_curve()
        >>> fig = curve.plot()
        >>> fig.axes[0].get_title(loc="left")
        'Conditional effect by W'
        >>> plt.close(fig)
        """
        from .plotting import curve

        return curve(self, **kwargs)

    def to_frame(self) -> Any:
        """The in-sample predictions, one row per fit row, in the fit's backend.

        Returns
        -------
        dataframe
            One column, named ``effect_curve:<estimand>``.
        """
        return frame_from_dict({self.prediction_column: self.in_sample}, backend=self.backend)

    def summary(self, *, detail: Literal["short", "full"] = "short") -> Any:
        """A printable report of the curve.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds the band over the declared grid, when there is one.

        Returns
        -------
        Summary
            The report.
        """
        from ._summary._effect_curve import effect_curve_summary

        return effect_curve_summary(self, detail=detail)

    def _repr_html_(self) -> str:
        return str(self.summary().as_html())

    def __repr__(self) -> str:
        band = "" if self.band is None else f", band={int(self.band.estimate.size)} points"
        method = "" if self.fitted_method == "tmle" else f", method={self.fitted_method}"
        return (
            f"EffectCurveResult({self.estimand_name}, terms={len(self.model.terms)}, "
            f"rows={int(self.in_sample.size)}{band}{method})"
        )

    def save(self, path: Any) -> Any:
        """Write this result to a trusted joblib artifact; see :func:`cleverly.load`.

        Parameters
        ----------
        path : path-like
            Destination file.

        Returns
        -------
        Path
            The destination path, as given.
        """
        from .estimators.serialize import save as _save

        return _save(self, path)


#: The configurations whose single-score parameters (the risk difference against the best
#: constant and the calibration) a validation study measures, keyed by
#: ``(scale, outcome, mechanism)``.  Each value names the studies and their groups,
#: ``"<study>: <groups>"``, joined by ``"; "``.  Every group fits cross-fitted nuisances on iid,
#: unweighted rows with complete outcomes and a binary treatment.
SCORE_ASSESSMENT_MEASURED: Final[Mapping[tuple[str, str, str], str]] = {
    ("difference", "binary", "estimated"): (
        "conditional-projection: assess_score_2k; score-assessment: paired_2k"
    ),
    ("difference", "binary", "known"): "score-assessment: paired_trial_2k",
    ("difference", "continuous", "estimated"): "score-assessment: paired_cont_2k",
    ("log_ratio", "binary", "estimated"): "score-assessment: single_crr_4k, paired_crr_4k",
}

#: The configurations whose paired risk difference of two scores a validation study measures,
#: in the form of :data:`SCORE_ASSESSMENT_MEASURED`.  A paired row of any other configuration
#: reads experimental, whatever its single-score rows read.
SCORE_PAIRED_MEASURED: Final[Mapping[tuple[str, str, str], str]] = {
    ("difference", "binary", "estimated"): "score-assessment: paired_2k",
    ("difference", "binary", "known"): "score-assessment: paired_trial_2k",
    ("difference", "continuous", "estimated"): (
        "score-assessment: paired_cont_2k, equal_cont_2k, power_cont_2k"
    ),
    ("log_ratio", "binary", "estimated"): "score-assessment: paired_crr_4k",
}

#: The folds of every cross-fitted cell of the three studies (``conditional-projection``,
#: ``score-assessment`` and ``score-assessment-compositions``), whose fits keep the default
#: count. The fluctuation is pooled over the rows, so more folds only train each nuisance on more
#: rows, and an assessment on an ATE fit of this many folds or more reads the tables. One on
#: fewer folds stays experimental with the code ``"fold_count"``, whatever else it lifts.
SCORE_MEASURED_FOLDS: Final[int] = 10

#: The cluster imbalance ``(by_rows, by_weight)`` the clustered score-assessment cell
#: (``score-assessment-compositions: assess_clustered_4k``) drew: 800 equal clusters of 5. A
#: clustered assessment lifts the ``clusters`` composition only up to it (X182-F18,
#: :func:`cleverly._support.cluster_imbalance`, two decimals).
SCORE_CLUSTER_LIMIT: Final[tuple[float, float]] = (1.0, 1.0)

#: The positive-mass clusters the clustered score-assessment cell
#: (``score-assessment-compositions: assess_clustered_4k``) drew in every replicate. A clustered
#: assessment lifts the ``clusters`` composition only at this many clusters or more (X182-F14,
#: :func:`cleverly.inference.cluster.fewest_clusters`).
SCORE_CLUSTER_COUNT: Final[int] = 800


#: The compositions of a measured configuration that a validation study measures, keyed by
#: ``((scale, outcome, mechanism), code)`` with ``code`` a key of :data:`SCORE_REASONS`, in the
#: value form of :data:`SCORE_ASSESSMENT_MEASURED`.  A listed code is dropped from the single-score
#: and paired rows of that configuration; ``"clusters"`` only at
#: :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` clusters or more, and only within the
#: cell's draw: outside it the codes ``"cluster_sizes"`` and ``"cluster_count"`` keep the row
#: experimental.
#: Each group measured one composition alone, so a fit with two listed codes keeps both.  The study
#: ``score-assessment-compositions`` measured its weighted, clustered, missing-outcome,
#: three-arm and in-sample groups on ``("difference", "binary", "estimated")``, every cell
#: passing; every other composition stays experimental.
SCORE_COMPOSITIONS_MEASURED: Final[Mapping[tuple[tuple[str, str, str], str], str]] = {
    (("difference", "binary", "estimated"), "weights"): (
        "score-assessment-compositions: assess_weighted_2k"
    ),
    (("difference", "binary", "estimated"), "clusters"): (
        "score-assessment-compositions: assess_clustered_4k"
    ),
    (("difference", "binary", "estimated"), "missing"): (
        "score-assessment-compositions: assess_missing_4k"
    ),
    (("difference", "binary", "estimated"), "multi_arm"): (
        "score-assessment-compositions: assess_arms3_4k"
    ),
    (("difference", "binary", "estimated"), "not_cross_fitted"): (
        "score-assessment-compositions: assess_insample_2k"
    ),
}

#: The reasons an estimate of a score assessment reads experimental, in the order they are
#: listed.
SCORE_REASONS: Final[Mapping[str, str]] = {
    "unmeasured": "no validation study of the score assessment measures this configuration",
    "unmeasured_pair": (
        "no validation study measures the paired risk difference of two scores in this "
        "configuration"
    ),
    "weights": (
        "observation weights, which no study of the score assessment measures in this configuration"
    ),
    "clusters": (
        "clustered rows, which no study of the score assessment measures in this configuration"
    ),
    "cluster_sizes": (
        "clusters more unequal in size than the clustered score-assessment cell drew (800 "
        "equal clusters of 5): the largest cluster is more than 1.00 times the mean cluster "
        "size, by rows or by weight"
    ),
    "cluster_count": (
        f"fewer clusters than the clustered score-assessment cell drew ({SCORE_CLUSTER_COUNT} "
        "clusters), which no study of the score assessment measures"
    ),
    "few_clusters": (
        f"fewer than {FEW_CLUSTER_THRESHOLD} clusters, where the interval takes a t(J-2) "
        "reference that no score-assessment study measures"
    ),
    "few_deciding": (
        f"a t reference, because fewer than {FEW_CLUSTER_THRESHOLD} rows or clusters decide the "
        "estimate, which no study of the score assessment measures"
    ),
    "silent_outcome": (
        "rows that all have one outcome value, as with no event, carry an estimate or a part of "
        "its variance: the interval is withheld above a tenth of the variance, and below that no "
        "study of the score assessment measures it"
    ),
    "constant_cell": (
        "an arm whose rows show one outcome value at a value of the score, which leaves the "
        "estimates that read it without an interval"
    ),
    "missing": (
        "missing outcomes: the fluctuation divides by the response mechanism, with no study "
        "in this configuration"
    ),
    "multi_arm": "a pair of arms of a multi-arm treatment, with no study in this configuration",
    "not_cross_fitted": (
        "the ATE fit is not cross-fitted, which no study measures in this configuration"
    ),
    "fold_count": (
        "the ATE fit's split has {folds} folds, and the studies of the score assessment measured "
        "no fewer than {measured}"
    ),
    "reduced_span": (
        "the log-ratio fluctuation settled only after dropping a collinear direction; no study "
        "measures coverage there"
    ),
    "replicate": (
        "a replicate-weight design: the interval reads the replicate variance on a t reference "
        "at the design degrees of freedom, which no study of the score assessment measures"
    ),
    "truncation": (
        "the ATE fit truncates the treatment mechanism at a fixed g_bounds narrower than the "
        "studies ran and than the default at this sample size, which leaves a first-order "
        "remainder the interval does not include; keep g_bounds='auto' or a bound at least as "
        "wide"
    ),
}

#: The limits every supported score assessment states.
SCORE_LIMITS: Final[tuple[str, ...]] = (
    "The studies fit declared parametric or spline nuisances; the default learner library is "
    "not measured.",
    "Sample size 2,000 for the intervals on the difference scale (4,000 for the clustered, "
    "missing-outcome and three-arm compositions) and 4,000 on the log-ratio scale.",
    "The compositions were measured one at a time, on the difference scale with a binary "
    "outcome and an estimated mechanism: one weight law, 800 clusters of 5 rows, one "
    "missing-at-random response law, the pair (2, 0) of three arms, and an ATE fit in sample.",
    "The scores are fixed functions fitted on other rows; the interval covers one pair named "
    "before the fit, not the best of several.",
)


def _sentence(fragment: str) -> str:
    return fragment[:1].upper() + fragment[1:] + "."


def _measured(entry: str) -> list[tuple[str, str]]:
    """The ``(study, groups)`` pairs of a table entry."""
    pairs = []
    for item in entry.split(";"):
        study, groups = item.split(":", 1)
        pairs.append((study.strip(), groups.strip()))
    return pairs


def _score_reason(code: str, n_folds: int) -> str:
    """The text of a reason code, with the fold counts of ``"fold_count"``."""
    text = SCORE_REASONS[code]
    if code != "fold_count":
        return text
    return text.format(folds=n_folds, measured=SCORE_MEASURED_FOLDS)


def _score_support(codes: Sequence[str], entry: str | None, n_folds: int) -> Support:
    if codes or entry is None:
        return Support(
            "experimental",
            " ".join(_sentence(_score_reason(code, n_folds)) for code in codes),
            limits=SCORE_LIMITS,
        )
    pairs = _measured(entry)
    named = "; ".join(f"{study} ({groups})" for study, groups in pairs)
    return Support(
        "supported",
        f"Validation studies measure this configuration: {named}.",
        tuple(dict.fromkeys(study for study, _ in pairs)),
        limits=SCORE_LIMITS,
    )


def score_assessment_codes(
    *,
    scale: str,
    outcome: str,
    known_mechanism: bool,
    weighted: bool,
    clusters: int | None,
    missing: bool,
    arms: int,
    n_folds: int,
    reduced_span: bool = False,
    replicate: bool = False,
    truncated: bool = False,
    unequal_clusters: bool = False,
    few_deciding: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The reason codes of a score assessment's single-score rows and of its paired row.

    Parameters
    ----------
    scale : {"difference", "log_ratio"}
        The scale the scores predict.
    outcome : {"binary", "continuous"}
        The outcome type.
    known_mechanism : bool
        Whether the treatment mechanism was declared known.
    weighted : bool
        Whether the rows carry observation weights.
    clusters : int or None
        The clusters with positive weight mass, or ``None`` for iid rows.
    missing : bool
        Whether some outcomes are missing.
    arms : int
        The number of treatment arms.
    n_folds : int
        The realized folds of the ATE fit's split, ``1`` for an in-sample fit. Below
        :data:`SCORE_MEASURED_FOLDS` a cross-fitted fit adds the code ``"fold_count"``.
    reduced_span : bool, default False
        Whether a numerator lies more than 1e-8 outside the kept span in relative norm.
    replicate : bool, default False
        Whether the data declare a replicate-weight design (``replicates=``). Its PSU groups
        are the data's clusters, so it replaces the cluster codes with ``"replicate"``, which
        no study lifts (X2).
    truncated : bool, default False
        Whether the ATE fit truncates an estimated treatment mechanism at a fixed bound
        narrower than every covered bound (:func:`cleverly._support.truncation_reason`), which
        no study lifts.
    unequal_clusters : bool, default False
        Whether the clusters are more unequal than :data:`SCORE_CLUSTER_LIMIT`, the imbalance
        the clustered cell drew (X182-F18). It adds the code ``"cluster_sizes"``, which no
        study lifts, in a configuration whose clustered cell was measured; elsewhere the
        ``"clusters"`` code already keeps the row experimental. Likewise ``clusters`` below
        :data:`SCORE_CLUSTER_COUNT`, the clusters that cell drew, adds the code
        ``"cluster_count"`` (X182-F14).
    few_deciding : bool, default False
        Whether the row has a t reference because few rows or clusters decide it.  It adds the
        code ``"few_deciding"``, which no study lifts.

    Returns
    -------
    tuple
        The codes (keys of :data:`SCORE_REASONS`) of the single-score rows, then of the paired
        row.  Empty codes mean the row reads ``supported``.
    """
    key = (scale, outcome, "known" if known_mechanism else "estimated")
    single = [] if key in SCORE_ASSESSMENT_MEASURED else ["unmeasured"]
    # A replicate design's PSU groups are the data's clusters, and its interval is not the
    # clustered one, so the cluster codes give way to the replicate code.
    clustered = clusters is not None and not replicate
    few = clustered and clusters is not None and clusters < FEW_CLUSTER_THRESHOLD
    departures = [
        code
        for flag, code in (
            (replicate, "replicate"),
            (weighted, "weights"),
            (clustered and not few, "clusters"),
            (few, "few_clusters"),
            # Only a configuration whose clustered cell was measured has a draw to exceed.
            (
                clustered
                and not few
                and unequal_clusters
                and (key, "clusters") in SCORE_COMPOSITIONS_MEASURED,
                "cluster_sizes",
            ),
            (
                clustered
                and not few
                and clusters is not None
                and clusters < SCORE_CLUSTER_COUNT
                and (key, "clusters") in SCORE_COMPOSITIONS_MEASURED,
                "cluster_count",
            ),
            (few_deciding, "few_deciding"),
            (missing, "missing"),
            (arms > 2, "multi_arm"),
            (n_folds < 2, "not_cross_fitted"),
            (2 <= n_folds < SCORE_MEASURED_FOLDS, "fold_count"),
            (reduced_span, "reduced_span"),
            (truncated, "truncation"),
        )
        if flag
    ]
    measured = [code for code in departures if (key, code) in SCORE_COMPOSITIONS_MEASURED]
    # Each composition was measured alone, so two measured ones together stay experimental.
    lifted = set(measured) if len(measured) == 1 else set()
    single.extend(code for code in departures if code not in lifted)
    paired = list(single)
    if key in SCORE_ASSESSMENT_MEASURED and key not in SCORE_PAIRED_MEASURED:
        paired.insert(0, "unmeasured_pair")
    return tuple(single), tuple(paired)


def score_assessment_support(
    *,
    scale: str,
    outcome: str,
    known_mechanism: bool,
    weighted: bool,
    clusters: int | None,
    missing: bool,
    arms: int,
    n_folds: int,
    reduced_span: bool = False,
    replicate: bool = False,
    truncated: bool = False,
    unequal_clusters: bool = False,
    few_deciding: bool = False,
) -> tuple[Support, Support]:
    """The support of a score assessment's single-score rows and of its paired row.

    A single-score row reads ``supported`` when its configuration is one of
    :data:`SCORE_ASSESSMENT_MEASURED` and the fit has a binary treatment, iid unweighted rows,
    complete outcomes and nuisances cross-fitted on at least :data:`SCORE_MEASURED_FOLDS` folds,
    and its fluctuation settled on the full span.
    One departure that :data:`SCORE_COMPOSITIONS_MEASURED` lists for the configuration does not
    make it experimental, and its study joins the evidence; clustered rows need
    :data:`~cleverly._inference_status.FEW_CLUSTER_THRESHOLD` clusters or more, of sizes no
    more unequal than :data:`SCORE_CLUSTER_LIMIT`, and at least :data:`SCORE_CLUSTER_COUNT`
    clusters, for that.  Two
    listed departures together keep their reasons, since each was measured alone.
    The paired row also needs its configuration in :data:`SCORE_PAIRED_MEASURED`.  Otherwise a
    row reads ``experimental``, with every reason of :data:`SCORE_REASONS` that applies.
    Whether ``compare=`` was passed does not enter: the single-score rows are the same TMLE
    along a span that holds their features.

    Parameters
    ----------
    scale : {"difference", "log_ratio"}
        The scale the scores predict.
    outcome : {"binary", "continuous"}
        The outcome type.
    known_mechanism : bool
        Whether the treatment mechanism was declared known.
    weighted : bool
        Whether the rows carry observation weights.
    clusters : int or None
        The clusters with positive weight mass, or ``None`` for iid rows.
    missing : bool
        Whether some outcomes are missing.
    arms : int
        The number of treatment arms.
    n_folds : int
        The realized folds of the ATE fit's split, ``1`` for an in-sample fit. Below
        :data:`SCORE_MEASURED_FOLDS` a cross-fitted fit adds the code ``"fold_count"``.
    reduced_span : bool, default False
        Whether a numerator lies more than 1e-8 outside the kept span in relative norm.
    replicate : bool, default False
        Whether the data declare a replicate-weight design, which no study measures.
    truncated : bool, default False
        Whether the ATE fit truncates an estimated treatment mechanism at a fixed bound
        narrower than every covered bound, which no study measures.
    unequal_clusters : bool, default False
        Whether the clusters are more unequal in size, by rows or by weight, than
        :data:`SCORE_CLUSTER_LIMIT`, which no study measures.
    few_deciding : bool, default False
        Whether few enough rows or clusters decide the row's coefficient that it reads a t,
        which no study measures.

    Returns
    -------
    tuple of Support
        The support of each single-score row, then that of the paired row.

    Examples
    --------
    >>> from cleverly.effect_curves import score_assessment_support
    >>> single, paired = score_assessment_support(
    ...     scale="difference", outcome="continuous", known_mechanism=False,
    ...     weighted=False, clusters=None, missing=False, arms=2, n_folds=10,
    ... )
    >>> single.label, paired.label
    ('supported', 'supported')
    >>> single, _ = score_assessment_support(
    ...     scale="log_ratio", outcome="continuous", known_mechanism=False,
    ...     weighted=False, clusters=None, missing=False, arms=2, n_folds=10,
    ... )
    >>> single.label
    'experimental'
    """
    single, paired = score_assessment_codes(
        scale=scale,
        outcome=outcome,
        known_mechanism=known_mechanism,
        weighted=weighted,
        clusters=clusters,
        missing=missing,
        arms=arms,
        n_folds=n_folds,
        reduced_span=reduced_span,
        replicate=replicate,
        truncated=truncated,
        unequal_clusters=unequal_clusters,
        few_deciding=few_deciding,
    )
    key = (scale, outcome, "known" if known_mechanism else "estimated")
    departures = (
        (weighted, "weights"),
        # Below the threshold the row is experimental for few_clusters, which no study lifts.
        (clusters is not None and clusters >= FEW_CLUSTER_THRESHOLD, "clusters"),
        (missing, "missing"),
        (arms > 2, "multi_arm"),
        (n_folds < 2, "not_cross_fitted"),
    )
    compositions = [
        SCORE_COMPOSITIONS_MEASURED[(key, code)]
        for flag, code in departures
        if flag and (key, code) in SCORE_COMPOSITIONS_MEASURED
    ]

    def entry(table: Mapping[tuple[str, str, str], str]) -> str | None:
        base = table.get(key)
        return None if base is None else "; ".join([base, *compositions])

    return (
        _score_support(single, entry(SCORE_ASSESSMENT_MEASURED), n_folds),
        _score_support(paired, entry(SCORE_PAIRED_MEASURED), n_folds),
    )


@dataclass(frozen=True)
class ScoreAssessment:
    """The risk difference and calibration of a fixed external score, with intervals.

    With ``compare=``, it also holds the second score's parameters and the paired risk
    difference of the two, all from one targeted fit.

    Parameters
    ----------
    column : str
        The score column.
    scale : {"difference", "log_ratio"}
        The scale the score predicts.
    estimates : dict of str to ParameterEstimate
        ``risk_difference``, ``calibration[(intercept)]`` and ``calibration[<column>]``, and
        with ``compare=`` the paired row ``risk_difference[<column> - <compare>]``, the risk of
        ``column`` minus that of ``compare``: negative when ``column`` predicts better.
    status : {"supported", "experimental"}
        The worst support label of the estimates, those of ``compared`` included.
    status_reason : str
        The reasons for an ``experimental`` status, joined by ``"; "``; empty otherwise.
    span : dict of str to float
        The fluctuation's span record: ``columns``, ``rank``, ``out_of_span``,
        ``score_norm`` and ``reduced``, the number of thinnest directions a log-ratio fit
        dropped to settle (0 on the full span).
    compare : str or None
        The second score column, or ``None``.
    compared : ScoreAssessment or None
        The three parameters of ``compare``, from the same fluctuation, or ``None``.
    backend : str
        The dataframe backend of the study's data.
    """

    column: str
    scale: str
    estimates: dict[str, ParameterEstimate]
    status: str
    status_reason: str
    span: dict[str, float]
    compare: str | None = None
    compared: ScoreAssessment | None = None
    backend: str = "pandas"

    def __getitem__(self, name: str) -> ParameterEstimate:
        return self.estimates[name]

    @property
    def paired_name(self) -> str | None:
        """The key of the paired row in :attr:`estimates`, or ``None`` without ``compare=``."""
        return None if self.compare is None else f"risk_difference[{self.column} - {self.compare}]"

    def rows(self) -> list[tuple[str, str, ParameterEstimate]]:
        """Every estimate with the score it describes, in report order.

        Returns
        -------
        list of tuple
            ``(score, name, estimate)``: the column's three parameters, then those of
            ``compare``, then the paired row, whose score is ``"<column> - <compare>"``.
        """
        paired = self.paired_name
        out = [(self.column, name, e) for name, e in self.estimates.items() if name != paired]
        if self.compared is not None and paired is not None:
            out += [(self.compared.column, name, e) for name, e in self.compared.estimates.items()]
            out.append((f"{self.column} - {self.compare}", paired, self.estimates[paired]))
        return out

    def summary(self, *, detail: Literal["short", "full"] = "short") -> Any:
        """A printable report of the check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds the p-value of each estimate and the fluctuation's span record.

        Returns
        -------
        Summary
            The report.
        """
        from ._summary._effect_curve import score_assessment_summary

        return score_assessment_summary(self, detail=detail)

    def _repr_html_(self) -> str:
        return str(self.summary().as_html())

    def __repr__(self) -> str:
        paired = self.paired_name
        if paired is None:
            reading = f"{self.column!r}, risk_difference={self['risk_difference'].psi:.4g}"
        else:
            reading = f"{self.column!r} vs {self.compare!r}, paired={self[paired].psi:.4g}"
        return f"ScoreAssessment({reading}, scale={self.scale!r}, status={self.status!r})"

    def to_frame(self) -> Any:
        """One row per parameter, in the study's backend.

        Returns
        -------
        dataframe
            A ``score`` column (the column, ``compare``, or ``"<column> - <compare>"``) and
            each estimate's fields (:meth:`ParameterEstimate.to_dict`), in the order of
            :meth:`rows`.  ``support`` and ``support_reason`` carry each row's status.
        """
        records = []
        for score, _, estimate in self.rows():
            record = {"score": score, **estimate.to_dict()}
            record.setdefault("support_reason", "")
            records.append(record)
        keys = list(dict.fromkeys(key for record in records for key in record))
        return frame_from_dict(
            {key: [record.get(key) for record in records] for key in keys}, backend=self.backend
        )


def _pseudo_outcomes(
    nuisance: Any,
    data: Any,
    pair: tuple[float, float],
    *,
    g_bounds: tuple[float, float] | None = None,
    missingness_bound: float | None = None,
) -> tuple[FloatArray, ...]:
    """The arm regressions and their AIPW pseudo-outcomes, on the outcome's own scale.

    ``D_a = Delta 1{A = a} / (g(a | W) Pi(a, W)) (Y - Q_a) + Q_a`` from the fit's
    out-of-fold nuisances.  ``g`` is truncated into ``g_bounds`` and ``Pi`` away from
    ``missingness_bound``, the fit's own bounds, as the projection fit reads them; ``None``
    reads the untruncated mechanism (an exact law in a test).
    """
    t, r = pair
    scaler = nuisance.scaler
    fit = nuisance.outcome
    q = {a: scaler.unscale_levels(np.asarray(fit.arms[a], dtype=float)) for a in (t, r)}
    treatment = np.asarray(data.treatment, dtype=float)
    observed = np.asarray(data.observed, dtype=bool)
    y = np.where(observed, np.asarray(data.outcome, dtype=float), 0.0)
    propensity = (
        nuisance.propensity.values
        if g_bounds is None
        else nuisance.propensity.bounded(tuple(g_bounds))
    )
    missingness: Any = None
    if nuisance.missingness is not None:
        missingness = (
            np.asarray(nuisance.missingness, dtype=float)
            if missingness_bound is None
            else np.asarray(nuisance.bounded_missingness(missingness_bound), dtype=float)
        )
    out = []
    for a in (t, r):
        column = nuisance.propensity.column_for(a)
        g = np.asarray(propensity, dtype=float)[:, column]
        pi: Any = 1.0
        if missingness is not None:
            pi = missingness[:, column] if missingness.ndim == 2 else missingness
        weight = observed * (treatment == a) / (g * pi)
        out.append(weight * (y - q[a]) + q[a])
    return q[t], q[r], out[0], out[1]


#: The result the pooled fluctuation's error messages name.
_WHAT: Final = "the score assessment"


#: A score within this many spacings on the positive-weight rows counts as constant.
_ROUNDINGS: Final = 16.0


#: Powers up to the eighth of a score's values and of its inverse spread stay in a double's range.
_LARGEST_SCORE: Final = 1e30


class _Axis(NamedTuple):
    """One score, and the coordinate its calibration is solved in.

    Parameters
    ----------
    raw : ndarray
        The score with excluded rows filled from the first positive-weight row.
    z : ndarray
        The standardized score.
    centre : float
        The weighted mean.
    spread : float
        The weighted standard deviation.
    back : ndarray
        The matrix taking coefficients on ``(1, z)`` to coefficients on ``(1, raw)``.
    """

    raw: FloatArray
    z: FloatArray
    centre: float
    spread: float
    back: FloatArray


def _axis(name: str, score: FloatArray, weights: FloatArray) -> _Axis:
    on = weights > 0.0
    values, mass = score[on], weights[on] / weights[on].sum()
    centre = float(mass @ values)
    deviation = values - centre
    peak = float(np.max(np.abs(deviation)))
    if np.ptp(values) <= _ROUNDINGS * np.spacing(np.max(np.abs(values))):
        raise DataError(
            f"the score {name!r} is constant up to rounding, so it has no calibration slope"
        )
    if np.max(np.abs(values)) > _LARGEST_SCORE or peak < 1.0 / _LARGEST_SCORE:
        raise DataError(
            f"the score {name!r} has values or a spread outside 1e-30 to 1e30, where the "
            "arithmetic of its interval leaves the range of a double; put it in other units"
        )
    spread = peak * math.sqrt(float(mass @ (deviation / peak) ** 2))
    # Fill excluded rows before any loss squares the score.
    raw = np.where(on, score, values[0])
    z = (raw - centre) / spread
    back = np.array([[1.0, -centre / spread], [0.0, 1.0 / spread]])
    return _Axis(raw, z, centre, spread, back)


def _softplus_change(centre: float | FloatArray, step: FloatArray) -> FloatArray:
    """``log(1 + exp(centre + step)) - log(1 + exp(centre))``, using expm1 for small steps."""
    small = np.abs(step) < 1.0
    near = np.log1p(expit(centre) * np.expm1(np.where(small, step, 0.0)))
    return np.where(small, near, np.logaddexp(0.0, centre + step) - np.logaddexp(0.0, centre))


def _difference_columns(scores: Sequence[FloatArray]) -> FloatArray:
    """The numerator columns on the difference scale: the constant and each score."""
    return np.column_stack([np.ones(scores[0].size), *scores])


def _log_ratio_numerators(
    scores: Sequence[_Axis], betas: Sequence[FloatArray]
) -> tuple[FloatArray, FloatArray]:
    r"""The arm-specific numerator pairs on the log-ratio scale.

    :math:`(1, 0)` and :math:`(0, 1)` for the two arm means, which fix the constant;
    :math:`(\ell_t(s), \ell_r(s))` with :math:`\ell_t(\theta) = \log(1 + e^{-\theta})` and
    :math:`\ell_r(\theta) = \log(1 + e^\theta)` for each score's risk; and
    :math:`(\varphi\{e - 1\}, \varphi e)` with :math:`\varphi = (1, z)` and
    :math:`e = \operatorname{expit}(\varphi^\top b)` for each calibration in standardized
    coordinates. The risk pair subtracts the losses at the mean and divides by the spread.
    """
    n = scores[0].z.size
    ones, zeros = np.ones(n), np.zeros(n)
    at_t, at_r = [ones, zeros], [zeros, ones]
    for axis, beta in zip(scores, betas, strict=True):
        step = axis.spread * axis.z
        at_t.append(_softplus_change(-axis.centre, -step) / axis.spread)
        at_r.append(_softplus_change(axis.centre, step) / axis.spread)
        e = expit(beta[0] + beta[1] * axis.z)
        for column in (ones, axis.z):
            at_t.append(column * (e - 1.0))
            at_r.append(column * e)
    return np.column_stack(at_t), np.column_stack(at_r)


def _log_ratio_projection(
    q_t: FloatArray, q_r: FloatArray, score: FloatArray, weights: FloatArray
) -> FloatArray:
    r"""The log-CRR calibration of ``score`` under ``(q_t, q_r)``, by Newton's method.

    It minimises :math:`P_n w\{(q_t + q_r)\log(1 + e^{\varphi^\top\beta}) - q_t\varphi^\top\beta\}`
    over :math:`\beta`, with :math:`\varphi = (1, s)`.  With positive arm regressions the loss
    is strictly convex, so the root is unique.
    """
    n = score.size
    phi = np.column_stack([np.ones(n), score])
    total = q_t + q_r
    beta = np.zeros(2)
    for _ in range(100):
        e = expit(phi @ beta)
        gradient = phi.T @ (weights * (total * e - q_t)) / n
        hessian = phi.T @ ((weights * total * e * (1.0 - e))[:, None] * phi) / n
        step = np.linalg.solve(hessian, gradient)
        beta = beta - step
        if np.max(np.abs(step)) < 1e-12:
            break
    return beta


@dataclass(frozen=True)
class _TargetedScores:
    """The pooled fluctuation of a score assessment.

    ``betas`` holds the log-ratio calibration coefficients the last clever covariate used,
    one pair per score, and is empty on the difference scale.
    """

    pooled: PooledFit
    betas: tuple[FloatArray, ...]
    span: dict[str, float]


def _span_record(
    columns: int, rank: int, out_of_span: float, pooled: PooledFit, reduced: int = 0
) -> dict[str, float]:
    return {
        "columns": float(columns),
        "rank": float(rank),
        "out_of_span": out_of_span,
        "score_norm": pooled.score_norm,
        "reduced": float(reduced),
    }


def _target_scores(
    fit: Any,
    data: Any,
    scores: Sequence[_Axis],
    *,
    scale: str,
    pair: tuple[float, float],
) -> _TargetedScores:
    """One pooled fluctuation of the fit's outcome regression along every score's columns."""
    if scale == "difference":
        columns = _difference_columns([axis.z for axis in scores])
        columns[np.asarray(data.weights) == 0] = 0.0
        basis, out_of_span = span_basis(columns)
        pooled = solve_pooled(fit, data, basis, -basis, pair, what=_WHAT)
        span = _span_record(columns.shape[1], basis.shape[1], out_of_span, pooled)
        return _TargetedScores(pooled, (), span)
    return _alternate_log_ratio(fit, data, scores, pair)


#: The largest relative distance of a numerator from the span, after the thinnest direction is
#: dropped, at which a log-ratio fit still reports.  Each numerator's score equation then holds
#: up to that fraction of the column's norm times the residual's; :func:`_numerator_score_ratio`
#: judges the equations themselves.
#: Removing the constant from the risk can more than double this relative distance.
_REDUCED_SPAN_BOUND: Final = 3e-3

#: Below this relative residual the dropped direction has negligible effect on the equations.
_SPAN_NEGLIGIBLE: Final = 1e-8


def _numerator_score_ratio(
    pooled: PooledFit, numerators_t: FloatArray, numerators_r: FloatArray, data: Any
) -> float:
    r"""The largest score equation of the numerators over its ``scaled_var`` threshold.

    Numerator :math:`j`'s score at the targeted fit is
    :math:`P_n w\{w_t(Y - \bar Q^*_t)\,a_{tj} + w_r(Y - \bar Q^*_r)\,a_{rj}\}`, and its threshold
    is :math:`\widehat{sd}_j / (\sqrt{n_u}\min(\log n_u, 10))` with :math:`\widehat{sd}_j` the
    SD of the per-unit contributions (:func:`cleverly.fluctuation._score.rule_ratio_at`).  At
    most 1 means every equation holds to :math:`o_P(n^{-1/2})` in SE units.
    """
    w = np.asarray(data.weights, dtype=float)
    w = w / w.mean()
    residual_t = w * pooled.weight_t * (pooled.y - pooled.q_t)
    residual_r = w * pooled.weight_r * (pooled.y - pooled.q_r)
    contributions = residual_t[:, None] * numerators_t + residual_r[:, None] * numerators_r
    units = None if data.cluster is None else np.asarray(data.cluster)
    _, ratio = rule_ratio_at(
        contributions.mean(axis=0), contributions, StopContext(units, 1.0), "scaled_var"
    )
    return ratio


def _alternate_log_ratio(
    fit: Any, data: Any, scores: Sequence[_Axis], pair: tuple[float, float]
) -> _TargetedScores:
    r"""Alternate the log-ratio fluctuation with the calibration projections until both settle.

    The calibration columns read :math:`\beta`, which is the projection of the targeted fit,
    so this repeats {numerators at :math:`\beta`, fluctuate from :math:`\bar Q^0`,
    :math:`\beta \leftarrow` projection of :math:`\bar Q^*`} as
    :func:`cleverly.estimators.targeting.solve_with_projection` does: each round restarts from
    :math:`\bar Q^0`, it stops when the relative shift of the calibrated scores
    :math:`\beta_0 + \beta_1 s` (:func:`~cleverly.estimators.targeting.fitted_shift`) is at most
    the fit's ``tol`` or a round no longer improves it materially, and at most
    :data:`~cleverly.estimators.targeting.DEFAULT_MAX_OUTER` rounds run.

    Expanded to second order in :math:`s`, a score's numerators (the arm constants, the risk
    pair and the two calibration pairs) are linearly dependent at two calibration slopes:
    where :math:`e' = 0` and where :math:`e'` is half of :math:`\operatorname{expit}'` at the
    score's centre (about :math:`\beta_1 = 0.5` when :math:`e(s)` sits near
    :math:`\operatorname{expit}(s)`).  A fit whose slope lands there has a direction of the
    span only third-order thin, and the
    span jumps as :math:`\beta` crosses the slope, so the rounds cycle without settling (12 of
    the ``score-assessment`` pilot's 1,600 log-ratio fits).  Such a fit runs the rounds again
    from its best one at one rank below the widest span seen in the rounds, then
    without its two thinnest, up to one per score.  It reports the first that settles with every
    numerator within :data:`_REDUCED_SPAN_BOUND` of the span (the span record's
    ``out_of_span``) **and** every numerator's score equation, the dropped directions' included,
    inside its ``scaled_var`` threshold (:func:`_numerator_score_ratio`). Otherwise it refuses.
    The span record's ``reduced`` counts the directions removed on retry. A relative distance
    above :data:`_SPAN_NEGLIGIBLE` makes the fit ``experimental`` even without a retry.

    Parameters
    ----------
    fit : TMLEResult
        The initial ATE fit.
    data : CausalData
        The rows prepared for the fit.
    scores : sequence of _Axis
        Each raw score and its calibration coordinate.
    pair : tuple of float
        The treatment and reference arm codes.

    Returns
    -------
    _TargetedScores
        The pooled fit, calibration coefficients in standardized units and span record.
    """
    w = np.asarray(data.weights, dtype=float)
    w = w / w.mean()
    tol = float(fit.config.targeting_spec.tol)
    initial_t, initial_r, _, _ = _pseudo_outcomes(fit.nuisance, data, pair)
    designs = [np.column_stack([np.ones(int(np.sum(w > 0.0))), s.z[w > 0.0]]) for s in scores]
    widest = 0

    def solve(betas: Sequence[FloatArray], rank: int | None) -> tuple[PooledFit, dict[str, float]]:
        nonlocal widest
        at_t, at_r = _log_ratio_numerators(scores, betas)
        at_t[w == 0] = at_r[w == 0] = 0.0
        basis_t, basis_r, out_of_span = arm_span_basis(at_t, at_r, rank)
        widest = max(widest, basis_t.shape[1])
        pooled = solve_pooled(fit, data, basis_t, basis_r, pair, what=_WHAT)
        return pooled, _span_record(
            at_t.shape[1], basis_t.shape[1], out_of_span, pooled, 0 if rank is None else dropped
        )

    def rounds_from(
        betas: tuple[FloatArray, ...], rank: int | None
    ) -> tuple[
        float, int, tuple[FloatArray, ...], PooledFit, dict[str, float], tuple[FloatArray, ...]
    ]:
        pooled, span = solve(betas, rank)
        shift, previous, rounds = 0.0, None, 0
        best: tuple[float, tuple[FloatArray, ...]] = (math.inf, betas)
        while rounds < DEFAULT_MAX_OUTER:
            rounds += 1
            solved = tuple(_log_ratio_projection(pooled.q_t, pooled.q_r, s.z, w) for s in scores)
            shift = fitted_shift(designs, np.concatenate(betas), np.concatenate(solved))
            best = min(best, (shift, betas), key=lambda item: item[0])
            if shift <= tol:
                break
            if previous is not None and shift > _STALL_FACTOR * previous:
                break
            previous = shift
            betas = solved
            pooled, span = solve(betas, rank)
        return shift, rounds, betas, pooled, span, best[1]

    def scores_hold(betas: tuple[FloatArray, ...], pooled: PooledFit) -> bool:
        at_t, at_r = _log_ratio_numerators(scores, betas)
        return _numerator_score_ratio(pooled, at_t, at_r, data) <= 1.0

    dropped = 0
    start = tuple(_log_ratio_projection(initial_t, initial_r, s.z, w) for s in scores)
    shift, rounds, betas, pooled, span, best = rounds_from(start, None)
    full = widest
    # Each score has one risk pair, so at most one thin direction each.
    for dropped in range(1, len(scores) + 1):
        if shift <= _UNSOLVED or full - dropped < 1:
            break
        reduced = rounds_from(best, full - dropped)
        rounds += reduced[1]
        if (
            reduced[0] <= _UNSOLVED
            and reduced[4]["out_of_span"] <= _REDUCED_SPAN_BOUND
            and scores_hold(reduced[2], reduced[3])
        ):
            shift, _, betas, pooled, span, _ = reduced
    # As in solve_with_projection: a shift above _UNSOLVED fails even under a declared tol above
    # it, and after a cap exit the last round's projection is not compared with its beta again.
    if shift > _UNSOLVED:
        raise DataError(
            "the score assessment's log-ratio fluctuation and its calibration projection did "
            f"not settle: the calibrated scores still moved by {shift:.1e} (relative) "
            f"after {rounds} rounds"
        )
    return _TargetedScores(pooled, betas, span)


#: The largest part of the paired row's clever covariate that a fit may leave out.
_PAIR_OUTSIDE_BOUND: Final = 1e-2

#: The largest error that the part left out may put into the paired row, in its standard errors.
_PAIR_ERROR_BOUND: Final = 2e-2

#: A standard error of the paired row, over the row's largest curve value, that is only rounding.
_PAIR_ROUNDING: Final = 16.0 * float(np.finfo(float).eps)


class _PairLoading(NamedTuple):
    """The equation of the paired risk difference.

    Parameters
    ----------
    risk : tuple of ndarray
        The loss differences at the treatment and reference arms.
    plug_in : ndarray
        The centred difference of conditional losses.
    size : float
        The maximum absolute contribution to the first-order curve.
    """

    risk: tuple[FloatArray, FloatArray]
    plug_in: FloatArray
    size: float


class _ScoreLoading(NamedTuple):
    """What the risk difference and the calibration of one score read, by row.

    Parameters
    ----------
    risk : tuple of ndarray
        The derivative of the risk difference in the outcome mean of each arm.
    plug_in : ndarray
        The centred plug-in term of its curve.
    slopes : tuple of ndarray
        The ``(n, 2)`` numerators of the calibration equations at each arm.
    phi : ndarray
        The ``(n, 2)`` design ``(1, s)``.
    residual, slope : ndarray
        The residual of the calibration projection and its derivative.
    jacobian : ndarray
        The Jacobian of the calibration equations.
    sign : float
        The sign of the bracket in the calibration's curve.
    constant : tuple of float
        The derivative of the best constant's risk in each arm mean.
    """

    risk: tuple[FloatArray, FloatArray]
    plug_in: FloatArray
    slopes: tuple[FloatArray, FloatArray]
    phi: FloatArray
    residual: FloatArray
    slope: FloatArray
    jacobian: FloatArray
    sign: float
    constant: tuple[float, float]


def _one_step_estimates(
    q_t: FloatArray,
    q_r: FloatArray,
    d_t: FloatArray,
    d_r: FloatArray,
    scores: Mapping[str, FloatArray],
    *,
    scale: str,
    weights: FloatArray,
) -> dict[str, dict[str, float]]:
    r"""The one-step estimates of each score's parameters from arm regressions and AIPW scores.

    The auxiliary of the TMLE: at the targeted fit and its AIPW scores it equals the
    substitution estimates to the solver's tolerance, and at the initial fit it is the
    one-step estimator.  On the difference scale, with :math:`\tilde D = D_t - D_r`, the risk
    difference is :math:`P_n[s^2 - 2s\tilde D] + (P_n\tilde D)^2` and the calibration solves
    :math:`P_n\varphi(\tilde D - \varphi^\top\beta) = 0`.  On the log-ratio scale the constant
    is :math:`\log(P_n D_t / P_n D_r)`, the risk reads the loss with its AIPW correction, and the
    calibration solves :math:`P_n\varphi\{(D_t + D_r)e - D_t\} = 0` by Newton steps whose
    Jacobian reads :math:`q_t + q_r`.

    Parameters
    ----------
    q_t : ndarray
        The regression of arm ``t``.
    q_r : ndarray
        The regression of arm ``r``.
    d_t : ndarray
        The AIPW score of arm ``t``.
    d_r : ndarray
        The AIPW score of arm ``r``.
    scores : mapping of str to ndarray
        The scores by name, the column first.
    scale : {"difference", "log_ratio"}
        The scale the scores predict.
    weights : ndarray
        The observation weights.

    Returns
    -------
    dict
        By score name, its ``risk_difference``, ``calibration[(intercept)]`` and
        ``calibration[<name>]``.  With two scores the first also holds
        ``risk_difference[<first> - <second>]``.
    """
    w = np.asarray(weights, dtype=float)
    w = w / w.mean()
    names = list(scores)
    n = w.size

    def mean(values: FloatArray) -> float:
        return float(np.mean(w * values))

    d = d_t - d_r
    total = q_t + q_r

    def loss(theta: FloatArray) -> FloatArray:
        softplus = np.logaddexp(0.0, theta)
        correction = (d_t - q_t) * (softplus - theta) + (d_r - q_r) * softplus
        return total * softplus - q_t * theta + correction

    out: dict[str, dict[str, float]] = {}
    risks: dict[str, float] = {}
    for name in names:
        axis = _axis(name, np.asarray(scores[name], dtype=float), w)
        s, phi = axis.raw, np.column_stack([np.ones(n), axis.z])
        if scale == "difference":
            risk = mean(s**2 - 2.0 * s * d)
            psi = risk + mean(d) ** 2
            gram = phi.T @ (w[:, None] * phi) / n
            beta = np.linalg.solve(gram, phi.T @ (w * d) / n)
        else:
            c = float(np.log(mean(d_t) / mean(d_r)))
            risk = mean(loss(s))
            psi = risk - mean(loss(np.full(n, c)))
            beta = np.zeros(2)
            for _ in range(100):
                e = expit(phi @ beta)
                equation = phi.T @ (w * ((d_t + d_r) * e - d_t)) / n
                jacobian = phi.T @ ((w * total * e * (1.0 - e))[:, None] * phi) / n
                step = np.linalg.solve(jacobian, equation)
                beta = beta - step
                if np.max(np.abs(step)) < 1e-12:
                    break
        risks[name] = risk
        beta = axis.back @ beta
        out[name] = {
            "risk_difference": float(psi),
            "calibration[(intercept)]": float(beta[0]),
            f"calibration[{name}]": float(beta[1]),
        }
    if len(names) == 2:
        first, second = names
        out[first][f"risk_difference[{first} - {second}]"] = risks[first] - risks[second]
    return out


def _cluster_inference(cluster: Any, weights: FloatArray) -> tuple[str, float | None]:
    """The inference status and the design t reference's degrees of freedom of a clustered fit.

    Below three effective clusters there is no interval, and no reference. Each estimate's
    df is then lowered where its curve is correlated within clusters
    (:func:`~cleverly.inference.influence.restamp_cluster_reference`).
    """
    if cluster is None:
        return "influence_curve", None
    effective = effective_clusters(cluster, weights=weights)
    status = cluster_inference_status(effective)
    if status == "no_cluster_variance_plugin":
        return status, None
    return status, cluster_reference_df(effective)


def score_assessment(
    fit: Any,
    data: Any,
    scores: Mapping[str, FloatArray],
    *,
    scale: str = "difference",
    pair: tuple[float, float] = (1.0, 0.0),
    alpha: float = 0.05,
) -> ScoreAssessment:
    r"""TMLE estimates of a fixed score's risk difference and calibration, or of two scores'.

    The risks are linear in the arm regressions with known weight functions,
    :math:`R = E[k(W) + c_t(W)\bar Q_t + c_r(W)\bar Q_r]`.  On the difference scale
    :math:`R(s) = E[s^2 - 2s\tau]`; on the log-ratio scale
    :math:`R_L(s) = E[\bar Q_t\ell_t(s) + \bar Q_r\ell_r(s)]` with
    :math:`\ell_t(\theta) = \log(1 + e^{-\theta})` and :math:`\ell_r(\theta) = \log(1 + e^\theta)`.
    One logistic fluctuation of the ATE fit's cross-fitted :math:`\bar Q^0`, along the span of
    every score's numerator columns (:mod:`cleverly._pooled_targeting`), solves the score
    equation of every reported functional, and each estimate is the substitution from the
    targeted :math:`\bar Q^*`: the risk difference against the best constant (the ATE, or
    :math:`c = \log(E\bar Q_t / E\bar Q_r)`), the calibration projection onto :math:`(1, s)`,
    and with two scores the paired risk difference :math:`R(s_1) - R(s_2)`.  On the log-ratio
    scale the calibration columns read :math:`\beta`, so the fluctuation alternates with the
    projections.  The influence curves are those of
    ``docs/technical-reference/conditional-effects.md`` at :math:`\bar Q^*` and the fit's
    truncated mechanism; the paired curve is the difference of the two single-score curves, in
    which the constant's terms cancel.

    With complete data and unchanged known assignment probabilities in the target
    population, the log-ratio calibration interval uses residual-corrected arm totals.
    The derivative blends toward the fitted one for stability on small samples.

    The column's own rows depend on whether a second score is passed: the span grows, so the
    targeted fit differs in finite samples.  The two TMLEs have the same limiting influence
    curve when both nuisances converge.

    Parameters
    ----------
    fit : TMLEResult
        The single ATE fit on these rows, with ``repeats=1``.
    data : CausalData
        The rows, as the fit prepared them.
    scores : mapping of str to ndarray
        The score, and optionally a second one to compare, by column name.
    scale : {"difference", "log_ratio"}
        The scale the scores predict.
    pair : tuple of float
        The arm codes ``(t, r)``.
    alpha : float
        The intervals hold at ``1 - alpha``.

    Returns
    -------
    ScoreAssessment
        The first score's risk difference and two calibration coefficients, and with two
        scores the second's in ``compared`` and the paired row.

    Raises
    ------
    CapabilityError
        On rows with an intermediate (a controlled direct effect fit), whose pseudo-outcomes
        would need the intermediate's selection and density.
    DataError
        For a nonfinite or missing score, a score constant up to rounding or outside the
        numerical range on positive-weight rows, or failure of the fluctuation to converge.
        Also for equal scores on those rows, a constant loss difference or a fit that loses
        too much of the paired direction.
    """
    from .effect_modification import refuse_cde_curve_tools
    from .inference.influence import _ratio_jacobian, _ratio_probabilities

    refuse_cde_curve_tools(data)
    names = list(scores)
    if not 1 <= len(names) <= 2:
        raise DataError(f"a score assessment takes one score or two; got {len(names)}")
    arrays = [np.asarray(scores[name], dtype=float).reshape(-1) for name in names]
    for name, values in zip(names, arrays, strict=True):
        if values.shape[0] != data.n or not np.all(np.isfinite(values)):
            raise DataError(f"the score {name!r} must hold one finite value per row")
    raw = np.asarray(data.weights, dtype=float)
    axes = [_axis(name, score, raw) for name, score in zip(names, arrays, strict=True)]
    arrays = [axis.raw for axis in axes]
    if len(arrays) == 2 and np.array_equal(arrays[0], arrays[1]):
        raise DataError(
            f"the score column {names[0]!r} and the compare= column {names[1]!r} hold the same "
            "value on every row that has a weight, so their risk difference is 0 with no spread"
        )
    targeted = _target_scores(fit, data, axes, scale=scale, pair=pair)
    pooled = targeted.pooled
    w = raw / raw.mean()
    n = w.size
    q_t, q_r = pooled.q_t, pooled.q_r
    d_t, d_r = pooled.targeted_t, pooled.targeted_r

    def mean(values: FloatArray) -> float:
        return float(np.mean(w * values))

    inference, reference_df = _cluster_inference(data.cluster, raw)
    loadings: list[_ScoreLoading] = []
    # Each score's (name, point, curve) triples; then the paired row's.
    blocks: list[list[tuple[str, float, FloatArray]]] = []
    if scale == "difference":
        tau, dtilde = q_t - q_r, d_t - d_r
        ate = mean(tau)
        for name, s, axis in zip(names, arrays, axes, strict=True):
            risk = mean(s**2 - 2.0 * s * tau)
            augmented = s**2 - 2.0 * s * dtilde
            curve = w * ((augmented - risk) + 2.0 * ate * (dtilde - ate))
            phi = np.column_stack([np.ones(n), axis.z])
            gram = phi.T @ (w[:, None] * phi) / n
            beta = np.linalg.solve(gram, phi.T @ (w * tau) / n)
            calibration = np.linalg.solve(
                gram, (w[:, None] * phi * (dtilde - phi @ beta)[:, None]).T
            ).T
            blocks.append(
                _score_block(
                    name, risk + ate**2, curve, axis.back @ beta, calibration @ axis.back.T
                )
            )
            omega = -2.0 * (s - ate)
            loadings.append(
                _ScoreLoading(
                    risk=(omega, -omega),
                    plug_in=s**2 - 2.0 * (s - ate) * tau - (risk + 2.0 * ate**2),
                    slopes=(phi, -phi),
                    phi=phi,
                    residual=tau - phi @ beta,
                    slope=np.ones(n),
                    jacobian=gram,
                    sign=1.0,
                    constant=(-2.0 * ate, 2.0 * ate),
                )
            )
    else:
        c = float(np.log(mean(q_t) / mean(q_r)))

        def plug_in(theta: FloatArray) -> FloatArray:
            return q_t * np.logaddexp(0.0, -theta) + q_r * np.logaddexp(0.0, theta)

        def augmented_loss(theta: FloatArray) -> FloatArray:
            return d_t * np.logaddexp(0.0, -theta) + d_r * np.logaddexp(0.0, theta)

        constant = np.full(n, c)
        risk_c = mean(plug_in(constant))
        centred_c = augmented_loss(constant) - risk_c
        declared = _ratio_probabilities(data, fit.nuisance, fit.config.g_bounds) is not None
        total = q_t + q_r
        for name, s, beta, axis in zip(names, arrays, targeted.betas, axes, strict=True):
            risk = mean(plug_in(s))
            augmented = augmented_loss(s)
            curve = w * ((augmented - risk) - centred_c)
            phi = np.column_stack([np.ones(n), axis.z])
            e = expit(phi @ beta)
            jacobian = phi.T @ ((w * total * e * (1.0 - e))[:, None] * phi) / n
            contribution = w[:, None] * phi * ((d_t + d_r) * e - d_t)[:, None]
            if declared:
                jacobian = _ratio_jacobian(jacobian, phi, e, w, d_t + d_r)
            calibration = -np.linalg.solve(jacobian, contribution.T).T
            blocks.append(
                _score_block(
                    name, risk - risk_c, curve, axis.back @ beta, calibration @ axis.back.T
                )
            )
            at_t, at_r = phi * (e - 1.0)[:, None], phi * e[:, None]
            at_c = float(np.logaddexp(0.0, -c)), float(np.logaddexp(0.0, c))
            loadings.append(
                _ScoreLoading(
                    risk=(np.logaddexp(0.0, -s) - at_c[0], np.logaddexp(0.0, s) - at_c[1]),
                    plug_in=(plug_in(s) - risk) - (plug_in(constant) - risk_c),
                    slopes=(at_t, at_r),
                    phi=phi,
                    residual=total * e - q_t,
                    slope=total * e * (1.0 - e),
                    jacobian=jacobian,
                    sign=-1.0,
                    constant=at_c,
                )
            )
    paired: tuple[str, float, FloatArray] | None = None
    pair_loading: _PairLoading | None = None
    if len(names) == 2:
        # Each loss difference is formed from the difference of the scores, so that two scores
        # that are close, or small beside the effect, keep every digit of it.
        s, z = arrays
        gap = s - z
        if scale == "difference":
            middle = s + z
            lost, augmented = gap * middle - 2.0 * gap * tau, gap * middle - 2.0 * gap * dtilde
            at_1, at_0 = -2.0 * gap, 2.0 * gap
        else:
            at_1, at_0 = _softplus_change(-z, -gap), _softplus_change(z, gap)
            lost, augmented = q_t * at_1 + q_r * at_0, d_t * at_1 + d_r * at_0
        psi = mean(lost)
        curve = w * (augmented - psi)
        size = float(np.max(np.abs(curve)))
        if not size > 0.0:
            raise DataError(
                f"the losses of the scores {names[0]!r} and {names[1]!r} differ by the same amount "
                "on every row, so their risk difference has no spread"
            )
        paired = (f"risk_difference[{names[0]} - {names[1]}]", psi, curve)
        pair_loading = _PairLoading((at_1, at_0), lost - psi, size)
        # Two scores that nearly agree can differ along a direction that the span dropped.
        if targeted.span["rank"] < targeted.span["columns"]:
            left_out = _pair_lost(data, pooled, w, pair_loading, curve)
            if left_out is None:
                raise DataError(
                    f"the fit dropped a direction of the scores {names[0]!r} and {names[1]!r}, "
                    "and their risk difference has no standard error above rounding, as with "
                    "identical clusters, so nothing can judge what was lost; assess each "
                    "without compare="
                )
            outside, error = left_out
            if not (outside <= _PAIR_OUTSIDE_BOUND and error <= _PAIR_ERROR_BOUND):
                raise DataError(
                    f"the scores {names[0]!r} and {names[1]!r} are too close for one fit to tell "
                    "them apart, so their risk difference has no valid interval; assess each "
                    "without compare="
                )
    # A row of the first arm has a weight there, and any other row that informs the pooled
    # fluctuation is of the reference arm.  A row without an outcome has neither weight.
    received = pooled.weight_t > 0.0
    informs = received | (pooled.weight_r > 0.0)
    arm = np.where(informs, received.astype(float), np.nan)
    record = (
        _corrected_scores(fit, data, pooled, w, loadings, arm, pair_loading)
        if data.replicates is not None or supplies_inference(inference)
        else None
    )
    if record is not None:
        rows = np.eye(record.curve.shape[1])
        for index, axis in enumerate(axes):
            own = slice(3 * index + 1, 3 * index + 3)
            rows[own, own] = axis.back
        record = record.mapped(rows)
    silent = _SilentScores(
        data,
        arm,
        w,
        np.column_stack([q_t, q_r]),
        arrays,
        loadings,
        scale,
        pair_loading,
        # The configuration holds the resolved scale, which pads the observed range of an outcome
        # whose range was not declared.
        getattr(fit.estimator, "q_bounds", None),
    )
    configuration: dict[str, Any] = {
        "scale": scale,
        "outcome": "binary" if getattr(data, "family", "") == "binomial" else "continuous",
        "known_mechanism": divides_by_declaration(data),
        "weighted": bool(np.any(np.abs(raw - 1.0) > 1e-12)),
        "clusters": (
            None if data.cluster is None else fewest_clusters(np.asarray(data.cluster), weights=raw)
        ),
        "missing": bool(not np.all(np.asarray(data.observed, dtype=bool))),
        "arms": len(tuple(fit.nuisance.arms)),
        "n_folds": int(fit.nuisance.folds.n_folds),
        "reduced_span": targeted.span["out_of_span"] > _SPAN_NEGLIGIBLE,
        "replicate": data.replicates is not None,
        "truncated": not divides_by_declaration(data)
        and truncation_reason([(tuple(fit.config.g_bounds), False)], float(data.effective_n))
        is not None,
        "unequal_clusters": data.cluster is not None
        and not option_covered(
            CLUSTER_SIZE,
            fit_imbalance(
                np.asarray(data.cluster), weights=raw, strata=getattr(data, "strata", None)
            ),
            SCORE_CLUSTER_LIMIT,
        ),
    }
    # Preserve the internal support decision. A limit is reported only when it binds.
    single_codes, paired_codes = score_assessment_codes(**configuration)
    single_support, paired_support = score_assessment_support(**configuration)
    # The score's effect reads a pair of arms, which only a two-arm fit leaves in no doubt.
    observed = np.asarray(data.observed, dtype=bool)
    two_arms = len(tuple(fit.nuisance.arms)) == 2
    arms = tuple(arm & observed for arm in treatment_arms(data)) if two_arms else ()

    def estimate(name: str, psi: float, curve: FloatArray, support: Support) -> ParameterEstimate:
        return make_estimate(
            name,
            float(psi),
            curve,
            n=n,
            cluster=data.cluster,
            alpha=alpha,
            inference=inference,  # type: ignore[arg-type]
            reference_df=reference_df,
            support=support,
            outcome_family=family_of(data),
            # The score assessment solves its own projection; no stopping rule applies.
            rule_widened=False,
        )

    from ._pooled_targeting import _arm_matrix
    from .inference.thin_data import limit_bias, unseen_error

    nuisance = fit.nuisance
    propensity = nuisance.propensity
    g = np.asarray(propensity.values, dtype=float)
    gb = propensity.bounded(tuple(fit.config.g_bounds))
    if nuisance.missingness is not None:
        pi = _arm_matrix(nuisance.missingness, *g.shape)
        limited_pi = _arm_matrix(
            nuisance.bounded_missingness(fit.config.missingness_bound), *g.shape
        )
        assert pi is not None and limited_pi is not None
        g = g * pi
        gb = gb * limited_pi
    binary = data.family == "binomial"
    score_error = unseen_error(np.asarray(data.outcome)[observed], binary=binary)

    def built(
        name: str,
        block: list[tuple[str, float, FloatArray]],
        extra: tuple[str, float, FloatArray] | None,
        codes: tuple[str, ...],
        index: int,
    ) -> ScoreAssessment:
        estimates = {
            label: estimate(label, psi, curve, single_support) for label, psi, curve in block
        }
        if record is not None:
            for column, (label, psi, curve) in enumerate(block, start=3 * index):
                own = np.ascontiguousarray(record.curve[:, column])
                estimates[label] = replace(
                    estimate(label, psi, own, single_support),
                    **record.coefficient(column, curve),
                )
        if extra is not None:
            label, psi, curve = extra
            if record is None:
                estimates[label] = estimate(label, psi, curve, paired_support)
            else:
                assert pair_loading is not None
                own = record.curve[:, -1] * pair_loading.size
                unit = np.eye(record.curve.shape[1])[-1] * pair_loading.size
                estimates[label] = replace(
                    estimate(label, psi, own, paired_support),
                    deciding=(DecidingCombination(record.design, unit),),
                    score_offset=float(np.mean(own) - np.mean(curve)),
                )
        if data.cluster is not None and data.replicates is None:
            estimates = restamp_cluster_reference(
                estimates,
                ClusterReference(
                    np.asarray(data.cluster),
                    weights=raw,
                    reads=dict.fromkeys(estimates, ("smallest_arm", arms)) if arms else {},
                ),
            )
            # These records are built outside ``support_for``, so each interval takes the
            # condition here, once its own cluster count has settled whether it is shown.
            estimates = {
                label: replace(item, support=with_cluster_condition(item.support))
                if item.supplies_inference
                else item
                for label, item in estimates.items()
            }
        elif record is not None and data.replicates is None:
            estimates = restamp_cluster_reference(estimates, None)
        if record is not None:
            few = [
                label
                for label, item in estimates.items()
                if item.deciding
                and not any(part.silent for part in item.deciding)
                and deciding_reference(item.deciding) != (None, None)
            ]
            if few:
                named = {*codes, *score_assessment_codes(**configuration, few_deciding=True)[0]}
                codes = tuple(code for code in SCORE_REASONS if code in named)
                thin, _ = score_assessment_support(**configuration, few_deciding=True)
                if data.cluster is not None:
                    thin = with_cluster_condition(thin)
                for label in few:
                    estimates[label] = replace(estimates[label], support=thin)
            for label, item in estimates.items():
                if any(part.silent for part in item.deciding) and not item.supplies_inference:
                    reason = _sentence(SCORE_REASONS["silent_outcome"])
                    estimates[label] = replace(item, support=experimental_for(item.support, reason))
            estimates = label_sparse_rows(estimates)
        if data.replicates is not None:
            # A replicate design replaces the clustered variance of every centred curve.
            estimates = replicate_estimates(estimates, data.replicates)
            # An estimate on fewer design df than the floor names it, as every replicate
            # route does (_support.replicate_below_floor).
            for label, item in estimates.items():
                df = item.design_df if item.deciding else item.reference_df
                if df is not None and df < REPLICATE_DF_FLOOR:
                    reason = f"{item.support.reason} {REPLICATE_BELOW_FLOOR_REASON}".strip()
                    support = replace(item.support, label="experimental", reason=reason)
                    estimates[label] = replace(item, support=support)
        # Last, because a replicate variance reads each status again.
        for label, found in (
            (block[0][0], silent.risk(index)),
            *(() if extra is None else ((extra[0], silent.paired()),)),
        ):
            estimates[label] = _withhold_silent_risk(estimates[label], found)
        constant = silent.constant_arm()
        read = silent.calibration(index)
        for column, label in enumerate(estimates):
            if constant or (label != block[0][0] and float(column - 1) in read):
                estimates[label] = _withheld(estimates[label], CONSTANT_ARM_CELL_STATUS)
        held = {item.inference for item in estimates.values()}
        read_rows = [part for item in estimates.values() for part in item.deciding]
        flags = {
            # A silent share withholds under the same status and has a reason of its own.
            "few_deciding": any(
                item.inference == FEW_DECIDING_UNITS_STATUS
                and not any(part.silent for part in item.deciding)
                for item in estimates.values()
            ),
            "silent_outcome": any(part.silent or part.silent_label for part in read_rows),
            "constant_cell": CONSTANT_ARM_CELL_STATUS in held,
        }
        codes = tuple(
            code
            for code in SCORE_REASONS
            if code != "truncation" and (code in codes or flags.get(code, False))
        )
        from ._cautions import Caution, _Reading
        from .inference._readings import annotate, design, with_readings

        loading = loadings[index]
        # The reference uses centred loadings against the reported slope SE.
        back = np.linalg.inv(loading.jacobian)
        back[0] = axes[index].back[0] @ back
        derivatives = [loading.risk]
        for j in range(2):
            derivatives.append(
                (
                    loading.sign * (loading.slopes[0] @ back[j]),
                    loading.sign * (loading.slopes[1] @ back[j]),
                )
            )
        if extra is not None:
            assert pair_loading is not None
            derivatives.append(pair_loading.risk)
        for (label, item), derivative in zip(estimates.items(), derivatives, strict=True):
            found_items = []
            notes = ["poor_overlap not checked for a score."]
            readings = []
            for a, h, q in zip(pair, derivative, (q_t, q_r), strict=True):
                col = propensity.column_for(a)
                place = f"{label}, arm {a:g}"
                bias = (
                    limit_bias(
                        w * h, g[:, col], gb[:, col], q if binary else None, score_error, 1.0
                    )
                    if score_error is not None
                    else None
                )
                reading = _Reading(place, None, None, 0, bias, place, check_overlap=False)
                readings.append(reading)
                marks, missing_notes = reading.evaluate(item.plugin_std_error)
                found_items.extend(marks)
                notes.extend(missing_notes)
            if "few_clusters" in codes and configuration["clusters"] < 40:
                found_items.append(
                    Caution("thin_data", "few_clusters", configuration["clusters"], 40, label)
                )
            if "reduced_span" in codes:
                found_items.append(
                    Caution(
                        "not_solved",
                        "not_solved",
                        targeted.span["out_of_span"],
                        _SPAN_NEGLIGIBLE,
                        "score span",
                    )
                )
            if item.inference == CONSTANT_ARM_CELL_STATUS or any(p.silent for p in item.deciding):
                found_items.append(Caution("thin_data", "few_events", 0, 10, label))
            estimates[label] = annotate(
                design(with_readings(item, tuple(readings)), data.cluster, binary),
                found_items,
                notes,
            )
        return ScoreAssessment(
            column=name,
            scale=scale,
            estimates=estimates,
            status="experimental" if codes else "supported",
            status_reason="; ".join(
                _score_reason(code, configuration["n_folds"]) for code in codes
            ),
            span=targeted.span,
            backend=data.backend,
        )

    compared = None if len(names) == 1 else built(names[1], blocks[1], None, single_codes, 1)
    primary = built(
        names[0],
        blocks[0],
        paired,
        paired_codes if paired is not None else single_codes,
        0,
    )
    return replace(primary, compare=None if compared is None else names[1], compared=compared)


def _pair_lost(
    data: Any,
    pooled: PooledFit,
    weights: FloatArray,
    pair: _PairLoading,
    curve: FloatArray,
) -> tuple[float, float] | None:
    """What a fit that dropped a direction left out of the paired row, by two measures.

    The first is the part of the row's clever covariate that lies outside the span, over its size.
    The second is the largest error that part can leave in the estimate, over the standard error
    of the row: its mean, which the fluctuation did not solve, and twice its own standard error.
    When that standard error is 0 up to rounding, as with identical clusters, the ratio says
    nothing, and there is no answer.
    """
    inference, reference_df = _cluster_inference(
        data.cluster, np.asarray(data.weights, dtype=float)
    )

    def error(values: FloatArray) -> float:
        item = make_estimate(
            "lost",
            0.0,
            values,
            n=weights.size,
            cluster=data.cluster,
            centring=data.weights if data.is_weighted else None,
            inference=inference,  # type: ignore[arg-type]
            reference_df=reference_df,
            rule_widened=False,
        )
        if data.replicates is None:
            return float(item.plugin_std_error)
        return math.sqrt(linearized_variance(item, data.replicates))

    on = weights > 0.0
    at_t, at_r = (np.where(on, part / pair.size, 0.0) for part in pair.risk)
    basis = np.vstack([pooled.numerators_t, pooled.numerators_r])
    loading = np.concatenate([at_t, at_r])
    left = loading - basis @ np.linalg.solve(basis.T @ basis, basis.T @ loading)
    n = weights.size
    lost_t, lost_r = left[:n], left[n:]

    def size(one: FloatArray, two: FloatArray) -> float:
        return float(np.linalg.norm(weights * (pooled.weight_t * one + pooled.weight_r * two)))

    own = error(curve / pair.size)
    if own <= _PAIR_ROUNDING:
        return None
    whole = size(at_t, at_r)
    # The scores may differ only on rows without an outcome, where the covariate is 0.
    outside = size(lost_t, lost_r) / whole if whole > 0.0 else math.inf
    lost = weights * (
        pooled.weight_t * (pooled.y - pooled.q_t) * lost_t
        + pooled.weight_r * (pooled.y - pooled.q_r) * lost_r
    )
    mean = float(np.mean(lost))
    # Cluster deletion centres on the mass of each cluster, as for the reported row.
    centred = lost - (weights * mean if data.cluster is not None else mean)
    return outside, (abs(mean) + 2.0 * error(centred)) / own


def _corrected_scores(
    fit: Any,
    data: Any,
    pooled: PooledFit,
    weights: FloatArray,
    loadings: Sequence[_ScoreLoading],
    arm: FloatArray,
    pair: _PairLoading | None,
) -> Corrected:
    """The leverage-corrected curves of each score's risk difference and calibration.

    Three columns a score, as :func:`_score_block` orders them.  Their equations read numerators
    that are a map of the ones the fluctuation solved.  A final column carries the paired
    risk difference in units of its largest absolute curve value.

    Parameters
    ----------
    fit : TMLEResult
        The ATE fit.
    data : CausalData
        Its rows.
    pooled : PooledFit
        The pooled fluctuation.
    weights : ndarray
        ``(n,)`` weights of mean 1.
    loadings : sequence of _ScoreLoading
        What each score's rows read.
    arm : ndarray
        ``(n,)``: 1 on a row that informs the first arm, 0 on one of the second, ``nan`` elsewhere.
    pair : _PairLoading or None
        The paired risk difference, when two scores are assessed.

    Returns
    -------
    Corrected
        The joint record in the coordinates of the solved equations.
    """
    spec = fit.config.targeting_spec
    lower, span = float(fit.nuisance.scaler.lower), float(fit.nuisance.scaler.range)
    basis_t, basis_r = pooled.numerators_t, pooled.numerators_r
    metric = basis_t.T @ basis_t + basis_r.T @ basis_r
    at_t, at_r = (
        np.column_stack([part for item in loadings for part in (item.risk[k], item.slopes[k])])
        for k in (0, 1)
    )
    signs = np.concatenate([[1.0, item.sign, item.sign] for item in loadings])
    if pair is not None:
        at_t = np.column_stack([at_t, pair.risk[0] / pair.size])
        at_r = np.column_stack([at_r, pair.risk[1] / pair.size])
        signs = np.append(signs, 1.0)
    loading = signs[:, None] * np.linalg.solve(metric, basis_t.T @ at_t + basis_r.T @ at_r).T
    observed = np.asarray(data.observed, dtype=bool)
    fitted = np.where(pooled.weight_t > 0.0, pooled.q_t, pooled.q_r)
    leverage = PointLeverage(
        binary=data.family == "binomial",
        linear=spec.fluctuation == "linear",
        target_weights=spec.target_weights,
    )
    positive = weights > 0.0
    active = positive.astype(float)[:, None]
    pieces = [
        leverage.fluctuation(
            basis_t * pooled.weight_t[:, None] + basis_r * pooled.weight_r[:, None],
            weights,
            (fitted - lower) / span,
            np.where(observed, pooled.y - fitted, 0.0),
            observed,
            loading=loading,
            metric=metric / weights.size,
        )
    ]
    total = signs.size
    jacobian, whole = np.eye(total), np.eye(total)
    unread: list[Unread] = []
    outcome = _score_outcomes(pooled, weights, loadings, arm, loading, observed)
    for index, item in enumerate(loadings):
        own = slice(3 * index + 1, 3 * index + 3)
        jacobian[own, own] = item.jacobian
        pieces.append(
            ScorePiece(
                item.phi[:, None, :],
                weights[:, None],
                item.slope[:, None],
                item.residual[:, None],
                pooled_covariance(item.residual[:, None], active, weights),
                item.sign * whole[:, own],
            )
        )
        # The risk rows load on no such direction: :func:`_withhold_silent_risks` reads them.
        unread.extend(
            entry._replace(read=whole[:, own] @ entry.read, whole=whole[:, own] @ entry.whole)
            for entry in empty_cells(item.phi, positive, arm, (1.0, 0.0))
        )
    # The plug-in terms of two scores are correlated, so they enter as one piece.
    plug_in = np.column_stack([item.plug_in for item in loadings])
    if pair is not None:
        # A column of its own: read from the other two, it would lose its digits when the scores
        # nearly agree.
        plug_in = np.column_stack([plug_in, pair.plug_in / pair.size])
    # The correction drops a direction whose variance is small beside the largest, so each term
    # enters at its own size.
    peaks = np.max(np.abs(plug_in) * active, axis=0)
    peaks = np.where(peaks > 0.0, peaks, 1.0)
    plug_in, reads = plug_in / peaks, whole[:, ::3] * peaks
    terms = plug_in.shape[1]
    pieces.append(
        ScorePiece(
            np.broadcast_to(np.eye(terms), (weights.size, terms, terms)),
            np.repeat(weights[:, None], terms, axis=1),
            np.ones_like(plug_in),
            plug_in,
            pooled_covariance(plug_in, np.repeat(active, terms, axis=1), weights),
            reads,
        )
    )
    return correct(
        pieces,
        jacobian,
        weights.size,
        unread=tuple(unread),
        outcomes=(outcome,),
        cluster=data.cluster,
        centring=data.weights if data.is_weighted else None,
        cross_fitted=bool(getattr(fit.config, "cross_fit", True)),
        replicates=data.replicates,
    )


def _score_outcomes(
    pooled: PooledFit,
    weights: FloatArray,
    loadings: Sequence[_ScoreLoading],
    arm: FloatArray,
    loading: FloatArray,
    observed: BoolArray,
) -> OutcomeRows:
    """The rows that show the calibrations of :func:`_corrected_scores` their outcome.

    Parameters
    ----------
    pooled, weights, loadings, arm
        As in :func:`_corrected_scores`.
    loading : ndarray
        The ``(3 K, q)`` map from the solved numerators to the equations of the scores.
    observed : ndarray of bool
        ``(n,)`` the outcome-observation mask.

    Returns
    -------
    OutcomeRows
        One block.  The risk columns load on nothing: :class:`_SilentScores` reads them.
    """
    inverse = pooled.weight_t + pooled.weight_r
    solved = (
        pooled.numerators_t * pooled.weight_t[:, None]
        + pooled.numerators_r * pooled.weight_r[:, None]
    ) @ loading.T
    solved[:, ::3] = 0.0
    rows = (weights > 0.0) & (inverse > 0.0) & observed
    parts = np.zeros(solved.shape)
    for index, item in enumerate(loadings):
        own = slice(3 * index + 1, 3 * index + 3)
        for code, slopes in zip((1.0, 0.0), item.slopes, strict=True):
            at = np.flatnonzero(rows & (arm == code))
            found = one_value_parts(item.phi[at], pooled.y[at]) if at.size else None
            if found is not None:
                # The numerators are the design times one factor, which the intercept shows.
                factor = item.sign * weights[at] * inverse[at] * slopes[at, 0]
                parts[at, own] = factor[:, None] * found
    squares = np.where(pooled.weight_t > 0.0, pooled.y - pooled.q_t, pooled.y - pooled.q_r) ** 2
    return outcome_block(
        weights[:, None] * solved,
        weights * inverse,
        pooled.y,
        squares,
        float(np.mean(squares[rows])),
        parts,
        rows,
    )


def _withheld(estimate: ParameterEstimate, status: InferenceStatus) -> ParameterEstimate:
    """``estimate`` without its interval, when ``status`` is stricter than its own."""
    if precedent_status((estimate.inference, status)) != status or estimate.inference == status:
        return estimate
    return replace(
        estimate,
        inference=status,
        design_status=estimate.design_status or estimate.inference,
        reference_df=None,
        deciding_df=None,
        support=experimental_for(estimate.support, status_record(status).reason),
    )


@dataclass(frozen=True)
class _SilentScores:
    """The rows of a score assessment that cells without information withhold.

    Parameters
    ----------
    data : CausalData
        The rows.
    arm : ndarray
        ``(n,)`` as :func:`_corrected_scores` reads it.
    weights : ndarray
        ``(n,)`` weights of mean 1.
    predictions : ndarray
        The ``(n, 2)`` targeted predictions, by arm.
    scores : sequence of ndarray
        The scores.
    loadings : sequence of _ScoreLoading
        What each score's rows read.
    scale : {"difference", "log_ratio"}
        The scale of the scores.
    pair : _PairLoading or None
        The loadings of the paired row.
    bounds : tuple of float or None
        The declared range of a continuous outcome (``q_bounds=``).
    """

    data: Any
    arm: FloatArray
    weights: FloatArray
    predictions: FloatArray
    scores: Sequence[FloatArray]
    loadings: Sequence[_ScoreLoading]
    scale: str
    pair: _PairLoading | None
    bounds: tuple[float, float] | None = None

    @property
    def _binary(self) -> bool:
        return bool(self.data.family == "binomial")

    @property
    def _outcome(self) -> FloatArray:
        return np.asarray(self.data.outcome, dtype=float)

    @property
    def _limits(self) -> tuple[float, float]:
        """The range of the outcome.  A log ratio of a continuous one declares its own from 0."""
        return (0.0, 1.0) if self._binary else self.bounds or (-math.inf, math.inf)

    @property
    def _room(self) -> tuple[FloatArray, FloatArray]:
        informs = np.isfinite(self.arm) & (self.weights > 0.0)
        low, high = self._limits
        reach = high - low
        if not math.isfinite(reach):
            y, w = self._outcome[informs], self.weights[informs]
            middle = np.average(y, weights=w)
            reach = float(np.sqrt(np.average((y - middle) ** 2, weights=w)))
        return outcome_room(self.predictions, reach, low, high)

    def _cells(self, sets: Sequence[FloatArray]) -> SilentCells:
        return silent_cells(sets, self.arm, self.weights > 0.0, self._outcome, binary=self._binary)

    def constant_arm(self) -> bool:
        """Whether an arm has one scored outcome value."""
        from .inference.influence import constant_outcome_cells

        informs = np.isfinite(self.arm) & (self.weights > 0.0)
        return bool(constant_outcome_cells(self._outcome, self.arm, informs))

    def calibration(self, index: int) -> frozenset[float]:
        """The coefficients, 0 or 1, of a score of two values that read a constant cell."""
        from .estimators.tmle import _coefficients_on_constant_cells

        phi = np.column_stack([np.ones(self.weights.size), self.scores[index]])
        return _coefficients_on_constant_cells(
            self._outcome,
            self.arm,
            np.isfinite(self.arm) & (self.weights > 0.0),
            self.weights > 0.0,
            msm=None,
            contrast=SimpleNamespace(design=phi, pair=(1.0, 0.0)),  # type: ignore[arg-type]
        )

    def risk(self, index: int) -> tuple[SilentCells, float]:
        """The silent cells of one score's risk difference, and the bound on its move."""
        item = self.loadings[index]
        cells = self._cells([self.scores[index][:, None]])

        def gap() -> float:
            low, high = self._limits
            return constant_gap(
                self.weights,
                cells.silent,
                self._room,
                self.predictions,
                item.constant,
                scale=self.scale,
                low=low,
                high=high,
            )

        loading = np.column_stack(item.risk)
        return cells, risk_move(self.weights, cells.silent, loading, self._room, gap)

    def paired(self) -> tuple[SilentCells, float]:
        """The same of the difference of two risks, in which the constant cancels."""
        joint = np.column_stack(self.scores)
        cells = self._cells([joint, *(score[:, None] for score in self.scores)])
        assert self.pair is not None
        return cells, risk_move(
            self.weights, cells.silent, np.column_stack(self.pair.risk), self._room
        )


def _withhold_silent_risk(
    estimate: ParameterEstimate, found: tuple[SilentCells, float]
) -> ParameterEstimate:
    """A risk row without its interval, when silent cells can move it by too much of its error."""
    cells, move = found
    if not estimate.supplies_inference or move <= BIAS_SHARE * estimate.std_error:
        return estimate
    return _withheld(
        estimate, FEW_DECIDING_UNITS_STATUS if cells.empty.any() else CONSTANT_ARM_CELL_STATUS
    )


def _score_block(
    name: str, risk_difference: float, curve: FloatArray, beta: FloatArray, calibration: FloatArray
) -> list[tuple[str, float, FloatArray]]:
    return [
        ("risk_difference", risk_difference, curve),
        ("calibration[(intercept)]", float(beta[0]), calibration[:, 0]),
        (f"calibration[{name}]", float(beta[1]), calibration[:, 1]),
    ]
