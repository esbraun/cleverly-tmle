r"""The inverse-weight calibration of a longitudinal TMLE fit (roadmap X132, Part B).

A longitudinal fit divides each follower's clever covariate by a product of per-node factors:
the treatment mechanism at the regimen's arm, the censoring factor, and on data that eliminate
competing causes the competing factor. Each factor is a ratio :math:`\rho(Y, H)` of a label
observed at the node to its fitted law given the history, with :math:`E[\rho \mid H] = 1`
under the fitted law.

**Per-node members.** On the rows at which the estimator divides by a factor, Part A's test
reads the binned moments of :math:`\rho - 1` in groups of the node's score
(:func:`~cleverly.validation._weight_calibration.member`). A deterministic regimen's member
reads the followers assigned one arm; a dynamic regimen's members split by arm; a stochastic
policy node's arm members carry the policy's probability of the arm as a row weight. Two
regimens whose members read the same node, arm, rows and weights share one member, named
canonically. The censoring and competing factors are the same function for every regimen, so
each node has one member on the union of the regimens' rows. An incremental node's tilt
:math:`\delta_A / \sum_k \delta_k g_k` is a ratio whose expectation is one under the fitted
law; its member groups the tilt's denominator (:func:`ratio_member`).

**The cumulative member.** For each regimen, the increments of the unbounded cumulative
inverse weight :math:`M_k = \prod_{j \le k} \rho_j` over the steps (treatment, then censoring,
then competing, node by node), :math:`\Delta_k = M_{k-1}(\rho_k - 1)`, in groups of
:math:`\Omega_k = M_{k-1} \max_y \rho_k(y)`, the largest weight the step can leave. Each
increment has conditional mean zero given the history before its label, and the indicator of
its group is measurable there, so the within-unit cross terms vanish and the null variance is
:math:`\sum M_{k-1}^2 (E[\rho_k^2] - 1)` per group (X132 plan B sec. 2.3). The reference
redraws each step's label from its fitted law, holding :math:`M_{k-1}` and the groups fixed;
it is conservative where the node scores approach 0 or 1.

Every member joins the Bonferroni family of the fit's calibration slopes. On SDR and IPSI the
members read each outer fold's own mechanism on its held-out rows, the score the transform
divided by.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final

import numpy as np
from scipy.stats import chi2

from .._typing import BoolArray, FloatArray, IntArray
from ..data.weighting import REPORTED_DRAW
from ._weight_calibration import (
    _LARGE_CALL_FORM,
    _START_BINS,
    _TIE_TOLERANCE,
    IW_FEW_CLUSTERS,
    IW_FLOOR,
    IW_NOT_PSD,
    IW_SELECTED,
    IW_TOO_FEW,
    InverseWeightCalibration,
    InverseWeightTest,
    Mechanism,
    Reference,
    Role,
    WeightGroup,
    _alpha,
    _wald,
    draw_plan,
    few_effective_clusters,
    fold_key,
    forced_seconds,
    iw_cannot_show,
    iw_stream,
    member,
    redraw_finding,
)

__all__ = [
    "IW_CONTINUOUS_NODE",
    "IW_CUMULATIVE_REDRAW",
    "IW_FOLLOWERS",
    "IW_HELD",
    "IW_LONGITUDINAL_IN_SAMPLE",
    "IW_MIXED_NODE",
    "IW_MTP",
    "IW_NO_CENSORED",
    "IW_NO_COMPETING",
    "IW_NO_LEVELS",
    "IW_SURVIVAL_DRTMLE",
    "IW_TILT_ONE",
    "IW_TRIM",
    "PairBuilder",
    "RatioRows",
    "attach_longitudinal_weights",
    "bernoulli_law",
    "blip_members",
    "blip_weight_reading",
    "cumulative_rows",
    "longitudinal_members",
    "ratio_groups",
    "ratio_member",
]

# ------------------------------------------------------------------ texts

#: R-B5: a learned member on an in-sample fit.
IW_LONGITUDINAL_IN_SAMPLE: Final = (
    "the node's score was fitted on the rows it is read on, so no redraw reference holds; fit "
    "with n_folds > 1"
)

#: R-B6: a continuous dose, or a mixed node on the classifier route.
IW_CONTINUOUS_NODE: Final = (
    "the node's weight is a density ratio, not the probability of an arm; its balance identity "
    "is the ratio_balance check of diagnostics.learners()"
)

#: R-B6: the cumulative member of a regimen through a mixed node on the density route. The
#: node's categorical cells are tested as their own members on every row at risk; its dose part
#: is a density ratio, which the cumulative redraw does not draw.
IW_MIXED_NODE: Final = (
    "a mixed node's dose part is a density ratio, which the cumulative redraw does not draw; "
    "the node's categorical cells are tested as their own members on every row at risk, not "
    "on the regimen's followers, and its doses by the ratio_balance check of "
    "diagnostics.learners()"
)

#: R-B6b: a modified treatment policy on a categorical node.
IW_MTP: Final = (
    "the policy's probability of each arm is read from the fitted mechanism itself, so the "
    "weight is a function of the tested score and no level guarantee holds; its numbers are "
    "descriptive"
)

#: R-B7: a held node, an identity factor.
IW_HELD: Final = "is a held decision, an identity factor with no weight to test"

#: R-B7: a censoring node with no censored unit.
IW_NO_CENSORED: Final = "has no censored unit, so its retention factor is 1"

#: R-B7: a node with no eliminated event.
IW_NO_COMPETING: Final = "has no eliminated event, so its competing factor is 1"

#: A one-node fit with no censoring or competing step: the cumulative member would read the
#: node's own pairs, labels and laws and test the arm members' moment a second time.
IW_ONE_STEP: Final = (
    "has one step, the node's treatment, so it is the arm member's moment and is not tested twice"
)

#: A node whose mechanism stores no per-level probabilities.
IW_NO_LEVELS: Final = "the node's mechanism stores no per-level probabilities to read"

#: R-B11: a tilt whose factors are all equal.
IW_TILT_ONE: Final = "the tilt is 1, so the weight does not depend on this node's propensity"

#: R-B12: SurvivalDRTMLE whose drift correction fluctuates a mechanism.
IW_SURVIVAL_DRTMLE: Final = (
    "The reading is of the initial out-of-fold mechanism, which the drift correction fluctuates."
)

#: Ratio trims (plan B sec. 2.5).
IW_TRIM: Final = (
    "The fit trims its per-node ratios; the members read the factors before the trim, so "
    "where the trim binds the weights the estimator used are not the ones tested."
)

#: The follower-row sentence (plan B sec. 2.1, 2.8).
IW_FOLLOWERS: Final = (
    "Each treatment member reads the regimen's followers, the rows the weight divides on, so a "
    "learner calibrated over every row at risk can fail it on the followers. A node can be "
    "calibrated on its followers and the regimen's cumulative weight still miscalibrated where "
    "the weights are largest; the cumulative member reads that. Neither reads positivity: a "
    "weight can be calibrated and still too large for the estimate to be stable."
)

#: The cumulative reference's sentence (plan B sec. 2.3).
IW_CUMULATIVE_REDRAW: Final = (
    "The cumulative members redraw each step's label from its fitted law, holding the earlier "
    "weight fixed; this is conservative where the node scores approach 0 or 1."
)


# ------------------------------------------------------------------ the general ratio member


@dataclass(frozen=True)
class RatioRows:
    """The rows (or unit-step pairs) one ratio member reads.

    Parameters
    ----------
    label : ndarray
        ``(r,)`` the observed label's column in ``probabilities``.
    probabilities : ndarray
        ``(r, K)`` the fitted law of the label, each row summing to one.
    ratios : ndarray
        ``(r, K)`` the ratio :math:`\\rho` at each label, with
        :math:`\\sum_k p_k \\rho_k = 1` on each row.
    weights : ndarray
        ``(r,)`` the row weight: the observation weight, times the earlier cumulative weight
        :math:`M_{k-1}` on a cumulative member.
    stratifier : ndarray
        ``(r,)`` the value the groups are formed on.
    unit : ndarray
        ``(r,)`` the unit each row belongs to; pairs of one unit are excluded from the
        within-cluster term.
    cluster : ndarray or None
        ``(r,)`` cluster codes, or ``None``.
    clipped : ndarray
        ``(r,)`` whether the estimator's bound moved the cumulative prefix at the row.
    fold : ndarray or None
        ``(r,)`` the cross-fitting fold of each row's unit, which the groups rank the
        stratifier within (:func:`~cleverly.validation._weight_calibration.fold_key`); ``None``
        for a declared or in-sample law.
    """

    label: IntArray
    probabilities: FloatArray
    ratios: FloatArray
    weights: FloatArray
    stratifier: FloatArray
    unit: IntArray
    cluster: IntArray | None
    clipped: BoolArray
    fold: IntArray | None = None

    def subset(self, keep: BoolArray | IntArray) -> RatioRows:
        """These rows at ``keep``."""
        return RatioRows(
            label=self.label[keep],
            probabilities=self.probabilities[keep],
            ratios=self.ratios[keep],
            weights=self.weights[keep],
            stratifier=self.stratifier[keep],
            unit=self.unit[keep],
            cluster=None if self.cluster is None else self.cluster[keep],
            clipped=self.clipped[keep],
            fold=None if self.fold is None else self.fold[keep],
        )

    def in_folds(self, fold: IntArray | None) -> RatioRows:
        """These rows with each row's fold read from ``fold`` by unit (``None`` keeps them
        unfolded)."""
        if fold is None:
            return self
        return replace(self, fold=np.asarray(fold)[self.unit])


def _ratio_parts(rows: RatioRows) -> tuple[FloatArray, FloatArray, FloatArray, BoolArray]:
    """``(rho, variance, count, contradicted)`` per row.

    ``variance`` is :math:`E[\\rho^2] - 1`, ``count`` the row's smallest positive label
    probability. A label the law gives probability 0 contradicts it.
    """
    p = rows.probabilities
    r = np.where(p > 0.0, rows.ratios, 0.0)
    index = np.arange(p.shape[0])
    observed = p[index, rows.label]
    contradicted = observed <= 0.0
    rho = np.where(contradicted, np.inf, r[index, rows.label])
    variance = np.sum(p * r * r, axis=1) - 1.0
    positive = np.where(p > 0.0, p, np.inf)
    count = np.min(positive, axis=1)
    count = np.where(np.isfinite(count), count, 0.0)
    return rho, variance, count, contradicted


def ratio_groups(
    stratifier: FloatArray,
    weights: FloatArray,
    count: FloatArray,
    floor: float = IW_FLOOR,
    fold: IntArray | None = None,
) -> IntArray:
    """Each row's group, ``-1`` when no group forms (X132 plan B sec. 2.3).

    Part A's rule on a general ratio: ten equal-count bins of the stratifier, right-closed,
    with edges at the distinct deciles so ties never split; from the lowest value up, bins
    accumulate until the effective expected count of the less likely label,
    :math:`(\\sum w c)^2 / \\sum w^2 c` with ``c`` each row's smallest label probability,
    reaches ``floor``; a last short run joins the group below it. The rule reads the
    stratifier, weights and laws only, never the labels.

    Parameters
    ----------
    stratifier : ndarray
        ``(r,)`` the value the groups are formed on.
    weights : ndarray
        ``(r,)`` positive row weights.
    count : ndarray
        ``(r,)`` each row's smallest positive label probability.
    floor : float
        The expected-count floor.
    fold : ndarray or None
        ``(r,)`` each row's fold on a cross-fitted law, whose bins rank within the fold
        (:func:`~cleverly.validation._weight_calibration.fold_key`), else ``None``.

    Returns
    -------
    ndarray
        ``(r,)`` group codes ``0, 1, ...`` from the lowest value up, or all ``-1``.
    """
    z = np.asarray(stratifier, dtype=float)
    w = np.asarray(weights, dtype=float)
    c = np.asarray(count, dtype=float)
    out = np.full(z.shape[0], -1, dtype=np.int64)
    if z.size == 0:
        return out
    key = fold_key(z, fold)
    edges = np.unique(np.quantile(key, np.arange(1, _START_BINS) / _START_BINS))
    bins = np.searchsorted(edges, key, side="left")
    size = edges.size + 1
    first = np.bincount(bins, weights=w * c, minlength=size)
    second = np.bincount(bins, weights=w * w * c, minlength=size)
    present = np.flatnonzero(np.bincount(bins, minlength=size))
    closed: list[list[int]] = []
    run: list[int] = []
    totals = np.zeros(2)
    for index in present:
        run.append(int(index))
        totals += (first[index], second[index])
        if totals[1] > 0 and totals[0] ** 2 / totals[1] >= floor:
            closed.append(run)
            run, totals = [], np.zeros(2)
    if run:
        if not closed:
            return out
        closed[-1].extend(run)
    for code, members_ in enumerate(closed):
        out[np.isin(bins, members_)] = code
    return out


def _observed_ratio_moment(name: str, rho: FloatArray, weights: FloatArray, code: IntArray) -> Any:
    """The group moments :math:`\\sum_g w (\\rho - 1)` of the observed labels.

    Called for the observed statistic only; the redraws compute theirs in
    :func:`_ratio_draws`, so a change here moves the statistic and not its reference.
    ``name`` is the member's, for a mutation that targets one member.
    """
    del name
    count = int(code.max()) + 1
    return np.bincount(code, weights=weights * (rho - 1.0), minlength=count)


def _ratio_draws(
    rows: RatioRows,
    code: IntArray,
    variance: FloatArray,
    draws: int,
    rng: np.random.Generator,
) -> FloatArray:
    """The Wald statistic under ``draws`` redraws of each row's label from its law.

    Each draw sets every label afresh from the row's fitted law and recomputes the moments in
    the same groups with the same null variance; the weights (on a cumulative member the
    earlier weight :math:`M_{k-1}`) are held.
    """
    order = np.argsort(code, kind="stable")
    c = code[order]
    starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]])
    p = rows.probabilities[order]
    r = np.where(p > 0.0, rows.ratios[order], 0.0)
    w = rows.weights[order]
    offset = np.bincount(c, weights=w, minlength=int(c.max()) + 1)
    cumulative = np.cumsum(p, axis=1)[:, :-1]
    n, width = p.shape
    scaled = w[:, None] * r
    batch = max(1, (2**28) // (8 * 4 * max(n, 1) * max(width, 1)))
    out = np.empty(draws)
    done = 0
    while done < draws:
        size = min(batch, draws - done)
        u = rng.random((size, n))
        drawn = np.sum(u[:, :, None] >= cumulative[None, :, :], axis=2)
        values = np.take_along_axis(scaled[None, :, :], drawn[:, :, None], axis=2)[:, :, 0]
        moments = np.add.reduceat(values, starts, axis=1) - offset
        out[done : done + size] = np.sum(moments**2 / variance, axis=1)
        done += size
    return out


def ratio_member(
    name: str,
    mechanism: Mechanism,
    level: str,
    role: Role,
    rows: RatioRows,
    *,
    bound: tuple[float, float],
    omission: str | None = None,
    floor: float = IW_FLOOR,
    family: int = 1,
    draws: int | None = None,
    seed: int | None = None,
    work_rows: int | None = None,
    statistics: bool = True,
    node: int | None = None,
) -> InverseWeightTest:
    """The calibration of one general ratio on the rows (or pairs) it reads.

    The moments :math:`M_g = \\sum_g w (\\rho - 1)`, the null variance
    :math:`\\sum_g w^2 (E[\\rho^2] - 1)` plus the within-cluster cross-products of distinct
    units, and Part A's references: the redraw of each label from its law under
    :func:`~cleverly.validation._weight_calibration.draw_plan`'s ``"redraw"``, the chi-square
    otherwise. A row whose observed label has probability 0 falsifies the null with
    certainty; a row whose law is degenerate, or whose weight is not finite, is removed and
    counted in ``boundary``.

    Parameters
    ----------
    name : str
        The member's name, which keys its redraw stream.
    mechanism : str
        The mechanism.
    level : str
        The level's label.
    role : {"estimated", "declared", "collaborative_working_model"}
        The score's role.
    rows : RatioRows
        The rows or pairs.
    bound : tuple of float
        The estimator's bound on the cumulative prefix.
    omission : str or None
        A label-free reason the member is not tested, or ``None``.
    floor : float
        The expected-count floor of the groups.
    family : int
        The Bonferroni family size ``m``.
    draws : int or None
        ``draws=``, as :func:`~cleverly.validation._weight_calibration.member` reads it.
    seed : int or None
        The reading's resolved seed; required when the member redraws.
    work_rows : int or None
        The rows every drawing member redraws, which the cap reads.
    statistics : bool
        ``False`` builds the label-free eligibility and groups only.
    node : int or None
        The node, counted from one, of a per-node member.

    Returns
    -------
    InverseWeightTest
        The member.
    """
    p = rows.probabilities
    rho, variance, count, contradicted = _ratio_parts(rows)
    # A law with one label, or a ratio constant over the labels, carries no variance.
    degenerate = (
        (np.max(p, axis=1) >= 1.0) | ~(variance > 1e-12) if p.size else np.zeros(0, dtype=bool)
    )
    finite_weight = np.isfinite(rows.weights) & (rows.weights > 0.0)
    inside = ~degenerate & finite_weight
    folds = None if rows.fold is None else np.asarray(rows.fold)[inside]
    codes = ratio_groups(rows.stratifier[inside], rows.weights[inside], count[inside], floor, folds)
    formed = codes >= 0
    keep = np.flatnonzero(inside)[formed]
    code = codes[formed]
    clusters = None if rows.cluster is None else np.asarray(rows.cluster)
    reason = omission
    if reason is None and clusters is not None and few_effective_clusters(clusters, rows.weights):
        reason = IW_FEW_CLUSTERS
    if reason is None and keep.size == 0:
        reason = IW_TOO_FEW
    tested = reason is None
    contradictions = int(np.sum(contradicted & finite_weight)) if statistics else 0
    base = InverseWeightTest(
        name=name,
        mechanism=mechanism,
        level=level,
        role=role,
        statistic=float("nan"),
        df=0,
        p_value=float("nan"),
        tested=tested,
        finding=False,
        chi_square_error=float("nan"),
        chi_square_error_null=float("nan"),
        groups=(),
        contradictions=contradictions,
        boundary=int(np.sum(~inside)),
        bound=(float(bound[0]), float(bound[1])),
        clipped_share=float(np.mean(rows.clipped)) if rows.clipped.size else float("nan"),
        omission=reason,
        node=node,
    )
    if keep.size == 0:
        return base
    sub = rows.subset(keep)
    zs, ws = sub.stratifier, sub.weights
    size = int(code.max()) + 1
    mass = np.bincount(code, weights=ws, minlength=size)
    moved = sub.clipped

    def group(g: int, observed: float, moment: float, z: float) -> WeightGroup:
        inside_g = code == g
        return WeightGroup(
            lower=float(zs[inside_g].min()),
            upper=float(zs[inside_g].max()),
            n=int(np.sum(inside_g)),
            expected=float(mass[g]),
            observed=observed,
            moment=moment,
            z=z,
            clipped_share=float(np.mean(moved[inside_g])),
        )

    if not statistics:
        nan = float("nan")
        return replace(base, groups=tuple(group(g, nan, nan, nan) for g in range(size)))
    reference, chosen = draw_plan(
        family, keep.size if work_rows is None else work_rows, draws, clustered=clusters is not None
    )
    rs = rho[keep]
    vs = variance[keep]
    moment = _observed_ratio_moment(name, rs, ws, code)
    diagonal = np.bincount(code, weights=ws * ws * vs, minlength=size)
    covariance = np.diag(diagonal)
    if clusters is not None:
        covariance = covariance + cluster_cross_products(
            ws * (rs - 1.0), code, clusters[keep], sub.unit, size
        )
    own_variance = np.diag(covariance)
    share = mass / mass.sum()
    error = float(np.sum(share * (moment / mass) ** 2))
    error_null = float(np.sum(share * own_variance / mass**2))
    z = np.full(size, np.nan)
    positive = own_variance > 0.0
    z[positive] = moment[positive] / np.sqrt(own_variance[positive])
    observed_sum = np.bincount(code, weights=ws * rs, minlength=size)
    found = tuple(
        group(g, float(observed_sum[g]), float(moment[g]), float(z[g])) for g in range(size)
    )
    statistic, df, psd = _wald(moment, covariance, clustered=clusters is not None)
    if reason == IW_FEW_CLUSTERS:
        statistic, df = float("nan"), 0
    if not psd and reason is None:
        reason = IW_NOT_PSD
    finite = df > 0 and bool(np.isfinite(statistic))
    p_value = float("nan")
    exceeded: int | None = None
    finding = False
    eligible = tested and reason is None
    if reference == "redraw" and finite:
        assert chosen is not None
        if seed is None:
            raise ValueError("the redraw reference needs a resolved seed.")
        drawn = _ratio_draws(sub, code, diagonal, chosen, iw_stream(seed, name))
        edge = statistic - _TIE_TOLERANCE * max(1.0, abs(statistic))
        exceeded = int(np.sum(drawn >= edge))
        p_value = (1 + exceeded) / (chosen + 1)
        finding = eligible and redraw_finding(exceeded, chosen, family)
    elif reference in ("chi_square_clustered", "chi_square_large") and finite:
        if reference == "chi_square_clustered" or _LARGE_CALL_FORM != "no_p_value":
            p_value = float(chi2.sf(statistic, df))
        gated = reference == "chi_square_clustered" or _LARGE_CALL_FORM == "gated"
        finding = eligible and gated and p_value < _alpha() / family
    if contradictions:
        p_value, finding = 0.0, eligible
    return replace(
        base,
        statistic=statistic,
        df=df,
        p_value=p_value,
        finding=bool(finding),
        chi_square_error=error,
        chi_square_error_null=error_null,
        groups=found,
        omission=reason,
        reference=reference,
        draws=chosen if reference == "redraw" else None,
        exceedances=exceeded,
    )


# ------------------------------------------------------------------ reading a fit's scores


class _Scores:
    """The scores the estimator divided by: the out-of-fold mechanism, or on SDR and IPSI
    each outer fold's own mechanism on its held-out rows (plan B sec. 2.5)."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.mechanism = result.mechanism
        folds_ = tuple(getattr(result, "fold_mechanisms", ()) or ())
        self.folds = folds_ if len(folds_) > 1 else ()
        self._held: list[IntArray] = (
            [np.asarray(test) for _, test in result.folds] if self.folds else []
        )

    def _stitch(self, read: Callable[[Any], Any]) -> FloatArray:
        if not self.folds:
            return np.asarray(read(self.mechanism), dtype=float)
        out: FloatArray | None = None
        for fold, held in zip(self.folds, self._held, strict=True):
            values = np.asarray(read(fold.mechanism), dtype=float)
            if out is None:
                out = np.array(values, dtype=float, copy=True)
            out[held] = values[held]
        assert out is not None
        return out

    def arm(self, time: int, label: str) -> FloatArray:
        """``g_t(d_t(H_t) | H_t)`` at the regimen's arm."""
        return self._stitch(lambda m: m.treatment[time - 1][label])

    def matrix(self, time: int) -> FloatArray:
        """``(n, K)`` the node's mechanism at the observed history."""
        return self._stitch(lambda m: m.treatment_observed[time - 1])

    def censoring(self, time: int) -> FloatArray:
        """The censoring factor alone at the observed history."""

        def read(m: Any) -> Any:
            alone = m.censoring_factor_observed
            return alone[time - 1] if alone else m.censoring_observed[time - 1]

        return self._stitch(read)

    def competing(self, time: int) -> FloatArray:
        """The competing factor at the observed history."""
        return self._stitch(lambda m: m.competing_observed[time - 1])


def cluster_cross_products(
    x: FloatArray, code: IntArray, clusters: Any, units: Any, size: int
) -> FloatArray:
    r"""The cross-unit products a clustered cumulative member adds to its model variance.

    ``x`` is each pair's centred term $w(\rho - 1)$ and ``code`` its group. The result is
    $\sum_c S_c S_c^\top - \sum_i U_i U_i^\top$, where $S_c$ sums a cluster's terms by group
    and $U_i$ a unit's: the products of two different units of one cluster. A unit's own
    cross-step products are left out because its steps are martingale differences, and the
    diagonal already carries its model variance.
    """
    _, by_cluster = np.unique(clusters, return_inverse=True)
    sums = np.zeros((int(by_cluster.max()) + 1, size))
    np.add.at(sums, (by_cluster, code), x)
    _, by_unit = np.unique(units, return_inverse=True)
    own = np.zeros((int(by_unit.max()) + 1, size))
    np.add.at(own, (by_unit, code), x)
    return np.asarray(sums.T @ sums - own.T @ own, dtype=float)


# ------------------------------------------------------------------ the members of a fit


@dataclass
class _Spec:
    """One member to build: its key, its regimens, and how to build it."""

    key: tuple[Any, ...]
    regimens: list[str]
    build: Callable[[str, dict[str, Any]], InverseWeightTest]
    naming: Callable[[list[str]], str]
    #: The content of a single-step member (mechanism, indicator, score, weights), so that a
    #: blip projection's identical members of two fits are tested once.
    fingerprint: bytes | None = None


def _regimens_text(labels: Sequence[str]) -> str:
    return ", ".join(sorted(dict.fromkeys(labels)))


def _hash(*arrays: Any) -> bytes:
    """A 128-bit content digest of ``arrays``, each framed by its dtype, shape and length."""
    digest = hashlib.blake2b(digest_size=16)
    for array in arrays:
        values = np.ascontiguousarray(np.asarray(array))
        digest.update(f"{values.dtype.str}{values.shape};".encode())
        digest.update(values.tobytes())
    return digest.digest()


def _fingerprint(mechanism: str, level: str, *arrays: Any) -> bytes:
    """The content key of a single-step member: its mechanism, level, the panel rows it reads,
    and their indicators, scores, weights and clusters."""
    return f"{mechanism}:{level}:".encode() + _hash(*arrays)


def _level(data: Any, time: int, code: int) -> str:
    """The label of level ``code`` at node ``time``, a whole number without its ``.0``."""
    value = data.treatment_levels[time - 1][code]
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def _variant(result: Any) -> str:
    return type(getattr(result, "estimator", None)).__name__


def _collaborative(result: Any) -> bool:
    """Whether ``result`` is a collaborative fit: it carries the selection (R-B4)."""
    return getattr(result, "selection", None) is not None


def _collaborative_suffix(result: Any) -> str:
    """The horizon whose selection a collaborative fit's members read, for their names."""
    config, data = result.config, result.data
    horizons = tuple(getattr(config, "horizons", ()) or ())
    return f" at horizon {max(horizons) if horizons else int(data.n_times)}"


def _plans(result: Any) -> tuple[Any, ...]:
    recipe = getattr(result, "replay_recipe", None)
    plans = tuple(getattr(recipe, "plans", ()) or ())
    if plans:
        return plans
    from ..longitudinal.regimen import resolve_plans

    return tuple(resolve_plans(tuple(result.config.regimens), result.data))


def _mtp_probabilities(plan: Any, time: int, g: FloatArray) -> FloatArray:
    """``(n, K)`` the probability a categorical modified treatment policy sends each row to
    each level, :math:`\\sum_b p_b \\sum_k g_k 1\\{c_b(k) = a\\}`."""
    n, width = g.shape
    out = np.zeros((n, width))
    branches = plan.mtp_assignments[time - 1] if plan.mtp_assignments else None
    if branches is None:
        return out
    for probability, codes in branches:
        mapped = np.clip(np.asarray(codes, dtype=np.int64), 0, width - 1)
        for k in range(min(width, mapped.shape[1])):
            np.add.at(out, (np.arange(n), mapped[:, k]), probability * g[:, k])
    return out


def longitudinal_members(
    result: Any,
    *,
    slopes: int,
    floor: float = IW_FLOOR,
    seed: int | None = None,
    draws: int | None = None,
    statistics: bool = True,
) -> InverseWeightCalibration:
    """Every member of a longitudinal TMLE fit, tested in one family with ``slopes`` slopes.

    Per node, the treatment members of each regimen (split by arm, deduplicated), the tilt of
    an incremental node, the censoring and competing members on the union of the regimens'
    rows; per regimen, the cumulative member. ``SurvivalCTMLE`` prints every member with no
    finding, out of the family (R-B4).

    Parameters
    ----------
    result : LongitudinalResult
        A longitudinal fit the refusals of :mod:`cleverly.validation._weight_refusals` let
        through.
    slopes : int
        The calibration slopes of the fit's longitudinal family.
    floor : float
        The expected-count floor of the groups.
    seed : int or None
        An explicit seed for the redraws, or ``None`` for the fit's.
    draws : int or None
        ``draws=`` of :func:`~cleverly.validation.inverse_weight_calibration`.
    statistics : bool
        ``False`` builds each member's eligibility and groups only.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    collected = _collect(result, floor=floor, prefix="")
    return _finish(
        result,
        [collected],
        slopes=slopes,
        floor=floor,
        seed=seed,
        draws=draws,
        statistics=statistics,
    )


@dataclass
class _Collected:
    """The member specs of one fit, before the family is known."""

    named: list[tuple[str, _Spec]]
    omissions: list[str]
    extra: list[str]
    clustered: bool
    in_sample: bool


def _collect(result: Any, *, floor: float, prefix: str) -> _Collected:
    """Every member spec of one longitudinal fit, each named with ``prefix``."""
    data = result.data
    mechanism = result.mechanism
    config = result.config
    n = int(data.n)
    obs = np.asarray(data.weights, dtype=float)
    cluster = None if data.cluster is None else np.asarray(data.cluster)
    lower, upper = (float(v) for v in (getattr(config, "g_bounds", None) or (0.0, 1.0)))
    bounds = (lower, upper)
    collaborative = _collaborative(result)
    in_sample = int(result.folds.n_folds) <= 1
    learned = IW_SELECTED if collaborative else (IW_LONGITUDINAL_IN_SAMPLE if in_sample else None)
    learned_role: Role = "collaborative_working_model" if collaborative else "estimated"
    # A learned score's groups rank within its unit's cross-fitting fold (fold_key).
    unit_fold = None if in_sample else np.asarray(result.folds.assignment)
    scores = _Scores(result)
    plans = _plans(result)
    omissions: list[str] = []
    specs: dict[tuple[Any, ...], _Spec] = {}
    every = np.arange(n)

    def add(key: tuple[Any, ...], regimen: str, build: Any, naming: Any) -> None:
        spec = specs.get(key)
        if spec is None:
            specs[key] = _Spec(key, [regimen], build, naming, getattr(build, "fingerprint", None))
        elif regimen not in spec.regimens:
            spec.regimens.append(regimen)

    def bernoulli(
        indicator: Any, score: Any, rows: BoolArray, weights: FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, IntArray | None]:
        return (
            np.asarray(indicator, dtype=float)[rows],
            np.asarray(score, dtype=float)[rows],
            weights[rows],
            None if cluster is None else cluster[rows],
        )

    def part_a(
        mechanism_: Mechanism,
        level: str,
        role: Role,
        indicator: Any,
        score: Any,
        rows: BoolArray,
        weights: FloatArray,
        clipped: BoolArray,
        omission: str | None,
        node: int,
    ) -> Callable[[str, dict[str, Any]], InverseWeightTest]:
        d, s, w, c = bernoulli(indicator, score, rows, weights)
        moved = np.asarray(clipped, dtype=bool)[rows]
        f = None if unit_fold is None or role == "declared" else unit_fold[rows]

        def build(name: str, options: dict[str, Any]) -> InverseWeightTest:
            test = member(
                name,
                mechanism_,
                level,
                role,
                d,
                s,
                w,
                c,
                bound=bounds,
                clipped=moved,
                omission=omission,
                floor=floor,
                fold=f,
                **options,
            )
            return replace(test, node=node)

        build.fingerprint = _fingerprint(  # type: ignore[attr-defined]
            mechanism_, level, np.flatnonzero(rows), d, s, w, c if c is not None else ()
        )
        return build

    # The prefix the bound moved, per plan: the share each member prints.
    moved_by_plan: dict[str, BoolArray] = {}
    for plan in plans:
        if plan.has_tilt:
            moved_by_plan[plan.label] = np.zeros((n, int(data.n_times)), dtype=bool)
            continue
        raw, bounded = mechanism.cumulative_with_unbounded(data, plan, bounds)
        moved_by_plan[plan.label] = np.asarray(raw != bounded, dtype=bool)

    cumulative_omission: dict[str, str] = {}

    def block_cumulative(label: str, reason: str) -> None:
        # A categorical map still allows descriptive moments until a factor is missing.
        if cumulative_omission.get(label) in (None, IW_MTP):
            cumulative_omission[label] = reason

    censoring_rows: dict[int, BoolArray] = {}
    censoring_moved: dict[int, BoolArray] = {}
    for t in range(1, int(data.n_times) + 1):
        held = data.is_held_node(t)
        kind = data.node_kind(t)
        known = t in mechanism.known_treatment_nodes
        role: Role = "declared" if known else learned_role
        omission = None if known else learned
        has_cells = False
        if held:
            omissions.append(f"treatment[{t}] {IW_HELD}.")
        elif kind == "mixed":
            has_cells = _mixed_members(result, t, add, part_a, role, omission, obs)
        elif kind == "continuous":
            omissions.append(f"treatment[{t}]: {IW_CONTINUOUS_NODE}.")
        for plan in plans:
            masks = plan.masks(data)
            at_risk = np.asarray(masks.at_risk(t), dtype=bool) & (obs > 0)
            through = (
                np.asarray(masks.uncensored[:, t - 1], dtype=bool)
                & np.asarray(masks.followed[:, t], dtype=bool)
                & np.asarray(masks.event_free[:, t - 1], dtype=bool)
                & (obs > 0)
            )
            moved = moved_by_plan[plan.label][:, t - 1]
            if data.censoring_names and not collaborative:
                censoring_rows[t] = censoring_rows.get(t, np.zeros(n, dtype=bool)) | through
                censoring_moved[t] = censoring_moved.get(t, np.zeros(n, dtype=bool)) | (
                    moved & through
                )
            if held:
                continue
            label = plan.label
            if kind != "categorical":
                block_cumulative(label, IW_MIXED_NODE if has_cells else IW_CONTINUOUS_NODE)
                continue
            if plan.is_tilt_node(t):
                factors = np.asarray(plan.tilt_factors(t), dtype=float)
                # An exact identity also drops out of cumulative_rows. A nearly
                # constant tilt still needs its matrix for that product.
                if np.ptp(factors) == 0.0:
                    omissions.append(f"treatment[{t}] tilt ({label}): {IW_TILT_ONE}.")
                    continue
                g = scores.matrix(t)
                if g.ndim != 2 or g.shape[1] == 0:
                    block_cumulative(label, IW_NO_LEVELS)
                    continue
                if np.allclose(factors, factors[0]):
                    omissions.append(f"treatment[{t}] tilt ({label}): {IW_TILT_ONE}.")
                    continue
                present = at_risk & np.asarray(data.node_present(t), dtype=bool)
                codes = np.nan_to_num(data.node_codes(t), nan=0.0).astype(np.int64)
                denominator = g @ factors
                ratios = factors[None, :] / denominator[:, None]
                rows_ = RatioRows(
                    label=np.clip(codes, 0, g.shape[1] - 1)[present],
                    probabilities=g[present],
                    ratios=ratios[present],
                    weights=obs[present],
                    stratifier=denominator[present],
                    unit=every[present],
                    cluster=None if cluster is None else cluster[present],
                    clipped=np.zeros(int(present.sum()), dtype=bool),
                ).in_folds(None if role == "declared" else unit_fold)

                def build_tilt(
                    name: str,
                    options: dict[str, Any],
                    rows_: RatioRows = rows_,
                    role: Role = role,
                    omission: str | None = omission,
                    t: int = t,
                ) -> InverseWeightTest:
                    return ratio_member(
                        name,
                        "propensity",
                        "tilt",
                        role,
                        rows_,
                        bound=bounds,
                        omission=omission,
                        floor=floor,
                        node=t,
                        **options,
                    )

                key: tuple[Any, ...] = ("tilt", t, _hash(present, factors))
                add(
                    key,
                    label,
                    build_tilt,
                    lambda labels, t=t: f"treatment[{t}] tilt ({_regimens_text(labels)})",
                )
                continue
            if plan.is_policy_node(t) or plan.is_mtp_node(t):
                g = scores.matrix(t)
                if g.ndim != 2 or g.shape[1] == 0:
                    block_cumulative(label, IW_NO_LEVELS)
                    continue
                mtp = plan.is_mtp_node(t)
                q = _mtp_probabilities(plan, t, g) if mtp else np.asarray(plan.policy_at(t))
                if mtp:
                    cumulative_omission.setdefault(label, IW_MTP)
                codes = np.nan_to_num(data.node_codes(t), nan=0.0).astype(np.int64)
                for arm in range(g.shape[1]):
                    rows = at_risk & (q[:, arm] > 0.0)
                    if not rows.any():
                        continue
                    arm_label = _level(data, t, arm)
                    build = part_a(
                        "propensity",
                        arm_label,
                        role,
                        codes == arm,
                        g[:, arm],
                        rows,
                        obs * q[:, arm],
                        moved,
                        IW_MTP if mtp else omission,
                        t,
                    )
                    key = ("policy", t, arm, _hash(rows, q[:, arm]))
                    add(
                        key,
                        label,
                        build,
                        lambda labels, t=t, a=arm_label: (
                            f"treatment[{t}] arm {a} ({_regimens_text(labels)})"
                        ),
                    )
                continue
            assigned = np.nan_to_num(np.asarray(plan.arm(t), dtype=float), nan=-1.0)
            score = scores.arm(t, label)
            codes = np.nan_to_num(data.node_codes(t), nan=-2.0)
            for arm in np.unique(assigned[at_risk]):
                if arm < 0:
                    continue
                rows = at_risk & (assigned == arm)
                arm_label = _level(data, t, int(arm))
                build = part_a(
                    "propensity",
                    arm_label,
                    role,
                    codes == arm,
                    score,
                    rows,
                    obs,
                    moved,
                    omission,
                    t,
                )
                key = ("arm", t, int(arm), _hash(rows, score[rows]))
                add(
                    key,
                    label,
                    build,
                    lambda labels, t=t, a=arm_label: (
                        f"treatment[{t}] arm {a} ({_regimens_text(labels)})"
                    ),
                )
        if data.censoring_names:
            if t in mechanism.no_censoring_nodes:
                omissions.append(f"censoring[{t}] {IW_NO_CENSORED}.")
            elif collaborative:
                for plan in plans:
                    masks = plan.masks(data)
                    through = (
                        np.asarray(masks.uncensored[:, t - 1], dtype=bool)
                        & np.asarray(masks.followed[:, t], dtype=bool)
                        & np.asarray(masks.event_free[:, t - 1], dtype=bool)
                        & (obs > 0)
                    )
                    build = part_a(
                        "censoring",
                        "retained",
                        learned_role,
                        np.asarray(data.censoring_target[:, t - 1], dtype=float),
                        np.asarray(mechanism.censoring[t - 1][plan.label], dtype=float),
                        through,
                        obs,
                        moved_by_plan[plan.label][:, t - 1],
                        IW_SELECTED,
                        t,
                    )
                    add(
                        ("censoring", t, plan.label),
                        plan.label,
                        build,
                        lambda labels, t=t: f"censoring[{t}] ({_regimens_text(labels)})",
                    )
            elif t in censoring_rows:
                ckn = t in mechanism.known_censoring_nodes
                build = part_a(
                    "censoring",
                    "retained",
                    "declared" if ckn else learned_role,
                    np.nan_to_num(np.asarray(data.censoring_target[:, t - 1], dtype=float)),
                    scores.censoring(t),
                    censoring_rows[t],
                    obs,
                    censoring_moved[t],
                    None if ckn else learned,
                    t,
                )
                add(("censoring", t), "", build, lambda labels, t=t: f"censoring[{t}] retention")
        # The competing factor multiplies the weight whether or not the node's censoring is
        # constant (an eliminating fit with no loss to follow-up), so its member is read
        # outside the censoring branch.
        if (
            not collaborative
            and t in censoring_rows
            and bool(getattr(data, "eliminated", ()))
            and data.retained is not None
        ):
            if t in mechanism.no_competing_nodes:
                omissions.append(f"competing[{t}] {IW_NO_COMPETING}.")
            elif t <= len(mechanism.competing_observed):
                passed = censoring_rows[t] & np.asarray(data.retained[:, t - 1], dtype=bool)
                build = part_a(
                    "competing",
                    "no competing event",
                    learned_role,
                    np.nan_to_num(np.asarray(data.uncensored[:, t - 1], dtype=float)),
                    scores.competing(t),
                    passed,
                    obs,
                    censoring_moved[t] & passed,
                    learned,
                    t,
                )
                add(
                    ("competing", t),
                    "",
                    build,
                    lambda labels, t=t: f"competing[{t}] retention",
                )

    one_step = (
        int(data.n_times) == 1
        and (not data.censoring_names or 1 in mechanism.no_censoring_nodes)
        and not (
            getattr(data, "eliminated", ())
            and data.retained is not None
            and 1 not in mechanism.no_competing_nodes
            and len(mechanism.competing_observed) >= 1
        )
    )
    for plan in plans:
        if one_step:
            reason = (
                IW_ONE_STEP
                if data.node_kind(1) == "categorical"
                else cumulative_omission[plan.label]
            )
            omissions.append(f"cumulative ({plan.label}) {reason}.")
            continue
        build = _cumulative_builder(
            result,
            plan,
            scores,
            moved_by_plan[plan.label],
            bounds=bounds,
            floor=floor,
            collaborative=collaborative,
            learned=learned,
            learned_role=learned_role,
            omission=cumulative_omission.get(plan.label),
        )
        add(
            ("cumulative", plan.label),
            plan.label,
            build,
            lambda labels: f"cumulative ({_regimens_text(labels)})",
        )

    suffix = _collaborative_suffix(result) if collaborative else ""
    named = [(prefix + spec.naming(spec.regimens) + suffix, spec) for spec in specs.values()]
    extra: list[str] = []
    # With every mechanism declared the correction fluctuates the hazard alone.
    if _variant(result) == "SurvivalDRTMLE" and any(
        {"D_R", "D_A"} & set(record.curve_terms) for record in (result.drift or {}).values()
    ):
        extra.append(IW_SURVIVAL_DRTMLE)
    if mechanism.ratio_trims:
        extra.append(IW_TRIM)
    if obs.size and not np.allclose(obs, obs[0]):
        from ._weight_calibration import IW_WEIGHTED

        extra.append(IW_WEIGHTED)
    return _Collected(
        named=named,
        omissions=[prefix + text for text in omissions],
        extra=extra,
        clustered=cluster is not None,
        in_sample=in_sample,
    )


def _finish(
    result: Any,
    parts: Sequence[_Collected],
    *,
    slopes: int,
    floor: float,
    seed: int | None,
    draws: int | None,
    statistics: bool,
) -> InverseWeightCalibration:
    """One family over the members of ``parts`` and ``slopes`` slopes."""
    from ..utils.random import resolve_assessment_seed
    from .nuisance import CALIBRATION_FAMILY_ALPHA

    named: list[tuple[str, _Spec]] = []
    seen: set[bytes] = set()
    for part in parts:
        for name, spec in part.named:
            if spec.fingerprint is not None:
                if spec.fingerprint in seen:
                    continue
                seen.add(spec.fingerprint)
            named.append((name, spec))
    omissions = [text for part in parts for text in part.omissions]
    clustered = any(part.clustered for part in parts)
    in_sample = all(part.in_sample for part in parts)

    eligible = [spec.build(name, {"statistics": False}) for name, spec in named]
    family = slopes + sum(test.tested for test in eligible)
    work_rows = (
        0
        if clustered
        else sum(
            sum(group.n for group in test.groups)
            for test in eligible
            if test.groups and test.omission != IW_FEW_CLUSTERS
        )
    )
    reference: Reference | None = None
    chosen: int | None = None
    root: int | None = None
    if statistics:
        reference, chosen = draw_plan(family, work_rows, draws, clustered=clustered)
        if reference == "redraw" and work_rows > 0:
            root = resolve_assessment_seed(result, seed)
        options = {"family": family, "draws": draws, "seed": root, "work_rows": work_rows}
        tests = tuple(spec.build(name, dict(options)) for name, spec in named)
    else:
        tests = tuple(eligible)
    extra: list[str] = [IW_FOLLOWERS]
    if any(test.mechanism == "cumulative" for test in tests):
        extra.append(IW_CUMULATIVE_REDRAW)
    from ._weight_calibration import IW_CLIPPED, IW_WEIGHTED

    pooled = [text for part in parts for text in part.extra]
    for text in (IW_SURVIVAL_DRTMLE, IW_TRIM):
        if text in pooled:
            extra.append(text)
    if any(test.clipped_share > 0.0 for test in tests):
        extra.append(IW_CLIPPED)
    if IW_WEIGHTED in pooled:
        extra.append(IW_WEIGHTED)
    seconds = forced_seconds(family, work_rows) if reference == "chi_square_large" else None
    return InverseWeightCalibration(
        tests=tests,
        omissions=tuple(omissions),
        n_repeats=int(getattr(result, "n_repeats", 1)),
        reported_repeat=REPORTED_DRAW,
        evaluation="in_sample" if in_sample else "out_of_fold",
        floor=float(floor),
        cannot_show=(*iw_cannot_show((reference,), seconds=seconds, functions=False), *extra),
        family_size=family,
        alpha=CALIBRATION_FAMILY_ALPHA,
        reference=reference,
        draws=chosen if reference == "redraw" else None,
        seed=root,
        backend=result.data.backend,
    )


def blip_members(
    result: Any,
    *,
    slopes: int,
    floor: float = IW_FLOOR,
    seed: int | None = None,
    draws: int | None = None,
    statistics: bool = True,
) -> InverseWeightCalibration:
    """Every member of a blip projection, tested in one family with ``slopes`` slopes.

    Each node fit is a longitudinal fit with its own mechanism, so its members are built as
    :func:`longitudinal_members` builds them, named with the node. The projection also divides
    by the pre-node retention ``1 / pi_bar_{t-1}``, fitted on the full panel: its censoring
    (and competing) factors before the last node are members of their own, with the cumulative
    member over those steps (plan B sec. 1.1 item 6).

    Parameters
    ----------
    result : BlipProjectionResult
        The projection.
    slopes : int
        The calibration slopes of the node fits.
    floor : float
        The expected-count floor of the groups.
    seed : int or None
        An explicit seed for the redraws, or ``None`` for the fit's.
    draws : int or None
        ``draws=`` of :func:`~cleverly.validation.inverse_weight_calibration`.
    statistics : bool
        ``False`` builds each member's eligibility and groups only.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    parts = [
        _collect(fit, floor=floor, prefix=f"node {declared.time}: ")
        for declared, fit in zip(result.config.nodes, result._node_fits, strict=True)
    ]
    retention = _retention_collect(result, floor=floor)
    if retention is not None:
        parts.append(retention)
    return _finish(
        result,
        parts,
        slopes=slopes,
        floor=floor,
        seed=seed,
        draws=draws,
        statistics=statistics,
    )


def blip_weight_reading(
    result: Any, *, seed: int | None = None, draws: int | None = None
) -> InverseWeightCalibration:
    """A blip projection's reading, filed on the result so that every caller shares it.

    ``learners()``'s calibration check and :func:`inverse_weight_calibration` with no seed
    print the same redraw p-values, on an unseeded fit too.

    Parameters
    ----------
    result : BlipProjectionResult
        The projection.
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
    from ._learner_families import blip_calibration_reports

    def compute() -> InverseWeightCalibration:
        tested, _, _ = blip_calibration_reports(result)
        return blip_members(result, slopes=len(tested), seed=seed, draws=draws)

    return _cached(result, "diagnostics.blip_weight_calibration", (seed, draws), {}, compute)


def _retention_collect(result: Any, *, floor: float) -> _Collected | None:
    """The pre-node retention of a blip projection: per step, and cumulative."""
    retention = getattr(result, "retention", None)
    if retention is None or retention.factors.shape[1] == 0:
        return None
    data = result.data
    obs = np.asarray(data.weights, dtype=float)
    cluster = None if data.cluster is None else np.asarray(data.cluster)
    lower = float((getattr(result.config, "g_bounds", None) or (0.0, 1.0))[0])
    bounds = (lower, 1.0)
    in_sample = int(result.folds.n_folds) <= 1
    learned = IW_LONGITUDINAL_IN_SAMPLE if in_sample else None
    unit_fold = None if in_sample else np.asarray(result.folds.assignment)
    factors = np.asarray(retention.factors, dtype=float)
    competing = None if retention.competing is None else np.asarray(retention.competing)
    with np.errstate(divide="ignore", invalid="ignore"):
        alone = (
            factors
            if competing is None
            else np.where(competing > 0.0, factors / np.where(competing > 0.0, competing, 1.0), 1.0)
        )
    moved = np.asarray(np.cumprod(factors, axis=1) != retention.cumulative, dtype=bool)
    known = set(retention.known_nodes)
    constant = set(retention.constant_nodes)
    eliminated = bool(getattr(data, "eliminated", ())) and data.retained is not None
    pairs = PairBuilder(obs, cluster, moved)
    named: list[tuple[str, _Spec]] = []
    omissions: list[str] = []
    any_learned = False

    def single(
        mechanism_: Mechanism,
        level: str,
        role: Role,
        indicator: FloatArray,
        score: FloatArray,
        rows: BoolArray,
        clipped: BoolArray,
        omission: str | None,
        node: int,
    ) -> Callable[[str, dict[str, Any]], InverseWeightTest]:
        def build(name: str, options: dict[str, Any]) -> InverseWeightTest:
            test = member(
                name,
                mechanism_,
                level,
                role,
                indicator[rows],
                score[rows],
                obs[rows],
                None if cluster is None else cluster[rows],
                bound=bounds,
                clipped=clipped[rows],
                omission=omission,
                floor=floor,
                fold=None if unit_fold is None or role == "declared" else unit_fold[rows],
                **options,
            )
            return replace(test, node=node)

        build.fingerprint = _fingerprint(  # type: ignore[attr-defined]
            mechanism_,
            level,
            np.flatnonzero(rows),
            indicator[rows],
            score[rows],
            obs[rows],
            () if cluster is None else cluster[rows],
        )
        return build

    for t in range(1, factors.shape[1] + 1):
        at_risk = np.asarray(
            data.uncensored_through(t - 1) & data.event_free_through(t - 1), dtype=bool
        ) & (obs > 0)
        declared = t in known
        role: Role = "declared" if declared else "estimated"
        omission = None if declared else learned
        if data.censoring_names:
            score = np.nan_to_num(alone[:, t - 1], nan=1.0)
            labels = np.nan_to_num(np.asarray(data.censoring_target[:, t - 1], dtype=float))
            if t in constant and np.all(score[at_risk] >= 1.0):
                omissions.append(f"pre-node censoring[{t}] {IW_NO_CENSORED}.")
            else:
                any_learned = any_learned or not declared
                build = single(
                    "censoring", "retained", role, labels, score, at_risk, moved[:, t - 1],
                    omission, t,
                )  # fmt: skip
                named.append(
                    (
                        f"pre-node censoring[{t}] retention",
                        _Spec(("pre", t), [""], build, str, getattr(build, "fingerprint", None)),
                    )
                )
                p, r = bernoulli_law(score)
                pairs.step(at_risk, labels.astype(np.int64), p, r, t)
        if eliminated and competing is not None:
            passed = at_risk & np.asarray(data.retained[:, t - 1], dtype=bool)
            score = np.nan_to_num(competing[:, t - 1], nan=1.0)
            labels = np.nan_to_num(np.asarray(data.uncensored[:, t - 1], dtype=float))
            if np.all(score[passed] >= 1.0):
                omissions.append(f"pre-node competing[{t}] {IW_NO_COMPETING}.")
            else:
                any_learned = True
                build = single(
                    "competing", "no competing event", "estimated", labels, score, passed,
                    moved[:, t - 1] & passed, learned, t,
                )  # fmt: skip
                named.append(
                    (
                        f"pre-node competing[{t}] retention",
                        _Spec(("pre-c", t), [""], build, str, getattr(build, "fingerprint", None)),
                    )
                )
                p, r = bernoulli_law(score)
                pairs.step(passed, labels.astype(np.int64), p, r, t)
    steps = len(named)
    if steps > 1:
        # One step's cumulative member is that step's member.
        rows_ = pairs.rows().in_folds(unit_fold if any_learned else None)
        role_c: Role = "estimated" if any_learned else "declared"
        reason = learned if any_learned else None

        def cumulative(name: str, options: dict[str, Any]) -> InverseWeightTest:
            return ratio_member(
                name, "cumulative", "retained", role_c, rows_, bound=bounds, omission=reason,
                floor=floor, **options,
            )  # fmt: skip

        named.append(("pre-node cumulative retention", _Spec(("pre-cum",), [""], cumulative, str)))
    extra: list[str] = []
    if obs.size and not np.allclose(obs, obs[0]):
        from ._weight_calibration import IW_WEIGHTED

        extra.append(IW_WEIGHTED)
    return _Collected(
        named=named,
        omissions=omissions,
        extra=extra,
        clustered=cluster is not None,
        in_sample=in_sample,
    )


def _mixed_members(
    result: Any,
    time: int,
    add: Callable[..., None],
    part_a: Callable[..., Callable[[str, dict[str, Any]], InverseWeightTest]],
    role: Role,
    omission: str | None,
    obs: FloatArray,
) -> bool:
    r"""A mixed node on the density route: one member per observed cell of its categorical
    factor :math:`g_C(c \mid H_t)`, which the bounded denominator divides by (R-B6). The
    classifier route fits no such factor; the node's doses are the ratio checks'."""
    from ._learner_longitudinal import _at_risk, _mixed_factor

    data = result.data
    rows = _at_risk(data, time)
    factor = _mixed_factor(result, time, rows, f"treatment[{time}]", None)
    if factor.probabilities is None or factor.labels is None:
        return False
    probabilities = np.asarray(factor.probabilities, dtype=float)
    labels = np.asarray(factor.labels)
    nothing = np.zeros(data.n, dtype=bool)
    for cell in range(probabilities.shape[1]):
        build = part_a(
            "propensity",
            f"cell {cell}",
            role,
            labels == cell,
            probabilities[:, cell],
            rows & (obs > 0),
            obs,
            nothing,
            omission,
            time,
        )
        add(
            ("cell", time, cell),
            "",
            build,
            lambda labels_, t=time, c=cell: f"treatment[{t}] cell {c}",
        )
    return probabilities.shape[1] > 0


def bernoulli_law(score: FloatArray) -> tuple[FloatArray, FloatArray]:
    """``(probabilities, ratios)`` of the ratio ``D / s``: labels ``(0, 1)`` with laws
    ``(1 - s, s)`` and ratios ``(0, 1 / s)``.

    Parameters
    ----------
    score : ndarray
        ``(n,)`` the score.

    Returns
    -------
    tuple of ndarray
        Two ``(n, 2)`` arrays.
    """
    s = np.asarray(score, dtype=float)
    p = np.column_stack([1.0 - s, s])
    with np.errstate(divide="ignore"):
        r = np.column_stack([np.zeros_like(s), np.where(s > 0.0, 1.0 / s, np.inf)])
    return p, r


class PairBuilder:
    r"""The unit-step pairs of a cumulative member, built step by step in time order.

    Each :meth:`step` adds the pairs of the units that reach it, with weight
    :math:`w M_{k-1}` and stratifier :math:`\Omega = M_{k-1} \max_y \rho(y)`, and then
    multiplies each unit's running weight by its observed ratio.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` observation weights.
    cluster : ndarray or None
        ``(n,)`` cluster codes, or ``None``.
    moved : ndarray
        ``(n, T)`` whether the bound moved each unit's cumulative prefix at each node.
    """

    def __init__(self, weights: FloatArray, cluster: IntArray | None, moved: BoolArray) -> None:
        self.obs = np.asarray(weights, dtype=float)
        self.cluster = cluster
        self.moved = moved
        self.running = np.ones(self.obs.size)
        self.width = 2
        self.parts: dict[str, list[Any]] = {
            key: [] for key in ("label", "p", "r", "w", "z", "unit", "cluster", "clipped")
        }

    def step(self, rows: BoolArray, label: IntArray, p: FloatArray, r: FloatArray, t: int) -> None:
        """Add the pairs of one step.

        Parameters
        ----------
        rows : ndarray
            ``(n,)`` the units that reach the step.
        label : ndarray
            ``(n,)`` each unit's observed label column.
        p : ndarray
            ``(n, K)`` the step's fitted laws.
        r : ndarray
            ``(n, K)`` the step's ratios.
        t : int
            The node, counted from one.
        """
        index = np.flatnonzero(rows)
        if index.size == 0:
            return
        earlier = self.running[index]
        pr, rr = p[index], r[index]
        labels = np.asarray(label)[index]
        top = np.max(np.where(pr > 0.0, rr, 0.0), axis=1)
        self.parts["label"].append(labels)
        self.parts["p"].append(pr)
        self.parts["r"].append(rr)
        self.parts["w"].append(self.obs[index] * earlier)
        self.parts["z"].append(earlier * top)
        self.parts["unit"].append(index)
        self.parts["cluster"].append(None if self.cluster is None else self.cluster[index])
        self.parts["clipped"].append(self.moved[index, t - 1])
        self.width = max(self.width, pr.shape[1])
        observed = pr[np.arange(index.size), labels]
        rho = np.where(observed > 0.0, rr[np.arange(index.size), labels], np.inf)
        updated = self.running.copy()
        updated[index] = earlier * rho
        self.running = updated

    def rows(self) -> RatioRows:
        """The pairs, in the order the steps added them.

        Returns
        -------
        RatioRows
            The pairs.
        """
        width = self.width

        def padded(blocks: list[FloatArray]) -> FloatArray:
            if not blocks:
                return np.zeros((0, width))
            return np.vstack([np.pad(b, ((0, 0), (0, width - b.shape[1]))) for b in blocks])

        def joined(key: str, dtype: Any) -> Any:
            values = self.parts[key]
            return np.concatenate(values).astype(dtype) if values else np.zeros(0, dtype=dtype)

        return RatioRows(
            label=joined("label", np.int64),
            probabilities=padded(self.parts["p"]),
            ratios=padded(self.parts["r"]),
            weights=joined("w", float),
            stratifier=joined("z", float),
            unit=joined("unit", np.int64),
            cluster=None if self.cluster is None else joined("cluster", np.int64),
            clipped=joined("clipped", bool),
        )


def cumulative_rows(
    result: Any, plan: Any, scores: Any = None, moved: BoolArray | None = None
) -> tuple[RatioRows, Role, bool]:
    """The unit-step pairs of a regimen's cumulative member (plan B sec. 2.3).

    Steps run in time order: at node ``t`` the treatment step, then the censoring step, then
    the competing step. A pair is a unit at a step it reaches; its weight is the observation
    weight times :math:`M_{k-1}`, the product of the unit's earlier ratios, and its stratifier
    :math:`\\Omega = M_{k-1} \\max_y \\rho(y)`.

    Parameters
    ----------
    result : LongitudinalResult
        The fit.
    plan : Plan
        The regimen's resolved plan.
    scores : object or None
        The fit's score reader; ``None`` builds one.
    moved : ndarray or None
        ``(n, T)`` whether the bound moved each prefix; ``None`` reads none.

    Returns
    -------
    tuple
        ``(rows, role, declared)``: the pairs; ``"declared"`` when every step's factor is
        declared, else ``"estimated"``; and whether any learned step was read.
    """
    data = result.data
    mechanism = result.mechanism
    collaborative = _collaborative(result)
    reader = _Scores(result) if scores is None else scores
    n = int(data.n)
    obs = np.asarray(data.weights, dtype=float)
    cluster = None if data.cluster is None else np.asarray(data.cluster)
    masks = plan.masks(data)
    any_learned = False
    shift = np.zeros((n, int(data.n_times)), dtype=bool) if moved is None else moved
    pairs = PairBuilder(obs, cluster, shift)
    step = pairs.step
    binary = bernoulli_law

    for t in range(1, int(data.n_times) + 1):
        at_risk = np.asarray(masks.at_risk(t), dtype=bool) & (obs > 0)
        if not data.is_held_node(t):
            known = t in mechanism.known_treatment_nodes
            any_learned = any_learned or not known
            codes = np.nan_to_num(data.node_codes(t), nan=0.0).astype(np.int64)
            if plan.is_tilt_node(t) and np.ptp(np.asarray(plan.tilt_factors(t))) == 0.0:
                # A tilt of 1 is an identity factor (R-B11).
                pass
            elif plan.is_tilt_node(t) or plan.is_policy_node(t) or plan.is_mtp_node(t):
                g = reader.matrix(t)
                codes = np.clip(codes, 0, g.shape[1] - 1)
                if plan.is_tilt_node(t):
                    factors = np.asarray(plan.tilt_factors(t), dtype=float)
                    r = factors[None, :] / (g @ factors)[:, None]
                else:
                    q = (
                        _mtp_probabilities(plan, t, g)
                        if plan.is_mtp_node(t)
                        else np.asarray(plan.policy_at(t), dtype=float)
                    )
                    with np.errstate(divide="ignore", invalid="ignore"):
                        r = np.where(g > 0.0, q / np.where(g > 0.0, g, 1.0), 0.0)
                present = at_risk & np.asarray(data.node_present(t), dtype=bool)
                step(present, codes, g, r, t)
            else:
                assigned = np.nan_to_num(np.asarray(plan.arm(t), dtype=float), nan=-1.0)
                observed = np.nan_to_num(data.node_codes(t), nan=-2.0)
                p, r = binary(reader.arm(t, plan.label))
                step(at_risk, (observed == assigned).astype(np.int64), p, r, t)
        if data.censoring_names:
            through = (
                np.asarray(masks.uncensored[:, t - 1], dtype=bool)
                & np.asarray(masks.followed[:, t], dtype=bool)
                & np.asarray(masks.event_free[:, t - 1], dtype=bool)
                & (obs > 0)
            )
            if t not in mechanism.no_censoring_nodes:
                if collaborative:
                    c = np.asarray(mechanism.censoring[t - 1][plan.label], dtype=float)
                else:
                    c = reader.censoring(t)
                any_learned = any_learned or t not in mechanism.known_censoring_nodes
                labels = np.nan_to_num(np.asarray(data.censoring_target[:, t - 1], dtype=float))
                p, r = binary(c)
                step(through, labels.astype(np.int64), p, r, t)
            # The competing step stays when censoring is constant at the node: the competing
            # factor still multiplies the weight.
            if (
                getattr(data, "eliminated", ())
                and data.retained is not None
                and t not in mechanism.no_competing_nodes
                and t <= len(mechanism.competing_observed)
            ):
                passed = through & np.asarray(data.retained[:, t - 1], dtype=bool)
                labels = np.nan_to_num(np.asarray(data.uncensored[:, t - 1], dtype=float))
                p, r = binary(reader.competing(t))
                step(passed, labels.astype(np.int64), p, r, t)
                any_learned = True

    rows_ = pairs.rows()
    role: Role = "estimated" if any_learned else "declared"
    return rows_, role, any_learned


def _cumulative_builder(
    result: Any,
    plan: Any,
    scores: _Scores,
    moved: BoolArray,
    *,
    bounds: tuple[float, float],
    floor: float,
    collaborative: bool,
    learned: str | None,
    learned_role: Role,
    omission: str | None,
) -> Callable[[str, dict[str, Any]], InverseWeightTest]:
    cache: dict[str, Any] = {}

    def build(name: str, options: dict[str, Any]) -> InverseWeightTest:
        if omission is not None and omission != IW_MTP:
            empty = RatioRows(
                label=np.zeros(0, dtype=np.int64),
                probabilities=np.zeros((0, 2)),
                ratios=np.zeros((0, 2)),
                weights=np.zeros(0),
                stratifier=np.zeros(0),
                unit=np.zeros(0, dtype=np.int64),
                cluster=None,
                clipped=np.zeros(0, dtype=bool),
            )
            return ratio_member(
                name, "cumulative", plan.label, learned_role, empty, bound=bounds,
                omission=omission, floor=floor, **options,
            )  # fmt: skip
        if "rows" not in cache:
            rows_, role, any_learned = cumulative_rows(result, plan, scores, moved)
            folds = None if int(result.folds.n_folds) <= 1 else result.folds.assignment
            cache["rows"] = (rows_.in_folds(folds if any_learned else None), role, any_learned)
        rows_, role, any_learned = cache["rows"]
        reason = omission
        if reason is None and any_learned and learned is not None:
            reason = learned
        if collaborative:
            role = learned_role
        return ratio_member(
            name,
            "cumulative",
            plan.label,
            role,
            rows_,
            bound=bounds,
            omission=reason,
            floor=floor,
            **options,
        )

    return build


def attach_longitudinal_weights(
    result: Any,
    report: Any,
    *,
    statistics: bool = True,
    seed: int | None = None,
    draws: int | None = None,
) -> Any:
    """``report`` with the fit's inverse-weight reading, or the refusal's text in its place.

    The family is the fit's tested calibration slopes (X130 Part C's longitudinal family)
    and the tested members.

    Parameters
    ----------
    result : LongitudinalResult
        The fit.
    report : LongitudinalNuisanceDiagnostics
        Its nuisance report.
    statistics : bool
        ``False`` builds the members' eligibility and groups only.
    seed : int or None
        The redraws' seed; ``None`` resolves the fit's.
    draws : int or None
        ``draws=``.

    Returns
    -------
    LongitudinalNuisanceDiagnostics
        The report with ``weight_calibration`` or ``weight_calibration_omission`` set.
    """
    from ._learner_longitudinal import calibration_reports
    from ._weight_refusals import weight_tools_refusal

    refusal = weight_tools_refusal(result)
    if refusal is not None:
        return replace(report, weight_calibration_omission=refusal.message())
    slopes, _ = calibration_reports(result, report)
    reading = longitudinal_members(
        result, slopes=len(slopes), seed=seed, draws=draws, statistics=statistics
    )
    return replace(report, weight_calibration=reading)
