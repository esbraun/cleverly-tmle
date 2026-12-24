r"""Is each inverse weight a TMLE fit divided by calibrated within groups of its score?

The clever covariate of a targeted fit divides by a fitted probability: the treatment
mechanism at the arm, the response mechanism at the row's own arm, the probability that the
treatment is recorded, the intermediate mechanism at the targeted level. van der Laan, Lin,
Carone and Luedtke (2025, sec. 2.2) call an inverse weight :math:`1/\pi_n(a_0 \mid \cdot)`
perfectly calibrated for covariate balance when

.. math::

    \int (h \circ \pi_n)(a_0 \mid w)\,\bigl(\pi_0(a_0 \mid w) / \pi_n(a_0 \mid w) - 1\bigr)
    \, dP_0(w) = 0

for every :math:`h` in :math:`L_2(P_0)`, which holds iff the score is calibrated. With an
indicator :math:`D` of the level and the score :math:`s`, iterated expectation gives
:math:`E[(D/s - 1) 1\{s \in g\}] = E[(\gamma_0(W, s)/s - 1) 1\{s \in g\}]`, so every binned
moment

.. math::

    M_g = \sum_i w_i (D_i / s_i - 1) 1\{s_i \in g\}

has mean zero when the score is calibrated. This module tests that necessary condition on a
partition of the score: ten equal-count bins of the score, merged from the lowest score up
until each group holds at least :data:`IW_FLOOR` effective expected rows of the level and of
its complement. The groups read the scores and weights only, never the labels.

The statistic is the Wald :math:`M^\top V^+ M` with the null variance of independent
Bernoulli rows on the diagonal, :math:`\sum_i w_i^2 (1 - s_i)/s_i` per group, plus the
empirical within-cluster cross-products on a clustered fit. The empirical sandwich is not
used: in a low-score group it estimates the variance by the few rows with :math:`D = 1`,
which over-rejects exactly where the inverse weights are largest.

On independent rows the statistic is referred to its law under redraws of the indicator
from the score, :math:`D^*_i \sim \text{Bernoulli}(s_i)`, in the same groups with the same
variance, which read scores and weights only: ``p = (1 + k)/(B + 1)``, exact for a fixed
score such as a declared mechanism. The chi-square reference serves a clustered fit, whose
within-cluster dependence independent redraws would ignore, and a reading whose drawn
indicators exceed :data:`_IW_DRAW_CAP`; there its member-level rate at ``0.0125`` was 0.0128
on a heavy-tailed law at ``n = 10^5`` in the pilot (:data:`_LARGE_CALL_RATE`), and its
p-values give findings. Each member redraws from its own stream,
``SeedSequence([seed, IW_TAG, crc32(name)])``. The binned chi-square
calibration error (eq. (1) of the source, coarsened to the groups) is printed beside its
expectation under calibration as a descriptive size; neither is tested.

The null is the calibration of the fitted score, not its correctness: a coarsened score
:math:`E[\pi_0 \mid \text{partition}]` passes. Every tested member joins the Bonferroni
family of the calibration slopes in :class:`~cleverly.validation.NuisanceDiagnostics`, so the
critical value of each slope and the level of each member read the joined count. A member
is a finding or nothing: no reading says that a learner is adequate.
"""

from __future__ import annotations

import functools
import math
import zlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from scipy.stats import chi2, f, rankdata

from .._summary import Detail, Summary, check_detail
from .._typing import BoolArray, FloatArray, IntArray
from ..data.weighting import REPORTED_DRAW
from ..exceptions import CapabilityError
from ..utils.frames import emit_frame

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..data.replicates import ReplicateWeights
    from ..estimators.base import TMLEResult

__all__ = [
    "IW_CLIPPED",
    "IW_CLUSTERED",
    "IW_DRTMLE",
    "IW_FEW_CLUSTERS",
    "IW_FLOOR",
    "IW_IN_SAMPLE",
    "IW_LEARNED_NO_TABLE",
    "IW_MIN_CLUSTERS",
    "IW_NOT_PSD",
    "IW_NO_TREATMENT",
    "IW_REDRAW",
    "IW_REPLICATE",
    "IW_REPLICATE_COARSE",
    "IW_REPLICATE_DF",
    "IW_REPLICATE_DF_BAND",
    "IW_REPLICATE_MARGIN",
    "IW_SELECTED",
    "IW_TAG",
    "IW_TOO_FEW",
    "IW_TWO_PHASE",
    "IW_WEIGHTED",
    "InverseWeightCalibration",
    "InverseWeightTest",
    "PhaseTwoDesign",
    "Spec",
    "WeightGroup",
    "assemble",
    "default_draws",
    "draw_plan",
    "few_effective_clusters",
    "forced_seconds",
    "groups",
    "inverse_weight_calibration",
    "iw_cannot_show",
    "iw_large_note",
    "iw_stream",
    "member",
    "members",
    "merge_groups",
    "redraw_finding",
    "replicate_p_value",
    "weight_finding",
]

#: Effective expected rows of the level, and of its complement, a group needs before it
#: closes (X132 plan sec. 2.2). The pilot found that floors 5, 10 and 20 leave the
#: chi-square reference's tail excess in place, so the floor serves the chi-square references
#: and keeps every printed group's ``z`` readable.
IW_FLOOR: Final = 10.0

#: The tag of the redraw streams, ``SeedSequence([seed, IW_TAG, crc32(name)])``. "IWT1" in
#: ASCII, four nonzero bytes, distinct from ``BALANCE_TAG = 0x42414C31``, refute's child tags
#: one to five, the latent tag, ``0x5EED``, ``COUPLING_SEED_TAG = 0x43504C31``,
#: ``_COLLISION_TAG = 0x434F5645`` and ``_SIMULATION_SEED_TAG = 0x47464D31``.
IW_TAG: Final = 0x49575431

#: The drawn indicators a reading may run without ``draws=``, ``B`` times the rows summed over
#: the drawing members: about 11 seconds on one thread. A count, not a time, so a recorded
#: seed replays the same p-values on any machine.
_IW_DRAW_CAP: Final = 2 * 10**9

#: Seconds per drawn indicator on one thread, for the time a forced call is said to take.
_IW_SECONDS_PER_INDICATOR: Final = 5.5e-9

#: The default redraws ``max(2000, 400 m)``: about 25 draws in the tail at ``0.05 / m``.
_IW_MIN_DRAWS: Final = 2000
_IW_DRAWS_PER_MEMBER: Final = 400

#: The fewest redraws per family member the cap may leave before the chi-square reference
#: takes over: about ten draws in the tail at the threshold.
_IW_FEWEST_DRAWS_PER_MEMBER: Final = 200

#: ``1 / CALIBRATION_FAMILY_ALPHA``, the integer of the finding rule ``20 m (1 + k) < B + 1``.
_INVERSE_ALPHA: Final = 20

#: The memory budget of the redraws in bytes: four ``batch x n`` arrays of 8 bytes at once.
_IW_MEMORY_BUDGET: Final = 2**28

#: The relative tolerance within which a drawn statistic ties the observed one.
_TIE_TOLERANCE: Final = 1e-9

#: How a reading above the work cap uses the chi-square reference (X132 plan sec. 2.3, cell
#: S1N). ``"gated"``: its p-values give findings. ``"descriptive"``: the statistic and its
#: chi-square p-value are printed with no finding. ``"no_p_value"``: the statistic is printed
#: with no p-value. The pilot P0 set it to ``"gated"``: the fallback's 99% upper bound over
#: 10,000 draws, 0.0157, is within S1N's ceiling 0.01875, so cell S1N gates it at R = 40,000.
_LARGE_CALL_FORM: Literal["gated", "descriptive", "no_p_value"] = "gated"

#: The chi-square reference's member-level rejection rate at ``0.0125`` on the heavy-tailed
#: law L1 at ``n = 10^5``, measured by the pilot P0 (128 of 10,000 oracle draws), or ``None``
#: before it is measured.
_LARGE_CALL_RATE: float | None = 0.0128

#: Clusters below which a clustered member is omitted: the within-cluster term of the
#: variance has at most ``C - 1`` effective degrees of freedom.
IW_MIN_CLUSTERS: Final = 40


def few_effective_clusters(cluster: Any, weights: Any = None) -> bool:
    """Whether a clustered member reads fewer effective clusters than :data:`IW_MIN_CLUSTERS`.

    ``floor(K + 0.5)`` of :func:`~cleverly.inference.cluster.effective_clusters`: a
    cluster-robust statistic on the normal reference needs the clusters' mass spread, not only
    their number.

    Parameters
    ----------
    cluster : array-like
        The cluster label of each row.
    weights : array-like or None, default=None
        The weight of each row, or ``None`` for one per row.

    Returns
    -------
    bool
        Whether the band is withheld for few clusters.
    """
    from ..inference.cluster import effective_clusters

    w = None if weights is None else np.asarray(weights, dtype=float).reshape(-1)
    return effective_clusters(np.asarray(cluster).reshape(-1), weights=w).rounded < IW_MIN_CLUSTERS


#: Eigenvalues of a clustered null covariance below this share of the largest are dropped
#: from the rank, and one below minus this share makes the covariance not PSD.
_RANK_TOLERANCE: Final = 1e-10

#: Bins the grouping starts from, as the calibration table of the model check.
_START_BINS: Final = 10

#: The design degrees of freedom a replicate member keeps above its groups: groups merge until
#: ``G <= nu - IW_REPLICATE_MARGIN``, so the reference ``F(G, nu - G + 1)`` keeps at least 11
#: denominator degrees of freedom (X132 plan C sec. 2.6).
IW_REPLICATE_MARGIN: Final = 10

#: The share of the design degrees of freedom a replicate member's groups keep under the
#: coarse grouping: groups merge until ``G <= max(2, nu // IW_REPLICATE_COARSE)`` (and the
#: margin rule). It stands in for plan C sec. 2.6's fallback of at least 40 rows per group,
#: which never merges a group at the pilot's sizes. Fewer groups make the statistic rest on
#: fewer, larger moments. They leave the reference's ``nu`` as it is, so they do not correct a
#: replicate variance that carries fewer effective degrees of freedom than ``nu``.
IW_REPLICATE_COARSE: Final = 10

#: How a replicate member merges its groups (X132 plan C sec. 2.6). ``"margin"``: to at most
#: ``nu - IW_REPLICATE_MARGIN``. ``"coarse"``: also to at most
#: ``max(2, nu // IW_REPLICATE_COARSE)``. The pilot P0-C measures both and sets this with
#: :data:`_REPLICATE_FORM`.
_REPLICATE_GROUPING: Literal["margin", "coarse"] = "margin"

#: How a replicate member uses its ``F`` reference (X132 plan C sec. 2.6). ``"gated"``: its
#: p-values give findings. ``"descriptive"``: the statistic and its p-value are printed with no
#: finding. The design pilot P0-C measured the reference's size on JKn, bootstrap and BRR
#: designs: the bootstrap design rejected about 0.024 at 0.0125 under either grouping, so the
#: members are numbers only.
_REPLICATE_FORM: Literal["gated", "descriptive"] = "descriptive"

#: How a two-phase member uses its chi-square reference (X132 plan C sec. 2.6), as
#: :data:`_REPLICATE_FORM`. The design pilot P0-C measured the augmented reference on an
#: outcome-dependent two-phase design with a fitted sampling model: it rejected about 0.006 at
#: 0.0125, below the gate's lower edge, so the members are numbers only.
_TWO_PHASE_FORM: Literal["gated", "descriptive"] = "descriptive"

#: How a case-control member uses its reference (X132 plan C sec. 2.6), as
#: :data:`_REPLICATE_FORM`. The design pilot P0-C measured both candidate references on
#: unmatched and matched designs: the bootstrap-t rejected about 0.016 at 0.0125 on the
#: estimated-prevalence design and the sandwich about 0.016 on the matched one, so the members
#: are numbers only.
_CASE_CONTROL_FORM: Literal["gated", "descriptive"] = "descriptive"

#: The candidate reference a case-control member runs (X132 plan C sec. 2.6).
#: ``"bootstrap"``: the bootstrap-t of the Wald statistic, resampling rows within outcome
#: strata (unmatched) or whole matched sets (matched). ``"sandwich"``: the stratified
#: sandwich at the floor :data:`IW_CASE_CONTROL_SANDWICH_FLOOR`, referred to chi-square.
_CASE_CONTROL_METHOD: Literal["bootstrap", "sandwich"] = "bootstrap"

#: The expected-count floor of the groups under the stratified-sandwich reference: the
#: sandwich's chi-square reference needs larger groups than the redraw does.
IW_CASE_CONTROL_SANDWICH_FLOOR: Final = 80.0

# ------------------------------------------------------------------ omission reasons

#: A fitted mechanism read on the rows it was fitted to.
IW_IN_SAMPLE: Final = (
    "the score was fitted on the rows it is read on, so its residuals are shrunk toward the labels"
)

#: A collaborative C-TMLE working mechanism, or a design factor fitted on the outcome
#: prediction of the per-arm outcome-adaptive design. The numbers are computed and printed.
IW_SELECTED: Final = (
    "the mechanism was selected on these rows, and no level guarantee covers a selected "
    "mechanism; its numbers are descriptive"
)

#: A clustered member with fewer than :data:`IW_MIN_CLUSTERS` clusters.
IW_FEW_CLUSTERS: Final = (
    "fewer than 40 clusters: the within-cluster term of the variance is not estimated well "
    "enough for the chi-square reference"
)

#: No group reaches :data:`IW_FLOOR`.
IW_TOO_FEW: Final = "too few expected rows of the level, or of its complement, to form one group"

#: The clustered null covariance has a negative eigenvalue. This state reads the labels, so
#: the member stays counted in the family, with no finding.
IW_NOT_PSD: Final = "the within-cluster covariance under the null is not positive semidefinite"

#: A replicate member whose design keeps fewer than ``IW_REPLICATE_MARGIN + 1`` degrees of
#: freedom over its rows, so no group survives the merge.
IW_REPLICATE_DF: Final = (
    "the replicate design has too few degrees of freedom over these rows for one group: the "
    "F reference keeps 10 of them above the groups"
)

#: A balance table whose replicate design keeps no degree of freedom over its rows, so the
#: band's ``t`` reference has none.
IW_REPLICATE_DF_BAND: Final = (
    "the replicate design has no degrees of freedom over these rows, so the band's t "
    "reference has none"
)

#: The natural-course fit estimates no treatment mechanism, so no propensity member exists.
IW_NO_TREATMENT: Final = (
    "the fit estimates no treatment mechanism, so the treatment model has no inverse weight to test"
)

#: What every inverse-weight reading and every balance table with bands prints that it cannot
#: show (X132 plan sec. 2.12), before the reference's own sentence. The second sentence,
#: ``_IW_GROUPS_INDEX``, describes the calibration test's groups of the score; a balance table
#: runs no calibration test, so it leaves that sentence out, and the others name the balance
#: bands and the calibration test each by name so they read true in both places (X177-F3).
_IW_CANNOT_SHOW: Final[tuple[str, ...]] = (
    "Balance on finitely many functions is a necessary condition only, and a calibrated weight "
    "can still be the wrong function of W.",
    "The calibration test reads the calibration of the fitted score within groups of that "
    "score, and a coarsened score that is calibrated passes.",
    "Out-of-fold readings pool the folds, so opposite miscalibrations in two folds can cancel.",
    "A correct learner with many covariates relative to the sample size can fail the balance "
    "bands, and a reading's calibration test, because its out-of-fold predictions are noisier "
    "than the law; a correctly specified parametric learner fitted by maximum likelihood is "
    "conservative. A flexible learner's out-of-fold weights can fail them on most fits of a law "
    "it could represent; that describes those weights, not the law or the learner's quality.",
    "A learned score nearly balances the functions it fits as terms, so on learned scores the "
    "balance bands are conservative there and informative mainly on other functions; declare "
    "them with functions=.",
)

#: The position in ``_IW_CANNOT_SHOW`` of the calibration test's groups sentence.
_IW_GROUPS_INDEX: Final = 1

#: The last sentence on a longitudinal reading, whose balance tables take no functions=.
_IW_LEARNED_LONGITUDINAL: Final = (
    "A learned score nearly balances the functions it fits as terms, so on learned scores the "
    "balance bands are conservative there and informative mainly on other functions of the "
    "history."
)

#: The last sentence on a family reading that has no balance table (X132 Part C).
IW_LEARNED_NO_TABLE: Final = (
    "A learned score nearly balances the functions it fits as terms, so on learned scores the "
    "test is conservative there and informative mainly on other functions of the covariates."
)

#: The redraw reference's sentence.
IW_REDRAW: Final = (
    "The p-values redraw each indicator from the score, which is exact for a declared "
    "mechanism; on an out-of-fold learned score the redraw holds the score fixed, and its size "
    "is the measured one in the docs."
)

#: The replicate reference's sentence.
IW_REPLICATE: Final = (
    "The p-values refer the Wald statistic, with the design's replicate variance in place of "
    "the null variance, to F(G, nu - G + 1) on the design's nu degrees of freedom; the "
    "replicate variance standing in for a scaled Wishart is an assumption, and its measured "
    "member-level rate is in the docs."
)

#: The two-phase reference's sentence.
IW_TWO_PHASE: Final = (
    "On a two-phase sample each group's moment is the augmented population moment, the "
    "phase-two moment at the design weight with its regression on the phase-one columns "
    "added back over the cohort, and the p-values refer its Wald statistic, with the "
    "population null term plus the sampling term as its variance, to the chi-square "
    "reference; its measured member-level rate is in the docs."
)

#: The case-control bootstrap-t reference's sentence.
IW_CASE_CONTROL_BOOTSTRAP: Final = (
    "On a case-control sample the outcome fixes the sampling, so no row's indicator has a "
    "null law of its own; the p-values refer the Wald statistic, with the stratified "
    "sandwich as its variance, to its bootstrap-t law, resampling rows within the case and "
    "control strata or whole matched sets with the score and groups held fixed, and a "
    "declared prevalence's standard error drawn into each replicate; its measured "
    "member-level rate is in the docs."
)

#: The case-control stratified-sandwich reference's sentence.
IW_CASE_CONTROL_SANDWICH: Final = (
    "On a case-control sample the outcome fixes the sampling, so no row's indicator has a "
    "null law of its own; the p-values refer the Wald statistic, with the sandwich variance "
    "stratified on the case and control strata or taken over the matched sets, to the "
    "chi-square reference, with groups of at least 80 expected rows; its measured "
    "member-level rate is in the docs."
)

#: The clustered chi-square reference's sentence.
IW_CLUSTERED: Final = (
    "The p-values use the chi-square reference with the within-cluster term; its measured "
    "member-level rate is in the docs."
)


def iw_large_note(seconds: float | None) -> str:
    """The note of a reading above the work cap for redraws (X132 plan sec. 2.3).

    Parameters
    ----------
    seconds : float or None
        The time the default redraws would take, or ``None`` when unknown.

    Returns
    -------
    str
        The sentence, with the pilot's measured member-level rate when it is recorded and
        the ``draws=`` hint.
    """
    rate = (
        "whose member-level rate on a heavy-tailed law at n = 10^5 is not yet measured"
        if _LARGE_CALL_RATE is None
        else f"whose member-level rate at 0.0125 on a heavy-tailed law at n = 10^5 was "
        f"{_LARGE_CALL_RATE:.4f} in the pilot"
    )
    form = {
        "gated": "so the p-values use the chi-square reference, " + rate,
        "descriptive": "so the p-values use the chi-square reference, "
        + rate
        + ", and they are descriptive, with no finding except a row the score rules out",
        "no_p_value": "so the statistics carry no p-value: the chi-square reference, "
        + rate
        + ", does not hold the level",
    }[_LARGE_CALL_FORM]
    took = "" if seconds is None else f" (about {max(seconds, 1.0):.0f} s)"
    return (
        f"This reading is above the work cap for redraws, {form}; pass draws= to "
        f"inverse_weight_calibration to force redraws{took}."
    )


def iw_cannot_show(
    references: Sequence[str | None] = (),
    *,
    seconds: float | None = None,
    functions: bool = True,
    groups: bool = True,
) -> tuple[str, ...]:
    """What a reading cannot show, with the sentence of each reference it used.

    A balance table passes no reference and ``groups=False``: it prints its own reference
    sentence and none of the inverse-weight ones, and runs no calibration test within groups of
    the score.

    Parameters
    ----------
    references : sequence of str or None
        The references the reading used.
    seconds : float or None
        The time forced redraws would take, for the large-call note.
    functions : bool
        Whether the reading's balance tests take ``functions=``; a longitudinal one does not,
        so its last general sentence names no keyword.
    groups : bool
        Whether the reading runs the calibration test within groups of the score; a balance
        table does not, so the sentence on those groups is left out.

    Returns
    -------
    tuple of str
        The sentences.
    """
    general = _IW_CANNOT_SHOW if functions else (*_IW_CANNOT_SHOW[:-1], _IW_LEARNED_LONGITUDINAL)
    if not groups:
        general = tuple(sentence for i, sentence in enumerate(general) if i != _IW_GROUPS_INDEX)
    extra = []
    if "redraw" in references:
        extra.append(IW_REDRAW)
    if "chi_square_clustered" in references:
        extra.append(IW_CLUSTERED)
    if "chi_square_large" in references:
        extra.append(iw_large_note(seconds))
    if "replicate_f" in references:
        extra.append(IW_REPLICATE)
    if "chi_square_two_phase" in references:
        extra.append(IW_TWO_PHASE)
    if "case_control_bootstrap" in references:
        extra.append(IW_CASE_CONTROL_BOOTSTRAP)
    if "case_control_sandwich" in references:
        extra.append(IW_CASE_CONTROL_SANDWICH)
    return (*general, *extra)


#: Added on a DR-TMLE fit whose guard fluctuates the mechanism.
IW_DRTMLE: Final = (
    "On DRTMLE the reading is of the initial out-of-fold mechanism, which the Q guard fluctuates."
)

#: Added when the estimator's bound moved any row a member reads.
IW_CLIPPED: Final = (
    "The estimator divided by the score clipped to its bound; this test reads the unclipped "
    "score, so in the groups the bound moves, the weights the estimator used are not the ones "
    "tested."
)

#: Added on a weighted fit.
IW_WEIGHTED: Final = (
    "With weights, the null variance is exact when the score is the propensity, and "
    "approximate when the weights carry information about its error."
)

Mechanism = Literal[
    "propensity",
    "missingness",
    "treatment_observation",
    "intermediate",
    "censoring",
    "competing",
    "cumulative",
    "compatibility",
]
Role = Literal["estimated", "declared", "collaborative_working_model"]
Reference = Literal[
    "redraw",
    "chi_square_clustered",
    "chi_square_large",
    "endpoint_redraw",
    "replicate_f",
    "chi_square_two_phase",
    "case_control_bootstrap",
    "case_control_sandwich",
]


@dataclass(frozen=True)
class WeightGroup:
    """One group of the score a member tests.

    Parameters
    ----------
    lower : float
        The smallest score in the group.
    upper : float
        The largest score in the group.
    n : int
        Rows in the group.
    expected : float
        The weighted sum of the score, the expected weighted count of the level.
    observed : float
        The weighted count of the level.
    moment : float
        The group moment :math:`M_g = \\sum_g w (D/s - 1)`.
    z : float
        The moment over the square root of its null variance.
    clipped_share : float
        The share of the group's rows whose score the estimator's bound moved.
    """

    lower: float
    upper: float
    n: int
    expected: float
    observed: float
    moment: float
    z: float
    clipped_share: float


@dataclass(frozen=True)
class InverseWeightTest:
    """The inverse-weight calibration of one mechanism level.

    Parameters
    ----------
    name : str
        The member's name, such as ``"propensity[1]"`` or ``"missingness"``.
    mechanism : str
        The mechanism the clever covariate divides by: ``"propensity"``, ``"missingness"``,
        ``"treatment_observation"``, ``"intermediate"``, ``"censoring"``, ``"competing"`` or
        ``"cumulative"``. On a longitudinal fit ``"censoring"``
        and ``"competing"`` are a node's retention factors, and ``"cumulative"`` the
        increments of a regimen's cumulative inverse weight.
    level : str
        The level the score is the probability of: the arm, ``"recorded"``, or the targeted
        intermediate level; ``"tilt"`` for an incremental node's tilt and the regimen's
        label for a cumulative member.
    role : {"estimated", "declared", "collaborative_working_model"}
        Whether the score was fitted, declared, or selected by a collaborative search.
    statistic : float
        The Wald statistic, ``nan`` when no group formed, the clusters are too few, the
        covariance is not PSD, or the reading skipped the statistics.
    df : int
        Its degrees of freedom, the rank of the null covariance; 0 when no statistic exists.
    p_value : float
        The p-value under ``reference``: ``(1 + k)/(B + 1)`` under redraws, the chi-square
        tail otherwise. 0 when a row contradicts the score, ``nan`` when no statistic or no
        reference exists.
    tested : bool
        Whether the member is in the Bonferroni family: out of fold or declared, not a selected
        mechanism, at least 40 clusters when clustered, and at least one group formed.
    finding : bool
        Whether a tested member's p-value is below the family level.
    chi_square_error : float
        The binned chi-square calibration error, :math:`\\sum_g p_g \\bar r_g^2`.
    chi_square_error_null : float
        Its expectation when the score is calibrated.
    groups : tuple of WeightGroup
        The groups, from the lowest score up.
    contradictions : int
        Rows at a score of 0 with the level, or of 1 without it, which the score rules out.
    boundary : int
        Rows at a score of 0 or 1, removed from the Wald statistic.
    bound : tuple of float
        The bounds the estimator clipped this score to before dividing.
    clipped_share : float
        The share of the rows read whose score the bound moved.
    omission : str or None
        Why the member is not in the family or carries no statistic, or ``None``.
    reference : {"redraw", "chi_square_clustered", "chi_square_large", "endpoint_redraw", \
"replicate_f", "chi_square_two_phase", "case_control_bootstrap", "case_control_sandwich"} \
or None
        The law the statistic is referred to; ``None`` without a p-value reference
        (``draws=0``, or the statistics skipped).
    draws : int or None
        The redraws ``B`` under ``"redraw"``, or the bootstrap replicates under
        ``"case_control_bootstrap"``, else ``None``.
    exceedances : int or None
        The redraws or replicates ``k`` whose statistic reached the observed one, else
        ``None``.
    node : int or None
        The node, counted from one, of a longitudinal member; ``None`` on a point fit and on
        a cumulative member.
    work : int or None
        The draws one redraw of the member costs, which the work cap reads, when it is not
        the rows its groups hold (a streamed cumulative member); ``None`` otherwise.
    design_df : int or None
        The replicate design's degrees of freedom :math:`\\nu` over the member's rows under
        ``"replicate_f"``, else ``None``.
    """

    name: str
    mechanism: Mechanism
    level: str
    role: Role
    statistic: float
    df: int
    p_value: float
    tested: bool
    finding: bool
    chi_square_error: float
    chi_square_error_null: float
    groups: tuple[WeightGroup, ...]
    contradictions: int
    boundary: int
    bound: tuple[float, float]
    clipped_share: float
    omission: str | None = None
    reference: Reference | None = None
    draws: int | None = None
    exceedances: int | None = None
    node: int | None = None
    work: int | None = None
    design_df: int | None = None

    @property
    def largest(self) -> WeightGroup | None:
        """The group whose moment departs most from 0 in null standard errors, or ``None``."""
        finite = [group for group in self.groups if math.isfinite(group.z)]
        return max(finite, key=lambda group: abs(group.z)) if finite else None

    def __repr__(self) -> str:
        from ._nuisance_summary import weight_test_repr

        return weight_test_repr(self)


@dataclass(frozen=True)
class InverseWeightCalibration:
    """The inverse-weight calibration of every mechanism a point TMLE fit divides by.

    Parameters
    ----------
    tests : tuple of InverseWeightTest
        One member per mechanism level, in the order treatment arms, treatment recording,
        response, intermediate.
    omissions : tuple of str
        Why a mechanism the fit could divide by has no member, such as a natural-course fit's
        treatment mechanism.
    n_repeats : int
        Cross-fitting draws the fit combined. The members read the first.
    reported_repeat : int
        The one-based draw the members read.
    evaluation : {"out_of_fold", "in_sample"}
        Whether the fitted scores were read out of fold.
    floor : float
        The expected-count floor of the groups.
    cannot_show : tuple of str
        What the reading cannot show, printed with it.
    family_size : int
        The Bonferroni family the members were tested in: the tested calibration slopes and
        the tested members.
    alpha : float
        The family-wise level, split over ``family_size``.
    reference : {"redraw", "chi_square_clustered", "chi_square_large", "replicate_f", \
"chi_square_two_phase", "case_control_bootstrap", "case_control_sandwich"} or None
        The reference of the reading's p-values; ``None`` with ``draws=0`` or when the
        statistics were skipped.
    draws : int or None
        The redraws ``B`` each member ran under ``"redraw"``, or the bootstrap replicates
        under ``"case_control_bootstrap"``, else ``None``.
    seed : int or None
        The seed of the redraws, else ``None``. Passing it to
        :func:`inverse_weight_calibration` as ``random_state=`` replays the p-values.
    backend : str or None
        Dataframe backend :meth:`to_frame` returns when ``data`` is omitted.

    Attributes
    ----------
    resolution : float or None
    """

    tests: tuple[InverseWeightTest, ...]
    omissions: tuple[str, ...]
    n_repeats: int
    reported_repeat: int
    evaluation: Literal["out_of_fold", "in_sample"]
    floor: float
    cannot_show: tuple[str, ...]
    family_size: int
    alpha: float
    reference: Reference | None = None
    draws: int | None = None
    seed: int | None = None
    backend: str | None = None

    @property
    def resolution(self) -> float | None:
        """The p-value's resolution ``1 / (B + 1)`` under redraws, else ``None``."""
        return None if self.draws is None else 1.0 / (self.draws + 1)

    @property
    def level(self) -> float:
        """The level each tested member is held to, ``alpha / family_size``."""
        return self.alpha / self.family_size if self.family_size else float("nan")

    @property
    def tested(self) -> tuple[InverseWeightTest, ...]:
        """The members in the Bonferroni family."""
        return tuple(test for test in self.tests if test.tested)

    @property
    def passed(self) -> bool | None:
        """``False`` when any member is a finding, otherwise ``None``; never ``True``."""
        return False if any(test.finding for test in self.tests) else None

    def __getitem__(self, name: str) -> InverseWeightTest:
        for test in self.tests:
            if test.name == name:
                return test
        raise KeyError(
            f"no inverse-weight member named {name!r}; have {[t.name for t in self.tests]}"
        )

    def to_frame(self, data: Any = None) -> Any:
        """Return one row per member.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            The member's name, mechanism, level, role, statistic, degrees of freedom,
            p-value, its reference and redraws, family membership and finding, the two
            calibration errors, the largest group ``z``, the contradiction and boundary
            counts, the bound, the clipped share and the omission.
        """
        tests = self.tests
        largest = [test.largest for test in tests]
        payload = {
            "name": [test.name for test in tests],
            "mechanism": [test.mechanism for test in tests],
            "level": [test.level for test in tests],
            "role": [test.role for test in tests],
            "statistic": [test.statistic for test in tests],
            "df": [test.df for test in tests],
            "p_value": [test.p_value for test in tests],
            "reference": [test.reference for test in tests],
            "draws": [test.draws for test in tests],
            "tested": [test.tested for test in tests],
            "finding": [test.finding for test in tests],
            "chi_square_error": [test.chi_square_error for test in tests],
            "chi_square_error_null": [test.chi_square_error_null for test in tests],
            "largest_z": [float("nan") if group is None else group.z for group in largest],
            "groups": [len(test.groups) for test in tests],
            "contradictions": [test.contradictions for test in tests],
            "boundary": [test.boundary for test in tests],
            "bound_lower": [test.bound[0] for test in tests],
            "bound_upper": [test.bound[1] for test in tests],
            "clipped_share": [test.clipped_share for test in tests],
            "omission": [test.omission for test in tests],
        }
        return emit_frame(payload, data, backend=self.backend)

    def groups_frame(self, name: str, data: Any = None) -> Any:
        """Return one row per group of one member.

        Parameters
        ----------
        name : str
            The member, such as ``"propensity[1]"``.
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            The fields of :class:`WeightGroup`, from the lowest score up.
        """
        groups_ = self[name].groups
        fields = ("lower", "upper", "n", "expected", "observed", "moment", "z", "clipped_share")
        payload = {key: [getattr(group, key) for group in groups_] for key in fields}
        return emit_frame(payload, data, backend=self.backend)

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the reading.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"full"`` adds each member's groups.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text.
        """
        from ._nuisance_summary import weight_calibration_summary

        return weight_calibration_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._nuisance_summary import weight_calibration_repr

        return weight_calibration_repr(self)


# ------------------------------------------------------------------ the statistics


def fold_key(value: FloatArray, fold: IntArray | None) -> FloatArray:
    """The value the bins are cut on: ``value`` itself, or on a cross-fitted score its mid-rank
    within the row's fold over the fold's size.

    Ranking out-of-fold scores across folds sorts rows whose covariates tie by their folds'
    training fits, which move against each fold's own labels (a fold's held-out mean leaves
    the other folds' training sums); within a fold the score is a fixed function of the
    covariates, so the bins read no label of the rows they hold. Each fold's moment still moves
    against the other folds' through their training fits, which makes the pooled member
    conservative and costs some power on fits whose covariates are all discrete. With discrete
    covariates the
    pooled ranking flagged about 30 percent of correct logistic fits at 0.05 in simulation,
    the within-fold ranking 4.5 percent. Ties within a fold share a rank, so they never split.

    Parameters
    ----------
    value : ndarray
        ``(n,)`` scores or stratifiers.
    fold : ndarray or None
        ``(n,)`` each row's fold, or ``None`` (in sample, declared, or one fold).

    Returns
    -------
    ndarray
        ``(n,)`` the key.
    """
    v = np.asarray(value, dtype=float)
    if fold is None:
        return v
    f = np.asarray(fold)
    labels = np.unique(f)
    if labels.size < 2:
        return v
    key = np.empty(v.size)
    for label in labels:
        here = f == label
        key[here] = rankdata(v[here], method="average") / float(np.sum(here))
    return key


def groups(
    score: FloatArray, weights: FloatArray, floor: float = IW_FLOOR, fold: IntArray | None = None
) -> IntArray:
    """Each row's group, ``-1`` when no group forms (X132 plan sec. 2.2).

    Ten equal-count bins of the score (of :func:`fold_key` on a cross-fitted score),
    right-closed, with edges at the distinct deciles so tied scores never split within a fold;
    empty bins drop. From the lowest score up, bins accumulate until the effective expected
    counts of the level, :math:`(\\sum w s)^2 / \\sum w^2 s`, and of its complement,
    :math:`(\\sum w (1 - s))^2 / \\sum w^2 (1 - s)`, both reach ``floor``; a last short run
    joins the group below it. The rule reads scores, weights and folds only.

    Parameters
    ----------
    score : ndarray
        ``(n,)`` scores, each strictly between 0 and 1.
    weights : ndarray
        ``(n,)`` positive row weights.
    floor : float
        The expected-count floor.
    fold : ndarray or None
        ``(n,)`` each row's fold on a cross-fitted score, else ``None``.

    Returns
    -------
    ndarray
        ``(n,)`` group codes ``0, 1, ...`` from the lowest score up, or all ``-1``.
    """
    s = np.asarray(score, dtype=float)
    w = np.asarray(weights, dtype=float)
    out = np.full(s.shape[0], -1, dtype=np.int64)
    if s.size == 0:
        return out
    key = fold_key(s, fold)
    edges = np.unique(np.quantile(key, np.arange(1, _START_BINS) / _START_BINS))
    bins = np.searchsorted(edges, key, side="left")
    count = edges.size + 1
    sums = [
        np.bincount(bins, weights=values, minlength=count)
        for values in (w * s, w * w * s, w * (1.0 - s), w * w * (1.0 - s))
    ]
    present = np.flatnonzero(np.bincount(bins, minlength=count))
    closed: list[list[int]] = []
    run: list[int] = []
    totals = np.zeros(4)
    for index in present:
        run.append(int(index))
        totals += [part[index] for part in sums]
        level = totals[0] ** 2 / totals[1] if totals[1] > 0 else 0.0
        other = totals[2] ** 2 / totals[3] if totals[3] > 0 else 0.0
        if level >= floor and other >= floor:
            closed.append(run)
            run, totals = [], np.zeros(4)
    if run:
        if not closed:
            return out
        closed[-1].extend(run)
    for code, members in enumerate(closed):
        out[np.isin(bins, members)] = code
    return out


def merge_groups(code: IntArray, weights: FloatArray, target: int) -> IntArray:
    """Merge adjacent groups until at most ``target`` remain (X132 plan C sec. 2.6).

    Each step joins the adjacent pair whose summed weight is smallest, the earlier pair on a
    tie, so the groups stay runs of the score and the rule reads weights only.

    Parameters
    ----------
    code : ndarray
        ``(n,)`` group codes ``0, 1, ...`` from the lowest score up, as :func:`groups` returns
        them for the formed rows.
    weights : ndarray
        ``(n,)`` row weights.
    target : int
        The most groups to keep, at least 1.

    Returns
    -------
    ndarray
        ``(n,)`` the merged codes, contiguous from 0.
    """
    c = np.asarray(code, dtype=np.int64)
    count = int(c.max()) + 1 if c.size else 0
    if count <= target:
        return c
    mass = list(np.bincount(c, weights=np.asarray(weights, dtype=float), minlength=count))
    label = list(range(count))
    while len(mass) > max(int(target), 1):
        pair = [mass[i] + mass[i + 1] for i in range(len(mass) - 1)]
        join = int(np.argmin(pair))
        mass[join : join + 2] = [pair[join]]
        label = [g if g <= join else g - 1 for g in label]
    return np.asarray(label, dtype=np.int64)[c]


def default_draws(family: int) -> int:
    """The redraws a member runs below the work cap, ``max(2000, 400 m)``.

    Parameters
    ----------
    family : int
        The Bonferroni family size ``m``.

    Returns
    -------
    int
        About 25 draws in the tail at the threshold ``0.05 / m`` when ``m = 4``.
    """
    return max(_IW_MIN_DRAWS, _IW_DRAWS_PER_MEMBER * family)


def draw_plan(
    family: int,
    work_rows: int,
    draws: int | None,
    *,
    clustered: bool,
    replicated: bool = False,
    two_phase: bool = False,
    case_control: Literal["bootstrap", "sandwich"] | None = None,
) -> tuple[Reference | None, int | None]:
    """The reference and redraw count of a reading (X132 plan sec. 2.3).

    Without ``draws=``, the default :func:`default_draws` runs while its drawn indicators,
    ``B`` times ``work_rows``, stay within :data:`_IW_DRAW_CAP`. Above the cap ``B`` is
    reduced to the largest count within it, down to ``200 m`` draws; below that the reading
    falls back to the chi-square reference (``"chi_square_large"``). A clustered fit uses the
    chi-square reference with the within-cluster term whatever the size. A case-control fit
    runs the bootstrap-t under the same cap, falling back to its stratified sandwich, or the
    sandwich alone when that is its method. ``draws=`` forces that many redraws or bootstrap
    replicates past the cap; ``draws=0`` asks for the statistics alone.

    Parameters
    ----------
    family : int
        The Bonferroni family size ``m``.
    work_rows : int
        The rows every drawing member of the reading redraws, summed.
    draws : int or None
        ``draws=``.
    clustered : bool
        Whether the fit has clusters.
    replicated : bool
        Whether the fit has a replicate-weight design, whose reference is
        ``"replicate_f"`` whatever its clusters.
    two_phase : bool
        Whether the fit has a two-phase design, whose reference is
        ``"chi_square_two_phase"``.
    case_control : {"bootstrap", "sandwich"} or None
        The method of a case-control fit (:data:`_CASE_CONTROL_METHOD`), or ``None``.

    Returns
    -------
    tuple
        ``(reference, B)``: ``("redraw", B)``, ``("chi_square_clustered", None)``,
        ``("chi_square_large", None)``, ``("replicate_f", None)``,
        ``("chi_square_two_phase", None)``, ``("case_control_bootstrap", B)``,
        ``("case_control_sandwich", None)``, or ``(None, None)`` for ``draws=0``.

    Raises
    ------
    ValueError
        When ``draws`` is negative, positive on a clustered, replicate-weight, two-phase or
        case-control sandwich fit, or positive and below ``20 m``, which cannot reach a
        finding.
    """
    if draws is not None:
        if isinstance(draws, bool) or not isinstance(draws, (int, np.integer)) or draws < 0:
            raise ValueError(f"draws must be a non-negative integer or None; got {draws!r}.")
        if draws > 0 and replicated:
            raise ValueError(
                "draws= sets the redraws of each level's indicator, and a replicate-weight fit "
                "refers the statistic to the design's replicate variance instead, because "
                "independent redraws would ignore the sampling design; leave draws= out, or "
                "pass draws=0 for the statistics alone."
            )
        if draws > 0 and two_phase:
            raise ValueError(
                "draws= sets the redraws of each level's indicator, and a two-phase fit refers "
                "the augmented moment to its design variance instead, because redraws on the "
                "phase-two rows would ignore the sampling; leave draws= out, or pass draws=0 "
                "for the statistics alone."
            )
        if draws > 0 and case_control == "sandwich":
            raise ValueError(
                "draws= sets the bootstrap replicates of a case-control fit, and this one "
                "refers the statistic to its stratified sandwich and the chi-square reference "
                "instead; leave draws= out, or pass draws=0 for the statistics alone."
            )
        if draws > 0 and clustered:
            raise ValueError(
                "draws= sets the redraws of each level's indicator, and a clustered fit uses "
                "the chi-square reference with the within-cluster term instead, because "
                "independent redraws would ignore the dependence within a cluster; leave "
                "draws= out, or pass draws=0 for the statistics alone."
            )
        if draws == 0:
            return None, None
        if draws < _INVERSE_ALPHA * family:
            raise ValueError(
                f"draws must be 0 or at least {_INVERSE_ALPHA * family} (20 times the "
                f"{family} tests in the family); fewer redraws cannot reach a finding at the "
                f"family level; got {draws}."
            )
        return ("case_control_bootstrap" if case_control else "redraw"), int(draws)
    if case_control == "sandwich":
        return "case_control_sandwich", None
    if replicated:
        return "replicate_f", None
    if two_phase:
        return "chi_square_two_phase", None
    if clustered:
        return "chi_square_clustered", None
    drawn: Reference = "case_control_bootstrap" if case_control else "redraw"
    wanted = default_draws(family)
    if work_rows <= 0 or wanted * work_rows <= _IW_DRAW_CAP:
        return drawn, wanted
    allowed = _IW_DRAW_CAP // work_rows
    if allowed >= _IW_FEWEST_DRAWS_PER_MEMBER * family:
        return drawn, int(allowed)
    return ("case_control_sandwich" if case_control else "chi_square_large"), None


def forced_seconds(family: int, work_rows: int) -> float:
    """The seconds the default redraws would take, for the note of a call above the cap.

    Parameters
    ----------
    family : int
        The Bonferroni family size ``m``.
    work_rows : int
        The rows every drawing member redraws, summed.

    Returns
    -------
    float
        Seconds at the measured cost per drawn indicator.
    """
    return default_draws(family) * work_rows * _IW_SECONDS_PER_INDICATOR


def iw_stream(seed: int, name: str) -> np.random.Generator:
    """The redraw stream of one member, keyed by its name, not its position.

    A member's p-value then depends neither on the order of the members nor on another
    member's draws.

    Parameters
    ----------
    seed : int
        The reading's resolved seed.
    name : str
        The member's name, such as ``"propensity[1]"``.

    Returns
    -------
    numpy.random.Generator
        ``default_rng(SeedSequence([seed, IW_TAG, crc32(name)]))``.
    """
    key = zlib.crc32(name.encode("utf-8"))
    sequence = np.random.SeedSequence([int(seed), IW_TAG, key])
    return np.random.default_rng(sequence)


def _observed_moment(
    name: str, indicator: FloatArray, score: FloatArray, weights: FloatArray, code: IntArray
) -> FloatArray:
    """The group moments :math:`M_g = \\sum_g w (D/s - 1)` of the observed indicator.

    Called for the observed statistic only. The redraws compute their moments with
    :func:`_drawn_statistics`, so a change here moves the statistic and not its reference.
    ``name`` is the member's, for a mutation that targets one member.
    """
    del name
    count = int(code.max()) + 1
    return np.bincount(code, weights=weights * (indicator / score - 1.0), minlength=count)


@dataclass(frozen=True)
class _DrawLayout:
    """A member's rows sorted by group, with what the redraws of its moments read.

    Parameters
    ----------
    order : ndarray
        The permutation that sorts the member's grouped rows by group.
    score : ndarray
        The scores in that order.
    scale : ndarray
        ``w / s`` in that order: a drawn level adds it to its group's moment.
    offset : ndarray
        ``(G,)`` the weight of each group, subtracted from its drawn sum.
    variance : ndarray
        ``(G,)`` each group's null variance :math:`\\sum_g w^2 (1 - s)/s`.
    starts : ndarray
        ``(G,)`` where each group starts in the sorted rows.
    """

    order: IntArray
    score: FloatArray
    scale: FloatArray
    offset: FloatArray
    variance: FloatArray
    starts: IntArray


def _draw_layout(score: FloatArray, weights: FloatArray, code: IntArray) -> _DrawLayout:
    order = np.argsort(code, kind="stable")
    s, w, c = score[order], weights[order], code[order]
    count = int(c.max()) + 1
    return _DrawLayout(
        order=order,
        score=s,
        scale=w / s,
        offset=np.bincount(c, weights=w, minlength=count),
        variance=np.bincount(c, weights=w * w * (1.0 - s) / s, minlength=count),
        starts=np.flatnonzero(np.r_[True, c[1:] != c[:-1]]),
    )


def _drawn_statistics(lay: _DrawLayout, drawn: BoolArray) -> tuple[FloatArray, FloatArray]:
    """``(moments, statistics)`` of indicator vectors in the layout's row order.

    ``drawn`` is ``(b, n)``; the moments are ``(b, G)`` and the Wald statistics ``(b,)``.
    """
    sums = np.add.reduceat(np.where(drawn, lay.scale, 0.0), lay.starts, axis=1)
    moments = sums - lay.offset
    return moments, np.sum(moments**2 / lay.variance, axis=1)


def _batch_size(n: int) -> int:
    """Redraws per batch within :data:`_IW_MEMORY_BUDGET`: four ``batch x n`` arrays."""
    return max(1, _IW_MEMORY_BUDGET // (8 * 4 * max(n, 1)))


def _member_draws(lay: _DrawLayout, draws: int, rng: np.random.Generator) -> FloatArray:
    """The Wald statistic under ``draws`` redraws of the indicator from the score.

    Each draw sets :math:`D^*_i \\sim \\text{Bernoulli}(s_i)` afresh and recomputes the moments
    in the same groups with the same null variance, which read scores and weights only. The
    draws run in batches sized by :data:`_IW_MEMORY_BUDGET`, and the group sums use
    ``np.add.reduceat`` over the rows sorted by group.
    """
    n = lay.score.size
    batch = _batch_size(n)
    out = np.empty(draws)
    done = 0
    while done < draws:
        size = min(batch, draws - done)
        drawn = rng.random((size, n)) < lay.score
        out[done : done + size] = _drawn_statistics(lay, drawn)[1]
        done += size
    return out


def _exceedances(statistic: float, drawn: FloatArray) -> int:
    """The draws whose statistic is at least the observed one, ties counted.

    A relative tolerance of :data:`_TIE_TOLERANCE` absorbs the rounding between the observed
    and the drawn summation, so a draw equal to the observed vector counts.

    Parameters
    ----------
    statistic : float
        The observed Wald statistic.
    drawn : ndarray
        The drawn statistics.

    Returns
    -------
    int
        ``k``.
    """
    edge = statistic - _TIE_TOLERANCE * max(1.0, abs(statistic))
    return int(np.sum(drawn >= edge))


def _alpha() -> float:
    from .nuisance import CALIBRATION_FAMILY_ALPHA

    return float(CALIBRATION_FAMILY_ALPHA)


def redraw_finding(exceeded: int, draws: int, family: int) -> bool:
    """Whether ``p = (1 + k)/(B + 1)`` is below ``0.05 / m``, in integers.

    ``(1 + k)/(B + 1) < 1/(20 m)`` is ``20 m (1 + k) < B + 1``, with no floating-point
    comparison.

    Parameters
    ----------
    exceeded : int
        ``k``, the draws at or above the observed statistic.
    draws : int
        ``B``.
    family : int
        ``m``.

    Returns
    -------
    bool
        The finding.
    """
    return _INVERSE_ALPHA * family * (1 + exceeded) < draws + 1


@dataclass(frozen=True)
class PhaseTwoDesign:
    """A two-phase sample's design over a member's rows (X132 plan C sec. 2.6).

    Parameters
    ----------
    phase_two : ndarray of bool
        ``(n,)`` the phase-two indicator :math:`C`.
    user : ndarray
        ``(n,)`` the user's probability weights :math:`u`, read on the phase-two rows; the
        fit's record holds zero off them.
    sampling : ndarray
        ``(n,)`` the tilted sampling probability :math:`\\pi^*`, one on the certain rows.
    augment : callable
        ``augment(target)`` takes the ``(n, G)`` weighted per-row moments :math:`u x e`, zero
        off the formed phase-two rows, and returns their regression :math:`\\hat G(V)` on the
        phase-one columns, ``(n, G)`` on every row, cross-fitted on the cohort's folds among
        the phase-two rows not sampled with certainty.
    """

    phase_two: BoolArray
    user: FloatArray
    sampling: FloatArray
    augment: Callable[[FloatArray], FloatArray]


def _two_phase_moment(
    target: FloatArray, fitted: FloatArray, design: PhaseTwoDesign
) -> tuple[FloatArray, FloatArray]:
    """The augmented moment and its variance's sampling term.

    ``target`` is the weighted per-row moment :math:`u x e`, zero off the phase-two rows, and
    ``fitted`` its regression :math:`G(V)` on every row. The moment is
    ``sum [(C/pi*) u x e - (C/pi* - 1) G(V)]``, which carries ``+G(V)`` on every row outside
    phase two, where the user's weight is not read; the sampling term is
    ``sum_{C=1} (1 - pi*)/pi*^2 (u x e - G)(u x e - G)'``.
    """
    c = design.phase_two.astype(float)
    ratio = np.where(design.phase_two, 1.0 / design.sampling, 0.0)
    moment = ratio @ target - (c * ratio - 1.0) @ fitted
    residual = (target - fitted)[design.phase_two]
    pi = design.sampling[design.phase_two]
    scale = (1.0 - pi) / pi**2
    return moment, (residual * scale[:, None]).T @ residual


@dataclass(frozen=True)
class CaseControlDesign:
    """A case-control sample's design over a member's rows (X132 plan C sec. 2.6).

    Parameters
    ----------
    case : ndarray of bool
        ``(n,)`` whether each row is a case, the stratum of an unmatched design.
    sets : ndarray of int or None
        ``(n,)`` the matched-set codes ``0..S-1`` of a matched design, or ``None`` for an
        unmatched one.
    prevalence : float or None
        The declared prevalence :math:`q_0` of an unmatched design, which scales a case's
        weight; ``None`` on a matched design.
    prevalence_se : float
        The declared prevalence's standard error, 0 when it is known.
    method : {"bootstrap", "sandwich"}
        The reference the member runs (:data:`_CASE_CONTROL_METHOD`).
    """

    case: BoolArray
    sets: IntArray | None
    prevalence: float | None
    prevalence_se: float
    method: Literal["bootstrap", "sandwich"]

    def subset(self, rows: BoolArray) -> CaseControlDesign:
        """The design of the rows ``rows``, its matched sets coded afresh.

        Parameters
        ----------
        rows : ndarray of bool
            ``(n,)`` the kept rows.

        Returns
        -------
        CaseControlDesign
            The design of those rows.
        """
        sets = None
        if self.sets is not None:
            sets = np.unique(np.asarray(self.sets)[rows], return_inverse=True)[1].astype(np.int64)
        return replace(self, case=np.asarray(self.case, dtype=bool)[rows], sets=sets)


def _case_control_units(
    curves: FloatArray, design: CaseControlDesign
) -> tuple[FloatArray, IntArray, BoolArray]:
    """``(U, strata, case)``: the resampling units' moment vectors, strata and case flags.

    An unmatched design resamples rows within the case and control strata; a matched design
    resamples whole sets in one stratum, each set's vector the sum of its rows'. ``curves`` is
    ``(n, G)``, zero on the rows no group holds, so those rows stay units with a zero vector.
    """
    if design.sets is None:
        case = np.asarray(design.case, dtype=bool)
        return curves, case.astype(np.int64), case
    count = int(design.sets.max()) + 1
    units = np.zeros((count, curves.shape[1]))
    np.add.at(units, design.sets, curves)
    return units, np.zeros(count, dtype=np.int64), np.zeros(count, dtype=bool)


def _stratified_sandwich(units: FloatArray, strata: IntArray) -> FloatArray:
    """``sum_h n_h/(n_h - 1) [sum_h U U' - n_h u_h u_h']``, the stratified covariance of the total.

    A stratum of one unit adds nothing: it has no spread to estimate.
    """
    count = units.shape[1]
    out = np.zeros((count, count))
    for h in np.unique(strata):
        block = units[strata == h]
        size = block.shape[0]
        if size < 2:
            continue
        centred = block - block.mean(axis=0)
        out += size / (size - 1.0) * (centred.T @ centred)
    return out


def _prevalence_gradient(units: FloatArray, case: BoolArray, prevalence: float) -> FloatArray:
    """``J = m_case/q0 - m_control/(1 - q0)``, the moment's derivative in the prevalence."""
    return units[case].sum(axis=0) / prevalence - units[~case].sum(axis=0) / (1.0 - prevalence)


def _case_control_variance(
    units: FloatArray, strata: IntArray, case: BoolArray, design: CaseControlDesign
) -> FloatArray:
    """The stratified sandwich, plus ``se^2 J J'`` for an estimated unmatched prevalence."""
    variance = _stratified_sandwich(units, strata)
    if design.sets is None and design.prevalence_se > 0.0:
        assert design.prevalence is not None
        gradient = _prevalence_gradient(units, case, design.prevalence)
        variance = variance + design.prevalence_se**2 * np.outer(gradient, gradient)
    return variance


def _case_control_draws(
    units: FloatArray,
    strata: IntArray,
    case: BoolArray,
    design: CaseControlDesign,
    moment: FloatArray,
    rank: int,
    draws: int,
    rng: np.random.Generator,
) -> FloatArray:
    r"""The bootstrap-t law of the Wald statistic, ``inf`` where a replicate cannot be read.

    Each replicate draws counts of the units within their strata (a multinomial of the
    stratum's size over its units), so its moment is ``C U`` and its sandwich reads ``C`` on
    the units' outer products. On an unmatched design with an estimated prevalence it draws
    :math:`q_0^* \sim N(q_0, se^2)`, scales cases by :math:`q_0^*/q_0` and controls by
    :math:`(1 - q_0^*)/(1 - q_0)`, and adds :math:`se^2 J^* J^{*\prime}`. The statistic is
    :math:`(m^* - m)' V^{*+} (m^* - m)`. A replicate whose sandwich has a rank below the
    observed ``rank``, or whose :math:`q_0^*` falls outside ``(0, 1)``, is ``inf``: it counts
    in the tail. The replicates run in batches within :data:`_IW_MEMORY_BUDGET`.
    """
    count = units.shape[1]
    products = (units[:, :, None] * units[:, None, :]).reshape(units.shape[0], count * count)
    levels = [np.flatnonzero(strata == h) for h in np.unique(strata)]
    estimated = design.sets is None and design.prevalence_se > 0.0
    q0 = float(design.prevalence) if estimated else float("nan")  # type: ignore[arg-type]
    batch = max(1, _IW_MEMORY_BUDGET // (8 * 4 * (units.shape[0] + count * count)))
    out = np.empty(draws)
    done = 0
    while done < draws:
        size = min(batch, draws - done)
        totals: list[FloatArray] = []
        spreads: list[FloatArray] = []
        for index in levels:
            n_h = index.size
            counts = rng.multinomial(n_h, np.full(n_h, 1.0 / n_h), size=size).astype(float)
            total = counts @ units[index]
            second = (counts @ products[index]).reshape(size, count, count)
            spread = np.zeros_like(second)
            if n_h > 1:
                spread = n_h / (n_h - 1.0) * (second - total[:, :, None] * total[:, None, :] / n_h)
            totals.append(total)
            spreads.append(spread)
        valid = np.ones(size, dtype=bool)
        if estimated:
            drawn = rng.normal(q0, design.prevalence_se, size=size)
            valid = (drawn > 0.0) & (drawn < 1.0)
            # levels are sorted by stratum code: 0 the controls, 1 the cases.
            scale = {0: (1.0 - drawn) / (1.0 - q0), 1: drawn / q0}
            codes = [int(strata[index[0]]) for index in levels]
            cases = sum(
                (t for c, t in zip(codes, totals, strict=True) if c == 1), np.zeros((size, count))
            )
            controls = sum(
                (t for c, t in zip(codes, totals, strict=True) if c == 0), np.zeros((size, count))
            )
            totals = [t * scale[c][:, None] for c, t in zip(codes, totals, strict=True)]
            spreads = [
                v * (scale[c] ** 2)[:, None, None] for c, v in zip(codes, spreads, strict=True)
            ]
            gradient = cases / q0 - controls / (1.0 - q0)
            spreads.append(design.prevalence_se**2 * gradient[:, :, None] * gradient[:, None, :])
        centred = sum(totals) - moment
        variance = sum(spreads)
        values, vectors = np.linalg.eigh((variance + np.swapaxes(variance, 1, 2)) / 2.0)
        largest = np.max(np.abs(values), axis=1, keepdims=True)
        keep = values > _RANK_TOLERANCE * largest
        projected = np.einsum("bgk,bg->bk", vectors, centred)
        safe = np.where(keep, values, 1.0)
        statistic = np.sum(np.where(keep, projected**2 / safe, 0.0), axis=1)
        readable = valid & (keep.sum(axis=1) >= rank) & (largest[:, 0] > 0.0)
        out[done : done + size] = np.where(readable, statistic, np.inf)
        done += size
    return out


def member(
    name: str,
    mechanism: Mechanism,
    level: str,
    role: Role,
    indicator: FloatArray,
    score: FloatArray,
    weights: FloatArray,
    cluster: IntArray | None,
    *,
    bound: tuple[float, float],
    clipped: BoolArray,
    omission: str | None = None,
    floor: float = IW_FLOOR,
    family: int = 1,
    draws: int | None = None,
    seed: int | None = None,
    work_rows: int | None = None,
    statistics: bool = True,
    fold: IntArray | None = None,
    replicates: ReplicateWeights | None = None,
    two_phase: PhaseTwoDesign | None = None,
    case_control: CaseControlDesign | None = None,
    grouping: Literal["margin", "coarse"] | None = None,
) -> InverseWeightTest:
    """The inverse-weight calibration of one mechanism level on the rows it reads.

    The reference follows :func:`draw_plan`: on independent rows, the statistic's law under
    redraws of the indicator from the score, ``p = (1 + k)/(B + 1)``; on a clustered fit, the
    chi-square reference; above the work cap, the chi-square reference under the large-call
    rule. :func:`members` passes every member the same ``family``, ``draws``, ``seed`` and
    ``work_rows``, so each one reaches the reading's reference and ``B``.

    Parameters
    ----------
    name : str
        The member's name, which keys its redraw stream.
    mechanism : {"propensity", "missingness", "treatment_observation", "intermediate"}
        The mechanism.
    level : str
        The level's label.
    role : {"estimated", "declared", "collaborative_working_model"}
        The score's role.
    indicator : ndarray
        ``(n,)`` the indicator :math:`D` of the level.
    score : ndarray
        ``(n,)`` the unclipped score :math:`s`.
    weights : ndarray
        ``(n,)`` row weights.
    cluster : ndarray or None
        ``(n,)`` cluster codes, or ``None`` for independent rows.
    bound : tuple of float
        The estimator's bound on the score.
    clipped : ndarray
        ``(n,)`` whether the bound moved each row's score.
    omission : str or None
        A label-free reason the member is not tested (:data:`IW_IN_SAMPLE`,
        :data:`IW_SELECTED`), or ``None``.
    floor : float
        The expected-count floor of the groups.
    family : int
        The Bonferroni family size ``m`` the finding is held to.
    draws : int or None
        ``draws=`` of :func:`inverse_weight_calibration`: ``None`` for the default and the cap,
        0 for the statistic alone, a positive count to force redraws.
    seed : int or None
        The reading's resolved seed; required when the member redraws.
    work_rows : int or None
        The rows every drawing member of the reading redraws, which the cap reads; ``None``
        counts this member's own rows.
    statistics : bool
        ``False`` builds the label-free eligibility and groups only, with no statistic, no
        draw and ``reference=None``.
    fold : ndarray or None
        ``(n,)`` each row's cross-fitting fold, which the groups rank within
        (:func:`fold_key`); ``None`` for a declared or in-sample score.
    replicates : ReplicateWeights or None
        The fit's replicate design over these ``n`` rows. It replaces the null variance and
        the cluster term with the replicate variance of the group moments, merges the groups
        to at most ``nu - IW_REPLICATE_MARGIN`` (:func:`merge_groups`), and refers the
        statistic to ``F(G, nu - G + 1)`` (``reference="replicate_f"``), with ``nu`` the
        design's degrees of freedom over the formed rows. ``None`` for no design.
    two_phase : PhaseTwoDesign or None
        The fit's two-phase design over these ``n`` rows. The groups form on the phase-two
        rows at the user's weights, their counts read the design weight ``user/pi*``, and the
        statistic is the Wald form of the augmented moment (:class:`PhaseTwoDesign`) with the
        population null term plus the sampling term as its covariance, referred to the
        chi-square law (``reference="chi_square_two_phase"``). ``None`` for no design.
    case_control : CaseControlDesign or None
        The fit's case-control design over these ``n`` rows. The statistic's variance is the
        stratified sandwich of the group moments over the design's resampling units, and the
        statistic is referred to its bootstrap-t law (``reference="case_control_bootstrap"``)
        or, under the sandwich method or above the work cap, to the chi-square law
        (``reference="case_control_sandwich"``); the sandwich method raises the floor to
        :data:`IW_CASE_CONTROL_SANDWICH_FLOOR`. ``None`` for no design.
    grouping : {"margin", "coarse"} or None
        How a replicate member merges its groups (:data:`_REPLICATE_GROUPING`, which ``None``
        reads). ``"coarse"`` also merges to at most ``max(2, nu // IW_REPLICATE_COARSE)``.

    Returns
    -------
    InverseWeightTest
        The member, untested when ``omission`` is set or a label-free condition fails.

    Raises
    ------
    ValueError
        When ``draws`` is invalid (:func:`draw_plan`), or redraws run without a seed.
    """
    if case_control is not None and case_control.method == "sandwich":
        floor = max(floor, IW_CASE_CONTROL_SANDWICH_FLOOR)
    d = np.asarray(indicator, dtype=float)
    s = np.asarray(score, dtype=float)
    w = np.asarray(weights, dtype=float)
    moved = np.asarray(clipped, dtype=bool)
    at_zero, at_one = s <= 0.0, s >= 1.0
    inside = ~(at_zero | at_one)
    # On a two-phase sample only the phase-two rows carry the level's indicator; the groups
    # form there at the user's weights, and the counts read the design weight user/pi*.
    sampled = np.ones(s.size, dtype=bool) if two_phase is None else two_phase.phase_two
    if two_phase is not None:
        w = np.where(sampled, two_phase.user / two_phase.sampling, 0.0)
    eligible_rows = inside & sampled
    folds = None if fold is None else np.asarray(fold)[eligible_rows]
    ranking = w if two_phase is None else two_phase.user
    codes = groups(s[eligible_rows], ranking[eligible_rows], floor, folds)
    formed = codes >= 0
    rows = np.flatnonzero(eligible_rows)[formed]
    code = codes[formed]
    # A replicate design states the whole variance, the cluster term included; a case-control
    # design's matched sets are its resampling units, not clusters.
    clusters = (
        None
        if cluster is None or replicates is not None or case_control is not None
        else np.asarray(cluster)
    )
    reason = omission
    design: ReplicateWeights | None = None
    nu: int | None = None
    if replicates is not None and rows.size:
        from ..data.replicates import replicate_df

        design = replicates.subset(rows)
        nu = replicate_df(design)
        if nu - IW_REPLICATE_MARGIN < 1:
            reason = reason or IW_REPLICATE_DF
        else:
            ceiling = nu - IW_REPLICATE_MARGIN
            if (grouping or _REPLICATE_GROUPING) == "coarse":
                ceiling = min(ceiling, max(2, nu // IW_REPLICATE_COARSE))
            code = merge_groups(code, w[rows], ceiling)
    if reason is None and clusters is not None and few_effective_clusters(clusters, w):
        reason = IW_FEW_CLUSTERS
    if reason is None and rows.size == 0:
        reason = IW_TOO_FEW
    tested = reason is None
    contradictions = (
        int(np.sum(sampled & at_zero & (d == 1.0)) + np.sum(sampled & at_one & (d == 0.0)))
        if statistics
        else 0
    )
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
        boundary=int(np.sum(sampled & ~inside)),
        bound=(float(bound[0]), float(bound[1])),
        clipped_share=float(np.mean(moved[sampled])) if sampled.any() else float("nan"),
        omission=reason,
        design_df=nu,
    )
    if rows.size == 0:
        return base
    ds, ss, ws = d[rows], s[rows], w[rows]
    count = int(code.max()) + 1
    mass = np.bincount(code, weights=ws, minlength=count)
    if not statistics:
        nan = float("nan")
        found = tuple(
            WeightGroup(
                lower=float(ss[code == g].min()),
                upper=float(ss[code == g].max()),
                n=int(np.sum(code == g)),
                expected=float(np.sum((ws * ss)[code == g])),
                observed=nan,
                moment=nan,
                z=nan,
                clipped_share=float(np.mean(moved[rows][code == g])),
            )
            for g in range(count)
        )
        return replace(base, groups=found)
    reference, chosen = draw_plan(
        family,
        rows.size if work_rows is None else work_rows,
        draws,
        clustered=clusters is not None,
        replicated=replicates is not None,
        two_phase=two_phase is not None,
        case_control=None if case_control is None else case_control.method,
    )
    moment = _observed_moment(name, ds, ss, ws, code)
    diagonal = np.bincount(code, weights=ws * ws * (1.0 - ss) / ss, minlength=count)
    variance = np.diag(diagonal)
    if two_phase is not None:
        # The augmented moment in the user's scale: u x e on the formed phase-two rows.
        us = two_phase.user[rows]
        target = np.zeros((s.size, count))
        target[rows, code] = us * (ds / ss - 1.0)
        moment, sampling = _two_phase_moment(target, two_phase.augment(target), two_phase)
        population = us * us / two_phase.sampling[rows] * (1.0 - ss) / ss
        variance = np.diag(np.bincount(code, weights=population, minlength=count)) + sampling
    elif design is not None:
        variance = _replicate_variance(ds, ss, ws, code, design)
    elif case_control is not None:
        curves = np.zeros((s.size, count))
        curves[rows, code] = ws * (ds / ss - 1.0)
        units, strata, cases = _case_control_units(curves, case_control)
        variance = _case_control_variance(units, strata, cases, case_control)
    elif clusters is not None:
        x = ds / ss - 1.0
        _, inverse = np.unique(clusters[rows], return_inverse=True)
        sums = np.zeros((int(inverse.max()) + 1, count))
        np.add.at(sums, (inverse, code), ws * x)
        own = np.bincount(code, weights=(ws * x) ** 2, minlength=count)
        variance = variance + sums.T @ sums - np.diag(own)
    # With clusters each group's null variance is the diagonal of the full covariance, the
    # within-cluster cross-products of the group included; it can be negative off PSD.
    own_variance = np.diag(variance)
    share = mass / mass.sum()
    error = float(np.sum(share * (moment / mass) ** 2))
    error_null = float(np.sum(share * own_variance / mass**2))
    z = np.full(count, np.nan)
    positive = own_variance > 0.0
    z[positive] = moment[positive] / np.sqrt(own_variance[positive])
    found = tuple(
        WeightGroup(
            lower=float(ss[code == g].min()),
            upper=float(ss[code == g].max()),
            n=int(np.sum(code == g)),
            expected=float(np.sum((ws * ss)[code == g])),
            observed=float(np.sum((ws * ds)[code == g])),
            moment=float(moment[g]),
            z=float(z[g]),
            clipped_share=float(np.mean(moved[rows][code == g])),
        )
        for g in range(count)
    )
    statistic, df, psd = _wald(
        moment,
        variance,
        clustered=clusters is not None
        or design is not None
        or two_phase is not None
        or case_control is not None,
    )
    if reason in (IW_FEW_CLUSTERS, IW_REPLICATE_DF):
        statistic, df = float("nan"), 0
    if not psd and reason is None:
        reason = IW_NOT_PSD
    finite = df > 0 and math.isfinite(statistic)
    p_value = float("nan")
    exceeded: int | None = None
    finding = False
    eligible = tested and reason is None
    if reference == "redraw" and finite:
        assert chosen is not None
        if seed is None:
            raise ValueError("the redraw reference needs a resolved seed.")
        lay = _draw_layout(ss, ws, code)
        exceeded = _exceedances(statistic, _member_draws(lay, chosen, iw_stream(seed, name)))
        p_value = (1 + exceeded) / (chosen + 1)
        finding = eligible and redraw_finding(exceeded, chosen, family)
    elif reference == "replicate_f" and finite:
        assert nu is not None
        p_value = replicate_p_value(statistic, df, nu)
        finding = eligible and _REPLICATE_FORM == "gated" and p_value < _alpha() / family
    elif reference == "case_control_bootstrap" and finite:
        assert chosen is not None and case_control is not None
        if seed is None:
            raise ValueError("the case-control bootstrap needs a resolved seed.")
        drawn = _case_control_draws(
            units, strata, cases, case_control, moment, df, chosen, iw_stream(seed, name)
        )
        exceeded = _exceedances(statistic, drawn)
        p_value = (1 + exceeded) / (chosen + 1)
        finding = (
            eligible and _CASE_CONTROL_FORM == "gated" and redraw_finding(exceeded, chosen, family)
        )
    elif reference == "case_control_sandwich" and finite:
        assert case_control is not None
        p_value = float(chi2.sf(statistic, df))
        # The fallback above the cap reads groups at the redraw floor, so only the sandwich
        # method, whose groups hold IW_CASE_CONTROL_SANDWICH_FLOOR, gives findings.
        finding = (
            eligible
            and _CASE_CONTROL_FORM == "gated"
            and case_control.method == "sandwich"
            and p_value < _alpha() / family
        )
    elif reference == "chi_square_two_phase" and finite:
        p_value = float(chi2.sf(statistic, df))
        finding = eligible and _TWO_PHASE_FORM == "gated" and p_value < _alpha() / family
    elif reference in ("chi_square_clustered", "chi_square_large") and finite:
        if reference == "chi_square_clustered" or _LARGE_CALL_FORM != "no_p_value":
            p_value = float(chi2.sf(statistic, df))
        gated = reference == "chi_square_clustered" or _LARGE_CALL_FORM == "gated"
        finding = eligible and gated and p_value < _alpha() / family
    if contradictions:
        # One row the score rules out falsifies the null with certainty, under any reference.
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
        draws=chosen if reference in ("redraw", "case_control_bootstrap") else None,
        exceedances=exceeded,
    )


def _replicate_variance(
    indicator: FloatArray,
    score: FloatArray,
    weights: FloatArray,
    code: IntArray,
    design: ReplicateWeights,
) -> FloatArray:
    """The replicate covariance of the group moments :math:`M_g = \\sum_g w (D/s - 1)`.

    Each replicate column multiplies the row weights with the score and groups held fixed, so
    the moment's replicate totals are ``n`` times :func:`~cleverly.inference.replicate.
    replicate_statistics` of the per-row contributions, and the covariance is ``n**2`` times
    :func:`~cleverly.inference.replicate.replicate_covariance`.
    """
    from ..inference.replicate import replicate_covariance

    count = int(code.max()) + 1
    curves = np.zeros((code.size, count))
    curves[np.arange(code.size), code] = weights * (indicator / score - 1.0)
    return code.size**2 * replicate_covariance(curves, design)


def replicate_p_value(statistic: float, groups: int, nu: int) -> float:
    """The p-value of a Wald statistic under the replicate reference ``F(G, nu - G + 1)``.

    The Wishart approximation reads ``W (nu - G + 1)/(nu G)`` as ``F(G, nu - G + 1)``, with
    ``G`` the covariance's rank and ``nu`` the design's degrees of freedom.

    Parameters
    ----------
    statistic : float
        The Wald statistic :math:`W`.
    groups : int
        The rank :math:`G` of the replicate covariance.
    nu : int
        The design's degrees of freedom; ``nu - groups + 1`` must be positive.

    Returns
    -------
    float
        The upper-tail probability.
    """
    second = nu - groups + 1
    if groups < 1 or second < 1:
        return float("nan")
    return float(f.sf(statistic * second / (nu * groups), groups, second))


def _wald(moment: FloatArray, variance: FloatArray, *, clustered: bool) -> tuple[float, int, bool]:
    """``(M' V^+ M, rank, psd)``; ``(nan, 0, False)`` on a clustered covariance not PSD."""
    if not clustered:
        diagonal = np.diag(variance)
        return float(np.sum(moment**2 / diagonal)), int(diagonal.size), True
    values, vectors = np.linalg.eigh((variance + variance.T) / 2.0)
    largest = float(np.max(np.abs(values)))
    if largest <= 0.0:
        return float("nan"), 0, True
    if bool(np.any(values < -_RANK_TOLERANCE * largest)):
        return float("nan"), 0, False
    keep = values > _RANK_TOLERANCE * largest
    projected = vectors[:, keep].T @ moment
    return float(np.sum(projected**2 / values[keep])), int(np.sum(keep)), True


def _by(test: InverseWeightTest) -> str:
    """How the p-value was computed, as a phrase after it."""
    if test.reference == "redraw" and test.draws is not None:
        return f" by {test.draws:,} redraws"
    if test.reference == "replicate_f":
        return f" by the replicate F reference on {test.design_df} degrees of freedom"
    if test.reference == "chi_square_two_phase":
        return " by the chi-square reference of the augmented two-phase moment"
    if test.reference == "case_control_bootstrap" and test.draws is not None:
        return f" by {test.draws:,} case-control bootstrap-t replicates"
    if test.reference == "case_control_sandwich":
        return " by the chi-square reference of the stratified case-control sandwich"
    if test.reference is not None:
        return " by the chi-square reference"
    return ""


def weight_finding(test: InverseWeightTest, level: float) -> str:
    """The sentence :attr:`~cleverly.validation.NuisanceDiagnostics.findings` lists for a member.

    Parameters
    ----------
    test : InverseWeightTest
        A member that is a finding.
    level : float
        The family level it was held to.

    Returns
    -------
    str
        The sentence. It never names the calibration slope, whose study filters findings on
        those words.
    """
    if test.contradictions:
        return (
            f"{test.name}: the score is 0 or 1 at {test.contradictions} rows whose observed "
            "level it rules out, so it cannot be the probability of that level. Review the "
            "learner before you change the model"
        )
    largest = test.largest
    where = (
        ""
        if largest is None
        else f"; the largest departure, z {largest.z:.2f}, is in the scores "
        f"{largest.lower:.3g} to {largest.upper:.3g}"
    )
    return (
        f"{test.name}: the inverse weights are not calibrated within groups of the score "
        f"(Wald {test.statistic:.1f} on {test.df} groups, p {test.p_value:.2g}{_by(test)}, "
        f"below the family level {level:.3g}){where}. Review the learner before you change "
        "the model"
    )


# ------------------------------------------------------------------ the members of a fit


#: One member, built by a call that takes the family's keywords (``statistics``, ``family``,
#: ``draws``, ``seed``, ``work_rows``), as :func:`member` does.
Spec = Callable[..., "InverseWeightTest"]


def members(
    result: TMLEResult,
    *,
    treatment_role: str | None,
    slopes: int,
    floor: float = IW_FLOOR,
    seed: int | None = None,
    draws: int | None = None,
    preview: dict[str, Any] | None = None,
    statistics: bool = True,
) -> InverseWeightCalibration:
    """Every member of a point TMLE fit, tested in one family with ``slopes`` slope tests.

    The members read the first cross-fitting draw (``result.nuisance``), as the model check
    does. The family size ``m`` is fixed from the members' label-free eligibility before any
    statistic or draw. The seed is resolved only when redraws run, through
    :func:`~cleverly.utils.random.resolve_assessment_seed`: ``seed``, then the fit's seed,
    then fresh entropy, which it notes.

    Parameters
    ----------
    result : TMLEResult
        A point fit the refusals of :mod:`cleverly.validation._weight_refusals` let through.
    treatment_role : str or None
        The treatment report's role, as :class:`~cleverly.validation.NuisanceDiagnostics`
        records it.
    slopes : int
        The calibration slopes the model check tests.
    floor : float
        The expected-count floor of the groups.
    seed : int or None
        An explicit seed for the redraws, or ``None`` for the fit's.
    draws : int or None
        ``draws=`` of :func:`inverse_weight_calibration`.
    preview : dict or None
        Collect the reference and work projection for default assessment.
    statistics : bool
        ``False`` builds each member's eligibility and groups only: no statistic, no draw, no
        seed resolved, ``reference=None`` and ``seed=None``. The family size is the same.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    data = result.data
    nuisance = result.nuisance
    config = result.config
    treatment = np.asarray(data.treatment, dtype=float)
    every = np.ones(data.n, dtype=bool)
    recorded = data.treatment_recorded if data.has_missing_treatment else every
    in_sample = bool(nuisance.folds.is_single)
    fitted = IW_IN_SAMPLE if in_sample else None
    sampled = getattr(data, "case_control", None)
    # A case-control fit's cluster column holds its matched sets, its resampling units.
    cluster = data.cluster if sampled is None else None
    case_control = None if sampled is None else _case_control_design(data, sampled)
    replicates = getattr(data, "replicates", None)
    record = getattr(data, "two_phase", None)
    state = getattr(nuisance, "design", None) if record is not None else None
    weights = np.asarray(data.weights, dtype=float)
    lower = float(config.missingness_bound)
    response_bound = (lower, 1.0)
    specs: list[Spec] = []
    omissions: list[str] = []
    # A learned score ranks within its cross-fitting folds (fold_key); a declared score is a
    # fixed function, read as it is.
    assignment = None if in_sample else np.asarray(nuisance.folds.assignment)

    def add(
        name: str,
        mechanism: Mechanism,
        level: str,
        role: Role,
        indicator: Any,
        score: FloatArray,
        rows: BoolArray,
        bound: tuple[float, float],
        clipped: BoolArray,
        omission: str | None,
    ) -> None:
        specs.append(
            functools.partial(
                member,
                name,
                mechanism,
                level,
                role,
                np.asarray(indicator, dtype=float)[rows],
                np.asarray(score, dtype=float)[rows],
                weights[rows],
                None if cluster is None else np.asarray(cluster)[rows],
                bound=bound,
                clipped=np.asarray(clipped, dtype=bool)[rows],
                omission=omission,
                floor=floor,
                fold=None if assignment is None or role == "declared" else assignment[rows],
                replicates=None if replicates is None else replicates.subset(rows),
                two_phase=None if state is None else _phase_two_design(result, state, name, rows),
                case_control=None if case_control is None else case_control.subset(rows),
            )
        )

    if nuisance.fits_treatment:
        propensity = nuisance.propensity
        # This diagnostic reads initial scores and their actual projection.
        # The automatic limit used by gr1 does not clip a free treatment fit.
        policy = getattr(nuisance.reduced, "treatment_policy", None)
        bounds = (
            (float(config.g_bounds[0]), float(config.g_bounds[1]))
            if policy is None
            else policy.working_bounds
        )
        moved = np.asarray(propensity.truncate(bounds).clipped, dtype=bool)
        role: Role
        if treatment_role == "collaborative_working_model":
            role, omission = "collaborative_working_model", IW_SELECTED
        elif nuisance.treatment_mechanism == "known":
            role, omission = "declared", None
        else:
            role, omission = "estimated", fitted
        for column, arm in enumerate(propensity.arms):
            label = str(data.arm_label(arm))
            add(
                f"propensity[{label}]",
                "propensity",
                label,
                role,
                treatment == arm,
                propensity.arm(arm),
                recorded,
                bounds,
                moved[:, column],
                omission,
            )
    else:
        omissions.append(IW_NO_TREATMENT)

    observation = nuisance.treatment_observation
    if observation is not None:
        values = np.asarray(observation, dtype=float)
        indicator = data.treatment_recorded.astype(float)
        if values.ndim == 2:
            # The per-arm outcome-adaptive design fits one recording factor per arm on that
            # arm's outcome prediction: a design factor of the collaborative search.
            for index, arm in enumerate(nuisance.arms):
                label = str(data.arm_label(arm))
                add(
                    f"treatment_observation[{label}]",
                    "treatment_observation",
                    label,
                    "estimated",
                    indicator,
                    values[:, index],
                    every,
                    response_bound,
                    values[:, index] < lower,
                    IW_SELECTED,
                )
        else:
            add(
                "treatment_observation",
                "treatment_observation",
                "recorded",
                "estimated",
                indicator,
                values,
                every,
                response_bound,
                values < lower,
                fitted,
            )

    if nuisance.missingness is not None:
        realised = nuisance.missingness_at_realised_arm(treatment)
        assert realised is not None
        # The per-arm outcome-adaptive design keeps its full-covariate model aside and
        # divides by a factor fitted on the arm's outcome prediction.
        design = nuisance.tilt_missingness is not None
        add(
            "missingness",
            "missingness",
            "recorded",
            "estimated",
            data.observed,
            realised,
            recorded,
            response_bound,
            realised < lower,
            IW_SELECTED if design else fitted,
        )

    value = result.intermediate_value
    if nuisance.intermediate is not None and data.intermediate is not None and value is not None:
        realised = nuisance.intermediate_at_realised_arm(treatment, value)
        assert realised is not None
        add(
            f"intermediate[{value:g}]",
            "intermediate",
            f"{value:g}",
            "estimated",
            np.asarray(data.intermediate, dtype=float) == float(value),
            realised,
            recorded,
            response_bound,
            realised < lower,
            fitted,
        )

    return assemble(
        result,
        specs,
        omissions,
        slopes=slopes,
        preview=preview,
        weights=weights,
        clustered=cluster is not None and replicates is None,
        replicated=replicates is not None,
        two_phase=state is not None,
        case_control=None if case_control is None else case_control.method,
        in_sample=in_sample,
        n_repeats=result.n_repeats,
        floor=floor,
        seed=seed,
        draws=draws,
        statistics=statistics,
        backend=data.backend,
    )


def _case_control_design(data: Any, record: Any) -> CaseControlDesign:
    """The case-control design of a fit's rows, at :data:`_CASE_CONTROL_METHOD`."""
    matched = record.design == "matched"
    return CaseControlDesign(
        case=np.asarray(data.outcome, dtype=float) == 1.0,
        sets=np.asarray(data.cluster, dtype=np.int64) if matched else None,
        prevalence=None if matched else float(record.prevalence),
        prevalence_se=0.0 if matched else float(record.prevalence_se),
        method=_CASE_CONTROL_METHOD,
    )


def _phase_two_design(result: Any, state: Any, name: str, rows: BoolArray) -> PhaseTwoDesign:
    """The two-phase design of a member read on the cohort rows ``rows``.

    Its augmentation regresses each column of the member's per-row moments on the phase-one
    columns with the fit's ``phase_one_learner``, cross-fitted on the cohort's folds among
    the phase-two rows not sampled with certainty, as the estimator fits :math:`G_n`. The
    learner's seed is fixed by the member's name, so a reading is reproducible.
    """
    from ..estimators._nuisance import cross_fit_predictions
    from ..learners.super_learner import resolve_learner

    record = result.data.two_phase
    estimator = result.estimator
    index = np.flatnonzero(rows)
    n = int(rows.size)
    phase_two = np.asarray(state.phase_two, dtype=bool)
    fit_mask = phase_two & ~np.asarray(state.certain, dtype=bool) & rows
    folds = result.nuisance.folds
    seed = zlib.crc32(name.encode("utf-8"))

    def augment(target: FloatArray) -> FloatArray:
        out = np.zeros((n, target.shape[1]))
        if not fit_mask.any():
            return out[index]
        learner = resolve_learner(
            estimator.phase_one_learner,
            task="regression",
            n_folds=estimator.learner_folds,
            random_state=seed,
        )
        for column in range(target.shape[1]):
            full = np.zeros(n)
            full[index] = target[:, column]
            predictions, _ = cross_fit_predictions(
                learner,
                record.phase_one,
                full,
                np.ones(n),
                folds,
                task="regression",
                predict_designs={"g": record.phase_one},
                fit_mask=fit_mask,
                n_jobs=estimator.n_jobs,
                units=np.arange(n, dtype=np.int64),
            )
            out[:, column] = predictions["g"]
        return out[index]

    return PhaseTwoDesign(
        phase_two=phase_two[index],
        user=np.asarray(record.user_weights, dtype=float)[index],
        sampling=np.asarray(state.sampling, dtype=float)[index],
        augment=augment,
    )


def _reading_size(
    eligible: Sequence[InverseWeightTest], slopes: int, *, analytic_design: bool
) -> tuple[int, int]:
    """Count tests for multiplicity and grouped rows for the cap independently."""
    family = slopes + sum(test.tested for test in eligible)
    work_rows = (
        0
        if analytic_design
        else sum(
            test.work if test.work is not None else sum(group.n for group in test.groups)
            for test in eligible
            if test.groups and test.omission != IW_FEW_CLUSTERS
        )
    )
    return family, work_rows


def assemble(
    result: Any,
    specs: Sequence[Spec],
    omissions: Sequence[str],
    *,
    slopes: int,
    weights: FloatArray,
    clustered: bool,
    in_sample: bool,
    n_repeats: int,
    floor: float,
    seed: int | None,
    draws: int | None,
    preview: dict[str, Any] | None = None,
    statistics: bool,
    backend: Any,
    seed_root: int | None = None,
    notes: Sequence[str] = (),
    balance_tables: bool = True,
    replicated: bool = False,
    two_phase: bool = False,
    case_control: Literal["bootstrap", "sandwich"] | None = None,
) -> InverseWeightCalibration:
    """Test ``specs`` in one family with ``slopes`` slope tests.

    The label-free pass fixes the family size and the work count before any statistic or
    draw, so the family is the same whatever the labels say.

    Parameters
    ----------
    result : Any
        The fit, read for its seed and for :func:`_cannot_show`.
    specs : sequence of Spec
        Each member's build, which takes the family's keywords.
    omissions : sequence of str
        Mechanisms with no member, and why.
    slopes : int
        The calibration slopes that share the family.
    weights : ndarray
        The fit's row weights, which :func:`_cannot_show` reads.
    clustered : bool
        Whether the members carry clusters.
    in_sample : bool
        Whether the scores are read on the rows they were fitted to.
    n_repeats : int
        The fit's cross-fitting draws.
    floor : float
        The expected-count floor of the groups.
    seed : int or None
        An explicit seed for the redraws.
    draws : int or None
        ``draws=`` of :func:`inverse_weight_calibration`.
    preview : dict or None
        Collect the reference and work projection for default assessment.
    statistics : bool
        ``False`` builds the eligibility only.
    backend : Any
        The data backend the reading records.
    seed_root : int or None
        The fit's own seed, used when ``seed`` is ``None`` for a fit that keeps it outside
        :func:`~cleverly.utils.random.resolve_assessment_seed`'s reach.
    notes : sequence of str
        Sentences the reading adds to what it cannot show.
    balance_tables : bool
        Whether the fit's balance tables take ``functions=``; without them the last general
        sentence names no keyword (:data:`IW_LEARNED_NO_TABLE`).
    replicated : bool
        Whether the members carry a replicate-weight design (:func:`draw_plan`).
    two_phase : bool
        Whether the members carry a two-phase design (:func:`draw_plan`).
    case_control : {"bootstrap", "sandwich"} or None
        The method of the members' case-control design (:func:`draw_plan`), or ``None``.

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    from ..utils.random import resolve_assessment_seed
    from .nuisance import CALIBRATION_FAMILY_ALPHA

    eligible = [build(statistics=False) for build in specs]
    family, work_rows = _reading_size(
        eligible, slopes, analytic_design=clustered or replicated or two_phase
    )
    reference: Reference | None = None
    chosen: int | None = None
    root: int | None = None
    if statistics or preview is not None:
        reference, chosen = draw_plan(
            family,
            work_rows,
            draws,
            clustered=clustered,
            replicated=replicated,
            two_phase=two_phase,
            case_control=case_control,
        )
    if preview is not None:
        grouped = tuple((test.name, sum(group.n for group in test.groups)) for test in eligible)
        bootstrap = reference == "case_control_bootstrap"
        units = sum(rows > 0 for _, rows in grouped) if bootstrap else work_rows
        preview.update(
            members=grouped,
            work_rows=work_rows,
            family_size=family,
            reference=reference,
            draws_per_member=chosen or 0,
            unit="bootstrap_replicates" if bootstrap else "indicator_draws",
            per_reading=units * (chosen or 0),
            may_fit_augmentation=two_phase and any(rows for _, rows in grouped),
        )
    if statistics:
        if reference in ("redraw", "case_control_bootstrap") and work_rows > 0:
            root = (
                int(seed_root)
                if seed is None and seed_root is not None
                else resolve_assessment_seed(result, seed)
            )
        tests = tuple(
            build(family=family, draws=draws, seed=root, work_rows=work_rows) for build in specs
        )
    else:
        tests = tuple(eligible)
    return InverseWeightCalibration(
        tests=tests,
        omissions=tuple(omissions),
        n_repeats=n_repeats,
        reported_repeat=REPORTED_DRAW,
        evaluation="in_sample" if in_sample else "out_of_fold",
        floor=float(floor),
        cannot_show=(
            *(
                sentence
                if balance_tables or sentence != _IW_CANNOT_SHOW[-1]
                else IW_LEARNED_NO_TABLE
                for sentence in _cannot_show(
                    result,
                    tests,
                    weights,
                    reference,
                    forced_seconds(family, work_rows) if reference == "chi_square_large" else None,
                )
            ),
            *notes,
        ),
        family_size=family,
        alpha=CALIBRATION_FAMILY_ALPHA,
        reference=reference,
        draws=chosen if reference in ("redraw", "case_control_bootstrap") else None,
        seed=root,
        backend=backend,
    )


def _cannot_show(
    result: Any,
    tests: Sequence[InverseWeightTest],
    weights: FloatArray,
    reference: Reference | None,
    seconds: float | None,
) -> tuple[str, ...]:
    extra = []
    estimator = getattr(result, "estimator", None)
    if getattr(result, "fitted_method", None) == "drtmle" and "Q" in tuple(
        getattr(estimator, "guard", ())
    ):
        extra.append(IW_DRTMLE)
    if any(test.clipped_share > 0.0 for test in tests):
        extra.append(IW_CLIPPED)
    # A case-control reading's variance is its design's, not the null variance the sentence
    # qualifies.
    case_control = reference in ("case_control_bootstrap", "case_control_sandwich")
    if weights.size and not np.allclose(weights, weights[0]) and not case_control:
        extra.append(IW_WEIGHTED)
    return (*iw_cannot_show((reference,), seconds=seconds), *extra)


def inverse_weight_calibration(
    result: Any, random_state: int | None = None, draws: int | None = None
) -> InverseWeightCalibration:
    """Test whether the inverse weights of a point or longitudinal TMLE fit are calibrated.

    For each mechanism level the clever covariate divides by (each treatment arm, the
    probability that the outcome or the treatment is recorded, the targeted intermediate
    level), the binned moments of :math:`D/s - 1` over groups of the unclipped score, a Wald
    statistic with the null variance of independent rows plus the fit's within-cluster term,
    and the binned chi-square calibration error as a descriptive size. On a longitudinal fit
    the members are each node's treatment factor on each regimen's followers (split by arm,
    weighted by a stochastic policy's probability of the arm, or the tilt of an incremental
    node), each node's censoring and competing factors, and per regimen the increments of the
    cumulative inverse weight in groups of the weight they can reach. On a blip projection they
    are each node fit's members, named by the node, and the pre-node retention's factors and
    their running product. On a conditional effect curve they are the producing fit's (the
    projection TMLE, or an EP curve's nuisance fit). On an augmented trial they are the
    treatment probability's two arms and the outcome's missingness probability at the row's
    own trial membership and arm, which is everything its estimator divides by. The members
    share one Bonferroni family with the calibration slopes of
    :meth:`~cleverly.assessment.DiagnosticsFacade.nuisance_models` (of the node fits on a
    blip projection; of the calibration check on an augmented trial). A member is a finding
    or nothing: ``passed`` is ``False`` or ``None``.

    On independent rows the p-value is ``(1 + k)/(B + 1)`` over ``B`` redraws of each level's
    indicator from the score, exact for a declared mechanism; on an out-of-fold learned score
    the redraw holds the score fixed. A clustered fit uses the chi-square reference with the
    within-cluster term. The default ``B = max(2000, 400 m)``, for a family of ``m`` tests,
    runs while ``B`` times the rows redrawn stays within two billion drawn indicators (about
    11 seconds); above that ``B`` is reduced, down to ``200 m``, and below that the reading
    uses the chi-square reference and says so.

    Parameters
    ----------
    result : TMLEResult, LongitudinalResult, BlipProjectionResult, AdaptiveTMLEResult or Any
        A point fit of ``TMLE``, ``CTMLE`` or ``DRTMLE`` with an arm-coded treatment, a
        longitudinal fit of ``LTMLE``, ``SDR``, ``IPSI``, ``SurvivalDRTMLE``, an analytic
        ``RieszLTMLE`` or ``SurvivalCTMLE`` (whose collaborative members print numbers
        only), a blip projection, an augmented trial, or a conditional effect curve that
        keeps its producing fit.
    random_state : int or None, default=None
        The seed of the redraws. ``None`` uses the fit's seed, or fresh entropy on an unseeded
        fit; the seed used is recorded in ``seed``. On a seeded fit the default call reads the
        same p-values as ``result.diagnostics.nuisance_models()``; on an unseeded fit, pass
        that reading's ``seed``.
    draws : int or None, default=None
        The redraws per member. ``None`` uses the default and the work cap; a positive count
        forces that many redraws past the cap and must be at least ``20 m``; 0 gives the
        statistics with no p-value. A clustered fit takes only ``None`` or 0. Under every
        choice, a row at score 0 that received the level, or at 1 that did not, falsifies the
        null with certainty: its member has ``p_value`` 0 and, when tested, a finding.

    Returns
    -------
    InverseWeightCalibration
        One member per mechanism level, with the groups each one tested.

    Raises
    ------
    CapabilityError
        On a fit the tools do not read: a non-TMLE estimator, an exposure ranking (read each
        kept fit instead), an effect-modification curve that keeps no producing fit, a
        sampling or replicate-weight design, a continuous point treatment, or a direct
        ``riesz_tmle`` fit. The record names the reason and an alternative.
    ValueError
        When ``draws`` is negative, positive and below ``20 m``, or positive on a clustered
        fit.

    Examples
    --------
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly.datasets import make_linear_ate
    >>> from cleverly.estimators import TMLE
    >>> from cleverly.validation import inverse_weight_calibration
    >>> frame, _ = make_linear_ate(n=400, seed=0)
    >>> result = TMLE(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(max_iter=1000),
    ...     n_folds=3,
    ...     q_bounds=(-20.0, 20.0),
    ...     random_state=0,
    ... ).fit(frame, outcome="Y", treatment="A").single()
    >>> reading = inverse_weight_calibration(result)
    >>> [test.name for test in reading.tests]
    ['propensity[0]', 'propensity[1]']
    >>> reading.reference, reading.draws, reading.seed
    ('redraw', 2000, 0)
    >>> reading.passed is True
    False
    """
    from ._weight_refusals import weight_tools_refusal
    from .nuisance import _nuisance_diagnostics

    refusal = weight_tools_refusal(result, "inverse_weight_calibration()", design_forms=True)
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    if str(getattr(result, "assessment_family", "point")) in (
        "augmented_trial",
        "mediation",
        "continuous_survival",
        "continuous_longitudinal",
    ):
        from ._weight_families import family_weight_reading

        return family_weight_reading(result, seed=random_state, draws=draws)
    if str(getattr(result, "assessment_family", "point")) == "effect_modification":
        from ._learner_families import curve_route

        route = curve_route(result)
        assert route is not None
        return inverse_weight_calibration(route[0], random_state=random_state, draws=draws)
    if str(getattr(result, "assessment_family", "point")) == "longitudinal":
        from ._weight_longitudinal import attach_longitudinal_weights
        from .longitudinal import _longitudinal_nuisances

        report = attach_longitudinal_weights(
            result, _longitudinal_nuisances(result), seed=random_state, draws=draws
        )
        assert report.weight_calibration is not None
        return report.weight_calibration
    if str(getattr(result, "assessment_family", "point")) == "blip":
        from ._weight_longitudinal import blip_weight_reading

        return blip_weight_reading(result, seed=random_state, draws=draws)
    reading = _nuisance_diagnostics(
        result, weight_seed=random_state, weight_draws=draws
    ).weight_calibration
    assert reading is not None
    return reading
