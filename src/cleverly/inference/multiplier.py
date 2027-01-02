r"""Simultaneous confidence bands via the multiplier bootstrap.

Reporting several estimands with a 95% interval each does not give 95% confidence
that *all* of them contain their truth: with correlated estimates the joint coverage is
somewhere below that, and the usual fix (Bonferroni) is needlessly wide precisely because
the estimates are correlated.

The multiplier bootstrap uses the influence curves, which are already available,
to get the joint distribution right.  Draw i.i.d. mean-zero, unit-variance
multipliers :math:`\xi_i` and form

.. math::

    R^*_{b,j} = \frac{1}{n}\sum_i \xi_{b,i}
                \bigl(\mathrm{IC}_{i,j} - \overline{\mathrm{IC}}_j\bigr),
    \qquad
    t^*_b = \max_j \frac{|R^*_{b,j}|}{\widehat{se}_j}.

The :math:`1 - \alpha` quantile :math:`\hat c` of :math:`t^*` is the critical value.
Because :math:`\hat c` adapts to the observed correlation, it sits between the pointwise
critical value (1.96) and the Bonferroni one, and collapses to 1.96 when only one estimand
is requested.  No resampling of the data is involved, so this costs one matrix product per
block of replicates.

The default band
----------------

``simultaneous_bands()``, ``median_bands()`` and every estimator with a band default to
``band_scale="logit"``, ``kind="mammen"`` and ``n_replicates=10_000`` (``n_multiplier`` on
an estimator).  The band-finite-sample review of the six-regimen ``longitudinal-sdr`` cell
chose them; ``docs/technical-reference/inference.md`` gives the evidence and which rows
measure them.

**Why the transform.**  A band :math:`\hat\psi_j \pm \hat c\,\widehat{se}_j` is a Wald
interval at a larger critical value, and for a probability its standard error moves with
its estimate: an estimate above 0.5 that comes out high has a small standard error, so the
interval misses on one side more often than the nominal rate.  At the band's critical value
that tail is where joint coverage is lost.  Under ``band_scale="logit"`` an estimate with
known :attr:`~cleverly.inference.ParameterEstimate.bounds` :math:`(a, b)` is banded on
:math:`f(\psi) = \operatorname{logit}((\psi - a) / (b - a))`, which is the logit of a
probability and the ``atanh`` of a difference of two probabilities, and mapped back.  The
band stays inside the parameter's range, and its limits are no longer symmetric around the
estimate.  Every other estimand keeps its own inference scale (the log scale for a ratio).
A bounded estimate on or outside its range with a positive standard error has no logit
band: the functions here raise, and a fit skips its band and says why in ``summary()``.
Pointwise intervals stay on the identity scale.

**Why the critical value is the same on either scale.**  The delta method carries column
:math:`j` to the transformed scale by multiplying its influence curve and its standard
error by the same factor :math:`f'(\hat\psi_j)`.  The max-t statistic divides one by the
other, so its law, and :math:`\hat c`, do not change.  Only the band limits move.

**Why Mammen.**  First-order theory ties the multiplier kinds: Chernozhukov, Chetverikov
and Kato (2013, Theorems 3.1 and 3.2; 2017, Corollary 4.2) and Chernozhukov, Chetverikov,
Kato and Koike (2022, Theorem 2.2) give one bound for every multiplier that meets their
moment condition.  Mammen's two-point law also matches :math:`E\xi^3 = 1`.  Deng and Zhang
(2020) prove a faster rate for a wild bootstrap with that third moment, and their
simulations on skewed data rank Mammen first.  The influence curve of a binomial outcome is
skewed.  No theorem ranks the kinds for this studentized statistic, so Mammen is a default
chosen between first-order equivalent kinds, and ``"rademacher"`` stays available.

**Why 10,000 draws.**  At 1,000 or 2,000 draws the Monte Carlo error of a 95% quantile of
:math:`t^*` is a visible part of a band's coverage error.  The faster Mammen fill below
keeps 10,000 draws affordable.

**Why no bootstrap-t.**  The standard error is held fixed in every draw.  A bootstrap-t
that re-estimates it per draw on the identity scale calibrates a statistic the band does
not invert, and none of the results cited above analyses a maximum with the standard
error re-estimated in each resample.  The bootstrap-t of the transformed
statistic was computed on the registered draws of the ``longitudinal-sdr`` cell and
covered less than the fixed-SE band.  A resample can also omit every unit that carries a
sparse column, which makes its critical value unbounded; a multiplier keeps every unit in
every draw.  Hall (1986) notes that a fixed-variance bootstrap leaves a one-sided term of
order :math:`n^{-1/2}`, so this module claims first-order validity only.

**Why a t reference is an option.**  ``band_reference="t"`` keeps :math:`\hat c` and bands
estimate :math:`j` at :math:`c_j = F^{-1}_{t,\nu_j}(\Phi(\hat c))`, the same two-sided tail on
its own Student t reference, with :math:`\nu_j` the Kish count of its centred curve raised to 5
(:func:`t_critical_values`).  A coordinate whose estimate rests on a few large curve terms gets
a low :math:`\nu_j` and a wider band.  As :math:`n` grows, :math:`\nu_j \to \infty` and the
band tends to the default one, so it inherits the first-order results above and nothing more;
:math:`c_j / \hat c - 1 = (\hat c^2 + 1)/(4\nu_j) + O(\nu_j^{-2})`.  The construction is a
normal copula on univariate t margins (Pallmann, Ritz and Hothorn, 2018, section 2.4), and the
df is Fay and Graubard's (2001, appendix B) realised-term count.  No source derives a df for an
influence-curve estimator, so the rule is a tuning choice whose finite-sample claim rests on the
``band-t-reference`` study alone, cell by cell, and the default stays ``"normal"``.  The claim
is joint coverage only: a sparse coordinate can over-cover inside a band that covers jointly.

Where the time goes, and why the block is sized in bytes
--------------------------------------------------------

A profile of this path reads "92-95% multiplier generation", which points at the
random draw and is misleading.  Split at ``n = 100,000`` with a 256-replicate block:

============================================  =========  ======
step                                          ms         share
============================================  =========  ======
``rng.integers`` -- *the seeded draw itself*      3.5      2%
``np.unpackbits`` -- bits to ``uint8``            1.7      1%
expanding those bits to a float64 matrix        159.0     89%
``xi @ centred`` -- the ``dgemm``                12.6      7%
============================================  =========  ======

Drawing the bits is 2% of it.  Turning one bit per element into a float64 -- and
writing a 205 MB array to hold the result -- is the other 89%, and both halves of
that are avoidable without touching the draw.

So the multipliers are expanded **in place, into a preallocated buffer**, with the
block sized by *bytes* rather than by replicates: the optimum tracks the buffer's
footprint against the cache and the allocator, not the replicate count, and a fixed
block that is comfortable at ``n = 10,000`` allocates two gigabytes at
``n = 1,000,000``.  Measured at ``n = 100,000``, ``B = 512``: 292 ms at a 256-replicate
block (205 MB), 135 ms at 64 (51 MB), 258 ms at 4 (3 MB).  At ``n = 1,000,000`` the
same curve peaks at an 8-replicate block, which is the same footprint again.

**The block size does not change the draw.**  ``rng.integers(0, 256, ..., uint8)``
fills from buffered 32-bit words, so a block that is a multiple of four consumes a
whole number of words and leaves the byte stream where the next block picks it up:
every block hands replicate ``b`` the same multipliers.  That is a property of numpy's
filling and not a promise it makes, so
:func:`tests.unit.test_inference.TestSimultaneousBands.test_the_block_size_does_not_change_the_multipliers`
pins it rather than this docstring asserting it.

The *critical value* then follows to rounding rather than exactly, because ``xi @
centred`` is a ``dgemm`` whose blocking depends on its operand shape and the sum over
``n`` can be accumulated in a different order at a different block.  Measured at a
relative 1e-15 -- far below what a Monte Carlo quantile means, and worth stating
rather than papering over.

The remaining float64 expansion could be reduced with lower-precision arithmetic, but that would
change a reported quantity and requires independent numerical and statistical acceptance evidence;
it is deliberately not done here.

Gaussian multipliers need no resampling at all
----------------------------------------------

For ``kind="normal"`` the draws are a linear map of a Gaussian, so

.. math::

    R^*_b = \frac{1}{n} \xi_b^\top C
    \;\sim\; N\!\left(0, \; \frac{C^\top C}{n^2}\right),
    \qquad C = \mathrm{IC} - \overline{\mathrm{IC}},

*exactly*.  Sampling that :math:`m`-dimensional normal directly costs
:math:`O(n m^2 + B m^2)` instead of :math:`O(B n m)` and never allocates a
``(B, n)`` array -- at n=100,000 the critical value takes about 5 ms instead of
1.5 s.

Why that speed is not free, and why the default is not ``"normal"``
-------------------------------------------------------------------

The closed form exists *because* the Gaussian max-t law depends on the influence
curves only through their covariance.  Everything above second moments is discarded,
so ``kind="normal"`` cannot distinguish a heavy-tailed influence curve from a
Gaussian one with the same covariance -- it is a plug-in normal approximation, not a
resampling scheme, which is precisely why it is orders of magnitude cheaper.

The two-point multipliers keep that information: conditional on the data the draws
have the same covariance but their higher conditional moments depend on the actual
:math:`C_i`, so influential observations still register.  That matters here, because
a TMLE influence curve carries :math:`1/g(W)` and a positivity problem gives it
exactly the leverage the Gaussian approximation smooths away.  Simulated against a
brute-force max-t distribution, with a clever covariate under weak overlap:

===========  ======  ===============  ================  ==============
regime       n       truth            ``"normal"``      ``"rademacher"``
===========  ======  ===============  ================  ==============
gaussian     2,000   2.3193           +0.013 (95.2%)    +0.014 (95.2%)
overlap        200   2.1637           +0.139 (96.7%)    -0.019 (94.0%)
overlap      2,000   2.2539           +0.070 (95.9%)    -0.017 (94.7%)
===========  ======  ===============  ================  ==============

Under a well-behaved influence curve the three kinds are interchangeable.  Under
leverage ``"normal"`` is biased conservative -- bands several percent wider than the
data warrant -- and the bias does not wash out by n = 2,000.

So the default is a two-point kind.  ``"rademacher"`` has the minimal fourth moment
(:math:`E\xi^4 = 1`, against 3 for a Gaussian), which minimises the variability of the
bootstrap distribution.  ``"mammen"`` additionally matches :math:`E\xi^3 = 1`, the term an
Edgeworth expansion wants, which is why it is the default (above).
Reach for ``"normal"`` when ``n`` is large, the influence curves are well behaved, and
the resampling cost actually shows up in a profile -- it is an opt-in speed trade,
not a free one.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:  # pragma: no cover - typing only
    from .._summary import Detail, Summary

from .. import _cautions as annotations_for
from .._cautions import Caution
from .._inference_status import (
    CONSTANT_ARM_CELL_STATUS,
    FEW_CLUSTER_THRESHOLD,
    NO_CONSTANT_ARM_BANDS,
    OUT_OF_RANGE_STATUS,
    SEPARATED_SCORE_STATUS,
)
from .._support import UNCLASSIFIED, Support
from .._typing import BoolArray, FloatArray, IntArray
from ..exceptions import CapabilityError, Refusal, RefusalReason, refuse_inference
from ..utils.random import note_fresh_entropy
from .cluster import band_scores
from .delta import Transform
from .influence import ParameterEstimate, _flag_band, kish_count, with_precedent_status

#: Why no band covers an estimate with a Student t reference.
T_REFERENCE_BAND_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "simultaneous_bands() has no joint result for an estimate with a Student t reference. "
    f"The estimate reads fewer than {FEW_CLUSTER_THRESHOLD} effective clusters (the count "
    "of clusters with positive weight mass, corrected for how unevenly the mass is spread), "
    "fewer than that many clusters or rows, or few sampling units of a replicate design, decide "
    "it, "
    "or it is averaged over cross-fitting folds, and no source read here gives a "
    "simultaneous band calibrated to a t reference.",
    alternative="Report the pointwise intervals, which use the t reference. On a fit with no "
    "clusters, or with replicate weights, band_reference='t' gives each estimate its own t "
    "critical value.",
    roadmap="F28",
)

#: The widening of a coefficient's own t quantile over its replicate design's above which a normal
#: band is refused.  A term that every sampling unit decides stays below 1%.
_FEW_UNITS_WIDENING = 0.05

#: Why no band covers an estimate of a fit with ``variance="policy_weighted"``.
POLICY_VARIANCE_BAND_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "simultaneous_bands() needs a joint covariance matrix, and under "
    "variance='policy_weighted' the fit defines the variance of each linear functional as a "
    "maximum of two variances, not a matrix.",
    alternative=(
        "Report the pointwise intervals, or refit with variance='influence_curve' for a band."
    ),
)

#: Why no band covers an estimate with the boundary-node supplement (X54 part (i)).
BOUNDARY_NODE_BAND_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "simultaneous_bands() draws its multiplier process from the influence curves, and an "
    "estimate with the boundary-node supplement adds a variance that the curves do not "
    "carry, so the band's critical value would not cover it.",
    alternative=(
        "Report the pointwise intervals, or report horizons at which the followers of every "
        "regimen hold both outcome values."
    ),
)

#: Why no band covers an estimate whose variance is the cluster jackknife's (X54 part (c)).
JACKKNIFE_BAND_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "simultaneous_bands() draws its multiplier process from the influence curves, and an "
    "estimate of a cluster_variance='jackknife' fit reports the leave-one-cluster-out "
    "variance, which the curves do not carry, so the band's critical value would not match "
    "the pointwise intervals.",
    alternative=(
        "Report the pointwise intervals, or refit with cluster_variance='influence_curve' for "
        "a band."
    ),
    roadmap="F28",
)


def cluster_codes_refusal(names: Sequence[str], given: int | None, needed: int) -> Refusal:
    """Why a band over clustered estimates needs the fit's cluster codes (X149-F1).

    Parameters
    ----------
    names : sequence of str
        The clustered estimates of the family.
    given : int or None
        The distinct codes passed as ``cluster``, ``None`` when none were passed.
    needed : int
        The largest cluster count among ``names``.

    Returns
    -------
    Refusal
        The refusal, with code ``invalid_declaration``.
    """
    passed = "no cluster codes were passed" if given is None else f"cluster holds {given} codes"
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{', '.join(names)} read the cluster variance of {needed} clusters, but {passed}. "
        "The multiplier draws must perturb whole clusters, the unit the standard errors "
        "read; one draw per row gives a critical value that ignores the within-cluster "
        "correlation, and the band can be narrower than the pointwise intervals.",
        alternative=(
            "Pass the fit's cluster codes, cluster=result.data.cluster, or use the fit's own "
            "band in result.simultaneous."
        ),
    )


def _check_cluster_codes(
    items: Sequence[tuple[str, ParameterEstimate]], cluster: IntArray | None
) -> None:
    """Refuse a band whose multiplier unit is not the clustered estimates' unit (X149-F1).

    An estimate is clustered when it reads fewer clusters than rows. The given codes must
    then hold at least that many clusters, and fewer than the rows: a band drawn per row, or
    over a coarser grouping, standardizes the draws by the wrong unit. A finer grouping that
    is not one code per row is not detected; an estimate built on a subset of the fit's
    codes needs fewer clusters than the codes hold, so the count cannot be matched exactly.
    """
    clustered = [
        (name, int(estimate.n_clusters))
        for name, estimate in items
        if estimate.n_clusters is not None and estimate.n_clusters < estimate.n
    ]
    if not clustered:
        return
    needed = max(count for _, count in clustered)
    given = None if cluster is None else int(np.unique(np.asarray(cluster).reshape(-1)).size)
    rows = items[0][1].n
    if given is None or given < needed or (given >= rows and needed < rows):
        raise CapabilityError.from_refusal(
            cluster_codes_refusal([name for name, _ in clustered], given, needed)
        )


#: Why no band covers the known-regime values or contrasts of a learned-rule fit (X11 (c2)).
KNOWN_REGIME_BAND_REFUSAL = Refusal(
    RefusalReason.INFERENCE_GAP,
    "simultaneous_bands() has no joint result over a learned-rule value, the known-regime "
    "values beside it (ey_known_regime) and their contrasts (ate_learned_rule, or "
    "ate_optimal_rule beside the value of the optimal rule). Joint normality of the stack "
    "gives each contrast's own interval, and a band over a data-adaptive value and fixed "
    "regimes has no witness (X11 (c2) in docs/roadmap.md).",
    alternative=(
        "Report the pointwise intervals, or pass simultaneous_bands() the estimates without "
        "the ey_known_regime, ate_learned_rule and ate_optimal_rule ones."
    ),
    roadmap="X11",
)


def constant_arm_band_refusal(names: Sequence[str]) -> Refusal:
    """Why no band covers a family that holds an estimate with a constant arm cell.

    Parameters
    ----------
    names : sequence of str
        The members whose status is :data:`CONSTANT_ARM_CELL_STATUS`.

    Returns
    -------
    Refusal
        The ``inference_gap`` refusal :func:`simultaneous_bands` and :func:`median_bands`
        raise, whose condition is the line a fit's summary prints.
    """
    return Refusal(
        RefusalReason.INFERENCE_GAP,
        NO_CONSTANT_ARM_BANDS.format(names=", ".join(names)),
        alternative=(
            "Report the pointwise estimates; a band needs two observed outcome values in "
            "every treatment arm of every stratum its estimates read."
        ),
    )


__all__ = [
    "BAND_DF_FLOOR",
    "DEFAULT_BAND_REFERENCE",
    "DEFAULT_BAND_SCALE",
    "DEFAULT_KIND",
    "DEFAULT_N_REPLICATES",
    "BandReference",
    "BandScale",
    "SimultaneousBands",
    "band_columns",
    "band_member",
    "band_support_columns",
    "check_band_draws",
    "check_band_reference",
    "constant_arm_band_refusal",
    "constant_arm_members",
    "median_bands",
    "multiplier_critical_value",
    "out_of_range",
    "simultaneous_bands",
    "t_critical_values",
]

MultiplierKind = Literal["rademacher", "mammen", "normal"]

#: The scale a band is built on.  ``"logit"`` bands a parameter with known
#: :attr:`~cleverly.inference.ParameterEstimate.bounds` on the logit of its position in that
#: range; ``"identity"`` bands every parameter on its own inference scale.
BandScale = Literal["logit", "identity"]

_BAND_SCALES: tuple[str, ...] = ("logit", "identity")

#: The reference distribution of each estimate's band.  ``"normal"`` bands every estimate at
#: the multiplier critical value :math:`c`; ``"t"`` bands estimate :math:`j` at
#: :math:`c_j = F^{-1}_{t, \nu_j}(\Phi(c))`, the same two-sided tail on its own Student t
#: reference (:func:`t_critical_values`).
BandReference = Literal["normal", "t"]

_BAND_REFERENCES: tuple[str, ...] = ("normal", "t")

#: The degrees of freedom below which a ``"t"`` band does not go: :math:`\nu_j` is the Kish
#: count of the estimate's centred curve, raised to this floor.
BAND_DF_FLOOR: float = 5.0

#: The default band: the scale, the multiplier kind and the draws every band function and
#: estimator uses unless told otherwise (the module docstring says why).
DEFAULT_BAND_SCALE: BandScale = "logit"
DEFAULT_BAND_REFERENCE: BandReference = "normal"
DEFAULT_KIND: MultiplierKind = "mammen"
DEFAULT_N_REPLICATES: int = 10_000

#: Target footprint of the multiplier buffer, in bytes.  The block is derived from this
#: and ``n`` rather than fixed, because what the timing tracks is the footprint: see the
#: module docstring for the measured curve at two sample sizes.
_BLOCK_BYTES = 32 << 20

#: Bounds on the derived block.  The lower one keeps the ``dgemm`` wide enough to be worth
#: calling at very large ``n``; the upper one keeps the buffer from growing past the target
#: at small ``n``, where the whole thing fits in cache anyway.  Both are multiples of four,
#: which is what keeps the drawn byte stream independent of the block -- see the docstring.
_MIN_BLOCK = 4
_MAX_BLOCK = 256


def _block_size(n_rows: int, n_replicates: int) -> int:
    """Replicates per pass: a byte budget, clamped, rounded down to a multiple of four."""
    wanted = _BLOCK_BYTES // max(1, n_rows * 8)
    block = min(_MAX_BLOCK, max(_MIN_BLOCK, int(wanted)))
    block -= block % 4
    return max(_MIN_BLOCK, min(block, max(1, n_replicates)))


@dataclass(frozen=True)
class SimultaneousBands:
    """Joint confidence bands across several estimands.

    Parameters
    ----------
    critical_value : float
        Multiplier the pointwise standard errors are scaled by.
    bands : dict of str to tuple of float
        One joint interval per estimand alias.
    alpha : float
        Joint significance level the bands hold at.
    n_replicates : int
        Multiplier draws behind the critical value.
    kind : str
        Distribution the multiplier weights were drawn from.
    draw_critical_values : tuple of float
        On a repeated longitudinal fit, the critical value of each draw of the
        cross-fitting split, whose median is :attr:`critical_value`. Empty otherwise.
    cautions : tuple of Caution, default=()
        What may make the joint band misleading.
    assumptions : tuple of str, default=()
        What the joint band assumes.
    support : Support, default=UNCLASSIFIED
        What the package states about the evidence for the joint band. A direct call to
        :func:`simultaneous_bands` or :func:`median_bands` leaves the study unclassified
        but carries the hidden-variance flags of the included estimates. A fit sets it
        from its row, the band options, the draws and the support of its estimates, and for a t
        band also from its shape. Where the row requires a particular family and confidence
        level, the set of estimands left after exclusions and the level given by ``1 - alpha``
        must both match the study.
    band_scale : {"logit", "identity"}, default="identity"
        The scale the bands were requested on.
    scales : dict of str to str, default={}
        The scale each estimand's band was built on: ``"logit"`` for a parameter in
        ``(0, 1)``, ``"range_logit"`` for one in another known range, ``"log"`` for a ratio,
        the name of an explicit transform, or ``"identity"``.
    reference : {"normal", "t"}, default="normal"
        The reference each band was calibrated on: the multiplier critical value for every
        estimand, or each estimand's own Student t quantile at the same tail.
    reference_df : dict of str to float, default={}
        Under ``reference="t"``, each estimand's degrees of freedom :math:`\\nu_j`: the Kish
        count of its centred curve, raised to :data:`BAND_DF_FLOOR`, or ``inf`` for a zero
        curve. Empty under ``"normal"``.
    critical_values : dict of str to float, default={}
        Under ``reference="t"``, the critical value :math:`c_j` each estimand's band used.
        Empty under ``"normal"``, where every band uses :attr:`critical_value`.
    critical_rule : {"multiplier", "sidak"}, default="multiplier"
        How :attr:`critical_value` was found. ``"sidak"`` when an estimate adds the covariance
        between folds of a learned rule (:attr:`~cleverly.ParameterEstimate.folds`): the
        multiplier draws do not hold that part, so the band takes the critical value of as many
        independent normal estimates, and :attr:`n_replicates` and :attr:`kind` are not read.
    """

    critical_value: float
    bands: dict[str, tuple[float, float]]
    alpha: float
    n_replicates: int
    kind: str
    draw_critical_values: tuple[float, ...] = ()
    cautions: tuple[Caution, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    assumptions: tuple[str, ...] = field(
        metadata={"interval_annotation": True}, default=(), compare=False, repr=False, kw_only=True
    )
    support: Support = UNCLASSIFIED
    band_scale: str = "identity"
    scales: dict[str, str] = field(default_factory=dict)
    reference: str = "normal"
    reference_df: dict[str, float] = field(default_factory=dict)
    critical_values: dict[str, float] = field(default_factory=dict)
    critical_rule: str = "multiplier"

    @property
    def pointwise_critical_value(self) -> float:
        """The critical value a single-estimand interval would have used."""
        from scipy import stats

        return float(stats.norm.ppf(1.0 - self.alpha / 2.0))

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per estimand: the lower and upper limit of its band.

        Parameters
        ----------
        backend : str or None, default=None
            The dataframe library to return, such as ``"pandas"`` or ``"polars"``; ``None``
            uses the default one.

        Returns
        -------
        dataframe
            The columns ``estimand``, ``lower``, ``upper``, ``scale`` (the scale each band
            was built on), and the label of the whole band on every row: ``support``,
            ``support_reason``, ``support_evidence`` and ``support_limits``, in ``backend``.
        """
        from ..utils.frames import frame_from_dict

        return frame_from_dict(
            {
                "estimand": list(self.bands),
                "lower": [float(low) for low, _ in self.bands.values()],
                "upper": [float(high) for _, high in self.bands.values()],
                "scale": [self.scales.get(name, "identity") for name in self.bands],
                **band_support_columns(self, list(self.bands), "support"),
            },
            backend=backend,
        )

    def summary(self, *, detail: Detail = "short") -> Summary:
        """A printable report of the bands, laid out like a statsmodels summary.

        Parameters
        ----------
        detail : {"short", "full"}, default "short"
            ``"full"`` adds the critical value a single interval would use.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text, with the parts as data.
        """
        from .._summary import check_detail
        from ._summaries import bands_summary

        return bands_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._summaries import bands_repr

        return bands_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


def band_support_columns(
    band: SimultaneousBands, names: Sequence[str], prefix: str
) -> dict[str, list[Any]]:
    """The label of a band as table columns, on each row the band covers.

    The label belongs to the band as a whole and can differ from the label of a row's own
    estimate, so a table that prints joint limits prints both.

    Parameters
    ----------
    band : SimultaneousBands
        The band.
    names : sequence of str
        The estimand of each table row, in row order.
    prefix : str
        The first part of every column name.

    Returns
    -------
    dict of str to list
        ``<prefix>``, the label, then ``<prefix>_reason``, ``<prefix>_evidence`` and
        ``<prefix>_limits``, the last two joined by ``;``. The reason is present for a supported
        band too, so a table read without its fit still says what was measured. Every value is
        ``None`` on a row the band leaves out.
    """
    support = band.support
    values = {
        prefix: support.label,
        f"{prefix}_reason": support.reason,
        f"{prefix}_evidence": ";".join(support.evidence),
        f"{prefix}_limits": ";".join(support.limits),
    }
    return {
        column: [value if name in band.bands else None for name in names]
        for column, value in values.items()
    }


def band_columns(
    band: SimultaneousBands | None,
    names: Sequence[str],
    prefix: str,
    limits: Mapping[str, tuple[float, float]] | None = None,
) -> dict[str, list[Any]]:
    """The limits and the label of a band as table columns, matched to rows by name.

    Parameters
    ----------
    band : SimultaneousBands or None
        The band, or ``None`` on a fit that holds none.
    names : sequence of str
        The estimand of each table row, in row order.
    prefix : str
        The first part of every column name.
    limits : mapping of str to tuple of float, optional
        The limits to print in place of ``band.bands``, on a table that shows its estimates on
        another view.

    Returns
    -------
    dict of str to list
        ``<prefix>_lower`` and ``<prefix>_upper``, then the :func:`band_support_columns` under
        ``<prefix>_support``. Empty without a band, so a table without the columns has no band
        and a null ``<prefix>_support`` marks a row the band leaves out.
    """
    if band is None:
        return {}
    shown = band.bands if limits is None else limits
    pairs = [shown[name] if name in band.bands else (None, None) for name in names]
    return {
        f"{prefix}_lower": [low for low, _ in pairs],
        f"{prefix}_upper": [high for _, high in pairs],
        **band_support_columns(band, names, f"{prefix}_support"),
    }


#: Mammen's two-point distribution: mean 0, variance 1, third moment 1, which matches one
#: more moment of the sampling distribution than Rademacher does.
_ROOT5 = np.sqrt(5.0)
_MAMMEN_PROB = (_ROOT5 + 1.0) / (2.0 * _ROOT5)
_MAMMEN_LOW = -(_ROOT5 - 1.0) / 2.0
_MAMMEN_HIGH = (_ROOT5 + 1.0) / 2.0
#: The integer threshold a uint32 draw falls below with probability :data:`_MAMMEN_PROB`, to
#: within ``2**-32``.
_MAMMEN_THRESHOLD = np.uint32(round(_MAMMEN_PROB * 2**32))


def _uint32_words(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """``rng.integers(0, 2**32, shape, dtype=np.uint32)``, read straight from the generator.

    For the full ``uint32`` range ``Generator.integers`` returns the bit generator's 32-bit
    draws one by one, and :class:`numpy.random.PCG64` makes those by splitting each 64-bit
    output into its low then its high half.  That is the little-endian ``uint32`` view of
    ``random_raw``, which skips the per-element bounded-integer path: the same words, and
    the generator state left exactly as ``integers`` leaves it (its unbuffered ``uinteger``
    slot included), with the word kernel about 1.8 times as fast on a band-sized block.  It
    holds only when no half word is buffered from an earlier odd-length draw and this draw has
    even length (so none is left buffered for the next), on a little-endian machine.  Anything
    else takes ``integers`` itself.
    ``tests/unit/test_multiplier_words.py`` pins the equality on the NumPy that CI resolves.
    """
    size = int(np.prod(shape))
    generator = rng.bit_generator
    if (
        type(generator) is np.random.PCG64
        and size % 2 == 0
        and sys.byteorder == "little"
        and not generator.state["has_uint32"]
    ):
        words = generator.random_raw(size // 2).view(np.uint32)
        if size:
            # ``integers`` leaves the last word's high half in the (unbuffered) ``uinteger``
            # slot; write it there too, so the state is the same dict on both routes.
            state = generator.state
            state["uinteger"] = int(words[-1])
            generator.state = state
        return words.reshape(shape)
    return rng.integers(0, 2**32, size=shape, dtype=np.uint32)


def _fill_multipliers(rng: np.random.Generator, out: FloatArray, kind: MultiplierKind) -> None:
    """Fill ``out`` with mean-zero, unit-variance multipliers, allocating nothing large.

    The values are exactly those :func:`_multipliers` returns for the same generator
    state -- ``+-1`` and Mammen's two points are representable, so "in place" costs no
    accuracy -- and the point is what is *not* allocated: the caller's buffer is written
    over, and the intermediates are one packed byte per eight elements and one bool per
    element rather than a second and third float64 array the size of the first.
    """
    if kind == "rademacher":
        # A Rademacher draw carries one bit, so generate bits rather than a float64
        # uniform per element: packed bytes plus np.unpackbits measures about 2.4x
        # faster than comparing rng.random(shape) against 0.5.  Then widen in place --
        # a sign lookup indexed by the bit is a 25-million-element gather that writes a
        # whole second array, and is 89% of this path's cost where the widen-and-rescale
        # in place is a third of that.
        rows, columns = out.shape
        packed = rng.integers(0, 256, size=(rows, (columns + 7) // 8), dtype=np.uint8)
        np.copyto(out, np.unpackbits(packed, axis=1, count=columns))
        out *= 2.0
        out -= 1.0
        return
    if kind == "normal":
        rng.standard_normal(out=out)
        return
    if kind == "mammen":
        # One uint32 per element against an integer threshold, rather than a float64 uniform:
        # half the bytes drawn, and the comparison writes a bool array the size of the
        # buffer instead of a second float64 one.  The threshold moves the low point's
        # probability by less than 2**-32 (the exact moments are pinned in the tests).
        # The flags are then written as flag * (LOW - HIGH) + HIGH, two plain passes over the
        # buffer, about 4x faster than a fill followed by a masked copy.  It is exact, not
        # merely close: LOW - HIGH and (LOW - HIGH) + HIGH are both representable doubles,
        # so neither step rounds, and a clear flag gives -0.0 + HIGH == HIGH (both pinned in
        # the tests).  ``out`` must be float64, as both callers allocate it.
        flags = _uint32_words(rng, out.shape) < _MAMMEN_THRESHOLD
        np.multiply(flags, _MAMMEN_LOW - _MAMMEN_HIGH, out=out)
        np.add(out, _MAMMEN_HIGH, out=out)
        return
    raise ValueError(f"kind must be 'rademacher', 'mammen' or 'normal'; got {kind!r}")


def _multipliers(
    rng: np.random.Generator, shape: tuple[int, int], kind: MultiplierKind
) -> FloatArray:
    """Mean-zero, unit-variance multipliers, as an array.

    Not what the critical value uses -- that fills a reused buffer through
    :func:`_fill_multipliers` and never holds a ``(B, n)`` array at all.  This is the
    same draw with an allocation around it, kept because a caller inspecting the
    multipliers themselves wants them materialised.
    """
    out = np.empty(shape, dtype=float)
    _fill_multipliers(rng, out, kind)
    return out


def multiplier_critical_value(
    influence_curves: FloatArray,
    std_errors: FloatArray,
    *,
    n: int,
    cluster: IntArray | None = None,
    alpha: float = 0.05,
    n_replicates: int,
    kind: MultiplierKind,
    random_state: int | None = None,
    centring: FloatArray | None = None,
    cluster_scores: FloatArray | None = None,
) -> float:
    """The ``1 - alpha`` quantile of the max-t statistic.

    Parameters
    ----------
    influence_curves : ndarray
        ``(n, k)`` influence curves, one column per estimand.
    std_errors : ndarray
        ``(k,)`` pointwise standard errors.
    n : int
        Number of observations.
    cluster : ndarray or None
        ``(n,)`` cluster codes. Weights are drawn per cluster when given.
    alpha : float
        Joint significance level.
    n_replicates : int
        Multiplier draws. Required, so a change of the band defaults never reaches a
        caller that does not name it.
    kind : {"rademacher", "mammen", "normal"}
        Distribution of the multiplier weights. Required for the same reason.
    random_state : int or None
        Seed for those draws.
    centring : ndarray or None, default=None
        ``(n,)`` or ``(n, k)`` centring mass of the rows with ``cluster``: the multiplier
        draws the cluster terms of the delete-one-cluster variance
        (:func:`~cleverly.inference.cluster.band_scores`), so a band reads the variance its
        members report. ``None`` reads one per row.
    cluster_scores : ndarray or None, default=None
        ``(J, k)`` the per-cluster terms themselves, in place of those ``centring`` gives: for
        a member that stores its own
        (:attr:`~cleverly.inference.ParameterEstimate.cluster_terms`). Needs ``cluster``.

    Returns
    -------
    float
        The ``1 - alpha`` quantile of the max-t statistic across estimands, raised to
        :math:`z_{1-\alpha/2}` when the draws put it below that bound of the exact quantile, so
        the band is never narrower than a member's own interval. Rescaling one
        column of ``influence_curves`` and its standard error by the same nonzero factor
        leaves it unchanged, so a band built on a delta-method transform of an estimand
        reads the same critical value.

    Raises
    ------
    ValueError
        If the curves and standard errors disagree in shape, or as :func:`check_band_draws`
        refuses ``alpha`` and ``n_replicates``.
    """
    check_band_draws(n_replicates, alpha)
    ic = np.asarray(influence_curves, dtype=float)
    if ic.ndim != 2:
        raise ValueError(f"expected an (n, m) influence-curve matrix; got shape {ic.shape}")
    se = np.asarray(std_errors, dtype=float).reshape(-1)
    if se.shape[0] != ic.shape[1]:
        raise ValueError(
            f"got {ic.shape[1]} influence curve(s) but {se.shape[0]} standard error(s)"
        )
    if ic.shape[1] == 1:
        from scipy import stats

        return float(stats.norm.ppf(1.0 - alpha / 2.0))

    if cluster is None:
        centred = ic - ic.mean(axis=0, keepdims=True)
    elif cluster_scores is None:
        centred = band_scores(ic, cluster, centring)
    else:
        centred = np.asarray(cluster_scores, dtype=float)
    usable = np.isfinite(se) & (se > 0)
    if not usable.any():
        return float("nan")

    if random_state is None:
        note_fresh_entropy()
    rng = np.random.default_rng(random_state)
    if kind == "normal":
        statistics = _normal_statistics(
            centred, se, usable, n=n, n_replicates=n_replicates, rng=rng
        )
    else:
        statistics = _two_point_statistics(
            centred, se, usable, n=n, n_replicates=n_replicates, kind=kind, rng=rng
        )
    return _floored(float(np.quantile(statistics, 1.0 - alpha)), alpha)


def _band_terms(
    items: Sequence[tuple[str, ParameterEstimate]], cluster: IntArray | None
) -> tuple[FloatArray | None, FloatArray | None]:
    """What a band's members read of their clusters: ``(centring, cluster_scores)``.

    The ``(n, k)`` centring masses, ``None`` when all read one per row. A member derived from
    estimates with different masses has no mass and stores its terms
    (:attr:`~cleverly.inference.ParameterEstimate.cluster_terms`), so a band with one takes the
    ``(J, k)`` terms of every member, each at its own mass.
    """
    if cluster is not None and any(estimate.cluster_terms is not None for _, estimate in items):
        columns = [
            band_scores(
                np.asarray(estimate.influence_curve, dtype=float).reshape(-1, 1),
                cluster,
                estimate.centring,
            )[:, 0]
            if estimate.cluster_terms is None
            else estimate.cluster_terms.band
            for _, estimate in items
        ]
        return None, np.column_stack(columns)
    own = [estimate.centring for _, estimate in items]
    if all(item is None for item in own):
        return None, None
    n = items[0][1].influence_curve.shape[0]
    masses = [np.ones(n) if item is None else np.asarray(item, dtype=float) for item in own]
    return np.column_stack(masses), None


def _floored(critical: float, alpha: float) -> float:
    """The Monte Carlo critical value, raised to the pointwise normal quantile if below it.

    The max-t statistic dominates each of its members, so its exact ``1 - alpha`` quantile is
    at least :math:`z_{1-\alpha/2}`. On strongly correlated members the Monte Carlo quantile
    falls below that bound about half the time (X159-F2), which would make the joint band
    narrower than each member's own interval.
    """
    from scipy import stats

    return max(critical, float(stats.norm.ppf(1.0 - alpha / 2.0)))


def _two_point_statistics(
    centred: FloatArray,
    se: FloatArray,
    usable: BoolArray,
    *,
    n: int,
    n_replicates: int,
    kind: MultiplierKind,
    rng: np.random.Generator,
) -> FloatArray:
    """Max-t draws for two-point multipliers, one reused buffer at a time.

    The buffer is allocated once and written over per block, so the largest thing this
    holds is ``block x n`` doubles -- a bounded footprint by construction, where the
    replicate-indexed version grew with ``n`` until it was the first thing to break at
    scale.  See the module docstring for how the block is chosen and why it does not
    move the answer.
    """
    rows = centred.shape[0]
    block = _block_size(rows, n_replicates)
    buffer = np.empty((block, rows), dtype=float)
    statistics = np.empty(n_replicates, dtype=float)
    scale = se[usable]
    done = 0
    while done < n_replicates:
        size = min(block, n_replicates - done)
        xi = buffer[:size]
        _fill_multipliers(rng, xi, kind)
        # The matmul spans every estimand rather than the usable ones: each output column
        # is its own dot product, so restricting first would be the same arithmetic, but
        # it would hand BLAS a different shape and the last bits are a regression pin.
        draws = (xi @ centred) / n
        standardised = np.abs(draws[:, usable]) / scale
        statistics[done : done + size] = standardised.max(axis=1)
        done += size
    return statistics


def _normal_statistics(
    centred: FloatArray,
    se: FloatArray,
    usable: BoolArray,
    *,
    n: int,
    n_replicates: int,
    rng: np.random.Generator,
) -> FloatArray:
    """Max-t draws for Gaussian multipliers, sampled from their exact distribution.

    ``xi @ centred`` is a linear map of a standard normal, so the replicate vector is
    exactly ``N(0, centred.T @ centred / n^2)``.  Drawing from that ``m``-dimensional
    normal is the same distribution as resampling, without the ``(n_replicates, n)``
    multiplier matrix.

    The covariance is formed from ``centred`` directly rather than via
    :func:`~cleverly.inference.cluster.influence_covariance`, which normalises by the
    number of clusters where this needs the raw cross-product.

    It is factorised with a symmetric eigendecomposition rather than a Cholesky, because
    the covariance is routinely *singular*: the estimands are functionally related, and
    ``IC_ate == IC_ey1 - IC_ey0`` holds exactly, so the default estimand set already
    produces a rank-deficient matrix.  That is a property of the parameters, not a
    numerical problem -- the max-t distribution is still perfectly well defined on the
    lower-dimensional support, and the resampling path handles it without complaint
    because it never factorises anything.
    """
    covariance = (centred.T @ centred) / (float(n) ** 2)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    # Clip the small negative eigenvalues that rounding puts on a singular PSD matrix.
    factor = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
    draws = rng.standard_normal((n_replicates, covariance.shape[0])) @ factor.T
    standardised = np.abs(draws[:, usable]) / se[usable]
    return np.asarray(standardised.max(axis=1), dtype=float)


def simultaneous_bands(
    estimates: Mapping[str, ParameterEstimate] | Sequence[ParameterEstimate],
    *,
    alpha: float = 0.05,
    n_replicates: int = DEFAULT_N_REPLICATES,
    kind: MultiplierKind = DEFAULT_KIND,
    random_state: int | None = None,
    cluster: IntArray | None = None,
    band_scale: BandScale = DEFAULT_BAND_SCALE,
    band_reference: BandReference = DEFAULT_BAND_REFERENCE,
) -> SimultaneousBands:
    """Joint confidence bands over a set of estimates.

    Bands are reported on each estimand's own scale, so a ratio's band is
    exponentiated from the log scale exactly as its pointwise interval is.

    With ``band_scale="logit"``, an estimate with known
    :attr:`~cleverly.inference.ParameterEstimate.bounds` :math:`(a, b)` is banded on
    :math:`f(\\psi) = \\operatorname{logit}((\\psi - a) / (b - a))`: the band is
    :math:`f^{-1}(f(\\hat\\psi) \\pm \\hat c\\, \\widehat{se}\\, f'(\\hat\\psi))`. A
    probability gets the logit band and a difference of two probabilities the ``atanh``
    band. The critical value :math:`\\hat c` does not depend on the scale, because the
    max-t statistic is invariant to rescaling one column of the curves together with its
    standard error.

    When an estimate adds the covariance between folds of a learned rule, the draws do not hold
    that part. The band then takes the critical value of :func:`sidak_critical_value`, which is
    at least that of any jointly normal family of the same size, and reports
    ``critical_rule="sidak"``.

    Parameters
    ----------
    estimates : mapping or sequence of ParameterEstimate
        The estimates to band jointly.
    alpha : float
        Joint significance level.
    n_replicates : int, default=10_000
        Multiplier draws.
    kind : {"rademacher", "mammen", "normal"}, default="mammen"
        Distribution of the multiplier weights.
    random_state : int or None
        Seed for those draws.
    cluster : ndarray or None
        ``(n,)`` cluster codes. Weights are drawn per cluster when given. Required when an
        estimate reads fewer clusters than rows (a fit with ``id=``): pass the fit's codes,
        ``result.data.cluster``.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a bounded estimate. Every other estimate keeps its own
        inference scale.
    band_reference : {"normal", "t"}, default="normal"
        ``"normal"`` bands every estimate at the multiplier critical value :math:`\\hat c`.
        ``"t"`` bands estimate :math:`j` at :math:`c_j = F^{-1}_{t,\\nu_j}(\\Phi(\\hat c))`,
        where :math:`\\nu_j` is the Kish count of its centred curve (of the centred cluster
        sums when ``cluster`` is given) raised to :data:`BAND_DF_FLOOR`
        (:func:`t_critical_values`). The critical value :math:`\\hat c` is the same under
        both. With one estimate, :math:`\\hat c = 1.96` and the ``"t"`` band is a t interval,
        wider than the estimate's own interval.

    Returns
    -------
    SimultaneousBands
        One interval per estimand, holding jointly at ``1 - alpha``.

    Raises
    ------
    ValueError
        If ``estimates`` is empty, or if the influence curves have different lengths or hold
        a non-finite value, or if ``band_scale`` is not ``"logit"`` or ``"identity"``, or if
        ``band_reference`` is not ``"normal"`` or ``"t"``, or as :func:`check_band_draws`
        refuses ``alpha`` and ``n_replicates``.
    ValueError
        If ``cluster`` has a different length from the influence curves, or if ``kind``
        is not a supported multiplier, when two or more estimates are banded.
    CapabilityError
        If any estimate's ``supplies_inference`` is ``False``. A simultaneous band is
        a confidence statement, and the package supplies no inference for such an
        estimate. Also if any estimate carries a Student t reference
        (:attr:`~cleverly.inference.ParameterEstimate.reference_df`), or under
        ``band_reference="normal"`` a
        :attr:`~cleverly.inference.ParameterEstimate.deciding_df`, because no source
        gives a t-calibrated band. Also, with code ``inference_gap``, if any estimate
        declares ``covariance_rule="second_moment"``. The multiplier draws center each
        influence curve, which matches the raw second moment only on a mean-zero curve,
        and this function does not check the mean. Also, with code ``inference_gap``, if
        any estimate is a known-regime value (``ey_known_regime``) or a contrast of the
        learned rule with a known regime (``ate_learned_rule``, or ``ate_optimal_rule`` beside
        the value of the optimal rule): no joint result covers a
        band over a data-adaptive value and fixed regimes (X11 (c2)). Also, with code
        ``inference_gap``, under ``band_scale="logit"``, if a bounded estimate with a
        positive standard error lies on or outside its range, where the logit band is not
        defined. Also, with code ``inference_gap``, if any estimate reads a treatment arm
        whose observed outcomes in its stratum take a single value (status
        ``"constant_arm_cell_plugin"``): its standard error leaves that arm's variance out,
        and a band over the other estimates would cover a different family. Also, with code
        ``invalid_declaration``, if an estimate reads fewer clusters than rows and
        ``cluster`` is ``None``, holds fewer distinct codes than the estimate's clusters, or
        holds one code per row: draws per row would ignore the correlation the standard
        errors read.
    """
    check_band_draws(n_replicates, alpha)
    _check_band_scale(band_scale)
    check_band_reference(band_reference)
    items = _checked_items(estimates)
    _refuse_few_deciding(items, band_reference)
    _refuse_out_of_range(items, band_scale)
    n = items[0][1].n
    ic = np.column_stack([estimate.influence_curve for _, estimate in items])
    if _carries_folds(items):
        _check_cluster_codes(items, cluster)
        return _sidak_bands(
            items,
            cluster=cluster,
            band_scale=band_scale,
            band_reference=band_reference,
            alpha=alpha,
            n_replicates=n_replicates,
            kind=kind,
        )
    se = np.array([_critical_std_error(estimate) for _, estimate in items])
    units = _replicate_units(items)
    if units is not None:
        critical = replicate_critical_value(
            units, se, alpha=alpha, n_replicates=n_replicates, random_state=random_state
        )
        return _replicate_bands(
            items,
            critical,
            alpha=alpha,
            n_replicates=n_replicates,
            band_scale=band_scale,
            band_reference=band_reference,
        )
    _check_cluster_codes(items, cluster)
    centring, cluster_scores = _band_terms(items, cluster)
    critical = multiplier_critical_value(
        ic,
        se,
        n=n,
        cluster=cluster,
        alpha=alpha,
        n_replicates=n_replicates,
        kind=kind,
        random_state=random_state,
        centring=centring,
        cluster_scores=cluster_scores,
    )
    if band_reference == "normal":
        bands, scales = _band_endpoints(items, critical, band_scale)
        return SimultaneousBands(
            cautions=annotations_for.findings(item for _, item in items),
            assumptions=annotations_for.notes(item for _, item in items),
            support=_flag_band(UNCLASSIFIED, (item for _, item in items)),
            critical_value=critical,
            bands=bands,
            alpha=alpha,
            n_replicates=n_replicates,
            kind=kind,
            band_scale=band_scale,
            scales=scales,
        )
    return _t_bands(
        items,
        critical,
        ic,
        cluster=cluster,
        band_scale=band_scale,
        alpha=alpha,
        n_replicates=n_replicates,
        kind=kind,
    )


def _carries_folds(items: Sequence[tuple[str, ParameterEstimate]]) -> bool:
    """Whether an estimate adds the covariance between folds of a learned rule."""
    from .fold_covariance import shared_folds

    return shared_folds([estimate.folds for _, estimate in items], [name for name, _ in items])


def sidak_critical_value(size: int, alpha: float) -> float:
    r"""The two-sided critical value of ``size`` independent normal estimates.

    :math:`\Phi^{-1}\{(1 + (1 - \alpha)^{1/k}) / 2\}`. For jointly normal estimates of any
    correlation it is at least the critical value of their largest absolute statistic (Sidak
    1967).

    Parameters
    ----------
    size : int
        The number of estimates.
    alpha : float
        Joint significance level.

    Returns
    -------
    float
        The critical value.
    """
    from scipy import stats

    return float(stats.norm.ppf((1.0 + (1.0 - alpha) ** (1.0 / size)) / 2.0))


def _sidak_bands(
    items: Sequence[tuple[str, ParameterEstimate]],
    *,
    cluster: IntArray | None,
    band_scale: str,
    band_reference: str,
    alpha: float,
    n_replicates: int,
    kind: str,
    n_draws: int = 0,
) -> SimultaneousBands:
    """The bands of a family that holds a covariance between folds, at Sidak's critical value."""
    critical = sidak_critical_value(len(items), alpha)
    own = (critical,) * n_draws
    if band_reference == "t":
        band = _t_bands(
            items,
            critical,
            np.column_stack([estimate.influence_curve for _, estimate in items]),
            cluster=cluster,
            band_scale=band_scale,
            alpha=alpha,
            n_replicates=n_replicates,
            kind=kind,
            draw_critical_values=own,
        )
        return replace(band, critical_rule="sidak")
    bands, scales = _band_endpoints(items, critical, band_scale)
    return SimultaneousBands(
        cautions=annotations_for.findings(item for _, item in items),
        assumptions=annotations_for.notes(item for _, item in items),
        support=_flag_band(UNCLASSIFIED, (item for _, item in items)),
        critical_value=critical,
        bands=bands,
        alpha=alpha,
        n_replicates=n_replicates,
        kind=kind,
        draw_critical_values=own,
        band_scale=band_scale,
        scales=scales,
        critical_rule="sidak",
    )


def _replicate_units(items: Sequence[tuple[str, ParameterEstimate]]) -> FloatArray | None:
    r"""A square root :math:`B` of the replicate covariance of the band's estimates, or ``None``.

    Under ``replicate_variance="linearized"`` it is
    :func:`~cleverly.inference.replicate.replicate_band_units` of the curves, the ``(R, k)``
    rows with :math:`B^\top B=\hat\Sigma_{\text{rep}}`. Under ``"refit"`` it is the
    symmetric square root of :math:`G\hat\Sigma_{\text{refit}}G^\top`, with :math:`G` the
    estimates' gradients over the refitted ones, which a rank-deficient matrix also has.
    ``None`` when no estimate carries a replicate variance.

    Raises
    ------
    CapabilityError
        When the estimates mix a replicate variance with another, or read different fits.
    """
    from .replicate import replicate_band_units
    from .results import shared_replicates

    names = [name for name, _ in items]
    record = shared_replicates(dict(items), names)
    if record is None:
        return None
    if record.covariance is None:
        curves = np.column_stack([estimate.influence_curve for _, estimate in items])
        return replicate_band_units(curves, record.design)
    rows = []
    for _, estimate in items:
        # shared_replicates checked that every estimate carries this fit's refit record.
        assert estimate.replicate is not None and estimate.replicate.gradient is not None
        rows.append(np.asarray(estimate.replicate.gradient, dtype=float))
    gradients = np.vstack(rows)
    return covariance_units(gradients @ record.covariance.matrix @ gradients.T)


def replicate_critical_value(
    units: FloatArray,
    se: FloatArray,
    *,
    alpha: float,
    n_replicates: int,
    random_state: int | None,
) -> float:
    r"""The normal-reference max-t critical value over :math:`Z=B^\top\xi`, :math:`\xi\sim N(0,I)`.

    :math:`Z` is Gaussian with covariance :math:`B^\top B`, the replicate (or refitted)
    covariance of the band's estimates, as the stack's normal limit needs; the two-point
    multiplier kinds, which are not Gaussian over the :math:`R` rows of :math:`B`, are not
    read. One estimate gives the normal quantile.

    Parameters
    ----------
    units : ndarray
        ``(R, k)`` a square root :math:`B` of the covariance.
    se : ndarray
        ``(k,)`` the standard errors the statistic divides by.
    alpha : float
        Joint significance level.
    n_replicates : int
        Gaussian draws.
    random_state : int or None
        Seed for the draws.

    Returns
    -------
    float
        The critical value, ``nan`` when no standard error is positive, and at least
        :math:`z_{1-\alpha/2}` otherwise.
    """
    from scipy import stats

    usable = np.isfinite(se) & (se > 0)
    if not usable.any():
        return float("nan")
    if int(np.count_nonzero(usable)) == 1:
        return float(stats.norm.ppf(1.0 - alpha / 2.0))
    if random_state is None:
        note_fresh_entropy()
    rng = np.random.default_rng(random_state)
    draws = rng.standard_normal((n_replicates, units.shape[0])) @ units
    statistics = (np.abs(draws[:, usable]) / se[usable]).max(axis=1)
    return _floored(float(np.quantile(statistics, 1.0 - alpha)), alpha)


def covariance_units(covariance: FloatArray) -> FloatArray:
    """The symmetric square root of a covariance as ``(k, k)`` rows, rank-deficient included."""
    symmetric = (np.asarray(covariance, dtype=float) + np.asarray(covariance, dtype=float).T) / 2
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    root = eigenvectors * np.sqrt(np.clip(eigenvalues, 0.0, None))
    return np.asarray(root.T, dtype=float)


def _replicate_bands(
    items: Sequence[tuple[str, ParameterEstimate]],
    critical: float,
    *,
    alpha: float,
    n_replicates: int,
    band_scale: str,
    band_reference: str,
    draw_critical_values: tuple[float, ...] = (),
) -> SimultaneousBands:
    r"""The band of a replicate fit at a normal-reference critical value.

    ``band_reference="t"`` puts each estimate's critical value on its own ``reference_df``.
    """
    if band_reference == "normal":
        bands, scales = _band_endpoints(items, critical, band_scale)
        return SimultaneousBands(
            cautions=annotations_for.findings(item for _, item in items),
            assumptions=annotations_for.notes(item for _, item in items),
            support=_flag_band(UNCLASSIFIED, (item for _, item in items)),
            critical_value=critical,
            bands=bands,
            alpha=alpha,
            n_replicates=n_replicates,
            kind="normal",
            band_scale=band_scale,
            scales=scales,
            draw_critical_values=draw_critical_values,
        )
    # A projection coefficient that few sampling units decide holds their smaller count.
    nus = [
        float(estimate.replicate.df if estimate.reference_df is None else estimate.reference_df)
        for _, estimate in items
        if estimate.replicate is not None
    ]
    values = [_t_quantile(critical, nu) for nu in nus]
    bands = {}
    scales = {}
    for item, value in zip(items, values, strict=True):
        band, scale = _band_endpoints([item], float(value), band_scale)
        bands.update(band)
        scales.update(scale)
    names = [name for name, _ in items]
    return SimultaneousBands(
        cautions=annotations_for.findings(item for _, item in items),
        assumptions=annotations_for.notes(item for _, item in items),
        support=_flag_band(UNCLASSIFIED, (item for _, item in items)),
        critical_value=critical,
        bands=bands,
        alpha=alpha,
        n_replicates=n_replicates,
        kind="normal",
        band_scale=band_scale,
        scales=scales,
        reference="t",
        reference_df=dict(zip(names, nus, strict=True)),
        critical_values={name: float(v) for name, v in zip(names, values, strict=True)},
        draw_critical_values=draw_critical_values,
    )


def t_critical_values(
    critical: float,
    influence_curves: FloatArray,
    cluster: IntArray | None = None,
    centring: FloatArray | None = None,
    cluster_scores: FloatArray | None = None,
) -> tuple[FloatArray, FloatArray]:
    r"""Each estimate's degrees of freedom and critical value under ``band_reference="t"``.

    Column :math:`j` reads :math:`\nu_j = \max(K_j, 5)`, where :math:`K_j` is the Kish count
    :math:`(\sum_i d_{ij}^2)^2 / \sum_i d_{ij}^4` of the centred column (of the cluster terms
    of the delete-one-cluster variance when ``cluster`` is given, the units the multiplier
    draws). Its critical value is
    :math:`c_j = F^{-1}_{t,\nu_j}(\Phi(c))`: the two-sided tail :math:`2(1 - \Phi(c))` on its
    own Student t reference, so :math:`c_j \ge c`. A zero column has :math:`\nu_j = \infty`
    and :math:`c_j = c` exactly.

    Parameters
    ----------
    critical : float
        The multiplier critical value :math:`c`.
    influence_curves : ndarray
        ``(n, k)`` influence curves, one column per estimate, on any delta-method scale: the
        Kish count does not change when a column is rescaled.
    cluster : ndarray or None, default=None
        ``(n,)`` cluster codes.
    centring : ndarray or None, default=None
        ``(n,)`` or ``(n, k)`` centring mass with ``cluster``, as in
        :func:`multiplier_critical_value`.
    cluster_scores : ndarray or None, default=None
        ``(J, k)`` per-cluster terms in place of those ``centring`` gives, as there.

    Returns
    -------
    tuple of ndarray
        ``(nu, c_j)``, each of length ``k``.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.inference.multiplier import t_critical_values
    >>> curves = np.column_stack([np.tile([1.0, -1.0], 50), np.zeros(100)])
    >>> nu, c = t_critical_values(2.5, curves)
    >>> nu.tolist(), round(float(c[0]), 4), float(c[1])
    ([100.0, inf], 2.5461, 2.5)
    """
    ic = np.asarray(influence_curves, dtype=float)
    if ic.ndim != 2:
        raise ValueError(f"expected an (n, m) influence-curve matrix; got shape {ic.shape}")
    if cluster is None:
        scores = ic
    elif cluster_scores is None:
        scores = band_scores(ic, cluster, centring)
    else:
        scores = np.asarray(cluster_scores, dtype=float)
    nus = np.array(
        [max(kish_count(scores[:, j]), BAND_DF_FLOOR) for j in range(scores.shape[1])],
        dtype=float,
    )
    values = np.array([_t_quantile(critical, float(nu)) for nu in nus], dtype=float)
    return nus, values


def _t_quantile(critical: float, nu: float) -> float:
    """``t.isf(norm.sf(critical), nu)``: the tail of ``critical`` on a t reference with ``nu`` df.

    The tail is computed as a tail, not as ``1 - small``.  An infinite ``nu`` returns
    ``critical`` itself through an explicit branch, so a zero curve's band is the normal band
    exactly and no scipy behaviour at ``df=inf`` is relied on.
    """
    if not math.isfinite(nu):
        return float(critical)
    from scipy import stats

    return float(stats.t.isf(stats.norm.sf(critical), nu))


def _t_bands(
    items: Sequence[tuple[str, ParameterEstimate]],
    critical: float,
    ic: FloatArray,
    *,
    cluster: IntArray | None,
    band_scale: str,
    alpha: float,
    n_replicates: int,
    kind: str,
    draw_critical_values: tuple[float, ...] = (),
) -> SimultaneousBands:
    """The ``"t"`` band: the shipped band body once per estimate, at its own :math:`c_j`."""
    centring, cluster_scores = _band_terms(items, cluster)
    nus, values = t_critical_values(critical, ic, cluster, centring, cluster_scores)
    # An estimate that few rows decide reads that many rows less one, with no floor: the count
    # of its curve does not see how few of them set the curve (X319).
    for position, (_, estimate) in enumerate(items):
        if estimate.deciding_df is not None and estimate.deciding_df < nus[position]:
            nus[position] = estimate.deciding_df
            values[position] = _t_quantile(critical, float(estimate.deciding_df))
    bands: dict[str, tuple[float, float]] = {}
    scales: dict[str, str] = {}
    for item, value in zip(items, values, strict=True):
        band, scale = _band_endpoints([item], float(value), band_scale)
        bands.update(band)
        scales.update(scale)
    names = [name for name, _ in items]
    return SimultaneousBands(
        cautions=annotations_for.findings(item for _, item in items),
        assumptions=annotations_for.notes(item for _, item in items),
        support=_flag_band(UNCLASSIFIED, (item for _, item in items)),
        critical_value=critical,
        bands=bands,
        alpha=alpha,
        n_replicates=n_replicates,
        kind=kind,
        draw_critical_values=draw_critical_values,
        band_scale=band_scale,
        scales=scales,
        reference="t",
        reference_df={name: float(nu) for name, nu in zip(names, nus, strict=True)},
        critical_values={name: float(value) for name, value in zip(names, values, strict=True)},
    )


def constant_arm_members(
    estimates: Mapping[str, ParameterEstimate] | Sequence[tuple[str, ParameterEstimate]],
) -> tuple[str, ...]:
    """The members of a band's family that hold a constant arm cell or a separated score.

    Such an estimate reads a treatment arm whose observed outcomes in its stratum take a single
    value, so its standard error leaves that arm's variance out and no band covers it.  A band
    over a family that holds one is refused rather than built over the others, because that
    band would be a statement about a family the data chose.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate, or sequence of pairs
        The band's family, before any member is filtered out.

    Returns
    -------
    tuple of str
        The names, in order.
    """
    pairs = estimates.items() if isinstance(estimates, Mapping) else estimates
    return tuple(
        name
        for name, estimate in pairs
        if str(getattr(estimate, "_level_loss", None) or estimate.inference)
        in (CONSTANT_ARM_CELL_STATUS, SEPARATED_SCORE_STATUS)
    )


def band_member(estimate: ParameterEstimate) -> bool:
    """Whether an estimate belongs to a fit's band family.

    An estimate that supplies inference does, and so does a bounded estimate on or outside its
    range (status ``"out_of_range_plugin"``), which keeps the band behaviour it had before the
    status: the logit band refuses it and the identity band covers it.  Every other withheld
    estimate leaves the band, and so does an estimate with the boundary-node supplement,
    whose added variance the band's multiplier process does not carry.

    Parameters
    ----------
    estimate : ParameterEstimate
        A reported estimate.

    Returns
    -------
    bool
        ``True`` for a member.
    """
    if getattr(estimate, "node", None) is not None:
        return False
    return not getattr(estimate, "_restored", False) and (
        bool(estimate.supplies_inference) or str(estimate.inference) == OUT_OF_RANGE_STATUS
    )


def _band_std_error(estimate: ParameterEstimate) -> float:
    """The standard error a band reads: the body :attr:`ParameterEstimate.std_error` returns.

    The same arithmetic on the same curve, so the band of an estimate that supplies inference
    is unchanged, and a band member with status ``"out_of_range_plugin"`` reads its plug-in
    standard error without the accessor's refusal.
    """
    return estimate._plugin_std_error()


def _critical_std_error(estimate: ParameterEstimate) -> float:
    """The standard error the max-t statistic standardizes each curve by.

    The curve's own: :func:`_band_std_error`, except under ``variance="switched"``, where the
    reported standard error can exceed the curve's.  The critical value then reads the
    correlation of the curves standardized by their own standard errors, and each half-width
    takes the reported one, so the band is at least the influence-curve band
    (X6 plan, 2.1.5). Under the leverage correction (:attr:`ParameterEstimate.leverage`) it is
    the reported standard error over the square root of the multiplier, the curve's own, so the
    critical value is the uncorrected fit's and each half-width takes the multiplier once
    (X151-F5). A median uses its base variance without split additions before
    undoing leverage. Widths still use the full reported standard errors.
    """
    record = estimate.switched
    if record is None:
        std_error = (
            float(np.sqrt(estimate.variance)) if estimate._added else _band_std_error(estimate)
        )
        if estimate._split_base is not None:
            std_error = float(np.sqrt(estimate._split_base))
        leverage = estimate.leverage
        if leverage is not None and leverage.scales_variance:
            std_error /= float(np.sqrt(leverage.multiplier))
        return std_error
    variance = record.influence_variance
    return float(np.sqrt(variance)) if np.isfinite(variance) and variance >= 0 else float("nan")


def _checked_items(
    estimates: Mapping[str, ParameterEstimate] | Sequence[ParameterEstimate],
) -> list[tuple[str, ParameterEstimate]]:
    """The ``(name, estimate)`` pairs of a band, after the refusals of ``simultaneous_bands``."""
    items = (
        list(estimates.items())
        if isinstance(estimates, Mapping)
        else [(estimate.name, estimate) for estimate in estimates]
    )
    if not items:
        raise ValueError("no estimates supplied")
    # A constant arm cell refuses the band itself, ahead of the estimate's own refusal, so the
    # error names the band's status rather than the estimate's.
    constant = constant_arm_members(items)
    if constant:
        raise CapabilityError.from_refusal(constant_arm_band_refusal(constant))
    # An *inferential* use, unlike the tolerance scales elsewhere in the package: a band
    # is a joint coverage claim.  Refused here, naming the operation, rather than left to
    # raise out of ``estimate.std_error`` below under an accessor the caller never wrote.
    # A bounded estimate on or outside its range stays a member (:func:`band_member`).
    for _, estimate in items:
        if str(estimate.inference) == OUT_OF_RANGE_STATUS:
            continue
        refuse_inference(
            estimate._level_loss or estimate.inference, operation="simultaneous_bands()"
        )
    if any(
        estimate.reference_df is not None and estimate.replicate is None for _, estimate in items
    ):
        raise CapabilityError.from_refusal(T_REFERENCE_BAND_REFUSAL)
    if known_regime_estimates(name for name, _ in items):
        raise CapabilityError.from_refusal(KNOWN_REGIME_BAND_REFUSAL)
    if any(estimate.covariance_rule == "policy_weighted" for _, estimate in items):
        raise CapabilityError.from_refusal(POLICY_VARIANCE_BAND_REFUSAL)
    if any(estimate.node is not None for _, estimate in items):
        raise CapabilityError.from_refusal(BOUNDARY_NODE_BAND_REFUSAL)
    if any(estimate.jackknife is not None for _, estimate in items):
        raise CapabilityError.from_refusal(JACKKNIFE_BAND_REFUSAL)
    second_moment = [
        name for name, estimate in items if estimate.covariance_rule == "second_moment"
    ]
    if second_moment:
        raise CapabilityError(
            f"simultaneous_bands() cannot band {second_moment}, which declare "
            "covariance_rule='second_moment'. The multiplier draws center each influence "
            "curve, which matches the raw second moment only on a mean-zero curve, and "
            "simultaneous_bands() does not check the mean.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative=(
                "Report the pointwise interval of each named estimate, or pass the other "
                "estimates to simultaneous_bands() without them."
            ),
        )
    lengths = {estimate.influence_curve.shape[0] for _, estimate in items}
    if len(lengths) != 1:
        raise ValueError(f"influence curves have inconsistent lengths: {lengths}")
    # A non-finite curve has no standard error to draw against: under two-point multipliers
    # its member would drop out of the max-t statistic without a word, and under normal ones
    # it would make every critical value nan.
    broken = [
        name
        for name, estimate in items
        if not np.all(np.isfinite(np.asarray(estimate.influence_curve, dtype=float)))
    ]
    if broken:
        raise ValueError(
            f"simultaneous_bands() cannot band {broken}: their influence curves hold nan or "
            "inf values. Band the other estimates without them."
        )
    return items


def known_regime_estimates(names: Iterable[str]) -> list[str]:
    """The names among ``names`` that read a known regime beside a learned rule.

    Each is an ``ey_known_regime``, ``ate_learned_rule`` or ``ate_optimal_rule`` parameter, a
    stratum alias included, and no band covers it (:data:`KNOWN_REGIME_BAND_REFUSAL`).

    Parameters
    ----------
    names : iterable of str
        Reported parameter names.

    Returns
    -------
    list of str
        The names whose stem is in
        :data:`~cleverly.interventions.learned.CONTRAST_TARGETS`, in order.
    """
    # Imported here: the interventions package imports this one.
    from ..interventions.learned import CONTRAST_TARGETS
    from ..targets.base import parameter_stem

    return [name for name in names if parameter_stem(name) in CONTRAST_TARGETS]


def _check_band_scale(band_scale: str) -> None:
    """Refuse a band scale this module does not build."""
    if band_scale not in _BAND_SCALES:
        raise ValueError(f"band_scale must be 'logit' or 'identity'; got {band_scale!r}")


def check_band_draws(
    n_replicates: int, alpha: float, *, draws: str = "n_replicates", level: str = "alpha"
) -> None:
    """Refuse a band level outside (0, 1) or too few draws to estimate its quantile.

    The critical value is the ``1 - alpha`` quantile of ``n_replicates`` max-t draws. Below
    ``ceil(1 / alpha)`` draws that quantile is not an interior order statistic: it falls on
    or beyond the largest draw, so it reads the draws' range rather than their tail.

    Parameters
    ----------
    n_replicates : int
        Multiplier draws.
    alpha : float
        Joint significance level.
    draws : str, default="n_replicates"
        The draw count's name in the caller's signature, for the message.
    level : str, default="alpha"
        The level's name in the caller's signature, for the message.

    Raises
    ------
    ValueError
        If ``alpha`` is outside (0, 1), or ``n_replicates`` is not an integer of at least
        ``ceil(1 / alpha)``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"{level} must lie in (0, 1); got {alpha!r}")
    if isinstance(n_replicates, bool) or not isinstance(n_replicates, (int, np.integer)):
        raise ValueError(f"{draws} must be an integer; got {n_replicates!r}")
    floor = math.ceil(1.0 / alpha - 1e-9)
    if n_replicates < floor:
        raise ValueError(
            f"{draws}={n_replicates} draws cannot estimate the {1.0 - alpha:g} quantile of "
            f"the max-t statistic at {level}={alpha:g}: it needs at least {floor} draws "
            f"(ceil(1 / {level})), and the default is {DEFAULT_N_REPLICATES:,}"
        )


def check_band_reference(band_reference: str) -> None:
    """Refuse a band reference this module does not build.

    Parameters
    ----------
    band_reference : str
        The requested reference.

    Raises
    ------
    ValueError
        Unless it is ``"normal"`` or ``"t"``.
    """
    if band_reference not in _BAND_REFERENCES:
        raise ValueError(f"band_reference must be 'normal' or 't'; got {band_reference!r}")


def _range_transform(estimate: ParameterEstimate, band_scale: str) -> Transform | None:
    """The range-logit transform of a bounded estimate under ``band_scale="logit"``."""
    if band_scale != "logit" or estimate.bounds is None:
        return None
    if estimate.transform is not None or estimate.scale == "ratio":
        return None
    low, high = estimate.bounds
    return Transform.range_logit(low, high)


def out_of_range(estimates: Mapping[str, ParameterEstimate], band_scale: str) -> tuple[str, ...]:
    """The bounded estimates a ``band_scale`` band cannot be built around.

    Under ``band_scale="logit"`` an estimate with known bounds and a positive standard error
    must lie strictly inside its range: the logit of a value on the boundary is infinite and
    outside it undefined.  A zero standard error is never out of range, because its band is
    the point itself on any scale.  A fit's default band reads this to skip the band and say
    why; :func:`simultaneous_bands` and :func:`median_bands` refuse.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The estimates a band would cover.
    band_scale : {"logit", "identity"}
        The band's scale.

    Returns
    -------
    tuple of str
        The names that sit on or outside their range, in order; empty for an identity band.
    """
    if band_scale != "logit":
        return ()
    out = []
    for name, estimate in estimates.items():
        if _range_transform(estimate, band_scale) is None:
            continue
        low, high = estimate.bounds  # type: ignore[misc]
        if float(_band_std_error(estimate)) > 0.0 and not (low < float(estimate.psi) < high):
            out.append(name)
    return tuple(out)


def _few_sampling_units(estimate: ParameterEstimate) -> bool:
    """Whether few sampling units decide a projection coefficient, for the size of its design.

    A normal band reads no degrees of freedom of a replicate design, so it is refused only where the
    coefficient's own t quantile is more than :data:`_FEW_UNITS_WIDENING` above the design's.
    """
    if estimate.replicate is None or not estimate.deciding or estimate.reference_df is None:
        return False
    from scipy import stats

    own, design = stats.t.ppf(0.975, [estimate.reference_df, estimate.replicate.df])
    return bool(own > (1.0 + _FEW_UNITS_WIDENING) * design)


def _refuse_few_deciding(
    items: Sequence[tuple[str, ParameterEstimate]], band_reference: str
) -> None:
    """Refuse a normal-reference band over an estimate that few rows decide.

    A repeated fit reads only the combined estimates here: a draw that few rows decide lowers
    the df of the combined estimate, which then carries it.
    """
    if band_reference == "normal" and any(
        item.deciding_df is not None or _few_sampling_units(item) for _, item in items
    ):
        raise CapabilityError.from_refusal(T_REFERENCE_BAND_REFUSAL)


def _refuse_out_of_range(items: Sequence[tuple[str, ParameterEstimate]], band_scale: str) -> None:
    """Refuse a logit band over a bounded estimate that sits on or outside its range."""
    named = dict(items)
    for name in out_of_range(named, band_scale):
        estimate = named[name]
        low, high = estimate.bounds  # type: ignore[misc]
        raise CapabilityError.from_refusal(
            Refusal(
                RefusalReason.INFERENCE_GAP,
                f"simultaneous_bands() has no logit-scale band for {name!r}: its "
                f"estimate {float(estimate.psi):.6g} lies on or outside its range "
                f"({low:g}, {high:g}), where the logit is not defined.",
                alternative=(
                    "Pass band_scale='identity' for a band on the estimate's own scale, "
                    "or band the other estimates without this one."
                ),
            )
        )


def _band_endpoints(
    items: Sequence[tuple[str, ParameterEstimate]], critical: float, band_scale: str
) -> tuple[dict[str, tuple[float, float]], dict[str, str]]:
    """Each estimate's band, ``critical`` standard errors either side on its band scale.

    Returns the bands and the scale each was built on.  A bounded estimate under
    ``band_scale="logit"`` reads its standard error on the range-logit scale by the delta
    method; a zero standard error gives the point band.  An estimate of a fit under a
    declared stopping rule adds its
    :attr:`~cleverly.inference.ParameterEstimate.residual_margin` to the half-width on its
    inference scale, which the range-logit map carries by the same slope.
    An estimate with an allowance for regret
    (:attr:`~cleverly.inference.ParameterEstimate.regret`) then moves its ends by it.
    """
    bands: dict[str, tuple[float, float]] = {}
    scales: dict[str, str] = {}
    for name, estimate in items:
        std_error = _band_std_error(estimate)
        half_width = critical * std_error + estimate.residual_margin
        transform = estimate.transform
        ranged = _range_transform(estimate, band_scale)
        if ranged is not None:
            psi = float(estimate.psi)
            scales[name] = ranged.name
            if std_error == 0.0:
                bands[name] = (psi, psi)
                continue
            center = float(ranged.forward(psi))
            spread = half_width * ranged.slope(psi)
            low, high = sorted(
                (float(ranged.inverse(center - spread)), float(ranged.inverse(center + spread)))
            )
            bands[name] = (low, high)
        elif transform is not None:
            # The band is built on the transform's scale and mapped back through the
            # inverse, sorted so a decreasing transform still gives an ordered band.
            scales[name] = transform.name
            center = estimate.inference_value
            low, high = sorted(
                (
                    float(transform.inverse(center - half_width)),
                    float(transform.inverse(center + half_width)),
                )
            )
            bands[name] = (low, high)
        elif estimate.scale == "ratio":
            scales[name] = "log"
            center = estimate.inference_value
            bands[name] = (
                float(np.exp(center - half_width)),
                float(np.exp(center + half_width)),
            )
        else:
            scales[name] = "identity"
            bands[name] = (estimate.psi - half_width, estimate.psi + half_width)
    # The allowance for regret goes on last, on the reported scale, as in the interval.
    moved = {name: estimate._with_allowance(*bands[name]) for name, estimate in items}
    return moved, scales


def median_bands(
    per_draw: Sequence[Mapping[str, ParameterEstimate]],
    combined: Mapping[str, ParameterEstimate],
    *,
    alpha: float = 0.05,
    n_replicates: int = DEFAULT_N_REPLICATES,
    kind: MultiplierKind = DEFAULT_KIND,
    random_state: int | None = None,
    cluster: IntArray | None = None,
    band_scale: BandScale = DEFAULT_BAND_SCALE,
    band_reference: BandReference = DEFAULT_BAND_REFERENCE,
) -> SimultaneousBands:
    r"""Joint bands of a repeated fit: the median critical value around the median estimates.

    Each draw :math:`r` of the cross-fitting split gives its own multiplier critical value
    :math:`c_r`, from that draw's influence curves and standard errors and the one
    ``random_state``.  The band of estimand :math:`j` is
    :math:`\tilde\psi_j \pm \tilde c\,\tilde\sigma_j` on its inference scale, with
    :math:`\tilde c = \operatorname{median}_r c_r` and :math:`\tilde\psi_j`,
    :math:`\tilde\sigma_j` the split-adjusted estimate and standard error of ``combined``.
    It maps back to the reported scale as :func:`simultaneous_bands` maps a band.  Each
    draw is first stamped with the precedent of the draws' statuses, so an estimand that
    withholds inference in any draw is refused here as it is there.

    Parameters
    ----------
    per_draw : sequence of mappings
        Each draw's estimates.  Every name of ``combined`` must be present in every draw.
    combined : mapping of str to ParameterEstimate
        The median-combined estimates to band, in band order.
    alpha : float
        Joint significance level.
    n_replicates : int, default=10_000
        Multiplier draws behind each critical value.
    kind : {"rademacher", "mammen", "normal"}, default="mammen"
        Distribution of the multiplier weights.
    random_state : int or None
        Seed for those draws, the same for every draw of the split.
    cluster : ndarray or None
        ``(n,)`` cluster codes. Weights are drawn per cluster when given. Required for
        clustered estimates, as in :func:`simultaneous_bands`.
    band_scale : {"logit", "identity"}, default="logit"
        The scale of the band of a bounded estimate, as in :func:`simultaneous_bands`.
    band_reference : {"normal", "t"}, default="normal"
        As in :func:`simultaneous_bands`. Under ``"t"`` the median critical value is mapped to
        each estimand's t quantile, with :math:`\nu_j` read from the curve of ``combined``.

    Returns
    -------
    SimultaneousBands
        The bands, with :attr:`SimultaneousBands.draw_critical_values` holding each
        :math:`c_r`. Only member flags qualify the unclassified support, as from
        :func:`simultaneous_bands`: only a fit can tell which study measured the joint band.

    Raises
    ------
    ValueError
        As :func:`simultaneous_bands` raises, for the combined or for a draw's estimates.
    CapabilityError
        As :func:`simultaneous_bands` raises.
    """
    check_band_draws(n_replicates, alpha)
    _check_band_scale(band_scale)
    check_band_reference(band_reference)
    items = _checked_items(combined)
    _refuse_few_deciding(items, band_reference)
    _refuse_out_of_range(items, band_scale)
    names = [name for name, _ in items]
    stamped = with_precedent_status([{name: draw[name] for name in names} for draw in per_draw])
    if _carries_folds(items):
        for draw in stamped:
            _checked_items(draw)
        _check_cluster_codes(items, cluster)
        return _sidak_bands(
            items,
            cluster=cluster,
            band_scale=band_scale,
            band_reference=band_reference,
            alpha=alpha,
            n_replicates=n_replicates,
            kind=kind,
            n_draws=len(stamped),
        )
    if _replicate_units(items) is not None:
        # Each draw's critical value from its own replicate covariance, never the cluster
        # multiplier, and the t reference on each estimate's design df (X2).
        replicate_values = []
        for draw in stamped:
            draw_items = _checked_items(draw)
            units = _replicate_units(draw_items)
            assert units is not None
            replicate_values.append(
                replicate_critical_value(
                    units,
                    np.array([_critical_std_error(estimate) for _, estimate in draw_items]),
                    alpha=alpha,
                    n_replicates=n_replicates,
                    random_state=random_state,
                )
            )
        return _replicate_bands(
            items,
            float(np.median(replicate_values)),
            alpha=alpha,
            n_replicates=n_replicates,
            band_scale=band_scale,
            band_reference=band_reference,
            draw_critical_values=tuple(replicate_values),
        )
    _check_cluster_codes(items, cluster)
    critical_values: list[float] = []
    for draw in stamped:
        draw_items = _checked_items(draw)
        centring, cluster_scores = _band_terms(draw_items, cluster)
        critical_values.append(
            multiplier_critical_value(
                np.column_stack([estimate.influence_curve for _, estimate in draw_items]),
                # The curve's own standard error, as the single-draw and replicate paths read
                # it: without the leverage multiplier, and the switched variance's curve.
                np.array([_critical_std_error(estimate) for _, estimate in draw_items]),
                n=draw_items[0][1].n,
                cluster=cluster,
                alpha=alpha,
                n_replicates=n_replicates,
                kind=kind,
                random_state=random_state,
                centring=centring,
                cluster_scores=cluster_scores,
            )
        )
    critical = float(np.median(critical_values))
    if band_reference == "t":
        return _t_bands(
            items,
            critical,
            np.column_stack([estimate.influence_curve for _, estimate in items]),
            cluster=cluster,
            band_scale=band_scale,
            alpha=alpha,
            n_replicates=n_replicates,
            kind=kind,
            draw_critical_values=tuple(critical_values),
        )
    bands, scales = _band_endpoints(items, critical, band_scale)
    return SimultaneousBands(
        cautions=annotations_for.findings(item for _, item in items),
        assumptions=annotations_for.notes(item for _, item in items),
        support=_flag_band(UNCLASSIFIED, (item for _, item in items)),
        critical_value=critical,
        bands=bands,
        alpha=alpha,
        n_replicates=n_replicates,
        kind=kind,
        draw_critical_values=tuple(critical_values),
        band_scale=band_scale,
        scales=scales,
    )
