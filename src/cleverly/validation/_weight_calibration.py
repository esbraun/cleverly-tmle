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
which over-rejects exactly where the inverse weights are largest. The binned chi-square
calibration error (eq. (1) of the source, coarsened to the groups) is printed beside its
expectation under calibration as a descriptive size; neither is tested.

The null is the calibration of the fitted score, not its correctness: a coarsened score
:math:`E[\pi_0 \mid \text{partition}]` passes. Every tested member joins the Bonferroni
family of the calibration slopes in :class:`~cleverly.validation.NuisanceDiagnostics`, so the
critical value of each slope and the level of each member read the joined count. A member
is a finding or nothing: no reading says that a learner is adequate.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np
from scipy.stats import chi2

from .._summary import Detail, Summary, check_detail
from .._typing import BoolArray, FloatArray, IntArray
from ..data.weighting import REPORTED_DRAW
from ..exceptions import CapabilityError
from ..utils.frames import emit_frame

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators.base import TMLEResult

__all__ = [
    "IW_CANNOT_SHOW",
    "IW_FEW_CLUSTERS",
    "IW_FLOOR",
    "IW_IN_SAMPLE",
    "IW_MIN_CLUSTERS",
    "IW_NOT_PSD",
    "IW_SELECTED",
    "IW_TOO_FEW",
    "InverseWeightCalibration",
    "InverseWeightTest",
    "WeightGroup",
    "groups",
    "inverse_weight_calibration",
    "member",
    "weight_finding",
]

#: Effective expected rows of the level, and of its complement, a group needs before it
#: closes (X132 plan sec. 2.2). Provisional: the pilot of the registered study chooses
#: between 5 and 10.
IW_FLOOR: Final = 10.0

#: Clusters below which a clustered member is omitted: the within-cluster term of the
#: variance has at most ``C - 1`` effective degrees of freedom.
IW_MIN_CLUSTERS: Final = 40

#: Eigenvalues of a clustered null covariance below this share of the largest are dropped
#: from the rank, and one below minus this share makes the covariance not PSD.
_RANK_TOLERANCE: Final = 1e-10

#: Bins the grouping starts from, as the calibration table of the model check.
_START_BINS: Final = 10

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

#: The natural-course fit estimates no treatment mechanism, so no propensity member exists.
IW_NO_TREATMENT: Final = (
    "the fit estimates no treatment mechanism, so the treatment model has no inverse weight to test"
)

#: What every inverse-weight reading prints that it cannot show (X132 plan sec. 2.12).
IW_CANNOT_SHOW: Final[tuple[str, ...]] = (
    "Balance on finitely many functions is a necessary condition only, and a calibrated weight "
    "can still be the wrong function of W.",
    "The test reads the calibration of the fitted score within groups of that score, summed "
    "over folds; opposite miscalibrations in two folds can cancel, and a coarsened score that "
    "is calibrated passes.",
    "A correct learner with many covariates relative to the sample size can fail it, because "
    "its out-of-fold predictions are noisier than the law; a correctly specified parametric "
    "learner fitted by maximum likelihood is conservative. A flexible learner's out-of-fold "
    "weights can fail the test and the balance bands on most fits of a law it could represent; "
    "that describes those weights, not the law or the learner's quality.",
    "A learned score nearly balances the functions it fits as terms, so on learned scores the "
    "test is conservative there and informative mainly on other functions; declare them with "
    "functions=. Its p-value is exact only for a declared mechanism.",
)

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

Mechanism = Literal["propensity", "missingness", "treatment_observation", "intermediate"]
Role = Literal["estimated", "declared", "collaborative_working_model"]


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
    mechanism : {"propensity", "missingness", "treatment_observation", "intermediate"}
        The mechanism the clever covariate divides by.
    level : str
        The level the score is the probability of: the arm, ``"recorded"``, or the targeted
        intermediate level.
    role : {"estimated", "declared", "collaborative_working_model"}
        Whether the score was fitted, declared, or selected by a collaborative search.
    statistic : float
        The Wald chi-square, ``nan`` when no group formed, the clusters are too few or the
        covariance is not PSD.
    df : int
        Its degrees of freedom, the rank of the null covariance; 0 when no statistic exists.
    p_value : float
        The chi-square p-value, 0 when a row contradicts the score, ``nan`` when no statistic
        exists.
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
    backend : str or None
        Dataframe backend :meth:`to_frame` returns when ``data`` is omitted.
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
    backend: str | None = None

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
            p-value, family membership and finding, the two calibration errors, the largest
            group ``z``, the contradiction and boundary counts, the bound, the clipped share
            and the omission.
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


def groups(score: FloatArray, weights: FloatArray, floor: float = IW_FLOOR) -> IntArray:
    """Each row's group, ``-1`` when no group forms (X132 plan sec. 2.2).

    Ten equal-count bins of the score, right-closed, with edges at the distinct deciles so
    tied scores never split; empty bins drop. From the lowest score up, bins accumulate until
    the effective expected counts of the level, :math:`(\\sum w s)^2 / \\sum w^2 s`, and of its
    complement, :math:`(\\sum w (1 - s))^2 / \\sum w^2 (1 - s)`, both reach ``floor``; a last
    short run joins the group below it. The rule reads scores and weights only.

    Parameters
    ----------
    score : ndarray
        ``(n,)`` scores, each strictly between 0 and 1.
    weights : ndarray
        ``(n,)`` positive row weights.
    floor : float
        The expected-count floor.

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
    edges = np.unique(np.quantile(s, np.arange(1, _START_BINS) / _START_BINS))
    bins = np.searchsorted(edges, s, side="left")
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
) -> InverseWeightTest:
    """The inverse-weight calibration of one mechanism level on the rows it reads.

    ``finding`` is ``False`` here: the family level is known only once every member's
    label-free eligibility is, and :func:`members` sets it.

    Parameters
    ----------
    name : str
        The member's name.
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

    Returns
    -------
    InverseWeightTest
        The member, untested when ``omission`` is set or a label-free condition fails.
    """
    d = np.asarray(indicator, dtype=float)
    s = np.asarray(score, dtype=float)
    w = np.asarray(weights, dtype=float)
    moved = np.asarray(clipped, dtype=bool)
    at_zero, at_one = s <= 0.0, s >= 1.0
    contradictions = int(np.sum(at_zero & (d == 1.0)) + np.sum(at_one & (d == 0.0)))
    inside = ~(at_zero | at_one)
    codes = groups(s[inside], w[inside], floor)
    formed = codes >= 0
    rows = np.flatnonzero(inside)[formed]
    code = codes[formed]
    clusters = None if cluster is None else np.asarray(cluster)
    reason = omission
    if reason is None and clusters is not None and np.unique(clusters).size < IW_MIN_CLUSTERS:
        reason = IW_FEW_CLUSTERS
    if reason is None and rows.size == 0:
        reason = IW_TOO_FEW
    tested = reason is None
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
        clipped_share=float(np.mean(moved)) if moved.size else float("nan"),
        omission=reason,
    )
    if rows.size == 0:
        return base
    ds, ss, ws = d[rows], s[rows], w[rows]
    x = ds / ss - 1.0
    count = int(code.max()) + 1
    moment = np.bincount(code, weights=ws * x, minlength=count)
    diagonal = np.bincount(code, weights=ws * ws * (1.0 - ss) / ss, minlength=count)
    variance = np.diag(diagonal)
    if clusters is not None:
        _, inverse = np.unique(clusters[rows], return_inverse=True)
        sums = np.zeros((int(inverse.max()) + 1, count))
        np.add.at(sums, (inverse, code), ws * x)
        own = np.bincount(code, weights=(ws * x) ** 2, minlength=count)
        variance = variance + sums.T @ sums - np.diag(own)
    # With clusters each group's null variance is the diagonal of the full covariance, the
    # within-cluster cross-products of the group included; it can be negative off PSD.
    own_variance = np.diag(variance)
    mass = np.bincount(code, weights=ws, minlength=count)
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
    statistic, df, psd = _wald(moment, variance, clustered=clusters is not None)
    if reason == IW_FEW_CLUSTERS:
        statistic, df = float("nan"), 0
    if not psd and reason is None:
        reason = IW_NOT_PSD
    p_value = float(chi2.sf(statistic, df)) if df > 0 and math.isfinite(statistic) else float("nan")
    if contradictions:
        p_value = 0.0
    return replace(
        base,
        statistic=statistic,
        df=df,
        p_value=p_value,
        chi_square_error=error,
        chi_square_error_null=error_null,
        groups=found,
        omission=reason,
    )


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
        f"(chi-square {test.statistic:.1f} on {test.df} df, p {test.p_value:.2g}, below the "
        f"family level {level:.3g}){where}. Review the learner before you change the model"
    )


# ------------------------------------------------------------------ the members of a fit


def members(
    result: TMLEResult,
    *,
    treatment_role: str | None,
    slopes: int,
    floor: float = IW_FLOOR,
) -> InverseWeightCalibration:
    """Every member of a point TMLE fit, tested in one family with ``slopes`` slope tests.

    The members read the first cross-fitting draw (``result.nuisance``), as the model check
    does.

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

    Returns
    -------
    InverseWeightCalibration
        The reading.
    """
    from .nuisance import CALIBRATION_FAMILY_ALPHA

    data = result.data
    nuisance = result.nuisance
    config = result.config
    treatment = np.asarray(data.treatment, dtype=float)
    every = np.ones(data.n, dtype=bool)
    recorded = data.treatment_recorded if data.has_missing_treatment else every
    in_sample = bool(nuisance.folds.is_single)
    fitted = IW_IN_SAMPLE if in_sample else None
    cluster = data.cluster
    weights = np.asarray(data.weights, dtype=float)
    lower = float(config.missingness_bound)
    response_bound = (lower, 1.0)
    found: list[InverseWeightTest] = []
    omissions: list[str] = []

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
        found.append(
            member(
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
            )
        )

    if nuisance.fits_treatment:
        propensity = nuisance.propensity
        bounds = (float(config.g_bounds[0]), float(config.g_bounds[1]))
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

    family = slopes + sum(test.tested for test in found)
    cut = CALIBRATION_FAMILY_ALPHA / family if family else 0.0
    tests = tuple(
        replace(
            test,
            finding=bool(
                test.tested
                and test.omission is None
                and math.isfinite(test.p_value)
                and test.p_value < cut
            ),
        )
        for test in found
    )
    return InverseWeightCalibration(
        tests=tests,
        omissions=tuple(omissions),
        n_repeats=result.n_repeats,
        reported_repeat=REPORTED_DRAW,
        evaluation="in_sample" if in_sample else "out_of_fold",
        floor=float(floor),
        cannot_show=_cannot_show(result, tests, weights),
        family_size=family,
        alpha=CALIBRATION_FAMILY_ALPHA,
        backend=data.backend,
    )


def _cannot_show(
    result: Any, tests: Sequence[InverseWeightTest], weights: FloatArray
) -> tuple[str, ...]:
    extra = []
    estimator = getattr(result, "estimator", None)
    if result.fitted_method == "drtmle" and "Q" in tuple(getattr(estimator, "guard", ())):
        extra.append(IW_DRTMLE)
    if any(test.clipped_share > 0.0 for test in tests):
        extra.append(IW_CLIPPED)
    if weights.size and not np.allclose(weights, weights[0]):
        extra.append(IW_WEIGHTED)
    return (*IW_CANNOT_SHOW, *extra)


def inverse_weight_calibration(result: Any) -> InverseWeightCalibration:
    """Test whether the inverse weights of a point TMLE fit are calibrated.

    For each mechanism level the clever covariate divides by (each treatment arm, the
    probability that the outcome or the treatment is recorded, the targeted intermediate
    level), the binned moments of :math:`D/s - 1` over groups of the unclipped score, a Wald
    chi-square with the null variance of independent rows plus the fit's within-cluster term,
    and the binned chi-square calibration error as a descriptive size. The members share one
    Bonferroni family with the calibration slopes of
    :meth:`~cleverly.assessment.DiagnosticsFacade.nuisance_models`, which reads the same object.
    A member is a finding or nothing: ``passed`` is ``False`` or ``None``.

    Parameters
    ----------
    result : TMLEResult
        A point fit of ``TMLE``, ``CTMLE`` or ``DRTMLE`` with an arm-coded treatment.

    Returns
    -------
    InverseWeightCalibration
        One member per mechanism level, with the groups each one tested.

    Raises
    ------
    CapabilityError
        On a fit the tools do not read: a non-TMLE estimator, a longitudinal or other later
        family, a sampling or replicate-weight design, a continuous treatment, or a direct
        ``riesz_tmle`` fit. The record names the reason and an alternative.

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
    >>> reading.passed is True
    False
    """
    from .._trial_family import refuse_augmented_trial
    from ._weight_refusals import weight_tools_refusal
    from .nuisance import nuisance_diagnostics

    # Every public entry point refuses an adaptive trial fit first, as nuisance_diagnostics does.
    refuse_augmented_trial(result, "inverse_weight_calibration", "report")
    refusal = weight_tools_refusal(result, "inverse_weight_calibration()")
    if refusal is not None:
        raise CapabilityError.from_refusal(refusal)
    reading = nuisance_diagnostics(result).weight_calibration
    assert reading is not None
    return reading
