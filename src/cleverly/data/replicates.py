r"""Replicate-weight designs: the declaration, and the design it resolves to (roadmap X2).

A survey that publishes replicate weight columns (BRR, Fay, the delete-one-PSU jackknives, the
Rao-Wu bootstrap) publishes a variance estimator, not a second estimand. The estimand stays
:math:`\Psi(P_w)` of :mod:`cleverly.data.weighting`, and the full-sample ``weights=`` column
defines the tilt. :class:`ReplicateDesign` declares the columns and their constants, and
:func:`resolve_replicates` turns them into :class:`ReplicateWeights`: the multipliers
:math:`m_{ri} = w_{ri}/w_i`, the constants of each type, the PSU groups the replicates were built
on, and the facts the design degrees of freedom are counted from.
:mod:`cleverly.inference.replicate` computes the variances.

**The constants.** With :math:`R` columns,

======================  ===================================  ====================
type                    scale                                rscales
======================  ===================================  ====================
``"BRR"``               :math:`1/R`                          1
``"Fay"``               :math:`1/(R(1-\rho)^2)`              1
``"JK1"``               :math:`(R-1)/R`                      1
``"JKn"``               1                                    :math:`(n_h-1)/n_h`
``"bootstrap"``         :math:`K/(R-1)`                      1
``"other"``             declared                             declared
======================  ===================================  ====================

(Krewski and Rao 1981, (2.2)-(2.4) and (2.12); Judkins 1990, p. 225; Fay 1989, (3.1);
Kolenikov 2010, Sections 3.1-3.3, eq. (13)). The centre is the full-sample value (``mse=True``)
for every type but the bootstrap, whose default is the mean of the replicates: the non-MSE
form is unbiased for the linearized variance, and the MSE form carries the factor
:math:`R/(R-1)`.

**The groups.** Folds, the degrees of freedom and the checks below need the PSUs. They are
``id=`` when declared. Otherwise a type whose replicates delete whole PSUs (BRR, the
jackknives, the bootstrap, and ``"other"`` with zeros) groups the positive-weight rows by the
set of replicates that set them to zero, and an unadjusted Fay design groups them by the set
of replicates that weight them up by :math:`2-\rho`. Each zero-weight row is a group of its
own. A positive-weight row that no replicate zeroes, an adjusted Fay design, and ``"other"``
without zeros need ``id=``: their PSUs cannot be told apart from the columns.

**The degrees of freedom** count the deletion structure and never the multiplier values,
because calibration inside a replicate raises the rank of the multipliers while every PSU stays
constant within itself (:func:`replicate_df`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final, Literal, cast

import numpy as np

from .._refusal import Refusal, RefusalReason
from .._typing import BoolArray, FloatArray, IntArray
from ..exceptions import CapabilityError
from ..utils.frames import freeze_arrays

__all__ = [
    "REPLICATE_TYPES",
    "SUCCESSIVE_DIFFERENCE_REFUSAL",
    "ReplicateDesign",
    "ReplicateType",
    "ReplicateWeights",
    "check_groups",
    "derive_groups",
    "fay_adjusted",
    "jkn_rscales",
    "replicate_df",
    "resolve_replicates",
]

#: The replicate types the package reads.
ReplicateType = Literal["BRR", "Fay", "JK1", "JKn", "bootstrap", "other"]

#: The accepted values of :attr:`ReplicateDesign.type`.
REPLICATE_TYPES: Final[tuple[str, ...]] = ("BRR", "Fay", "JK1", "JKn", "bootstrap", "other")

#: The types whose replicates delete whole PSUs, so the zero pattern identifies them.
_DELETING_TYPES: Final = frozenset({"BRR", "JK1", "JKn", "bootstrap"})

#: The types whose df counts PSUs minus design strata.
_STRATA_DF_TYPES: Final = frozenset({"JKn", "bootstrap"})

#: How a :class:`ReplicateWeights` found its groups.
GroupSource = Literal["id", "zero_pattern", "fay_pattern"]

#: The rank tolerance of ``survey``'s ``degf.svyrep.design``.
_RANK_TOL: Final[float] = 1e-5

#: The refusal of successive-difference and ACS replication.
SUCCESSIVE_DIFFERENCE_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INFERENCE_GAP,
    "Successive-difference replication is built for systematic samples. Ash (2014, Theorem 1) "
    "gives the form of its variance and no consistency result, and this package has read none "
    "for a smooth function of totals, so no interval is claimed for it.",
    alternative=(
        "If the agency publishes the constants of a design that BRR, Fay, JK1, JKn or bootstrap "
        "covers, declare that type, or declare type='other' with scale= and rscales= and read "
        "the experimental label."
    ),
)

_JK2_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "type='JK2' is the paired-PSU jackknife of some agency files, and its constants differ by "
    "agency. Declare type='JKn' with rscales= from the agency's documentation, or "
    "type='other' with scale= and rscales=.",
)

_FPC_REFUSAL: Final[Refusal] = Refusal(
    RefusalReason.DIFFERENT_ESTIMAND,
    "A finite-population correction targets the finite-population parameter. This package "
    "estimates the super-population parameter Psi(P_w) of the tilted law "
    "(cleverly.data.weighting), whose with-replacement variance carries no correction (Krewski "
    "and Rao 1981 assume with-replacement PSUs; Rao 1994 p. 36 notes that the uncorrected form "
    "over-estimates the finite-population variance).",
    alternative="Drop fpc=.",
)

_COMBINED_WITHOUT_WEIGHTS: Final[str] = (
    "replicates= with combined=True reads each replicate column as analysis weights, and the "
    "multiplier of row i is w_ri / w_i, so the full-sample weights= column is needed."
)

_ZERO_MASS_REPLICATE: Final[str] = (
    "Replicate column {col} gives weight {value:.6g} to {count} rows whose full-sample weight is "
    "zero. Those rows carry no mass in the estimate, and their influence-curve value is not "
    "defined, so the replicate would estimate the tilt of a different population."
)

_NEVER_ZEROED: Final[str] = (
    "{count} rows with positive weight are set to zero by no replicate (a certainty PSU, or a "
    "design that deletes only some PSUs), so the package cannot tell their PSUs apart. Pass "
    "id= with the PSU or the variance pseudo-PSU."
)

_OTHER_WITHOUT_ZEROS: Final[str] = (
    "These replicates delete no PSU and have no Fay pattern, so the package cannot recover the "
    "units they were built on. Pass id= with the unit the replicate weights were assigned to: "
    "the PSU, the variance pseudo-PSU, or the household of a person-level file."
)

_ID_SPLITS: Final[str] = (
    "id= puts rows that the replicate weights treat identically (zeroed, or perturbed upward, "
    "in exactly the same replicates) into {k} different groups (for example {a} and {b}), so a "
    "fold could split the unit the replicates were built on. Pass the PSU or a coarser unit as "
    "id=."
)

_JKN_DERIVATION: Final[str] = (
    "type='JKn' derives each replicate's rscale (n_h - 1)/n_h only when, in every declared "
    "stratum, each PSU is deleted in exactly one replicate that deletes nothing else. Stratum "
    "{h} holds {n_h} PSU groups and {d} deleting replicates. Pass rscales= from the agency's "
    "documentation."
)

_JKN_IDLE: Final[str] = (
    "type='JKn' derives each replicate's rscale (n_h - 1)/n_h from the one PSU it deletes, and "
    "replicate {r} deletes none. Pass rscales= from the agency's documentation."
)

_JKN_NEEDS_STRATA: Final[str] = (
    "type='JKn' derives each replicate's rscale (n_h - 1)/n_h from the declared design strata, "
    "and these replicates declare no strata=. Pass strata= naming the design-strata column, or "
    "rscales= from the agency's documentation."
)

_OTHER_DEGF: Final[str] = (
    "type='other' has no structural degrees of freedom the package can count. Declare degf= "
    "from the design's documentation."
)

_STRATA_OR_DEGF: Final[str] = (
    "The degrees of freedom of a {type} design are the PSUs minus the strata, and adjusted "
    "replicate weights do not reveal the strata. Pass strata= with the design strata (a "
    "constant column for an unstratified design), or declare degf=."
)

_FAY_PATTERN: Final[str] = (
    "type='Fay' with rho={rho:g} multiplies each full-sample weight by {rho:g} or {high:g}, and in "
    "column {col} some row's replicate weight does not match exactly one of the two. Check "
    "columns=, type= and rho= against the agency's documentation first. Only if it documents Fay "
    "weights that were adjusted within the replicate (calibration, post-stratification or "
    "non-response), whose pattern does not identify the PSUs or the design degrees of freedom, "
    "also pass {missing}."
)

_FAY_ID: Final[str] = "id= (cluster= on a study design) with the PSU or variance pseudo-PSU"

_FAY_DEGF: Final[str] = "degf= from that documentation"

_SPLIT_GROUP: Final[str] = (
    "Rows of PSU {g} are set to zero in different replicates ({col} zeroes {a} of its {k} "
    "rows), so the replicates do not delete whole PSUs and their degrees of freedom cannot be "
    "counted. Check id=, or declare type='other' with scale=, rscales= and degf=."
)

_JK1_PATTERN: Final[str] = (
    "type='JK1' deletes one PSU group in each replicate and each group in one replicate, but "
    "{what}. Columns that delete half of the PSUs, each PSU in half of the replicates, are BRR "
    "half-samples: declare type='BRR' (with strata=). Otherwise declare the type the agency "
    "documents, or type='other' with scale=, rscales= and degf=."
)

_HALF_SAMPLE_PATTERN: Final[str] = (
    "type='BRR' builds each replicate from half-samples, so each PSU group that a replicate "
    "deletes is deleted in about half of the replicates, but PSU group {group} is deleted in {d} "
    "of the {R} columns. Columns that delete one PSU each are a jackknife: declare type='JK1' or "
    "'JKn'. Otherwise declare the type the agency documents, or type='other' with scale=, rscales= "
    "and degf=."
)

_NO_DELETION: Final[str] = (
    "type='{type}' deletes PSUs, but no replicate column sets a positive-weight row to zero. "
    "Columns that only scale rows up and down are Fay replicates: declare type='Fay' with rho=, "
    "or type='other' with scale=, rscales= and degf=."
)

_STRATA_SPLIT_GROUP: Final[str] = (
    "strata= gives rows of PSU group {g} more than one design stratum, and a PSU lies in one "
    "stratum. Pass the design stratum of each PSU."
)

_REPEATED_ROWS: Final[str] = (
    "This refutation refits on rows drawn with replacement, which duplicates rows of a "
    "replicate design: a duplicated row carries its replicate weights twice, and the columns "
    "stop describing the design."
)


def _refuse(text: str) -> CapabilityError:
    """The invalid-declaration refusal of a replicate design, as an error to raise."""
    return CapabilityError.from_refusal(Refusal(RefusalReason.INVALID_DECLARATION, text))


#: The refusal of a row index that repeats a row of a replicate design.
REPEATED_ROWS_REFUSAL: Final[Refusal] = Refusal(RefusalReason.INVALID_DECLARATION, _REPEATED_ROWS)


@dataclass(frozen=True)
class ReplicateDesign:
    r"""The replicate weight columns of a survey, and the constants of their variance.

    Pass it as ``replicates=`` to a design (:class:`~cleverly.PointTreatment`) or to
    :meth:`CausalData.from_frame <cleverly.data.CausalData.from_frame>`. The full-sample
    ``weights=`` column keeps defining the estimand; the replicate columns only replace the
    variance of every reported estimate (:mod:`cleverly.inference.replicate`).

    Parameters
    ----------
    columns : sequence of str
        The replicate weight columns, in order. At least two; each finite, non-negative and
        not all zero.
    type : {"BRR", "Fay", "JK1", "JKn", "bootstrap", "other"}
        The replication method. ``"successive-difference"``, ``"ACS"`` and ``"JK2"`` are
        refused, with the reason.
    rho : float or None, default=None
        Fay's perturbation :math:`k`, required for ``"Fay"`` with :math:`0<\rho<1`, and refused
        for every other type.
    rscales : sequence of float or None, default=None
        The per-replicate factors. ``"JKn"`` takes them, or derives :math:`(n_h-1)/n_h` from
        the deletions and ``strata=``, and refuses a declaration with neither. ``"other"``
        requires them. Refused for the other types.
    scale : float or None, default=None
        The overall factor of ``"other"``, which requires it. Refused for the other types.
    combined : bool, default=True
        ``True``: the columns are analysis weights, and the full-sample ``weights=`` is
        required. ``False``: the columns are multipliers of ``weights=``.
    mse : bool or None, default=None
        Centre the replicates at the full-sample value (``True``) or at their mean
        (``False``). ``None`` is ``True`` for every type but ``"bootstrap"``.
    bootstrap_average : int, default=1
        :math:`K` of the mean bootstrap, for ``"bootstrap"`` only.
    degf : int or None, default=None
        A declared design df, which caps the counted one. Required for ``"other"``, for
        ``"JKn"`` and ``"bootstrap"`` without ``strata=``, and for an adjusted Fay design.
    strata : str or None, default=None
        The design-strata column: it balances cross-fitting folds within strata, derives the
        ``"JKn"`` rscales and counts the ``"JKn"`` and ``"bootstrap"`` df.
    fpc : object, default=None
        Refused: the package estimates the super-population parameter.

    Examples
    --------
    >>> from cleverly import ReplicateDesign
    >>> design = ReplicateDesign(columns=("r1", "r2", "r3", "r4"), type="Fay", rho=0.5)
    >>> design.type, design.resolved_mse
    ('Fay', True)
    """

    columns: tuple[str, ...]
    type: str
    rho: float | None = None
    rscales: tuple[float, ...] | None = None
    scale: float | None = None
    combined: bool = True
    mse: bool | None = None
    bootstrap_average: int = 1
    degf: int | None = None
    strata: str | None = None
    fpc: Any = None

    def __post_init__(self) -> None:
        if self.fpc is not None:
            raise CapabilityError.from_refusal(_FPC_REFUSAL)
        kind = str(self.type)
        if kind.lower() in ("successive-difference", "successive_difference", "sdr", "acs"):
            raise CapabilityError.from_refusal(SUCCESSIVE_DIFFERENCE_REFUSAL)
        if kind.upper() == "JK2":
            raise CapabilityError.from_refusal(_JK2_REFUSAL)
        if kind not in REPLICATE_TYPES:
            raise _refuse(f"type must be one of {list(REPLICATE_TYPES)}; got {self.type!r}.")
        columns = (self.columns,) if isinstance(self.columns, str) else tuple(self.columns)
        object.__setattr__(self, "columns", tuple(str(name) for name in columns))
        if len(self.columns) < 2:
            raise _refuse("replicates= needs at least two replicate weight columns.")
        if len(set(self.columns)) != len(self.columns):
            raise _refuse(f"replicate columns repeat a name: {list(self.columns)}.")
        if kind == "Fay":
            if self.rho is None or not 0.0 < float(self.rho) < 1.0:
                raise _refuse(f"type='Fay' needs rho= with 0 < rho < 1; got {self.rho!r}.")
        elif self.rho is not None:
            raise _refuse(f"rho= is Fay's perturbation and type={kind!r} takes none.")
        if self.rscales is not None:
            if kind not in ("JKn", "other"):
                raise _refuse(f"rscales= is fixed by type={kind!r}; drop it.")
            scales = tuple(float(value) for value in self.rscales)
            if len(scales) != len(self.columns) or not all(
                np.isfinite(value) and value >= 0.0 for value in scales
            ):
                raise _refuse("rscales= needs one finite non-negative factor per replicate column.")
            object.__setattr__(self, "rscales", scales)
        elif kind == "other":
            raise _refuse("type='other' needs rscales= from the design's documentation.")

        if kind == "other":
            if self.scale is None or not (np.isfinite(self.scale) and self.scale > 0.0):
                raise _refuse(
                    "type='other' needs a positive scale= from the design's documentation."
                )
            if self.degf is None:
                raise _refuse(_OTHER_DEGF)
        elif self.scale is not None:
            raise _refuse(f"scale= is fixed by type={kind!r}; drop it.")
        if kind != "bootstrap" and self.bootstrap_average != 1:
            raise _refuse(
                "bootstrap_average= is the K of the mean bootstrap; type='bootstrap' only."
            )
        if int(self.bootstrap_average) < 1:
            raise _refuse("bootstrap_average= must be a positive integer.")
        if self.degf is not None and int(self.degf) < 1:
            raise _refuse(f"degf= must be a positive integer; got {self.degf!r}.")
        if kind in _STRATA_DF_TYPES and self.strata is None and self.degf is None:
            raise _refuse(_STRATA_OR_DEGF.format(type=kind))
        if kind == "JKn" and self.strata is None and self.rscales is None:
            # One stratum is a guess: a design of 2 PSUs per stratum would read (G-1)/G for
            # (n_h-1)/n_h = 1/2 and inflate the variance by about 2 (plan 1.1: never guessed).
            raise _refuse(_JKN_NEEDS_STRATA)

    @property
    def resolved_mse(self) -> bool:
        """The centre the variance takes: the declared ``mse``, or the type's default."""
        if self.mse is not None:
            return bool(self.mse)
        return self.type != "bootstrap"


@dataclass(frozen=True, eq=False)
class ReplicateWeights:
    r"""A resolved replicate design: multipliers, constants and PSU groups, row-aligned.

    Built by :func:`resolve_replicates` and held as :attr:`CausalData.replicates
    <cleverly.data.CausalData.replicates>`. Compared by identity, since every estimate of one
    fit shares it.

    Parameters
    ----------
    multipliers : ndarray
        ``(n, R)`` :math:`m_{ri}=w_{ri}/w_i`, and 0 where :math:`w_i=0`.
    scale : float
        The overall factor.
    rscales : ndarray
        ``(R,)`` the per-replicate factors.
    mse : bool
        Whether the replicates are centred at the full-sample value.
    type : str
        One of :data:`REPLICATE_TYPES`.
    rho : float or None
        Fay's perturbation, or ``None``.
    columns : tuple of str
        The replicate columns, in order.
    degf : int or None
        The declared design df, or ``None``.
    groups : ndarray of int
        ``(n,)`` the PSU group of each row, contiguous codes.
    group_source : {"id", "zero_pattern", "fay_pattern"}
        How the groups were found.
    strata : ndarray of int or None
        ``(n,)`` the design stratum code of each row, or ``None`` without ``strata=``.
    fay_adjusted : bool
        Whether a Fay design's replicate weights were adjusted within the replicate.
    indicator : ndarray of bool or None
        ``(n, R)`` the deletion (zero) indicator of a deleting type, or the up-weighting
        indicator of an unadjusted Fay design, which the structural df counts. ``None``
        otherwise.
    positive : ndarray of bool
        ``(n,)`` the rows with positive full-sample weight.

    Attributes
    ----------
    n_replicates : int
    """

    multipliers: FloatArray
    scale: float
    rscales: FloatArray
    mse: bool
    type: str
    rho: float | None
    columns: tuple[str, ...]
    degf: int | None
    groups: IntArray
    group_source: GroupSource
    strata: IntArray | None
    fay_adjusted: bool
    indicator: BoolArray | None
    positive: BoolArray

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def n_replicates(self) -> int:
        """The number of replicate columns, :math:`R`."""
        return int(self.multipliers.shape[1])

    def replicate_weights(self, r: int, weights: FloatArray) -> FloatArray:
        """The analysis weights of replicate ``r``: its multipliers times ``weights``.

        Parameters
        ----------
        r : int
            The replicate's column index.
        weights : ndarray
            ``(n,)`` the full-sample weights, on any scale.

        Returns
        -------
        ndarray
            ``(n,)`` :math:`m_{ri}w_i`, on the scale of ``weights``.
        """
        return np.asarray(self.multipliers[:, int(r)] * np.asarray(weights, dtype=float))

    def subset(self, index: Any) -> ReplicateWeights:
        """The design restricted to ``index``, a domain of the same replicates.

        Parameters
        ----------
        index : array-like of int or bool
            The kept rows.

        Returns
        -------
        ReplicateWeights
            The kept rows' multipliers, groups (re-coded contiguously, as
            :meth:`CausalData.subset <cleverly.data.CausalData.subset>` re-codes clusters),
            strata and indicator, with the same constants.

        Raises
        ------
        CapabilityError
            When ``index`` repeats a row, as a resampling refutation would.
        """
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        if np.unique(idx).size != idx.size:
            raise CapabilityError.from_refusal(REPEATED_ROWS_REFUSAL)
        groups = np.unique(self.groups[idx], return_inverse=True)[1].astype(np.int64)
        return ReplicateWeights(
            multipliers=self.multipliers[idx],
            scale=self.scale,
            rscales=self.rscales,
            mse=self.mse,
            type=self.type,
            rho=self.rho,
            columns=self.columns,
            degf=self.degf,
            groups=groups.reshape(-1),
            group_source=self.group_source,
            strata=None if self.strata is None else self.strata[idx],
            fay_adjusted=self.fay_adjusted,
            indicator=None if self.indicator is None else self.indicator[idx],
            positive=self.positive[idx],
        )


def _rounding_unit(values: FloatArray) -> float | None:
    """The largest power of ten from 1e3 down to 1e-6 that divides every value, or ``None``."""
    positive = values[values > 0.0]
    for exponent in range(3, -7, -1):
        unit = 10.0**exponent
        ratio = positive / unit
        if np.all(np.abs(ratio - np.rint(ratio)) * unit <= 1e-9 * positive):
            return unit
    return None


def fay_adjusted(
    weights: FloatArray, columns: FloatArray, rho: float, combined: bool
) -> tuple[bool, BoolArray]:
    r"""Whether Fay replicate weights were adjusted, and each weight's up-weighting flag.

    A replicate weight of a positive-weight row is unadjusted when it matches
    :math:`t\,w_i` for exactly one :math:`t\in\{\rho, 2-\rho\}`. With ``combined=True`` the
    match reads the weights' own rounding unit :math:`u`, the largest power of ten from
    :math:`10^3` down to :math:`10^{-6}` that divides every positive full-sample and replicate
    weight: :math:`|w_{ri}-t\,w_i|\le\frac u2(1+t)`, since each recorded weight is within
    :math:`u/2` of its unrounded value. A file that no such power divides is matched to
    ``1e-9`` relative. With ``combined=False`` the multipliers are matched to ``1e-4``
    relative. A ratio tolerance on :math:`m=w_r/w` cannot do this, because the ratio carries
    both roundings.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` the full-sample weights as supplied (``combined=True``), or any positive
        weights (``combined=False``).
    columns : ndarray
        ``(n, R)`` the replicate columns as supplied.
    rho : float
        Fay's perturbation.
    combined : bool
        Whether ``columns`` are analysis weights (``True``) or multipliers.

    Returns
    -------
    tuple of (bool, ndarray of bool)
        ``True`` when some weight matches both values or neither, and ``(n, R)`` the rows
        that match :math:`2-\rho`. Zero-weight rows read ``False``.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    x = np.asarray(columns, dtype=float)
    positive = w > 0.0
    up = np.zeros(x.shape, dtype=bool)
    if not np.any(positive):
        return False, up
    wp = w[positive][:, None]
    xp = x[positive]
    low_t, high_t = float(rho), 2.0 - float(rho)
    if combined:
        unit = _rounding_unit(np.concatenate([w[positive], xp.reshape(-1)]))

        def matches(t: float) -> BoolArray:
            if unit is None:
                return np.asarray(np.abs(xp - t * wp) <= 1e-9 * t * wp)
            return np.asarray(np.abs(xp - t * wp) <= unit / 2.0 * (1.0 + t))

    else:

        def matches(t: float) -> BoolArray:
            return np.asarray(np.abs(xp - t) <= 1e-4 * t)

    low, high = matches(low_t), matches(high_t)
    adjusted = bool(np.any(low == high))
    up[positive] = high & ~low
    return adjusted, up


def _pattern_codes(pattern: BoolArray) -> IntArray:
    """Contiguous codes of the distinct rows of a boolean pattern matrix."""
    _, codes = np.unique(np.ascontiguousarray(pattern), axis=0, return_inverse=True)
    return np.asarray(codes, dtype=np.int64).reshape(-1)


def derive_groups(weights: FloatArray, pattern: BoolArray) -> tuple[IntArray, int]:
    """The PSU groups a replicate pattern identifies, and the rows it cannot place.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` the full-sample weights.
    pattern : ndarray of bool
        ``(n, R)`` the zero indicator of a deleting type, or the up-weighting indicator of an
        unadjusted Fay design.

    Returns
    -------
    tuple of (ndarray of int, int)
        ``(n,)`` contiguous group codes: positive-weight rows grouped by their pattern, and
        each zero-weight row a group of its own; and the count of positive-weight rows whose
        pattern is empty, which no group can hold.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    positive = w > 0.0
    raw = np.full(w.size, -1, dtype=np.int64)
    pattern = np.asarray(pattern, dtype=bool)
    unplaced = int(np.count_nonzero(positive & ~pattern.any(axis=1)))
    if np.any(positive):
        raw[positive] = _pattern_codes(pattern[positive])
    offset = int(raw.max()) + 1 if np.any(positive) else 0
    zero_rows = np.flatnonzero(~positive)
    raw[zero_rows] = offset + np.arange(zero_rows.size)
    groups = np.unique(raw, return_inverse=True)[1].astype(np.int64)
    return groups.reshape(-1), unplaced


def check_groups(
    cluster: IntArray, weights: FloatArray, pattern: BoolArray, deleting: bool
) -> None:
    """Refuse groups that the replicate pattern contradicts.

    On a deleting type every group's positive-weight rows must share one zero pattern. On
    every type with a pattern, rows that share a non-empty pattern must share a group: an
    ``id=`` that splits them is finer than the unit the replicates were built on.

    Parameters
    ----------
    cluster : ndarray of int
        ``(n,)`` the group codes (``id=``).
    weights : ndarray
        ``(n,)`` the full-sample weights.
    pattern : ndarray of bool
        ``(n, R)`` the zero or up-weighting indicator.
    deleting : bool
        Whether the type deletes whole PSUs, which adds the one-pattern rule.

    Raises
    ------
    CapabilityError
        Code ``invalid_declaration``, naming the group or the split.
    """
    codes = np.asarray(cluster).reshape(-1)
    positive = np.asarray(weights, dtype=float).reshape(-1) > 0.0
    pattern = np.asarray(pattern, dtype=bool)
    if deleting:
        for group in np.unique(codes[positive]):
            rows = positive & (codes == group)
            block = pattern[rows]
            varies = np.flatnonzero(block.any(axis=0) & ~block.all(axis=0))
            if varies.size:
                col = int(varies[0])
                raise _refuse(
                    _SPLIT_GROUP.format(
                        g=int(group),
                        col=f"replicate {col}",
                        a=int(block[:, col].sum()),
                        k=int(block.shape[0]),
                    )
                )
    live = positive & pattern.any(axis=1)
    if not np.any(live):
        return
    pattern_code = _pattern_codes(pattern[live])
    held = codes[live]
    for code in np.unique(pattern_code):
        owners = np.unique(held[pattern_code == code])
        if owners.size > 1:
            raise _refuse(_ID_SPLITS.format(k=int(owners.size), a=int(owners[0]), b=int(owners[1])))


def check_type_pattern(
    design: ReplicateDesign,
    groups: IntArray,
    pattern: BoolArray,
    positive: BoolArray,
) -> None:
    """Refuse deleting columns whose pattern contradicts a declared BRR or JK1 type.

    The constants of a type are right only for columns built by its construction. A JK1 column
    deletes at most one PSU group, and a group is deleted in at most one column. In BRR each
    group that any column deletes is deleted in half of the columns on a Hadamard design, so a
    group deleted in fewer than 3/8 or more than 5/8 of them refuses; that band tolerates
    hand-built half-sample sets with an odd number of columns. The checks count
    deletions per column and per group, so they hold on a domain subset that drops some PSUs,
    and a certainty stratum that no column deletes is left out. Delete-one columns read as BRR
    would give a variance about ``1/(R-1)`` of the right one, and half-samples read as JK1 one
    about ``R - 1`` times too large. JKn checks its own pattern (:func:`jkn_rscales`),
    unadjusted Fay columns that were built otherwise read as adjusted (:func:`fay_adjusted`),
    and the bootstrap and ``"other"`` carry no fixed pattern.

    Parameters
    ----------
    design : ReplicateDesign
        The declaration.
    groups : ndarray of int
        ``(n,)`` the PSU group codes.
    pattern : ndarray of bool
        ``(n, R)`` the zero indicator.
    positive : ndarray of bool
        ``(n,)`` the rows with positive full-sample weight.

    Raises
    ------
    CapabilityError
        Code ``invalid_declaration``, naming the column or the group, the counts and the type to
        declare.
    """
    if design.type not in ("JK1", "BRR"):
        return
    codes = np.asarray(groups).reshape(-1)
    zeroed = np.asarray(pattern, dtype=bool) & positive[:, None]
    labels = np.unique(codes[positive])
    # hit[g, r]: column r deletes group g
    hit = np.zeros((labels.size, zeroed.shape[1]), dtype=bool)
    index = np.searchsorted(labels, codes)
    for r in range(zeroed.shape[1]):
        hit[np.unique(index[zeroed[:, r]]), r] = True
    if not hit.any():
        raise _refuse(_NO_DELETION.format(type=design.type))
    per_column = hit.sum(axis=0)
    per_group = hit.sum(axis=1)
    R = hit.shape[1]
    if design.type == "JK1":
        r = int(np.argmax(per_column))
        if per_column[r] > 1:
            raise _refuse(
                _JK1_PATTERN.format(
                    what=f"column {design.columns[r]} deletes {per_column[r]} groups"
                )
            )
        g = int(np.argmax(per_group))
        if per_group[g] > 1:
            raise _refuse(
                _JK1_PATTERN.format(
                    what=f"PSU group {int(labels[g])} is deleted in {per_group[g]} columns"
                )
            )
        return
    for index_g in np.flatnonzero(per_group > 0):
        d = int(per_group[index_g])
        if 8 * d < 3 * R or 8 * d > 5 * R:
            raise _refuse(_HALF_SAMPLE_PATTERN.format(group=int(labels[index_g]), d=d, R=R))


def _group_strata(
    groups: IntArray, strata: IntArray | None, positive: BoolArray
) -> IntArray | None:
    """The design stratum of each positive-weight group, or ``None`` without strata."""
    if strata is None:
        return None
    labels = np.unique(groups[positive])
    out = np.empty(labels.size, dtype=np.int64)
    for index, group in enumerate(labels):
        held = np.unique(strata[positive & (groups == group)])
        if held.size > 1:
            raise _refuse(_STRATA_SPLIT_GROUP.format(g=int(group)))
        out[index] = int(held[0])
    return out


def jkn_rscales(
    multipliers: FloatArray, groups: IntArray, strata: IntArray, weights: FloatArray
) -> FloatArray:
    r"""The JKn rscales :math:`(n_h-1)/n_h`, derived from the deletions.

    Each replicate must delete exactly one positive-weight group, and each such group must be
    deleted by exactly one replicate. The rscale of replicate :math:`r` is then
    :math:`(n_h-1)/n_h` for the stratum :math:`h` of the group it deletes, with :math:`n_h`
    the positive-weight groups of that stratum. A design without ``strata=`` declares its
    rscales, so this is never called without strata.

    Parameters
    ----------
    multipliers : ndarray
        ``(n, R)`` the multipliers.
    groups : ndarray of int
        ``(n,)`` the PSU groups.
    strata : ndarray of int
        ``(n,)`` the design strata.
    weights : ndarray
        ``(n,)`` the full-sample weights.

    Returns
    -------
    ndarray
        ``(R,)`` the rscales.

    Raises
    ------
    CapabilityError
        Code ``invalid_declaration`` when the deletions are not one PSU per replicate in every
        stratum, a JK2-shaped file among them, whose derived rscale would halve the variance.
    """
    positive = np.asarray(weights, dtype=float).reshape(-1) > 0.0
    codes = np.asarray(groups).reshape(-1)
    labels = np.unique(codes[positive])
    layer = np.asarray(strata)
    stratum_of = _group_strata(codes, layer, positive)
    assert stratum_of is not None
    zero = positive[:, None] & (np.asarray(multipliers) == 0.0)
    deleted = [np.unique(codes[zero[:, r]]) for r in range(zero.shape[1])]
    times = np.zeros(labels.size, dtype=np.int64)
    for hit in deleted:
        times[np.searchsorted(labels, hit)] += 1
    for h in np.unique(stratum_of):
        members = labels[stratum_of == h]
        replicates = [hit for hit in deleted if np.isin(hit, members).any()]
        clean = all(hit.size == 1 for hit in replicates) and bool(
            np.all(times[stratum_of == h] == 1)
        )
        if not clean:
            raise _refuse(
                _JKN_DERIVATION.format(h=int(h), n_h=int(members.size), d=len(replicates))
            )
    idle = [r for r, hit in enumerate(deleted) if hit.size == 0]
    if idle:
        raise _refuse(_JKN_IDLE.format(r=idle[0]))
    sizes = np.bincount(stratum_of)
    return np.array(
        [
            (sizes[stratum_of[np.searchsorted(labels, hit[0])]] - 1)
            / sizes[stratum_of[np.searchsorted(labels, hit[0])]]
            for hit in deleted
        ],
        dtype=float,
    )


def _constants(design: ReplicateDesign, n_replicates: int) -> tuple[float, FloatArray | None]:
    """The scale of ``design`` and its rscales, ``None`` where JKn derives them."""
    R = n_replicates
    ones = np.ones(R, dtype=float)
    if design.type == "BRR":
        return 1.0 / R, ones
    if design.type == "Fay":
        rho = float(cast(float, design.rho))
        return 1.0 / (R * (1.0 - rho) ** 2), ones
    if design.type == "JK1":
        return (R - 1) / R, ones
    if design.type == "JKn":
        rscales = None if design.rscales is None else np.asarray(design.rscales, dtype=float)
        return 1.0, rscales
    if design.type == "bootstrap":
        return design.bootstrap_average / (R - 1), ones
    return float(cast(float, design.scale)), np.asarray(design.rscales, dtype=float)


def resolve_replicates(
    columns: FloatArray,
    weights: FloatArray | None,
    design: ReplicateDesign,
    cluster: IntArray | None,
    strata: Any = None,
) -> ReplicateWeights:
    """Resolve a declaration against its rows: multipliers, constants, groups and checks.

    Parameters
    ----------
    columns : ndarray
        ``(n, R)`` the replicate columns as supplied.
    weights : ndarray or None
        ``(n,)`` the full-sample weights as supplied, or ``None``.
    design : ReplicateDesign
        The declaration.
    cluster : ndarray of int or None
        ``(n,)`` the encoded ``id=`` codes, or ``None``.
    strata : array-like or None, default=None
        ``(n,)`` the design-strata values of :attr:`ReplicateDesign.strata`, or ``None``.

    Returns
    -------
    ReplicateWeights
        The resolved design; its :attr:`~ReplicateWeights.groups` become the data's clusters.

    Raises
    ------
    CapabilityError
        Each invalid declaration of the replicate refusal table, before any learner.
    """
    x = np.asarray(columns, dtype=float)
    if x.ndim != 2 or x.shape[1] != len(design.columns):
        raise _refuse(
            f"replicates= names {len(design.columns)} columns and the data hold "
            f"{x.shape[1] if x.ndim == 2 else 1}."
        )
    n, R = x.shape
    for r, name in enumerate(design.columns):
        column = x[:, r]
        if not np.all(np.isfinite(column)) or np.any(column < 0.0):
            raise _refuse(f"Replicate column {name} holds missing, infinite or negative values.")
        if not np.any(column > 0.0):
            raise _refuse(f"Replicate column {name} is zero on every row.")
    if weights is None:
        if design.combined:
            raise _refuse(_COMBINED_WITHOUT_WEIGHTS)
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(weights, dtype=float).reshape(-1)
    positive = w > 0.0
    if design.combined:
        for r, name in enumerate(design.columns):
            leak = ~positive & (x[:, r] > 0.0)
            if np.any(leak):
                raise _refuse(
                    _ZERO_MASS_REPLICATE.format(
                        col=name, value=float(x[leak, r].max()), count=int(leak.sum())
                    )
                )
        m = np.zeros_like(x)
        m[positive] = x[positive] / w[positive][:, None]
    else:
        m = np.where(positive[:, None], x, 0.0)

    codes_strata: IntArray | None = None
    if strata is not None:
        raw = np.asarray(strata).reshape(-1)
        if raw.size != n:
            raise _refuse(f"strata= has length {raw.size}, expected {n}.")
        codes_strata = np.unique(raw, return_inverse=True)[1].astype(np.int64).reshape(-1)

    zeros = positive[:, None] & (m == 0.0)
    has_zeros = bool(np.any(zeros))
    deleting = design.type in _DELETING_TYPES or (design.type == "other" and has_zeros)
    adjusted = False
    indicator: BoolArray | None = None
    if deleting:
        indicator = zeros
    elif design.type == "Fay":
        rho = float(cast(float, design.rho))
        adjusted, up = fay_adjusted(w, x, rho, design.combined)
        if adjusted:
            if cluster is None or design.degf is None:
                worst = next(
                    r for r in range(R) if fay_adjusted(w, x[:, [r]], rho, design.combined)[0]
                )
                missing = [_FAY_ID] if cluster is None else []
                if design.degf is None:
                    missing.append(_FAY_DEGF)
                raise _refuse(
                    _FAY_PATTERN.format(
                        col=repr(design.columns[worst]),
                        rho=rho,
                        high=2.0 - rho,
                        missing=" and ".join(missing),
                    )
                )
        else:
            indicator = up

    source: GroupSource
    if cluster is not None:
        groups = np.asarray(cluster, dtype=np.int64).reshape(-1)
        if indicator is not None:
            check_groups(groups, w, indicator, deleting)
        source = "id"
    elif indicator is not None:
        groups, unplaced = derive_groups(w, indicator)
        if unplaced:
            raise _refuse(_NEVER_ZEROED.format(count=unplaced))
        source = "zero_pattern" if deleting else "fay_pattern"
    else:
        raise _refuse(_OTHER_WITHOUT_ZEROS)

    _group_strata(groups, codes_strata, positive)
    if deleting and indicator is not None:
        check_type_pattern(design, groups, indicator, positive)
    scale, rscales = _constants(design, R)
    if rscales is None:
        assert codes_strata is not None  # a JKn design without strata= declares its rscales
        rscales = jkn_rscales(m, groups, codes_strata, w)
    return ReplicateWeights(
        multipliers=np.asarray(m, dtype=float),
        scale=float(scale),
        rscales=np.asarray(rscales, dtype=float),
        mse=design.resolved_mse,
        type=design.type,
        rho=None if design.rho is None else float(design.rho),
        columns=design.columns,
        degf=None if design.degf is None else int(design.degf),
        groups=groups,
        group_source=source,
        strata=codes_strata,
        fay_adjusted=adjusted,
        indicator=indicator,
        positive=positive,
    )


def _rank(matrix: FloatArray) -> int:
    """The rank of ``matrix``, counting singular values above ``1e-5`` of the largest."""
    values = np.asarray(matrix, dtype=float)
    if values.size == 0:
        return 0
    singular = np.linalg.svd(values, compute_uv=False)
    if singular.size == 0 or singular[0] <= 0.0:
        return 0
    return int(np.count_nonzero(singular > _RANK_TOL * singular[0]))


def replicate_df(rw: ReplicateWeights, rows: BoolArray | None = None) -> int:
    r"""The structural design df over the groups holding ``rows``.

    =========================  =================================================
    type                       df
    =========================  =================================================
    BRR                        rank of the group-by-replicate zero indicator, minus 1
    Fay, unadjusted            rank of the up-weighting indicator, minus 1
    JK1                        groups minus 1
    JKn, bootstrap             groups minus design strata
    ``"other"``, adjusted Fay  ``degf=``
    =========================  =================================================

    A declared ``degf=`` caps it, and so does the number of positive-weight groups holding
    ``rows``, minus 1, which bounds any replicate rank over those rows. ``"other"`` reads its
    ``degf=`` alone, and so do JKn and bootstrap without ``strata=``. Rank uses ``tol=1e-5``,
    as ``survey``'s ``degf`` does.

    Parameters
    ----------
    rw : ReplicateWeights
        The resolved design.
    rows : ndarray of bool or None, default=None
        ``(n,)`` the rows an estimate reads, or ``None`` for every row.

    Returns
    -------
    int
        The df, at least 0.

    Examples
    --------
    A JK1 design of 5 PSUs has 4 degrees of freedom:

    >>> import numpy as np
    >>> from cleverly.data.replicates import ReplicateDesign, resolve_replicates, replicate_df
    >>> groups = np.repeat(np.arange(5), 2)
    >>> columns = np.column_stack([(groups != g) * 1.25 for g in range(5)])
    >>> rw = resolve_replicates(
    ...     columns, np.ones(10), ReplicateDesign(columns=tuple("abcde"), type="JK1"), None
    ... )
    >>> replicate_df(rw)
    4
    """
    held = np.ones(rw.groups.size, dtype=bool) if rows is None else np.asarray(rows, dtype=bool)
    live = held & rw.positive
    labels = np.unique(rw.groups[live])
    count = int(labels.size)
    if count == 0:
        return 0
    structural: int
    if rw.type in ("BRR", "Fay") and rw.indicator is not None:
        first = np.array([np.flatnonzero(live & (rw.groups == g))[0] for g in labels])
        structural = _rank(rw.indicator[first].astype(float)) - 1
    elif rw.type == "JK1":
        structural = count - 1
    elif rw.type in _STRATA_DF_TYPES and rw.strata is not None:
        structural = count - int(np.unique(rw.strata[live]).size)
    else:
        structural = int(cast(int, rw.degf))
    caps = [structural, count - 1]
    if rw.degf is not None:
        caps.append(int(rw.degf))
    return max(int(min(caps)), 0)


def replicate_columns(frame_columns: Mapping[str, Any], design: ReplicateDesign) -> FloatArray:
    """The ``(n, R)`` array of the declared replicate columns, read from a mapping of columns.

    Parameters
    ----------
    frame_columns : mapping of str to array-like
        Columns by name.
    design : ReplicateDesign
        The declaration naming them.

    Returns
    -------
    ndarray
        ``(n, R)`` floats, in the order of :attr:`ReplicateDesign.columns`.
    """
    missing = [name for name in design.columns if name not in frame_columns]
    if missing:
        raise _refuse(f"replicate columns not found: {missing}.")
    return np.column_stack(
        [np.asarray(frame_columns[name], dtype=float).reshape(-1) for name in design.columns]
    )
