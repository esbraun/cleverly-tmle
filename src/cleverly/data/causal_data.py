"""The :class:`CausalData` container.

A single validated, numpy-backed view of a causal dataset that every estimator
consumes.  Users hand in a pandas or polars dataframe or a pyarrow Table (or raw arrays); the
container records which backend it came from so results can be returned in the
same one.

The roles mirror the arguments of R's ``tmle()``:

===================  ==========  ==========================================
role                 R name      meaning
===================  ==========  ==========================================
``outcome``          ``Y``       outcome, possibly missing where ``delta=0``
``treatment``        ``A``       treatment: arms, or a dose on a continuum
``covariates``       ``W``       baseline confounders
``delta``            ``Delta``   1 when the outcome is observed
``treatment_delta``  ``DeltaA``  1 when the treatment is recorded
``weights``          ``obsWeights``  observation weights
``cluster``          ``id``      independent unit for variance estimation
``replicates``       --          replicate weight columns of a survey design
``intermediate``     ``Z``       binary intermediate, for controlled direct effects
===================  ==========  ==========================================

``treatment_kind`` decides how the treatment column is read, and it is *declared* rather
than inferred.  ``"discrete"`` codes it into arms; ``"continuous"`` keeps its own values,
leaves :attr:`~CausalData.treatment_levels` empty, and hands the mechanism over to a
conditional density.  Guessing from the number of distinct values would silently redefine
the estimand the day a new batch of data added one more dose.

Supplying ``weights`` changes the parameter being estimated, not just its weighting:
the estimand becomes the causal parameter in the weight-tilted population.
:mod:`cleverly.data.weighting` states that parameter, the influence function that goes
with it, and the reading of "weight" -- frequency counts -- that this container refuses
rather than approximates.

Replicate weight columns (``replicates=``, a :class:`~cleverly.data.replicates.ReplicateDesign`)
leave the estimand alone and replace the variance of every estimate.  They resolve to
:attr:`~CausalData.replicates`, and their PSU groups become :attr:`~CausalData.cluster`, so every
clustered fold rule and refusal applies to them (:mod:`cleverly.data.replicates`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Literal, NoReturn

import narwhals as nw
import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from .._warnings import FitWarning, records_data
from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from ..utils.frames import (
    as_frame,
    backend_of,
    column_array,
    frame_from_dict,
    freeze_arrays,
    has_nulls,
    is_dataframe,
    matrix_from_columns,
)
from .known_mechanism import CONTINUOUS_REFUSAL as KNOWN_CONTINUOUS_REFUSAL
from .known_mechanism import (
    KnownMechanism,
    MechanismLaw,
    check_mechanism_law,
    divides_by_declaration,
    known_mechanism,
    probability_columns,
    refuse_ambiguous_weighted_declaration,
)
from .replicates import ReplicateDesign, ReplicateWeights, replicate_columns, resolve_replicates
from .treatment_covariates import check_treatment_covariates, known_and_restricted
from .validate import (
    MIN_OBSERVATIONS,
    MISSING_TREATMENT_DECLARATION,
    RANDOMIZED_INTERCEPT,
    arm_indicators,
    atom_block,
    check_covariates,
    check_delta,
    check_outcome,
    check_weights,
    encode_binary,
    encode_clusters,
    encode_continuous_treatment,
    encode_treatment,
    encode_vector_treatment,
    infer_family,
    missing_values,
    resolve_family,
)
from .weighting import (
    WeightReport,
    WeightSpec,
    _prepare_weights,
    describe_weights,
    effective_sample_size,
    refuse_if_degenerate,
)

__all__ = [
    "CategoricalEncoding",
    "CausalData",
    "StoredTreatmentKind",
    "TreatmentKind",
    "arm_share",
]

#: How the treatment column is to be read.  ``"discrete"`` codes it into arms; there is
#: no third reading, and the two are not points on a scale -- they select different
#: mechanisms (a distribution over arms versus a conditional density) and therefore
#: different estimands.
TreatmentKind = Literal["discrete", "continuous"]

#: What :attr:`CausalData.treatment_kind` holds.  ``"vector"`` is a treatment of several
#: columns with at least one continuous component.  It is never declared with
#: ``treatment_kind=``: a list ``treatment`` with ``continuous_treatment=`` declares it.
StoredTreatmentKind = Literal["discrete", "continuous", "vector"]


class _VectorLevels(tuple[object, ...]):
    """The :attr:`CausalData.treatment_levels` of a vector treatment with a dose component.

    Such a treatment has no arms.  Every read of its levels, by length, iteration, index or
    membership, raises :class:`~cleverly.exceptions.CapabilityError`, so a reader that does
    not first ask for ``treatment_kind == "vector"`` refuses instead of reading zero arms.
    """

    __slots__ = ()

    def __new__(cls) -> _VectorLevels:
        return super().__new__(cls, ())

    def _refuse(self) -> CapabilityError:
        return CapabilityError.from_refusal(_vector_refusal("this treatment", "its arm levels"))

    def __len__(self) -> int:
        raise self._refuse()

    def __iter__(self) -> Any:
        raise self._refuse()

    def __getitem__(self, index: Any) -> Any:
        raise self._refuse()

    def __contains__(self, value: object) -> bool:
        raise self._refuse()

    def __bool__(self) -> bool:
        raise self._refuse()

    def __repr__(self) -> str:
        return "<no arm levels: a vector treatment with a continuous component>"

    def __reduce__(self) -> tuple[Any, ...]:
        return (_VectorLevels, ())

    def __eq__(self, other: object) -> bool:
        return isinstance(other, _VectorLevels)

    def __hash__(self) -> int:
        return hash(_VectorLevels)


def _vector_refusal(treatment: str, reader: str) -> Refusal:
    """The refusal of a one-column reader at a vector treatment with a dose component."""
    return Refusal(
        RefusalReason.INVALID_DECLARATION,
        f"{treatment} is a vector treatment with a continuous component, and {reader} reads "
        "a treatment of one column. Such a treatment has no arms.",
        alternative="TMLE(policies=[JointPolicy(...)]) fits its policy means and contrasts.",
    )


#: The refusal of a second declaration of the treatment mechanism.
DECLARED_TWICE = (
    "treatment_probabilities is declared twice: on the data and at fit. Declare it once."
)
_LAW_WITHOUT_DECLARATION = (
    "mechanism_law= says how treatment_probabilities= is read beside weights, and this call "
    "declares no treatment_probabilities. Drop mechanism_law=, or declare the probabilities."
)
_COLUMN_FORM_NEEDS_A_FRAME = (
    "treatment_probabilities names columns, and this call has no frame to read them from. "
    "Pass the arrays, or declare the columns in CausalData.from_frame or in the fit on the "
    "frame."
)


def arm_share(
    treatment: FloatArray,
    weights: FloatArray,
    arm: float,
    mask: Any = None,
) -> float:
    """Weighted ``P(A = arm)`` on the rows ``mask`` keeps.

    One rule, stated once.  The same weighted share was open-coded at the summary
    header, at the cross-fitted and the stratified clever covariates, and at the
    simulated-confounding population fraction.  Written out four times it is four
    chances for a fold, a stratum and a report to disagree about what an arm's share
    of a population is.

    :attr:`CausalData.arm_fractions` deliberately does **not** route its two-arm case
    through this function.  There it takes the complement of
    :attr:`CausalData.treated_fraction`, because ``1 - E_w[A]`` and ``E_w[1 - A]``
    need not agree in the last bit, and a binary fit's ATC arithmetic is pinned to the
    complement.

    Parameters
    ----------
    treatment : ndarray
        Arm codes, as :attr:`CausalData.treatment` holds them.
    weights : ndarray
        Row masses over the same rows as ``treatment``.
    arm : float
        The arm code whose share is wanted.
    mask : ndarray or None
        Boolean mask or index array selecting the population.  ``None`` takes every row.

    Returns
    -------
    float
        The weighted fraction of the selected rows in ``arm``.
    """
    if mask is not None:
        treatment = treatment[mask]
        weights = weights[mask]
    return float(np.average(treatment == arm, weights=weights))


@dataclass(frozen=True)
class CategoricalEncoding:
    """Record of how one non-numeric covariate was expanded into indicators.

    Stored so a fit is reproducible and so the same expansion can be replayed on
    new data (for example inside a refutation test that perturbs one column).
    """

    column: str
    levels: tuple[Any, ...]
    dropped_level: Any
    generated: tuple[str, ...]


#: Bytes of covariate rows :meth:`RowDesign.rows` copies at a time.
_GATHER_BYTES = 8 << 20


class RowDesign:
    """A counterfactual or observed design matrix, built for the rows asked, not held whole.

    :meth:`CausalData.counterfactual_rows` and :meth:`CausalData.observed_rows` make one.  It
    holds the treatment block (a vector treatment's component block), a reference to the
    covariates and the intermediate level, so a cross-fitted prediction builds one fold's rows
    at a time instead of every key keeping an ``(n, width)`` copy of the covariates for the
    whole fit.  Every block is row-wise, so
    :meth:`rows` returns, byte for byte, ``CausalData.counterfactual_design(...)[index]``
    (``CausalData.treatment_design(...)[index]`` for an observed design).

    Parameters
    ----------
    treatment : ndarray
        ``(n, k)`` treatment block, already encoded and validated.
    covariates : ndarray
        ``(n, p)`` covariates, shared with the data and never written.
    level : float, ndarray or None
        The intermediate variable's last column: one level for every row, the ``(n,)``
        observed values (the observed design of :meth:`CausalData.observed_rows`), or
        ``None`` for no such column.
    """

    __slots__ = ("covariates", "level", "treatment")

    def __init__(
        self, treatment: FloatArray, covariates: FloatArray, level: float | FloatArray | None
    ):
        self.treatment = treatment
        self.covariates = covariates
        self.level = level

    def __reduce__(self) -> tuple[Any, ...]:
        # A broadcast block pickles as its one row: pickling the view would write all n rows,
        # which is what a worker process would otherwise be sent for every key.
        if self.treatment.ndim == 2 and self.treatment.strides[0] == 0:
            return (
                _broadcast_row_design,
                (
                    np.array(self.treatment[:1]),
                    self.treatment.shape[0],
                    self.covariates,
                    self.level,
                ),
            )
        return (RowDesign, (self.treatment, self.covariates, self.level))

    @property
    def shape(self) -> tuple[int, int]:
        """``(n, width)`` of the design this stands for."""
        extra = 0 if self.level is None else 1
        return (
            int(self.covariates.shape[0]),
            int(self.treatment.shape[1] + self.covariates.shape[1] + extra),
        )

    def rows(self, index: IntArray | None = None) -> FloatArray:
        """The design at ``index``, or the whole design for ``None``.

        Parameters
        ----------
        index : ndarray or None
            Row positions.

        Returns
        -------
        ndarray
            ``(len(index), width)`` float matrix, a new array in the memory order of
            ``counterfactual_design(...)[index]`` (C order for an index; for ``None`` the
            order of the full design, which follows the covariates').
        """
        if index is not None:
            positions = np.asarray(index)
            if positions.dtype == bool:
                if positions.shape != (self.shape[0],):
                    raise IndexError(
                        f"a boolean row index needs {self.shape[0]} entries, got {positions.shape}"
                    )
                positions = np.flatnonzero(positions)
            return self._gather(positions)
        # A broadcast block (one value for everybody) is materialized first, so the
        # stacked design takes the memory order the full block would have given it.
        treatment = self.treatment
        if treatment.strides[0] == 0:
            treatment = np.array(treatment, order="C")
        blocks = [treatment, self.covariates]
        if isinstance(self.level, np.ndarray):
            column = self.level if index is None else self.level[index]
            blocks.append(column.reshape(-1, 1))
        elif self.level is not None:
            blocks.append(np.full((blocks[0].shape[0], 1), float(self.level)))
        return np.hstack(blocks)

    def block(self, start: int, stop: int) -> FloatArray:
        """The design's rows ``start`` to ``stop``, in the memory order of :meth:`rows` for
        ``None``.

        A contiguous range is built from views of each block, about as fast per row as the
        whole design, where a gathered index (:meth:`rows`) reorders the covariates into C
        order. A plug-in rule's fold workers predict at every row this way, one chunk at a
        time (X161-F1).

        Parameters
        ----------
        start, stop : int
            The first row and one past the last.

        Returns
        -------
        ndarray
            ``(stop - start, width)`` float matrix, equal to ``rows(None)[start:stop]``.
        """
        treatment = self.treatment[start:stop]
        if treatment.strides[0] == 0:
            # As in ``rows(None)``: a broadcast block is materialized first, so the stacked
            # block takes the memory order the whole design has.
            treatment = np.array(treatment, order="C")
        blocks = [treatment, self.covariates[start:stop]]
        if isinstance(self.level, np.ndarray):
            blocks.append(self.level[start:stop].reshape(-1, 1))
        elif self.level is not None:
            blocks.append(np.full((stop - start, 1), float(self.level)))
        return np.hstack(blocks)

    @property
    def dtype(self) -> np.dtype[Any]:
        """The dtype of :meth:`rows`: that of ``np.hstack`` of the blocks."""
        level = self.level
        parts: list[np.ndarray] = [self.treatment[:0], self.covariates[:0]]
        if isinstance(level, np.ndarray):
            parts.append(level[:0].reshape(-1, 1))
        elif level is not None:
            parts.append(np.full((0, 1), float(level)))
        return np.hstack(parts).dtype

    def fill_rows(self, out: FloatArray, base: FloatArray, index: IntArray | slice) -> None:
        """Write the design's rows ``index`` into ``out``, their covariates read from ``base``.

        ``base`` holds ``covariates[index]``, gathered once by a caller that writes many
        designs over the same covariates (the quadrature nodes of a cross-fitted fold), so
        the gather is not repeated per design.  ``out`` is ``(len(index), width)`` and
        receives the bytes of :meth:`rows` at ``index`` (``index`` a slice: of
        ``rows(None)``).

        Parameters
        ----------
        out : ndarray
            The rows to write, C-ordered, of :attr:`dtype`.
        base : ndarray
            ``covariates[index]``.
        index : ndarray or slice
            The rows, as positions or as a contiguous range.
        """
        p = self.covariates.shape[1]
        k = self.fill_edges(out, index)
        out[:, k : k + p] = base

    def fill_edges(self, out: FloatArray, index: IntArray | slice) -> int:
        """Write the treatment block and the level column of rows ``index``; return ``k``.

        Every column of :meth:`rows` but the covariates: what differs between two designs over
        the same covariates, so a caller that already holds a block's covariates in ``out``
        writes only these (:func:`cleverly.estimators._nuisance._stacked_predictions`).
        """
        level = self.level
        k = self.treatment.shape[1]
        p = self.covariates.shape[1]
        treatment = self.treatment
        # One row for everybody (a counterfactual dose): write the row, not a gather of it.
        out[:, :k] = treatment[:1] if treatment.strides[0] == 0 else treatment[index]
        if isinstance(level, np.ndarray):
            out[:, k + p] = level[index]
        elif level is not None:
            out[:, k + p] = float(level)
        return k

    def _gather(self, index: IntArray) -> FloatArray:
        """``rows(index)``, written block by block into one C-ordered array.

        ``np.hstack`` of the gathered blocks would hold the gathered covariates and the
        stacked result at once, about twice the rows' bytes; a fold's training rows are most
        of the sample, so that transient is a design's worth per concurrent fit.  Copying
        the covariates in row chunks bounds it.  The bytes are those of
        ``np.hstack([treatment[index], covariates[index], level])``: the same values, its
        dtype and its C order.
        """
        k = self.treatment.shape[1]
        p = self.covariates.shape[1]
        out = np.empty((index.shape[0], self.shape[1]), dtype=self.dtype)
        self.fill_edges(out, index)
        step = max(1, _GATHER_BYTES // max(1, p * self.covariates.itemsize))
        for start in range(0, index.shape[0], step):
            chunk = index[start : start + step]
            out[start : start + chunk.shape[0], k : k + p] = self.covariates[chunk]
        return out


def _broadcast_row_design(
    row: FloatArray, n: int, covariates: FloatArray, level: float | FloatArray | None
) -> RowDesign:
    """Rebuild a pickled :class:`RowDesign` whose treatment block is one row for everybody."""
    return RowDesign(np.broadcast_to(row, (n, row.shape[1])), covariates, level)


@dataclass(frozen=True)
class CausalData:
    """Validated inputs for a point-treatment causal estimator.

    Build one with :meth:`from_frame` (pandas/polars) or :meth:`from_arrays`
    (numpy).  All attributes are plain numpy arrays, copied from the input and read-only;
    ``weights`` is normalised to mean one so weighted and unweighted variances are on the
    same scale, with :attr:`weight_spec` recording how those weights are to be read.
    """

    outcome: FloatArray
    treatment: FloatArray
    covariates: FloatArray
    covariate_names: tuple[str, ...]
    weights: FloatArray
    observed: BoolArray
    family: str
    outcome_name: str = "Y"
    treatment_name: str = "A"
    treatment_levels: tuple[Any, ...] = (0, 1)
    #: Whether :attr:`treatment` holds arm codes or the treatment's own numeric values.
    #: ``"continuous"`` means there are no arms at all: :attr:`treatment_levels` is empty,
    #: :attr:`n_arms` is zero, and the mechanism is a conditional *density* rather than a
    #: distribution over a finite set.  Defaulted so every existing construction, and
    #: every ``dataclasses.replace`` of one, stays on the arm-coded path unchanged.
    treatment_kind: StoredTreatmentKind = "discrete"
    delta_name: str | None = None
    cluster: IntArray | None = None
    cluster_name: str | None = None
    intermediate: FloatArray | None = None
    intermediate_name: str | None = None
    #: The intermediate column's two values in the order of their codes: :attr:`intermediate`
    #: holds 0.0 where the column takes ``intermediate_levels[0]`` and 1.0 where it takes
    #: ``intermediate_levels[1]``. A 0/1 column keeps ``(0, 1)``; any other two-level column
    #: is coded by its sorted values. :meth:`intermediate_code` maps a held level onto its code.
    intermediate_levels: tuple[Any, Any] = (0, 1)
    weights_name: str | None = None
    weight_spec: WeightSpec = field(default_factory=WeightSpec)
    dropped_covariates: tuple[str, ...] = ()
    #: Each covariate dropped as an exact duplicate, paired with the retained column it
    #: copies, in drop order.  A name-based selection of covariates (``treatment_covariates``,
    #: stratum columns) reads the twin in the duplicate's place, since the twin carries the
    #: same information.  A column dropped as constant has no pair.
    duplicate_covariates: tuple[tuple[str, str], ...] = ()
    #: Each dropped generated indicator, paired with the categorical covariate it encodes.
    #: :attr:`encodings` keeps only the encodings with a retained indicator, so this is what
    #: reads a dropped indicator back to the caller's column name.
    dropped_indicator_sources: tuple[tuple[str, str], ...] = ()
    #: Covariates that :meth:`with_extra_covariate` appended to this data, in order. A
    #: refit reads them to tell an added column from a column the fit already had, which
    #: a configuration that names covariates needs, such as a ``"discrete"``
    #: :class:`~cleverly.CTMLE` candidate list.
    added_covariates: tuple[str, ...] = ()
    encodings: tuple[CategoricalEncoding, ...] = ()
    #: Optional finite baseline partition used for conditional target parameters.  Codes
    #: are ``0..S-1`` in order of first appearance in the rows, not sorted by value, and
    #: :attr:`strata_levels` maps each code to the caller's label.
    #: The raw columns remain in the adjustment set; this is target metadata, not a
    #: replacement for confounding control.
    strata: IntArray | None = None
    strata_names: tuple[str, ...] = ()
    strata_levels: tuple[tuple[Any, ...], ...] = ()
    #: Which rows have a recorded treatment, or ``None`` when every row has one.  Set only
    #: by a ``treatment_delta=`` declaration.  :attr:`treatment` holds ``NaN`` on every
    #: other row, whatever value the column held there.
    treatment_observed: BoolArray | None = None
    #: Name of the declared treatment observation indicator, or ``None``.
    treatment_delta_name: str | None = None
    #: Set on the composite-indicator view only, which
    #: :func:`~cleverly.estimators.composite.composite_view` builds for targeting and for
    #: the readers of a fitted result.  A nuisance fit refuses a view, because its
    #: treatment and observation arrays describe the composite and not the recorded data.
    composite_view: bool = field(default=False, repr=False)
    #: The treatment mechanism the design declares known, or ``None`` when it is estimated.
    #: A data field and not an estimator setting, so that every reader that subsets rows
    #: carries the matching rows and every reader that rewrites the treatment drops it.  See
    #: :mod:`cleverly.data.known_mechanism`.
    known_treatment: KnownMechanism | None = None
    #: The covariates the treatment mechanism reads, as names in :attr:`covariate_names`, or
    #: ``None`` when it reads all of them.  A subset of the adjustment set that the design
    #: declares (``PointTreatment(treatment_adjustment=)``).  The outcome regression and
    #: every other nuisance keep the full set, so :attr:`covariates` is unchanged and only
    #: :attr:`mechanism_covariates` reads this.  An empty tuple declares a mechanism with no
    #: covariates.  It is a data field so that every reader that subsets rows carries it.
    #: See :mod:`cleverly.data.treatment_covariates`.
    treatment_covariate_names: tuple[str, ...] | None = None
    #: Name of the dataframe backend the data arrived in, or ``None`` for numpy input.
    #: A *name* and not the frame it came from: this used to hold the whole input
    #: frame, which pinned it in memory for the life of every result derived from the
    #: fit even though the only thing ever read off it was its namespace -- and which
    #: :func:`cleverly.load` had no way to restore, so a saved polars fit came back
    #: emitting pandas.
    backend: str | None = None
    #: The columns of a vector treatment, in declared order, or ``()`` for a treatment of
    #: one column.  :attr:`treatment_name` joins them with ``+``.  An all-categorical vector
    #: is one categorical treatment over the observed tuples of its components, so
    #: :attr:`treatment` holds the joint level code and :attr:`treatment_levels` the tuples.
    component_names: tuple[str, ...] = ()
    #: Each component's labels in code order, or ``()`` for a continuous component.
    component_levels: tuple[tuple[Any, ...], ...] = ()
    #: ``(n, d)`` component values of a vector treatment with a continuous component: a
    #: categorical component's level code and a continuous component's dose.  ``None`` on
    #: every other treatment.  :attr:`treatment` is then ``NaN`` on every row.
    treatment_components: FloatArray | None = None
    #: The declared conditional support of a continuous dose, a
    #: :class:`~cleverly.interventions.Support`, or ``None``.  A policy fit refuses, before
    #: any learner, an observed dose outside it and a policy that assigns a dose outside it.
    treatment_support: Any = None
    #: The declared atoms of a continuous dose: the doses with a recorded point mass.  The
    #: policy ratio is then taken against Lebesgue plus counting measure on these doses.  A
    #: vector treatment holds ``(component, atoms)`` pairs in column order; read them with
    #: :attr:`component_atoms`.
    dose_atoms: tuple[Any, ...] = ()
    #: The package warnings raised while this data was built and checked (a dropped
    #: constant covariate, say), which every fit on it adds to its own record.
    validation_warnings: tuple[FitWarning, ...] = field(default=(), compare=False, repr=False)
    #: ``True`` on the rows of a trial and ``False`` on the external rows pooled with it, or
    #: ``None`` for data with no trial membership.  Only
    #: :class:`~cleverly.TrialWithExternalData` sets it, and only the adaptive TMLE of that
    #: design reads it; a point-treatment design refuses data that carry it.
    source: BoolArray | None = None
    #: The column that marks trial membership, or ``None``.
    source_name: str | None = None
    #: The resolved replicate-weight design, or ``None``.  Its groups are :attr:`cluster`, and
    #: :mod:`cleverly.inference.replicate` replaces every estimate's variance with it.
    replicates: ReplicateWeights | None = None
    #: The two-phase sampling record of a cohort whose phase-2 columns were measured on a
    #: subsample, or ``None``: a :class:`~cleverly.estimators.two_phase.TwoPhaseRecord`.
    #: The point TMLE fits such data with the augmented two-phase TMLE
    #: (:func:`~cleverly.estimators.two_phase.fit_two_phase`), and every reader that subsets
    #: rows carries the matching rows.
    two_phase: Any = None
    #: The case-control design record, or ``None``: a
    #: :class:`~cleverly.estimators.two_phase.CaseControlRecord`.  The weights are the
    #: design's, and the point TMLE fits such data with
    #: :func:`~cleverly.estimators.two_phase.fit_case_control`.
    case_control: Any = None

    # ------------------------------------------------------------------ build

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @classmethod
    @records_data
    def from_frame(
        cls,
        data: Any,
        *,
        outcome: str,
        treatment: str | Sequence[str],
        covariates: Sequence[str] | None = None,
        delta: str | None = None,
        weights: str | None = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        id: str | None = None,
        intermediate: str | None = None,
        strata: Sequence[str] | None = None,
        family: str = "auto",
        treatment_kind: TreatmentKind | None = None,
        treatment_delta: str | None = None,
        treatment_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        treatment_covariates: Sequence[str] | None = None,
        continuous_treatment: Sequence[str] = (),
        source: str | None = None,
        trial: Any = 1,
        replicates: ReplicateDesign | None = None,
    ) -> CausalData:
        """Build from a pandas or polars dataframe or a pyarrow Table by column name.

        ``covariates=None`` uses every column that has not been claimed by
        another role.  Non-numeric covariate columns are one-hot encoded with the
        first (sorted) level dropped, which keeps the design matrix full rank for
        linear learners; the encoding is recorded on :attr:`encodings`.  Indicators are
        named ``<column>__<level>``; a boolean column stays one column; a column of one
        value is dropped with a :class:`~cleverly.exceptions.DataWarning`, as a constant
        numeric column is; more than 50 levels are refused.  Column names are strings.

        Parameters
        ----------
        data : Any
            A pandas (numpy- or Arrow-backed) or polars dataframe, or a pyarrow Table.
        outcome : str
            The outcome column.
        treatment : str or Sequence[str]
            The treatment column, or a list of columns for a vector treatment.  A vector
            of categorical columns is one categorical treatment over the observed tuples of
            its columns: its levels are the tuples, at most
            :data:`~cleverly.data.validate.MAX_TREATMENT_LEVELS` of them, and every
            categorical estimand reads them.  A vector with a column named in
            ``continuous_treatment`` is fitted by ``TMLE(policies=[JointPolicy(...)])``
            only, on either ``ratio`` route.
        covariates : Sequence[str] or None
            The covariate columns.  ``None`` uses every column not claimed by another role.
        delta : str or None
            The 0/1 column that is 1 where the outcome is observed, which declares an
            outcome missing at random.
        weights : str or None
            The weight column.  Weights whose Kish effective sample size is below three are
            refused (:func:`~cleverly.data.weighting.refuse_if_degenerate`).
        weights_type : str
            How to read ``weights``.  ``"probability"`` (also ``"sampling"``,
            ``"survey"``, ``"design"``) is the supported reading: the weights encode a
            tilt of the population, and the sample size is still the number of rows.
            ``"frequency"`` -- counts of identical units -- is a different experiment and
            is refused with instructions rather than silently mis-analysed.
        weights_estimated : bool
            Declare that the weights came out of a fitted model.  Changes no number; it
            makes the reports state that the intervals condition on the estimated
            weights.  See :mod:`cleverly.data.weighting`.
        id : str or None
            The cluster identifier column.  Rows that share an identifier are one
            independent unit.
        intermediate : str or None
            The intermediate column of a controlled direct effect.
        strata : Sequence[str] or None
            The columns of a finite baseline partition for conditional target
            parameters.  The columns stay in the adjustment set.
        family : str
            The outcome family: ``"auto"``, ``"gaussian"`` or ``"binomial"``.
            ``"auto"`` infers it from the observed outcome values.
        treatment_kind : TreatmentKind or None
            ``"continuous"`` reads the treatment as a quantity on a continuum rather than
            as a set of arms.  It is a declaration rather than something inferred: a dose
            recorded at fifteen distinct values could reasonably be either, and guessing
            from the number of levels would silently change the estimand when a new batch
            of data happened to add a sixteenth.  ``None`` is ``"discrete"``.  A vector
            ``treatment`` refuses it and reads ``continuous_treatment`` instead.
        treatment_delta : str or None
            The 0/1 column that is 1 where the treatment is recorded.  It declares a
            treatment missing at random, as ``delta=`` declares an outcome missing at
            random.  The treatment column may then be missing on the rows where this is 0,
            and a value it holds there is ignored.  A missing treatment is never inferred
            from a missing value, so an accidental gap cannot start a missing-data
            analysis.
        treatment_probabilities : Any
            The known treatment mechanism of the design, ``P(A = a | W)``, which every fit
            then divides by in place of an estimate.  The preferred form maps each treatment
            level to the column that holds its probability, ``{"active": "p_active",
            "placebo": "p_placebo"}``.  Those columns are read here and are not covariates,
            so ``covariates=None`` does not adjust for them.  A mapping level to ``(n,)``
            array, an ``(n, K)`` array in the sorted level order, and an ``(n,)`` array of
            ``P(A = levels[1] | W)`` at two arms are also read.  Beside non-constant
            ``weights=`` it needs ``mechanism_law``.  See :mod:`cleverly.data.known_mechanism`.
        mechanism_law : {"target", "sample"} or None
            How ``treatment_probabilities`` is read beside non-constant ``weights=``, where it
            is required.  A weighted fit estimates the effect in the weight-tilted population.
            ``"target"`` says the declared probabilities hold in that population
            (randomization before sampling, as in a case-cohort subsample of a trial, or
            weights that read the covariates only), and the fit divides by them.
            ``"sample"`` says they hold in the rows as drawn while the weights may read the
            treatment; the fit then estimates the tilted mechanism from the declaration and a
            weighted classification by ``treatment_learner``, and counts it as estimated.
            Without weights, or with constant ones, the readings coincide and the value is
            recorded only.  It needs ``treatment_probabilities``.
        treatment_covariates : Sequence[str] or None
            The adjustment columns that the treatment mechanism reads, a subset of
            ``covariates``.  ``None`` reads all of them.  The outcome regression and every
            other nuisance keep the full set.  The declaration is a statistical-model
            restriction on the observed law and does not change the estimand; see
            :mod:`cleverly.data.treatment_covariates`.  A categorical column names its
            indicators together.  An empty sequence declares a mechanism with no covariates.
            It cannot be combined with ``treatment_probabilities``.
        continuous_treatment : Sequence[str]
            The columns of a vector ``treatment`` that hold a continuous dose.  A treatment
            of one column declares a dose with ``treatment_kind="continuous"`` instead.
        source : str or None
            The column that marks trial membership, for a trial pooled with external data.
            It is a role, so ``covariates=None`` does not adjust for it.
        trial : Any
            The value of ``source`` on trial rows.  Every other value marks an external row.
        replicates : ReplicateDesign or None
            The replicate weight columns of a survey design and their constants.  They are
            roles, so ``covariates=None`` does not adjust for them, and they replace the
            variance of every estimate (:mod:`cleverly.data.replicates`).

        Returns
        -------
        CausalData
            The validated inputs.
        """
        if not is_dataframe(data):
            _refuse_frame(data)
        frame = as_frame(data)
        columns = list(frame.columns)
        # Validation and construction both read the names. Replay one-pass roles here,
        # so a fit does not depend on the cost preview consuming them first.
        if isinstance(treatment, Iterator):
            treatment = list(treatment)
        if isinstance(continuous_treatment, Iterator):
            continuous_treatment = list(continuous_treatment)
        if isinstance(treatment_covariates, Iterator):
            treatment_covariates = list(treatment_covariates)
        strata_names = tuple(_label_list(strata))
        covariate_names = _label_list(covariates)
        _require_string_labels(
            [
                outcome,
                *_label_list(treatment),
                delta,
                weights,
                id,
                intermediate,
                treatment_delta,
                source,
                *strata_names,
                *covariate_names,
                *_label_list(treatment_covariates),
                *_label_list(continuous_treatment),
            ],
            "the column names",
        )

        components = _vector_components(treatment, continuous_treatment, treatment_kind)
        treatment_name = "+".join(components) if components else str(treatment)
        roles = {"outcome": outcome}
        if components:
            roles.update({f"treatment component {name!r}": name for name in components})
        else:
            roles["treatment"] = treatment_name
        for role, name in (
            ("delta", delta),
            ("weights", weights),
            ("id", id),
            ("intermediate", intermediate),
            ("treatment_delta", treatment_delta),
            ("source", source),
        ):
            if name is not None:
                roles[role] = name
        if replicates is not None:
            roles.update({f"replicate column {name!r}": name for name in replicates.columns})
            if replicates.strata is not None:
                roles["replicate strata"] = replicates.strata
        absent_strata = [name for name in strata_names if name not in columns]
        if absent_strata:
            raise DataError(f"strata columns not found: {absent_strata}; available: {columns}")
        if len(set(strata_names)) != len(strata_names):
            raise DataError(f"strata= contains duplicate columns: {list(strata_names)}")
        missing = {role: name for role, name in roles.items() if name not in columns}
        if missing:
            raise DataError(f"columns not found in the frame: {missing}; available: {columns}")

        probability_names = probability_columns(treatment_probabilities)
        absent_probabilities = [
            name for _, name in (probability_names or ()) if name not in columns
        ]
        if absent_probabilities:
            raise DataError(
                f"treatment_probabilities columns not found: {absent_probabilities}; "
                f"available: {columns}"
            )
        claimed = set(roles.values()) | {name for _, name in (probability_names or ())}
        if covariates is None:
            covariate_names = [name for name in columns if name not in claimed]
            _require_string_labels(covariate_names, "the unclaimed columns read as covariates")
            if not covariate_names:
                raise DataError(
                    "no covariate columns left after assigning roles; pass covariates=[...]"
                )
        else:
            overlap = claimed.intersection(covariate_names)
            if overlap:
                raise DataError(
                    f"columns {sorted(overlap)} are used both as a role and a covariate"
                )
            absent = [name for name in covariate_names if name not in columns]
            if absent:
                raise DataError(f"covariate columns not found: {absent}; available: {columns}")

        outside = [name for name in strata_names if name not in covariate_names]
        if outside:
            raise DataError(
                f"baseline strata must also be adjustment covariates; add {outside} to the "
                "adjustment set (adjustment= on PointTreatment, covariates= on "
                "CausalData.from_frame)"
            )

        strata_codes, strata_levels = _encode_strata(frame, strata_names)

        w_matrix, w_names, encodings = _encode_covariates(frame, covariate_names, order="F")

        for role, name in roles.items():
            # A declared missing treatment reads the column's nulls as unrecorded rows, so
            # the label check would refuse exactly the data the declaration admits.
            if role.startswith("treatment") and treatment_delta is not None:
                continue
            _reject_null_labels(frame, name, role)

        built = cls._build(
            outcome=column_array(frame, outcome),
            # Not cast: `encode_treatment` reads the dtype kind to tell a numeric arm
            # from a categorical one, and a cast to float would erase that distinction.
            treatment=(
                np.column_stack([frame[name].to_numpy() for name in components])
                if components
                else np.array(frame[treatment_name].to_numpy())
            ),
            covariates=w_matrix,
            covariates_owned=True,
            covariate_names=w_names,
            delta=column_array(frame, delta) if delta is not None else None,
            weights=column_array(frame, weights) if weights is not None else None,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            cluster=np.array(frame[id].to_numpy()) if id is not None else None,
            intermediate=(
                np.array(frame[intermediate].to_numpy()) if intermediate is not None else None
            ),
            family=family,
            treatment_kind="discrete" if treatment_kind is None else treatment_kind,
            outcome_name=outcome,
            treatment_name=treatment_name,
            delta_name=delta,
            weights_name=weights,
            cluster_name=id,
            intermediate_name=intermediate,
            strata=strata_codes,
            strata_names=strata_names,
            strata_levels=strata_levels,
            encodings=encodings,
            backend=backend_of(frame),
            treatment_delta=(
                column_array(frame, treatment_delta) if treatment_delta is not None else None
            ),
            treatment_delta_name=treatment_delta,
            treatment_probabilities=(
                treatment_probabilities
                if probability_names is None
                else {level: column_array(frame, name) for level, name in probability_names}
            ),
            known_columns=probability_names or (),
            mechanism_law=mechanism_law,
            treatment_covariates=treatment_covariates,
            component_names=components,
            continuous_components=tuple(str(name) for name in _label_list(continuous_treatment)),
            replicates=replicates,
            replicate_data=(
                None
                if replicates is None
                else {name: frame[name].to_numpy() for name in _replicate_roles(replicates)}
            ),
        )
        if source is None:
            return built
        column = frame[source]
        holes = has_nulls(frame, source) or (
            column.dtype.is_float() and bool(column.is_nan().any())
        )
        if holes:
            raise DataError(
                f"trial-membership column {source!r} contains missing values. A row with no "
                "membership label would be read as an external row. Drop those rows or "
                "label them before handing the data to CausalData."
            )
        membership = np.asarray(column.to_numpy() == trial, dtype=bool)
        return replace(built, source=membership, source_name=source)

    @classmethod
    @records_data
    def from_arrays(
        cls,
        outcome: Any,
        treatment: Any,
        covariates: Any,
        *,
        covariate_names: Sequence[str] | None = None,
        delta: Any = None,
        weights: Any = None,
        weights_type: str = "probability",
        weights_estimated: bool = False,
        id: Any = None,
        intermediate: Any = None,
        family: str = "auto",
        treatment_kind: TreatmentKind | None = None,
        outcome_name: str = "Y",
        treatment_name: str | Sequence[str] = "A",
        strata: np.ndarray | None = None,
        strata_names: Sequence[str] | None = None,
        treatment_delta: Any = None,
        treatment_probabilities: Any = None,
        mechanism_law: MechanismLaw | None = None,
        treatment_covariates: Sequence[str] | None = None,
        continuous_treatment: Sequence[str] = (),
        replicates: ReplicateDesign | None = None,
        replicate_data: Mapping[str, Any] | None = None,
    ) -> CausalData:
        """Build from numpy arrays, mirroring ``tmle(Y, A, W, ...)`` in R.

        See :meth:`from_frame` for ``weights_type``, ``weights_estimated``,
        ``treatment_kind``, ``treatment_delta``, ``treatment_probabilities``,
        ``mechanism_law``, ``treatment_covariates`` and ``continuous_treatment``.  Here
        ``treatment_delta`` is the 0/1 array itself, in the role of R ``drtmle``'s ``DeltaA``,
        and ``treatment_probabilities`` takes the array forms only, in the role of R ``tmle``'s
        ``g1W``.  A vector treatment is an ``(n, d)`` ``treatment`` with ``treatment_name`` a list
        of its ``d`` column names.  ``replicates`` names the replicate columns and the design
        strata, and ``replicate_data`` maps each of those names to its ``(n,)`` array.
        """
        if probability_columns(treatment_probabilities) is not None:
            raise DataError(_COLUMN_FORM_NEEDS_A_FRAME)
        components = _vector_components(treatment_name, continuous_treatment, treatment_kind)
        raw_treatment = np.asarray(treatment)
        if components and (raw_treatment.ndim != 2 or raw_treatment.shape[1] != len(components)):
            raise DataError(
                f"treatment_name names {len(components)} components, so treatment must be an "
                f"(n, {len(components)}) array; got shape {raw_treatment.shape}"
            )
        if not components and raw_treatment.ndim == 2 and raw_treatment.shape[1] > 1:
            raise DataError(
                f"treatment has {raw_treatment.shape[1]} columns. A vector treatment names "
                "its columns with treatment_name=[...]"
            )
        # `check_covariates` copies the matrix; every other array is copied in the call below.
        w = np.asarray(covariates, dtype=float)
        if w.ndim == 1:
            w = w.reshape(-1, 1)
        if covariate_names is None:
            names = [f"W{j + 1}" for j in range(w.shape[1])]
        else:
            names = list(covariate_names)
        return cls._build(
            outcome=np.array(outcome),
            treatment=np.array(treatment),
            covariates=w,
            covariate_names=names,
            delta=None if delta is None else np.array(delta),
            weights=None if weights is None else np.array(weights),
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            cluster=None if id is None else np.array(id),
            intermediate=None if intermediate is None else np.array(intermediate),
            family=family,
            treatment_kind="discrete" if treatment_kind is None else treatment_kind,
            outcome_name=outcome_name,
            treatment_name="+".join(components) if components else str(treatment_name),
            delta_name="Delta" if delta is not None else None,
            weights_name="weights" if weights is not None else None,
            cluster_name="id" if id is not None else None,
            intermediate_name="Z" if intermediate is not None else None,
            strata=None if strata is None else np.array(strata),
            strata_names=tuple(strata_names or ()),
            strata_levels=(),
            encodings=(),
            backend=None,
            treatment_delta=None if treatment_delta is None else np.array(treatment_delta),
            treatment_delta_name="DeltaA" if treatment_delta is not None else None,
            treatment_probabilities=treatment_probabilities,
            mechanism_law=mechanism_law,
            treatment_covariates=treatment_covariates,
            component_names=components,
            continuous_components=tuple(str(name) for name in _label_list(continuous_treatment)),
            replicates=replicates,
            replicate_data=replicate_data,
        )

    @classmethod
    def _build(
        cls,
        *,
        outcome: np.ndarray,
        treatment: np.ndarray,
        covariates: FloatArray,
        covariate_names: Sequence[str],
        delta: np.ndarray | None,
        weights: np.ndarray | None,
        weights_type: str,
        weights_estimated: bool,
        cluster: np.ndarray | None,
        intermediate: np.ndarray | None,
        family: str,
        treatment_kind: TreatmentKind = "discrete",
        outcome_name: str,
        treatment_name: str,
        delta_name: str | None,
        weights_name: str | None,
        cluster_name: str | None,
        intermediate_name: str | None,
        encodings: Sequence[CategoricalEncoding],
        backend: str | None,
        strata: np.ndarray | None = None,
        strata_names: Sequence[str] = (),
        strata_levels: Sequence[tuple[Any, ...]] = (),
        treatment_delta: np.ndarray | None = None,
        treatment_delta_name: str | None = None,
        treatment_probabilities: Any = None,
        known_columns: tuple[tuple[Any, str], ...] = (),
        mechanism_law: MechanismLaw | None = None,
        treatment_covariates: Sequence[str] | None = None,
        component_names: Sequence[str] = (),
        continuous_components: Sequence[str] = (),
        replicates: ReplicateDesign | None = None,
        replicate_data: Mapping[str, Any] | None = None,
        covariates_owned: bool = False,
    ) -> CausalData:
        check_mechanism_law(mechanism_law)
        if mechanism_law is not None and treatment_probabilities is None:
            raise DataError(_LAW_WITHOUT_DECLARATION)
        n = len(outcome)
        if n < MIN_OBSERVATIONS:
            raise DataError(f"need at least {MIN_OBSERVATIONS} observations; got {n}")
        for label, arr in (
            (treatment_name, treatment),
            ("covariates", covariates),
        ):
            if len(arr) != n:
                raise DataError(f"{label} has length {len(arr)}, expected {n}")

        vector_recorded = _vector_recorded(
            tuple(component_names),
            tuple(continuous_components),
            treatment_name,
            treatment_delta,
            treatment_delta_name or "treatment_delta",
        )
        vector = _encode_vector(
            treatment,
            tuple(component_names),
            tuple(continuous_components),
            treatment_name,
            recorded=vector_recorded,
            declared_known=treatment_probabilities is not None,
        )
        recorded = (
            vector_recorded
            if vector is not None
            else _treatment_recorded(
                treatment,
                treatment_name,
                treatment_delta,
                treatment_delta_name or "treatment_delta",
                treatment_kind,
            )
        )
        stored_kind: StoredTreatmentKind = treatment_kind
        components: FloatArray | None = None
        component_levels: tuple[tuple[Any, ...], ...] = ()
        levels: tuple[object, ...]
        if vector is not None:
            a, levels, stored_kind, components, component_levels = vector
        elif treatment_kind == "continuous":
            a = encode_continuous_treatment(treatment, treatment_name)
            levels = ()
        elif treatment_kind == "discrete":
            a, levels = encode_treatment(treatment, treatment_name, recorded=recorded)
        else:
            raise DataError(
                f"treatment_kind must be 'discrete' or 'continuous'; got {treatment_kind!r}"
            )
        observed = (
            np.ones(n, dtype=bool) if delta is None else check_delta(delta, delta_name or "delta")
        )
        y = check_outcome(outcome, outcome_name, None if delta is None else observed)
        resolved_family = resolve_family(y, observed, family)

        w, w_names, dropped, twin_of = check_covariates(
            covariates, list(covariate_names), owned=covariates_owned
        )
        mechanism_names = _mechanism_covariate_names(
            treatment_covariates,
            input_names=list(covariate_names),
            retained=w_names,
            source_of={name: enc.column for enc in encodings for name in enc.generated},
            twin_of=twin_of,
        )
        if treatment_covariates is not None and treatment_probabilities is not None:
            raise known_and_restricted("treatment_covariates")
        obs_weights, spec = _prepare_weights(
            weights,
            n,
            weights_type=weights_type,
            weights_estimated=weights_estimated,
            weights_name=weights_name,
        )
        codes = None if cluster is None else encode_clusters(cluster, cluster_name or "id")
        resolved_replicates: ReplicateWeights | None = None
        if replicates is not None:
            if replicate_data is None:
                raise DataError(
                    "replicates= names its replicate columns, and replicate_data= gives no "
                    "array for them; pass replicate_data={name: array, ...}"
                )
            resolved_replicates = resolve_replicates(
                replicate_columns(replicate_data, replicates),
                None if weights is None else np.asarray(weights, dtype=float),
                replicates,
                codes,
                None if replicates.strata is None else replicate_data[replicates.strata],
            )
            codes = resolved_replicates.groups
        z = None
        z_levels: tuple[Any, Any] = (0, 1)
        if intermediate is not None:
            z, z_levels = encode_binary(intermediate, intermediate_name or "Z")

        strata_codes: IntArray | None = None
        resolved_strata_levels: tuple[tuple[Any, ...], ...] = tuple(strata_levels)
        if strata is not None:
            raw = np.asarray(strata)
            if raw.ndim == 0 or raw.shape[0] != n:
                actual = 1 if raw.ndim == 0 else raw.shape[0]
                raise DataError(f"strata has length {actual}, expected {n}")
            if resolved_strata_levels:
                codes_array = np.asarray(raw, dtype=np.int64).reshape(-1)
                expected = np.arange(len(resolved_strata_levels), dtype=np.int64)
                if not np.array_equal(np.unique(codes_array), expected):
                    raise DataError(
                        "encoded strata must use every code 0..S-1 named by strata_levels"
                    )
                strata_codes = codes_array
            else:
                matrix = raw.reshape(n, -1)
                rows = [tuple(_python_scalar(value) for value in row) for row in matrix]
                strata_codes, resolved_strata_levels = _codes_for_rows(rows)
            if len(resolved_strata_levels) < 2:
                raise DataError("strata defines only one baseline stratum")
            if not strata_names:
                strata_names = tuple(f"V{j + 1}" for j in range(len(resolved_strata_levels[0])))
            if len(set(strata_names)) != len(tuple(strata_names)):
                raise DataError("strata_names must be distinct")
            if len(tuple(strata_names)) != len(resolved_strata_levels[0]):
                raise DataError("strata_names must have one entry per stratum-defining column")
            zero_mass = [
                resolved_strata_levels[code]
                for code in range(len(resolved_strata_levels))
                if float(obs_weights[strata_codes == code].sum()) <= 0.0
            ]
            if zero_mass:
                raise DataError(
                    f"baseline strata {zero_mass} have zero observation-weight mass in "
                    "the target population"
                )
        elif strata_names or resolved_strata_levels:
            raise DataError("strata_names/strata_levels require strata values")

        known = (
            None
            if treatment_probabilities is None
            else known_mechanism(
                treatment_probabilities,
                n=n,
                levels=levels,
                treatment_name=treatment_name,
                columns=known_columns,
                law=mechanism_law,
            )
        )
        refuse_ambiguous_weighted_declaration(known, obs_weights)

        kept = set(w_names)
        retained_encodings = tuple(
            enc for enc in encodings if any(name in kept for name in enc.generated)
        )

        return cls(
            outcome=y,
            treatment=a,
            covariates=w,
            covariate_names=tuple(w_names),
            weights=obs_weights,
            observed=observed,
            family=resolved_family,
            outcome_name=outcome_name,
            treatment_name=treatment_name,
            treatment_levels=levels,
            treatment_kind=stored_kind,
            delta_name=delta_name,
            cluster=codes,
            cluster_name=cluster_name,
            intermediate=z,
            intermediate_name=intermediate_name,
            intermediate_levels=z_levels,
            weights_name=weights_name,
            weight_spec=spec,
            dropped_covariates=tuple(dropped),
            duplicate_covariates=tuple(twin_of.items()),
            dropped_indicator_sources=tuple(
                (name, enc.column)
                for enc in encodings
                for name in enc.generated
                if name in set(dropped)
            ),
            encodings=retained_encodings,
            strata=strata_codes,
            strata_names=tuple(strata_names),
            strata_levels=resolved_strata_levels,
            treatment_observed=recorded,
            treatment_delta_name=treatment_delta_name if recorded is not None else None,
            known_treatment=known,
            treatment_covariate_names=mechanism_names,
            backend=backend,
            component_names=tuple(component_names),
            component_levels=component_levels,
            treatment_components=components,
            replicates=resolved_replicates,
        )

    # ------------------------------------------------------------- properties

    @property
    def n(self) -> int:
        """Number of observations."""
        return int(self.outcome.shape[0])

    @property
    def n_covariates(self) -> int:
        return int(self.covariates.shape[1])

    @property
    def mechanism_covariate_names(self) -> tuple[str, ...]:
        """The covariates the treatment mechanism reads, by name.

        All of :attr:`covariate_names` unless the design declares a subset
        (:attr:`treatment_covariate_names`).  Empty for a declared empty subset.
        """
        if self.treatment_covariate_names is None:
            return tuple(self.covariate_names)
        return tuple(self.treatment_covariate_names)

    @property
    def mechanism_covariates(self) -> FloatArray:
        """The design matrix of the treatment mechanism.

        This is :attr:`covariates` itself unless the design declares a subset of the
        adjustment set, so a fit with no declaration reads the identical array.  A declared
        empty subset gives one zero column, which lets a learner fit the marginal mechanism,
        as the reserved randomized-design column does.  Every other nuisance reads
        :attr:`covariates`.
        """
        names = self.treatment_covariate_names
        if names is None:
            return self.covariates
        if not names:
            return np.zeros((self.n, 1))
        chosen = set(names)
        keep = [j for j, name in enumerate(self.covariate_names) if name in chosen]
        return self.covariates[:, keep]

    @property
    def treatment_adjustment_sources(self) -> tuple[str, ...] | None:
        """The caller's own names of the treatment-mechanism covariates, or ``None``.

        A categorical covariate's generated indicators are reported once, under the column
        they encode.  ``None`` means the mechanism reads the whole adjustment set.
        """
        if self.treatment_covariate_names is None:
            return None
        generated = self.indicator_sources
        return tuple(
            dict.fromkeys(generated.get(name, name) for name in self.treatment_covariate_names)
        )

    @property
    def n_clusters(self) -> int:
        """Number of independent units: clusters if given, else observations."""
        if self.cluster is None:
            return self.n
        return int(np.unique(self.cluster).size)

    @property
    def covariate_sources(self) -> dict[str, str]:
        """Each generated indicator, retained or dropped, mapped to the covariate it encodes."""
        return {**self.indicator_sources, **dict(self.dropped_indicator_sources)}

    @property
    def dropped_sources(self) -> tuple[str, ...]:
        """The caller's names of the dropped covariates, a categorical one once."""
        sources = self.covariate_sources
        return tuple(dict.fromkeys(sources.get(name, name) for name in self.dropped_covariates))

    @property
    def strata_covariates(self) -> tuple[str, ...]:
        """The strata names, then the caller's names of the retained covariates that carry them.

        A stratum column dropped from the adjustment set as an exact duplicate is carried by
        the retained column it copies: the fit reads the stratum's values through that twin,
        so the twin's name follows the strata names.
        """
        sources = self.covariate_sources
        carried = (sources.get(name, name) for name in self.columns_carrying(self.strata_names))
        return tuple(dict.fromkeys((*self.strata_names, *carried)))

    @property
    def indicator_sources(self) -> dict[str, str]:
        """Each generated indicator column, mapped to the covariate it encodes.

        A boolean covariate enters the design as one column under its own name, so it is
        no generated indicator and is left out.
        """
        return {
            name: encoding.column
            for encoding in self.encodings
            for name in encoding.generated
            if name != encoding.column
        }

    @property
    def has_missing_outcome(self) -> bool:
        return bool(not np.all(self.observed))

    @property
    def has_missing_treatment(self) -> bool:
        """Whether a declared treatment observation indicator marks any row unrecorded."""
        return self.treatment_observed is not None and bool(not np.all(self.treatment_observed))

    @property
    def treatment_recorded(self) -> BoolArray:
        """The rows whose treatment is recorded: every row unless one is declared missing."""
        if self.treatment_observed is None:
            return np.ones(self.n, dtype=bool)
        return np.asarray(self.treatment_observed, dtype=bool)

    @property
    def has_intermediate(self) -> bool:
        return self.intermediate is not None

    def intermediate_code(self, level: Any) -> float:
        """Map a held level of the intermediate, in the column's own values, onto its code.

        Parameters
        ----------
        level : Any
            One of the intermediate column's two values, such as ``1`` on a 0/1 column, ``2``
            on a 1/2 column or ``"yes"`` on a ``"no"``/``"yes"`` column.

        Returns
        -------
        float
            ``0.0`` or ``1.0``, the code :attr:`intermediate` holds for that value.

        Raises
        ------
        DataError
            When ``level`` is not one of the column's two values. A code is never read in
            place of a value: on a 1/2 column, ``0`` is refused, not read as the code of 1.
        """
        for code, value in enumerate(self.intermediate_levels):
            if _same_level(level, value):
                return float(code)
        name = self.intermediate_name or "Z"
        low, high = (_level_repr(value) for value in self.intermediate_levels)
        raise DataError(
            f"the intermediate {name} takes the values {low} and {high}, and the requested "
            f"level {level!r} is neither. Hold it at one of those two values"
        )

    def intermediate_label(self, code: float) -> str:
        """Return the intermediate column's own value for a code, as display text.

        Parameters
        ----------
        code : float
            ``0.0`` or ``1.0``, a code of :attr:`intermediate`.

        Returns
        -------
        str
            The column value that code stands for, such as ``"1"``, ``"2"`` or ``"yes"``.
        """
        return _level_text(self.intermediate_levels[round(float(code))])

    @property
    def has_strata(self) -> bool:
        """Whether conditional target parameters were requested."""
        return self.strata is not None

    @property
    def n_strata(self) -> int:
        return len(self.strata_levels)

    def stratum_label(self, code: int) -> str:
        """A stable, human-readable label for one baseline stratum."""
        if self.strata is None or not 0 <= int(code) < self.n_strata:
            raise DataError(f"{code!r} is not one of this dataset's baseline strata")
        values = self.strata_levels[int(code)]
        return ", ".join(
            f"{name}={value!r}" for name, value in zip(self.strata_names, values, strict=True)
        )

    @property
    def is_weighted(self) -> bool:
        return bool(not np.allclose(self.weights, 1.0))

    @property
    def declares_estimated_weights(self) -> bool:
        """Whether the fit reads weights that vary and are declared estimated.

        The one reading of ``weights_estimated=True``. Constant weights fit the unweighted
        estimator, so the declaration has nothing to act on there, and every surface that
        reacts to it asks this property.
        """
        return self.is_weighted and self.weight_spec.estimated

    @property
    def effective_n(self) -> float:
        """Kish effective sample size of the observation weights, ``(sum w)^2 / sum w^2``.

        The size of the unweighted sample that would carry the same information.  Equal
        to :attr:`n` when the weights are constant, and smaller otherwise -- by the
        design effect, which is the factor the weighting inflates the variance by.

        Not only a diagnostic: this is the sample size ``g_bounds="auto"`` is resolved
        at, since the rule is a bias-variance compromise and this is the number the
        variance side is really working from.
        """
        return effective_sample_size(self.weights)

    def weight_report(self) -> WeightReport:
        """Effective sample size, weight concentration and the estimand statement.

        See :mod:`cleverly.data.weighting`; ``print(data.weight_report().summary())``.
        """
        return describe_weights(self.weights, self.weight_spec)

    @property
    def treated_fraction(self) -> float:
        """Weighted ``P(A = 1)``, the denominator of a binary fit's ATT."""
        if self.is_continuous_treatment:
            raise DataError(
                f"{self.treatment_name} is continuous, so 'the treated fraction' names no "
                "quantity: there is no treated arm to take the share of. The ATT and ATC "
                "are undefined here for the same reason."
            )
        if self.has_missing_treatment:
            # The share among the rows whose treatment is recorded.  An unrecorded row has
            # no arm to count, and its NaN code would make the average NaN.
            recorded = self.treatment_recorded
            return float(np.average(self.treatment[recorded], weights=self.weights[recorded]))
        return float(np.average(self.treatment, weights=self.weights))

    @property
    def arm_fractions(self) -> FloatArray:
        """Weighted ``P(A = a)`` for every arm, in :attr:`arm_codes` order.

        The denominator of a conditional effect, which on a multi-valued treatment is one
        share per arm rather than one number: ``att[a vs r]`` averages over the units that
        received ``a``, and that is a different population for each ``a``.

        **Two arms take the complement of** :attr:`treated_fraction` rather than
        recomputing the share, for the reason
        :meth:`~cleverly.estimators._nuisance.Propensity.bounded` takes the complement of
        ``g1``: it is what keeps a binary fit's ATC arithmetic bit for bit what it was,
        since ``1 - E_w[A]`` and ``E_w[1 - A]`` need not agree in the last bit.  Every
        other arm count reads its share from :func:`arm_share`.
        """
        share = self.treated_fraction  # raises on a continuous treatment, as it should
        if self.n_arms == 2:
            return np.array([1.0 - share, share])
        mask = self.treatment_recorded if self.has_missing_treatment else None
        return np.array(
            [arm_share(self.treatment, self.weights, code, mask=mask) for code in self.arm_codes]
        )

    # ------------------------------------------------------------------- arms

    @property
    def is_vector_treatment(self) -> bool:
        """Whether the treatment is a vector of two or more columns.

        An all-categorical vector is a categorical treatment over the observed tuples of its
        components.  A vector with a continuous component has ``treatment_kind == "vector"``.
        """
        return bool(self.component_names)

    @property
    def has_arms(self) -> bool:
        """Whether the treatment is arm-coded.

        ``False`` for a continuous dose and for a vector treatment with a continuous
        component, whose mechanism is a density or a ratio rather than a probability per
        arm.  Unlike :attr:`is_continuous_treatment`, this reader answers at a vector
        treatment, so a report that only needs to know whether arms exist can ask it.
        """
        return self.treatment_kind == "discrete"

    def _refuse_vector(self, reader: str) -> None:
        """Raise when ``reader`` reads a treatment of one column at a vector with a dose."""
        if self.treatment_kind == "vector":
            raise CapabilityError.from_refusal(_vector_refusal(f"{self.treatment_name!r}", reader))

    @property
    def n_arms(self) -> int:
        """How many treatment levels the *declared support* carries.

        Read off :attr:`treatment_levels` rather than counted in
        :attr:`treatment`, so a subset or a bootstrap resample that happens to
        miss an arm still describes the same estimand -- and fails loudly at the
        point the missing arm is needed, instead of silently becoming a
        lower-dimensional problem.
        """
        self._refuse_vector("n_arms")
        return len(self.treatment_levels)

    @property
    def arm_codes(self) -> tuple[float, ...]:
        """The internal codes for the arms, ``(0.0, ..., K-1.0)``, ascending.

        These are what :class:`~cleverly.fluctuation.submodel.Submodel` and
        :class:`~cleverly.fluctuation.iterative.InitialFit` key their per-arm arrays by.
        :meth:`arm_label` maps one back to the level the user supplied.
        """
        self._refuse_vector("arm_codes")
        return tuple(float(i) for i in range(self.n_arms))

    def arm_label(self, code: float) -> Any:
        """The user's original level for an internal arm code.

        Everything a reader sees -- parameter names, positivity tables, error
        messages -- goes through here, so a fit on ``{"low", "high"}`` is never
        reported in terms of ``1.0``.
        """
        self._refuse_vector("arm_label")
        if self.is_continuous_treatment:
            raise DataError(
                f"{self.treatment_name} is continuous and has no arms, so {float(code)!r} "
                "has no label. A continuous treatment's parameters are indexed by "
                "intervention (a shift) rather than by arm."
            )
        index = round(float(code))
        if index < 0 or index >= self.n_arms or float(index) != float(code):
            raise DataError(
                f"{float(code)!r} is not an arm of {self.treatment_name}; its levels are "
                f"{list(self.treatment_levels)} with codes {list(self.arm_codes)}"
            )
        return self.treatment_levels[index]

    def arm_code(self, label: Any) -> float:
        """The internal arm code of a treatment level, the inverse of :meth:`arm_label`.

        ``label`` is matched as the user wrote it: ``"low"`` on a text treatment, ``10`` on a
        numeric one, a tuple on a categorical vector. A code is not a label: on levels
        ``(-1, 0)`` the value ``0`` names the second arm, whose code is ``1.0``.

        Parameters
        ----------
        label : Any
            A declared treatment level. Numbers match by value, so ``1`` names the level ``1.0``.

        Returns
        -------
        float
            The arm's position in :attr:`treatment_levels`.

        Raises
        ------
        DataError
            If ``label`` is not a declared level, or the treatment is continuous.
        CapabilityError
            If the treatment is a vector with a dose, which has no arms.
        """
        self._refuse_vector("arm_code")
        if self.is_continuous_treatment:
            raise DataError(f"{self.treatment_name} is continuous and has no arms")
        for index, declared in enumerate(self.treatment_levels):
            if declared == label or (
                isinstance(label, (int, float, np.integer, np.floating))
                and isinstance(declared, (int, float, np.integer, np.floating))
                and float(declared) == float(label)
            ):
                return float(index)
        raise DataError(
            f"{label!r} is not a level of {self.treatment_name}; its levels are "
            f"{list(self.treatment_levels)}"
        )

    @property
    def is_continuous_treatment(self) -> bool:
        """Whether the treatment lives on a continuum rather than a finite set of arms.

        Read off the declaration, not counted in the data: a continuous column that
        happens to visit only a few values is still continuous, and an arm-coded one is
        still arm-coded however many levels it has.

        A vector treatment with a continuous component is neither, and this property
        raises :class:`~cleverly.exceptions.CapabilityError` there.
        """
        self._refuse_vector("is_continuous_treatment")
        return self.treatment_kind == "continuous"

    @property
    def is_binary_treatment(self) -> bool:
        """Whether there are exactly two arms.

        A handful of estimands and analyses name one of exactly two arms -- ``ey1`` and
        ``ey0``, the incremental estimands, ``CTMLE`` -- and check this rather than
        assuming it.  Not the ATT, the omitted-variable bound, the E-value or the MNAR
        tilt, which are one parameter per contrast and read the arms off the parameter;
        this docstring named all four until they were, which is the shape of claim to
        check against the code rather than inherit.
        """
        self._refuse_vector("is_binary_treatment")
        return self.n_arms == 2

    # ----------------------------------------------------------------- design

    def treatment_block(self, codes: FloatArray) -> FloatArray:
        r"""Drop-first indicators for the treatment: ``(n, K-1)``.

        The point-treatment half of the shared arm-encoding rule; the encoding itself and
        the argument for it live in :func:`~cleverly.data.validate.arm_indicators`, which
        :meth:`~cleverly.longitudinal.data.LongitudinalData.history_design` also calls, so
        a design that conditions on an arm is coded the same way wherever it is built.
        With two arms that is a single column holding the 0/1 code itself, so a two-arm
        fit is unchanged bit for bit -- ``tests/unit/test_causal_data.py`` asserts that
        equality rather than leaving it to be read off this docstring.

        For a **continuous** treatment this is the single numeric column itself, which is
        why the branch is here rather than in the shared helper: there are no arms to
        indicate.  The objection to one numeric column -- that it imposes a linear
        dose-response -- is not answerable by indicators here; it is answered by the
        learner instead.  That is why the default library's splines and boosting matter
        more for a continuous treatment than for an arm-coded one, and why
        a linear regression on a continuous dose really does fit a straight line in the
        exposure.
        """
        self._refuse_vector("treatment_block")
        c = np.asarray(codes, dtype=float).reshape(-1)
        if self.is_continuous_treatment:
            # A dose with declared atoms adds the indicator of each atom, read from the
            # values given: the assigned dose in a counterfactual design.  A regression on a
            # positive-mass cell can then differ from its limit beside the atom.
            return atom_block(c, self.dose_atoms)
        return arm_indicators(c, self.n_arms)

    def component_design(self, values: FloatArray | None = None) -> FloatArray:
        """The design block of a vector treatment: doses as themselves, labels as indicators.

        A continuous component enters as its dose, one column, and the indicator of each of
        its declared atoms (:func:`~cleverly.data.validate.atom_block`).  A categorical
        component enters as :func:`~cleverly.data.validate.arm_indicators` of its own codes,
        drop-first.
        The joint level code of an all-categorical vector is never a column, because its
        order is arbitrary.

        Parameters
        ----------
        values : ndarray or None
            ``(n, d)`` component codes and doses, such as the values a policy assigns, on a
            vector with a continuous component.  ``(n,)`` joint level codes on an
            all-categorical vector.  ``None`` reads the observed treatment.

        Returns
        -------
        ndarray
            The block, one row per unit.

        Raises
        ------
        DataError
            If the treatment is not a vector, or ``values`` has the wrong shape.
        """
        if not self.is_vector_treatment:
            raise DataError(f"{self.treatment_name!r} is not a vector treatment")
        if self.treatment_kind == "vector":
            assert self.treatment_components is not None
            observed = (
                self.treatment_components if values is None else np.asarray(values, dtype=float)
            )
        else:
            codes = np.asarray(self.treatment if values is None else values, dtype=float)
            codes = codes.reshape(-1)
            observed = np.full((codes.size, len(self.component_names)), np.nan)
            for code, level in enumerate(self.treatment_levels):
                rows = codes == float(code)
                for index, label in enumerate(level):
                    observed[rows, index] = float(self.component_levels[index].index(label))
        if observed.ndim != 2 or observed.shape != (self.n, len(self.component_names)):
            raise DataError(
                f"component values have shape {observed.shape}; the vector "
                f"{self.treatment_name!r} reads ({self.n}, {len(self.component_names)})"
            )
        atoms = self.component_atoms
        columns = []
        for index, levels in enumerate(self.component_levels):
            column = observed[:, index]
            if not levels:
                # A dose with declared atoms adds the indicator of each atom, read from the
                # values given, as a dose of one column does (:meth:`treatment_block`).
                columns.append(atom_block(column, atoms.get(self.component_names[index], ())))
            else:
                columns.append(arm_indicators(column, len(levels)))
        return np.hstack(columns)

    def treatment_design(
        self, *, include_intermediate: bool = False, missing_as: float | None = None
    ) -> FloatArray:
        """Design matrix for a model of the outcome: ``[A, W]``.

        ``A`` occupies :meth:`treatment_block` -- one column for a binary treatment,
        ``K-1`` indicator columns for a ``K``-armed one.

        With ``include_intermediate=True`` the intermediate variable is appended,
        which is what a controlled-direct-effect ``Q`` model conditions on.

        ``missing_as`` is an arm code written into every row whose treatment is not
        recorded, so that a model trained on the recorded rows can still predict at every
        row.  Every consumer of such a prediction multiplies it by a residual that is zero
        on an unrecorded row, so the value written there never reaches an estimate.
        ``None`` leaves the code ``NaN`` there.
        """
        if self.treatment_kind == "vector":
            if missing_as is not None:
                self._refuse_vector("treatment_design(missing_as=...)")
            blocks = [self.component_design(), self.covariates]
        else:
            codes = self.treatment
            if missing_as is not None:
                self.arm_label(float(missing_as))  # validates the code against the support
                codes = np.where(np.isfinite(codes), codes, float(missing_as))
            blocks = [self.treatment_block(codes), self.covariates]
        if include_intermediate:
            if self.intermediate is None:
                raise DataError("no intermediate variable was supplied")
            blocks.append(self.intermediate.reshape(-1, 1))
        return np.hstack(blocks)

    def counterfactual_design(
        self,
        treatment_value: float | FloatArray,
        *,
        intermediate_value: float | None = None,
    ) -> FloatArray:
        """``[a, W]`` with the treatment (and optionally ``Z``) set as asked.

        For an arm-coded treatment ``treatment_value`` is an *arm code* -- see
        :attr:`arm_codes` -- and is validated against the declared support, so a typo asks
        for an arm that does not exist rather than quietly producing an all-zero indicator
        block that the model reads as the dropped first arm.

        For a **continuous** treatment it is any float, or an ``(n,)`` array giving a
        value *per row*.  The per-row form is what a modified treatment policy needs:
        :math:`d(a, w) = a + \\delta` sets a different value for every unit, so the
        design cannot be built by broadcasting one number.  There is no declared support
        to validate against; how far outside the observed range a shifted value falls is
        a positivity question, reported by
        :func:`~cleverly.interventions.support.check_support` rather than raised here.

        The intermediate column is appended only when the data actually carries one, so
        that this and :meth:`treatment_design` cannot disagree about the width of the
        design.  Asking for a level the data has no column for is an error rather than a
        silently wider matrix than the model was trained on.

        For a vector treatment with a continuous component it is the ``(n, d)`` component
        codes and doses each row is set to, as a :class:`~cleverly.interventions.JointPolicy`
        assigns them.
        """
        return np.hstack(
            self._counterfactual_blocks(treatment_value, intermediate_value=intermediate_value)
        )

    def _counterfactual_blocks(
        self,
        treatment_value: float | FloatArray,
        *,
        intermediate_value: float | None = None,
        constant_rows: int | None = None,
    ) -> list[FloatArray]:
        """The validated column blocks of :meth:`counterfactual_design`, in order.

        ``constant_rows`` builds a single treatment value (one for everybody) on that many rows
        instead of :attr:`n`; the blocks of a constant value are the same on every row.
        """
        fill = self.n if constant_rows is None else int(constant_rows)
        if self.treatment_kind == "vector":
            assigned = np.asarray(treatment_value, dtype=float)
            if not np.all(np.isfinite(assigned)):
                raise DataError("counterfactual treatment values must all be finite")
            a = self.component_design(assigned)
        elif self.is_continuous_treatment:
            values = np.asarray(treatment_value, dtype=float).reshape(-1)
            if values.size == 1:
                values = np.full(fill, float(values[0]))
            elif values.size != self.n:
                raise DataError(
                    f"counterfactual_design was given {values.size} treatment values for "
                    f"{self.n} rows; pass one value for everybody or one per row"
                )
            if not np.all(np.isfinite(values)):
                raise DataError("counterfactual treatment values must all be finite")
        else:
            requested = np.asarray(treatment_value, dtype=float).reshape(-1)
            if requested.size == 1:
                code = float(requested[0])
                self.arm_label(code)  # validates the code against the declared support
                values = np.full(fill, code)
            elif requested.size == self.n:
                # One arm per row: a modified treatment policy on a categorical treatment
                # assigns each unit the level its own policy maps it to.
                for code in np.unique(requested):
                    self.arm_label(float(code))
                values = requested
            else:
                raise DataError(
                    f"counterfactual_design was given {requested.size} arm codes for "
                    f"{self.n} rows; pass one code for everybody or one per row"
                )
        if self.treatment_kind != "vector":
            a = self.treatment_block(values)
        blocks = [a, self.covariates]
        if intermediate_value is not None:
            if self.intermediate is None:
                raise DataError(
                    f"counterfactual_design was given intermediate_value="
                    f"{intermediate_value!r} but the data has no intermediate variable; "
                    "the design would be one column wider than the outcome model's."
                )
            blocks.append(np.full((fill, 1), float(intermediate_value)))
        return blocks

    def counterfactual_rows(
        self,
        treatment_value: float | FloatArray,
        *,
        intermediate_value: float | None = None,
    ) -> RowDesign:
        """:meth:`counterfactual_design`, built for the rows a prediction asks for.

        The same validation runs here and now, at the call site that used to build the full
        design, so a bad value is refused at the same point.  What comes back holds the
        treatment block and a reference to the covariates rather than a copy, and
        :meth:`RowDesign.rows` returns exactly the rows of :meth:`counterfactual_design`,
        with the same memory order.  A vector treatment's block is its component block,
        validated here as :meth:`counterfactual_design` validates it.

        Parameters
        ----------
        treatment_value : float or ndarray
            As :meth:`counterfactual_design`.
        intermediate_value : float or None
            As :meth:`counterfactual_design`.

        Returns
        -------
        RowDesign
            The design, built on demand.
        """
        # A vector takes the per-row branch even for a single value, so that
        # ``component_design`` refuses it as ``counterfactual_design`` does.
        if np.asarray(treatment_value).size == 1 and self.treatment_kind != "vector":
            # One value for everybody: every row of the treatment block is the same row, so
            # the block is that row broadcast to n rows, read-only, rather than n copies of
            # it.  A dose-response fit asks for thousands of such designs.  The checks and the
            # row are those of the full design, so `rows()` returns the same bytes.
            row = self._counterfactual_blocks(
                treatment_value, intermediate_value=intermediate_value, constant_rows=1
            )[0]
            block = np.broadcast_to(row, (self.n, row.shape[1]))
            level = None if intermediate_value is None else float(intermediate_value)
            return RowDesign(block, self.covariates, level)
        blocks = self._counterfactual_blocks(treatment_value, intermediate_value=intermediate_value)
        level = None if intermediate_value is None else float(intermediate_value)
        return RowDesign(blocks[0], blocks[1], level)

    def observed_rows(
        self, *, include_intermediate: bool = False, missing_as: float | None = None
    ) -> RowDesign:
        """:meth:`treatment_design`, built for the rows a fit or a prediction asks for.

        The same validation runs here and now.  What comes back holds the treatment block
        and a reference to the covariates (and to the intermediate variable) rather than an
        ``(n, width)`` copy, and :meth:`RowDesign.rows` returns exactly the rows of
        :meth:`treatment_design`, with the same memory order.  A cross-fitted outcome
        regression then builds each fold's training rows from the blocks, so the fit never
        holds the whole observed design, and a worker process is sent the covariates once
        rather than inside both the observed and the counterfactual designs.  A vector
        treatment's block is its observed component block.

        Parameters
        ----------
        include_intermediate : bool
            As :meth:`treatment_design`.
        missing_as : float or None
            As :meth:`treatment_design`.

        Returns
        -------
        RowDesign
            The design, built on demand.
        """
        if self.treatment_kind == "vector":
            if missing_as is not None:
                self._refuse_vector("treatment_design(missing_as=...)")
            block = self.component_design()
        else:
            codes = self.treatment
            if missing_as is not None:
                self.arm_label(float(missing_as))  # validates the code against the support
                codes = np.where(np.isfinite(codes), codes, float(missing_as))
            block = self.treatment_block(codes)
        level: FloatArray | None = None
        if include_intermediate:
            if self.intermediate is None:
                raise DataError("no intermediate variable was supplied")
            level = self.intermediate
        return RowDesign(block, self.covariates, level)

    def missingness_design(self) -> FloatArray:
        """``[A, W]`` -- the conditioning set for ``P(Delta = 1 | A, W)``.

        Missingness at random is the assumption, and the composition decides which form
        of it the estimand needs.  Without an intermediate variable the form is
        ``Y`` independent of ``Delta`` given ``(A, W)``: among units with the same
        ``(A, W)``, whether the outcome was recorded carries no information about what it
        would have been.  :func:`~cleverly.sensitivity.missingness_tilt` makes that a dial
        rather than a premise.

        With ``intermediate=`` the estimand is a controlled direct effect, whose outcome
        regression conditions on ``Z``.  Two restrictions then replace that single
        pairwise one, and :mod:`cleverly.estimators.direct_effect` lists both under its
        assumption 5:

        * ``Y`` is independent of ``Delta`` given ``(A, Z, W)``, which identifies
          ``E(Y | A = a, Z = z, Delta = 1, W)`` from the recorded outcomes;
        * ``Delta`` is independent of ``Z`` given ``(A, W)``, which makes
          ``P(Delta = 1 | A, W)`` the response model the influence function reads, and
          keeps ``Z`` out of this design.

        The pairwise statements do not imply the first restriction, so the conditional
        form is the one to check.  ``tests/unit/test_cde_identification_contract.py``
        exhibits an equiprobable law over ``(Y, Z, Delta)`` with ``Delta = Y XOR Z``.
        There ``Y`` and ``Z`` are each independent of ``Delta``, and yet
        ``E(Y | Z = z, Delta = 1) = 1 - z`` while ``E(Y | Z = z) = 0.5``, so the recorded
        outcomes identify none of the regressions the estimand is built from.

        The second restriction is a modelling assumption rather than an oversight.
        Conditioning on ``Z`` would be right if missingness were a consequence of the
        intermediate, but then the estimand would need a sequential (longitudinal)
        factorisation that this point-treatment estimator does not implement.  Combining
        ``delta=`` with ``intermediate=`` therefore assumes ``Delta`` is not caused by
        ``Z``, which holds in particular when the outcome's recording is decided before
        ``Z`` is realised.  Where that is implausible, the estimand belongs to an
        ``ltmle``-style longitudinal analysis; see :class:`cleverly.longitudinal.LTMLE`
        and its recipes in ``docs/user-guide/longitudinal.md``.

        :mod:`cleverly.estimators.direct_effect` states the rest of the assumptions this
        one belongs to, and derives the influence function they identify.
        """
        return self.treatment_design()

    # -------------------------------------------------------------- reshaping

    def subset(self, index: Any) -> CausalData:
        """A copy holding only the selected rows.

        Used by the data-subset refutation test and the bootstrap.  Weights are
        re-normalised for the subset, and cluster codes are re-derived so they
        stay contiguous.

        Re-normalising is what makes a bootstrap replicate estimate the same parameter
        as the original fit: the tilt is defined by the weights *relative to the
        resample's own mean*, so a replicate that happens to draw the heavy rows must
        renormalise or it would target a different tilt.  The scale factor is folded into
        :attr:`weight_spec` so the supplied weights stay recoverable.
        """
        idx = np.asarray(index)
        if idx.dtype == bool:
            idx = np.flatnonzero(idx)
        if idx.size < MIN_OBSERVATIONS:
            raise DataError(f"subset has {idx.size} rows; need at least {MIN_OBSERVATIONS}")
        cluster = (
            None if self.cluster is None else np.unique(self.cluster[idx], return_inverse=True)[1]
        )
        selected = self.weights[idx]
        mean = float(selected.mean())
        subset = replace(
            self,
            outcome=self.outcome[idx],
            treatment=self.treatment[idx],
            covariates=self.covariates[idx],
            weights=check_weights(selected, idx.size),
            weight_spec=self.weight_spec.rescaled(self.weight_spec.scale * mean),
            observed=self.observed[idx],
            cluster=None if cluster is None else np.asarray(cluster, dtype=np.int64),
            intermediate=None if self.intermediate is None else self.intermediate[idx],
            strata=None if self.strata is None else self.strata[idx],
            treatment_observed=(
                None if self.treatment_observed is None else self.treatment_observed[idx]
            ),
            known_treatment=(
                None if self.known_treatment is None else self.known_treatment.subset(idx)
            ),
            treatment_components=(
                None if self.treatment_components is None else self.treatment_components[idx]
            ),
            source=None if self.source is None else self.source[idx],
            replicates=None if self.replicates is None else self.replicates.subset(idx),
            two_phase=None if self.two_phase is None else self.two_phase.subset(idx),
        )
        if self.case_control is not None:
            # The design fixes the weights from the case and control counts, so a subset
            # (whole matched sets, or cases and controls at one rate) reads its own counts.
            record = self.case_control.subset(idx)
            subset = replace(
                subset,
                case_control=record,
                weights=check_weights(record.weights(subset.outcome, subset.cluster), idx.size),
            )
        return subset

    def with_weights(self, weights: Any, *, estimated: bool) -> CausalData:
        """A copy whose observation weights are replaced, normalised to mean one.

        The internal step of a sampling design: the two-phase engine fits each pass at its
        own weights, the phase-two indicator over the sampling probability.

        Parameters
        ----------
        weights : array-like
            ``(n,)`` the new weights, before normalisation.  Zero weights are kept; weights
            whose Kish effective sample size is below three are refused.
        estimated : bool
            What :attr:`WeightSpec.estimated` records.

        Returns
        -------
        CausalData
            The copy.
        """
        values = check_weights(np.asarray(weights, dtype=float), self.n, "weights")
        refuse_if_degenerate(values, self.weight_spec.name or "weights")
        spec = self.weight_spec
        return replace(
            self,
            weights=values,
            weight_spec=WeightSpec(
                kind=spec.kind, estimated=bool(estimated), name=spec.name, scale=spec.scale
            ),
        )

    def with_replicate_weights(self, r: int) -> CausalData:
        """The data a refit under replicate weight column ``r`` fits.

        The weights become :math:`m_{ri}w_i`, normalised to mean one, the replicate design is
        dropped, and every row and the PSU groups (:attr:`cluster`) are kept, so the refit
        reads the same rows under the replicate's tilt.

        Parameters
        ----------
        r : int
            The replicate's column index.

        Returns
        -------
        CausalData
            The refit's data.

        Raises
        ------
        DataError
            When the replicate gives no weight to every row of a treatment arm, whose mean
            it then does not define, so the refit has no estimate to report.
        """
        if self.replicates is None:
            raise DataError("this data declares no replicate weights")
        weights = self.replicates.replicate_weights(r, self.weights)
        if self.has_arms:
            treatment = np.asarray(self.treatment, dtype=float)
            for level in np.unique(treatment):
                if not np.any(weights[treatment == level] > 0.0):
                    raise DataError(
                        f"replicate column {self.replicates.columns[r]} gives no weight to any "
                        f"row with treatment {level:g}, so that arm's mean is not defined there"
                    )
        return replace(self, weights=check_weights(weights, self.n), replicates=None)

    def with_dose_declarations(
        self,
        treatment_support: Any = None,
        dose_atoms: Sequence[float] | Mapping[str, Sequence[float]] = (),
    ) -> CausalData:
        """Return a copy that declares the support and the atoms of a continuous dose.

        :meth:`cleverly.TMLE.fit` calls this with its ``treatment_support=`` and
        ``dose_atoms=``.

        Parameters
        ----------
        treatment_support : Support, mapping of str to Support, or None
            The declared conditional support of the dose.  A vector treatment declares a
            mapping from each continuous component to its support, given the covariates,
            the categorical components and the doses before it in column order.
        dose_atoms : sequence of float, or mapping of str to sequence of float
            The doses with a recorded point mass.  A vector treatment maps each continuous
            component to its atoms.

        Returns
        -------
        CausalData
            The same data with the declarations attached.

        Raises
        ------
        DataError
            If the treatment is not one continuous dose or a vector with one, a declaration
            of a vector is not a mapping of its continuous components, or an atom is not
            finite or is declared twice.
        """
        from ..interventions.policy import Support

        if self.treatment_kind == "vector":
            if treatment_support is None and not dose_atoms:
                return self
            return self._with_component_declarations(treatment_support, dose_atoms)
        if isinstance(dose_atoms, Mapping):
            raise DataError(
                f"dose_atoms= for the treatment {self.treatment_name!r} of one column is a "
                f"sequence of doses; got the mapping {dict(dose_atoms)!r}. A mapping declares "
                "the atoms of each continuous component of a vector treatment"
            )
        atoms = tuple(float(atom) for atom in dose_atoms)
        if treatment_support is None and not atoms:
            return self
        if not self.is_continuous_treatment:
            raise DataError(
                "treatment_support= and dose_atoms= declare the support and the point masses "
                f"of one continuous dose, and {self.treatment_name!r} is not one. Declare "
                "treatment_kind='continuous'"
            )
        if treatment_support is not None and not isinstance(treatment_support, Support):
            raise DataError(
                f"treatment_support= takes a Support(lower, upper); got {treatment_support!r}"
            )
        if not all(np.isfinite(atom) for atom in atoms) or len(set(atoms)) != len(atoms):
            raise DataError(f"dose_atoms= holds distinct finite doses; got {list(atoms)!r}")
        return replace(self, treatment_support=treatment_support, dose_atoms=tuple(sorted(atoms)))

    def _with_component_declarations(self, declared: Any, dose_atoms: Any) -> CausalData:
        """A vector treatment's component supports and atoms, as ``(name, value)`` pairs.

        Each continuous component's factor of the joint density is taken against Lebesgue
        measure plus counting measure on its declared atoms
        (:mod:`~cleverly.interventions.joint_density`).
        """
        doses = [
            name
            for name, levels in zip(self.component_names, self.component_levels, strict=True)
            if not levels
        ]
        order = {name: index for index, name in enumerate(self.component_names)}
        atom_pairs: tuple[tuple[str, tuple[float, ...]], ...] = ()
        if dose_atoms:
            if not isinstance(dose_atoms, Mapping):
                raise DataError(
                    f"dose_atoms= for the vector treatment {self.treatment_name!r} maps each "
                    f"continuous component to its atoms, such as "
                    f"dose_atoms={{{doses[0]!r}: (0.0,)}}; got {dose_atoms!r}"
                )
            pairs = []
            for name, values in dose_atoms.items():
                if str(name) not in doses:
                    raise DataError(
                        f"dose_atoms= declares {name!r}, which is not a continuous component of "
                        f"{self.treatment_name!r}; its continuous components are {doses}"
                    )
                atoms = tuple(float(atom) for atom in values)
                if (
                    not atoms
                    or not all(np.isfinite(atom) for atom in atoms)
                    or len(set(atoms)) != len(atoms)
                ):
                    raise DataError(
                        f"dose_atoms= for {name!r} holds distinct finite doses; got {list(atoms)!r}"
                    )
                pairs.append((str(name), tuple(sorted(atoms))))
            pairs.sort(key=lambda pair: order[pair[0]])
            atom_pairs = tuple(pairs)
        out = replace(self, dose_atoms=atom_pairs) if atom_pairs else self
        return out._with_component_supports(declared)

    def _with_component_supports(self, declared: Any) -> CausalData:
        """A vector treatment's declared component supports, as ``(name, Support)`` pairs."""
        from ..interventions.policy import Support

        doses = [
            name
            for name, levels in zip(self.component_names, self.component_levels, strict=True)
            if not levels
        ]
        if declared is None:
            return self
        if not isinstance(declared, Mapping):
            raise DataError(
                f"treatment_support= for the vector treatment {self.treatment_name!r} maps "
                f"each continuous component to its Support, such as "
                f"treatment_support={{{doses[0]!r}: Support(lower, upper)}}; got {declared!r}"
            )
        pairs = []
        for name, support in declared.items():
            if str(name) not in doses:
                raise DataError(
                    f"treatment_support= declares {name!r}, which is not a continuous component "
                    f"of {self.treatment_name!r}; its continuous components are {doses}"
                )
            if not isinstance(support, Support):
                raise DataError(
                    f"treatment_support= maps {name!r} to {support!r}; a declared support is "
                    "Support(lower, upper)"
                )
            pairs.append((str(name), support))
        order = {name: index for index, name in enumerate(self.component_names)}
        pairs.sort(key=lambda pair: order[pair[0]])
        return replace(self, treatment_support=tuple(pairs) or None)

    @property
    def component_atoms(self) -> dict[str, tuple[float, ...]]:
        """The declared atoms of each continuous component of a vector treatment.

        Returns
        -------
        dict of str to tuple of float
            Empty on a treatment of one column, or when no component declares atoms.
        """
        if self.treatment_kind != "vector" or not self.dose_atoms:
            return {}
        return {str(name): tuple(atoms) for name, atoms in self.dose_atoms}

    @property
    def component_supports(self) -> dict[str, Any]:
        """The declared support of each continuous component of a vector treatment.

        Returns
        -------
        dict of str to Support
            Empty on a treatment of one column, or when no component declares one.
        """
        if self.treatment_kind != "vector" or self.treatment_support is None:
            return {}
        return dict(self.treatment_support)

    def with_known_mechanism(
        self, treatment_probabilities: Any, *, mechanism_law: MechanismLaw | None = None
    ) -> CausalData:
        """Return a copy that declares the treatment mechanism known.

        :meth:`cleverly.TMLE.fit` calls this when it receives ``treatment_probabilities=``
        beside a prepared container.  The column-name form needs the frame, which a
        container no longer holds, so only the array forms are read here.

        Parameters
        ----------
        treatment_probabilities : array-like or mapping
            The declaration, in one of the array forms that :meth:`from_frame` reads.
        mechanism_law : {"target", "sample"} or None
            How the declaration is read beside non-constant weights, where it is required.
            See :meth:`from_frame`.

        Returns
        -------
        CausalData
            A copy whose :attr:`known_treatment` holds the validated declaration.

        Raises
        ------
        ValueError
            If this data already declares a mechanism.
        DataError
            If the declaration is malformed or names columns, or names no
            ``mechanism_law`` beside non-constant weights.
        """
        if self.known_treatment is not None:
            raise ValueError(DECLARED_TWICE)
        if self.treatment_covariate_names is not None:
            raise known_and_restricted("treatment_covariates")
        self._refuse_vector("a known treatment mechanism (treatment_probabilities=)")
        if probability_columns(treatment_probabilities) is not None:
            raise DataError(_COLUMN_FORM_NEEDS_A_FRAME)
        known = known_mechanism(
            treatment_probabilities,
            n=self.n,
            levels=self.treatment_levels,
            treatment_name=self.treatment_name,
            law=mechanism_law,
        )
        refuse_ambiguous_weighted_declaration(known, self.weights)
        return replace(self, known_treatment=known)

    def with_treatment_covariates(self, names: Sequence[str]) -> CausalData:
        """Return a copy whose treatment mechanism reads only the named covariates.

        :meth:`cleverly.TMLE.fit` calls this when it receives ``treatment_covariates=``
        beside a prepared container.  The declaration is a statistical-model restriction;
        see :mod:`cleverly.data.treatment_covariates`.

        Parameters
        ----------
        names : sequence of str
            A subset of the adjustment covariates, as the caller named them.  A categorical
            covariate names its indicators together.  An empty sequence is allowed.

        Returns
        -------
        CausalData
            A copy whose :attr:`treatment_covariate_names` holds the encoded names, or
            ``None`` when the subset is the whole adjustment set.

        Raises
        ------
        ValueError
            If this data already declares a subset.
        DataError
            If a name repeats, lies outside the adjustment set, or the data declares a
            known treatment mechanism.
        """
        if self.treatment_covariate_names is not None:
            raise ValueError(
                "treatment_covariates is declared twice: on the data and at fit. Declare it once."
            )
        if self.known_treatment is not None:
            raise known_and_restricted("treatment_covariates")
        return replace(self, treatment_covariate_names=self.resolve_treatment_covariates(names))

    def resolve_treatment_covariates(self, names: Sequence[str]) -> tuple[str, ...] | None:
        """The encoded columns a treatment mechanism declared over ``names`` reads.

        A covariate dropped as an exact duplicate is read through the retained column it
        copies, and a covariate dropped as constant is read by no column.

        Parameters
        ----------
        names : sequence of str
            A subset of the adjustment covariates, as the caller named them.

        Returns
        -------
        tuple of str or None
            The encoded names, in design order, or ``None`` when they are the whole
            adjustment set.

        Raises
        ------
        DataError
            If a name repeats or lies outside the adjustment set.
        """
        return _mechanism_covariate_names(
            names,
            input_names=[*self.covariate_names, *self.dropped_covariates],
            retained=list(self.covariate_names),
            source_of=self.covariate_sources,
            twin_of=dict(self.duplicate_covariates),
        )

    def columns_carrying(self, sources: Collection[str]) -> tuple[str, ...]:
        """The retained design columns that carry the named covariates, in design order.

        A categorical covariate is carried by its indicators, a covariate dropped as an exact
        duplicate by the retained column it copies, and a covariate dropped as constant by no
        column.

        Parameters
        ----------
        sources : collection of str
            Covariates as the caller named them.

        Returns
        -------
        tuple of str
            The encoded names.
        """
        return _carrying_columns(
            set(sources),
            input_names=[*self.covariate_names, *self.dropped_covariates],
            retained=self.covariate_names,
            source_of=self.covariate_sources,
            twin_of=dict(self.duplicate_covariates),
        )

    def with_treatment(self, treatment: FloatArray) -> CausalData:
        """A copy with the treatment replaced (used by the placebo refuter).

        The replacement is in *arm codes* and is validated against the declared support,
        which is stricter than re-encoding it would be -- and deliberately so.  The
        placebo refuter permutes the existing treatment, and a permutation must keep the
        arms it permutes: re-encoding would silently accept a replacement that dropped an
        arm, and the refuted fit would then estimate a different parameter from the one
        it is supposed to be a null for.

        On data with a declared missing treatment the replacement is read on the recorded
        rows only, and every other row keeps the code ``NaN``.  The placebo refuter
        permutes the recorded codes among the recorded rows, so the observation pattern
        is kept.

        The copy declares no known mechanism unless the replacement equals the treatment
        it replaces.  A permuted or simulated treatment has a mechanism of its own, which the
        declaration does not describe, so a refit on the copy estimates it.
        """
        if self.treatment_kind == "vector":
            return self._with_components(treatment)
        a = np.array(treatment, dtype=float).reshape(-1)
        if a.size != self.n:
            raise DataError(f"replacement treatment has length {a.size}, expected {self.n}")
        known = (
            self.known_treatment
            if np.array_equal(a, np.asarray(self.treatment, dtype=float), equal_nan=True)
            else None
        )
        if self.has_missing_treatment:
            recorded = self.treatment_recorded
            if not np.all(np.isfinite(a[recorded])):
                raise DataError(
                    "replacement treatment is missing on a row whose treatment is recorded"
                )
            a = np.where(recorded, a, np.nan)
            found = np.unique(a[recorded])
            if not np.array_equal(found, np.asarray(self.arm_codes, dtype=float)):
                raise DataError(
                    f"replacement {self.treatment_name} has arm codes {found.tolist()} on "
                    f"the recorded rows, but the data declares {list(self.arm_codes)}. A "
                    "replacement treatment must keep every arm."
                )
            return replace(self, treatment=a, known_treatment=known)
        if self.is_continuous_treatment:
            # No declared support to keep, so the arm check below has nothing to check.
            # A permutation of a continuous column keeps its marginal distribution, which
            # is what the placebo refuter needs.
            if not np.all(np.isfinite(a)):
                raise DataError("replacement treatment contains non-finite values")
            return replace(self, treatment=a, known_treatment=known)
        found = np.unique(a)
        if not np.array_equal(found, np.asarray(self.arm_codes, dtype=float)):
            raise DataError(
                f"replacement {self.treatment_name} has arm codes {found.tolist()}, but the "
                f"data declares {list(self.arm_codes)} (levels {list(self.treatment_levels)}). "
                "A replacement treatment must keep every arm, or the refitted estimate is "
                "not a null for the same parameter."
            )
        return replace(self, treatment=a, known_treatment=known)

    def _with_components(self, values: FloatArray) -> CausalData:
        """A copy whose vector treatment takes the ``(n, d)`` component ``values``.

        The vector form of :meth:`with_treatment`.  A dose takes any finite value.  A
        categorical component takes its declared codes and keeps every level, as an
        arm-coded replacement must, so a refit estimates the parameter of the same
        declaration.
        """
        assert self.treatment_components is not None
        components = np.array(values, dtype=float)
        expected = self.treatment_components.shape
        if components.shape != expected:
            raise DataError(
                f"replacement component values have shape {components.shape}; the vector "
                f"{self.treatment_name!r} reads {expected}"
            )
        if not np.all(np.isfinite(components)):
            raise DataError("replacement component values contain non-finite values")
        for index, levels in enumerate(self.component_levels):
            if not levels:
                continue
            found = np.unique(components[:, index])
            declared = np.arange(len(levels), dtype=float)
            if not np.array_equal(found, declared):
                raise DataError(
                    f"replacement component {self.component_names[index]!r} has codes "
                    f"{found.tolist()}, but the data declares {declared.tolist()} (levels "
                    f"{list(levels)}). A replacement treatment must keep every level."
                )
        return replace(self, treatment_components=components)

    def with_outcome(
        self, outcome: Any, *, family: str = "auto", name: str = "replacement outcome"
    ) -> CausalData:
        """Return a copy with a validated replacement outcome.

        Parameters
        ----------
        outcome : array-like
            One replacement value per analysis row. Missing or non-finite values are
            allowed only on rows already marked as unobserved.
        family : {"auto", "gaussian", "binomial"}
            Outcome family for the replacement. ``"auto"`` infers it from observed
            replacement values.
        name : str
            What the caller calls this outcome. Every refusal names it, so a caller that
            passes a named argument can report the argument rather than the role.

        Returns
        -------
        CausalData
            A replacement that preserves every role except outcome and family.

        Raises
        ------
        DataError
            If length, observed values, family, or family support is invalid.
        """
        values = np.array(outcome)
        if values.ndim == 0 or values.reshape(-1).size != self.n:
            actual = 1 if values.ndim == 0 else values.reshape(-1).size
            raise DataError(f"{name} has length {actual}, expected {self.n}")
        if not self.has_missing_outcome:
            # Without this, the shared check would blame a missingness indicator the fit
            # never declared.
            absent = int(np.isnan(np.asarray(values, dtype=float)).sum())
            if absent:
                raise DataError(
                    f"{name} has {absent} missing value(s), and every outcome of the fit is "
                    "observed; a replacement outcome may be missing only where the fit's "
                    "outcome is missing"
                )
        cleaned = check_outcome(values, name, self.observed)
        resolved = infer_family(cleaned, self.observed) if family == "auto" else family
        if resolved not in ("binomial", "gaussian"):
            raise DataError(
                f"{name} family must be 'binomial', 'gaussian' or 'auto'; got {family!r}"
            )
        if resolved == "binomial":
            observed_values = np.unique(cleaned[self.observed])
            if not np.all(np.isin(observed_values, (0.0, 1.0))):
                raise DataError(
                    f"{name} with family='binomial' requires 0/1 observed "
                    f"values; observed {observed_values[:6].tolist()}"
                )
        return replace(self, outcome=cleaned, family=resolved)

    def with_covariates(
        self, covariates: Any, *, name: str = "replacement covariates"
    ) -> CausalData:
        """Return a copy with a validated complete covariate design.

        An array is read by position against :attr:`covariate_names`.  A pandas or polars
        frame is matched on its column names instead, and is reordered into the fitted
        order; a frame that does not name exactly this design is refused rather than read
        positionally, because a permuted frame would move every estimate with no error.  A
        row index that is not ``0..n-1`` is refused for the same reason: this method reads
        rows by position and never aligns on an index.

        Each recorded :class:`CategoricalEncoding` is checked against the replacement, so
        a block that is no longer a drop-first indicator block is refused here.  What is
        preserved is every other role, every covariate name, and every encoding
        declaration: this method replaces the values of the design and nothing else.  The
        replacement is copied, so a caller that reuses one buffer across replicates cannot
        mutate the returned data.

        Parameters
        ----------
        covariates : array-like or DataFrame
            Complete encoded design with the same shape as the fitted design.  A dataframe
            must carry exactly the columns named by :attr:`covariate_names`.
        name : str
            Name used in validation errors.

        Returns
        -------
        CausalData
            A copy holding a private copy of the replacement design.

        Raises
        ------
        DataError
            If the frame's columns or row index, the shape, the finiteness, or a recorded
            categorical block is invalid.
        """
        if is_dataframe(covariates):
            values = self._covariates_from_frame(covariates, name)
        else:
            values = np.array(covariates, dtype=float, copy=True)
        if values.shape != self.covariates.shape:
            raise DataError(f"{name} has shape {values.shape}, expected {self.covariates.shape}")
        if not np.all(np.isfinite(values)):
            raise DataError(f"{name} contains non-finite values")
        self._check_encoded_blocks(values, name)
        return replace(self, covariates=values)

    def _covariates_from_frame(self, covariates: Any, name: str) -> FloatArray:
        """Read a replacement design out of a dataframe by column name.

        Parameters
        ----------
        covariates : DataFrame
            Replacement design, as a pandas or polars frame.
        name : str
            Name used in validation errors.

        Returns
        -------
        numpy.ndarray
            The frame's columns in :attr:`covariate_names` order.
        """
        expected = list(self.covariate_names)
        if len(set(expected)) != len(expected):
            raise DataError(
                f"{name} was given as a dataframe, but this design repeats a covariate "
                "name, so a name does not identify one column. Pass a numpy array in "
                f"covariate_names order instead; the order is {expected}."
            )
        frame = as_frame(covariates)
        columns = list(frame.columns)
        duplicates = sorted({column for column in columns if columns.count(column) > 1})
        if duplicates:
            raise DataError(f"{name} repeats the columns {duplicates}")
        if set(columns) != set(expected):
            missing = [column for column in expected if column not in columns]
            unexpected = [column for column in columns if column not in expected]
            raise DataError(
                f"{name} must carry exactly the fitted covariate columns. Missing "
                f"{missing}; unexpected {unexpected}. The expected columns are {expected}."
            )
        index = nw.maybe_get_index(frame)
        if index is not None:
            labels = np.asarray(index)
            rows = int(frame.shape[0])
            if labels.shape != (rows,) or not np.array_equal(labels, np.arange(rows)):
                raise DataError(
                    f"{name} has a row index that is not 0..n-1. This method reads rows by "
                    "position and does not align on an index. Call reset_index(drop=True) "
                    "on the frame first, or pass a numpy array."
                )
        return matrix_from_columns(frame, expected)

    def _check_encoded_blocks(self, values: FloatArray, name: str) -> None:
        """Refuse a replacement that breaks a recorded drop-first indicator block.

        Parameters
        ----------
        values : numpy.ndarray
            Replacement design, already aligned to :attr:`covariate_names`.
        name : str
            Name used in validation errors.
        """
        position = {column: j for j, column in enumerate(self.covariate_names)}
        for encoding in self.encodings:
            # An encoding survives on `encodings` when duplicate-column removal kept only
            # part of its block, so only the retained indicators can be checked.  Any
            # subset of a valid drop-first block is itself one, so the weaker check on a
            # partial block is the strongest true statement available here.
            columns = [position[item] for item in encoding.generated if item in position]
            if not columns:
                continue
            block = values[:, columns]
            names = [self.covariate_names[j] for j in columns]
            if not bool(np.all(np.isin(block, (0.0, 1.0)))):
                raise DataError(
                    f"{name} does not encode covariate {encoding.column!r} as indicators: "
                    f"columns {names} must hold 0 or 1. This data records a drop-first "
                    f"encoding of {encoding.column!r} over levels "
                    f"{list(encoding.levels)}, and every estimate reads it that way."
                )
            active = np.count_nonzero(block, axis=1)
            if int(np.max(active, initial=0)) > 1:
                rows = int(np.count_nonzero(active > 1))
                raise DataError(
                    f"{name} sets more than one indicator of covariate "
                    f"{encoding.column!r} on {rows} of {values.shape[0]} rows; columns "
                    f"{names} are a drop-first block, so at most one is active. The "
                    f"dropped level {encoding.dropped_level!r} is the all-zero row."
                )

    def with_extra_covariate(self, values: FloatArray, name: str) -> CausalData:
        """A copy with one extra covariate column appended, and recorded as added.

        The column joins :attr:`treatment_covariate_names` when the design declares a subset,
        so the refit reads the same restriction on the covariates it had, and the new column
        as well.
        """
        column = np.asarray(values, dtype=float).reshape(-1, 1)
        if column.shape[0] != self.n:
            raise DataError(f"extra covariate has length {column.shape[0]}, expected {self.n}")
        if name in self.covariate_names or name in self.dropped_covariates:
            raise DataError(f"covariate {name!r} already exists")
        mechanism = self.treatment_covariate_names
        return replace(
            self,
            covariates=np.hstack([self.covariates, column]),
            covariate_names=(*self.covariate_names, name),
            added_covariates=(*self.added_covariates, name),
            # The new column joins the treatment mechanism's covariates, so a refit that adds
            # a covariate (the common-cause refutation) keeps the restriction on the rest.
            treatment_covariate_names=None if mechanism is None else (*mechanism, name),
            # A column recorded on every row is a phase-one column of a two-phase design.
            two_phase=(
                None
                if self.two_phase is None
                else self.two_phase.with_phase_one_column(column[:, 0], name)
            ),
        )

    def without_covariates(self, names: Sequence[str]) -> CausalData:
        """A copy with the named covariates removed (used by benchmarking)."""
        drop = set(names)
        unknown = drop.difference(self.covariate_names)
        if unknown:
            raise DataError(f"unknown covariates {sorted(unknown)}")
        keep = [j for j, name in enumerate(self.covariate_names) if name not in drop]
        if not keep:
            raise DataError("cannot drop every covariate")
        kept = tuple(self.covariate_names[j] for j in keep)
        mechanism = self.treatment_covariate_names
        if mechanism is not None:
            # The mechanism keeps the covariates of its own subset that survive the drop.
            # A subset that is then the whole remaining design is no restriction.
            survivors = tuple(name for name in kept if name in set(mechanism))
            mechanism = None if survivors == kept else survivors
        return replace(
            self,
            covariates=self.covariates[:, keep],
            covariate_names=kept,
            treatment_covariate_names=mechanism,
            # A removed column carries no duplicate any more.
            duplicate_covariates=tuple(
                (name, twin) for name, twin in self.duplicate_covariates if twin not in drop
            ),
        )

    # ------------------------------------------------------------------ output

    def frame_like(self, payload: dict[str, Any]) -> Any:
        """Build a dataframe of ``payload`` in the backend this data came from.

        Every result object routes its tabular output through here, which is what
        makes "pandas in, pandas out; polars in, polars out" hold throughout.
        """
        return frame_from_dict(payload, backend=self.backend)

    def to_frame(self, rows: BoolArray | None = None) -> Any:
        """Round-trip the validated data back into a dataframe.

        The frame uses the backend the data arrived in (pandas when it arrived as
        numpy arrays), which makes it easy to inspect exactly what the estimator
        saw after encoding and validation.

        On a two-phase cohort the phase-two-only columns hold ``NaN`` outside phase two, as
        they arrived: the fill values the container carries there are read by no fit.

        Parameters
        ----------
        rows : ndarray of bool or None
            ``(n,)`` the rows to keep, in their order; every row by default.  A fitted
            policy's ``fit`` reads a fold's training rows this way
            (:class:`~cleverly.interventions.FittedPolicy`).

        Returns
        -------
        dataframe
            The outcome, the treatment, the encoded covariates, and the declared columns.
        """
        payload: dict[str, Any] = {self.outcome_name: self.outcome}
        if self.is_vector_treatment:
            payload.update(self._component_columns())
        else:
            payload[self.treatment_name] = self.treatment
        for j, name in enumerate(self.covariate_names):
            payload[name] = self.covariates[:, j]
        if self.delta_name is not None or self.has_missing_outcome:
            payload[self.delta_name or "Delta"] = self.observed.astype(float)
        if self.treatment_observed is not None:
            payload[self.treatment_delta_name or "DeltaA"] = self.treatment_observed.astype(float)
        if self.is_weighted or self.weights_name is not None:
            payload[self.weights_name or "weights"] = self.weights
        if self.cluster is not None:
            payload[self.cluster_name or "id"] = self.cluster
        if self.intermediate is not None:
            payload[self.intermediate_name or "Z"] = self.intermediate
        if self.source is not None:
            payload[self.source_name or "S"] = self.source.astype(float)
        if self.two_phase is not None:
            off = ~np.asarray(self.two_phase.phase_two, dtype=bool)
            source = {name: enc.column for enc in self.encodings for name in enc.generated}
            for key in list(payload):
                if source.get(key, key) in self.two_phase.filled:
                    values = np.array(payload[key], dtype=float, copy=True)
                    values[off] = np.nan
                    payload[key] = values
            payload.update(self.two_phase.columns())
        if rows is not None:
            keep = np.asarray(rows, dtype=bool)
            payload = {name: np.asarray(column)[keep] for name, column in payload.items()}
        return frame_from_dict(payload, backend=self.backend)

    def _component_columns(self) -> dict[str, Any]:
        """Each component of a vector treatment as its own column of labels or doses."""
        if self.treatment_kind == "vector":
            assert self.treatment_components is not None
            values = self.treatment_components
        else:
            # A row whose treatment is missing (``treatment_delta=``) holds ``NaN`` in every
            # component, never a level indexed by a cast ``NaN``.
            codes = np.asarray(self.treatment, dtype=float)
            recorded = np.isfinite(codes)
            out_a1: dict[str, Any] = {}
            for index, name in enumerate(self.component_names):
                table = np.empty(len(self.treatment_levels), dtype=object)
                table[:] = [level[index] for level in self.treatment_levels]
                column = np.full(codes.size, np.nan, dtype=object)
                column[recorded] = table[codes[recorded].astype(np.int64)]
                out_a1[name] = column
            return out_a1
        out: dict[str, Any] = {}
        for index, (name, levels) in enumerate(
            zip(self.component_names, self.component_levels, strict=True)
        ):
            column = values[:, index]
            if levels:
                table = np.empty(len(levels), dtype=object)
                table[:] = list(levels)
                labels = np.full(column.size, np.nan, dtype=object)
                recorded = np.isfinite(column)
                labels[recorded] = table[column[recorded].astype(np.int64)]
                out[name] = labels
            else:
                out[name] = column
        return out

    def __repr__(self) -> str:
        """One line of at most 100 characters: the rows and the facts a fit reads first."""
        from .._summary import short_repr

        parts = [
            f"n={self.n}",
            f"family={self.family!r}",
            f"covariates={self.n_covariates}",
        ]
        if self.treatment_kind == "vector":
            parts.append(f"vector treatment {self.treatment_name}")
        elif self.is_continuous_treatment:
            low, high = float(self.treatment.min()), float(self.treatment.max())
            parts.append(f"{self.treatment_name} in [{low:.3g}, {high:.3g}]")
        else:
            parts.append(f"P(A=1)={self.treated_fraction:.3f}")
        if self.has_missing_outcome:
            parts.append(f"observed={float(self.observed.mean()):.3f}")
        if self.has_missing_treatment:
            parts.append(f"treatment recorded={float(self.treatment_recorded.mean()):.3f}")
        if self.cluster is not None:
            parts.append(f"clusters={self.n_clusters}")
        if self.has_intermediate:
            parts.append("intermediate=yes")
        if divides_by_declaration(self):
            parts.append("treatment mechanism=known")
        elif self.known_treatment is not None:
            parts.append("treatment mechanism=declared in sample")
        if self.is_weighted:
            parts.append(f"weighted=yes (effective n={self.effective_n:.0f})")
        return short_repr("CausalData", [("", part) for part in parts])


def _treatment_recorded(
    treatment: np.ndarray,
    treatment_name: str,
    treatment_delta: np.ndarray | None,
    delta_name: str,
    treatment_kind: str,
) -> BoolArray | None:
    """Read the treatment observation indicator, and refuse an undeclared missing treatment.

    Returns ``None`` when no indicator is declared, which leaves every existing container
    unchanged.  The indicator takes :func:`~cleverly.data.validate.check_delta`'s rules,
    so it is held to the outcome indicator's standard and no stricter one.  A treatment
    missing on a row the indicator flags as recorded is refused, as
    :func:`~cleverly.data.validate.check_outcome` refuses a missing outcome on a row
    flagged as observed.  A value on a row flagged as unrecorded is accepted and ignored.
    """
    missing = missing_values(treatment)
    if treatment_delta is None:
        if missing.any() and treatment_kind == "discrete":
            raise DataError(
                f"{treatment_name} has {int(missing.sum())} missing value(s) but no "
                "treatment observation indicator. Declare one (1 = treatment recorded) with "
                f"{MISSING_TREATMENT_DECLARATION} to analyze a treatment missing at random. "
                "That declaration is supported for arm means and contrasts on in-sample "
                "TMLE and DRTMLE fits, for their point estimates on the in-sample per-arm "
                "outcome-adaptive CTMLE (strategy='oat', oat_design='per_arm'), and for "
                "regime means and arm MSMs on in-sample TMLE fits."
            )
        return None
    if treatment_kind != "discrete":
        raise DataError(
            f"When the missingness of {treatment_name} may depend on {treatment_name}, the "
            f"law of {treatment_name} given W is not identified; only its law given "
            f"Delta_A = 1 and W is. A {treatment_kind}-treatment target reads the law of "
            f"{treatment_name} given W.",
            reason=RefusalReason.INVALID_DECLARATION,
            alternative=f"Drop {delta_name}= or the rows with an unrecorded treatment.",
        )
    recorded = check_delta(treatment_delta, delta_name, role="treatment")
    if recorded.shape[0] != missing.shape[0]:
        raise DataError(f"{delta_name} has length {recorded.shape[0]}, expected {missing.shape[0]}")
    unexpected = missing & recorded
    if unexpected.any():
        raise DataError(
            f"{treatment_name} is missing for {int(unexpected.sum())} row(s) flagged as "
            f"recorded by {delta_name}"
        )
    return recorded


def _vector_components(
    treatment: Any, continuous: Sequence[str], treatment_kind: TreatmentKind | None
) -> tuple[str, ...]:
    """The component columns a list ``treatment`` declares, or ``()`` for one column.

    A vector reads its continuous components from ``continuous_treatment=`` and refuses
    ``treatment_kind=``, which describes a treatment of one column.
    """
    continuous_names = (
        [str(continuous)] if isinstance(continuous, str) else [str(c) for c in continuous]
    )
    if isinstance(treatment, str):
        if continuous_names:
            raise DataError(
                f"continuous_treatment= names {continuous_names}, and treatment={treatment!r} "
                "is one column. A treatment of one column declares a dose with "
                "treatment_kind='continuous'; continuous_treatment= names the dose columns "
                "of a vector treatment=[...]"
            )
        return ()
    names = tuple(str(name) for name in treatment)
    if len(names) < 2:
        raise DataError(
            f"treatment={list(names)!r} names {len(names)} column(s). A vector treatment "
            "names two or more columns; pass a treatment of one column as a string"
        )
    if len(set(names)) != len(names):
        raise DataError(f"treatment= repeats a column: {list(names)}")
    if treatment_kind is not None:
        raise DataError(
            f"treatment_kind={treatment_kind!r} describes a treatment of one column, and "
            f"treatment={list(names)} is a vector. Name its dose columns with "
            "continuous_treatment=[...] instead"
        )
    unknown = sorted(set(continuous_names) - set(names))
    if unknown:
        raise DataError(
            f"continuous_treatment= names {unknown}, which are not treatment columns; the "
            f"treatment columns are {list(names)}"
        )
    return names


def _vector_recorded(
    names: tuple[str, ...],
    continuous: tuple[str, ...],
    treatment_name: str,
    treatment_delta: Any,
    delta_name: str,
) -> BoolArray | None:
    """The recorded rows of a vector treatment declared missing at random, or ``None``.

    An all-categorical vector is one categorical treatment over its tuples, so it takes the
    declaration as a categorical treatment of one column does.  A vector with a continuous
    component is refused with the reason a continuous dose is refused.
    """
    if not names or treatment_delta is None:
        return None
    if continuous:
        raise DataError(
            "a missing treatment is supported for an arm-coded treatment only; "
            f"{treatment_name} is a vector with a continuous component, and a conditional "
            "density fitted on the recorded rows has no composite indicator to divide by. "
            f"Drop {delta_name}= or the rows with an unrecorded treatment."
        )
    return check_delta(treatment_delta, delta_name, role="treatment")


#: What :func:`_encode_vector` returns: codes, levels, kind, components and their levels.
_EncodedVector = tuple[
    FloatArray, tuple[Any, ...], StoredTreatmentKind, FloatArray | None, tuple[tuple[Any, ...], ...]
]


def _encode_vector(
    treatment: Any,
    names: tuple[str, ...],
    continuous: tuple[str, ...],
    treatment_name: str,
    *,
    recorded: BoolArray | None,
    declared_known: bool,
) -> _EncodedVector | None:
    """Encode a vector treatment, or return ``None`` for a treatment of one column.

    All components categorical: the joint level code over the observed tuples, with the
    tuples as levels.  A continuous component: a ``NaN`` placeholder treatment, levels that
    refuse every read, and the ``(n, d)`` component values.

    ``recorded`` marks the rows whose treatment was recorded, for an all-categorical vector
    declared missing at random.  The tuples, their levels and the component levels then
    read those rows only, and every other row takes the code ``NaN``, as a categorical
    treatment of one column does.
    """
    if not names:
        return None
    if declared_known and continuous:
        raise CapabilityError.from_refusal(
            replace(
                KNOWN_CONTINUOUS_REFUSAL,
                condition=(
                    f"treatment {treatment_name!r} is a vector with a continuous component. "
                    + KNOWN_CONTINUOUS_REFUSAL.condition
                ),
            )
        )
    raw = np.asarray(treatment, dtype=object)
    if raw.ndim != 2 or raw.shape[1] != len(names):
        raise DataError(
            f"treatment {treatment_name!r} has shape {raw.shape}; a vector of {len(names)} "
            f"components is ({raw.shape[0]}, {len(names)})"
        )
    rows = np.ones(raw.shape[0], dtype=bool) if recorded is None else recorded
    for index, name in enumerate(names):
        missing = missing_values(raw[:, index]) & rows
        if missing.any():
            raise DataError(
                f"treatment component {name!r} has {int(missing.sum())} missing value(s)"
                + (
                    ". Every component of a vector treatment is recorded on every row"
                    if recorded is None
                    else " on rows flagged as recorded. A row whose treatment is recorded "
                    "records every component"
                )
            )
    if recorded is not None:
        # An all-categorical vector declared missing at random: encode the recorded rows.
        encoded = _encode_vector(
            raw[recorded], names, continuous, treatment_name, recorded=None, declared_known=False
        )
        assert encoded is not None
        sub_codes, joint_levels, kind, _, sub_levels = encoded
        codes = np.full(raw.shape[0], np.nan)
        codes[recorded] = sub_codes
        return codes, joint_levels, kind, None, sub_levels
    level_sets: list[tuple[Any, ...]] = []
    columns: list[FloatArray] = []
    for index, name in enumerate(names):
        if name in continuous:
            columns.append(_continuous_component(raw[:, index], name))
            level_sets.append(())
            continue
        codes, levels = encode_treatment(
            np.asarray([_python_scalar(value) for value in raw[:, index]]),
            name,
            remedy=_COMPONENT_REMEDY,
        )
        columns.append(np.asarray(codes, dtype=float))
        level_sets.append(tuple(_python_scalar(level) for level in levels))
    if continuous:
        values = np.column_stack(columns)
        return (np.full(raw.shape[0], np.nan), _VectorLevels(), "vector", values, tuple(level_sets))
    tuples = np.empty(raw.shape[0], dtype=object)
    for row in range(raw.shape[0]):
        tuples[row] = tuple(
            level_sets[index][int(columns[index][row])] for index in range(len(names))
        )
    codes, joint = encode_vector_treatment(tuples, treatment_name)
    return codes, joint, "discrete", None, tuple(level_sets)


#: What to suggest when a categorical component of a vector has too many levels.
_COMPONENT_REMEDY = (
    "Collapse its levels, or name it in continuous_treatment=[...] if it holds a dose."
)


def _continuous_component(values: Any, name: str) -> FloatArray:
    """A continuous component's doses, refusing a non-number, a gap and a constant."""
    try:
        dose = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as error:
        raise DataError(
            f"treatment component {name!r} is declared continuous but holds a value that is "
            "not a number"
        ) from error
    if not np.all(np.isfinite(dose)):
        raise DataError(f"treatment component {name!r} holds a non-finite dose")
    if np.unique(dose).size < 2:
        raise DataError(f"treatment component {name!r} takes a single dose")
    return dose


def _refuse_frame(data: Any) -> NoReturn:
    """Refuse input that is not an eager dataframe, saying what it is when that is known.

    A duplicated column label and a lazy frame are both dataframes to the caller, so a
    refusal that says "expects a DataFrame" names the wrong problem.
    """
    try:
        nw.from_native(data, eager_only=True)
    except nw.exceptions.DuplicateError as error:
        raise DataError(
            f"the frame repeats a column label ({error}). Each role names one column, so "
            "rename or drop the repeated columns first."
        ) from None
    except TypeError:
        pass
    try:
        lazy = not isinstance(data, np.ndarray) and isinstance(nw.from_native(data), nw.LazyFrame)
    except (TypeError, ValueError):
        lazy = False
    if lazy:
        raise DataError(
            "this is a lazy frame, and the data are read eagerly: call .collect() on it first."
        )
    raise DataError(
        "from_frame expects a pandas or polars DataFrame or a pyarrow Table.",
        reason=RefusalReason.API_REDIRECTION,
        alternative="Use CausalData.from_arrays for numpy input.",
    )


def _label_list(value: Any) -> list[Any]:
    """The labels a role argument names: one label, a sequence of them, or none."""
    if value is None:
        return []
    if isinstance(value, str) or not isinstance(value, Iterable):
        return [value]
    return list(value)


def _require_string_labels(names: Iterable[Any], where: str) -> None:
    """Refuse a column label that is not a string, before any column is read.

    narwhals reads an integer key as a row position, so ``frame[0]`` is a row, not the
    column labelled ``0``; and a label turned into a string no longer names the column.
    A frame built as ``pd.DataFrame(array)`` has integer labels, so this is a likely
    input, and the fix is one line.
    """
    bad = [name for name in names if name is not None and not isinstance(name, str)]
    if bad:
        raise DataError(
            f"{where} {bad!r} are not strings. Column names are read as strings; a frame "
            "built as pd.DataFrame(array) has integer labels. Rename the columns first, for "
            "example frame.columns = frame.columns.astype(str), and name them as strings."
        )


def _reject_null_labels(frame: nw.DataFrame[Any], name: str, role: str) -> None:
    """Refuse a null in a column that will not be cast to float.

    A numeric column can carry one: :func:`~cleverly.utils.frames.column_array` casts
    it and the null arrives downstream as ``nan``, where :mod:`cleverly.data.validate`
    either rejects it with a message about *that* role or -- for the outcome -- reads it
    against ``delta``.  A non-numeric one cannot: ``to_numpy`` on a nullable or
    arrow-backed column hands back an ``object`` array carrying ``pd.NA``, and the first
    comparison made on it raises ``TypeError: boolean value of NA is ambiguous`` from
    inside numpy rather than anything a caller can act on.  A boolean column is the easy
    way to reach that, because narwhals does not count ``Boolean`` as numeric and
    ``dtype_backend="pyarrow"`` makes every such column nullable by construction.

    The branch is on the *column's* logical type, read through narwhals -- not on which
    dataframe library produced it, which stays something this package never asks.
    """
    if frame.schema[name].is_numeric() or not has_nulls(frame, name):
        return
    declaration = (
        f" A treatment missing at random is declared with {MISSING_TREATMENT_DECLARATION}."
        if role == "treatment"
        else ""
    )
    raise DataError(
        f"{role} column {name!r} contains missing values and is not numeric. "
        "Impute them, drop those rows, or encode the column yourself before "
        f"handing it to CausalData.{declaration}"
    )


def _replicate_roles(design: ReplicateDesign) -> tuple[str, ...]:
    """The columns a replicate design reads: its replicate columns and its design strata."""
    return design.columns + (() if design.strata is None else (design.strata,))


def _python_scalar(value: Any) -> Any:
    """Turn numpy scalar labels into serialisable Python values."""
    return value.item() if isinstance(value, np.generic) else value


def _codes_for_rows(
    rows: Sequence[tuple[Any, ...]],
) -> tuple[IntArray, tuple[tuple[Any, ...], ...]]:
    """Encode a finite row partition in stable first-appearance order."""
    lookup: dict[tuple[Any, ...], int] = {}
    levels: list[tuple[Any, ...]] = []
    codes = np.empty(len(rows), dtype=np.int64)
    for i, row in enumerate(rows):
        try:
            code = lookup.get(row)
        except TypeError as exc:  # an array/list-valued dataframe cell
            raise DataError("strata columns must contain scalar, hashable values") from exc
        if code is None:
            code = len(levels)
            lookup[row] = code
            levels.append(row)
        codes[i] = code
    return codes, tuple(levels)


def _encode_strata(
    frame: nw.DataFrame[Any], names: Sequence[str]
) -> tuple[IntArray | None, tuple[tuple[Any, ...], ...]]:
    """Encode the requested baseline columns without changing their covariate encoding."""
    if not names:
        return None, ()
    for name in names:
        if has_nulls(frame, name):
            raise DataError(f"strata column {name!r} contains missing values")
    columns = [frame[name].to_numpy() for name in names]
    rows = [tuple(_python_scalar(column[i]) for column in columns) for i in range(len(columns[0]))]
    codes, levels = _codes_for_rows(rows)
    if len(levels) < 2:
        raise DataError("strata= defines only one baseline stratum")
    return codes, levels


def _mechanism_covariate_names(
    declared: Sequence[str] | None,
    *,
    input_names: Sequence[str],
    retained: Sequence[str],
    source_of: dict[str, str],
    twin_of: dict[str, str],
) -> tuple[str, ...] | None:
    """Resolve a declared subset of the adjustment set to the names of the encoded design.

    Parameters
    ----------
    declared : sequence of str or None
        The caller's names, or ``None`` for no declaration.
    input_names : sequence of str
        The design columns the caller handed in, before encoding and before degenerate
        columns were dropped.
    retained : sequence of str
        The names of the encoded design, in column order.
    source_of : dict
        Each generated indicator, mapped to the column it encodes.
    twin_of : dict
        Each column dropped as an exact duplicate, mapped to the retained column it copies.

    Returns
    -------
    tuple of str or None
        The retained names the mechanism reads, in design order.  A declared column dropped
        as a duplicate is read through its twin (X147-F1): reading neither would fit the
        mechanism without information the declaration gave it.  ``None`` when there is no
        declaration or the declaration is the whole adjustment set.

    Raises
    ------
    DataError
        If a name repeats or lies outside the adjustment set.
    """
    if declared is None:
        return None
    sources = [source_of.get(name, name) for name in input_names]
    names = check_treatment_covariates(
        declared,
        [name for name in sources if name != RANDOMIZED_INTERCEPT],
        argument="treatment_covariates",
        base="covariates",
    )
    encoded = _carrying_columns(
        set(names),
        input_names=input_names,
        retained=retained,
        source_of=source_of,
        twin_of=twin_of,
    )
    adjustment = tuple(name for name in retained if name != RANDOMIZED_INTERCEPT)
    return None if encoded == adjustment else encoded


def _carrying_columns(
    chosen: Collection[str],
    *,
    input_names: Sequence[str],
    retained: Sequence[str],
    source_of: dict[str, str],
    twin_of: dict[str, str],
) -> tuple[str, ...]:
    """The retained names that carry the ``chosen`` caller names, in design order."""
    carried = {
        twin_of.get(name, name) for name in input_names if source_of.get(name, name) in chosen
    }
    return tuple(name for name in retained if name in carried)


#: The most levels a non-numeric covariate may have and still be one-hot encoded.
MAX_COVARIATE_LEVELS = 50


def _encode_covariates(
    frame: nw.DataFrame[Any], names: Sequence[str], *, order: Literal["C", "F"] = "C"
) -> tuple[FloatArray, list[str], tuple[CategoricalEncoding, ...]]:
    """Expand non-numeric covariate columns into 0/1 indicators.

    The design is written into one array of the given memory ``order``: the numeric
    columns first, then each boolean, constant or categorical column's block, in the order
    of ``names``. Nothing larger than one column's indicators is held beside it.
    :meth:`CausalData.from_frame` asks for Fortran order, the layout its covariates have
    always had, so :func:`~cleverly.data.validate.check_covariates` can keep the array
    instead of copying it; the other callers keep C order, which their learners read.
    """
    numeric: list[str] = []
    # Each non-numeric column's block: its kind, its generated names and, for a
    # categorical, the sorted levels the codes are read against.
    pending: list[tuple[str, str, list[str], np.ndarray | None]] = []
    encodings: list[CategoricalEncoding] = []

    schema = frame.schema
    for name in names:
        dtype = schema[name]
        if dtype.is_numeric():
            numeric.append(name)
            continue
        _reject_null_labels(frame, name, "covariate")
        # Read off the declared schema rather than off whatever dtype ``to_numpy`` chose.
        # The two agree for every spelling of a boolean column that reaches here -- that
        # was measured, not assumed, and ``test_a_boolean_covariate_stays_one_column_under_
        # every_spelling`` says so rather than claiming to guard a bug -- but the schema is
        # the thing actually being asked about, and not depending on narwhals' dtype
        # inference is the whole point of the cast in ``column_array``.
        if dtype == nw.Boolean:
            pending.append(("boolean", name, [name], None))
            encodings.append(
                CategoricalEncoding(
                    column=name,
                    levels=(False, True),
                    dropped_level=False,
                    generated=(name,),
                )
            )
            continue
        values = frame[name].to_numpy()
        # Levels from a hash-based ``unique`` and codes from ``searchsorted``: one sort of
        # the levels and one pass over the rows, where ``np.unique`` on the rows sorts
        # every Python object and ``values == level`` scans the rows once per level (15 s
        # against 2 s on ten such columns at a million rows, X147-F12).  The levels are
        # still sorted, so names and the dropped level do not change.
        try:
            level_array = np.sort(np.asarray(frame[name].unique().to_numpy(), dtype=values.dtype))
        except TypeError as error:
            raise DataError(
                f"covariate {name!r} holds values of more than one type (for example numbers "
                "and strings, as a CSV column with a stray entry does), so its levels have no "
                "order. Convert it to one type: a numeric dtype for a quantity, strings for "
                "categories."
            ) from error
        levels = tuple(level_array.tolist())
        if len(levels) < 2:
            # Constant, as a constant numeric column is: one zero column that
            # ``check_covariates`` drops with the same warning.
            pending.append(("constant", name, [name], None))
            continue
        if len(levels) > MAX_COVARIATE_LEVELS:
            raise DataError(
                f"covariate {name!r} is not numeric, so it is read as categorical, and it has "
                f"{len(levels)} levels (at most {MAX_COVARIATE_LEVELS} are one-hot encoded). If "
                "it holds a quantity stored as text, objects or dates, convert it to a numeric "
                "dtype. If it is a categorical with many levels, group its rare levels or "
                "encode it yourself without reading the outcome."
            )
        dropped, kept = levels[0], levels[1:]
        generated = tuple(f"{name}__{level}" for level in kept)
        pending.append(("categorical", name, list(generated), level_array))
        encodings.append(
            CategoricalEncoding(
                column=name, levels=levels, dropped_level=dropped, generated=generated
            )
        )

    if not numeric and not pending:
        raise DataError("no usable covariate columns")
    out_names = numeric + [generated for _, _, block, _ in pending for generated in block]
    out = _allocate_design(frame.shape[0], len(out_names), order)
    for j, name in enumerate(numeric):
        out[:, j] = column_array(frame, name).reshape(-1)

    collisions = sorted(name for name, count in Counter(out_names).items() if count > 1)
    if collisions:
        raise DataError(
            f"covariate names {collisions} occur twice: a categorical column's indicators are "
            "named <column>__<level>, and a covariate column already has that name. Rename "
            "one of them so each design column has its own name."
        )

    j = len(numeric)
    for kind, name, block, sorted_levels in pending:
        if kind == "boolean":
            out[:, j] = column_array(frame, name).reshape(-1)
        elif kind == "constant":
            out[:, j] = 0.0
        else:
            assert sorted_levels is not None
            codes = np.searchsorted(sorted_levels, frame[name].to_numpy())
            out[:, j : j + len(block)] = codes[:, None] == np.arange(1, len(block) + 1)
        j += len(block)
    return out, out_names, tuple(encodings)


def _allocate_design(rows: int, columns: int, order: Literal["C", "F"]) -> FloatArray:
    """The uninitialised design :func:`_encode_covariates` writes every cell of."""
    return np.empty((rows, columns), dtype=float, order=order)


def _same_level(level: Any, value: Any) -> bool:
    """Whether a requested intermediate level names the column value ``value``.

    Numbers (booleans included) compare by value, so ``1``, ``1.0`` and ``True`` name the
    same value; anything else compares by equality with the value itself.
    """
    numbers = (bool, int, float, np.bool_, np.integer, np.floating)
    if isinstance(level, numbers) and isinstance(value, numbers):
        return bool(float(level) == float(value))
    if isinstance(level, numbers) or isinstance(value, numbers):
        return False
    return bool(level == value)


def _level_text(value: Any) -> str:
    """Display text of one intermediate value: numbers in ``g`` format, else ``str``."""
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, float, np.integer, np.floating)):
        return f"{float(value):g}"
    return str(value)


def _level_repr(value: Any) -> str:
    """An intermediate value as a message names it: numbers in ``g`` format, else quoted."""
    if isinstance(value, (bool, np.bool_, int, float, np.integer, np.floating)):
        return _level_text(value)
    return repr(str(value))
