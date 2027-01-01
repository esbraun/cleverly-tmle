r"""Two-phase and case-control sampling for the point TMLE (roadmap X7).

Two designs measure the analysis variables on a sample chosen by design.

**Two-phase sampling.**  A cohort of :math:`n` units records the phase-one columns
:math:`V` on every unit, and a phase-two indicator :math:`C` marks the units whose remaining
columns were measured, with :math:`P(C = 1 \mid X) = \pi(V)`.  :math:`V` may hold the outcome,
the treatment and any adjustment column, so case-cohort and other outcome-dependent second
phases are covered.  The probability is declared (a column of the design's known
:math:`\pi`) or fitted by ``sampling_learner`` on the cohort.  The estimator is the augmented
two-phase TMLE (Hejazi, van der Laan, Janes, Gilbert and Benkeser 2021, Section 3.2.2; Rose
and van der Laan 2011, Section 3.2.1).  Its influence curve is

.. math::

    D(O) = \frac{C}{\pi(V)} D^F(X) - \Big(\frac{C}{\pi(V)} - 1\Big) G(V), \qquad
    G(V) = E[D^F(X) \mid V, C = 1],

nonzero on the rows outside phase two, where it equals :math:`G(V)`.  The fit runs a
reweighted TMLE at weights :math:`C / \pi_n`, regresses a basis of its full-data curves on
:math:`V` among phase-two rows (``phase_one_learner``), tilts the sampling probability along
:math:`(1, G)/\pi` until the sampling equations :math:`\sum_i (C_i / \pi^*_i - 1) G_i = 0` are
solved, refits the TMLE at weights :math:`C / \pi^*`, and reports the augmented curve above
(:func:`fit_two_phase`).  The variance models phase two as independent sampling given
:math:`V`; sampling without replacement is not covered by the sources.

**Case-control sampling.**  Design I samples cases and controls in counts fixed by
design, with the population prevalence :math:`q_0` known.  Design II matches each case with
:math:`J` controls on a discrete :math:`M` and needs :math:`P(Y = 1 \mid M = m)` for each
level.  The weights are those of van der Laan (2008), Definition 1.  Design I's variance
centres the curve within each outcome stratum, because the counts are fixed; design II's is
the cluster variance over the matched sets.  A design I prevalence estimated in an
independent sample adds the variance term of the paper's Appendix (:func:`fit_case_control`).

Both designs are read by the point :class:`~cleverly.TMLE` alone.  The compositions the
influence-curve construction does not cover are refused before any learner, with the texts
of :data:`DESIGN_REFUSALS`.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Final, Literal

import narwhals as nw
import numpy as np
from scipy.linalg import qr as pivoted_qr
from scipy.special import expit, logit

from .._typing import BoolArray, FloatArray, IntArray
from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from ..learners._keeping import draw, engine_fit, keeping, kept_as
from ..utils.frames import freeze_arrays

if TYPE_CHECKING:
    from ..data import CausalData
    from ..inference import ParameterEstimate
    from ._nuisance import NuisanceEstimates
    from .base import TMLEResult
    from .tmle import TMLE

__all__ = [
    "DESIGN_REFUSALS",
    "CaseControl",
    "CaseControlRecord",
    "TwoPhaseRecord",
    "TwoPhaseState",
    "fit_case_control",
    "fit_two_phase",
]

#: The roadmap row that tracks every composition the two designs do not cover yet.
ROADMAP: Final = "X7"

#: The upper bound of a fitted or tilted sampling probability on a row not declared certain.
UPPER_BOUND: Final = 1.0 - 1e-6

#: The relative tolerance of the pivoted QR that selects the basis curves and the tilt
#: columns, and of the residual check of every reported curve against the basis.
RANK_TOLERANCE: Final = 1e-10

#: The most steps the sampling tilt takes before it raises ``DataError``.  Rows clipped at the
#: lower bound slow the iteration: at 25 a third of the X7 case-cohort pilot's draws reached the
#: cap, and one in 2,000 ended unsolved; that draw solves by 50 steps, and 100 solved every one
#: of 400 draws at n = 1,000 (design review 3).
MAX_TILT_STEPS: Final = 200

_ALTERNATIVE: Final = (
    "Fit the two-phase or case-control design with the point TMLE and the admitted options: "
    "arm means and their contrasts, att, atc, or modified treatment policies, in sample or "
    "cross-fitted, with cv_evaluation=False, repeats=1 and n_bootstrap=0."
)


def _gap(condition: str, alternative: str = _ALTERNATIVE) -> Refusal:
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP, condition, alternative=alternative, roadmap=ROADMAP
    )


def _invalid(condition: str) -> Refusal:
    return Refusal(RefusalReason.INVALID_DECLARATION, condition)


#: A density-ratio route that fits a classifier on every row.
CLASSIFIER_REFUSAL: Final = _gap(
    "This density-ratio route fits its classifier on every row and has no phase-2 restriction yet."
)
#: A sampling design beside ``id=``.
CLUSTER_REFUSAL: Final = _gap(
    "Two-phase sampling of rows inside clusters is a different design: the sampling unit "
    "would be the cluster, with C constant within it and V a cluster-level record."
)
#: A case-control design beside ``cluster=``.
CASE_CONTROL_CLUSTER_REFUSAL: Final = _gap(
    "Case-control sampling inside clusters is a different design: the sampling unit would be "
    "the cluster, and the design weights q0/n1 of the cases and (1 - q0)/n0 of the controls "
    "would apply to whole clusters rather than to rows.",
    alternative=(
        "Drop cluster=. Fit the unmatched design on independent rows, or, when each case "
        "was drawn with its own controls, declare those matched sets with "
        "CaseControl(matched_set=, matched_on=, prevalence_given_match=), whose variance "
        "already treats each set as a cluster."
    ),
)
#: A replicate-weight design (``replicates=``) beside a sampling design.
REPLICATES_REFUSAL: Final = _gap(
    "A replicate-weight design beside a two-phase or case-control design is not covered: the "
    "replicate columns replicate the survey's full-sample weight, which the sampling design "
    "replaces with its own design weight, and no result read here gives the replicate "
    "variance of the augmented two-phase or case-control curve.",
    alternative=(
        "Fit the survey with replicates= and no sampling design, or the sampling design "
        "without replicates=."
    ),
)
#: An estimator other than the point TMLE.
ESTIMATOR_REFUSAL: Final = _gap(
    "The two-phase and case-control corrections need the estimator's full-data influence "
    "curve as the design weight times the curve at the tilted law, which is tested for the "
    "point TMLE only."
)
#: Regimes and ``interventions=`` beside a sampling design.
REGIME_REFUSAL: Final = _gap(
    "No identity test covers a regime or intervention curve under a sampling design: the "
    "two-phase and case-control curves are tested for the arm means, their contrasts, att, "
    "atc and the modified treatment policies of a dose only."
)
#: A vector treatment beside a two-phase design, on the density route.
VECTOR_REFUSAL: Final = _gap(
    "No identity test covers a vector treatment under a two-phase design: its joint density "
    "is fitted from component blocks that have no phase-two restriction tested yet."
)
#: A fold-targeted or weight-targeted fluctuation beside a sampling design.
TARGETING_REFUSAL: Final = _gap(
    "targeting_scheme='fold' centres the curve within folds with fold-specific shares, and "
    "target_weights=True moves the weights into the clever covariate, so neither curve is "
    "shown to be the globally normalised design weight times a curve at the tilted law.",
    alternative=(
        "Fit with targeting_scheme='pooled' and target_weights=False, the defaults, which "
        "the two-phase and case-control corrections are tested for."
    ),
)
#: A declared sampling probability below one on a row declared certain.
CERTAIN_PROBABILITY_REFUSAL: Final = _invalid(
    "A row declared certain has a declared sampling probability below 1. A unit sampled "
    "with certainty has probability 1; correct the sampling_probability= column or the "
    "certain= column."
)
#: An option whose curve is not the normalised weight times a curve at the tilted law.
OPTION_REFUSAL: Final = _gap(
    "This option's curve is not the normalised weight times a curve at the tilted law "
    "(fold-normalised weights, a median or mean over splits, or a projection), so the "
    "two-phase augmentation cannot be read off it."
)
#: The in-fit and full-refit bootstraps.
BOOTSTRAP_REFUSAL: Final = _gap(
    "The shipped bootstrap resamples rows with fixed weights; a two-phase replicate must "
    "redraw cohort units and refit the sampling model and both passes, and a case-control "
    "replicate must resample within the outcome strata or the matched sets."
)
#: ``delta=`` or ``treatment_delta=`` beside a sampling design.
SECOND_COARSENING_REFUSAL: Final = _invalid(
    "The phase-2 indicator (or the case-control design) already declares what is "
    "unrecorded. A second coarsening is not covered by the two-phase influence curve."
)
#: ``mechanism_law="sample"`` beside a sampling design.
SAMPLE_LAW_REFUSAL: Final = _invalid(
    "A two-phase or case-control fit estimates the population effect, where the declared "
    "chances hold only under mechanism_law='target'."
)
#: A nuisance learner that takes no ``sample_weight``.
SAMPLE_WEIGHT_REFUSAL: Final = _invalid(
    "A sampling design reaches the learners only through their weights: rows outside phase 2 "
    "carry weight zero and case-control rows carry the design weights, so a learner that "
    "ignores sample_weight would fit the sample as drawn."
)
#: A classifier passed as ``phase_one_learner``.
PHASE_ONE_CLASSIFIER_REFUSAL: Final = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "phase_one_learner= is a classifier. It regresses each full-data influence curve, a "
    "signed continuous target, on the phase-one columns among the phase-two rows, so it "
    "needs a regressor.",
    alternative=(
        "Pass a regressor as phase_one_learner=, such as LinearRegression(), or leave it "
        "None for the default. The classifier slot of a two-phase fit is sampling_learner=."
    ),
)
#: A sampling probability at its upper bound on a row not declared certain.
UPPER_BOUND_REFUSAL: Final = _invalid(
    "The fitted sampling probability reached 1 on rows not declared certain. Declare the "
    "certainty stratum (certain=), or check the sampling model."
)
#: A declared sampling probability of 1 on a row not declared certain.
DECLARED_ONE_REFUSAL: Final = _invalid(
    "The declared sampling probability is 1 on rows not declared certain. A unit sampled "
    "with probability 1 is sampled with certainty: pass certain= a 0/1 column equal to the "
    "rows whose sampling_probability= is 1, or correct the sampling_probability= column."
)
#: ``weights=`` beside a case-control design.
CASE_CONTROL_WEIGHTS_REFUSAL: Final = _invalid(
    "A tilt of a case-control population needs the prevalence under the tilt, which the "
    "design does not give."
)
#: A non-binary outcome, or a prevalence outside (0, 1).
BINARY_OUTCOME_REFUSAL: Final = _invalid(
    "Case-control sampling is defined by a binary outcome; the prevalence must be a known "
    "probability."
)
#: A design I without a declared prevalence.
PREVALENCE_REFUSAL: Final = _invalid(
    "The case-control sample does not identify the prevalence (van der Laan 2008, pp. 4-5). "
    "Declare the known prevalence, or one estimated in an independent sample with its "
    "standard error (prevalence_se=)."
)
#: A design II without P(Y = 1 | M = m) for every level, or with a continuous M.
MATCHED_LEVELS_REFUSAL: Final = _invalid(
    "A matched design needs P(Y = 1 | M = m) for each matching level (van der Laan 2008, "
    "pp. 4-5, Definition 1)."
)
#: A design II with ``prevalence_se`` above 0.
MATCHED_SE_REFUSAL: Final = _invalid(
    "In a matched design the weights depend on the prevalence only through a common factor "
    "that the normalisation removes, so its standard error has no first-order effect; the "
    "uncertainty that matters is in P(Y = 1 | M = m), which no read source covers. Declare "
    "P(Y = 1 | M = m) as known."
)
#: The placebo refutation of a two-phase fit whose treatment is a phase-one column.
PLACEBO_REFUSAL: Final = _gap(
    "The placebo refutation of a two-phase fit whose treatment is a phase-one column would "
    "permute a sampling variable: the permuted treatment would no longer explain the "
    "sampling, so the declared or refitted sampling probability would no longer match it "
    "unless the original treatment were kept as a sampling variable, which no adapter does.",
    alternative="The random_common_cause and subset refutations run on this fit.",
)
#: A generated-outcome refutation of a two-phase fit.
TWO_PHASE_GENERATED_REFUSAL: Final = _gap(
    "A generated outcome must be drawn on all n cohort rows while the sampling still reads "
    "the original outcome, which needs the original outcome kept as a sampling variable; no "
    "adapter does that.",
    alternative="The placebo, random_common_cause and subset refutations run on this fit.",
)
#: A generated-outcome refutation of a case-control fit.
CASE_CONTROL_GENERATED_REFUSAL: Final = _gap(
    "A generated outcome changes the case and control strata the case-control design fixed.",
    alternative="The placebo, random_common_cause and subset refutations run on this fit.",
)
#: The omitted-variable bounds and the marginal sensitivity bounds.
BOUND_REFUSAL: Final = _gap(
    "The omitted-variable bounds read nuisance R^2 and the i.i.d.-row variance of an ordinary "
    "fit, not the augmented curve of a two-phase or case-control fit.",
    alternative="The E-value and the truncation curve run on this fit.",
)

#: Every refusal of a sampling design, by the composition it refuses.
DESIGN_REFUSALS: Final[Mapping[str, Refusal]] = {
    "classifier_route": CLASSIFIER_REFUSAL,
    "cluster": CLUSTER_REFUSAL,
    "case_control_cluster": CASE_CONTROL_CLUSTER_REFUSAL,
    "replicates": REPLICATES_REFUSAL,
    "estimator": ESTIMATOR_REFUSAL,
    "regime": REGIME_REFUSAL,
    "vector": VECTOR_REFUSAL,
    "targeting": TARGETING_REFUSAL,
    "certain_probability": CERTAIN_PROBABILITY_REFUSAL,
    "option": OPTION_REFUSAL,
    "bootstrap": BOOTSTRAP_REFUSAL,
    "second_coarsening": SECOND_COARSENING_REFUSAL,
    "sample_law": SAMPLE_LAW_REFUSAL,
    "sample_weight": SAMPLE_WEIGHT_REFUSAL,
    "upper_bound": UPPER_BOUND_REFUSAL,
    "declared_one": DECLARED_ONE_REFUSAL,
    "phase_one_classifier": PHASE_ONE_CLASSIFIER_REFUSAL,
    "case_control_weights": CASE_CONTROL_WEIGHTS_REFUSAL,
    "binary_outcome": BINARY_OUTCOME_REFUSAL,
    "prevalence": PREVALENCE_REFUSAL,
    "matched_levels": MATCHED_LEVELS_REFUSAL,
    "matched_se": MATCHED_SE_REFUSAL,
    "placebo": PLACEBO_REFUSAL,
    "two_phase_generated": TWO_PHASE_GENERATED_REFUSAL,
    "case_control_generated": CASE_CONTROL_GENERATED_REFUSAL,
    "bound": BOUND_REFUSAL,
}


def _raise(refusal: Refusal) -> None:
    raise CapabilityError.from_refusal(refusal)


# --------------------------------------------------------------------------- declarations


@dataclass(frozen=True)
class CaseControl:
    """Declare a case-control sample drawn with a known prevalence.

    Design I (unmatched) draws cases and controls in counts fixed by design; it needs the
    population prevalence ``prevalence``.  Design II (matched) draws each case with ``J``
    controls that share its level of a discrete ``matched_on``; it needs ``P(Y = 1 | M = m)``
    for each level, ``prevalence_given_match``, and names the matched sets with
    ``matched_set``.  The weights are those of van der Laan (2008), Definition 1.

    Parameters
    ----------
    prevalence : float or None
        The population prevalence ``P(Y = 1)`` of design I, a known probability.  Optional in
        design II, where the normalisation removes it.
    prevalence_se : float
        The standard error of a design I prevalence estimated in an independent sample.  The
        variance then adds the term of van der Laan (2008), Appendix.  Refused above 0 in
        design II.
    matched_set : str or None
        The column that names each matched set (one case and its controls), in design II.
    matched_on : str or None
        The discrete matching column ``M`` of design II.
    prevalence_given_match : mapping of level to float, or None
        ``P(Y = 1 | M = m)`` for each level ``m`` of ``matched_on``, in design II.

    Attributes
    ----------
    design : {"unmatched", "matched"}

    See Also
    --------
    cleverly.PointTreatment : The design that takes ``case_control=``.

    Examples
    --------
    >>> from cleverly import CaseControl
    >>> CaseControl(prevalence=0.1).design
    'unmatched'
    """

    prevalence: float | None = None
    prevalence_se: float = 0.0
    matched_set: str | None = None
    matched_on: str | None = None
    prevalence_given_match: Mapping[Any, float] | None = None

    def __post_init__(self) -> None:
        matched = (self.matched_set, self.matched_on, self.prevalence_given_match)
        if any(item is not None for item in matched) and not all(
            item is not None for item in matched
        ):
            raise DataError(
                "a matched case-control design names its sets (matched_set=), the matching "
                "column (matched_on=) and P(Y = 1 | M = m) for each level "
                "(prevalence_given_match=) together"
            )
        if self.prevalence_given_match is not None:
            object.__setattr__(
                self,
                "prevalence_given_match",
                tuple(
                    (key, float(value)) for key, value in dict(self.prevalence_given_match).items()
                ),
            )
        se = float(self.prevalence_se)
        if not math.isfinite(se) or se < 0.0:
            raise DataError(f"prevalence_se must be a finite number at least 0; got {se!r}")
        object.__setattr__(self, "prevalence_se", se)
        if self.prevalence is not None:
            value = float(self.prevalence)
            if not 0.0 < value < 1.0:
                _raise(BINARY_OUTCOME_REFUSAL)
            object.__setattr__(self, "prevalence", value)
        if self.design == "matched":
            if self.prevalence_se > 0.0:
                _raise(MATCHED_SE_REFUSAL)
            for _, value in self.match_prevalences:
                if not 0.0 < value < 1.0:
                    _raise(BINARY_OUTCOME_REFUSAL)
        elif self.prevalence is None:
            _raise(PREVALENCE_REFUSAL)

    @property
    def design(self) -> Literal["unmatched", "matched"]:
        """``"matched"`` when the matched sets are declared, else ``"unmatched"``."""
        return "unmatched" if self.matched_set is None else "matched"

    @property
    def match_prevalences(self) -> tuple[tuple[Any, float], ...]:
        """``P(Y = 1 | M = m)`` as ``(level, value)`` pairs, empty in design I."""
        return tuple(self.prevalence_given_match or ())

    @property
    def columns(self) -> tuple[str, ...]:
        """The design columns, which are not adjustment covariates."""
        return tuple(name for name in (self.matched_set, self.matched_on) if name is not None)


# ------------------------------------------------------------------------------- records


@dataclass(frozen=True)
class TwoPhaseRecord:
    """The two-phase design a cohort ``CausalData`` carries.

    Parameters
    ----------
    phase_two : ndarray of bool
        ``(n,)`` the phase-two indicator :math:`C`.
    phase_one : ndarray
        ``(n, p)`` the encoded phase-one columns :math:`V`, recorded on every row.
    phase_one_names : tuple of str
        The encoded names of the columns of ``phase_one``.
    phase_one_columns : tuple of str
        The declared phase-one columns, as the caller named them.
    phase_two_name : str
        The column of :math:`C`.
    sampling_probability : ndarray or None
        ``(n,)`` the declared :math:`\\pi(V)`, or ``None`` when ``sampling_learner`` fits it.
    sampling_name : str or None
        The column of the declared probability.
    certain : ndarray of bool
        ``(n,)`` the rows sampled with certainty, all ``False`` when none is declared.
    certain_name : str or None
        The certainty column.
    filled : tuple of str
        The phase-two-only columns whose values outside phase two are fill values.
    user_weights : ndarray
        ``(n,)`` the user's probability weights beside the design, ones when none; only the
        phase-two rows are read.
    treatment_in_phase_one : bool
        Whether the treatment is a phase-one column.
    outcome_in_phase_one : bool
        Whether the outcome is a phase-one column.
    """

    phase_two: BoolArray
    phase_one: FloatArray
    phase_one_names: tuple[str, ...]
    phase_one_columns: tuple[str, ...]
    phase_two_name: str
    sampling_probability: FloatArray | None
    sampling_name: str | None
    certain: BoolArray
    certain_name: str | None
    filled: tuple[str, ...]
    user_weights: FloatArray
    treatment_in_phase_one: bool
    outcome_in_phase_one: bool

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def n_phase_two(self) -> int:
        """The phase-two rows."""
        return int(np.count_nonzero(self.phase_two))

    @property
    def route(self) -> Literal["declared", "fitted"]:
        """``"declared"`` with a declared probability, else ``"fitted"``."""
        return "declared" if self.sampling_probability is not None else "fitted"

    def subset(self, index: IntArray) -> TwoPhaseRecord:
        """The record of the rows ``index``.

        Parameters
        ----------
        index : ndarray of int
            The kept rows.

        Returns
        -------
        TwoPhaseRecord
            The record of those rows.
        """
        return replace(
            self,
            phase_two=self.phase_two[index],
            phase_one=self.phase_one[index],
            sampling_probability=(
                None if self.sampling_probability is None else self.sampling_probability[index]
            ),
            certain=self.certain[index],
            user_weights=self.user_weights[index],
        )

    def with_phase_one_column(self, values: FloatArray, name: str) -> TwoPhaseRecord:
        """The record with one more phase-one column, recorded on every row.

        Parameters
        ----------
        values : ndarray
            ``(n,)`` the column.
        name : str
            Its name.

        Returns
        -------
        TwoPhaseRecord
            The record.
        """
        column = np.asarray(values, dtype=float).reshape(-1, 1)
        return replace(
            self,
            phase_one=np.hstack([self.phase_one, column]),
            phase_one_names=(*self.phase_one_names, name),
            phase_one_columns=(*self.phase_one_columns, name),
        )

    def columns(self) -> dict[str, FloatArray]:
        """The design columns, as :meth:`~cleverly.data.CausalData.to_frame` writes them.

        Returns
        -------
        dict of str to ndarray
            The phase-two indicator, and the declared probability and certainty columns.
        """
        out = {self.phase_two_name: self.phase_two.astype(float)}
        if self.sampling_probability is not None and self.sampling_name is not None:
            out[self.sampling_name] = self.sampling_probability
        if self.certain_name is not None:
            out[self.certain_name] = self.certain.astype(float)
        return out


@dataclass(frozen=True)
class CaseControlRecord:
    """The case-control design a ``CausalData`` carries.

    Parameters
    ----------
    declaration : CaseControl
        The design as declared.
    matched_on : ndarray or None
        ``(n,)`` the level code of ``matched_on`` on each row, in design II.
    match_prevalence : ndarray or None
        ``(n,)`` ``P(Y = 1 | M = m)`` at each row's level, in design II.
    """

    declaration: CaseControl
    matched_on: FloatArray | None = None
    match_prevalence: FloatArray | None = None

    def __post_init__(self) -> None:
        freeze_arrays(self)

    @property
    def design(self) -> Literal["unmatched", "matched"]:
        """The declaration's design."""
        return self.declaration.design

    @property
    def prevalence(self) -> float | None:
        """The declared prevalence."""
        return self.declaration.prevalence

    @property
    def prevalence_se(self) -> float:
        """The declared prevalence's standard error."""
        return self.declaration.prevalence_se

    def subset(self, index: IntArray) -> CaseControlRecord:
        """The record of the rows ``index``.

        Parameters
        ----------
        index : ndarray of int
            The kept rows.

        Returns
        -------
        CaseControlRecord
            The record of those rows.
        """
        return replace(
            self,
            matched_on=None if self.matched_on is None else self.matched_on[index],
            match_prevalence=(
                None if self.match_prevalence is None else self.match_prevalence[index]
            ),
        )

    def weights(self, outcome: FloatArray, sets: IntArray | None) -> FloatArray:
        """The design weights, mean one, of van der Laan (2008), Definition 1.

        Design I weights a case ``n q0 / n1`` and a control ``n (1 - q0) / n0``.  Design II
        weights a case 1 and a control of set ``s`` with ``J_s`` controls
        :math:`(1 - q(m)) / (q(m) J_s)`, :math:`q(m) = P(Y = 1 \\mid M = m)`; the common factor
        :math:`q_0` cancels under the normalisation.

        Parameters
        ----------
        outcome : ndarray
            ``(n,)`` the 0/1 outcome.
        sets : ndarray of int or None
            ``(n,)`` the matched-set codes, in design II.

        Returns
        -------
        ndarray
            ``(n,)`` the weights, mean one.
        """
        case = np.asarray(outcome, dtype=float) == 1.0
        n = case.size
        if self.design == "unmatched":
            q0 = float(self.prevalence)  # type: ignore[arg-type]
            n1 = int(case.sum())
            n0 = n - n1
            if n1 == 0 or n0 == 0:
                raise DataError("a case-control sample needs at least one case and one control")
            weights = np.where(case, n * q0 / n1, n * (1.0 - q0) / n0)
        else:
            assert sets is not None and self.match_prevalence is not None
            controls = np.bincount(sets, weights=(~case).astype(float))
            q = self.match_prevalence
            weights = np.where(case, 1.0, (1.0 - q) / (q * controls[sets]))
        return np.asarray(weights * (n / weights.sum()), dtype=float)


# ---------------------------------------------------------------------- data preparation


def check_design_declaration(
    *,
    phase_two: str | None,
    phase_one: Sequence[str],
    sampling_probability: str | None,
    certain: str | None,
    case_control: CaseControl | None,
    cluster: str | None,
    delta: str | None,
    treatment_delta: str | None,
    weights: str | None,
    mechanism_law: str | None,
    roles: Sequence[str],
) -> None:
    """Refuse a malformed or unsupported sampling-design declaration, before any data read.

    :class:`~cleverly.PointTreatment` and :meth:`cleverly.TMLE.fit` call it with their
    declarations.

    Parameters
    ----------
    phase_two : str or None
        The phase-two indicator column.
    phase_one : sequence of str
        The phase-one columns.
    sampling_probability : str or None
        The declared sampling probability column.
    certain : str or None
        The certainty column.
    case_control : CaseControl or None
        The case-control design.
    cluster : str or None
        The declared cluster column.
    delta : str or None
        The outcome observation indicator.
    treatment_delta : str or None
        The treatment observation indicator.
    weights : str or None
        The user's probability weights.
    mechanism_law : str or None
        How declared treatment probabilities are read.
    roles : sequence of str
        The outcome, treatment and adjustment columns.

    Raises
    ------
    DataError
        On a malformed declaration.
    CapabilityError
        On a composition the designs refuse.
    """
    if phase_two is None and (tuple(phase_one) or sampling_probability or certain):
        raise DataError(
            "phase_one=, sampling_probability= and certain= describe a two-phase design, "
            "which phase_two= declares; declare the phase-two indicator, or drop them"
        )
    if phase_two is None and case_control is None:
        return
    if phase_two is not None and case_control is not None:
        raise DataError(
            "phase_two= and case_control= declare two different sampling designs; declare one"
        )
    if case_control is not None and not isinstance(case_control, CaseControl):
        raise DataError(f"case_control= takes a CaseControl declaration; got {case_control!r}")
    if cluster is not None:
        _raise(CLUSTER_REFUSAL if phase_two is not None else CASE_CONTROL_CLUSTER_REFUSAL)
    if delta is not None or treatment_delta is not None:
        _raise(SECOND_COARSENING_REFUSAL)
    if mechanism_law == "sample":
        _raise(SAMPLE_LAW_REFUSAL)
    if case_control is not None and weights is not None:
        _raise(CASE_CONTROL_WEIGHTS_REFUSAL)
    design_columns = (
        (phase_two, sampling_probability, certain) if phase_two else case_control.columns  # type: ignore[union-attr]
    )
    clash = sorted({name for name in design_columns if name} & set(roles))
    if phase_two is not None and phase_two in roles:
        clash = sorted(set(clash) | {phase_two})
    if case_control is not None:
        clash = [name for name in clash if name != case_control.matched_on]
    if clash:
        hint = (
            " For a case-cohort study whose cases are certain, copy the outcome into a "
            "separate 0/1 column, list it in phase_one= and pass it as certain=."
            if certain is not None and certain in clash
            else ""
        )
        raise DataError(
            f"the design columns {clash} are also outcome, treatment or adjustment columns; a "
            "design column describes the sampling and is not analysed." + hint
        )
    if len(set(phase_one)) != len(tuple(phase_one)):
        raise DataError(f"phase_one= contains duplicate columns: {list(phase_one)}")


def _indicator(frame: nw.DataFrame[Any], name: str, role: str) -> BoolArray:
    """A 0/1 column with no missing value, as booleans."""
    from ..utils.frames import column_array, has_nulls

    if has_nulls(frame, name):
        raise DataError(f"the {role} column {name!r} has missing values")
    values = column_array(frame, name)
    if not np.all(np.isin(values, (0.0, 1.0))):
        raise DataError(f"the {role} column {name!r} must hold 0 and 1 only")
    return np.asarray(values == 1.0, dtype=bool)


def _missing(frame: nw.DataFrame[Any], name: str) -> BoolArray:
    """Which rows of column ``name`` are missing: null, or NaN in a float column."""
    series = frame[name]
    missing = np.asarray(series.is_null().to_numpy(), dtype=bool)
    if series.dtype.is_float():
        missing = missing | np.asarray(series.is_nan().fill_null(True).to_numpy(), dtype=bool)
    return missing


def _fill_value(values: np.ndarray, numeric: bool) -> Any:
    """The fixed value a phase-two-only column takes outside phase two.

    The column's lower phase-two median for a numeric column, which is a recorded value (so
    a treatment column keeps a declared arm), and its first level for a categorical one.  The
    learners never see those rows, so the value cannot move a fit; a test swaps this function
    to show it (``T-A7``).

    Parameters
    ----------
    values : ndarray
        The column's phase-two values.
    numeric : bool
        Whether the column is numeric.

    Returns
    -------
    Any
        The fill value.
    """
    if numeric:
        ordered = np.sort(np.asarray(values, dtype=float))
        return float(ordered[(ordered.size - 1) // 2])
    return sorted(np.unique(np.asarray(values, dtype=object)).tolist(), key=str)[0]


def prepare_two_phase(
    data: Any,
    *,
    outcome: str,
    treatment: Sequence[str],
    roles: Sequence[str],
    weights: str | None,
    phase_two: str,
    phase_one: Sequence[str],
    sampling_probability: str | None,
    certain: str | None,
    build: Callable[[Any], CausalData],
) -> CausalData:
    """Build the cohort ``CausalData`` of a two-phase design.

    The phase-two-only columns (``roles`` outside ``phase_one``) may be missing where
    :math:`C = 0`.  Each is filled there with :func:`_fill_value`, the data is built by
    ``build`` from the filled frame, and the :class:`TwoPhaseRecord` is attached.  The
    weights are :math:`C w / \\pi`, with :math:`\\pi` the declared probability, or one when the
    fit estimates it.

    Parameters
    ----------
    data : dataframe
        The cohort, one row per unit.
    outcome : str
        The outcome column.
    treatment : sequence of str
        The treatment columns.
    roles : sequence of str
        Every column the analysis reads: outcome, treatment, adjustment and weights.
    weights : str or None
        The user's probability weights beside the design.
    phase_two : str
        The 0/1 phase-two indicator.
    phase_one : sequence of str
        The columns recorded on every row.
    sampling_probability : str or None
        The declared sampling probability column.
    certain : str or None
        The 0/1 column of the rows sampled with certainty.
    build : callable
        Builds the ``CausalData`` from a native frame.

    Returns
    -------
    CausalData
        The cohort data with its record.

    Raises
    ------
    DataError
        On malformed design columns or a missing value the design does not admit.
    """
    from ..data.causal_data import _encode_covariates
    from ..data.known_mechanism import refuse_ambiguous_weighted_declaration
    from ..utils.frames import as_frame, column_array

    frame = as_frame(data)
    columns = list(frame.columns)
    phase_one = tuple(phase_one)
    named = [phase_two, *phase_one, *(name for name in (sampling_probability, certain) if name)]
    absent = [name for name in named if name not in columns]
    if absent:
        raise DataError(f"design columns not found in the frame: {absent}; available: {columns}")
    selected = _indicator(frame, phase_two, "phase-two")
    if not selected.any():
        raise DataError(f"the phase-two column {phase_two!r} marks no row")
    for name in phase_one:
        if _missing(frame, name).any():
            raise DataError(
                f"the phase-one column {name!r} has missing values; a phase-one column is "
                "recorded on every row of the cohort"
            )
    n = len(selected)
    declared: FloatArray | None = None
    if sampling_probability is not None:
        if _missing(frame, sampling_probability).any():
            raise DataError(
                f"the sampling probability column {sampling_probability!r} has missing values"
            )
        declared = column_array(frame, sampling_probability)
        if not np.all((declared > 0.0) & (declared <= 1.0)):
            raise DataError(
                f"the sampling probability column {sampling_probability!r} must lie in (0, 1]"
            )
    sure = np.zeros(n, dtype=bool)
    if certain is not None:
        sure = _indicator(frame, certain, "certainty")
        derived = declared is not None and np.array_equal(sure, declared == 1.0)
        if certain not in phase_one and not derived:
            raise DataError(
                f"the certainty column {certain!r} must be a function of the phase-one "
                "columns: name it in phase_one=, or declare it equal to the rows whose "
                "sampling probability is 1"
            )
        if np.any(sure & ~selected):
            raise DataError(
                f"rows declared certain by {certain!r} have {phase_two!r} = 0; a unit sampled "
                "with certainty is in phase two"
            )
    if declared is not None and np.any((declared == 1.0) & ~sure):
        _raise(DECLARED_ONE_REFUSAL)
    if declared is not None and np.any(sure & (declared < 1.0)):
        _raise(CERTAIN_PROBABILITY_REFUSAL)
    phase_two_only = [name for name in dict.fromkeys(roles) if name not in phase_one]
    holes = [name for name in phase_two_only if (_missing(frame, name) & selected).any()]
    if holes:
        raise DataError(
            f"the columns {holes} have missing values on phase-two rows; every analysis "
            "column is recorded on the phase-two rows"
        )
    filled = frame
    for name in phase_two_only:
        numeric = bool(frame.schema[name].is_numeric())
        values = frame[name].to_numpy()
        fill = _fill_value(values[selected], numeric)
        out = np.array(values, dtype=float if numeric else object, copy=True)
        out[~selected] = fill
        filled = filled.with_columns(nw.new_series(name, out, backend=frame.implementation))
    built = build(filled.to_native())
    if phase_one:
        matrix, names, _ = _encode_covariates(frame, phase_one)
    else:
        matrix, names = np.zeros((n, 1)), ["phase_one_intercept"]
    user = np.ones(n) if weights is None else np.asarray(column_array(filled, weights))
    user = np.where(selected, user, 0.0)
    user = user * (selected.sum() / user.sum())
    record = TwoPhaseRecord(
        phase_two=selected,
        phase_one=np.asarray(matrix, dtype=float),
        phase_one_names=tuple(names),
        phase_one_columns=phase_one,
        phase_two_name=phase_two,
        sampling_probability=declared,
        sampling_name=sampling_probability,
        certain=sure,
        certain_name=certain,
        filled=tuple(phase_two_only),
        user_weights=user,
        treatment_in_phase_one=any(name in phase_one for name in treatment),
        outcome_in_phase_one=outcome in phase_one,
    )
    pass_weights = selected * user / (1.0 if declared is None else declared)
    prepared = replace(built.with_weights(pass_weights, estimated=False), two_phase=record)
    refuse_ambiguous_weighted_declaration(prepared.known_treatment, prepared.weights)
    return prepared


def prepare_case_control(
    data: Any,
    *,
    design: CaseControl,
    build: Callable[[Any, str | None], CausalData],
) -> CausalData:
    """Build the ``CausalData`` of a case-control sample, with the design's weights.

    Parameters
    ----------
    data : dataframe
        The cases and controls.
    design : CaseControl
        The declaration.
    build : callable
        Builds the ``CausalData`` from a native frame and the cluster column, which is the
        matched-set column in design II.

    Returns
    -------
    CausalData
        The data with the design weights and its record.

    Raises
    ------
    DataError
        On a malformed matched design.
    CapabilityError
        On a non-binary outcome, or a design II without a prevalence for an observed level.
    """
    from ..utils.frames import as_frame

    frame = as_frame(data)
    columns = list(frame.columns)
    absent = [name for name in design.columns if name not in columns]
    if absent:
        raise DataError(f"design columns not found in the frame: {absent}; available: {columns}")
    built = build(frame.to_native(), design.matched_set)
    outcome = np.asarray(built.outcome, dtype=float)
    if built.family != "binomial" or not np.all(np.isin(outcome, (0.0, 1.0))):
        _raise(BINARY_OUTCOME_REFUSAL)
    case = outcome == 1.0
    record = CaseControlRecord(design)
    if design.design == "matched":
        assert design.matched_on is not None and built.cluster is not None
        raw = frame[design.matched_on].to_numpy()
        if frame.schema[design.matched_on].is_float():
            values = np.asarray(raw, dtype=float)
            if not np.all(np.isfinite(values)) or np.any(values != np.round(values)):
                _raise(MATCHED_LEVELS_REFUSAL)
        mapping = dict(design.match_prevalences)
        observed = list(dict.fromkeys(raw.tolist()))
        lookup = {_python(key): value for key, value in mapping.items()}
        if any(_python(level) not in lookup for level in observed):
            _raise(MATCHED_LEVELS_REFUSAL)
        sets = built.cluster
        n_sets = int(sets.max()) + 1
        cases = np.bincount(sets, weights=case.astype(float), minlength=n_sets)
        controls = np.bincount(sets, weights=(~case).astype(float), minlength=n_sets)
        if np.any(cases != 1.0) or np.any(controls < 1.0):
            raise DataError(
                f"every matched set of {design.matched_set!r} holds one case and at least one "
                "control"
            )
        levels = {level: code for code, level in enumerate(observed)}
        codes = np.array([levels[level] for level in raw.tolist()], dtype=float)
        first = np.full(n_sets, np.nan)
        first[sets[::-1]] = codes[::-1]
        if np.any(first[sets] != codes):
            raise DataError(f"the rows of a matched set share their level of {design.matched_on!r}")
        prevalence = np.array([lookup[_python(level)] for level in raw.tolist()], dtype=float)
        record = CaseControlRecord(design, matched_on=codes, match_prevalence=prevalence)
    weights = record.weights(outcome, built.cluster)
    return replace(built.with_weights(weights, estimated=False), case_control=record)


def _python(value: Any) -> Any:
    """A numpy scalar as the Python value a mapping key compares equal to."""
    return value.item() if isinstance(value, np.generic) else value


# ------------------------------------------------------------------- estimator refusals


def _sampling_design_refusal(
    data: CausalData,
    *,
    ordinary: bool,
    estimands: Sequence[str],
    axis: str = "arm",
    estimator: Any = None,
) -> Refusal | None:
    """Check the study axis or the engine's full configuration, in preflight order."""
    if data.two_phase is None and data.case_control is None:
        return None
    from .tmle import _NATURAL_COURSE_NAMES

    if not ordinary:
        return ESTIMATOR_REFUSAL
    if data.replicates is not None:
        # The replicate PSU groups are the data's clusters, so this comes before the cluster
        # refusal, which would misname the declaration (X2).
        return REPLICATES_REFUSAL
    matched = data.case_control is not None and data.case_control.design == "matched"
    if data.cluster is not None and not matched:
        return CLUSTER_REFUSAL if data.two_phase is not None else CASE_CONTROL_CLUSTER_REFUSAL
    if (
        data.delta_name is not None
        or data.has_missing_outcome
        or data.treatment_observed is not None
    ):
        return SECOND_COARSENING_REFUSAL
    known = data.known_treatment
    if known is not None and known.law == "sample":
        return SAMPLE_LAW_REFUSAL
    if estimator is not None and estimator.n_bootstrap:
        return BOOTSTRAP_REFUSAL
    if (
        (
            estimator is not None
            and (
                estimator.cv_evaluation
                or estimator.repeats != 1
                or estimator.learned_rule is not None
                or estimator.natural_course is not None
                or estimator.msm is not None
                or estimator.incremental
                or estimator.effect_modification is not None
                or estimator.conditional_form != "arm_mean"
            )
        )
        or axis in ("learned_rule", "msm", "ipsi", "effect_modification")
        or data.has_strata
        or data.has_intermediate
        or bool(_NATURAL_COURSE_NAMES & set(estimands))
    ):
        return OPTION_REFUSAL
    if axis == "regime" or (estimator is not None and estimator.interventions):
        return REGIME_REFUSAL
    if estimator is not None and (
        estimator.targeting_scheme != "pooled" or estimator.target_weights
    ):
        return TARGETING_REFUSAL
    if data.two_phase is not None:
        route = None
        if estimator is not None:
            route = estimator.ratio if estimator.ratio is not None else estimator._route
        if data.treatment_kind == "vector" or data.is_vector_treatment:
            return CLASSIFIER_REFUSAL if route == "classifier" else VECTOR_REFUSAL
        if (
            estimator is not None
            and estimator.policies
            and not data.is_continuous_treatment
            and route == "classifier"
        ):
            return CLASSIFIER_REFUSAL
    return None


def design_refusal(
    estimator: Any, data: CausalData, estimands: Sequence[str] = ()
) -> Refusal | None:
    """The first refusal a sampling-design fit of ``estimator`` on ``data`` meets.

    Every rule reads the configuration and the declarations alone, so the fit and the
    planner preview (:meth:`~cleverly.TMLE._planned_fits`) raise the same refusal before any
    learner.

    Parameters
    ----------
    estimator : Any
        The estimator.
    data : CausalData
        The prepared data.
    estimands : sequence of str
        The resolved targets, when known.

    Returns
    -------
    Refusal or None
        The refusal, or ``None`` when the fit is admitted or ``data`` declares no design.
    """
    if data.two_phase is None and data.case_control is None:
        return None
    from ..learners._fitting import supports_sample_weight
    from .tmle import TMLE

    refusal = _sampling_design_refusal(
        data,
        ordinary=type(estimator) is TMLE,
        estimands=estimands,
        estimator=estimator,
    )
    if refusal:
        return refusal
    for learner in (estimator.outcome_learner, estimator.treatment_learner):
        if learner is not None and not supports_sample_weight(learner):
            return SAMPLE_WEIGHT_REFUSAL
    if data.two_phase is not None and _is_classifier(estimator.phase_one_learner):
        return PHASE_ONE_CLASSIFIER_REFUSAL
    return None


def _is_classifier(learner: Any) -> bool:
    """Whether an explicitly passed learner predicts classes."""
    from ..learners._fitting import estimator_type

    if learner is None or isinstance(learner, str):
        return False
    if getattr(learner, "task", None) == "classification":
        return True
    return estimator_type(learner) == "classifier"


def refuse_design(estimator: Any, data: CausalData, estimands: Sequence[str] = ()) -> None:
    """Raise :func:`design_refusal`'s refusal, if any.

    Parameters
    ----------
    estimator : Any
        The estimator.
    data : CausalData
        The prepared data.
    estimands : sequence of str
        The resolved targets, when known.

    Raises
    ------
    CapabilityError
        With the refusal's record.
    """
    refusal = design_refusal(estimator, data, estimands)
    if refusal is not None:
        _raise(refusal)


def refuse_design_estimator(data: Any) -> None:
    """Refuse a sampling design for an estimator other than the point TMLE.

    :class:`~cleverly.estimators.dose_response.DoseResponseTMLE` and
    :class:`~cleverly.estimators.ep.EPEstimator` call it on their prepared data.

    Parameters
    ----------
    data : Any
        The prepared data.

    Raises
    ------
    CapabilityError
        With :data:`ESTIMATOR_REFUSAL` when ``data`` declares a design.
    """
    if getattr(data, "two_phase", None) is not None or getattr(data, "case_control", None):
        _raise(ESTIMATOR_REFUSAL)


# ------------------------------------------------------------------- the two-phase engine


@dataclass(frozen=True)
class TwoPhaseState:
    """What a two-phase fit holds to retarget its second pass and re-augment the curves.

    Carried on the second pass's :attr:`~cleverly.estimators._nuisance.NuisanceEstimates.design`,
    so :meth:`cleverly.TMLE.retarget` (the truncation curve, the E-value's derived risk
    ratio) rebuilds the reported curves with the fit's :math:`G_n` and :math:`\\pi^*`.

    Parameters
    ----------
    estimands : tuple of str
        The fit's resolved targets, every one of which a retarget recomputes.
    basis : tuple of tuple
        The basis curves, as ``(estimate name, component index or None)``.
    phase_one_fit : ndarray
        ``(n, J)`` :math:`G_{n,j}` for each basis curve, on every row.
    sampling : ndarray
        ``(n,)`` the tilted sampling probability :math:`\\pi^*`.
    phase_two : ndarray of bool
        ``(n,)`` the phase-two indicator.
    initial : ndarray
        ``(n,)`` the bounded sampling probability :math:`\\pi_n` before the tilt.
    certain : ndarray of bool
        ``(n,)`` the rows declared certain.
    targets : ndarray
        ``(n, J)`` the first pass's full-data basis curves that :math:`G_{n,j}` regressed,
        zero off phase two.
    sampling_diagnostics : Any
        The sampling learner's cross-fit diagnostics, ``None`` when the probability was
        declared.
    """

    estimands: tuple[str, ...]
    basis: tuple[tuple[str, int | None], ...]
    phase_one_fit: FloatArray
    sampling: FloatArray
    phase_two: BoolArray
    initial: FloatArray
    certain: BoolArray
    targets: FloatArray
    sampling_diagnostics: Any = None


def sampling_lower_bound(estimator: Any, n: int) -> float:
    """The lower bound of the sampling probability, ``5 / (sqrt(n) log n)`` by default.

    Parameters
    ----------
    estimator : Any
        The estimator, which may declare ``sampling_bounds``.
    n : int
        The cohort size.

    Returns
    -------
    float
        The bound.
    """
    declared = getattr(estimator, "sampling_bounds", None)
    if declared is not None:
        return float(declared)
    return float(5.0 / (math.sqrt(n) * math.log(n)))


def _design_engine(estimator: TMLE, folds: Any, seed: int) -> TMLE:
    """A copy of ``estimator`` that fits one pass: no dispatch, on the cohort's folds."""
    engine = copy.copy(estimator)
    engine._design_pass = True
    engine._frozen_folds = (folds,)
    engine._frozen_seeds = (int(seed),)
    return engine


@contextmanager
def _as_engine(engine: TMLE, scope: str | None = None) -> Iterator[None]:
    """Run a design pass of ``engine`` as an engine fit of the estimator that copied it.

    Under ``keep_learners=True`` the pass's learners are the outer estimator's and are filed
    into its draw, under ``scope`` when given (:func:`~cleverly.learners._keeping.engine_fit`).
    At the default this does nothing.
    """
    with engine_fit(scope), keeping(engine, False):
        yield


def cohort_folds(estimator: TMLE, data: CausalData) -> tuple[Any, int]:
    """The one fold partition of the cohort, stratified by :math:`C` alone, and its seed.

    Every nuisance of a two-phase fit reads it: both passes, the sampling model and
    :math:`G_n`.  A refit that passes ``frozen_folds`` keeps its folds.

    Parameters
    ----------
    estimator : TMLE
        The estimator.
    data : CausalData
        The cohort data.

    Returns
    -------
    tuple
        The :class:`~cleverly.learners.Folds` and the seed.
    """
    from ..learners import Folds, make_folds
    from ..learners.crossfit import _fresh_seed

    plan = estimator.crossfit_plan(data)
    seeds = tuple(_fresh_seed() if seed is None else seed for seed in plan.seeds())
    if estimator._frozen_seeds is not None:
        seeds = tuple(estimator._frozen_seeds)
    seed = int(seeds[0])
    if estimator._frozen_folds is not None:
        folds = estimator._frozen_folds[0]
        if folds.n != data.n:
            raise DataError("frozen_folds must hold one split of the refit's rows")
        estimator._refuse_few_folds(data, (folds,))
        return folds, seed
    if not plan.cross_fit:
        return Folds.single(data.n), seed
    if estimator.split_plan is not None:
        from ..learners.split_plan import data_fingerprint

        estimator.split_plan.verify(n=data.n, cluster=None)
        planned = estimator.split_plan.validate(
            n=data.n,
            cluster=None,
            treatment=None,
            stratify=None,
            source_fingerprint=data_fingerprint(data),
        )
        estimator._refuse_few_folds(data, planned)
        return planned[0], seed
    stratify = data.two_phase.phase_two.astype(float)
    folds = make_folds(data.n, plan.n_folds, stratify=stratify, random_state=seed)
    estimator._refuse_few_folds(data, (folds,))
    return folds, seed


def _fit_sampling(
    estimator: TMLE, record: TwoPhaseRecord, folds: Any, seed: int
) -> tuple[FloatArray, Any]:
    """The fitted sampling probability on every row, from ``sampling_learner``.

    Fitted on the rows not declared certain, out of fold, with the phase-one columns that
    are constant among those rows dropped (in a case-cohort study, the outcome).
    """
    from ..learners.super_learner import resolve_learner
    from ._nuisance import cross_fit_predictions

    free = ~record.certain
    design = record.phase_one
    keep = [j for j in range(design.shape[1]) if np.ptp(design[free, j]) > 0.0]
    matrix = design[:, keep] if keep else np.zeros((design.shape[0], 1))
    learner = resolve_learner(
        estimator.sampling_learner,
        task="classification",
        n_folds=estimator.learner_folds,
        random_state=seed,
    )
    with kept_as(nuisance="sampling", role="sampling_learner"):
        predictions, diagnostics = cross_fit_predictions(
            learner,
            matrix,
            record.phase_two.astype(float),
            np.ones(design.shape[0]),
            folds,
            task="classification",
            predict_designs={"pi": matrix},
            fit_mask=free,
            clip=(0.0, 1.0),
            n_jobs=estimator.n_jobs,
            # Each cohort row is the unit a design share thins (X130 Part D, 1.2.7).
            units=np.arange(design.shape[0], dtype=np.int64),
        )
    return np.asarray(predictions["pi"], dtype=float), diagnostics


def _fit_phase_one(
    estimator: TMLE, record: TwoPhaseRecord, targets: FloatArray, folds: Any, seed: int
) -> tuple[FloatArray, tuple[float, ...]]:
    """:math:`G_{n,j}`, each basis curve regressed on :math:`V` among phase-two rows not certain.

    Unweighted and out of fold, predicted on every row, with its out-of-fold :math:`R^2`.
    """
    from ..learners.super_learner import resolve_learner
    from ._nuisance import cross_fit_predictions

    n, count = targets.shape
    mask = record.phase_two & ~record.certain
    out = np.zeros((n, count))
    r2: list[float] = []
    if not mask.any():
        return out, tuple(float("nan") for _ in range(count))
    learner = resolve_learner(
        estimator.phase_one_learner,
        task="regression",
        n_folds=estimator.learner_folds,
        random_state=seed,
    )
    for j in range(count):
        with kept_as(nuisance="phase_one", role="phase_one_learner", term=j):
            predictions, _ = cross_fit_predictions(
                learner,
                record.phase_one,
                targets[:, j],
                np.ones(n),
                folds,
                task="regression",
                predict_designs={"g": record.phase_one},
                fit_mask=mask,
                n_jobs=estimator.n_jobs,
                units=np.arange(n, dtype=np.int64),
            )
        out[:, j] = predictions["g"]
        y = targets[mask, j]
        total = float(np.sum((y - y.mean()) ** 2))
        resid = float(np.sum((y - out[mask, j]) ** 2))
        r2.append(1.0 - resid / total if total > 0.0 else float("nan"))
    return out, tuple(r2)


def _entries(estimates: Mapping[str, ParameterEstimate]) -> list[tuple[str, int | None]]:
    """Every reported curve, and the arm curves of every estimate with components."""
    entries: list[tuple[str, int | None]] = []
    for name, estimate in estimates.items():
        entries.append((name, None))
        if estimate.components is not None:
            entries.extend([(name, 0), (name, 1)])
    return entries


def _curve(estimates: Mapping[str, ParameterEstimate], entry: tuple[str, int | None]) -> FloatArray:
    name, index = entry
    estimate = estimates[name]
    if index is None:
        return np.asarray(estimate.influence_curve, dtype=float)
    assert estimate.components is not None
    return np.asarray(estimate.components[index].influence_curve, dtype=float)


def _full_data(curve: FloatArray, phase_two: BoolArray, sampling: FloatArray) -> FloatArray:
    """The full-data curve :math:`\\mathrm{IC} / \\tilde s` on phase-two rows, zero elsewhere.

    :math:`\\tilde s = (C / \\pi) / \\overline{C / \\pi}` is the sampling factor of the mean-one
    weights, so a user weight beside the design stays in the recovered curve, as the chain
    rule of :mod:`cleverly.data.weighting` needs.
    """
    factor = np.where(phase_two, 1.0 / sampling, 0.0)
    factor = factor / factor.mean()
    return np.where(phase_two, curve / np.where(phase_two, factor, 1.0), 0.0)


def _select(matrix: FloatArray) -> list[int]:
    """The columns a column-pivoted QR keeps at relative tolerance :data:`RANK_TOLERANCE`."""
    if matrix.size == 0:
        return []
    _, r, pivots = pivoted_qr(matrix, mode="economic", pivoting=True)
    diagonal = np.abs(np.diag(r))
    if diagonal.size == 0 or diagonal[0] == 0.0:
        return []
    rank = int(np.count_nonzero(diagonal > RANK_TOLERANCE * diagonal[0]))
    return sorted(int(index) for index in pivots[:rank])


def _rebuilt(
    estimate: ParameterEstimate, curve: FloatArray, n: int, cluster: Any
) -> ParameterEstimate:
    """``estimate`` with ``curve``, its variance recomputed by :func:`make_estimate`."""
    from ..inference.influence import make_estimate

    if any(
        getattr(estimate, name) is not None for name in ("policy", "node", "jackknife", "switched")
    ):
        raise CapabilityError.from_refusal(OPTION_REFUSAL)
    rebuilt = make_estimate(
        estimate.name,
        estimate.psi,
        np.asarray(curve, dtype=float),
        n=n,
        cluster=cluster,
        rule_widened=estimate.rule_widened,
        scale=estimate.scale,
        alpha=estimate.alpha,
        log_psi=estimate.log_psi,
        covariance_rule=estimate.covariance_rule,
        partition=estimate.partition,
        inference=estimate.inference,
        reference_df=estimate.reference_df,
        support=estimate.support,
        bounds=estimate.bounds,
        outcome_family=estimate.outcome_family,
        skew_interval=estimate.skew_interval,
        range_interval=estimate.range_interval,
    )
    from ..inference._readings import remeasure

    return remeasure(
        estimate,
        replace(
            rebuilt,
            cautions=estimate.cautions,
            assumptions=estimate.assumptions,
            _readings=estimate._readings,
            _reading_sources=estimate._reading_sources,
            _record=estimate._record,
            _contrast=estimate._contrast,
            propensity_calibration=estimate.propensity_calibration,
            sampled_clusters=estimate.sampled_clusters,
        ),
        cluster,
    )


def _mapped(
    estimates: Mapping[str, ParameterEstimate],
    map_curve: Callable[[FloatArray], FloatArray],
    n: int,
    cluster: Any,
) -> dict[str, ParameterEstimate]:
    """Every estimate rebuilt at its mapped curve, its arms rebuilt and re-attached.

    An estimate under the arm leverage correction keeps it, at the counts of the second pass.
    """
    from ..inference.influence import with_components, with_leverage

    out: dict[str, ParameterEstimate] = {}
    for name, estimate in estimates.items():
        # The arm leverage correction reads the weights of the second pass, which carry the
        # phase-two weight, so the rebuilt estimate takes it again (X151-F5).
        rebuilt = with_leverage(
            _rebuilt(estimate, map_curve(estimate.influence_curve), n, cluster),
            estimate.leverage,
        )
        if estimate.components is not None:
            minuend, subtrahend = (
                _rebuilt(arm, map_curve(arm.influence_curve), n, cluster)
                for arm in estimate.components
            )
            rebuilt = with_components(rebuilt, minuend, subtrahend)
        out[name] = rebuilt
    from ..inference._readings import finish

    return finish(out)


def augmented(
    estimates: Mapping[str, ParameterEstimate],
    basis: Sequence[tuple[str, int | None]],
    phase_one_fit: FloatArray,
    phase_two: BoolArray,
    sampling: FloatArray,
) -> tuple[dict[str, ParameterEstimate], float]:
    """Every estimate at its augmented two-phase curve, and the largest basis residual.

    Each reported curve's full-data form is written as a linear combination of the basis
    curves on phase-two rows (least squares, checked to :data:`RANK_TOLERANCE` relative), and
    the same combination of the basis :math:`G_{n,j}` is its :math:`G_{n,k}`.  The reported
    curve is :math:`\\mathrm{IC}_k - (C / \\pi^* - 1) G_{n,k}` on every row.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The second pass's report, at weights :math:`C / \\pi^*`.
    basis : sequence of tuple
        The basis curves.
    phase_one_fit : ndarray
        ``(n, J)`` the basis :math:`G_{n,j}`.
    phase_two : ndarray of bool
        ``(n,)`` the phase-two indicator.
    sampling : ndarray
        ``(n,)`` :math:`\\pi^*`.

    Returns
    -------
    tuple
        The rebuilt report and the largest relative residual of a reported curve against
        the basis.

    Raises
    ------
    CapabilityError
        When a reported curve is not in the span of the basis.
    """
    n = phase_two.size
    matrix = (
        np.column_stack(
            [_full_data(_curve(estimates, entry), phase_two, sampling) for entry in basis]
        )
        if basis
        else np.zeros((n, 0))
    )
    rows = matrix[phase_two]
    shift = np.where(phase_two, 1.0 / sampling, 0.0) - 1.0
    worst = [0.0]

    def map_curve(curve: FloatArray) -> FloatArray:
        target = _full_data(np.asarray(curve, dtype=float), phase_two, sampling)[phase_two]
        if rows.shape[1] == 0:
            coefficients = np.zeros(0)
        else:
            coefficients = np.linalg.lstsq(rows, target, rcond=None)[0]
        residual = float(np.linalg.norm(target - rows @ coefficients))
        scale = float(np.linalg.norm(target))
        relative = residual / scale if scale > 0.0 else residual
        worst[0] = max(worst[0], relative)
        if relative > RANK_TOLERANCE:
            _raise(
                _gap(
                    "A reported curve of this two-phase fit is not a linear combination of "
                    "the basis curves, so its phase-one regression cannot be read off the "
                    "basis regressions."
                )
            )
        return np.asarray(curve, dtype=float) - shift * (phase_one_fit @ coefficients)

    return _mapped(estimates, map_curve, n, None), worst[0]


def sampling_tilt(
    phase_two: BoolArray,
    initial: FloatArray,
    phase_one_fit: FloatArray,
    free: BoolArray,
    lower: float,
    sigma: FloatArray,
) -> tuple[FloatArray, dict[str, Any]]:
    """Tilt the sampling probability until the sampling equations are solved.

    The columns :math:`(1, G_{n,1..J}) / \\pi_n` on the rows not certain are selected by
    pivoted QR, and the submodel :math:`\\operatorname{logit}\\pi_\\epsilon =
    \\operatorname{logit}\\pi + \\epsilon^\\top x / \\pi` is fitted by logistic maximum
    likelihood of :math:`C`, re-offset and re-divided at the current :math:`\\pi` each step.
    The iteration stops when every score
    :math:`n^{-1} \\sum_i (C_i - \\pi^*_i) (1, G_{n,j,i}) / \\pi^*_i` is
    below :math:`\\hat\\sigma_j / (\\sqrt n \\log n)` and a step no longer moves them, at
    most :data:`MAX_TILT_STEPS` steps.  Each iterate is bounded to
    ``[lower, UPPER_BOUND]`` on the rows not certain.

    Parameters
    ----------
    phase_two : ndarray of bool
        ``(n,)`` :math:`C`.
    initial : ndarray
        ``(n,)`` :math:`\\pi_n`, one on the certain rows.
    phase_one_fit : ndarray
        ``(n, J)`` the basis :math:`G_{n,j}`.
    free : ndarray of bool
        ``(n,)`` the rows not declared certain.
    lower : float
        The lower bound.
    sigma : ndarray
        ``(J + 1,)`` the scale of each equation: of the constant direction, then of each
        basis curve.

    Returns
    -------
    tuple
        :math:`\\pi^*` and the record of the tilt.

    Raises
    ------
    DataError
        When the equations are not solved within :data:`MAX_TILT_STEPS` steps: the iteration
        did not converge on this sample.
    """
    from ..fluctuation.iterative import _newton_logistic

    n = phase_two.size
    target = phase_two.astype(float)
    columns = np.column_stack([np.ones(n), phase_one_fit])
    selected = _select(columns[free] / initial[free, None]) if free.any() else []
    tolerance = np.maximum(np.asarray(sigma, dtype=float), 1e-300) / (math.sqrt(n) * math.log(n))
    current = initial.copy()

    def score(values: FloatArray) -> FloatArray:
        weight = np.where(free, (target - values) / values, 0.0)
        return np.asarray(weight @ columns / n, dtype=float)

    scores = score(current)
    steps = 0
    if selected:
        for steps in range(1, MAX_TILT_STEPS + 1):  # noqa: B007 - reported below
            x = columns[free][:, selected] / current[free, None]
            offset = logit(current[free])
            epsilon, _, _ = _newton_logistic(x, target[free], offset, np.ones(int(free.sum())))
            current = current.copy()
            current[free] = np.clip(expit(offset + x @ epsilon), lower, UPPER_BOUND)
            previous, scores = scores, score(current)
            solved = bool(np.all(np.abs(scores) <= tolerance))
            # Rows clipped at the lower bound slow each step, so a solved iteration keeps
            # stepping until a step no longer moves the scores, or the cap is reached.
            settled = bool(np.max(np.abs(epsilon)) <= 1e-13) or bool(
                np.all(np.abs(scores - previous) <= 1e-6 * tolerance)
            )
            if solved and settled:
                break
    at_lower = free & (current <= lower)
    if not bool(np.all(np.abs(scores) <= tolerance)):
        # An iteration that did not converge on this sample, as a Newton fit that hits its
        # cap does (``learners/parametric.py``), not a refusal of the declaration.
        clipped = int(at_lower.sum())
        cause = (
            f" {clipped} of {int(free.sum())} rows not certain are at the lower sampling "
            "bound, which slows the iteration."
            if clipped
            else ""
        )
        raise DataError(
            f"The sampling tilt did not solve its score equations in {MAX_TILT_STEPS} "
            f"steps (largest score {float(np.max(np.abs(scores / tolerance))):.3g} times "
            f"its tolerance): the iteration did not converge.{cause}"
        )
    record = {
        "steps": int(steps),
        "score": float(np.max(np.abs(scores))) if scores.size else 0.0,
        "scores": tuple(float(value) for value in scores),
        "tolerances": tuple(float(value) for value in tolerance),
        "rank": len(selected),
        "bound_share": float(at_lower.sum() / max(int(free.sum()), 1)),
    }
    return current, record


def _with_design_state(
    result: TMLEResult, state: Any, estimates: dict[str, ParameterEstimate]
) -> TMLEResult:
    """``result``'s repeat with the design state on its nuisances and its own standard errors."""
    from ._nuisance import DrawInference

    repeat = result.repeats[0]
    nuisance = replace(repeat.nuisance, design=state)
    inference = {
        name: DrawInference(status=estimate.inference, se=float(np.sqrt(estimate.variance)))
        for name, estimate in estimates.items()
    }
    return replace(result, repeats=(replace(repeat, nuisance=nuisance, inference=inference),))


def _first_pass(engine: TMLE, data: CausalData) -> TMLEResult:
    """The first pass, with its positivity warnings held back.

    The second pass refits every nuisance at :math:`\\pi^*` and warns about its own
    mechanism, which is the one the reported curves read; a first-pass warning would repeat
    it at the untilted weights.  Every other warning is passed on.
    """
    import warnings

    from ..exceptions import PositivityWarning

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        first = engine._fit_single(data, intermediate_value=None)
    for item in caught:
        if not issubclass(item.category, PositivityWarning):
            warnings.warn_explicit(item.message, item.category, item.filename, item.lineno)
    return first


def _warn_declared_moved(
    record: TwoPhaseRecord, declared: FloatArray, free: BoolArray, lower: float
) -> int:
    """Warn when the lower bound raises a declared sampling probability; return the row count.

    The clip stays: the registered two-phase study's declared arm fits through it (X151-F13).
    A declared value in ``(UPPER_BOUND, 1)`` is lowered to the fixed upper bound too, but that
    moves its weight by less than ``1e-6`` relatively, and ``sampling_bounds`` sets only the
    lower bound, so it is neither counted nor warned about. Rows in ``certain=`` are never
    bounded.
    """
    from .._warnings import warn
    from ..exceptions import PositivityWarning

    moved = free & (declared < lower)
    count = int(np.count_nonzero(moved))
    if count:
        warn(
            f"{count} of {int(np.count_nonzero(free))} rows not declared certain have a "
            f"declared sampling probability in {record.sampling_name!r} below the lower bound "
            f"{lower:.4g} (smallest {float(declared[moved].min()):.4g}). The fit raises them to "
            "the bound, which can move the estimate. Pass sampling_bounds= below the smallest "
            "declared value to keep the declaration.",
            PositivityWarning,
            stacklevel=4,
        )
    return count


def fit_two_phase(estimator: TMLE, data: CausalData) -> TMLEResult:
    """Fit the augmented two-phase TMLE on a cohort ``CausalData``.

    The steps are those of Hejazi et al. (2021), Section 3.2.2, with Rose and van der Laan
    (2011), Section 3.2.1, for a general :math:`V`:

    1. the sampling probability, declared or fitted on the cohort, bounded below by
       ``sampling_bounds`` on the rows not certain;
    2. the first pass, the point TMLE at weights :math:`C / \\pi_n`, whose curves read the
       fitted propensity (``calibrate_propensity`` applies to the second pass only);
    3. a basis of its full-data curves (pivoted QR on phase-two rows, with the arm curves of
       every estimate with components), each regressed on :math:`V` by
       ``phase_one_learner``;
    4. the sampling tilt (:func:`sampling_tilt`);
    5. the second pass at weights :math:`C / \\pi^*`, every nuisance refitted on the same
       folds;
    6. the augmented curves (:func:`augmented`), the arms re-attached and the band rebuilt.

    Every learner is fitted on the cohort's one fold partition (:func:`cohort_folds`), and
    the passes' learners see the phase-two rows only.

    Parameters
    ----------
    estimator : TMLE
        The resolved estimator.
    data : CausalData
        The cohort data, with :attr:`~cleverly.data.CausalData.two_phase`.

    Returns
    -------
    TMLEResult
        The result, whose ``data`` is the cohort at the final weights :math:`C / \\pi^*`.
    """
    from .._support import classify_point_fit
    from .tmle import score_verdict_support

    record: TwoPhaseRecord = data.two_phase
    n = data.n
    selected = record.phase_two
    indicator = selected.astype(float)
    free = ~record.certain
    folds, seed = cohort_folds(estimator, data)
    engine = _design_engine(estimator, folds, seed)
    # The first pass's curves build the sampling tilt, and so the weights of the second pass and
    # its point estimate. They read the fitted propensity: the calibrated one is for a variance.
    first_engine = copy.copy(engine)
    first_engine._calibrates_variance = False
    lower = sampling_lower_bound(estimator, n)
    sampling_diagnostics: Any = None
    # Under ``keep_learners=True`` every learner of the fit files into one draw on the
    # cohort's folds: the sampling model, the first pass (scope ``"first-pass"``), each
    # phase-one regression and the second pass, whose nuisances the result reports.
    with draw(folds, estimator):
        if record.sampling_probability is None and not free.any():
            # Every row is certain: there is no sampling model to fit.
            initial = np.ones(n)
        elif record.sampling_probability is None:
            initial, sampling_diagnostics = _fit_sampling(estimator, record, folds, seed)
            if np.any(initial[free] >= UPPER_BOUND):
                _raise(UPPER_BOUND_REFUSAL)
        else:
            initial = np.asarray(record.sampling_probability, dtype=float).copy()
        declared_moved = 0
        if record.sampling_probability is not None:
            declared_moved = _warn_declared_moved(record, initial, free, lower)
        initial = np.where(free, np.clip(initial, lower, UPPER_BOUND), 1.0)
        user = record.user_weights

        with _as_engine(first_engine, "first-pass"):
            first = _first_pass(
                first_engine, data.with_weights(indicator * user / initial, estimated=False)
            )
        entries = _entries(first.estimates)
        full = np.column_stack(
            [_full_data(_curve(first.estimates, entry), selected, initial) for entry in entries]
        )
        chosen = _select(full[selected])
        basis = tuple(entries[index] for index in chosen)
        phase_one_fit, r2 = _fit_phase_one(estimator, record, full[:, chosen], folds, seed)
        sigma = np.array(
            [float(np.std(np.where(selected, 1.0 / initial, 0.0)))]
            + [float(np.std(_curve(first.estimates, entry))) for entry in basis]
        )
        sampling, tilt = sampling_tilt(selected, initial, phase_one_fit, free, lower, sigma)

        second_data = data.with_weights(indicator * user / sampling, estimated=False)
        with _as_engine(engine):
            second = engine._fit_single(second_data, intermediate_value=None)
    estimates, residual = augmented(second.estimates, basis, phase_one_fit, selected, sampling)
    state = TwoPhaseState(
        estimands=tuple(second.config.estimands),
        basis=basis,
        phase_one_fit=phase_one_fit,
        sampling=sampling,
        phase_two=selected,
        initial=initial,
        certain=record.certain,
        targets=full[:, chosen],
        sampling_diagnostics=sampling_diagnostics,
    )
    extra = {
        "n": n,
        "n_phase_two": record.n_phase_two,
        "n_certain": int(record.certain.sum()),
        "sampling_route": record.route,
        "sampling_bounds": (lower, UPPER_BOUND),
        "tilt_steps": tilt["steps"],
        "tilt_score": tilt["score"],
        "tilt_scores": tilt["scores"],
        "tilt_tolerances": tilt["tolerances"],
        "tilt_rank": tilt["rank"],
        "sampling_range": (float(sampling[free].min()), float(sampling[free].max()))
        if free.any()
        else (1.0, 1.0),
        "bound_share": tilt["bound_share"],
        "declared_moved": declared_moved,
        "basis": basis,
        "basis_rank": len(basis),
        "basis_residual": residual,
        "phase_one_r2": dict(
            zip(
                (f"{name}" if index is None else f"{name}[{index}]" for name, index in basis),
                r2,
                strict=True,
            )
        ),
        "sampling_diagnostics": sampling_diagnostics,
        "first_pass": {name: value.psi for name, value in first.estimates.items()},
    }
    result = replace(
        second,
        estimates=estimates,
        estimator=estimator,
        simultaneous=None,
        extra={**second.extra, "two_phase": extra},
    )
    result = _with_design_state(result, state, estimates)
    classification = classify_point_fit(
        engine,
        second_data,
        tuple(second.config.estimands),
        source="two_phase.fit_two_phase",
        conditions=second.config.support_conditions,
    )
    # The design's own equations decide its label, as on an ordinary fit (X150-F6).
    result, classification = score_verdict_support(result, classification)
    return engine._with_simultaneous(result, result.repeats, classification)


def retarget_design(
    estimator: TMLE,
    data: CausalData,
    nuisance: NuisanceEstimates,
    *,
    estimands: Sequence[str],
    **options: Any,
) -> tuple[dict[str, ParameterEstimate], dict[str, Any], Any]:
    """Retarget a sampling-design fit and rebuild its curves as the fit did.

    A two-phase fit retargets its second pass at the new options for every target of the
    fit, recomputes the basis map from the retargeted curves, and re-augments with the
    held :math:`G_n` and :math:`\\pi^*`.  The sampling equations do not read ``g_bounds``, so
    both sets of equations stay solved.  A case-control fit retargets at the design weights
    and applies the stratum centring and the prevalence component
    (:func:`case_control_estimates`).  Only the names of ``estimands`` are returned.

    Parameters
    ----------
    estimator : TMLE
        The fit's estimator.
    data : CausalData
        The fit's data.
    nuisance : NuisanceEstimates
        The fit's (second pass's) nuisances.
    estimands : sequence of str
        The targets the caller reports.
    **options : Any
        The other arguments of :meth:`~cleverly.TMLE._retarget_detailed`.

    Returns
    -------
    tuple
        The estimates, the fluctuations and the fold-level report.
    """
    from ..targets import parameter_stem

    engine = copy.copy(estimator)
    engine._design_pass = True
    wanted = set(estimands)
    if data.two_phase is not None:
        state: TwoPhaseState = nuisance.design
        if state is None:
            raise ValueError("a two-phase retarget needs the nuisances of the fit's second pass")
        estimates, fluctuations, detail = engine._retarget_detailed(
            data, nuisance, estimands=state.estimands, **options
        )
        rebuilt, _ = augmented(
            estimates, state.basis, state.phase_one_fit, state.phase_two, state.sampling
        )
    else:
        estimates, fluctuations, detail = engine._retarget_detailed(
            data, nuisance, estimands=estimands, **options
        )
        rebuilt = case_control_estimates(estimates, data)
    return (
        {name: value for name, value in rebuilt.items() if parameter_stem(name) in wanted},
        fluctuations,
        detail,
    )


def plan_design(
    estimator: TMLE, data: CausalData, builder: Any, state: str, intermediate_value: Any
) -> None:
    """Count the fits of a sampling-design fit: both passes and the two design learners.

    Parameters
    ----------
    estimator : TMLE
        The estimator.
    data : CausalData
        The prepared data.
    builder : PlanBuilder
        The preview's builder.
    state : str
        The fold state.
    intermediate_value : Any
        Refused by the design; passed through.
    """
    from .._planned_fits import FitCounter
    from ..learners.super_learner import resolve_learner

    if data.case_control is not None:
        engine = copy.copy(estimator)
        engine._design_pass = True
        engine._plan_single(data, builder, state, intermediate_value)
        return
    folds, seed = cohort_folds(estimator, data)
    engine = _design_engine(estimator, folds, seed)
    estimands = engine._single_preflight(data, intermediate_value).estimands
    for _ in range(2):
        engine._plan_single(data, builder, state, intermediate_value)
    record: TwoPhaseRecord = data.two_phase
    counter = FitCounter(weights=np.ones(data.n), groups=None, seed_fixed=state == "realized")
    if record.sampling_probability is None and bool((~record.certain).any()):
        learner = resolve_learner(
            estimator.sampling_learner,
            task="classification",
            n_folds=estimator.learner_folds,
            random_state=seed,
        )
        builder.add(
            "sampling_learner",
            "sampling probability, per fold",
            type(learner).__name__,
            counter.cross(
                learner,
                record.phase_two.astype(float),
                folds,
                task="classification",
                fit_mask=~record.certain,
            ),
        )
    learner = resolve_learner(
        estimator.phase_one_learner,
        task="regression",
        n_folds=estimator.learner_folds,
        random_state=seed,
    )
    mask = record.phase_two & ~record.certain
    reported = len(estimands) + 2
    for _ in range(reported):
        builder.add(
            "phase_one_learner",
            "phase-one regression of each basis curve, per fold",
            type(learner).__name__,
            counter.cross(
                learner, np.linspace(0.0, 1.0, data.n), folds, task="regression", fit_mask=mask
            ),
            upper="one regression per basis curve, whose rank is known after the first pass",
            # The pivoted QR may keep no column (every full-data curve zero on phase two), so
            # no regression is certain before the first pass.
            min_fits=0,
        )


# ------------------------------------------------------------------ the case-control engine


def prevalence_direction(case: BoolArray) -> FloatArray:
    """The centred case indicator at unit ``ddof=1`` variance, the prevalence term's direction.

    Centred so that it is orthogonal to every stratum-centred curve and leaves each curve's
    mean, the reported score, unchanged.

    Parameters
    ----------
    case : ndarray of bool
        ``(n,)`` the case rows.

    Returns
    -------
    ndarray
        ``(n,)`` the direction :math:`u`.
    """
    direction = case.astype(float) - float(case.mean())
    return np.asarray(direction / float(np.std(direction, ddof=1)), dtype=float)


def case_control_estimates(
    estimates: Mapping[str, ParameterEstimate], data: CausalData
) -> dict[str, ParameterEstimate]:
    """The case-control curves of a report: stratum-centred, with the prevalence component.

    Design I centres each curve within its outcome stratum and restores the overall mean,
    :math:`c_i = s_{y_i}(\\mathrm{IC}_i - \\overline{\\mathrm{IC}}_{y_i})
    + \\overline{\\mathrm{IC}}` with :math:`s_y = \\sqrt{n_y / (n_y - 1)}\\sqrt{(n - 1)/n}`, so the
    library's variance is the within-stratum variance and the score is kept.
    With ``prevalence_se`` above 0 it adds :math:`\\sqrt n\\,\\sigma a_{0} u`,
    where :math:`u` is the centred case indicator at unit variance and :math:`a_0` the mean
    of the full-data curve over cases minus its mean
    over controls (van der Laan 2008, Appendix).  Design II keeps the curves: its variance is
    the cluster variance over matched sets.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report at the design weights.
    data : CausalData
        The data, with :attr:`~cleverly.data.CausalData.case_control`.

    Returns
    -------
    dict of str to ParameterEstimate
        The rebuilt report.
    """
    record: CaseControlRecord = data.case_control
    if record.design == "matched":
        return dict(estimates)
    case = np.asarray(data.outcome, dtype=float) == 1.0
    n = case.size
    n1 = int(case.sum())
    n0 = n - n1
    scale_case = math.sqrt(n1 / (n1 - 1)) * math.sqrt((n - 1) / n)
    scale_control = math.sqrt(n0 / (n0 - 1)) * math.sqrt((n - 1) / n)
    sigma = record.prevalence_se
    direction = prevalence_direction(case)
    weights = np.asarray(data.weights, dtype=float)

    def map_curve(curve: FloatArray) -> FloatArray:
        values = np.asarray(curve, dtype=float)
        mean_case = float(values[case].mean())
        mean_control = float(values[~case].mean())
        mapped = np.where(
            case, scale_case * (values - mean_case), scale_control * (values - mean_control)
        ) + float(values.mean())
        if sigma > 0.0:
            full = values / weights
            a0 = float(full[case].mean() - full[~case].mean())
            mapped = mapped + math.sqrt(n) * sigma * a0 * direction
        return mapped

    return _mapped(estimates, map_curve, n, data.cluster)


def fit_case_control(estimator: TMLE, data: CausalData) -> TMLEResult:
    """Fit the point TMLE on a case-control sample, with the case-control influence curve.

    The point estimate is the weighted TMLE at the design weights.  Each curve is then
    rebuilt by :func:`case_control_estimates`, the arms re-attached and the band rebuilt.

    Parameters
    ----------
    estimator : TMLE
        The resolved estimator.
    data : CausalData
        The data, with :attr:`~cleverly.data.CausalData.case_control`.

    Returns
    -------
    TMLEResult
        The result.
    """
    from .._support import classify_point_fit
    from .tmle import score_verdict_support

    engine = copy.copy(estimator)
    engine._design_pass = True
    with _as_engine(engine):
        fitted = engine._fit_single(data, intermediate_value=None)
    record: CaseControlRecord = data.case_control
    case = np.asarray(data.outcome, dtype=float) == 1.0
    estimates = case_control_estimates(fitted.estimates, data)
    extra = {
        "design": record.design,
        "prevalence": record.prevalence,
        "prevalence_se": record.prevalence_se,
        "n_cases": int(case.sum()),
        "n_controls": int((~case).sum()),
        "n_sets": None if data.cluster is None else int(np.unique(data.cluster).size),
    }
    result = replace(
        fitted,
        estimates=estimates,
        estimator=estimator,
        simultaneous=None,
        extra={**fitted.extra, "case_control": extra},
    )
    result = _with_design_state(result, None, estimates)
    classification = classify_point_fit(
        engine,
        data,
        tuple(fitted.config.estimands),
        source="two_phase.fit_case_control",
        conditions=fitted.config.support_conditions,
    )
    # The design's own equations decide its label, as on an ordinary fit (X150-F6).
    result, classification = score_verdict_support(result, classification)
    return engine._with_simultaneous(result, result.repeats, classification)
