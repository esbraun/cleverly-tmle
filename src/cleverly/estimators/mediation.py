r"""Cross-fitted TMLE of interventional and natural direct and indirect effects.

The building block is

.. math::

    \theta(a', a^*) = E\Big[\sum_z \int b(a', z, m, W)\, q(z \mid a', W)\,
        p(m \mid a^*, W)\, dm\Big],

with :math:`b(a, z, m, w) = E(Y \mid A = a, Z = z, M = m, W = w)` and
:math:`q(z \mid a, w) = P(Z = z \mid A = a, W = w)` (Díaz, Hejazi, Rudolph and van der Laan
2021, arXiv:1912.09936v2, section 2).  With a binary mediator-outcome confounder ``Z`` that the
treatment affects, the contrasts of :math:`\theta(1, 1)`, :math:`\theta(1, 0)` and
:math:`\theta(0, 0)` are the interventional direct effect ``ide`` :math:`= \theta(1, 0) -
\theta(0, 0)`, indirect effect ``iie`` :math:`= \theta(1, 1) - \theta(1, 0)` and total ``ite``.
``ite`` is not the average treatment effect when ``Z`` is present, because ``M`` is drawn from
:math:`p(m \mid a, W)`, which breaks its dependence on ``Z``.  With no ``Z`` and the cross-world
condition :math:`Y(a, m) \perp M(a^*) \mid W`, the same functional gives the natural effects
``nde``, ``nie`` and ``nte``, and ``nte`` is the average treatment effect.

The estimator is the cross-fitted TMLE of section 4.2 of the paper, with the counterfactual
regression of ``u`` (``u(z, W) = E[b(a', z, M, W) | A = a*, W]``) in place of the supplement's
Lemma 1, the pseudo-regressions fitted by the fold rule of
:mod:`cleverly.estimators._mediation_nuisance`, and the ``q``, ``b`` and ``v`` tilts of
:mod:`cleverly.estimators._mediation_targeting`.  Each block has its own three single-column
tilts, with the clever covariate's magnitude in the regression weight, so the rows with the
largest density ratios carry less of a tilt's information.  The three blocks share one fold draw
and one set of initial nuisances, so ``ide + iie = ite`` holds exactly and the joint covariance of
every block and effect is the covariance of their influence curves.  ``g``, ``h`` and ``r`` are
truncated below at the resolved ``g_bounds``.

Evidence: the exact-law tests ``tests/unit/test_influence_gateaux_mediation.py`` (the EIF is the
Gateaux derivative of the functional), ``tests/unit/test_remainder_mediation.py`` (the corrected
second-order remainder and the robustness table), and ``tests/unit/test_mediation_exact.py``,
``test_mediation_targeting.py`` and ``test_mediation_crossfit.py`` (the engine on the finite law,
the solved scores and the fold rule).  The registered ``mediation-static`` and
``mediation-incremental`` studies measure the configurations of :data:`MEDIATION_MEASURED`, which
read ``supported`` when cross-fitted on at least :data:`MEDIATION_MEASURED_FOLDS` folds with two
arms (:func:`mediation_support`).  Every other configuration reads ``experimental``.  Without ``Z``
that includes the static effects on the ratio scale, and every effect of a continuous outcome.

Robustness (plan X5 2.4, pinned on the finite law): the estimate is consistent when any one of
``g``, ``q``, ``h``, ``r``, ``b`` and the pseudo-regressions is wrong, and under the pairs
``g+h``, ``g+r``, ``q+h``, ``q+r``, ``h+r``, ``h+p``, ``r+p`` and ``b+p``; the pairs ``g+q``,
``g+b``, ``g+p``, ``q+b``, ``q+p``, ``h+b`` and ``r+b`` are not robust.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Final, Literal, NamedTuple

import numpy as np

from .._assessment_cache import AssessmentCache, result_cache_token
from .._cost_check import cost_checked, fit_threads, nested
from .._interval import IntervalCheckMixin
from .._planned_fits import PlanBuilder, PlannedFits, count_learner, point_shapes
from .._summary import Detail, Summary, check_detail
from .._summary._learners import learner_name
from .._support import FLOOR_ALTERNATIVE, Support, combine_support, few_event_reason
from .._typing import FloatArray
from .._warnings import FitWarning, records_fit
from .._warnings import warn as _warn
from ..data.mediation_data import MediationData
from ..exceptions import DataError, MethodConfigurationError, PositivityWarning, RefusalReason
from ..inference import ParameterEstimate
from ..inference.influence import bounded_status, constant_outcome_cells, make_estimate
from ..inference.results import (
    _DEFAULT_DIFFERENCE,
    estimate_covariance,
    estimate_curves,
    ratio_contrast,
    select_estimates,
    smooth_contrast,
)
from ..interventions import Incremental
from ..learners._fitting import refuse_classifier_outcome
from ..learners._settled import fits_a_copy
from ..learners._threads import carries_threads, check_threads_per_fit
from ..learners.crossfit import Folds
from ..learners.super_learner import resolve_learner
from ..provenance import fingerprint_array, record
from ..targets.base import _check_parameter_names
from ..utils.bounds import resolve_g_bounds
from ..utils.frames import frame_from_dict
from ..utils.text import distinct_texts
from ._mediation_nuisance import (
    Learners,
    MediationNuisance,
    draw_folds,
    fit_incremental_pseudo,
    fit_nuisances,
)
from ._mediation_targeting import (
    INCREMENTAL_MAX_PASSES,
    IncrementalTargeting,
    StaticTargeting,
    no_solution,
    target_incremental,
    target_static,
)

__all__ = [
    "MEDIATION_MEASURED",
    "MEDIATION_MEASURED_FOLDS",
    "MEDIATION_MEASURED_TILT_RATIO",
    "MediationResult",
    "MediationTMLE",
    "block_name",
    "effect_names",
    "incremental_block_names",
    "incremental_effect_names",
    "mediation_support",
]

Functional = Literal["interventional", "natural", "incremental"]


class MeasuredMediation(NamedTuple):
    """What a registered study measured of one mediation configuration.

    Attributes
    ----------
    study : str
        The study's name.
    scales : frozenset of str
        The scales its effects have calibration rows on.
    """

    study: str
    scales: frozenset[str]


#: The configurations a registered study measures, keyed by ``(functional, has_confounder,
#: outcome)``, each with its study and the scales it calibrates.  ``mediation-static`` has four
#: laws: S (``Z``, binary outcome) calibrates the blocks, the differences and the ratios; Sv
#: (``Z``, binary) and S-cont (``Z``, bounded continuous) the blocks and the differences; and S0
#: (no ``Z``, binary) the blocks and the differences.  Without ``Z`` the interventional and the
#: natural fit are one computation, with the same estimates and influence curves, so S0 measures
#: both.  A scale belongs to its configuration: S's ratios license no ratio without ``Z``, where
#: the fit drops the ``Z`` regressions and the influence curve drops its ``Z`` term.
#: ``mediation-incremental`` measures the incremental differences of a binary outcome on S and S0.
MEDIATION_MEASURED: Final[Mapping[tuple[str, bool, str], MeasuredMediation]] = {
    ("interventional", True, "binary"): MeasuredMediation(
        "mediation-static", frozenset({"difference", "ratio"})
    ),
    ("interventional", True, "continuous"): MeasuredMediation(
        "mediation-static", frozenset({"difference"})
    ),
    ("interventional", False, "binary"): MeasuredMediation(
        "mediation-static", frozenset({"difference"})
    ),
    ("natural", False, "binary"): MeasuredMediation("mediation-static", frozenset({"difference"})),
    ("incremental", True, "binary"): MeasuredMediation(
        "mediation-incremental", frozenset({"difference"})
    ),
    ("incremental", False, "binary"): MeasuredMediation(
        "mediation-incremental", frozenset({"difference"})
    ),
}

#: The largest odds-tilt factor ratio, ``max(delta, 1 / delta)``, that the
#: ``mediation-incremental`` study measured: its deltas are 0.5 and 2 (X157-F3).
MEDIATION_MEASURED_TILT_RATIO: Final[float] = 2.0

#: The fold count every mediation study ran, on one split with pooled targeting. A split with
#: fewer folds trains each nuisance on fewer rows, so its fit reads ``experimental`` (X310).
MEDIATION_MEASURED_FOLDS: Final[int] = 10

#: The effect names of each functional, in the order direct, indirect, total.
_EFFECTS: Final[Mapping[str, tuple[str, str, str]]] = {
    "interventional": ("ide", "iie", "ite"),
    "natural": ("nde", "nie", "nte"),
}


#: Each incremental effect as the pair of blocks it subtracts, ``(minuend, subtrahend)``, by
#: block role: ``"natural"`` is :math:`\theta_{1,0}`, ``"shifted"`` :math:`\theta_{1,\delta}`
#: and ``"natural mediator"`` :math:`\theta_{2,\delta}`.  cleverly reports the
#: intervention-minus-natural sign, the negative of Hejazi et al.'s (2023) :math:`\psi_D` and
#: :math:`\psi_I` (mutation M15 swaps it).
_INCREMENTAL_EFFECTS: Final[Mapping[str, tuple[str, str]]] = {
    "de_ipsi": ("natural mediator", "natural"),
    "ie_ipsi": ("shifted", "natural mediator"),
    "te_ipsi": ("shifted", "natural"),
}


def incremental_block_names(labels: Sequence[str]) -> tuple[str, ...]:
    r"""The names of the incremental blocks, in the order of the engine's blocks.

    ``ey_med_ipsi[natural]`` is :math:`\theta_{1,0}`; per intervention label ``L``,
    ``ey_med_ipsi[L]`` is :math:`\theta_{1,\delta}` and ``ey_med_ipsi[L|natural mediator]``
    is :math:`\theta_{2,\delta}`.

    Parameters
    ----------
    labels : sequence of str
        The intervention labels.

    Returns
    -------
    tuple of str
        The block names.
    """
    names = ["ey_med_ipsi[natural]"]
    for label in labels:
        names += [f"ey_med_ipsi[{label}]", f"ey_med_ipsi[{label}|natural mediator]"]
    return tuple(names)


def incremental_effect_names(label: str) -> tuple[str, str, str]:
    """The direct, indirect and total incremental effect names of one intervention label."""
    return tuple(f"{stem}[{label}]" for stem in _INCREMENTAL_EFFECTS)  # type: ignore[return-value]


def block_name(treated: Any, control: Any) -> str:
    """The name of the block :math:`\\theta(a', a^*)`: ``ey_med[a=<a'>,m=<a*>]``."""
    return f"ey_med[a={treated},m={control}]"


def effect_names(functional: str, scale: str) -> tuple[str, str, str]:
    """The direct, indirect and total effect names of a functional on a scale."""
    names = _EFFECTS[functional]
    return tuple(f"{name}_rr" for name in names) if scale == "ratio" else names  # type: ignore[return-value]


def _outcome_type(data: MediationData) -> str:
    """The outcome type :data:`MEDIATION_MEASURED` is keyed by."""
    return "binary" if data.family == "binomial" else "continuous"


def _design_text(confounder: bool) -> str:
    """The design a support reason names."""
    return f"{'with' if confounder else 'without'} a mediator-outcome confounder"


def _scale_gap(functional: str, confounder: bool, outcome: str, scale: str) -> str | None:
    """Why no study licenses the effects of a configuration on ``scale``; ``None`` if one does."""
    measured = MEDIATION_MEASURED.get((functional, confounder, outcome))
    if measured is not None and scale in measured.scales:
        return None
    return (
        f"No registered study measures {functional} mediation effects of a {outcome} outcome on "
        f"the {scale} scale {_design_text(confounder)}: no registered law of that configuration "
        f"has a {scale} calibration row."
    )


def mediation_support(
    *,
    functional: str,
    confounder: bool,
    outcome: str,
    n_folds: int,
    arms: int,
    scale: str = "difference",
    tilt_ratio: float | None = None,
    bound: float | None = None,
    n: float | None = None,
    submodel_alpha: float | str = "auto",
    few_events: str | None = None,
) -> Support:
    """The support of a mediation fit's intervals.

    A fit reads ``supported`` when a registered study measures its configuration
    (:data:`MEDIATION_MEASURED`) on its effect scale, it is cross-fitted on at least
    :data:`MEDIATION_MEASURED_FOLDS` folds and it has two arms.
    Otherwise it reads ``experimental``, with every reason that applies.  The blocks are measured
    on the difference scale, so a fit reads the blocks' support with ``scale="difference"`` and
    its effects' support with its own scale.

    The label does not read the learners: a cross-fitted fit of a measured configuration reads
    ``supported`` whatever learners fill its slots, the default Super Learner included.  The
    claim is conditional on them.  The study validates the interval with correctly specified
    nuisances, and the interval holds under rate conditions you check for your own learners:
    those of Theorem 3 of Díaz et al. (2021) for the static functionals, and for
    ``"incremental"`` those of Theorem 4.1 of Hejazi et al. (2023), including its condition C4
    on the error of the treatment model integrated against the pseudo-regressions.  The library
    does not check the pseudo-regressions or those conditions.

    Parameters
    ----------
    functional : {"interventional", "natural", "incremental"}
        The family of effects.
    confounder : bool
        Whether the design declares a mediator-outcome confounder ``Z``.  A fit without one drops
        the ``Z`` regressions, so a study with ``Z`` does not measure it.
    outcome : {"binary", "continuous"}
        The outcome type.
    n_folds : int
        The realized folds of the fit's split, ``1`` for an in-sample fit. Below
        :data:`MEDIATION_MEASURED_FOLDS` a cross-fitted fit reads ``experimental``.
    arms : int
        The treatment levels.
    scale : {"difference", "ratio"}
        The scale of the estimates the support describes.
    tilt_ratio : float or None, default None
        For ``"incremental"``, the largest ``max(delta, 1 / delta)`` over the fit's
        interventions. Above :data:`MEDIATION_MEASURED_TILT_RATIO` the fit reads
        ``experimental``. Read only for ``"incremental"``.
    bound : float or None, default None
        The lower bound of the treatment probabilities the fit divides by, or ``None`` for
        ``g_bounds="auto"``. The studies ran ``"auto"``, so a bound above ``"auto"`` at ``n``
        makes the fit experimental: a bound inside the range of the true propensity leaves a
        first-order remainder the interval does not include.
    n : float or None, default None
        The sample size ``"auto"`` resolves at. Needed with ``bound``.
    submodel_alpha : float or "auto", default="auto"
        The bound of the fit's logistic corrections. The studies cover ``"auto"`` only.
    few_events : str or None, default=None
        The sentence of :func:`~cleverly._support.few_event_reason` for the fit's outcome
        floors, or ``None`` when every floor has enough events.

    Returns
    -------
    Support
        The support of every estimate of the fit.

    Examples
    --------
    >>> from cleverly.estimators.mediation import mediation_support
    >>> mediation_support(
    ...     functional="interventional",
    ...     confounder=True,
    ...     outcome="binary",
    ...     n_folds=10,
    ...     arms=2,
    ... ).label
    'supported'
    >>> mediation_support(
    ...     functional="interventional",
    ...     confounder=True,
    ...     outcome="binary",
    ...     n_folds=5,
    ...     arms=2,
    ... ).label
    'experimental'
    """
    theorem = (
        "Theorem 4.1 of Hejazi et al. (2023)"
        if functional == "incremental"
        else "Theorem 3 of Díaz et al. (2021)"
    )
    reasons: list[str] = []
    entry = MEDIATION_MEASURED.get((functional, confounder, outcome))
    if entry is None:
        reasons.append(
            f"No registered study measures {functional} mediation effects of a {outcome} "
            f"outcome {_design_text(confounder)} yet."
        )
    # An unmeasured configuration has no difference row either; the first reason says so.
    if entry is not None or scale != "difference":
        gap = _scale_gap(functional, confounder, outcome, scale)
        if gap is not None:
            reasons.append(gap)
    if n_folds < 2:
        reasons.append(f"The fit is in-sample; {theorem} needs cross-fitting.")
    elif n_folds < MEDIATION_MEASURED_FOLDS:
        reasons.append(
            f"The fit's split has {n_folds} folds; the mediation studies measured no fewer than "
            f"{MEDIATION_MEASURED_FOLDS}."
        )
    if arms > 2:
        reasons.append(f"The treatment has {arms} levels, and only two-level effects are planned.")
    if (
        functional == "incremental"
        and tilt_ratio is not None
        and tilt_ratio > MEDIATION_MEASURED_TILT_RATIO * (1.0 + 1e-9)
    ):
        reached, measured = distinct_texts(tilt_ratio, MEDIATION_MEASURED_TILT_RATIO, spec="g")
        reasons.append(
            f"The fit's odds tilts reach a factor ratio of {reached}; the registered "
            f"mediation-incremental study measured ratios up to {measured}."
        )
    # X5 supplies the missing studies; no study licenses a bound inside the propensity range.
    evidence = ("X5",) if reasons else ()
    if bound is not None and n is not None:
        auto = resolve_g_bounds("auto", n)[0]
        if bound > auto * (1.0 + 1e-9):
            truncated = (
                "The treatment probability given the mediators, h, and the confounder "
                "probability r are"
                if functional == "incremental"
                else "The treatment mechanism is"
            )
            applied, automatic = distinct_texts(bound, auto)
            reasons.append(
                f"{truncated} truncated at g_bounds={applied}, above the lower "
                f"bound {automatic} that g_bounds='auto' gives at this sample size and the studies "
                "ran. A bound inside the range of the true propensity leaves a first-order "
                "remainder the interval does not include. Keep g_bounds='auto', or a bound at "
                "least as wide."
            )
    if submodel_alpha != "auto":
        reasons.append(
            f"The registered mediation studies cover submodel_alpha='auto' only, and this fit "
            f"uses submodel_alpha={submodel_alpha}."
        )
    if few_events is not None:
        reasons.append(f"{few_events}. {FLOOR_ALTERNATIVE}")
    if reasons or entry is None:
        return Support("experimental", " ".join(reasons), evidence)
    return Support(
        "supported",
        f"The registered {entry.study} study measures this configuration with correctly specified "
        "nuisances. The interval holds under the rate conditions of "
        + (
            "Theorem 4.1 of Hejazi et al. (2023), including its condition C4 on the error of "
            "the treatment model integrated against the pseudo-regressions"
            if functional == "incremental"
            else theorem
        )
        + ", which the fit's own learners must meet.",
        (entry.study,),
        derives=("risk ratio",) if "ratio" in entry.scales else (),
    )


@dataclass(frozen=True)
class MediationResult(IntervalCheckMixin, Mapping[str, ParameterEstimate]):
    """A fitted set of mediation building blocks and their effects.

    Parameters
    ----------
    functional : {"interventional", "natural", "incremental"}
        The family of effects.
    treated : Any
        The treated level :math:`a'`; for incremental effects, the level whose odds the
        interventions multiply.
    control : Any
        The control level :math:`a^*`.
    scale : {"difference", "ratio"}
        The scale of the reported effects.
    estimates : dict
        Each block's and effect's :class:`~cleverly.inference.ParameterEstimate`, by name.
    targeting : StaticTargeting or IncrementalTargeting
        The solved tilts and the truncation bound; for static effects also the fold ``v``
        regressions, for incremental effects the loop's passes and inner codes.
    alpha : float
        The level of the intervals.
    cross_fitted : bool
        Whether the nuisances were fitted out of fold.
    nuisance : MediationNuisance
        Every fold's models and the out-of-fold predictions.
    data : MediationData
        The data the fit read.
    warnings : tuple of str
        The fit's notes.
    outcome_bounds : tuple of float
        The range the outcome was rescaled from: ``(0, 1)`` for a binary outcome, the
        declared ``q_bounds`` for a continuous one.
    tol : float
        The relative score bar every tilt was held to.
    backend : str or None
        The dataframe library the data arrived in.
    provenance : Provenance or None
        The fit's data and fold fingerprints, seed and run label.
    identified_effect : IdentifiedEffect or None
        The identified question of a fit through :class:`~cleverly.CausalStudy`.
    method : TMLEMethod or None
        The method of a fit through :class:`~cleverly.CausalStudy`.
    parameter_keys : dict
        The structured identity of each estimate on a fit through a study.
    interventions : tuple of Incremental
        The incremental interventions; empty for static effects.
    estimator : MediationTMLE or None
        A copy of the estimator that produced the fit, which :meth:`MediationTMLE.refit` and
        the learner checks rerun.
    fit_warnings : tuple of FitWarning
        The package warnings the fit raised, in first-seen order.
    """

    functional: Functional
    treated: Any
    control: Any
    scale: str
    estimates: dict[str, ParameterEstimate]
    targeting: StaticTargeting | IncrementalTargeting = field(repr=False, compare=False)
    alpha: float
    cross_fitted: bool
    nuisance: MediationNuisance = field(repr=False, compare=False)
    data: MediationData = field(repr=False, compare=False)
    warnings: tuple[str, ...] = ()
    outcome_bounds: tuple[float, float] = (0.0, 1.0)
    tol: float = 1e-10
    backend: str | None = None
    provenance: Any = field(default=None, compare=False)
    identified_effect: Any = field(default=None, repr=False, compare=False)
    method: Any = field(default=None, compare=False)
    parameter_keys: dict[str, Any] = field(default_factory=dict, compare=False)
    interventions: tuple[Incremental, ...] = ()
    estimator: Any = field(default=None, repr=False, compare=False)
    fit_warnings: tuple[FitWarning, ...] = field(default=(), compare=False)
    assessment_cache: AssessmentCache = field(
        default_factory=AssessmentCache, init=False, repr=False, compare=False
    )

    #: The assessment family.
    assessment_family: ClassVar[str] = "mediation"
    #: The mediation fit keeps no fold learners, so this is always ``None``.
    fitted_learners: ClassVar[None] = None
    #: The method identity of the result.
    fitted_method: ClassVar[str] = "tmle"

    def __getitem__(self, name: str) -> ParameterEstimate:
        return self.estimates[name]

    def __iter__(self) -> Iterator[str]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    def _cache_token(self) -> dict[str, Any]:
        """The content an assessment cache key reads when this result is an argument."""
        return result_cache_token(
            self, scale=self.scale, alpha=self.alpha, interventions=repr(self.interventions)
        )

    @property
    def n(self) -> int:
        """The number of rows."""
        return self.data.n

    @property
    def estimate(self) -> ParameterEstimate:
        """The sole estimate; a mediation fit reports several, so this raises.

        Raises
        ------
        ValueError
            Always: name the estimate with item access or :meth:`psi`.
        """
        raise ValueError(
            f"a mediation fit reports {len(self.estimates)} estimates "
            f"({', '.join(self.estimates)}); name one, as result['{next(iter(self.estimates))}']"
        )

    def psi(self, name: str | None = None) -> float:
        """One point estimate.

        Parameters
        ----------
        name : str or None
            The estimate's name; ``None`` raises, since the fit reports several.

        Returns
        -------
        float
            The point estimate.
        """
        return self.estimate.psi if name is None else self.estimates[name].psi

    @property
    def influence_curves(self) -> dict[str, FloatArray]:
        """The influence curve of every estimate, by name."""
        return estimate_curves(self.estimates)

    def covariance(self, names: Sequence[str] | None = None) -> FloatArray:
        """The joint covariance of the selected estimates, from their influence curves.

        Parameters
        ----------
        names : sequence of str or None
            The estimates in output order; ``None`` selects every one.

        Returns
        -------
        ndarray
            The covariance matrix.
        """
        return estimate_covariance(self.estimates, select_estimates(self.estimates, names))

    def contrast(
        self,
        function: Callable[[FloatArray], float],
        names: Sequence[str],
        *,
        name: str | None = None,
        scale: Any = _DEFAULT_DIFFERENCE,
        gradient: Callable[[FloatArray], FloatArray] | None = None,
    ) -> ParameterEstimate:
        """A smooth function of several estimates, by the delta method on their joint curve.

        Parameters
        ----------
        function : callable
            The scalar function of the selected estimates.
        names : sequence of str
            The estimates passed to ``function`` in order.
        name : str or None
            The derived estimate's name.
        scale : str
            Its reported scale.
            Omitting the scale uses difference inference. Forest plots then say
            "Contrast" unless the estimate records the two means it subtracts.
        gradient : callable or None
            The analytic gradient; ``None`` takes central differences.

        Returns
        -------
        ParameterEstimate
            The derived estimate.
        """
        derived = smooth_contrast(
            self.estimates,
            function,
            names,
            n=self.n,
            alpha=self.alpha,
            name=name,
            scale=scale,
            gradient=gradient,
        )
        return self._unmeasured(
            derived,
            names,
            "No registered study measures a function of mediation estimates beyond the "
            "effects the fit reports.",
        )

    def ratio(
        self,
        numerator: str,
        denominator: str,
        *,
        kind: Literal["rr", "or"] = "rr",
        name: str | None = None,
    ) -> ParameterEstimate:
        """The risk ratio or odds ratio of two blocks, with its interval on the log scale.

        Policies that share rows use a skew-widened t on the log scale when the
        fit has no separate reference. For two static arms the log Wald interval
        can cover too rarely when risk is close to one.

        An odds ratio reads experimental: no study measures it.  A risk ratio reads the
        support of the fit's effects on the ratio scale.  A study measures those for the
        interventional effects of a binary outcome with a mediator-outcome confounder only, so
        every other risk ratio is experimental, an interventional one without the confounder
        included (X162-F1, X224).

        Parameters
        ----------
        numerator : str
            The block in the numerator.
        denominator : str
            The block in the denominator.
        kind : {"rr", "or"}
            A ratio of the blocks or of their odds; ``"or"`` needs a binary outcome.
        name : str or None
            The derived estimate's name; ``None`` gives ``"<kind>[<numerator> vs
            <denominator>]"``.

        Returns
        -------
        ParameterEstimate
            The ratio.

        Raises
        ------
        DataError
            When ``kind="or"`` and the outcome is not binary.
        """
        if kind == "or" and self.data.family != "binomial":
            raise DataError(
                "an odds ratio needs a binary outcome; this fit's outcome is continuous",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        derived = ratio_contrast(
            self.estimates,
            numerator,
            denominator,
            kind=kind,
            n=self.n,
            alpha=self.alpha,
            name=name or f"{kind}[{numerator} vs {denominator}]",
        )
        if kind == "or":
            return self._unmeasured(
                derived,
                (numerator, denominator),
                "No registered study measures an odds ratio of mediation blocks.",
            )
        gap = _scale_gap(
            self.functional, self.data.has_confounder, _outcome_type(self.data), "ratio"
        )
        if gap is not None:
            return self._unmeasured(derived, (numerator, denominator), gap)
        return derived

    def _unmeasured(
        self, estimate: ParameterEstimate, names: Sequence[str], reason: str
    ) -> ParameterEstimate:
        """``estimate`` of the inputs ``names``, read experimental with ``reason`` (X162-F1).

        A mediation support carries no support row, so
        :func:`~cleverly._support.combine_support` can say only that the inputs do not license
        the derived estimate. The result knows which study is missing and names it instead.
        """
        inputs = [self.estimates[name].support for name in names]
        support = combine_support([*inputs, Support("experimental", reason, ("X5",))])
        return replace(estimate, support=support)

    @property
    def inner_codes(self) -> dict[str, dict[str, int]]:
        """Each tilt's inner-solve codes, counted per code.

        A converged solve can carry ``singular_hessian`` when its Hessian is ill-conditioned
        at some Newton step; the code is recorded here and never ends the fit.  An incremental
        fit counts the codes of every pass of its loop.
        """
        if isinstance(self.targeting, IncrementalTargeting):
            return {tilt: dict(tally) for tilt, tally in self.targeting.codes.items()}
        out: dict[str, dict[str, int]] = {}
        for tilt, solve in self.targeting.tilts.items():
            if solve.failure is not None:
                out.setdefault(tilt, {})[solve.failure] = 1
        return out

    @property
    def scores(self) -> dict[str, float]:
        """Each tilt's largest relative score at its solution, and each block's final scores.

        A block's final score is its clever-covariate score at the targeted ``q`` and ``b``,
        under ``final q[k]`` and ``final b[k]``.  An incremental fit reports each tilt's
        score at the final nuisances, under ``final g``, ``final u``, ``final q`` and
        ``final b``.
        """
        out = {tilt: solve.relative for tilt, solve in self.targeting.tilts.items()}
        out.update({f"final {name}": value for name, value in self.targeting.final.items()})
        return out

    # ------------------------------------------------------------- assessment

    @property
    def diagnostics(self) -> Any:
        """The support, score and nuisance-model diagnostics of the fit."""
        from ..assessment import DiagnosticsFacade

        return DiagnosticsFacade(self)

    @property
    def sensitivity(self) -> Any:
        """The sensitivity-analysis facade, whose every row refuses on this fit."""
        from ..assessment import SensitivityFacade

        return SensitivityFacade(self)

    @property
    def replayability(self) -> Any:
        """Which assessment operations survive from the stored fit."""
        from ..assessment import replayability

        return replayability(self)

    def validate(self) -> Any:
        """Run the inexpensive default battery without refitting.

        Returns
        -------
        ValidationReport
            One item per validated check.
        """
        from ..assessment import validate_result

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
            Validation, diagnostics and sensitivity in one report.
        """
        from ..assessment import assess_result

        return assess_result(
            self,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

    # ---------------------------------------------------------------- reports

    def to_frame(self, backend: str | None = None) -> Any:
        """One row per estimate, with the columns of a point-treatment report.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the library the data arrived in.

        Returns
        -------
        DataFrame
            The columns of :meth:`ParameterEstimate.to_dict
            <cleverly.ParameterEstimate.to_dict>`: ``estimand``, ``psi``, ``support``,
            ``std_err``, ``ci_lower``, ``ci_upper`` and ``p_value`` on an estimate with
            inference, and the support reason columns on an experimental one.
        """
        rows = [estimate.to_dict() for estimate in self.estimates.values()]
        keys = list(dict.fromkeys(key for row in rows for key in row))
        columns = {key: [row.get(key) for row in rows] for key in keys}
        return frame_from_dict(columns, backend=backend or self.backend)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The estimate of each block and effect, its interval, and what the fit rests on.

        Parameters
        ----------
        detail : {"short", "full"}, default="short"
            ``"full"`` adds the assumptions, the settings and the study description.

        Returns
        -------
        Summary
            The summary.
        """
        from ._mediation_summary import mediation_summary

        return mediation_summary(self, check_detail(detail))

    def _repr_html_(self) -> str:
        return self.summary().as_html()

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
        from .serialize import save as _save

        return _save(self, path)

    def __repr__(self) -> str:
        return (
            f"MediationResult(functional={self.functional!r}, treated={self.treated!r}, "
            f"control={self.control!r}, estimates={len(self.estimates)})"
        )


#: The share of units outside the bound above which a fit warns, as the point fit does.
_TRUNCATION_WARN_FRACTION: Final[float] = 0.05


def warn_positivity(
    nuisance: MediationNuisance, bound: float, arms: Sequence[int], *, incremental: bool
) -> None:
    """Warn when more than 5% of units have a bounded ``g``, ``h`` or ``r`` (X162-F9).

    The targeting step replaces every value below ``bound`` by the bound, so those units
    contribute bounded rather than fitted ratios, as in the point fit's ``PositivityWarning``.
    An incremental fit does not truncate ``g`` and reads only ``h`` and ``r``.

    Parameters
    ----------
    nuisance : MediationNuisance
        The fitted nuisances.
    bound : float
        The resolved lower bound.
    arms : sequence of int
        The arm codes the fit's clever covariates read.
    incremental : bool
        Whether the fit is incremental.
    """
    view = nuisance.oof
    columns = list(arms)
    parts = {"h": view.h[:, columns]}
    if not incremental:
        parts["g"] = view.g[:, columns]
    if nuisance.models and nuisance.models[0].r is not None:
        r = view.r[:, columns]
        parts["r"] = np.minimum(r, 1.0 - r)
    named = []
    for name in ("g", "h", "r"):
        if name not in parts:
            continue
        share = float(np.mean(np.any(parts[name] < bound, axis=1)))
        if share > _TRUNCATION_WARN_FRACTION:
            named.append(f"{share:.1%} for {name}")
    if named:
        _warn(
            f"Units with a fitted probability below the truncation bound {bound:.4g} for at "
            f"least one compared level: {', '.join(named)}. Those units still contribute, but "
            "their clever covariates use the bound rather than the fitted values and are "
            "sensitive to it. Inspect result.diagnostics.support() before trusting the "
            "estimate.",
            PositivityWarning,
            stacklevel=3,
        )


class MediationTMLE:
    """Cross-fitted TMLE of the three static mediation blocks and their effects.

    The interval of each block and effect needs every nuisance and pseudo-regression
    consistent, with the products of their errors in the second-order remainder
    ``o_P(n^{-1/2})`` (plan X5 2.4); positivity bounds every ratio.  The estimate stays
    consistent under one wrong nuisance, and under the pairs the module docstring lists.

    Parameters
    ----------
    functional : {"interventional", "natural", "incremental"}
        ``"interventional"`` reports ``ide``, ``iie`` and ``ite``; ``"natural"``, which needs
        no confounder, reports ``nde``, ``nie`` and ``nte``; ``"incremental"``, which needs a
        binary treatment, reports the blocks of Hejazi et al. (2023) and ``de_ipsi``,
        ``ie_ipsi`` and ``te_ipsi`` for each of ``interventions``.
    treated : Any
        The treated level :math:`a'`, a level of the treatment.
    control : Any
        The control level :math:`a^*`.
    scale : {"difference", "ratio"}
        The scale of the effects; ``"ratio"`` needs a binary outcome.
    outcome_learner : estimator or None
        ``b(a, z, M, W)``.  ``None`` takes the package default library.
    treatment_learner : estimator or None
        ``g(a | W)``.
    intermediate_learner : estimator or None
        ``q(1 | a, W)``.
    mediated_treatment_learner : estimator or None
        ``h(a | M, W)``; ``None`` takes ``treatment_learner``.
    mediated_intermediate_learner : estimator or None
        ``r(1 | a, M, W)``; ``None`` takes ``intermediate_learner``.
    pseudo_learner : estimator or None
        The pseudo-regressions ``u`` and ``v`` on ``(A, W)``, a regression.
    cross_fit : bool
        Fit the nuisances out of fold.  An in-sample fit reads experimental.
    n_folds : int
        The cross-fitting folds.
    learner_folds : int
        The folds of a Super Learner's inner split.
    g_bounds : {"auto"}, float or tuple of float
        The lower bound of ``g``, ``h`` and ``r``; ``"auto"`` is ``5 / (sqrt(n) log n)``.
        Each compared level's probability is bounded below only, so a pair must be
        ``(lower, 1 - lower)``; a pair with a cap of its own is refused.
    submodel_alpha : float or "auto"
        The bound of every offset.  ``"auto"`` follows the outcome of each regression: a small
        floor for rare events, and at most 0.0005.  A number ``alpha`` gives the fixed interval
        ``[1 - alpha, alpha]``.
    q_bounds : tuple of float or None
        The known range of a continuous outcome, which it is rescaled from to ``[0, 1]``.  A
        continuous outcome needs it.
    tol : float
        The relative score bar of every tilt.
    interventions : sequence of Incremental
        The incremental interventions of ``functional="incremental"``, each with its own
        name. The natural course uses ``natural``. Each name and its version
        with ``|natural mediator`` appended must identify a single block.
    max_iter : int
        The passes of the incremental targeting loop; ``20``, the ``Targeting`` default, is
        read as unset and resolves to 2,000.
    alpha : float
        The level of the intervals.
    random_state : int or None
        The seed of the split and the learners.
    run_id : str or None
        A label the provenance records.
    threads_per_fit : int or None, default=None
        Native threads each nuisance-model fit may use (its BLAS, OpenMP and torch pools).
        ``None`` keeps the setting in force: :func:`cleverly.learners.set_thread_limit`, or an
        enclosing :func:`cleverly.learners.thread_limit` block.
    """

    def __init__(
        self,
        *,
        functional: Functional = "interventional",
        treated: Any = 1,
        control: Any = 0,
        scale: Literal["difference", "ratio"] = "difference",
        outcome_learner: Any = None,
        treatment_learner: Any = None,
        intermediate_learner: Any = None,
        mediated_treatment_learner: Any = None,
        mediated_intermediate_learner: Any = None,
        pseudo_learner: Any = None,
        cross_fit: bool = True,
        n_folds: int = 10,
        learner_folds: int = 5,
        g_bounds: Any = "auto",
        submodel_alpha: float | str = "auto",
        q_bounds: tuple[float, float] | None = None,
        tol: float = 1e-10,
        interventions: Sequence[Incremental] = (),
        max_iter: int = 20,
        alpha: float = 0.05,
        random_state: int | None = None,
        run_id: str | None = None,
        threads_per_fit: int | None = None,
    ) -> None:
        if functional not in (*_EFFECTS, "incremental"):
            raise DataError('functional must be "interventional", "natural" or "incremental"')
        if scale not in ("difference", "ratio"):
            raise DataError('scale must be "difference" or "ratio"')
        self.functional = functional
        self.treated = treated
        self.control = control
        self.scale = scale
        self.outcome_learner = outcome_learner
        self.treatment_learner = treatment_learner
        self.intermediate_learner = intermediate_learner
        self.mediated_treatment_learner = mediated_treatment_learner
        self.mediated_intermediate_learner = mediated_intermediate_learner
        self.pseudo_learner = pseudo_learner
        self.cross_fit = cross_fit
        self.n_folds = n_folds
        self.learner_folds = learner_folds
        self.g_bounds = g_bounds
        self.submodel_alpha = submodel_alpha
        self.q_bounds = q_bounds
        self.tol = tol
        self.interventions = tuple(interventions)
        self.max_iter = max_iter
        self.alpha = alpha
        self.random_state = random_state
        self.run_id = run_id
        self.threads_per_fit = check_threads_per_fit(threads_per_fit)
        self._frozen_folds: Any = None

    # ---------------------------------------------------------------- checks

    def _check_functional(self, data: MediationData) -> None:
        """Refuse a natural effect under a treatment-affected confounder, and an incremental
        effect of a treatment that is not binary or with no named interventions, and a
        ``g_bounds`` pair with a cap of its own, before any learner."""
        self._lower_bound(data.n)
        if self.functional == "incremental":
            self._check_incremental(data)
            return
        if self.functional == "natural" and data.has_confounder:
            raise DataError(
                "a natural effect is not identified when a mediator-outcome confounder is "
                "affected by treatment (Avin, Shpitser and Pearl 2005); declare "
                "InterventionalMediation instead",
                reason=RefusalReason.INVALID_DECLARATION,
            )

    def _check_incremental(self, data: MediationData) -> None:
        if data.n_arms != 2:
            raise DataError(
                f"incremental mediation effects need a binary treatment; "
                f"{data.treatment_name!r} has {data.n_arms} levels",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if not self.interventions or not all(
            isinstance(item, Incremental) for item in self.interventions
        ):
            raise DataError(
                "incremental mediation effects need at least one Incremental intervention",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        names = [item.name for item in self.interventions]
        if len(set(names)) != len(names):
            raise DataError(
                f"each incremental intervention needs its own name; got {names}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.scale != "difference":
            raise DataError(
                "incremental mediation effects are reported on the difference scale",
                reason=RefusalReason.INVALID_DECLARATION,
            )

        owners = ["natural course"]
        for name in names:
            owners.extend((f"shift {name!r}", f"shift {name!r} with natural mediator"))
        _check_parameter_names(zip(incremental_block_names(names), owners, strict=True))

    def _lower_bound(self, n: float) -> float:
        """The lower bound of ``g``, ``h`` and ``r``, refusing a pair with its own cap."""
        lower, upper = resolve_g_bounds(self.g_bounds, n)
        if not np.isclose(upper, 1.0 - lower, rtol=0.0, atol=1e-12):
            raise MethodConfigurationError(
                f"g_bounds={self.g_bounds!r} sets an upper bound of its own, and a mediation fit "
                "has no upper bound to apply: it bounds each compared level's probability below, "
                "so the lower bound alone is the setting. Pass g_bounds as one number.",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        return lower

    def _deltas(self, data: MediationData) -> tuple[float, ...]:
        """Each intervention's odds multiplier of the second treatment level."""
        out = []
        for item in self.interventions:
            factors = item.factors(data.treatment_levels, subject=repr(data.treatment_name))
            out.append(float(factors[1] / factors[0]))
        return tuple(out)

    @property
    def resolved_max_iter(self) -> int:
        """The passes of the incremental loop: 2,000 when ``max_iter`` is the default 20."""
        return INCREMENTAL_MAX_PASSES if self.max_iter == 20 else int(self.max_iter)

    def _codes(self, data: MediationData) -> tuple[int, int]:
        """The arm codes of the treated and control levels, refusing an unknown level."""
        labels = list(data.treatment_levels)
        codes = []
        for role, level in (("treated", self.treated), ("control", self.control)):
            if level not in labels:
                raise DataError(
                    f"{role}={level!r} is not a level of {data.treatment_name!r}; its levels "
                    f"are {labels}",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            codes.append(labels.index(level))
        if codes[0] == codes[1]:
            raise DataError(
                "treated and control name the same level; a mediation effect compares two",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        a, c = self.treated, self.control
        _check_parameter_names(
            (block_name(x, y), f"{role} block ({x!r}, {y!r})")
            for role, x, y in (("AA", a, a), ("AC", a, c), ("CC", c, c))
        )
        return codes[0], codes[1]

    def _outcome(self, data: MediationData) -> FloatArray:
        """The outcome on ``[0, 1]``, refusing a range that does not hold it."""
        y = np.asarray(data.outcome, dtype=float)
        if data.family == "binomial":
            if self.q_bounds is not None:
                raise DataError(
                    "q_bounds rescales a continuous outcome, and this outcome is binary; remove it",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            for value in (0.0, 1.0):
                count = int(np.sum(y == value))
                if count < 2:
                    raise DataError(
                        "a mediation fit needs each outcome class in at least two rows, and "
                        f"outcome {value:g} appears in {count}. A cross-fitted outcome "
                        "regression has nothing to fit on a training split that holds one "
                        f"class; collect observations with outcome {value:g}.",
                        reason=RefusalReason.INVALID_DECLARATION,
                    )
            return y
        if self.scale == "ratio":
            raise DataError(
                "the ratio scale needs a binary outcome; report the effects on the difference "
                "scale",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        if self.q_bounds is None:
            raise DataError(
                "a continuous outcome is rescaled to [0, 1] by its known range; declare it "
                "with Targeting(q_bounds=(lower, upper))",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        low, high = (float(v) for v in self.q_bounds)
        scaled = (y - low) / (high - low)
        if not (high > low and np.all((scaled >= 0.0) & (scaled <= 1.0))):
            raise DataError(
                f"the outcome leaves the declared bounds [{low:g}, {high:g}] "
                f"(observed range [{y.min():g}, {y.max():g}]); declare bounds that hold "
                "every outcome",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        return np.asarray(scaled, dtype=float)

    def _learners(self, data: MediationData) -> Learners:
        def resolve(spec: Any, task: Any, fallback: Any = None) -> Any:
            return resolve_learner(
                spec,
                task=task,
                n_folds=self.learner_folds,
                random_state=self.random_state,
                fallback=fallback,
            )

        treatment = resolve(self.treatment_learner, "classification")
        intermediate = resolve(self.intermediate_learner, "classification")
        refuse_classifier_outcome(self.outcome_learner, data.family)
        task = "classification" if data.family == "binomial" else "regression"
        return Learners(
            treatment=treatment,
            intermediate=intermediate,
            mediated_treatment=resolve(
                self.mediated_treatment_learner, "classification", treatment
            ),
            mediated_intermediate=resolve(
                self.mediated_intermediate_learner, "classification", intermediate
            ),
            outcome=resolve(self.outcome_learner, task),
            pseudo=resolve(self.pseudo_learner, "regression"),
            outcome_task=task,
        )

    # ------------------------------------------------------------------ fit

    @fits_a_copy
    @records_fit
    @carries_threads
    @cost_checked()
    def fit(self, data: MediationData) -> MediationResult:
        """Fit the three blocks and their effects.

        Parameters
        ----------
        data : MediationData
            The prepared data, from :class:`~cleverly.MediatedTreatment`.

        Returns
        -------
        MediationResult
            The blocks, the effects and their joint influence curves.

        Raises
        ------
        DataError
            On a declaration the data cannot meet, or a tilt that does not solve its score.
        """
        if not isinstance(data, MediationData):
            raise DataError("MediationTMLE.fit takes a MediationData, from MediatedTreatment")
        self._check_functional(data)
        if self.functional == "incremental":
            return self._fit_incremental(data)
        treated, control = self._codes(data)
        y = self._outcome(data)
        blocks = ((treated, treated), (treated, control), (control, control))
        folds = self._folds(data)
        self._check_outcome_folds(data, y, folds)
        nuisance = fit_nuisances(data, y, self._learners(data), folds, blocks)
        bound = self._lower_bound(data.n)
        warn_positivity(nuisance, bound, sorted({treated, control}), incremental=False)
        targeting = target_static(
            data,
            y,
            nuisance,
            blocks,
            bound=bound,
            alpha=self.submodel_alpha,
            tol=min(self.tol, 1e-12),
        )
        rootless = [
            name
            for name, solve in targeting.tilts.items()
            if solve.failure == "separation_suspected"
        ]
        if rootless:
            raise DataError(no_solution(rootless))
        relative = {name: solve.relative for name, solve in targeting.tilts.items()}
        relative.update({f"final {name}": value for name, value in targeting.final.items()})
        unsolved = {name: value for name, value in relative.items() if not value <= self.tol}
        if unsolved:
            worst = max(unsolved, key=lambda name: unsolved[name])
            raise DataError(
                f"the {', '.join(unsolved)} score(s) were not solved on this sample "
                f"(largest relative score {unsolved[worst]:.3g} in {worst}, "
                f"bar {self.tol:g}); a clever covariate is too large for its submodel, so "
                "check positivity or raise Targeting(g_bounds=...)"
            )
        return self._result(data, nuisance, targeting, folds)

    def _fit_incremental(self, data: MediationData) -> MediationResult:
        """Fit the incremental blocks with the targeting loop of plan X5 2.3 (IPSI)."""
        y = self._outcome(data)
        deltas = self._deltas(data)
        folds = self._folds(data)
        self._check_outcome_folds(data, y, folds)
        nuisance = fit_nuisances(data, y, self._learners(data), folds, ())
        pseudo = fit_incremental_pseudo(data, nuisance)
        warn_positivity(nuisance, self._lower_bound(data.n), (0, 1), incremental=True)
        targeting = target_incremental(
            data,
            y,
            nuisance,
            pseudo.oof,
            deltas,
            bound=self._lower_bound(data.n),
            alpha=self.submodel_alpha,
            tol=self.tol,
            max_passes=self.resolved_max_iter,
        )
        return self._result(data, nuisance, targeting, folds)

    def _planned_fits(self, data: MediationData) -> PlannedFits:
        """The learner fits :meth:`fit` would make on ``data``, counted unfitted.

        It runs the checks :meth:`fit` runs before its first learner and draws the folds as
        the fit draws them.  Each fold fits ``g``, ``h`` and ``b``, with a confounder also
        ``q``, ``r`` and a ``u`` regression per treated level, and one ``v`` regression per block.

        Parameters
        ----------
        data : MediationData
            As :meth:`fit` takes it.

        Returns
        -------
        PlannedFits
            One row per nuisance role.
        """
        return self._plan(data, nominal=False)

    def _plan(self, data: MediationData, *, nominal: bool) -> PlannedFits:
        """The record of :meth:`_planned_fits`, on this estimator's split and seed."""
        self._check_functional(data)
        incremental = self.functional == "incremental"
        treated, control = (1, 0) if incremental else self._codes(data)
        blocks = ((treated, treated), (treated, control), (control, control))
        y = self._outcome(data)
        learners = self._learners(data)
        folds = self._folds(data)
        self._check_outcome_folds(data, y, folds)
        seed_fixed = self.random_state is not None
        treatment = np.asarray(data.treatment, dtype=float)
        z = None if data.confounder is None else np.asarray(data.confounder, dtype=float)
        roles: list[tuple[str, str, Any, Any, FloatArray | None, int]] = [
            (
                "treatment_learner",
                "P(A | W)",
                self.treatment_learner,
                learners.treatment,
                treatment,
                1,
            ),
            (
                "mediated_treatment_learner",
                "P(A | M, W)",
                self.mediated_treatment_learner or self.treatment_learner,
                learners.mediated_treatment,
                treatment,
                1,
            ),
            ("outcome_learner", "outcome regression", self.outcome_learner, learners.outcome, y, 1),
            (
                "pseudo_learner",
                "u-bar and q2 regressions" if incremental else "v regression of each block",
                self.pseudo_learner,
                learners.pseudo,
                y,
                2 if incremental else 3,
            ),
        ]
        if z is not None:
            roles += [
                (
                    "intermediate_learner",
                    "P(Z | A, W)",
                    self.intermediate_learner,
                    learners.intermediate,
                    z,
                    1,
                ),
                (
                    "mediated_intermediate_learner",
                    "P(Z | A, M, W)",
                    self.mediated_intermediate_learner or self.intermediate_learner,
                    learners.mediated_intermediate,
                    z,
                    1,
                ),
                (
                    "pseudo_learner",
                    "dv and ds regressions"
                    if incremental
                    else "u regression of each treated level",
                    self.pseudo_learner,
                    learners.pseudo,
                    y,
                    3 if incremental else len({treated for treated, _ in blocks}),
                ),
            ]
        builder = PlanBuilder()
        for role, what, spec, learner, target, times in roles:
            for fold in range(folds.n_folds):
                train = (
                    np.arange(folds.n)
                    if folds.n_folds == 1
                    else np.flatnonzero(folds.assignment != fold)
                )
                count = count_learner(
                    learner,
                    None if target is None else target[train],
                    seed_fixed=seed_fixed,
                    nominal=nominal,
                )
                builder.add(role, f"{what}, per fold", learner_name(spec), count.scaled(times))
        return builder.build(
            "realized" if seed_fixed else "one draw",
            shape=point_shapes(data),
            threads=fit_threads(self),
        )

    def _static_estimates(
        self,
        data: MediationData,
        targeting: StaticTargeting,
        support: Support,
        effect_support: Support,
        low: float,
        width: float,
    ) -> dict[str, ParameterEstimate]:
        """The three static blocks and their effects."""
        a, c = self.treated, self.control
        names = (block_name(a, a), block_name(a, c), block_name(c, c))
        estimates: dict[str, ParameterEstimate] = {}
        cells = constant_outcome_cells(
            data.outcome, data.treatment, data.observed.astype(bool), weights=data.weights
        )
        for k, name in enumerate(names):
            estimates[name] = make_estimate(
                name,
                low + width * float(targeting.psi[k]),
                width * targeting.influence[:, k],
                n=data.n,
                rule_widened=False,
                scale="level",
                alpha=self.alpha,
                support=support,
                inference=bounded_status(
                    "influence_curve",
                    float(targeting.psi[k]),
                    None,
                    constant_cell=data.arm_code(a if k < 2 else c) in cells,
                ),
            )
            if data.family == "binomial" and targeting._records:
                estimates[name] = replace(estimates[name], _record=targeting._records[k])
        direct, indirect, total = effect_names(self.functional, self.scale)
        pairs = {
            direct: (names[1], names[2]),
            indirect: (names[0], names[1]),
            total: (names[0], names[2]),
        }
        for effect, (top, bottom) in pairs.items():
            if self.scale == "ratio":
                estimates[effect] = ratio_contrast(
                    estimates, top, bottom, kind="rr", n=data.n, alpha=self.alpha, name=effect
                )
            else:
                estimates[effect] = smooth_contrast(
                    estimates,
                    lambda p: float(p[0] - p[1]),
                    (top, bottom),
                    n=data.n,
                    alpha=self.alpha,
                    name=effect,
                    scale="difference",
                    gradient=lambda p: np.array([1.0, -1.0]),
                )
            # The study measures the fit's own effects, which the derived rule cannot know.
            estimates[effect] = replace(estimates[effect], support=effect_support)
        return estimates

    def _incremental_estimates(
        self,
        data: MediationData,
        targeting: IncrementalTargeting,
        nuisance: MediationNuisance,
        support: Support,
        low: float,
        width: float,
    ) -> dict[str, ParameterEstimate]:
        """The incremental blocks and, per intervention, their three effects."""
        labels = [item.name for item in self.interventions]
        names = incremental_block_names(labels)
        from ..inference._hidden import Node, PolicyRecord, Population
        from ..inference._readings import annotate, read_record
        from ..inference.thin_data import unseen_error
        from ..utils.bounds import expit
        from ._mediation_targeting import _IncrementalState, _shifted, incremental_blocks

        binary = data.family == "binomial"
        observed = data.observed.astype(bool)
        error = unseen_error(data.outcome[observed], binary=binary, span=width)
        blocks = incremental_blocks(self._deltas(data))
        state = targeting.state
        population = None
        if isinstance(state, _IncrementalState) and nuisance.oof.g is not None:
            # The incremental loop tilts g. Its h and r floors never apply to g.
            g1 = expit(state.g)
            limited = np.column_stack((1 - g1, g1))
            node = Node(data.treatment.astype(np.int64), limited, nuisance.oof.g, data.weights > 0)
            population = Population(
                np.arange(data.n),
                data.weights,
                np.where(observed, data.outcome, np.nan),
                (1, None),
                (node,),
            )
        estimates: dict[str, ParameterEstimate] = {}
        cells = constant_outcome_cells(
            data.outcome, data.treatment, data.observed.astype(bool), weights=data.weights
        )
        for k, name in enumerate(names):
            estimates[name] = make_estimate(
                name,
                low + width * float(targeting.psi[k]),
                width * targeting.influence[:, k],
                n=data.n,
                rule_widened=False,
                scale="level",
                alpha=self.alpha,
                inference=bounded_status(
                    "influence_curve",
                    float(targeting.psi[k]),
                    None,
                    constant_cell=bool(cells) and (k != 0 or data.has_confounder),
                ),
                support=support,
            )
            if data.family == "binomial" and targeting._records:
                estimates[name] = replace(estimates[name], _record=targeting._records[k])
            if population is None or error is None:
                estimates[name] = annotate(
                    estimates[name],
                    notes=(f"poor_overlap and limits_bind not checked for {name}.",),
                )
            else:
                shifted, _ = _shifted(g1, blocks[k][0])
                chance = np.column_stack((1 - shifted, shifted))
                record = PolicyRecord(population, (chance,), (nuisance.oof.b[:, :, 0],), ())
                marks, notes = read_record(
                    record, name, estimates[name].plugin_std_error, error, binary, None
                )
                notes.append(
                    "Only the exposure model was checked for overlap and limits. "
                    "The mediator ratio was not checked."
                )
                estimates[name] = annotate(estimates[name], marks, notes)
        for j, label in enumerate(labels):
            role = {
                "natural": names[0],
                "shifted": names[1 + 2 * j],
                "natural mediator": names[2 + 2 * j],
            }
            for effect, (top, bottom) in zip(
                incremental_effect_names(label), _INCREMENTAL_EFFECTS.values(), strict=True
            ):
                estimates[effect] = smooth_contrast(
                    estimates,
                    lambda p: float(p[0] - p[1]),
                    (role[top], role[bottom]),
                    n=data.n,
                    alpha=self.alpha,
                    name=effect,
                    scale="difference",
                    gradient=lambda p: np.array([1.0, -1.0]),
                )
                # The study measures the fit's own effects, which the derived rule cannot know.
                estimates[effect] = replace(estimates[effect], support=support)
        return estimates

    def _result(
        self,
        data: MediationData,
        nuisance: MediationNuisance,
        targeting: StaticTargeting | IncrementalTargeting,
        folds: Any,
    ) -> MediationResult:
        low, width = (0.0, 1.0)
        if data.family != "binomial":
            assert self.q_bounds is not None
            low, width = float(self.q_bounds[0]), float(self.q_bounds[1] - self.q_bounds[0])
        tilt_ratio = (
            max(max(delta, 1.0 / delta) for delta in self._deltas(data))
            if self.functional == "incremental" and self.interventions
            else None
        )
        floors = targeting.floors
        few = few_event_reason((floors.q, floors.b, *floors.v))
        support, effect_support = (
            mediation_support(
                functional=self.functional,
                confounder=data.has_confounder,
                outcome=_outcome_type(data),
                n_folds=int(folds.n_folds),
                arms=data.n_arms,
                scale=scale,
                tilt_ratio=tilt_ratio,
                bound=self._lower_bound(data.n),
                n=data.n,
                submodel_alpha=self.submodel_alpha,
                few_events=few,
            )
            for scale in ("difference", self.scale)
        )
        if isinstance(targeting, IncrementalTargeting):
            a, c = data.treatment_levels[1], data.treatment_levels[0]
            estimates = self._incremental_estimates(data, targeting, nuisance, support, low, width)
        else:
            a, c = self.treated, self.control
            estimates = self._static_estimates(data, targeting, support, effect_support, low, width)
            from .._cautions import findings
            from .._cautions import notes as inherited_notes
            from ..inference._hidden import Node, PolicyRecord, Population
            from ..inference._readings import annotate, read_record
            from ..inference.thin_data import unseen_error

            binary = data.family == "binomial"
            error = unseen_error(
                data.outcome[data.observed.astype(bool)], binary=binary, span=width
            )
            g = nuisance.oof.g
            node = Node(
                data.treatment.astype(np.int64),
                np.maximum(g, self._lower_bound(data.n)),
                g,
                data.weights > 0,
            )
            population = Population(
                np.arange(data.n),
                data.weights,
                np.where(data.observed, data.outcome, np.nan),
                (1, None),
                (node,),
            )
            blocks = (block_name(a, a), block_name(a, c), block_name(c, c))
            for key, arm in zip(blocks, (a, a, c), strict=True):
                code = int(data.arm_code(arm))
                chance = np.broadcast_to(np.eye(g.shape[1])[code], g.shape)
                prediction = nuisance.oof.b[:, :, 0]
                exposure = PolicyRecord(population, (chance,), (prediction,), ())
                if error is not None:
                    estimates[key] = annotate(
                        estimates[key],
                        *read_record(
                            exposure, key, estimates[key].plugin_std_error, error, binary, None
                        ),
                    )
            for effect, pair in zip(
                effect_names(self.functional, self.scale), ((1, 2), (0, 1), (0, 2)), strict=True
            ):
                parents = [estimates[blocks[j]] for j in pair]
                estimates[effect] = annotate(
                    estimates[effect], findings(parents), inherited_notes(parents)
                )
        from .._cautions import Caution
        from ..inference._readings import annotate, design
        from ..inference.thin_data import rarer_events

        items = []
        if not self.cross_fit:
            items.append(Caution("fit_setting", "same_rows", None, None, "mediation"))
        for arm in (a, c):
            mask = (
                (data.treatment == data.arm_code(arm))
                & (data.weights > 0)
                & data.observed.astype(bool)
            )
            if data.family == "binomial" and np.any(mask):
                count = rarer_events(data.outcome[mask])
                if count < 10:
                    items.append(Caution("thin_data", "few_events", count, 10, f"exposure {arm}"))
        unavailable = (
            ("poor_overlap not checked for the mediator ratio.",)
            if isinstance(targeting, IncrementalTargeting)
            else ()
        )
        estimates = {
            name: annotate(design(part, None, data.family == "binomial"), items, unavailable)
            for name, part in estimates.items()
        }
        notes: list[str] = []
        if not self.cross_fit:
            theorem = (
                "Theorem 4.1 of Hejazi et al. (2023)"
                if isinstance(targeting, IncrementalTargeting)
                else "Theorem 3 of Díaz et al. (2021)"
            )
            notes.append(
                f"experimental: an in-sample fit; {theorem} needs cross-fitting or a Donsker class"
            )
        provenance = record(
            data, folds, random_state=self.random_state, run_id=self.run_id, learners=(self,)
        )
        confounder = () if data.confounder is None else (data.confounder,)
        provenance = replace(
            provenance,
            data_fingerprint=fingerprint_array(
                data.outcome, data.treatment, data.covariates, data.mediators, *confounder
            ),
        )
        return MediationResult(
            functional=self.functional,
            treated=a,
            control=c,
            scale=self.scale,
            estimates=estimates,
            targeting=targeting,
            alpha=self.alpha,
            cross_fitted=self.cross_fit,
            nuisance=nuisance,
            data=data,
            warnings=tuple(notes),
            outcome_bounds=(low, low + width),
            tol=self.tol,
            backend=data.backend,
            provenance=provenance,
            interventions=self.interventions if self.functional == "incremental" else (),
            estimator=self._stored(),
        )

    def _stored(self) -> MediationTMLE:
        """A copy of this estimator without a refit's frozen folds."""
        stored = copy.copy(self)
        stored._frozen_folds = None
        return stored

    @carries_threads
    @nested
    def refit(
        self,
        data: MediationData,
        *,
        random_state: int | None = None,
        frozen_folds: Any = None,
    ) -> MediationResult:
        """Refit on ``data`` with this estimator's settings (X130 Part D plan, sec. 3.2).

        Parameters
        ----------
        data : MediationData
            The data to fit.
        random_state : int or None
            The seed of the split and the learners; ``None`` keeps this estimator's.
        frozen_folds : Folds, sequence of Folds or None
            The split to reuse in place of a new draw: a fit's own ``nuisance.folds`` (a
            one-element sequence is read as that split), so a refit on the same rows repeats
            the fit.

        Returns
        -------
        MediationResult
            The refitted blocks and effects.
        """
        return self._refit_estimator(data, random_state, frozen_folds).fit(data)

    @carries_threads
    def _refit_estimator(
        self, data: MediationData, random_state: int | None, frozen_folds: Any
    ) -> MediationTMLE:
        """The copy :meth:`refit` fits: this estimator's settings, the seed and the split."""
        estimator = copy.copy(self)
        if random_state is not None:
            estimator.random_state = random_state
        if frozen_folds is not None and not isinstance(frozen_folds, Folds):
            entries = list(frozen_folds)
            if len(entries) != 1:
                raise DataError(
                    f"a mediation fit has one split; got {len(entries)} frozen fold sets",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
            frozen_folds = entries[0]
        if frozen_folds is not None and int(frozen_folds.n) != int(data.n):
            raise DataError(
                f"the frozen folds cover {frozen_folds.n} rows and the data hold {data.n}",
                reason=RefusalReason.INVALID_DECLARATION,
            )
        estimator._frozen_folds = frozen_folds
        return estimator

    @carries_threads
    def _planned_refit(
        self,
        data: MediationData,
        *,
        random_state: int | None = None,
        frozen_folds: Any = None,
        nominal: bool = False,
    ) -> PlannedFits:
        """The learner fits :meth:`refit` would make on the same arguments, counted unfitted.

        :func:`cleverly._planned_fits.refit_plan` reads it.  ``nominal`` counts at the
        learners' nominal counts.
        """
        return self._refit_estimator(data, random_state, frozen_folds)._plan(data, nominal=nominal)

    @staticmethod
    def _check_outcome_folds(data: MediationData, y: FloatArray, folds: Any) -> None:
        """Refuse a split whose training complement holds one outcome class."""
        if data.family != "binomial" or folds.n_folds < 2:
            return
        assignment = np.asarray(folds.assignment)
        for fold in range(folds.n_folds):
            train = y[assignment != fold]
            for value in (0.0, 1.0):
                if not np.any(train == value):
                    raise DataError(
                        f"every row with outcome {value:g} falls in fold {fold}, so the "
                        "outcome regression trained without that fold sees one class. The "
                        "folds are stratified by treatment; collect more observations with "
                        f"outcome {value:g}, or draw the split again with fewer folds or "
                        "another seed.",
                        reason=RefusalReason.INVALID_DECLARATION,
                    )

    def _folds(self, data: MediationData) -> Any:
        frozen = getattr(self, "_frozen_folds", None)
        if frozen is not None:
            return frozen
        return draw_folds(data, self.n_folds, self.cross_fit, self.random_state)
