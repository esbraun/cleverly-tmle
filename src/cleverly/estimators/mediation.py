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
the solved scores and the fold rule).  The registered ``mediation-static`` study measures the
configurations of :data:`MEDIATION_MEASURED` on the scales of :data:`MEDIATION_MEASURED_SCALES`,
which read ``supported`` when cross-fitted with two arms (:func:`mediation_support`); every other
configuration reads ``experimental``, the natural effects on the ratio scale included.

Robustness (plan X5 2.4, pinned on the finite law): the estimate is consistent when any one of
``g``, ``q``, ``h``, ``r``, ``b`` and the pseudo-regressions is wrong, and under the pairs
``g+h``, ``g+r``, ``q+h``, ``q+r``, ``h+r``, ``h+p``, ``r+p`` and ``b+p``; the pairs ``g+q``,
``g+b``, ``g+p``, ``q+b``, ``q+p``, ``h+b`` and ``r+b`` are not robust.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, ClassVar, Final, Literal

import numpy as np

from .._assessment_cache import AssessmentCache
from .._planned_fits import PlanBuilder, PlannedFits, count_learner
from .._summary import Detail, Summary, check_detail
from .._summary._learners import learner_name
from .._support import Support
from .._typing import FloatArray
from ..data.mediation_data import MediationData
from ..exceptions import DataError, RefusalReason
from ..inference import ParameterEstimate
from ..inference.influence import make_estimate
from ..inference.results import (
    estimate_covariance,
    estimate_curves,
    ratio_contrast,
    select_estimates,
    smooth_contrast,
)
from ..learners.super_learner import resolve_learner
from ..provenance import fingerprint_array, record
from ..utils.bounds import resolve_g_bounds
from ..utils.frames import frame_from_dict
from ._mediation_nuisance import Learners, MediationNuisance, draw_folds, fit_nuisances
from ._mediation_targeting import StaticTargeting, target_static

__all__ = [
    "MEDIATION_MEASURED",
    "MediationResult",
    "MediationTMLE",
    "block_name",
    "effect_names",
    "mediation_support",
]

Functional = Literal["interventional", "natural"]

#: The configurations a registered study measures, keyed by ``(functional, outcome)``, each with
#: the study that measures it.  ``mediation-static`` measures the interventional effects of a
#: binary outcome (laws S and Sv), of a bounded continuous outcome (law S-cont) and the natural
#: effects of a binary outcome (law S0), each cross-fitted with two arms.  The natural effects
#: of a continuous outcome read experimental.
MEDIATION_MEASURED: Final[Mapping[tuple[str, str], str]] = {
    ("interventional", "binary"): "mediation-static",
    ("interventional", "continuous"): "mediation-static",
    ("natural", "binary"): "mediation-static",
}

#: The scales a registered study measures for each functional's effects.  Law S calibrates the
#: interventional effects on both scales; law S0 has no ratio row, so the natural effects on the
#: ratio scale read experimental even where the blocks they divide are measured.
MEDIATION_MEASURED_SCALES: Final[Mapping[str, frozenset[str]]] = {
    "interventional": frozenset({"difference", "ratio"}),
    "natural": frozenset({"difference"}),
}

#: The effect names of each functional, in the order direct, indirect, total.
_EFFECTS: Final[Mapping[str, tuple[str, str, str]]] = {
    "interventional": ("ide", "iie", "ite"),
    "natural": ("nde", "nie", "nte"),
}


def block_name(treated: Any, control: Any) -> str:
    """The name of the block :math:`\\theta(a', a^*)`: ``ey_med[a=<a'>,m=<a*>]``."""
    return f"ey_med[a={treated},m={control}]"


def effect_names(functional: str, scale: str) -> tuple[str, str, str]:
    """The direct, indirect and total effect names of a functional on a scale."""
    names = _EFFECTS[functional]
    return tuple(f"{name}_rr" for name in names) if scale == "ratio" else names  # type: ignore[return-value]


def mediation_support(
    *,
    functional: str,
    outcome: str,
    cross_fitted: bool,
    arms: int,
    scale: str = "difference",
) -> Support:
    """The support of a mediation fit's intervals.

    A fit reads ``supported`` when a registered study measures its configuration
    (:data:`MEDIATION_MEASURED`) on its effect scale (:data:`MEDIATION_MEASURED_SCALES`), it is
    cross-fitted and it has two arms.  Otherwise it reads ``experimental``, with every reason
    that applies.  The blocks are measured on the difference scale, so a fit reads the blocks'
    support with ``scale="difference"`` and its effects' support with its own scale.

    The label does not read the learners: a cross-fitted fit of a measured configuration reads
    ``supported`` whatever learners fill its slots, the default Super Learner included.  The
    claim is conditional on them.  The study validates the interval with correctly specified
    nuisances, and the interval holds under the rate conditions of Theorem 3 of Díaz et al.
    (2021), which you check for your own learners.  The library does not check the
    pseudo-regressions or those conditions.

    Parameters
    ----------
    functional : {"interventional", "natural"}
        The family of effects.
    outcome : {"binary", "continuous"}
        The outcome type.
    cross_fitted : bool
        Whether the nuisances are fitted out of fold.
    arms : int
        The treatment levels.
    scale : {"difference", "ratio"}
        The scale of the estimates the support describes.

    Returns
    -------
    Support
        The support of every estimate of the fit.

    Examples
    --------
    >>> from cleverly.estimators.mediation import mediation_support
    >>> mediation_support(
    ...     functional="interventional", outcome="binary", cross_fitted=True, arms=2
    ... ).label
    'supported'
    """
    reasons: list[str] = []
    if (functional, outcome) not in MEDIATION_MEASURED:
        reasons.append(
            f"No registered study measures {functional} mediation effects of a {outcome} "
            "outcome yet."
        )
    if scale not in MEDIATION_MEASURED_SCALES.get(functional, frozenset()):
        reasons.append(
            f"No registered study measures {functional} mediation effects on the {scale} "
            "scale: the study's natural-effect law has no ratio calibration row."
        )
    if not cross_fitted:
        reasons.append("The fit is in-sample; Theorem 3 of Díaz et al. (2021) needs cross-fitting.")
    if arms > 2:
        reasons.append(f"The treatment has {arms} levels, and only two-level effects are planned.")
    if reasons:
        return Support("experimental", " ".join(reasons), ("X5",))
    study = MEDIATION_MEASURED[(functional, outcome)]
    return Support(
        "supported",
        f"The registered {study} study measures this configuration with correctly specified "
        "nuisances. The interval holds under the rate conditions of Theorem 3 of Díaz et al. "
        "(2021), which the fit's own learners must meet.",
        (study,),
    )


@dataclass(frozen=True)
class MediationResult:
    """A fitted set of mediation building blocks and their effects.

    Parameters
    ----------
    functional : {"interventional", "natural"}
        The family of effects.
    treated : Any
        The treated level :math:`a'`.
    control : Any
        The control level :math:`a^*`.
    scale : {"difference", "ratio"}
        The scale of the reported effects.
    estimates : dict
        Each block's and effect's :class:`~cleverly.inference.ParameterEstimate`, by name.
    targeting : StaticTargeting
        The solved tilts, the truncation bound and the fold ``v`` regressions.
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
    """

    functional: Functional
    treated: Any
    control: Any
    scale: str
    estimates: dict[str, ParameterEstimate]
    targeting: StaticTargeting = field(repr=False, compare=False)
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
    assessment_cache: AssessmentCache = field(
        default_factory=AssessmentCache, init=False, repr=False, compare=False
    )

    #: The assessment family.
    assessment_family: ClassVar[str] = "mediation"
    #: The method identity of the result.
    fitted_method: ClassVar[str] = "tmle"

    def __getitem__(self, name: str) -> ParameterEstimate:
        return self.estimates[name]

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
        scale: Any = "difference",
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
        gradient : callable or None
            The analytic gradient; ``None`` takes central differences.

        Returns
        -------
        ParameterEstimate
            The derived estimate.
        """
        return smooth_contrast(
            self.estimates,
            function,
            names,
            n=self.n,
            alpha=self.alpha,
            name=name,
            scale=scale,
            gradient=gradient,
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

        An odds ratio reads experimental: no study measures it.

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
        return ratio_contrast(
            self.estimates,
            numerator,
            denominator,
            kind=kind,
            n=self.n,
            alpha=self.alpha,
            name=name or f"{kind}[{numerator} vs {denominator}]",
        )

    @property
    def inner_codes(self) -> dict[str, dict[str, int]]:
        """Each tilt's inner-solve codes, counted per code.

        A converged solve can carry ``singular_hessian`` when its Hessian is ill-conditioned
        at some Newton step; the code is recorded here and never ends the fit.
        """
        out: dict[str, dict[str, int]] = {}
        for tilt, solve in self.targeting.tilts.items():
            if solve.failure is not None:
                out.setdefault(tilt, {})[solve.failure] = 1
        return out

    @property
    def scores(self) -> dict[str, float]:
        """Each tilt's largest relative score at its solution, and each block's final scores.

        A block's final score is its clever-covariate score at the targeted ``q`` and ``b``,
        under ``final q[k]`` and ``final b[k]``.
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
        """One row per estimate: the estimate, its standard error and interval.

        Parameters
        ----------
        backend : str or None
            The dataframe library, or ``None`` for the library the data arrived in.

        Returns
        -------
        DataFrame
            Columns ``name``, ``estimate``, ``std_error``, ``lower``, ``upper`` and
            ``support``.
        """
        columns: dict[str, list[Any]] = {
            key: [] for key in ("name", "estimate", "std_error", "lower", "upper", "support")
        }
        for name, estimate in self.estimates.items():
            lower, upper = estimate.ci
            columns["name"].append(name)
            columns["estimate"].append(estimate.psi)
            columns["std_error"].append(estimate.std_error)
            columns["lower"].append(lower)
            columns["upper"].append(upper)
            columns["support"].append(estimate.support.label)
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


class MediationTMLE:
    """Cross-fitted TMLE of the three static mediation blocks and their effects.

    The interval of each block and effect needs every nuisance and pseudo-regression
    consistent, with the products of their errors in the second-order remainder
    ``o_P(n^{-1/2})`` (plan X5 2.4); positivity bounds every ratio.  The estimate stays
    consistent under one wrong nuisance, and under the pairs the module docstring lists.

    Parameters
    ----------
    functional : {"interventional", "natural"}
        ``"interventional"`` reports ``ide``, ``iie`` and ``ite``; ``"natural"``, which needs
        no confounder, reports ``nde``, ``nie`` and ``nte``.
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
    submodel_alpha : float
        The shrink bound of every offset.
    q_bounds : tuple of float or None
        The known range of a continuous outcome, which it is rescaled from to ``[0, 1]``.  A
        continuous outcome needs it.
    tol : float
        The relative score bar of every tilt.
    alpha : float
        The level of the intervals.
    random_state : int or None
        The seed of the split and the learners.
    run_id : str or None
        A label the provenance records.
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
        submodel_alpha: float = 0.9995,
        q_bounds: tuple[float, float] | None = None,
        tol: float = 1e-10,
        alpha: float = 0.05,
        random_state: int | None = None,
        run_id: str | None = None,
    ) -> None:
        if functional not in _EFFECTS:
            raise DataError('functional must be "interventional" or "natural"')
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
        self.alpha = alpha
        self.random_state = random_state
        self.run_id = run_id

    # ---------------------------------------------------------------- checks

    def _check_functional(self, data: MediationData) -> None:
        """Refuse a natural effect under a treatment-affected confounder."""
        if self.functional == "natural" and data.has_confounder:
            raise DataError(
                "a natural effect is not identified when a mediator-outcome confounder is "
                "affected by treatment (Avin, Shpitser and Pearl 2005); declare "
                "InterventionalMediation instead",
                reason=RefusalReason.INVALID_DECLARATION,
            )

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
        treated, control = self._codes(data)
        y = self._outcome(data)
        blocks = ((treated, treated), (treated, control), (control, control))
        folds = draw_folds(data, self.n_folds, self.cross_fit, self.random_state)
        nuisance = fit_nuisances(data, y, self._learners(data), folds, blocks)
        bound = resolve_g_bounds(self.g_bounds, data.n)[0]
        targeting = target_static(
            data,
            y,
            nuisance,
            blocks,
            bound=bound,
            alpha=self.submodel_alpha,
            tol=min(self.tol, 1e-12),
        )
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
        self._check_functional(data)
        treated, control = self._codes(data)
        blocks = ((treated, treated), (treated, control), (control, control))
        y = self._outcome(data)
        learners = self._learners(data)
        folds = draw_folds(data, self.n_folds, self.cross_fit, self.random_state)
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
                "v regression of each block",
                self.pseudo_learner,
                learners.pseudo,
                y,
                3,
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
                    "u regression of each treated level",
                    self.pseudo_learner,
                    learners.pseudo,
                    y,
                    len({treated for treated, _ in blocks}),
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
                )
                builder.add(role, f"{what}, per fold", learner_name(spec), count.scaled(times))
        return builder.build("realized" if seed_fixed else "one draw")

    def _result(
        self,
        data: MediationData,
        nuisance: MediationNuisance,
        targeting: StaticTargeting,
        folds: Any,
    ) -> MediationResult:
        low, width = (0.0, 1.0)
        if data.family != "binomial":
            assert self.q_bounds is not None
            low, width = float(self.q_bounds[0]), float(self.q_bounds[1] - self.q_bounds[0])
        outcome = "binary" if data.family == "binomial" else "continuous"
        support, effect_support = (
            mediation_support(
                functional=self.functional,
                outcome=outcome,
                cross_fitted=self.cross_fit,
                arms=data.n_arms,
                scale=scale,
            )
            for scale in ("difference", self.scale)
        )
        a, c = self.treated, self.control
        names = (block_name(a, a), block_name(a, c), block_name(c, c))
        estimates: dict[str, ParameterEstimate] = {}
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
            )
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
                if effect_support != support:
                    # The blocks are measured; the ratio of the natural effects is not.
                    estimates[effect] = replace(estimates[effect], support=effect_support)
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
        notes: list[str] = []
        if not self.cross_fit:
            notes.append(
                "experimental: an in-sample fit; Theorem 3 of Díaz et al. (2021) needs "
                "cross-fitting or a Donsker class"
            )
        provenance = record(data, folds, random_state=self.random_state, run_id=self.run_id)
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
        )
