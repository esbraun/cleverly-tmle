"""The fitted result of adaptive TMLE for a randomized trial pooled with external data.

:func:`fit_trial_effect` runs :func:`~cleverly.estimators.atmle.fit_adaptive_tmle` for an
identified :class:`~cleverly.study.TrialATE` and wraps the engine's fit in
:class:`AdaptiveTMLEResult`. The engine module stays a numpy core: it reads arrays and
learners, and this module reads the study, the declared method and the data container.

The result declares the assessment family ``"augmented_trial"``. Its diagnostics read the
engine's own record: the overlap of the trial with the external rows, the score equations at
the end of the fit, the selected working models and the passes of the trial-membership
update. :mod:`cleverly._trial_family` holds the refusal every point-treatment sensitivity and
validation entry point raises for this family.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np

from .._assessment_cache import AssessmentCache, result_cache_token
from .._cost_check import cost_checked_call
from .._inference_status import (
    CONSTANT_ARM_CELL_STATUS,
    STATUS_RECORDS,
    WORKING_MODEL_STATUS,
    InferenceStatus,
)
from .._interval import IntervalCheckMixin
from .._summary import Detail, Summary, check_detail, vocabulary
from .._support import Support
from .._trial_family import AUGMENTED_TRIAL_FAMILY
from .._typing import FloatArray
from .._warnings import FitWarning
from ..exceptions import DataError, MethodConfigurationError
from ..inference.cluster import FoldPartition
from ..inference.influence import ParameterEstimate
from ..inference.results import (
    estimate_curves,
    reported_status,
    select_estimates,
    smooth_contrast,
    sole_estimate,
)
from ..learners._fitting import refuse_classifier_outcome
from ..learners._threads import carried_threads
from ..learners.crossfit import Folds, _fresh_seed
from ..learners.super_learner import resolve_learner
from ..provenance import Provenance, data_fingerprint, record
from ..utils.bounds import resolve_g_bounds
from ..utils.frames import columns_of
from .atmle import (
    SOURCE_FLOOR,
    AdaptiveTMLEFit,
    CheckedInputs,
    WorkingModel,
    _fit_checked,
    check_adaptive_inputs,
    stratified_partition,
)

if TYPE_CHECKING:
    from .._planned_fits import PlannedFits
    from ..data.causal_data import CausalData
    from ..inference.delta import Transform
    from ..learners._fitting import Task
    from ..learners.kept import FittedLearners
    from ..methods import AdaptiveTMLEMethod
    from ..study import IdentifiedEffect

__all__ = [
    "AdaptiveTMLECorrections",
    "AdaptiveTMLENuisanceReport",
    "AdaptiveTMLEResult",
    "AdaptiveTMLEScoreReport",
    "AdaptiveTMLESupport",
    "WorkingModelFold",
    "fit_trial_effect",
]


# ----------------------------------------------------------------------- the reports


@dataclass(frozen=True)
class AdaptiveTMLESupport:
    """How well the trial covers the external rows, and the treatment range in the trial.

    The effect averaged over every row is defined only where ``P(S = 1 | W) > 0`` (assumption
    A3). The source gives no floor, so the report reads the cross-fitted ``pi(W)`` on the
    external rows against :data:`~cleverly.estimators.atmle.SOURCE_FLOOR` and does not refuse.
    The effect averaged over the trial rows does not need A3, so ``adequate`` is then true
    and the shares are information only.

    Parameters
    ----------
    n : int
        Rows.
    n_trial : int
        Trial rows.
    n_external : int
        External rows.
    n_external_treated : int
        External rows with the treated arm.
    controls_only : bool
        Whether the external rows hold controls only.
    external_source_min : float
        The smallest cross-fitted ``P(S = 1 | W)`` on an external row, before bounds.
    external_source_quantiles : tuple of float
        Its 5%, 25% and 50% quantiles on the external rows.
    external_source_below_floor : float
        The share of external rows with ``P(S = 1 | W)`` below ``floor``.
    trial_row_treatment_range : tuple of float
        The smallest and largest bounded combined-data ``P(A = 1 | W)`` read on the trial
        rows.
    floor : float
        The reading floor of ``P(S = 1 | W)``.
    population : {"trial", "pooled"}
        The rows the effect is averaged over.
    """

    n: int
    n_trial: int
    n_external: int
    n_external_treated: int
    controls_only: bool
    external_source_min: float
    external_source_quantiles: tuple[float, float, float]
    external_source_below_floor: float
    trial_row_treatment_range: tuple[float, float]
    floor: float = SOURCE_FLOOR
    population: Literal["trial", "pooled"] = "pooled"

    @property
    def adequate(self) -> bool:
        """Whether A3 holds on the reading, which only the combined-rows effect needs."""
        return self.population == "trial" or self.external_source_below_floor == 0.0


@dataclass(frozen=True)
class AdaptiveTMLEScoreReport:
    """The score equations the fit solves, as left at its end.

    Each value is the absolute mean of one component of the influence function, pooled
    over the folds' selections. ``influence`` is gated by the fit's own stopping rule,
    ``sd(D) / (sqrt(n) log n)``; the three components are reported beside it.

    Parameters
    ----------
    effect_model : float
        ``|P_n m_A' U_A|``, the effect-model score.
    bias_model : float
        ``|P_n m_S' U_S|``, the bias-model score.
    source : float
        ``|P_n f (S - Pi*) C|``, the score of the trial-membership update.
    influence : float
        ``|P_n D|``, the mean of the whole influence function.
    tolerance : float
        The stopping rule's threshold for ``influence``.
    converged : bool
        Whether the fit met its stopping rule.
    """

    effect_model: float
    bias_model: float
    source: float
    influence: float
    tolerance: float
    converged: bool

    @property
    def passed(self) -> bool:
        """Whether ``influence`` is at or below ``tolerance``."""
        return self.influence <= self.tolerance


@dataclass(frozen=True)
class WorkingModelFold:
    """The working models one fold selected, and the size of each.

    Parameters
    ----------
    fold : int or None
        The outer fold whose training rows selected the models, or ``None`` for
        ``form="pooled"``.
    selection_rows : int
        The rows the models were selected on.
    effect_columns : tuple of str
        The selected effect-model columns.
    bias_columns : tuple of str
        The selected bias-model columns.
    effect_penalty : float
        The cross-validated lasso penalty of the effect model.
    bias_penalty : float
        The cross-validated lasso penalty of the bias model.
    effect_risk : float
        The smallest cross-validated risk on the effect model's penalty grid.
    bias_risk : float
        The smallest cross-validated risk on the bias model's penalty grid.
    """

    fold: int | None
    selection_rows: int
    effect_columns: tuple[str, ...]
    bias_columns: tuple[str, ...]
    effect_penalty: float
    bias_penalty: float
    effect_risk: float
    bias_risk: float


@dataclass(frozen=True)
class AdaptiveTMLENuisanceReport:
    """The learners the fit used, and the working models each fold selected.

    Parameters
    ----------
    learners : tuple of tuple of str
        ``(role, learner)`` pairs: outcome, treatment, trial membership and, with missing
        outcomes, missingness.
    folds : tuple of WorkingModelFold
        One record per selection: one per outer fold for ``form="cv"``, one for
        ``form="pooled"``.
    n_folds : int
        The outer folds of the fit.

    Attributes
    ----------
    check_label : str
    """

    learners: tuple[tuple[str, str], ...]
    folds: tuple[WorkingModelFold, ...]
    n_folds: int

    @property
    def check_label(self) -> str:
        """The assessment battery's name for this row, which names every fitted model."""
        if any(role == "missingness" for role, _ in self.learners):
            return vocabulary.ATMLE_NUISANCE_NAME_MISSING
        return vocabulary.ATMLE_NUISANCE_NAME


@dataclass(frozen=True)
class AdaptiveTMLECorrections:
    """The updates the fit made after selecting the working models.

    Parameters
    ----------
    epsilon : tuple of float
        The trial-membership fluctuation of each pass.
    epsilon_effect : float or None
        The effect model's step along its target direction (``form="cv"``), or ``None``.
    epsilon_bias : tuple of float
        The bias model's step of each pass (``form="cv"``); empty for ``form="pooled"``.
    passes : int
        The passes of the trial-membership update.
    converged : bool
        Whether the passes met the stopping rule.
    """

    epsilon: tuple[float, ...]
    epsilon_effect: float | None
    epsilon_bias: tuple[float, ...]
    passes: int
    converged: bool

    #: The battery's row label: these are the adaptive fit's own updates, not DR-TMLE's.
    check_label: ClassVar[str] = vocabulary.ATMLE_CORRECTIONS_NAME


# ----------------------------------------------------------------------- the result


@dataclass
class AdaptiveTMLEResult(IntervalCheckMixin, Mapping[str, ParameterEstimate]):
    """The adaptive TMLE estimate of a trial's effect with external data.

    Behaves as a mapping from parameter name to
    :class:`~cleverly.inference.ParameterEstimate`, with the one name ``ate``. The estimate
    is the working-model projection of the trial effect, with status
    ``"working_model_projection"``: the interval is shown and covers the projection, and
    covers the trial effect itself only under the oracle-approximation condition of
    arXiv:2405.07186v2, Theorem 1.

    Parameters
    ----------
    estimates : dict of str to ParameterEstimate
        The estimate, keyed ``ate``.
    fit : AdaptiveTMLEFit
        The engine's fit: the influence curve, the working models and the targeting record.
    data : CausalData
        The prepared pooled data.
    identified_effect : IdentifiedEffect
        The identified question this fit answers.
    method : AdaptiveTMLEMethod
        The declared method.
    parameter_keys : dict of str to ParameterKey
        The structured identity of each estimate.
    provenance : Provenance
        The fit's record of versions, data and split.
    learners : dict of str to Any
        The resolved learner of each role.
    g_bounds : tuple of float
        The bounds the treatment probabilities were clipped to.
    fit_warnings : tuple of FitWarning
        The warnings the fit raised.

    Attributes
    ----------
    estimate : ParameterEstimate
    inference_status : str
    n : int
    influence_curves : dict
    working_models : tuple
    folds : Folds
    diagnostics : DiagnosticsFacade
    replayability : Replayability

    See Also
    --------
    cleverly.TrialWithExternalData : The design.
    cleverly.TrialATE : The estimand.
    cleverly.AdaptiveTMLEMethod : The method.

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from sklearn.linear_model import LinearRegression, LogisticRegression
    >>> from cleverly import CausalStudy, TrialATE, TrialWithExternalData
    >>> rng = np.random.default_rng(0)
    >>> n = 400
    >>> s = rng.binomial(1, 0.5, n)
    >>> w = rng.normal(size=n)
    >>> a = np.where(s == 1, rng.binomial(1, 0.5, n), rng.binomial(1, 0.3, n))
    >>> y = 1.0 + a + w + 0.5 * (1 - s) + rng.normal(size=n)
    >>> frame = pd.DataFrame({"Y": y, "A": a, "W": w, "S": s})
    >>> study = CausalStudy(
    ...     frame,
    ...     design=TrialWithExternalData(outcome="Y", treatment="A", adjustment=("W",), source="S"),
    ... )
    >>> result = study.identify(TrialATE(population="trial")).estimate(
    ...     outcome_learner=LinearRegression(),
    ...     treatment_learner=LogisticRegression(),
    ...     n_folds=3,
    ...     random_state=0,
    ... )
    >>> result.inference_status
    'working_model_projection'
    >>> bool(abs(result.psi() - 1.0) < 0.5)
    True
    """

    estimates: dict[str, ParameterEstimate]
    fit: AdaptiveTMLEFit
    data: CausalData
    identified_effect: IdentifiedEffect
    method: AdaptiveTMLEMethod
    parameter_keys: dict[str, Any]
    provenance: Provenance
    learners: dict[str, Any] = field(default_factory=dict)
    g_bounds: tuple[float, float] = (0.0, 1.0)
    #: The warnings the fit raised (:mod:`cleverly._warnings`).
    fit_warnings: tuple[FitWarning, ...] = ()
    #: Assessment results keyed by operation and normalized arguments. ``init=False``, so a
    #: mapping handed to the constructor by ``dataclasses.replace`` cannot answer for
    #: another fit.
    assessment_cache: AssessmentCache = field(
        default_factory=AssessmentCache, init=False, repr=False
    )

    #: The assessment family: one declaration per assessment operation in
    #: :data:`cleverly.assessment.ASSESSMENT_CAPABILITIES`. The fit holds no point-treatment
    #: nuisance or targeting state, so the point declarations do not describe it.
    assessment_family: ClassVar[str] = AUGMENTED_TRIAL_FAMILY
    #: The method identity of the result.
    fitted_method: ClassVar[str] = "atmle"

    @property
    def fitted_learners(self) -> FittedLearners | None:
        """The fitted fold learners under ``keep_learners=True``, else ``None``.

        See :mod:`cleverly.learners.kept`.
        """
        return self.fit.fitted_learners

    # ------------------------------------------------------------- mapping API

    def __getitem__(self, name: str) -> ParameterEstimate:
        try:
            return self.estimates[name]
        except KeyError:
            raise KeyError(
                f"{name!r} was not estimated; this fit reports {list(self.estimates)}"
            ) from None

    def __iter__(self) -> Iterator[str]:
        return iter(self.estimates)

    def __len__(self) -> int:
        return len(self.estimates)

    def _cache_token(self) -> dict[str, Any]:
        """The content an assessment cache key reads when this result is an argument."""
        return result_cache_token(self, g_bounds=self.g_bounds)

    def __contains__(self, name: object) -> bool:
        return name in self.estimates

    def keys(self) -> Any:
        """The parameter names.

        Returns
        -------
        KeysView
            The names, in report order.
        """
        return self.estimates.keys()

    def values(self) -> Any:
        """The estimates.

        Returns
        -------
        ValuesView
            The estimates, in report order.
        """
        return self.estimates.values()

    def items(self) -> Any:
        """The ``(name, estimate)`` pairs.

        Returns
        -------
        ItemsView
            The pairs, in report order.
        """
        return self.estimates.items()

    # --------------------------------------------------------------- inference

    @property
    def estimate(self) -> ParameterEstimate:
        """The sole estimate."""
        return sole_estimate(self.estimates)

    @property
    def inference_status(self) -> InferenceStatus:
        """The working-model status unless a trial arm has a constant outcome."""
        return reported_status(self.estimates)

    @property
    def n(self) -> int:
        """The number of rows, trial and external."""
        return self.data.n

    def psi(self, name: str | None = None) -> float:
        """Return a point estimate by parameter name.

        Parameters
        ----------
        name : str or None
            The parameter name. ``None`` takes the sole estimate.

        Returns
        -------
        float
            The point estimate.
        """
        return self.estimate.psi if name is None else self[name].psi

    @property
    def influence_curves(self) -> dict[str, FloatArray]:
        """The influence curves by parameter name."""
        return estimate_curves(self.estimates)

    def covariance(self, names: Sequence[str] | None = None) -> FloatArray:
        """Return the joint covariance of selected estimates.

        Parameters
        ----------
        names : sequence of str or None
            Names in output order. ``None`` selects all estimates.

        Returns
        -------
        ndarray
            The covariance of the estimators. The result holds one estimate, so this is its
            variance under the fit's own rule, the mean of the validation folds' variances
            for ``form="cv"``, which equals ``std_error ** 2``.
        """
        chosen = select_estimates(self.estimates, names)
        return np.array([[self.estimates[name].variance for name in chosen]], dtype=float)

    def contrast(
        self,
        function: Callable[[FloatArray], float],
        names: Sequence[str],
        *,
        name: str | None = None,
        gradient: Callable[[FloatArray], FloatArray] | None = None,
        transform: Transform | None = None,
    ) -> ParameterEstimate:
        """Return a smooth function of estimates with delta-method inference.

        Parameters
        ----------
        function : callable
            A smooth scalar function of the selected estimates.
        names : sequence of str
            The names passed to ``function`` in order.
        name : str or None
            The name of the derived estimate.
        gradient : callable or None
            The analytic gradient. ``None`` uses central differences.
        transform : Transform or None
            The map the interval is computed on.

        Returns
        -------
        ParameterEstimate
            The derived estimate, on the difference scale, with the status of its inputs.
            Its interval targets the function of the working-model projection. Interpreting
            it for the same function of the trial effect requires the oracle approximation.
        """
        derived = smooth_contrast(
            self.estimates,
            function,
            names,
            n=self.n,
            cluster=None,
            alpha=self.method.inference.alpha,
            name=name,
            gradient=gradient,
            transform=transform,
        )
        return replace(
            derived, support=replace(derived.support, reason=_support(contrast=True).reason)
        )

    def ratio(self, numerator: str, denominator: str, **kwargs: Any) -> ParameterEstimate:
        """Refuse a ratio: only the difference scale is derived.

        Parameters
        ----------
        numerator : str
            The numerator's name.
        denominator : str
            The denominator's name.
        **kwargs : Any
            Ignored.

        Returns
        -------
        ParameterEstimate
            Never returns.

        Raises
        ------
        CapabilityError
            Always.
        """
        from ..exceptions import CapabilityError
        from ..study import TRIAL_RATIO_REFUSAL

        raise CapabilityError.from_refusal(TRIAL_RATIO_REFUSAL)

    # ---------------------------------------------------------- fit artifacts

    @property
    def working_models(self) -> tuple[WorkingModel, ...]:
        """The working models each fold selected, with their coefficients."""
        return self.fit.working_models

    @property
    def folds(self) -> Folds:
        """The outer split of the fit."""
        return self.fit.folds

    def support_report(self) -> AdaptiveTMLESupport:
        """The overlap of the trial with the external rows (A3) and the trial's arms.

        Returns
        -------
        AdaptiveTMLESupport
            The engine's record of both.
        """
        d = self.fit.diagnostics
        return AdaptiveTMLESupport(
            n=d.n,
            n_trial=d.n_trial,
            n_external=d.n_external,
            n_external_treated=d.n_external_treated,
            controls_only=d.controls_only,
            external_source_min=d.external_source_min,
            external_source_quantiles=d.external_source_quantiles,
            external_source_below_floor=d.external_source_below_floor,
            trial_row_treatment_range=d.trial_row_treatment_range,
            population=self.fit.population,
        )

    def score_report(self) -> AdaptiveTMLEScoreReport:
        """The score equations at the end of the fit, with the stopping rule's threshold.

        Returns
        -------
        AdaptiveTMLEScoreReport
            The four score means and the threshold.
        """
        scores = self.fit.scores
        return AdaptiveTMLEScoreReport(
            effect_model=scores.effect_model,
            bias_model=scores.bias_model,
            source=scores.source,
            influence=scores.influence,
            tolerance=scores.threshold,
            converged=self.fit.converged,
        )

    def nuisance_report(self) -> AdaptiveTMLENuisanceReport:
        """The learners and the working models each fold selected.

        Returns
        -------
        AdaptiveTMLENuisanceReport
            One record per selection.
        """
        from .._summary._learners import learner_name

        folds = tuple(
            WorkingModelFold(
                fold=model.fold,
                selection_rows=model.selection_rows,
                effect_columns=model.effect_columns,
                bias_columns=model.bias_columns,
                effect_penalty=float(model.effect.penalty),
                bias_penalty=float(model.bias.penalty),
                effect_risk=float(np.min(model.effect.risk)),
                bias_risk=float(np.min(model.bias.risk)),
            )
            for model in self.fit.working_models
        )
        return AdaptiveTMLENuisanceReport(
            learners=tuple(
                (role, learner_name(learner)) for role, learner in self.learners.items()
            ),
            folds=folds,
            n_folds=self.fit.folds.n_folds,
        )

    def corrections_report(self) -> AdaptiveTMLECorrections:
        """The updates after selection: the trial-membership passes and the model steps.

        Returns
        -------
        AdaptiveTMLECorrections
            The engine's targeting record.
        """
        fit = self.fit
        return AdaptiveTMLECorrections(
            epsilon=tuple(float(e) for e in fit.epsilon),
            epsilon_effect=None if fit.epsilon_effect is None else float(fit.epsilon_effect),
            epsilon_bias=tuple(float(e) for e in fit.epsilon_bias),
            passes=fit.passes,
            converged=fit.converged,
        )

    # ------------------------------------------------------------- assessment

    @property
    def diagnostics(self) -> Any:
        """The support, score, working-model and update diagnostics of the fit."""
        from ..assessment import DiagnosticsFacade

        return DiagnosticsFacade(self)

    def validate(self) -> Any:
        """Run the inexpensive default battery without refitting.

        Returns
        -------
        ValidationReport
            One item per validated check, read off the stored fit.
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

        Every sensitivity row refuses on this fit: no bound is derived for an adaptive
        working-model fit.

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
        from ..assessment import assess_result

        return assess_result(
            self,
            include_refits=include_refits,
            include_retargets=include_retargets,
            arguments=arguments,
            random_state=random_state,
        )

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

    # ------------------------------------------------------------- output

    def save(self, path: Any) -> Any:
        """Persist the fitted result to a trusted joblib artifact.

        The artifact records :data:`cleverly.__version__`. A load by a different version
        warns with :class:`~cleverly.exceptions.VersionMismatchWarning`.

        Parameters
        ----------
        path : path-like
            Destination file.

        Returns
        -------
        Path
            The destination path.
        """
        from .serialize import save as _save

        return _save(self, path)

    def to_frame(self) -> Any:
        """One row per reported parameter, in the backend the data came from.

        Returns
        -------
        dataframe
            The columns of a point-treatment report, plus ``population`` and ``form``.
        """
        rows = [estimate.to_dict() for estimate in self.estimates.values()]
        payload = columns_of(rows)
        payload["population"] = [self.fit.population for _ in rows]
        payload["form"] = [self.fit.form for _ in rows]
        return self.data.frame_like(payload)

    def plot(self, **kwargs: Any) -> Any:
        """Plot the trial effect with its interval (a forest plot).

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.forest`: ``labels=``, ``title=``,
            ``subtitle=``, ``outcome_label=``, ``units=``, ``truth=``, ``include_null=``
            and ``ax=``.

        Returns
        -------
        Figure
            One row for the trial effect. The interval covers the working-model projection;
            :func:`cleverly.plotting.notes` on the figure states that and the
            experimental status.
        """
        from ..plotting import forest

        return forest(self, **kwargs)

    def summary(self, *, detail: Detail = "short") -> Summary:
        """The estimate, the trial and external rows, and what the interval covers.

        Parameters
        ----------
        detail : {"short", "full"}, default="short"
            ``"full"`` adds the assumptions and the settings.

        Returns
        -------
        Summary
            The summary. It prints as text and renders as HTML in a notebook.
        """
        from ._atmle_summary import atmle_summary

        return atmle_summary(self, check_detail(detail))

    def __repr__(self) -> str:
        from ._atmle_summary import atmle_repr

        return atmle_repr(self)

    def _repr_html_(self) -> str:
        return self.summary().as_html()


# ----------------------------------------------------------------------- the fit


def _trial_status(data: CausalData) -> InferenceStatus:
    """The trial effect reads both outcome arms in the trial."""
    from ..inference.influence import constant_outcome_cells

    cells = constant_outcome_cells(
        data.outcome, data.treatment, data.source == 1, weights=data.weights, observed=data.observed
    )
    return CONSTANT_ARM_CELL_STATUS if cells else WORKING_MODEL_STATUS


def _support(*, contrast: bool = False) -> Support:
    """The support of every adaptive TMLE estimate: experimental, with the shown reason.

    No support row reads an adaptive TMLE fit, so the label does not depend on the
    configuration. A row would not change it: the ``working_model_projection`` status is a
    shown status, and :func:`cleverly._support.support_for` keeps an estimate with a shown
    status experimental inside any row.
    """
    shown = STATUS_RECORDS[WORKING_MODEL_STATUS].shown_reason
    assert shown is not None
    if contrast:
        shown = (
            f"{vocabulary.WORKING_MODEL_CONTRAST_REASON} It covers the same function of the trial "
            "effect only when the selected working "
            "model approximates the true conditional effect and bias well enough (the "
            "oracle-approximation condition of arXiv:2405.07186v2, Theorem 1), and no data "
            "check can confirm that. F40 in docs/roadmap.md holds the testable condition "
            "that would reopen it."
        )
    return Support(
        "experimental",
        "No support row covers an adaptive TMLE fit. The registered study adaptive-tmle-trial "
        f"measured its intervals at its own simulated laws and settings only. {shown}",
        evidence=("F40",),
    )


def _outer_folds(data: Any, kwargs: dict[str, Any], seed: int, observed: Any) -> Folds:
    """Return the outer split: a supplied plan, one fold holding every row, or a stratified draw."""
    from ..methods import ATMLE_CV_FOLDS_REFUSAL

    plan = kwargs["split_plan"]
    if plan is not None:
        plan.verify(n=data.n, cluster=None)
        realized = plan.validate(
            n=data.n,
            treatment=data.treatment,
            source_fingerprint=data_fingerprint(data),
        )
        if len(realized) != 1:
            raise DataError(
                f"adaptive TMLE takes one outer split; the split plan holds {len(realized)}"
            )
        folds = realized[0]
        if kwargs["form"] == "cv" and folds.n_folds < 3:
            raise MethodConfigurationError.from_refusal(ATMLE_CV_FOLDS_REFUSAL)
        return folds
    if not kwargs["cross_fit"]:
        # Pooled form only (the method refuses cv without folds): every nuisance trains on
        # every row, as the engine does at one fold.
        return Folds.single(data.n)
    return stratified_partition(
        data.source.astype(float),
        data.outcome,
        observed,
        "binomial" if data.family == "binomial" else "gaussian",
        kwargs["n_folds"],
        seed,
    )


@dataclass(frozen=True)
class _TrialPrefix:
    """What the shared prefix of the trial fit and its preview checks and builds."""

    data: CausalData
    estimand: Any
    kwargs: dict[str, Any]
    seed: int
    family: Literal["gaussian", "binomial"]
    learners: dict[str, Any]
    g_bounds: tuple[float, float]
    checked: CheckedInputs


def _check_and_build(effect: IdentifiedEffect, method: AdaptiveTMLEMethod) -> _TrialPrefix:
    """Run every step of :func:`fit_trial_effect` before its first learner.

    :func:`fit_trial_effect` and :func:`plan_trial_effect` both start here, so the preview
    refuses what the fit refuses before it trains a model: a classifier outcome learner on
    an outcome that is not binary, the learner specifications, the
    propensity bounds, the outer split, and every input check of
    :func:`~cleverly.estimators.atmle.fit_adaptive_tmle`.
    """
    from ..data.causal_data import CausalData
    from ..study import TrialATE

    study = effect._study
    assert study is not None
    data = study.data
    estimand = effect.estimand
    assert isinstance(data, CausalData) and data.source is not None
    assert isinstance(estimand, TrialATE)
    kwargs = method.estimator_kwargs()
    # A classifier's predict() is a class label, not the conditional mean the outcome
    # regressions need (X154-F6).
    refuse_classifier_outcome(kwargs["outcome_learner"], data.family)
    seed = kwargs["random_state"]
    seed = _fresh_seed() if seed is None else int(seed)
    family: Literal["gaussian", "binomial"] = (
        "binomial" if data.family == "binomial" else "gaussian"
    )
    outcome_task = "classification" if family == "binomial" else "regression"
    inner = kwargs["inner_folds"]

    def resolved(spec: Any, task: Any) -> Any:
        return resolve_learner(spec, task=task, n_folds=inner, random_state=seed)

    learners: dict[str, Any] = {
        "outcome": resolved(kwargs["outcome_learner"], outcome_task),
        "treatment": resolved(kwargs["treatment_learner"], "classification"),
        "trial membership": resolved(kwargs["source_learner"], "classification"),
    }
    missing = effect.functional.missingness is not None
    if missing:
        learners["missingness"] = resolved(kwargs["missingness_learner"], "classification")
    g_bounds = resolve_g_bounds(kwargs["g_bounds"], data.n)
    split = _outer_folds(data, kwargs, seed, data.observed if missing else None)
    checked = check_adaptive_inputs(
        data.outcome,
        data.treatment,
        data.source.astype(float),
        data.covariates,
        observed=data.observed if missing else None,
        missingness_learner=learners.get("missingness"),
        form=kwargs["form"],
        population=estimand.population,
        force_arm=kwargs["force_arm"],
        folds=split,
        n_folds=split.n_folds,
        random_state=seed,
        outcome_family=family,
        covariate_names=data.covariate_names,
    )
    return _TrialPrefix(data, estimand, kwargs, seed, family, learners, g_bounds, checked)


def plan_trial_effect(effect: IdentifiedEffect, method: AdaptiveTMLEMethod) -> PlannedFits:
    """The learner fits :func:`fit_trial_effect` would make, counted without fitting.

    Each call of the nuisance fit trains the treatment learner, the trial-membership learner
    twice (``pi`` and ``pibar``) and the outcome learner twice, or once with the missingness
    learner once under missing outcomes.  The pooled form makes one call per outer fold;
    the cross-validated form adds one per pair of outer folds.  The working models are
    selected by an in-house lasso, which fits no learner.

    Parameters
    ----------
    effect : IdentifiedEffect
        The identified trial effect, bound to its study.
    method : AdaptiveTMLEMethod
        The declared method.

    Returns
    -------
    PlannedFits
        The record.
    """
    from .._planned_fits import FitCounter, PlanBuilder
    from .._summary._learners import learner_name

    prefix = _check_and_build(effect, method)
    kwargs = prefix.kwargs
    declared = kwargs["random_state"]
    state: Literal["realized", "outer realized", "one draw"] = (
        "realized"
        if declared is not None
        else "outer realized"
        if kwargs["split_plan"] is not None
        else "one draw"
    )
    outcome_task: Task = "classification" if prefix.family == "binomial" else "regression"
    outcome = prefix.learners["outcome"]
    treatment = prefix.learners["treatment"]
    source = prefix.learners["trial membership"]
    observing = prefix.learners.get("missingness")
    split = prefix.checked.split
    y, a, s, seen = prefix.checked.y, prefix.checked.a, prefix.checked.s, prefix.checked.seen
    counter = FitCounter(weights=np.ones(y.size), groups=None, seed_fixed=state == "realized")
    controls_only = not bool(np.any((s == 0.0) & (a == 1.0)))
    assignment = np.asarray(split.assignment)
    every = np.arange(y.size)
    trains = [
        every if split.n_folds == 1 else np.flatnonzero(assignment != v)
        for v in range(split.n_folds)
    ]
    pairs = (
        [
            np.flatnonzero((assignment != u) & (assignment != v))
            for u in range(split.n_folds)
            for v in range(u + 1, split.n_folds)
        ]
        if kwargs["form"] == "cv"
        else []
    )
    builder = PlanBuilder()
    for rows_list, scope in (
        (trains, "per outer fold"),
        (pairs, "per pair of outer folds, for the working-model selection"),
    ):
        for train in rows_list:
            members = train[a[train] == 0.0] if controls_only else train
            builder.add(
                "treatment_learner",
                f"treatment mechanism, {scope}",
                learner_name(kwargs["treatment_learner"]),
                counter.one(treatment, a, train, task="classification", route_groups=False),
            )
            count = counter.one(source, s, members, task="classification", route_groups=False)
            count.add(counter.one(source, s, train, task="classification", route_groups=False))
            builder.add(
                "source_learner" if method.source_learner is not None else "treatment_learner",
                f"trial membership, with and without the arm, {scope}",
                learner_name(kwargs["source_learner"]),
                count,
            )
            if seen is None:
                fits = counter.one(outcome, y, train, task=outcome_task, route_groups=False)
                builder.add(
                    "outcome_learner",
                    f"outcome regression, with and without the arm, {scope}",
                    learner_name(kwargs["outcome_learner"]),
                    fits.scaled(2),
                )
                continue
            assert observing is not None
            builder.add(
                "outcome_learner",
                f"outcome regression on the observed rows, {scope}",
                learner_name(kwargs["outcome_learner"]),
                counter.one(outcome, y, train[seen[train]], task=outcome_task, route_groups=False),
            )
            builder.add(
                "missingness_learner",
                f"outcome observed, {scope}",
                learner_name(kwargs["missingness_learner"]),
                counter.one(
                    observing,
                    seen.astype(float),
                    train,
                    task="classification",
                    route_groups=False,
                ),
            )
    builder.multiply("outer folds", split.n_folds)
    selections = split.n_folds if kwargs["form"] == "cv" else 1
    builder.search(
        "ATMLE working-model penalty path (effect and bias models, per selection)",
        2 * selections,
        False,
        0,
    )
    from .atmle import (
        _N_LAMBDA,
        _parallel_route,
        _picklable,
        _resolved_jobs,
        _route_peak,
        selection_budget,
    )

    inner = kwargs["inner_folds"]
    budget = selection_budget(
        prefix.checked.w,
        split,
        kwargs["form"],
        kwargs["basis"],
        prefix.seed,
        controls_only,
        inner,
        missing=prefix.checked.seen is not None,
    )
    jobs = _resolved_jobs(kwargs.get("n_jobs", 1))
    route = _parallel_route(
        budget,
        jobs,
        prefix.checked.w,
        inner,
        kwargs.get("max_memory_bytes"),
        jobs > 1 and _picklable((kwargs["basis"], budget.bases)),
    )
    q_e, q_b = max(budget.widths, key=lambda pair: pair[1])
    problems = selections * 2 * (inner + 1)
    builder.note(
        f"The working-model lasso solves at most {problems} penalty paths "
        f"({selections} selections, 2 models per selection). Each of {inner} inner folds "
        f"uses the full grid of up to {_N_LAMBDA} penalties. The final path on all selection "
        "rows stops at the first penalty with minimum risk. A grid of zero alone skips "
        "the inner folds and uses one final penalty. These are separate from learner fits "
        "and do not predict solver iterations or elapsed time. The dictionaries have up to "
        f"{q_e} effect and {q_b} bias columns before screening. "
        "peak_bytes is its predicted memory, checked before any learner runs. The working "
        "units are checked again at their selected widths after the learners."
    )
    if route[1] > 1:
        builder.note(
            f"n_jobs runs the {route[0]} in {route[1]} worker processes, as many as the memory "
            "budget allows now. The peak_bytes estimate includes workers and the nuisance "
            "map arrays the parent keeps. It excludes memory used to train the learners."
        )
    # Every learner reads the covariates, plus the treatment and trial indicators at most.
    from .._cost_check import fit_threads
    from ..learners._cost import add_shapes, design_shape

    narrow = design_shape(prefix.checked.w)
    if sum(narrow) == 0:
        narrow = (1.0, 0.0, 0.0, 0.0)
    wide = add_shapes(narrow, (2.0, 0.0, 0.0, 0.0))
    return replace(
        builder.build(state, shape=(narrow, wide), threads=fit_threads(method)),
        peak_bytes=_route_peak(budget, route, prefix.checked.w, inner),
    )


@cost_checked_call(lambda **arguments: plan_trial_effect(**arguments), engine="method")
def fit_trial_effect(effect: IdentifiedEffect, method: AdaptiveTMLEMethod) -> AdaptiveTMLEResult:
    """Fit adaptive TMLE for an identified :class:`~cleverly.study.TrialATE`.

    ``None`` learners take the package's default library for the outcome family;
    ``g_bounds="auto"`` resolves at the number of rows.

    Parameters
    ----------
    effect : IdentifiedEffect
        The identified trial effect, bound to its study.
    method : AdaptiveTMLEMethod
        The declared method.

    Returns
    -------
    AdaptiveTMLEResult
        The fitted result.
    """
    from ..study import ParameterKey

    prefix = _check_and_build(effect, method)
    data, estimand, kwargs = prefix.data, prefix.estimand, prefix.kwargs
    seed, family, learners, g_bounds = prefix.seed, prefix.family, prefix.learners, prefix.g_bounds
    checked = prefix.checked
    inner = kwargs["inner_folds"]
    with carried_threads(kwargs["threads_per_fit"]):
        fit = _fit_checked(
            checked,
            outcome_learner=learners["outcome"],
            treatment_learner=learners["treatment"],
            source_learner=learners["trial membership"],
            g_bounds=g_bounds,
            missingness_learner=learners.get("missingness"),
            basis=kwargs["basis"],
            form=kwargs["form"],
            population=estimand.population,
            force_arm=kwargs["force_arm"],
            inner_folds=inner,
            random_state=seed,
            outcome_family=family,
            keep_learners=kwargs.get("keep_learners", False),
            max_memory_bytes=kwargs.get("max_memory_bytes"),
            n_jobs=kwargs.get("n_jobs", 1),
        )
    alpha = method.inference.alpha
    n = data.n
    estimate = ParameterEstimate(
        name="ate",
        psi=fit.estimate,
        influence_curve=fit.influence_curve,
        variance=float(fit.std_error**2),
        n=n,
        n_clusters=n,
        scale="difference",
        alpha=alpha,
        # The cv form's variance is the mean of the folds' centred variances over n, the
        # fold-centred form of the fold-evaluated rule, which reads the validation folds.
        covariance_rule="fold_evaluated" if fit.form == "cv" else "second_moment",
        partition=(
            FoldPartition(tuple(test for _, test in fit.folds), form="fold_centered")
            if fit.form == "cv"
            else None
        ),
        inference=_trial_status(data),
        support=_support(),
        outcome_family=family,
    )
    from .._cautions import Caution, limit_caution, overlap_cautions
    from ..inference._readings import annotate
    from ..inference.thin_data import (
        half_weight_followers,
        limit_bias,
        one_follower_shift,
        rarer_events,
        unseen_error,
    )

    items = []
    if not fit.converged:
        items.append(Caution("not_solved", "not_solved", fit.passes, None, "trial targeting"))
    trial = checked.s == 1
    observed = trial if checked.seen is None else trial & checked.seen
    error = unseen_error(checked.y[observed], binary=family == "binomial")
    notes = []
    if estimand.population != "trial" or error is None:
        notes.append("poor_overlap one-follower shift not checked for trial arm means.")
        notes.append("limits_bind not checked for trial arms.")
    for arm in (0, 1):
        g = fit.treatment_probability[trial]
        raw = g if arm else 1 - g
        limited = np.clip(raw, *fit.probability_bounds)
        if fit.missingness_raw is not None:
            response = fit.missingness_raw[trial]
            raw = raw * response
            limited = limited * np.clip(response, *fit.probability_bounds)
        if limited.size and np.all(limited > 0):
            where = f"trial arm {data.arm_label(arm)}"
            share = shift = None
            if estimand.population == "trial" and error is not None:
                h = np.ones_like(raw)
                se = estimate.plugin_std_error
                share = one_follower_shift(1 / limited, raw, h, 1.0, len(h))
                if share is not None and se > 0 and np.isfinite(se):
                    shift = share * error / se
                else:
                    notes.append(f"poor_overlap one-follower shift not checked for {where}.")
                # The trial retains outcome predictions at the received treatment only.
                bias = limit_bias(h, raw, limited, None, error, se)
                items.extend(limit_caution(where, bias))
                if bias is None:
                    notes.append(f"limits_bind not checked for {where}.")
            items.extend(
                overlap_cautions(where, half_weight_followers(1 / limited, raw), shift, share)
            )
        mask = trial & (checked.a == arm)
        if checked.seen is not None:
            mask &= checked.seen
        if family == "binomial" and np.any(mask):
            count = rarer_events(checked.y[mask])
            if count < 10:
                items.append(
                    Caution(
                        "thin_data",
                        "few_events",
                        count,
                        10,
                        f"trial arm {data.arm_label(arm)}",
                        non_events=bool(checked.y[mask].mean() > 0.5),
                    )
                )
    estimate = annotate(estimate, items, notes)
    levels = tuple(data.treatment_levels)
    provenance = record(
        data, fit.folds, random_state=seed, run_id=method.runtime.run_id, learners=(method,)
    )
    from dataclasses import replace

    provenance = replace(
        provenance,
        protocol_fingerprint=None if effect.protocol is None else effect.protocol.fingerprint,
    )
    return AdaptiveTMLEResult(
        estimates={"ate": estimate},
        fit=fit,
        data=data,
        identified_effect=effect,
        method=method,
        parameter_keys={
            "ate": ParameterKey("ate", "ate", axis="arm", value=levels[1], reference=levels[0])
        },
        provenance=provenance,
        learners=learners,
        g_bounds=g_bounds,
    )


def refit_trial_effect(
    result: AdaptiveTMLEResult,
    *,
    data: Any = None,
    learners: dict[str, Any] | None = None,
    folds: Folds | None = None,
    frozen: bool = True,
    random_state: int | None = None,
) -> AdaptiveTMLEResult:
    """Refit ``result``'s trial effect for the learner tools (X130 Part D plan 3.5).

    With ``frozen``, every selection keeps the fit's working models
    (:attr:`AdaptiveTMLEFit.working_models`), so the refit is the TMLE of the fit's own
    projection ``Psi_{M_w}``: the nuisances refit and the working models do not.

    Parameters
    ----------
    result : AdaptiveTMLEResult
        The fit.
    data : CausalData or None
        The rows to refit, ``result.data`` when ``None``.
    learners : dict of str to Any or None
        Learners by role (``"outcome"``, ``"treatment"``, ``"trial membership"``,
        ``"missingness"``) in place of the fit's; the others keep the fit's.
    folds : Folds or None
        The outer split; the fit's own on ``result.data`` when ``None``.
    frozen : bool
        Keep the fit's working models.
    random_state : int or None
        The seed of the selection's inner split; the fit's own when ``None``.

    Returns
    -------
    AdaptiveTMLEResult
        The refit, with ``fit``, ``estimates`` and ``learners`` replaced.
    """
    from dataclasses import replace

    from ..study import TrialATE

    method, estimand = result.method, result.identified_effect.estimand
    assert isinstance(estimand, TrialATE)
    kwargs = method.estimator_kwargs()
    data = result.data if data is None else data
    split = result.fit.folds if folds is None else folds
    own = result.provenance.random_state
    seed = int(own if random_state is None else random_state)  # type: ignore[arg-type]
    family: Literal["gaussian", "binomial"] = (
        "binomial" if data.family == "binomial" else "gaussian"
    )
    roles = {**result.learners, **(learners or {})}
    # A role passed as ``None`` is the default library, resolved as the fit resolves it (the
    # learner checks' "default library" swap).
    outcome_task: Literal["regression", "classification"] = (
        "classification" if family == "binomial" else "regression"
    )
    tasks: dict[str, Literal["regression", "classification"]] = {"outcome": outcome_task}
    roles = {
        role: resolve_learner(
            learner,
            task=tasks.get(role, "classification"),
            n_folds=kwargs["inner_folds"],
            random_state=seed,
        )
        if learner is None
        else learner
        for role, learner in roles.items()
    }
    refuse_classifier_outcome(roles["outcome"], data.family)
    missing = "missingness" in roles
    checked = check_adaptive_inputs(
        data.outcome,
        data.treatment,
        data.source.astype(float),
        data.covariates,
        observed=data.observed if missing else None,
        missingness_learner=roles.get("missingness"),
        form=kwargs["form"],
        population=estimand.population,
        force_arm=kwargs["force_arm"],
        folds=split,
        n_folds=split.n_folds,
        random_state=seed,
        outcome_family=family,
        covariate_names=data.covariate_names,
    )
    with carried_threads(kwargs["threads_per_fit"]):
        fit = _fit_checked(
            checked,
            outcome_learner=roles["outcome"],
            treatment_learner=roles["treatment"],
            source_learner=roles["trial membership"],
            g_bounds=result.g_bounds,
            missingness_learner=roles.get("missingness"),
            basis=kwargs["basis"],
            form=kwargs["form"],
            population=estimand.population,
            force_arm=kwargs["force_arm"],
            inner_folds=kwargs["inner_folds"],
            random_state=seed,
            outcome_family=family,
            working_models=result.fit.working_models if frozen else None,
            max_memory_bytes=kwargs.get("max_memory_bytes"),
            n_jobs=kwargs.get("n_jobs", 1),
        )
    original = result.estimates["ate"]
    estimate = replace(
        original,
        inference=_trial_status(data),
        psi=fit.estimate,
        influence_curve=fit.influence_curve,
        variance=float(fit.std_error**2),
        n=data.n,
        n_clusters=data.n,
    )
    return replace(result, estimates={"ate": estimate}, fit=fit, data=data, learners=roles)
