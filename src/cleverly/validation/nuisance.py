r"""Are the nuisance models any good?

TMLE is doubly robust, not magic.  Under identification and positivity the point
estimate is consistent if *one* of ``g`` and ``Qbar`` is consistent; asymptotic
linearity and a valid Wald interval need both, converging fast enough that the
*product* of their errors is ``o(n^{-1/2})``.

The gap between those two is the reason to read these numbers.  In the doubly-robust-
but-not-efficient case -- one nuisance inconsistent -- the estimate still converges to
the truth, but the influence-curve standard error generally does not describe it, so the
reported interval is not merely wide, it is wrong.  Double robustness protects the point
estimate, not the inference.  These diagnostics use the out-of-fold predictions the fit
already produced, so they cost nothing.

What each number is for:

**Propensity model discrimination (AUC).**  Not "higher is better".  For an ordinary
estimated treatment law, an AUC near 0.5 means treatment is close to randomised given
``W``, while an AUC near 1 can signal poor overlap.  A C-TMLE propensity is instead a
selected working mechanism: its AUC describes the denominator the method used, not
treatment given the complete adjustment set.  Read either case together with
:meth:`~cleverly.assessment.DiagnosticsFacade.support`.

**Calibration.**  The clever covariate divides by ``g(W)``, so the spread of the predicted
probabilities matters as well as their order.  ``calibration_slope`` is the slope of a logistic
recalibration of the label on ``logit(p)``, with one intercept per validation fold (Cox, 1958;
Riley et al., 2021, Section 2.1.2).  A slope below 1 says the predictions are more extreme than
the observed rates, and a slope above 1 says they are more moderate.  The slope measures spread,
not specification: the population slope of any logistic maximum-likelihood limit with an
intercept is 1, whether the model is correct or not.  Estimation noise also puts the
out-of-fold slope of a *correct* model below 1 when the signal is weak.  The rule in
:attr:`NuisanceDiagnostics.findings` therefore asks for an interval, not a point in a band,
and the finding is a prompt to review the learner rather than evidence against the weights.
C-TMLE's selected working mechanism keeps the same descriptive values without the rule.  The
calibration table shows *where* predictions differ from observations.

The out-of-fold outcome regression of a continuous or bounded outcome gets the same test, from a
least-squares recalibration of the outcome on the prediction with one intercept per validation
fold and the same cluster-aware sandwich.  A binary outcome's regression is a probability model
and takes the logistic slope above.  Every tested slope is one member of the Bonferroni family,
so the critical value of each finding depends on how many models the fit tests.

**Outcome model R-squared / Brier score.**  Bounds how much variance reduction the
targeting step can buy.  A near-zero R-squared means the estimate is effectively
inverse-probability weighting, with the variance that implies.

**Super Learner weights.**  Which candidates the ensemble actually used.  All weight
on ``mean`` is a warning: nothing in the library predicted better than the marginal
average, so the adjustment is doing very little.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from scipy.special import expit
from scipy.stats import norm

from .._continuous_survival_family import refuse_continuous_survival
from .._inference_status import (
    InferenceStatus,
    display_status,
    is_labelled,
    status_record,
    supplies_inference,
)
from .._summary import Detail, Summary, check_detail
from .._trial_family import refuse_augmented_trial
from .._typing import BoolArray, FloatArray, IntArray
from ..data.weighting import REPORTED_DRAW
from ..inference.cluster import influence_variance
from ..inference.influence import spread_name
from ..utils.bounds import logit
from ..utils.frames import emit_frame
from ..utils.records import sentinel_equality

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..data.causal_data import CausalData
    from ..estimators._nuisance import NuisanceEstimates
    from ..estimators.base import TMLEResult
    from ..estimators.ctmle import CTMLEDerivativeFit, CTMLEOutcomeAdaptiveFit, CTMLESelection
    from ._weight_calibration import InverseWeightCalibration, InverseWeightTest

__all__ = [
    "NO_OUTCOME_REGRESSION",
    "NUISANCE_SELECTION_MISSING",
    "SPREAD_NOT_FINITE",
    "SPREAD_NO_PARAMETERS",
    "SPREAD_SINGLE_DRAW",
    "SPREAD_UNAVAILABLE_DRAWS",
    "TMLE_CONSTANT_TARGET_IN_FOLD",
    "NuisanceDiagnostics",
    "NuisanceModelReport",
    "RepeatSpreadRow",
    "nuisance_diagnostics",
]

#: Number of bins in the calibration table.
_CALIBRATION_BINS = 10

# ------------------------------------------------------------------ omission reasons
#
# Named for the reason :data:`~cleverly.data.weighting.SCORE_LOAD_MISSING` and its
# siblings are: the producer here, the consumers in
# :func:`~cleverly.validation.nuisance.NuisanceDiagnostics.summary` and
# :mod:`cleverly.assessment`, and the test that asserts a report states its cause all name
# one object rather than three hand-written copies of one sentence.

#: The fit declares itself collaborative and retains no ``ctmle`` artifact to describe.
NUISANCE_SELECTION_MISSING = "the fitted result retains no ctmle method artifact"

#: The fit is an AdaptiveIPTW fit, which weights the observed outcomes and fits none.
NO_OUTCOME_REGRESSION = "AdaptiveIPTW fits no outcome regression"

#: The policy fit read its ratio by classification, so it fitted no treatment model.
NUISANCE_CLASSIFIER_RATIO = (
    "the policy ratio comes from a classifier that tells each row's policy dose "
    "from its observed dose, so no separate treatment model is fitted"
)

#: A training fold of a cross-fitted fit held one value, 0 or 1, of the binary outcome while
#: the sample did not.  That fold's outcome regression is the value, so the fold fitted no
#: learner and its held-out rows start the targeting step there.  The point-treatment twin of
#: :data:`~cleverly.validation.longitudinal.LONGITUDINAL_CONSTANT_TARGET_IN_FOLD`.
TMLE_CONSTANT_TARGET_IN_FOLD = (
    "a training fold holds the same 0 or 1 outcome, its regression is that value"
)

#: The fit drew the cross-fitting split once, so there is no between-draw spread. Not a
#: fault: it is the ordinary state of an ordinary fit.
SPREAD_SINGLE_DRAW = "the fit used one cross-fitting draw"

#: Prefix naming the parameters some draw did not report, so their spread is over fewer
#: draws than the fit made and is not computed at all.
SPREAD_UNAVAILABLE_DRAWS = "draw-specific estimates are unavailable for: "

#: Prefix naming the parameters whose spread exists but is not finite. A ratio-scale draw
#: at or below zero has no inference-scale value, and a non-finite ``psi`` has none on any
#: scale, so :meth:`~cleverly.estimators.TMLEResult.repeat_spread` yields ``nan`` there.
SPREAD_NOT_FINITE = "the split spread is not finite for: "

#: The result reports no parameter, so there is nothing to take a spread of.
SPREAD_NO_PARAMETERS = "no reported parameter is available"

#: Every validation fold holds one predicted value, so the fold intercepts absorb all of the
#: variation and no slope is identified.  A mean-only learner and an intercept-only C-TMLE
#: mechanism reach this state.
CALIBRATION_CONSTANT_WITHIN_FOLDS = "the predictions are constant within every fold"

#: In every fold, one threshold on ``logit(p)`` splits the labels, in the same direction in
#: every fold.  The likelihood then rises without bound as the slope grows, so no slope
#: exists.  The Newton fit still meets its score tolerance there, at a very large slope.
CALIBRATION_SEPARATED = "the predictions separate the labels within every fold"

#: The Newton fit of the recalibration model stopped before its score reached tolerance.
#: Separation does not cause this (see :data:`CALIBRATION_SEPARATED`), and neither does a fold
#: whose labels are all one class: its intercept grows and the score still reaches tolerance.
CALIBRATION_NOT_CONVERGED = "the recalibration fit did not converge"

#: The recalibration information matrix has no inverse at the fitted coefficients.
CALIBRATION_SINGULAR = "the recalibration information matrix is singular"

#: Prefix of the reason a finite slope has no finite standard error, followed by the cause.
CALIBRATION_NO_STANDARD_ERROR = "the slope has no finite standard error: "

#: Family-wise level of the calibration-slope rule.  :attr:`NuisanceDiagnostics.findings` splits
#: it over the models it tests (Bonferroni).  On the calibrated laws of the calibration-slope
#: study the warning rate is consistent with 0.05, and the study bounds it at 0.10.
CALIBRATION_FAMILY_ALPHA = 0.05

#: Within-fold standard deviation of ``logit(p)`` at or below which a fold counts as constant.
#: Floating-point noise in a constant prediction sits near ``1e-15``, and any fitted model that
#: reads a covariate sits many orders of magnitude above this.
_CONSTANT_LOGIT_SPREAD = 1e-10

#: Relative within-fold standard deviation of a regression's prediction at or below which a
#: fold counts as constant, the regression counterpart of :data:`_CONSTANT_LOGIT_SPREAD`.
_CONSTANT_PREDICTION_SPREAD = 1e-10

TreatmentModelRole = Literal[
    "estimated_treatment_law", "declared_treatment_law", "collaborative_working_model"
]

#: Whether the report's predictions were made out of fold or on the rows each model trained on.
EvaluationBasis = Literal["out_of_fold", "in_sample"]


@dataclass(frozen=True)
class NuisanceModelReport:
    """Fit quality for one nuisance model.

    Parameters
    ----------
    name : str
        Which nuisance this report describes.
    kind : str
        Whether it is a regression or a classification.
    metrics : dict of str to float
        Fit metrics at the report's evaluation rows.
    calibration : dict of str to list of float
        Binned mean prediction and observed rate.
    learner_weights : dict of str to float
        Ensemble weight per candidate.
    learner_risks : dict of str to float
        Cross-validated risk per candidate.
    calibration_omission : str or None
        Why a probability report, or a point-treatment outcome regression, has no
        ``calibration_slope``, for example :data:`CALIBRATION_CONSTANT_WITHIN_FOLDS`. ``None``
        when the slope is available or the report carries no tested slope.
    evaluation : {"out_of_fold", "in_sample"} or None, default=None
        Whether the predictions this report reads were made out of fold, as
        :attr:`NuisanceDiagnostics.evaluation` records for the whole fit. ``None`` when the
        report was built outside a point-treatment fit's diagnostics.
    learner_loss : str or None, default=None
        The loss the Super Learner scored ``learner_risks`` under (``"mse"`` or
        ``"neg_log_likelihood"``), or ``None`` without a Super Learner or when its fits
        disagree.
    fold_omission : str or None, default=None
        Why some folds fitted no learner for this model, for example
        :data:`TMLE_CONSTANT_TARGET_IN_FOLD`. ``None`` when every fold fitted one.
    omitted_folds : tuple of int, default=()
        The one-based folds ``fold_omission`` applies to. Empty when it is ``None``.
    slope_one_in_sample : bool, default=False
        Whether this in-sample probability report comes from an unpenalized two-class logistic
        regression with an intercept, fitted on the rows the report reads, whose calibration
        slope is then exactly 1 by its score equations (Riley et al., 2021, Section 2.1.2).
        ``False`` for any other learner, a penalized or class-weighted fit, a one-vs-rest arm of
        a multi-class mechanism, a declared or collaborative treatment mechanism, and
        out-of-fold predictions.
    """

    name: str
    kind: str
    metrics: dict[str, float]
    calibration: dict[str, list[float]]
    learner_weights: dict[str, float]
    learner_risks: dict[str, float]
    calibration_omission: str | None = None
    evaluation: EvaluationBasis | None = None
    learner_loss: str | None = None
    fold_omission: str | None = None
    omitted_folds: tuple[int, ...] = ()
    slope_one_in_sample: bool = False

    def row(self) -> list[str]:
        """Return this model's metrics as one row of the diagnostics table.

        Returns
        -------
        list of str
            The formatted cells, in the column order
            :meth:`NuisanceDiagnostics.summary` prints. A cell with no finite value reads
            ``"-"``.
        """
        return [self.name] + [
            f"{self.metrics[key]:.4f}"
            if key in self.metrics and np.isfinite(self.metrics[key])
            else "-"
            for key in _TABLE_METRICS
        ]

    def plot(self, **kwargs: Any) -> Any:
        """Plot the observed rate against the predicted probability, bin by bin.

        Parameters
        ----------
        **kwargs
            Passed to :func:`cleverly.plotting.calibration`: ``title=`` and ``ax=``.

        Returns
        -------
        Figure
            One panel with the bins sized by their row count and the 45-degree line of
            perfect calibration. The subtitle gives the logistic calibration slope of
            out-of-fold predictions; an in-sample report shows none.

        Raises
        ------
        ValueError
            When the model is a conditional mean, which has no probability to calibrate.

        Examples
        --------
        >>> import matplotlib
        >>> matplotlib.use("Agg")
        >>> import matplotlib.pyplot as plt
        >>> from sklearn.linear_model import LinearRegression, LogisticRegression
        >>> from cleverly import ATE, CausalStudy, PointTreatment
        >>> from cleverly.datasets import make_linear_ate
        >>> frame, _ = make_linear_ate(n=200, seed=0)
        >>> study = CausalStudy(
        ...     frame,
        ...     design=PointTreatment(
        ...         outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")
        ...     ),
        ... )
        >>> result = study.identify(ATE()).estimate(
        ...     outcome_learner=LinearRegression(),
        ...     treatment_learner=LogisticRegression(max_iter=1000),
        ...     cross_fit=False,
        ...     random_state=0,
        ... )
        >>> report = result.diagnostics.nuisance_models().models[0]
        >>> fig = report.plot()
        >>> fig.axes[0].get_title(loc="left")
        'Treatment model'
        >>> plt.close(fig)
        """
        from ..plotting import calibration

        return calibration(self, **kwargs)

    def __repr__(self) -> str:
        from ._nuisance_summary import report_repr

        return report_repr(self)


#: The metric of each column of :meth:`NuisanceDiagnostics.summary`, after the model name.
_TABLE_METRICS = (
    "auc",
    "brier",
    "log_loss",
    "r2",
    "mse",
    "calibration_slope",
    "calibration_slope_se",
    "regression_slope",
)
_TABLE_HEADER = (
    "model",
    "auc",
    "brier",
    "log_loss",
    "r2",
    "mse",
    "cal_slope",
    "cal_se",
    "reg_slope",
)


def _critical_value(eligible: int) -> float:
    """The two-sided Bonferroni critical value for ``eligible`` tested models."""
    return float(norm.ppf(1.0 - CALIBRATION_FAMILY_ALPHA / (2.0 * eligible)))


def _level_label(eligible: int) -> str:
    """The per-model confidence level of the rule, as ``"97.5%"``."""
    return f"{100.0 * (1.0 - CALIBRATION_FAMILY_ALPHA / eligible):.1f}%"


def _calibration_parts(model: NuisanceModelReport, eligible: int) -> dict[str, Any] | None:
    """The numbers of the calibration-slope finding for one model tested among ``eligible``.

    The interval is the slope plus or minus the Bonferroni critical value times its standard
    error.  A finding needs the interval to lie above 0 and to exclude 1.  An interval that
    reaches 0 shows no detectable association between the predictions and the label.  The slope
    measures the spread of the predictions (Cox, 1958, as Stevens and Poppe, 2020, Section 3,
    report), and a spread says nothing where the predictions carry no signal.  The gate at 0 is
    this package's design decision, not a published rule.  An interval wholly below 0 gets no
    finding either.  The verdict's low-AUC note covers that fit.  ``None`` when no finding
    fires.
    """
    slope = model.metrics.get("calibration_slope", float("nan"))
    std_error = model.metrics.get("calibration_slope_se", float("nan"))
    if not (np.isfinite(slope) and np.isfinite(std_error)):
        return None
    half = _critical_value(eligible) * std_error
    low, high = slope - half, slope + half
    if low <= 0.0 or low <= 1.0 <= high:
        return None
    return {
        "observed": "rates" if model.kind == "probability" else "means",
        "slope": slope,
        "low": low,
        "high": high,
        "level": _level_label(eligible),
        "extreme": high < 1.0,
        "auc": model.metrics.get("auc", float("nan")),
        "weight": model.metrics.get("largest_inverse_weight", float("nan")),
    }


def _calibration_finding(model: NuisanceModelReport, eligible: int) -> str | None:
    """The calibration-slope finding for one model tested among ``eligible``, or ``None``."""
    parts = _calibration_parts(model, eligible)
    if parts is None:
        return None
    direction = "more extreme" if parts["extreme"] else "more moderate"
    facts = [
        f"calibration slope {parts['slope']:.2f}",
        f"{parts['level']} interval {parts['low']:.2f} to {parts['high']:.2f}",
    ]
    if np.isfinite(parts["auc"]):
        facts.append(f"AUC {parts['auc']:.3f}")
    if np.isfinite(parts["weight"]):
        facts.append(f"largest untruncated inverse weight {parts['weight']:.3g}")
    note = (
        f"{model.name}: the out-of-fold predictions are {direction} than the observed "
        f"{parts['observed']} "
        f"({', '.join(facts)})."
    )
    if parts["extreme"]:
        note += (
            " Estimation noise can cause this even in a correctly specified model when the "
            "signal is weak or the model has many covariates."
        )
    return note + " Review the learner before you change the model"


def _metric_names(models: Iterable[NuisanceModelReport | None]) -> list[str]:
    """Every metric any report carries, in first-seen order.

    One report need not carry what another does: a regression emits ``mse`` where a
    probability model emits ``brier``, and a multinomial model emits neither.  A frame that
    columns them has to take the union and fill the gaps, which is the same statement for
    the point-treatment table and the longitudinal one, so both read it here.
    """
    names: list[str] = []
    for model in models:
        if model is None:
            continue
        for name in model.metrics:
            if name not in names:
                names.append(name)
    return names


def _is_propensity(model: NuisanceModelReport) -> bool:
    """Whether a report describes a treatment mechanism rather than another nuisance.

    Matches the multi-arm reports too, which are named ``propensity[<label>]``.  This is
    the test for *whose interpretation a role changes*, so it covers every report the role
    applies to: a collaborative fit selects one mechanism however many arms the report
    splits it into.
    """
    return model.name.startswith("propensity")


def _is_binary_propensity(model: NuisanceModelReport) -> bool:
    """Whether a report is the single binary-treatment propensity the AUC rules read.

    Deliberately narrower than :func:`_is_propensity`, and narrow in the way the two AUC
    rules have always been.  Both gates are calibrated against a binary mechanism, and a
    one-vs-rest report is not on that scale: a rare arm separates from the pooled rest
    almost perfectly for the very reason it is rare, so ``0.9`` would fire on the arm
    count rather than on a positivity problem.

    Extending the AUC rules to a K-armed fit needs its own thresholds and its own
    evidence.  Named here so the asymmetry with :func:`_is_propensity` reads as the
    pre-existing scope it is, rather than as something a reader has to rediscover.
    """
    return model.name == "propensity"


@sentinel_equality
@dataclass(frozen=True)
class RepeatSpreadRow:
    r"""Split sensitivity for one parameter in a repeated cross-fitted result.

    Parameters
    ----------
    estimand : str
        Stable alias of the reported parameter.
    n_repeats : int
        Number of cross-fitting split draws on the same sample.
    standard_deviation : float
        Sample standard deviation of :math:`\hat\psi_r` across the draws, on the
        inference scale of the estimand. That is :math:`\log\hat\psi_r` for a ratio, so
        the value is comparable with ``reported_standard_error``.
    reported_standard_error : float
        Standard error on the median-combined result, on the inference scale. On a fit
        that supplies no inference it is the plug-in diagnostic
        :attr:`~cleverly.ParameterEstimate.plugin_std_error`, and
        :meth:`NuisanceDiagnostics.repeat_spread_frame` publishes it as
        ``plugin_standard_error``.
    ratio_to_standard_error : float
        Split standard deviation divided by ``reported_standard_error``. This ratio is
        descriptive and has no pass threshold.
    """

    estimand: str
    n_repeats: int
    standard_deviation: float
    reported_standard_error: float
    ratio_to_standard_error: float

    def row(self) -> list[str]:
        """Return this parameter's spread as one row of the split-sensitivity table.

        Returns
        -------
        list of str
            The formatted cells, in the column order
            :meth:`NuisanceDiagnostics.summary` prints. A cell with no finite value reads
            ``"-"``, as every other table in this package renders a missing cell.
        """
        values = (
            self.standard_deviation,
            self.reported_standard_error,
            self.ratio_to_standard_error,
        )
        return [self.estimand, str(self.n_repeats)] + [
            f"{value:.6g}" if np.isfinite(value) else "-" for value in values
        ]


@dataclass(frozen=True)
class ModelFinding:
    """One finding of the model check, with the numbers its warning reads.

    Parameters
    ----------
    code : str
        The summary's warning code for the finding.
    model : NuisanceModelReport or InverseWeightTest
        The model, or the inverse-weight member, the finding is about.
    text : str
        The sentence :attr:`NuisanceDiagnostics.findings` lists.
    numbers : dict of str to Any
        The numbers the finding read.
    """

    code: str
    model: NuisanceModelReport | InverseWeightTest
    text: str
    numbers: dict[str, Any]


@dataclass(frozen=True)
class NuisanceDiagnostics:
    """Fit quality for every nuisance model in a TMLE fit.

    The metrics are out-of-fold when the fit cross-fitted its nuisances, and in-sample when
    it used one fold.  :attr:`evaluation` records which.

    Parameters
    ----------
    models : tuple of NuisanceModelReport
        One report per fitted nuisance model.
    evaluation : {"out_of_fold", "in_sample"}
        Whether the predictions the reports read were made out of fold. The calibration-slope
        rule tests out-of-fold predictions only, because a slope read on the rows a model was
        fitted to says nothing about new data.
    n_repeats : int
        Cross-fitting draws the fit combined. The reports describe the first.
    backend : str or None
        Dataframe backend :meth:`to_frame` returns when ``data`` is omitted.
    selection : CTMLESelection or CTMLEOutcomeAdaptiveFit or CTMLEDerivativeFit or None
        The fitted :class:`~cleverly.estimators.CTMLESelection`,
        :class:`~cleverly.estimators.CTMLEOutcomeAdaptiveFit` or
        :class:`~cleverly.estimators.CTMLEDerivativeFit`. ``None`` means the method is
        not collaborative, or the stored artifact is unavailable.
    treatment_role : str or None
        One of ``"estimated_treatment_law"``, ``"declared_treatment_law"`` and
        ``"collaborative_working_model"``, or ``None``: the statistical role of the
        propensity predictions in ``models``.  A collaborative working mechanism is not the
        complete treatment law.  A declared treatment law is the known mechanism the data
        declares, and its rows compare that declaration with the observed treatment rather
        than describe a fitted model.
    repeat_spread : tuple of RepeatSpreadRow
        One descriptive split-sensitivity row per reported parameter. A one-draw fit
        retains an empty tuple rather than a false zero spread.
    selection_omission : str or None
        Machine-readable reason an expected C-TMLE artifact is absent.
    repeat_spread_omission : str or None
        Machine-readable reason no split-spread row is available.
    reported_repeat : int
        One-based draw described by the nuisance models and selection artifact.
    outcome_omission : str or None
        The reason the fit has no outcome-regression report, or ``None`` where it has one.
        An AdaptiveIPTW fit fits the treatment and missingness models only.
    treatment_omission : str or None
        The reason the fit has no treatment-model report, or ``None``. A policy fit on the
        classifier route reads its ratio from a classifier and fits no treatment model.
    representers : tuple of RepresenterRow
        On a ``riesz_tmle`` fit, one row per member and stage of the first draw: the tails
        of the representer, the shares at a bound, and for a direct fit the held-out Riesz
        loss, the held-out balance and the tuning (:mod:`cleverly.riesz.report`). Empty on
        another fit.
    inference : str
        The inference status the fit's estimates declare. One of
        :data:`~cleverly.inference.influence.InferenceStatus`, which the
        :doc:`inference reference </technical-reference/inference>` lists. Read here
        rather than off ``treatment_role``, which reads ``"collaborative_working_model"``
        for the outcome-adaptive path as well, and that path has a status of its own.
    weight_calibration : InverseWeightCalibration or None
        The inverse-weight calibration of every mechanism the fit divides by
        (:func:`~cleverly.validation.inverse_weight_calibration`), whose tested members share
        the calibration slopes' Bonferroni family. ``None`` on a fit the tools refuse.
    weight_calibration_omission : str or None
        Why ``weight_calibration`` is ``None``: the refusal's text, or ``None``.
    """

    models: tuple[NuisanceModelReport, ...]
    evaluation: EvaluationBasis
    #: How many cross-fitting draws the fit combined. The reports above describe the
    #: **first** draw, for the reason
    #: :attr:`~cleverly.sensitivity.PositivityReport.n_repeats` gives: a model's
    #: out-of-fold calibration is a property of that model, and one fitted under a
    #: different split is a different model rather than another measurement of the same
    #: one.  Averaging their AUCs would report a number no model achieved.
    n_repeats: int = 1
    #: Name of the dataframe backend the fit's data arrived in, so that
    #: :meth:`to_frame` honours "results come back in the backend you passed in"
    #: without a caller having to thread the container back in by hand.
    backend: str | None = None
    #: The exact method object already retained by the fitted result. Selector paths keep
    #: every candidate and risk rather than flattening the selected index into prose.
    selection: CTMLESelection | CTMLEOutcomeAdaptiveFit | CTMLEDerivativeFit | None = field(
        default=None, compare=False
    )
    #: The propensity report's role. The role changes its interpretation, not its values.
    treatment_role: TreatmentModelRole | None = None
    #: Unlike the nuisance models and selection, these rows read every retained draw.
    repeat_spread: tuple[RepeatSpreadRow, ...] = ()
    selection_omission: str | None = None
    repeat_spread_omission: str | None = None
    #: Nuisance models and the selection artifact describe this draw. One is the only
    #: draw the fitted result retains method-specific extras for.
    reported_repeat: int = REPORTED_DRAW
    outcome_omission: str | None = None
    treatment_omission: str | None = None
    representers: tuple[Any, ...] = ()
    #: Keyed on what the estimates declare rather than on :attr:`treatment_role`, which
    #: cannot tell a selector path from the outcome-adaptive one.
    inference: InferenceStatus = "influence_curve"
    weight_calibration: InverseWeightCalibration | None = field(default=None, compare=False)
    weight_calibration_omission: str | None = None

    def __getitem__(self, name: str) -> NuisanceModelReport:
        for model in self.models:
            if model.name == name:
                return model
        raise KeyError(f"no nuisance model named {name!r}; have {[m.name for m in self.models]}")

    def to_frame(self, data: Any = None) -> Any:
        """Return tabular output in the input dataframe backend.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            One row per nuisance model, with its fit metrics.
        """
        keys = _metric_names(self.models)
        payload: dict[str, Any] = {
            "model": [model.name for model in self.models],
            "kind": [model.kind for model in self.models],
        }
        for key in keys:
            payload[key] = [model.metrics.get(key, float("nan")) for model in self.models]
        return emit_frame(payload, data, backend=self.backend)

    def representer_frame(self, data: Any = None) -> Any:
        """Return one row per member and stage of a ``riesz_tmle`` fit's representer.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            The fields of :class:`~cleverly.riesz.report.RepresenterRow`; no rows on a fit
            of another method.
        """
        from ..riesz.report import representer_frame

        return representer_frame(self.representers, data, self.backend)

    def calibration_frame(self, name: str, data: Any = None) -> Any:
        """Binned observed-vs-predicted table for one model.

        Parameters
        ----------
        name : str
            Which nuisance model to tabulate.
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            One row per bin, with the mean prediction and the observed rate in it.
        """
        payload = dict(self[name].calibration)
        return emit_frame(payload, data, backend=self.backend)

    def weight_calibration_frame(self, data: Any = None) -> Any:
        """Return one row per inverse-weight member.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            :meth:`~cleverly.validation.InverseWeightCalibration.to_frame`.

        Raises
        ------
        ValueError
            When the fit has no inverse-weight reading; the message gives the reason.
        """
        return self._weights().to_frame(data)

    def weight_groups_frame(self, name: str, data: Any = None) -> Any:
        """Return one row per group of one inverse-weight member.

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
            :meth:`~cleverly.validation.InverseWeightCalibration.groups_frame`.

        Raises
        ------
        ValueError
            When the fit has no inverse-weight reading; the message gives the reason.
        """
        return self._weights().groups_frame(name, data)

    def _weights(self) -> InverseWeightCalibration:
        if self.weight_calibration is None:
            raise ValueError(
                "this fit has no inverse-weight reading: "
                f"{self.weight_calibration_omission or 'none was built'}"
            )
        return self.weight_calibration

    def repeat_spread_frame(self, data: Any = None) -> Any:
        """Return one split-sensitivity row per reported parameter.

        Parameters
        ----------
        data : Any
            A dataframe or fitted container whose backend to match. ``None`` uses the
            backend recorded on this object.

        Returns
        -------
        dataframe
            Parameter aliases, draw counts, split standard deviations, reported standard
            errors, and their descriptive ratios. A fit that supplies no inference names
            the last two columns ``plugin_standard_error`` and
            ``ratio_to_plugin_standard_error``, because the number is its plug-in
            diagnostic and not a standard error.
        """
        rows = self.repeat_spread
        payload = {
            "estimand": [row.estimand for row in rows],
            "n_repeats": [row.n_repeats for row in rows],
            "standard_deviation": [row.standard_deviation for row in rows],
            spread_name("reported_standard_error", self.inference): [
                row.reported_standard_error for row in rows
            ],
            spread_name("ratio_to_standard_error", self.inference): [
                row.ratio_to_standard_error for row in rows
            ],
        }
        return emit_frame(payload, data, backend=self.backend)

    @property
    def _working_model(self) -> bool:
        """Whether the propensity reports describe a selected C-TMLE working mechanism."""
        return self.treatment_role == "collaborative_working_model"

    @property
    def _non_inferential(self) -> bool:
        """Whether the fit's estimates carry a diagnostic rather than inference."""
        return not supplies_inference(self.inference)

    @property
    def inference_note(self) -> str | None:
        """The fact a report adds when the fit's estimates carry a labelled status.

        The assessment note the status table records for a fit whose estimates declare
        a labelled status, shown or withheld, and ``None`` otherwise. Keyed on
        :attr:`inference` and not on :attr:`treatment_role`, which the outcome-adaptive
        path shares, and that path has a status of its own. :meth:`summary` and the
        assessment's nuisance-model row both read it here.
        """
        return (
            status_record(self.inference).assessment_note
            if is_labelled(display_status(self.inference))
            else None
        )

    def _working_mechanism(self, model: NuisanceModelReport) -> bool:
        """Whether this report is a collaborative fit's own selected propensity.

        Exactly two claims are suppressed for such a report, and both are claims about
        the *treatment law* that a working mechanism does not make. An intercept-only
        C-TMLE selection legitimately gives an AUC near 0.5 and no calibration slope, and
        a selection that stops at a weak covariate can give a slope far from one. Reporting
        "overlap is excellent" or a calibration finding from those is a false positive about
        a model nobody fitted.

        Nothing else is suppressed. The high-AUC positivity note stays, because
        ``CTMLE._nuisances`` puts the selected mechanism on ``nuisance.propensity`` and it
        is therefore the denominator the clever covariate divides by: an AUC near one
        there means the estimator's own weights are near-degenerate. The Super Learner
        mean-weight note stays too, because it is a fact about a learner library rather
        than an interpretation of the treatment law.
        """
        return self._working_model and _is_propensity(model)

    @property
    def _calibration_tested(self) -> tuple[NuisanceModelReport, ...]:
        """The reports the calibration-slope rule tests.

        Every probability report with a finite slope and standard error, except a C-TMLE
        working mechanism, and every conditional-mean report that carries a tested slope (the
        outcome regression of a continuous or bounded outcome), when the predictions are out of
        fold. An in-sample fit tests none:
        a slope read on the rows a model was fitted to says nothing about new data, and for an
        unpenalized logistic model with an intercept it is exactly 1 (Riley et al., 2021,
        Section 2.1.2).
        The rule splits :data:`CALIBRATION_FAMILY_ALPHA` over the reports this returns, in
        report order.
        """
        if self.evaluation != "out_of_fold":
            return ()
        return tuple(
            model
            for model in self.models
            if model.kind in ("probability", "conditional mean")
            and not self._working_mechanism(model)
            and np.isfinite(model.metrics.get("calibration_slope", float("nan")))
            and np.isfinite(model.metrics.get("calibration_slope_se", float("nan")))
        )

    @property
    def _family_size(self) -> int:
        """The Bonferroni family of the calibration rule: tested slopes and tested members.

        The calibration slopes of :attr:`_calibration_tested` and the inverse-weight members
        whose label-free eligibility holds (out of fold or declared, not selected, at least 40
        clusters when clustered, one group formed) share
        :data:`CALIBRATION_FAMILY_ALPHA`. A slope finding uses :math:`z_{1 - \alpha/(2m)}` and
        a member finding needs :math:`p < \alpha/m`.
        """
        members = 0 if self.weight_calibration is None else len(self.weight_calibration.tested)
        return len(self._calibration_tested) + members

    @property
    def findings(self) -> tuple[str, ...]:
        """Return findings that meet an existing diagnostic warning rule.

        A Riesz fit's flagged representer rows add one finding after the model findings.
        """
        from ._nuisance_summary import representer_flag

        flag = representer_flag(self.representers)
        found = tuple(finding.text for finding in self._findings())
        return found if flag is None else (*found, flag)

    def _findings(self) -> list[ModelFinding]:
        """Each finding with the numbers the summary's warning for it reads."""
        found: list[ModelFinding] = []
        tested = self._calibration_tested
        family = self._family_size
        for model in self.models:
            auc = model.metrics.get("auc")
            if _is_binary_propensity(model) and auc is not None and auc > 0.9:
                found.append(
                    ModelFinding(
                        "separation",
                        model,
                        f"the propensity model separates the arms almost perfectly "
                        f"(AUC {auc:.3f}); this signals a positivity problem, not a good fit",
                        {"auc": auc},
                    )
                )
            if model.name == "missingness" and auc is not None and auc > 0.9:
                found.append(
                    ModelFinding(
                        "recording_separation",
                        model,
                        f"the missingness model predicts almost perfectly (AUC {auc:.3f}); "
                        "some units had virtually no chance of a recorded outcome, so "
                        "1/P(Delta=1|A,W) gives them extreme leverage; check "
                        "res.diagnostics.support()",
                        {"auc": auc},
                    )
                )
            if model in tested:
                parts = _calibration_parts(model, family)
                if parts is not None:
                    text = _calibration_finding(model, family)
                    assert text is not None
                    found.append(ModelFinding("calibration_finding", model, text, parts))
            mean_weight = model.learner_weights.get("mean", 0.0)
            if mean_weight > 0.8:
                found.append(
                    ModelFinding(
                        "mean_only",
                        model,
                        f"{model.name} put {mean_weight:.0%} of its weight on the marginal "
                        "mean; no candidate beat predicting the average, so this model "
                        "contributes little",
                        {"share": mean_weight},
                    )
                )
            r2 = model.metrics.get("r2")
            if model.name == "outcome" and r2 is not None and r2 < 0.05:
                found.append(
                    ModelFinding(
                        "weak_outcome_model",
                        model,
                        f"the outcome model explains little variance (R^2 {r2:.3f}); the "
                        "estimate is close to inverse-probability weighting and will be "
                        "correspondingly noisy",
                        {"r2": r2},
                    )
                )
        if self.weight_calibration is not None:
            from ._weight_calibration import weight_finding

            reading = self.weight_calibration
            found.extend(
                ModelFinding(
                    "inverse_weight_finding",
                    test,
                    weight_finding(test, reading.level),
                    {"level": reading.level},
                )
                for test in reading.tests
                if test.finding
            )
        return found

    @property
    def weak_treatment_models(self) -> tuple[NuisanceModelReport, ...]:
        """The binary treatment models that predict treatment barely better than chance.

        An AUC below 0.55 on the propensity of a fit whose treatment model is fitted for the
        treatment law. A collaborative working mechanism is left out: its AUC describes the
        model the search chose, not the treatment law.
        """
        return tuple(
            model
            for model in self.models
            if _is_binary_propensity(model)
            and not self._working_mechanism(model)
            and model.metrics.get("auc") is not None
            and model.metrics["auc"] < 0.55
        )

    def summary(self, detail: Detail = "short") -> Summary:
        """Return the printed summary of the check.

        Parameters
        ----------
        detail : {"short", "full"}
            ``"short"`` prints one row per model, the reading and the notes. ``"full"`` adds
            what the fit could not report and why.

        Returns
        -------
        Summary
            A ``str`` whose value is the printed text. Its ``facts``, ``tables``,
            ``notes`` and ``reading`` hold the parts as data.
        """
        from ._nuisance_summary import nuisance_summary

        return nuisance_summary(self, check_detail(detail))

    def verdict(self) -> str:
        """The reading of the check: one sentence on what the metrics show.

        Returns
        -------
        str
            The summary's reading. Each finding is a warning of the summary, and
            :attr:`findings` lists them.
        """
        reading = self.summary().reading
        assert reading is not None
        return reading

    def _repr_html_(self) -> str:
        return self.summary().as_html()

    def __repr__(self) -> str:
        from ._nuisance_summary import nuisance_repr

        return nuisance_repr(self)


def _at_realised_treatment(
    data: CausalData, nuisance: NuisanceEstimates, mechanism: Literal["missingness", "intermediate"]
) -> FloatArray:
    r"""A per-treatment mechanism read at the treatment each unit actually received.

    That is the prediction a calibration report has an outcome to compare against: the
    model was fitted on :math:`(A_i, W_i)`, so it is :math:`\hat\pi(A_i, W_i)` that
    :math:`\Delta_i` is evidence about, not the value at some other arm. The intermediate
    mechanism is read as :math:`P(Z = 1 \mid A, W)`, the probability of the label the report
    compares it with.

    On an arm-coded fit the read is the realised-arm accessor of the nuisances
    (:meth:`~cleverly.estimators._nuisance.NuisanceEstimates.missingness_at_realised_arm` and
    its intermediate twin), which reads each arm's own column for every arm and gives
    ``NaN`` at a row whose treatment matches no arm. On a ``policies=`` fit the mechanism is
    ``(n, S + 1)`` and column ``0`` *is* the value at the row's own dose, so there is nothing
    to select.  Reading ``[:, 1]`` there would silently report the mechanism at some shift's
    assigned dose against the observed outcome.
    """
    values = nuisance.missingness if mechanism == "missingness" else nuisance.intermediate
    if not data.has_arms:
        return np.asarray(np.asarray(values, dtype=float)[:, 0], dtype=float)
    realised = (
        nuisance.missingness_at_realised_arm(data.treatment)
        if mechanism == "missingness"
        else nuisance.intermediate_at_realised_arm(data.treatment, 1.0)
    )
    assert realised is not None
    return np.asarray(realised, dtype=float)


def observed_cells(data: Any, cells: Any) -> np.ndarray:
    """``(n,)`` the index in ``cells`` of each row's categorical components, ``-1`` off them.

    Parameters
    ----------
    data : CausalData
        A vector treatment's data.
    cells : tuple of tuple of int
        The observed cells of the categorical components, as
        :class:`~cleverly.interventions.joint_density.JointDensityParts` holds them.

    Returns
    -------
    ndarray
        The cell index per row.
    """
    components = np.asarray(data.treatment_components, dtype=float)
    categorical = [k for k, levels in enumerate(data.component_levels) if levels]
    codes = components[:, categorical]
    out = np.full(codes.shape[0], -1, dtype=np.int64)
    for index, cell in enumerate(cells):
        out[np.all(codes == np.asarray(cell, dtype=float)[None, :], axis=1)] = index
    return out


def cell_label(data: Any, cell: Any) -> str:
    """A report label of one categorical cell, such as ``F=1``.

    Parameters
    ----------
    data : CausalData
        A vector treatment's data.
    cell : tuple of int
        The level codes of the categorical components.

    Returns
    -------
    str
        The label.
    """
    categorical = [k for k, levels in enumerate(data.component_levels) if levels]
    return ", ".join(
        f"{data.component_names[k]}={data.component_levels[k][int(code)]}"
        for k, code in zip(categorical, cell, strict=True)
    )


def _cell_reports(data: Any, nuisance: Any, folds: IntArray) -> list[NuisanceModelReport]:
    """One one-vs-rest probability report per cell of a vector's categorical factor.

    The categorical factor of a vector treatment on the density route is a multinomial over
    the observed cells of its categorical components. Each cell's out-of-fold probability is
    reported against the indicator of that cell, as a K-armed propensity is (X130 Part B). Each
    report is named ``density[cells: <cell>]``, after the nuisance that fits the factor: the
    joint density files the cell model under ``density`` (component ``cells``), so a kept
    learner and its report share one name.
    With two cells the first is left out: its probability and indicator are the second's
    complements, so its calibration slope is the second's and would count twice in the
    Bonferroni family.
    """
    policies = getattr(nuisance, "policies", None)
    joint = None if policies is None else getattr(policies, "joint", None)
    if joint is None or data.treatment_components is None:
        return []
    probabilities = np.asarray(joint.cell_probabilities, dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] < 2:
        return []
    observed = observed_cells(data, joint.cells)
    return [
        _binary_report(
            f"density[cells: {cell_label(data, cell)}]",
            probabilities[:, index],
            (observed == index).astype(float),
            data.weights,
            None,
            inverse_weight_rows="label_one",
            folds=folds,
            cluster=data.cluster,
        )
        for index, cell in enumerate(joint.cells)
        if not (len(joint.cells) == 2 and index == 0)
    ]


def nuisance_diagnostics(result: TMLEResult) -> NuisanceDiagnostics:
    """Fit diagnostics for every nuisance model in the fit.

    On a point TMLE fit the report carries the inverse-weight reading, whose redraws use the
    fit's seed, or fresh entropy on an unseeded fit, and record it.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.

    Returns
    -------
    NuisanceDiagnostics
        One report per nuisance model, read off the stored fits.
    """
    return _nuisance_diagnostics(result)


def _nuisance_diagnostics(
    result: TMLEResult,
    *,
    preview: dict[str, Any] | None = None,
    weight_reading: bool = True,
    weight_seed: int | None = None,
    weight_draws: int | None = None,
) -> NuisanceDiagnostics:
    """:func:`nuisance_diagnostics`, with the inverse-weight reading's private controls.

    The standalone :func:`~cleverly.validation.inverse_weight_calibration` passes its seed and
    draws. The overfit-gap check needs only the family size and passes
    ``weight_reading=False``.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    preview : dict or None
        Collect the simulation plan without running the reading.
    weight_reading : bool
        ``False`` builds the members' label-free eligibility and groups, with no statistic, no
        draw and no seed resolved, which keeps the family size exact.
    weight_seed : int or None
        The seed of the redraws; ``None`` resolves the fit's seed, else fresh entropy.
    weight_draws : int or None
        The redraw count; ``None`` takes the default within the work cap.

    Returns
    -------
    NuisanceDiagnostics
        One report per nuisance model, read off the stored fits.
    """
    from ..riesz.report import REPRESENTER_OMISSION, representer_rows

    refuse_augmented_trial(result, "nuisance_diagnostics", "report")
    refuse_continuous_survival(result, "nuisance_diagnostics")
    data = result.data
    nuisance = result.nuisance
    models: list[NuisanceModelReport] = []
    from ..estimators.ctmle import CTMLEDerivativeFit

    selection = result.ctmle_selection
    collaborative = result.fitted_method == "collaborative_tmle" or selection is not None
    selection_omission = NUISANCE_SELECTION_MISSING if collaborative and selection is None else None
    # The reports describe the first draw, so they read that draw's fold assignment. One
    # intercept per validation fold is what keeps between-fold level differences, which
    # cross-fitting sets against each fold's labels, out of the calibration slope.
    folds = np.asarray(nuisance.folds.assignment, dtype=np.int64)
    # A declared missing treatment: the treatment and response models were fitted on the
    # rows whose treatment is recorded, so each is checked there, against the factor it is.
    recorded = data.treatment_recorded if data.has_missing_treatment else None
    if data.two_phase is not None:
        # A two-phase fit recorded the treatment and the phase-two covariates on phase two
        # only, and its learners saw those rows only; the other rows hold fill values.
        recorded = np.asarray(data.two_phase.phase_two, dtype=bool)

    recording = nuisance.treatment_observation
    if recording is not None and np.ndim(recording) == 2:
        # The per-arm outcome-adaptive design of CTMLE fits one treatment observation
        # factor per arm, on that arm's Qbar(a, W), and stores one diagnostics list per arm.
        stored = nuisance.diagnostics.get("treatment_observation")
        for index, arm in enumerate(nuisance.arms):
            models.append(
                _binary_report(
                    f"treatment_observation[{data.arm_label(arm)}]",
                    np.asarray(recording, dtype=float)[:, index],
                    data.treatment_recorded.astype(float),
                    data.weights,
                    stored[index] if isinstance(stored, list) else None,
                    inverse_weight_rows="label_one",
                    folds=folds,
                    cluster=data.cluster,
                )
            )
    elif recording is not None:
        models.append(
            _binary_report(
                "treatment_observation",
                recording,
                data.treatment_recorded.astype(float),
                data.weights,
                nuisance.diagnostics.get("treatment_observation"),
                inverse_weight_rows="label_one",
                folds=folds,
                cluster=data.cluster,
            )
        )

    # Two arms read one column only when the mechanism is a distribution over the arms. The
    # per-arm outcome-adaptive mechanism of CTMLE is off the simplex: its arm-0 column is
    # not the complement of its arm-1 column, so each arm takes its own report below.
    if (
        data.has_arms
        and data.is_binary_treatment
        and nuisance.fits_treatment
        and nuisance.propensity.simplex
    ):
        models.append(
            _binary_report(
                "propensity",
                nuisance.propensity.arm(1.0),
                data.treatment,
                data.weights,
                nuisance.diagnostics.get("propensity"),
                inverse_weight_rows="every_row",
                folds=folds,
                cluster=data.cluster,
                mask=recorded,
            )
        )
    elif data.has_arms and nuisance.fits_treatment:
        # One one-vs-rest report per arm, rather than a single multi-class summary.
        # Positivity is an arm-by-arm property -- the estimate can rest on a badly
        # calibrated denominator for one arm while the pooled log loss looks fine --
        # and a per-arm report is what says which arm to go and look at.
        # Continuous MSM counterfactual codes name integration doses, not arms.
        # Their fitted mechanism is a density; no propensity calibration exists.
        by_arm = _per_arm_learner_diagnostics(nuisance)
        for index, arm in enumerate(nuisance.arms):
            models.append(
                _binary_report(
                    f"propensity[{data.arm_label(arm)}]",
                    nuisance.propensity.arm(arm),
                    (data.treatment == arm).astype(float),
                    data.weights,
                    nuisance.diagnostics.get("propensity") if by_arm is None else by_arm[index],
                    inverse_weight_rows="label_one",
                    folds=folds,
                    cluster=data.cluster,
                    mask=recorded,
                )
            )

    models.extend(_cell_reports(data, nuisance, folds))

    if nuisance.missingness is not None:
        models.append(
            _binary_report(
                "missingness",
                _at_realised_treatment(data, nuisance, "missingness"),
                data.observed.astype(float),
                data.weights,
                nuisance.diagnostics.get("missingness"),
                inverse_weight_rows="label_one",
                folds=folds,
                cluster=data.cluster,
                mask=recorded,
            )
        )

    if nuisance.intermediate is not None and data.intermediate is not None:
        models.append(
            _binary_report(
                "intermediate",
                _at_realised_treatment(data, nuisance, "intermediate"),
                data.intermediate,
                data.weights,
                nuisance.diagnostics.get("intermediate"),
                folds=folds,
                cluster=data.cluster,
                mask=recorded,
            )
        )

    scaled = nuisance.scaler.scale(data.outcome)
    outcome_rows = data.observed if recorded is None else data.observed & recorded
    from ..estimators._nuisance import UnfittedOutcome

    outcome_omission = (
        NO_OUTCOME_REGRESSION if isinstance(nuisance.outcome, UnfittedOutcome) else None
    )
    if outcome_omission is not None:
        pass
    elif data.family == "binomial":
        report = _binary_report(
            "outcome",
            nuisance.outcome.observed,
            data.outcome,
            data.weights,
            nuisance.diagnostics.get("outcome"),
            mask=outcome_rows,
            folds=folds,
            cluster=data.cluster,
        )
        if nuisance.outcome_constant_folds:
            report = replace(
                report,
                fold_omission=TMLE_CONSTANT_TARGET_IN_FOLD,
                omitted_folds=nuisance.outcome_constant_folds,
            )
        models.append(report)
    else:
        models.append(
            _continuous_report(
                "outcome",
                nuisance.outcome.observed,
                scaled,
                data.weights,
                nuisance.diagnostics.get("outcome"),
                mask=outcome_rows,
                folds=folds,
                cluster=data.cluster,
            )
        )
    models.extend(_design_reports(result, folds))
    spread_rows, spread_omission = _spread_rows(result)
    route = result.config.ratio_route
    evaluation: EvaluationBasis = "in_sample" if nuisance.folds.is_single else "out_of_fold"
    exact = _slope_one_reports(result, models) if evaluation == "in_sample" else frozenset()
    role: TreatmentModelRole | None = (
        None
        if not nuisance.fits_treatment
        else "collaborative_working_model"
        # A C-TMLE0 mechanism is fitted for the treatment law, as the ordinary TMLE's.
        if collaborative and not isinstance(selection, CTMLEDerivativeFit)
        else "declared_treatment_law"
        if nuisance.treatment_mechanism == "known"
        else "estimated_treatment_law"
        if data.has_arms
        else None
    )
    checked = NuisanceDiagnostics(
        models=tuple(
            replace(model, evaluation=evaluation, slope_one_in_sample=model.name in exact)
            for model in models
        ),
        evaluation=evaluation,
        n_repeats=result.n_repeats,
        backend=result.data.backend,
        selection=selection,
        treatment_role=role,
        repeat_spread=spread_rows,
        selection_omission=selection_omission,
        repeat_spread_omission=spread_omission,
        outcome_omission=outcome_omission,
        treatment_omission=(
            REPRESENTER_OMISSION
            if getattr(nuisance, "riesz", None) is not None
            else NUISANCE_CLASSIFIER_RATIO
            if route is not None and route.route == "classifier"
            else None
        ),
        representers=representer_rows(result),
        inference=result.inference_status,
    )
    return _with_weight_calibration(
        result,
        checked,
        preview=preview,
        statistics=weight_reading,
        seed=weight_seed,
        draws=weight_draws,
    )


def _with_weight_calibration(
    result: TMLEResult,
    report: NuisanceDiagnostics,
    *,
    preview: dict[str, Any] | None,
    statistics: bool,
    seed: int | None,
    draws: int | None,
) -> NuisanceDiagnostics:
    """The report with its inverse-weight reading, or the refusal's text in its place.

    Built after the reports, so a refused fit pays nothing for it, and from the reports'
    tested slopes, which the members join in one Bonferroni family. ``statistics=False``
    branches before any seed is resolved.
    """
    from ._weight_calibration import members
    from ._weight_refusals import weight_tools_refusal

    refusal = weight_tools_refusal(result, design_forms=True)
    if refusal is not None:
        return replace(report, weight_calibration_omission=refusal.message())
    reading = members(
        result,
        treatment_role=report.treatment_role,
        preview=preview,
        slopes=len(report._calibration_tested),
        seed=seed,
        draws=draws,
        statistics=statistics,
    )
    return replace(report, weight_calibration=reading)


def _spread_rows(result: TMLEResult) -> tuple[tuple[RepeatSpreadRow, ...], str | None]:
    """Split-sensitivity rows for a repeated fit, and the reason any are missing.

    Returns ``(rows, reason)``, the contract
    :func:`~cleverly.interventions.support._intervention_loads` already uses: a caller
    that receives no row always receives a machine-readable cause for it, and never has
    to infer one from an empty tuple.

    A ``nan`` cell is a stated outcome and not a silence.  Two states produce one: a draw
    that reported no ``psi`` for the parameter, and a spread that exists but is not finite
    on the inference scale, which is what a non-positive ratio draw gives.  Only one
    reason can be carried, so the missing draw is reported first: it says the spread was
    never computed, which is the stronger statement about the row.
    """
    if result.n_repeats < 2:
        return (), SPREAD_SINGLE_DRAW
    spreads = result.repeat_spread()
    rows: list[RepeatSpreadRow] = []
    unavailable: list[str] = []
    not_finite: list[str] = []
    for name in result.estimates:
        # The plug-in accessor: this row compares a reported spread against the
        # between-draw spread, which is a diagnostic at every inference status.
        standard_error = float(result.estimates[name].plugin_std_error)
        spread = spreads.get(name, float("nan"))
        if name not in spreads:
            unavailable.append(name)
        elif not np.isfinite(spread):
            not_finite.append(name)
        rows.append(
            RepeatSpreadRow(
                estimand=name,
                n_repeats=result.n_repeats,
                standard_deviation=spread,
                reported_standard_error=standard_error,
                ratio_to_standard_error=(
                    spread / standard_error
                    if np.isfinite(spread) and np.isfinite(standard_error) and standard_error > 0.0
                    else float("nan")
                ),
            )
        )
    if not rows:
        return (), SPREAD_NO_PARAMETERS
    if unavailable:
        return tuple(rows), SPREAD_UNAVAILABLE_DRAWS + ", ".join(unavailable)
    if not_finite:
        return tuple(rows), SPREAD_NOT_FINITE + ", ".join(not_finite)
    return tuple(rows), None


#: The two-class reports of an in-sample fit and the learner each one reads. A one-vs-rest arm
#: of a multi-class mechanism is absent: its logit is not linear in the covariates, so its
#: slope is not 1 even for an unpenalized multinomial fit.
_TWO_CLASS_LEARNERS: dict[str, str] = {
    "propensity": "treatment_learner",
    "missingness": "missingness_learner",
    "intermediate": "intermediate_learner",
    "outcome": "outcome_learner",
}


def _unpenalized_logistic(learner: Any) -> bool:
    """Whether ``learner`` is a scikit-learn logistic regression with no penalty and an intercept.

    scikit-learn drops the penalty with ``C=np.inf`` or ``alpha=0`` and, in releases that still
    accept it, with ``penalty=None``. A large finite ``C`` is a penalty, however weak, so it does
    not count: the slope is then near 1 but not 1 by construction. Class weights change the score
    equations, so a learner with ``class_weight`` set does not count either. The slope is 1 up
    to the solver's convergence tolerance.
    """
    from sklearn.linear_model import LogisticRegression

    if type(learner) is not LogisticRegression or not learner.fit_intercept:
        return False
    if learner.class_weight is not None:
        return False
    from ..learners._sklearn_logistic import inverse_penalty

    penalty = getattr(learner, "penalty", "l2")
    unpenalized = np.isinf(inverse_penalty(learner.get_params(deep=False)))
    return bool(unpenalized or penalty is None or penalty == "none")


def _slope_one_reports(result: TMLEResult, models: Sequence[NuisanceModelReport]) -> frozenset[str]:
    """The in-sample two-class reports whose learner makes the calibration slope exactly 1.

    Only an ordinary :class:`~cleverly.estimators.TMLE` fit reports the plain fit of its
    configured learners. A collaborative fit reports a selected or penalized working model,
    and a declared treatment mechanism is not fitted at all, so neither is flagged.
    """
    from ..estimators.tmle import TMLE

    estimator = getattr(result, "estimator", None)
    if type(estimator) is not TMLE:
        return frozenset()
    declared = result.nuisance.treatment_mechanism == "known"
    return frozenset(
        model.name
        for model in models
        if model.kind == "probability"
        and model.name in _TWO_CLASS_LEARNERS
        and not (model.name == "propensity" and declared)
        and _unpenalized_logistic(getattr(estimator, _TWO_CLASS_LEARNERS[model.name], None))
    )


def _per_arm_learner_diagnostics(nuisance: NuisanceEstimates) -> list[Any] | None:
    """Each arm's own learner diagnostics, when the mechanism fitted one learner per arm.

    The per-arm outcome-adaptive mechanism of :class:`~cleverly.estimators.CTMLE` stores one
    entry per arm under ``"propensity"``, in arm order, and is off the simplex. Every other
    mechanism stores one entry per fold for the one categorical learner.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The fitted nuisances.

    Returns
    -------
    list or None
        The per-arm entries, or ``None`` when the mechanism fitted one learner.
    """
    stored = nuisance.diagnostics.get("propensity")
    if nuisance.propensity.simplex or not isinstance(stored, list):
        return None
    if len(stored) != len(nuisance.arms) or not all(isinstance(entry, list) for entry in stored):
        return None
    return stored


def _aggregate_learner_info(
    diagnostics: Any,
) -> tuple[dict[str, float], dict[str, float]]:
    """Average Super Learner weights and risks across cross-fitting folds."""
    if not diagnostics:
        return {}, {}
    entries = diagnostics if isinstance(diagnostics, (list, tuple)) else [diagnostics]
    weights: dict[str, list[float]] = {}
    risks: dict[str, list[float]] = {}
    for entry in entries:
        names = getattr(entry, "names", None)
        if names is None:
            continue
        for index, name in enumerate(names):
            weights.setdefault(name, []).append(float(entry.weights[index]))
            risks.setdefault(name, []).append(float(entry.cv_risk[index]))
    return (
        {name: float(np.mean(values)) for name, values in weights.items()},
        {name: float(np.mean(values)) for name, values in risks.items()},
    )


def _learner_loss(diagnostics: Any) -> str | None:
    """The one loss every Super Learner fit behind a report scored its risks under."""
    entries = diagnostics if isinstance(diagnostics, (list, tuple)) else [diagnostics]
    losses = {str(entry.loss) for entry in entries if getattr(entry, "names", None) is not None}
    return losses.pop() if len(losses) == 1 else None


def _design_reports(result: TMLEResult, folds: IntArray) -> list[NuisanceModelReport]:
    """The sampling model and the phase-one regressions of a two-phase fit.

    The sampling model is checked on the rows not declared certain, against :math:`C`, at
    its bounded value :math:`\\pi_n` before the tilt; each :math:`G_{n,j}` on the phase-two
    rows not certain, against the basis curve it regressed.  Empty on any other fit.
    """
    state = getattr(result.nuisance, "design", None)
    if result.data.two_phase is None or state is None:
        return []
    free = ~np.asarray(state.certain, dtype=bool)
    reports: list[NuisanceModelReport] = []
    if result.data.two_phase.sampling_probability is None and free.any():
        reports.append(
            _binary_report(
                "sampling",
                np.asarray(state.initial, dtype=float),
                np.asarray(state.phase_two, dtype=float),
                np.ones(result.data.n),
                state.sampling_diagnostics,
                folds=folds,
                cluster=None,
                mask=free,
                inverse_weight_rows="label_one",
            )
        )
    rows = np.asarray(state.phase_two, dtype=bool) & free
    if rows.any():
        for (name, index), column in zip(state.basis, range(len(state.basis)), strict=True):
            label = name if index is None else f"{name}[{index}]"
            reports.append(
                _continuous_report(
                    f"phase_one[{label}]",
                    np.asarray(state.phase_one_fit, dtype=float)[:, column],
                    np.asarray(state.targets, dtype=float)[:, column],
                    np.ones(result.data.n),
                    None,
                    mask=rows,
                )
            )
    return reports


def _binary_report(
    name: str,
    predicted: FloatArray,
    actual: FloatArray,
    weights: FloatArray,
    diagnostics: Any,
    *,
    folds: IntArray,
    cluster: IntArray | None,
    mask: BoolArray | None = None,
    inverse_weight_rows: Literal["every_row", "label_one"] | None = None,
) -> NuisanceModelReport:
    """Discrimination, calibration and proper-scoring metrics for a probability model.

    ``folds`` gives each row's validation fold.  ``cluster`` gives the cluster codes the
    slope's standard error sums over, and ``None`` means each row is its own cluster.  Both
    are indexed by ``mask`` like the predictions.  Neither has a default, so no caller drops
    the fold intercepts or the clusters by omission.

    ``inverse_weight_rows`` names the rows whose weight inverts this prediction, and adds
    ``largest_inverse_weight``, the largest untruncated inverse of the predicted probability of
    the observed label over those rows.  ``"every_row"`` is a binary propensity: each row's
    weight is one over the predicted probability of the treatment it received.
    ``"label_one"`` is a one-vs-rest arm or a response mechanism: only rows with label one
    carry the weight.
    """
    index = slice(None) if mask is None else np.asarray(mask, dtype=bool)
    p = np.clip(np.asarray(predicted, dtype=float)[index], 1e-12, 1.0 - 1e-12)
    y = np.asarray(actual, dtype=float)[index]
    w = np.asarray(weights, dtype=float)[index]
    fold = np.asarray(folds, dtype=np.int64)[index]
    codes = None if cluster is None else np.asarray(cluster)[index]

    slope, std_error, omission = _recalibration(p, y, w, fold, codes)
    metrics = {
        "auc": _weighted_auc(p, y, w),
        "brier": float(np.average((p - y) ** 2, weights=w)),
        "log_loss": float(-np.average(y * np.log(p) + (1.0 - y) * np.log(1.0 - p), weights=w)),
        "calibration_slope": slope,
        "calibration_slope_se": std_error,
        "mean_predicted": float(np.average(p, weights=w)),
        "mean_observed": float(np.average(y, weights=w)),
    }
    if inverse_weight_rows is not None:
        observed = np.where(y == 1.0, p, 1.0 - p)
        rows = y == 1.0 if inverse_weight_rows == "label_one" else np.ones_like(y, dtype=bool)
        metrics["largest_inverse_weight"] = (
            float(np.max(1.0 / observed[rows])) if rows.any() else float("nan")
        )
    learner_weights, learner_risks = _aggregate_learner_info(diagnostics)
    return NuisanceModelReport(
        name=name,
        kind="probability",
        metrics=metrics,
        calibration=_calibration_table(p, y, w),
        learner_weights=learner_weights,
        learner_risks=learner_risks,
        calibration_omission=omission,
        learner_loss=_learner_loss(diagnostics),
    )


def _continuous_report(
    name: str,
    predicted: FloatArray,
    actual: FloatArray,
    weights: FloatArray,
    diagnostics: Any,
    *,
    mask: BoolArray | None = None,
    folds: IntArray | None = None,
    cluster: IntArray | None = None,
) -> NuisanceModelReport:
    """Variance-explained metrics for a conditional-mean model.

    With ``folds``, the report also carries the tested calibration slope of
    :func:`_linear_recalibration`, its standard error summed over ``cluster`` (``None``: each
    row its own cluster), and the reason when either is missing.  The point-treatment outcome
    regression passes them, and so does a cross-fitted longitudinal regression.  The
    dose-response report and an in-sample longitudinal one do not, so they keep the untested
    ``regression_slope`` alone.
    """
    index = slice(None) if mask is None else np.asarray(mask, dtype=bool)
    p = np.asarray(predicted, dtype=float)[index]
    y = np.asarray(actual, dtype=float)[index]
    w = np.asarray(weights, dtype=float)[index]
    omission: str | None = None
    tested: dict[str, float] = {}
    if folds is not None:
        fold = np.asarray(folds, dtype=np.int64)[index]
        codes = None if cluster is None else np.asarray(cluster)[index]
        slope, std_error, omission = _linear_recalibration(p, y, w, fold, codes)
        tested = {"calibration_slope": slope, "calibration_slope_se": std_error}

    mse = float(np.average((y - p) ** 2, weights=w))
    variance = float(np.average((y - np.average(y, weights=w)) ** 2, weights=w))
    metrics = {
        "mse": mse,
        "r2": float(1.0 - mse / variance) if variance > 0 else float("nan"),
        "regression_slope": _regression_slope(p, y, w),
        **tested,
        "mean_predicted": float(np.average(p, weights=w)),
        "mean_observed": float(np.average(y, weights=w)),
    }
    learner_weights, learner_risks = _aggregate_learner_info(diagnostics)
    return NuisanceModelReport(
        name=name,
        kind="conditional mean",
        metrics=metrics,
        calibration=_calibration_table(p, y, w),
        learner_weights=learner_weights,
        learner_risks=learner_risks,
        calibration_omission=omission,
        learner_loss=_learner_loss(diagnostics),
    )


def _weighted_auc(predicted: FloatArray, actual: FloatArray, weights: FloatArray) -> float:
    """Weighted area under the ROC curve, via the Mann--Whitney identity."""
    positive = actual == 1.0
    if not positive.any() or positive.all():
        return float("nan")
    order = np.argsort(predicted, kind="stable")
    p_sorted = predicted[order]
    y_sorted = positive[order]
    w_sorted = weights[order]

    # Mid-ranks so ties contribute 0.5, matching the usual AUC convention.
    # A tie block is a run of equal adjacent predictions; each NaN is its own block, since
    # NaN equals nothing.
    cumulative = np.cumsum(w_sorted)
    size = p_sorted.shape[0]
    starts = np.flatnonzero(np.concatenate(([True], p_sorted[1:] != p_sorted[:-1])))
    stops = np.append(starts[1:], size) - 1
    below = np.concatenate(([0.0], cumulative))[starts]
    block = cumulative[stops] - below
    ranks = np.repeat(below + 0.5 * block, stops - starts + 1)

    weight_positive = w_sorted[y_sorted].sum()
    weight_negative = w_sorted[~y_sorted].sum()
    if weight_positive <= 0 or weight_negative <= 0:
        return float("nan")
    concordant = float(np.sum(w_sorted[y_sorted] * ranks[y_sorted]))
    concordant -= 0.5 * weight_positive**2
    return float(concordant / (weight_positive * weight_negative))


def _recalibration(
    predicted: FloatArray,
    actual: FloatArray,
    weights: FloatArray,
    folds: IntArray,
    cluster: IntArray | None,
) -> tuple[float, float, str | None]:
    r"""The calibration slope, its standard error, and the reason either is missing.

    A weighted logistic regression of the label on one indicator per validation fold with positive
    weight and on :math:`\operatorname{logit} p`, with no other intercept.  The last coefficient is
    the slope.  Rows with zero weight remain in the sandwich's row count.  A cluster whose rows
    all have zero weight leaves its cluster count, as in every clustered variance.
    Each fold is then a fixed prediction rule scored on rows it never saw, which is the setting
    of Cox (1958), and the folds share one slope.  One fold gives Cox's pooled recalibration.

    The standard error is the sandwich.  With
    :math:`B = X^\top \operatorname{diag}(w \mu (1 - \mu)) X` and the score
    :math:`s_i = w_i (y_i - \mu_i) x_i`, the slope's influence curve is
    :math:`n (B^{-1} s_i)_{\mathrm{slope}}`, and
    :func:`~cleverly.inference.cluster.influence_variance` reads it with the cluster codes.

    Returns ``(nan, nan, reason)`` when the slope is not identified or the fit fails, so a
    report never carries a slope without its standard error.
    """
    from ..fluctuation.iterative import _newton_logistic

    predictor = logit(predicted)
    positive = weights > 0.0
    levels = np.unique(folds[positive])
    members = [folds == level for level in levels]
    if all(
        float(np.std(predictor[member & positive])) <= _CONSTANT_LOGIT_SPREAD for member in members
    ):
        return float("nan"), float("nan"), CALIBRATION_CONSTANT_WITHIN_FOLDS
    if _separates(predictor, actual, weights, members):
        return float("nan"), float("nan"), CALIBRATION_SEPARATED
    x = np.column_stack([*(member.astype(float) for member in members), predictor])
    coefficients, converged, _detail = _newton_logistic(
        x, actual, np.zeros_like(predictor), weights
    )
    if not converged:
        return float("nan"), float("nan"), CALIBRATION_NOT_CONVERGED
    mu = expit(x @ coefficients)
    information = x.T @ (x * (weights * mu * (1.0 - mu))[:, None])
    unit = np.zeros(x.shape[1])
    unit[-1] = 1.0
    try:
        # ``B`` is symmetric, so this solve gives the slope's row of its inverse.
        row = np.linalg.solve(information, unit)
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), CALIBRATION_SINGULAR
    curve = predictor.shape[0] * ((x * (weights * (actual - mu))[:, None]) @ row)
    try:
        variance = influence_variance(
            curve, cluster, centring=weights, positive_count=int(np.count_nonzero(positive))
        )
    except ValueError as error:
        return float("nan"), float("nan"), CALIBRATION_NO_STANDARD_ERROR + str(error)
    if not np.isfinite(variance):
        return float("nan"), float("nan"), CALIBRATION_NO_STANDARD_ERROR + "it is not finite"
    return float(coefficients[-1]), float(np.sqrt(variance)), None


def _linear_recalibration(
    predicted: FloatArray,
    actual: FloatArray,
    weights: FloatArray,
    folds: IntArray,
    cluster: IntArray | None,
) -> tuple[float, float, str | None]:
    r"""The least-squares calibration slope of a regression, its standard error, and why missing.

    A weighted least-squares regression of the outcome on one indicator per validation fold with
    positive weight and on the out-of-fold prediction, with no other intercept, as
    :func:`_recalibration` does on the logit scale for a probability.  The last coefficient is
    the slope: 1 when the predictions are as spread as the conditional means they predict, below
    1 when they are more extreme, above 1 when more moderate.

    The standard error is the sandwich.  With :math:`B = X^\top \operatorname{diag}(w) X` and
    the score :math:`s_i = w_i (y_i - x_i^\top \hat\beta) x_i`, the slope's influence curve
    is :math:`n (B^{-1} s_i)_{\mathrm{slope}}`, which
    :func:`~cleverly.inference.cluster.influence_variance` reads with the cluster codes.
    """
    positive = weights > 0.0
    levels = np.unique(folds[positive])
    members = [folds == level for level in levels]
    if all(
        float(np.std(predicted[member & positive]))
        <= _CONSTANT_PREDICTION_SPREAD
        * max(1.0, float(np.max(np.abs(predicted[member & positive]), initial=0.0)))
        for member in members
    ):
        return float("nan"), float("nan"), CALIBRATION_CONSTANT_WITHIN_FOLDS
    x = np.column_stack([*(member.astype(float) for member in members), predicted])
    information = x.T @ (x * weights[:, None])
    try:
        coefficients = np.linalg.solve(information, x.T @ (weights * actual))
    except np.linalg.LinAlgError:
        return float("nan"), float("nan"), CALIBRATION_SINGULAR
    unit = np.zeros(x.shape[1])
    unit[-1] = 1.0
    row = np.linalg.solve(information, unit)
    curve = predicted.shape[0] * ((x * (weights * (actual - x @ coefficients))[:, None]) @ row)
    try:
        variance = influence_variance(
            curve, cluster, centring=weights, positive_count=int(np.count_nonzero(positive))
        )
    except ValueError as error:
        return float("nan"), float("nan"), CALIBRATION_NO_STANDARD_ERROR + str(error)
    if not np.isfinite(variance):
        return float("nan"), float("nan"), CALIBRATION_NO_STANDARD_ERROR + "it is not finite"
    return float(coefficients[-1]), float(np.sqrt(variance)), None


def _separates(
    predictor: FloatArray, actual: FloatArray, weights: FloatArray, members: list[BoolArray]
) -> bool:
    """Whether one threshold per fold on ``predictor`` splits the labels, one way in all folds.

    This is the condition under which the recalibration likelihood rises without bound in the
    slope.  A fold with one class, or with one predicted value, fits any threshold, because
    its intercept absorbs the slope.  Rows with zero weight do not enter the likelihood.
    """
    ones = [member & (actual == 1.0) & (weights > 0.0) for member in members]
    zeros = [member & (actual == 0.0) & (weights > 0.0) for member in members]
    for sign in (1.0, -1.0):
        score = sign * predictor
        if all(
            not one.any() or not zero.any() or score[zero].max() <= score[one].min()
            for one, zero in zip(ones, zeros, strict=True)
        ):
            return True
    return False


def _regression_slope(predicted: FloatArray, actual: FloatArray, weights: FloatArray) -> float:
    """Slope of a weighted regression of the outcome on the prediction."""
    centred_x = predicted - np.average(predicted, weights=weights)
    centred_y = actual - np.average(actual, weights=weights)
    denominator = float(np.sum(weights * centred_x**2))
    if denominator <= 0:
        return float("nan")
    return float(np.sum(weights * centred_x * centred_y) / denominator)


def _calibration_table(
    predicted: FloatArray, actual: FloatArray, weights: FloatArray
) -> dict[str, list[float]]:
    """Binned observed-vs-predicted means, by quantile of the prediction."""
    n = predicted.shape[0]
    bins = min(_CALIBRATION_BINS, max(2, n // 20))
    edges = np.quantile(predicted, np.linspace(0.0, 1.0, bins + 1))
    edges[0] -= 1e-12
    edges[-1] += 1e-12
    index = np.clip(np.digitize(predicted, edges[1:-1], right=True), 0, bins - 1)

    rows: dict[str, list[float]] = {
        "bin": [],
        "n": [],
        "mean_predicted": [],
        "mean_observed": [],
    }
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        rows["bin"].append(float(b))
        rows["n"].append(float(mask.sum()))
        rows["mean_predicted"].append(float(np.average(predicted[mask], weights=weights[mask])))
        rows["mean_observed"].append(float(np.average(actual[mask], weights=weights[mask])))
    return rows
