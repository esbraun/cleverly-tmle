r"""The registry of evidence that licenses a refutation verdict.

A refutation test computes a statistic. Whether the report may print ``passed`` or ``failed``
beside it depends on evidence about the rule, not on the availability of the test. This module
holds that evidence as data: :data:`VERDICT_EVIDENCE` is a tuple of :class:`VerdictEvidence`
rows, one per rule, and :func:`resolve` answers one question at report time. Does a row cover
this fit? A rule with no covering row prints its numbers and no verdict (``passed is None``).

The ladder
----------

======  ====================================================================================
rung    what backs the reading
======  ====================================================================================
``L0``  a description of what moved; no reference law
``L1``  a stated reference law whose size or power has no measurement
``L2``  an exact reference law, or a measured size and power on the fit's configuration
``L3``  an L2 reading with a comparator or an external truth beside it
======  ====================================================================================

A row at ``L2`` or ``L3`` names a registered study and its cells unless its reference is exact.
A reference is exact when it follows from the construction (a generated law with a known truth)
and not from an asymptotic argument. :class:`CalibrationScope` records the configurations the
cells covered. A fit outside the scope gets the descriptive form, and the report prints the
covered configuration in one line.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import product
from typing import TYPE_CHECKING, Any, Final, Literal

import numpy as np

from .._continuous_survival_family import is_continuous_survival
from .._design_width import (
    model_columns,
    states_unread_width,
    states_wide_design,
    wide_arm_events,
)
from .._inference_status import supplies_inference
from .._reruns_pending import pending_limits
from .._summary import distinct_texts
from .._support import _in_sample_learners, donsker
from .._survival_time import time_token
from .._trial_family import refuse_augmented_trial
from ..data.known_mechanism import (
    divided_censoring_at,
    divided_treatment_at,
    divides_by_declaration,
)
from ._fit_record import (
    UNNAMED,
    _defaults,
    continuous_survival_settings,
    declared_target,
    looser_than,
    point_settings,
    propensity_bounds,
    regimen_kinds,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators.base import TMLEResult

__all__ = [
    "DESCRIPTIVE_SENTENCE",
    "RUNGS",
    "VERDICT_EVIDENCE",
    "CalibrationCell",
    "CalibrationScope",
    "FitConfiguration",
    "Resolution",
    "Rung",
    "VerdictEvidence",
    "check_scope_containment",
    "fit_configuration",
    "learner_fingerprint",
    "method_axis",
    "resolve",
]

Rung = Literal["L0", "L1", "L2", "L3"]

#: The rungs in order. A rule at ``L2`` or above may print a verdict.
RUNGS: Final[tuple[Rung, ...]] = ("L0", "L1", "L2", "L3")

#: ``HistGradientBoosting*`` switches early stopping on above this many rows when
#: ``early_stopping="auto"`` (scikit-learn ``gradient_boosting.py``). A calibration at fewer
#: rows therefore does not cover a fit above it.
_BOOSTER_EARLY_STOPPING_ROWS: Final[int] = 10_000

_BOOSTER_CLASSES: Final[tuple[str, ...]] = (
    "HistGradientBoostingClassifier",
    "HistGradientBoostingRegressor",
)


#: Parameters whose default a later scikit-learn release changed, with the default the recorded
#: fingerprints print. A learner left at the installed default names the recorded one, so the
#: same model names the same rows on every release: scikit-learn 1.10 changed ``Pipeline``'s
#: ``transform_input`` default from ``None`` to ``("X_val",)``, which a fit without validation
#: data never reads.
_RECORDED_DEFAULTS: Final[Mapping[str, Mapping[str, Any]]] = {
    "Pipeline": {"transform_input": None},
}


def _is_signature_default(cls: type, key: str, value: Any) -> bool:
    """Whether ``value`` is the installed default of ``cls``'s keyword ``key``."""

    try:
        parameter = inspect.signature(cls).parameters[key]
    except (KeyError, TypeError, ValueError):
        return False
    default = parameter.default
    return default is not inspect.Parameter.empty and bool(default == value)


def _penalty_as_c(value: Any) -> Any:
    """``value`` with any ``LogisticRegression`` in it spelled by ``C`` rather than ``alpha``.

    scikit-learn 1.10 spells the logistic penalty ``alpha = 1 / C``, and a learner built that way
    prints ``alpha=...`` where the recorded fingerprints print ``C=...``. The same model must
    name the same rows under either spelling, so the fingerprint reads it by ``C``, the spelling
    every record keeps (:mod:`cleverly.learners._sklearn_logistic`). Pipeline steps and other
    nested estimators are read the same way.
    """
    if isinstance(value, list | tuple):
        mapped = [_penalty_as_c(item) for item in value]
        return type(value)(mapped) if isinstance(value, tuple) else mapped
    if type(value).__name__ != "LogisticRegression" or not hasattr(value, "get_params"):
        return value
    from ..learners._sklearn_logistic import inverse_penalty

    params = value.get_params(deep=False)
    if not isinstance(params.get("C"), str):
        return value
    from sklearn.base import clone

    return clone(value).set_params(C=inverse_penalty(params), alpha=1.0)


def learner_fingerprint(learner: Any, n: int) -> str:
    """Name a nuisance learner by its class and its resolved parameters.

    The declared parameters are not enough where a parameter resolves with the row count.
    ``early_stopping="auto"`` on a ``HistGradientBoosting*`` learner stops early above 10,000
    rows, so the fingerprint writes the resolved value. The resolution reads the full row
    count of the fit, although each learner trains on (k - 1)/k of it under k-fold
    cross-fitting. That reads early stopping as on slightly more often than the fit ran it,
    which keeps a row from covering a fit that it did not calibrate.

    Parameters
    ----------
    learner : object or None
        A scikit-learn compatible estimator, or ``None`` for the default library.
    n : int
        Number of rows the learner fits.

    Returns
    -------
    str
        ``"default-library"`` for ``None``, else the class name and the sorted parameters.
    """
    if learner is None:
        return "default-library"
    learner = _penalty_as_c(learner)
    name = type(learner).__name__
    getter = getattr(learner, "get_params", None)
    if getter is None:
        return name
    try:
        params = dict(getter(deep=False))
    except Exception:  # a learner whose parameters cannot be read is named by its class
        return name
    if name in _BOOSTER_CLASSES and params.get("early_stopping") == "auto":
        params["early_stopping"] = bool(n > _BOOSTER_EARLY_STOPPING_ROWS)
    else:
        # Name only the parameters that differ from the class default, so the line stays
        # short. A class that cannot be built without arguments names all of them.
        try:
            defaults = dict(_penalty_as_c(type(learner)()).get_params(deep=False))
        except Exception:
            defaults = {}
        params = {
            key: value for key, value in params.items() if defaults.get(key, object()) != value
        }
    for key, recorded in _RECORDED_DEFAULTS.get(name, {}).items():
        if key in params and _is_signature_default(type(learner), key, params[key]):
            params[key] = recorded
    fields = ",".join(f"{key}={_penalty_as_c(params[key])!r}" for key in sorted(params))
    return f"{name}({fields})"


@dataclass(frozen=True)
class FitConfiguration:
    """The configuration of a fit, read off the fitted result.

    Every field is a scope axis of :class:`CalibrationScope`. The values come from the fitted
    result and its data, not from the declaration that produced them.

    Parameters
    ----------
    method : str
        The fitted method as :func:`method_axis` names it, for example ``"TMLE"``,
        ``"CTMLE[greedy]"`` or ``"AdaptiveIPTW[one_step]"``.
    estimand_kind : str
        The parameter axis and estimand kind, for example ``"arm:ate"``.
    outcome_family : str
        The outcome family of the fit.
    treatment_kind : str
        ``"discrete"``, ``"continuous"`` or ``"vector"``.
    learners : tuple of str
        One :func:`learner_fingerprint` per nuisance learner. A record of the fit, not a
        scope axis: no row pins the learners (X129 PR 4).
    cross_fitting : str
        ``"off"``, ``"folds=<k>"``, or ``"folds=<k>,repeats=<R>"`` for a longitudinal or
        structural fit that combines ``R`` splits.
    inference : str
        The inference status of the estimate.
    known_mechanism : bool
        Whether the treatment mechanism is declared known. On a longitudinal fit, also whether
        the censoring mechanism of some node is.
    n : int
        Number of rows.
    covariates_per_row : float
        Adjustment columns divided by ``n``.
    fitted_columns : float or None
        The most columns beside the treatment's that a model behind the reading builds, such as
        the products of a polynomial basis, as counted when the fit ran. On a point fit with arms,
        or with a dose that takes declared values only, that model is any nuisance
        (:func:`cleverly._design_width.model_columns`). On a calibration reading of a
        continuous-time fit it is a member of the clock's own hazard library
        (:func:`~cleverly._design_width.hazard_columns`), and on one of a hazard ``LTMLE`` the
        clock's model at any node (:func:`~cleverly._design_width.node_columns`). Infinite where
        the columns cannot be read, on another dose and on an iterated-mean ``LTMLE``. ``None``
        where every learner is known to build none, such as a tree, and on every other fit. A
        record of the fit until a row caps it.
    uncounted_models : frozenset of str
        The nuisance models that hold a part with no column count, such as a tree or the default
        library (:func:`cleverly._design_width.uncounted_models`), as read when the fit ran. Of
        ``"outcome"``, ``"treatment"``, ``"response"`` and ``"intermediate"``. Empty on every
        other fit.
    min_event_count : int or None
        The smallest count of events, or of non-events, in any arm. ``None`` for a
        continuous outcome.
    clusters : int or None
        Number of clusters, or ``None`` on an unclustered fit.
    arms : int
        Number of treatment levels.
    replicates : int or None
        The replicate count R of the test that asks. ``None`` where the question is not about
        a replicate count. :func:`~cleverly.validation.refute.refute` sets it per test.
    nodes : int or None
        The number of treatment nodes ``T`` of a longitudinal fit, and ``None`` on a
        point-treatment fit. A treatment held from baseline still counts every node.
    decisions : int or None
        The number of treatment decisions of a longitudinal fit: one when a baseline treatment
        is held over the nodes, and ``nodes`` otherwise. ``None`` on every other fit.
    horizon : int or None
        The node whose outcome the estimand of a longitudinal fit reads. ``None`` where no
        single node is read, such as a working-model coefficient, and on every other fit.
    survival_model : str or None
        How a longitudinal fit models a survival or competing-risk outcome,
        ``"iterated_mean"`` or ``"hazard"``. ``None`` on every other outcome and fit.
    regimens : str or None
        The kinds of the regimens the estimand of a longitudinal fit reads, as
        :func:`~cleverly.validation._fit_record.regimen_kinds` names them. ``None`` when the
        estimand reads no regimen, and ``"unnamed"`` when its label does not name one.
    procedure : str or None
        The settings of a fit that no other axis holds, joined by ``", "``. ``None`` where none
        applies. Every family records declared ``"propensity bounds (0.01, 0.99)"`` and
        ``"looser targeting"`` than the default (``tol=``, ``max_iter=``, ``stopping=``, or a
        walk that did not converge).
        :func:`~cleverly.validation._fit_record.point_settings` lists those of a
        point-treatment fit, such as ``"one-step targeting"``, ``"cv evaluation"``,
        ``"intermediate held"`` and the guard and the reduced regressions of a ``DRTMLE``.
        :func:`~cleverly.validation._fit_record.continuous_survival_settings` lists those of a
        continuous-time survival fit, which always hold its number of target times.
        A longitudinal fit records
        the IPW normalization (``"hajek"``), the simulation draws
        (``"draws=10"``) and any declared ``"derivative draws=2"``, ``"hazards by node"`` or
        ``"pooled hazards"``, ``"intercept blips"`` or ``"feature blips"``, a ``"joint
        network"``, a ``"markov order 1"``, an ``"eliminated event"``, ``"isotonic"``,
        narrowed ``"node bounds"``, and ``"prediction bounds"`` other than the default
        (``alpha=``).
    target : str or None
        What the declared policy, regime, treatment plan or working model behind the estimand
        does, as :func:`~cleverly.validation._fit_record.declared_target` describes it, for
        example ``"band-capped shift +0.5 and natural course"``. The estimand kind holds its
        name, which is the user's text. ``None`` when the estimand reads none, and
        ``"unnamed"`` when cleverly cannot describe it.
    placebo_draw : str or None
        The draw of the placebo test that asks: ``"permute"``, ``"draw"``, ``"markov"``, or
        the band-rank form of one of them, ``"band_permute"``, ``"band_draw"`` or
        ``"band_markov"``. ``None`` where the question is not about a placebo.
        :func:`~cleverly.validation.refute.refute` sets it on the placebo test.
    event_share : float or None
        The share of the observed events, of any cause, at or before the estimand's time on
        a continuous-time survival fit. ``None`` on every other family.
    causes : int or None
        The number of event types of a continuous-time survival fit. ``None`` on every other
        family.
    variance : str or None
        The variance rule of a continuous-time survival fit, ``"switched"`` or
        ``"influence_curve"`` (``ContinuousSurvivalTMLE(variance=...)``). ``None`` on every other
        family.
    rule_learner : str or None
        How a learned-rule fit sets its rules: ``"plug_in"``, or the loss and the
        :func:`learner_fingerprint` of its learner as ``"<loss>:<fingerprint>"``. ``None`` on
        a fit with no learned rule.
    intermediate_learner : str or None
        The :func:`learner_fingerprint` of the learner of the intermediate's mechanism on a fit
        with ``intermediate=``, and ``None`` on every other fit.
    weighted : bool
        Whether the rows carry weights that are not all one.
    targeting : str or None
        The targeting scheme of a point-treatment TMLE fit (``targeting_scheme=``), or the
        hazard targeting of a longitudinal fit with ``survival_model="hazard"``
        (``targeting=``). ``None`` where the method has none.
    strength : float or None
        The sensitivity parameter of the bound whose limits ask: the bias multiplier
        ``|rho| sqrt(cf_y cf_d / (1 - cf_d))`` of an omitted-variable bound, the odds-ratio
        bound ``Gamma`` of a marginal sensitivity model bound. ``None`` where the question is
        not about a bound.
    tilt : float or None
        The nonzero ``gamma`` of the missingness tilt whose interval asks. ``None`` where the
        question is not about a tilt.
    level : float or None
        The confidence level of the interval that asks, for an instrument whose rows restrict
        it. ``None`` where the question names no level.
    in_sample_adaptive : bool
        Whether the fit is in sample and a learner it uses is outside the Donsker classes
        (:func:`cleverly._support.donsker`), read from the learners its support label reads.
        A structural fit leaves it ``False``: its in-sample guard is the
        ``adaptive_baseline_plugin`` inference status.
    coarsened : bool
        Whether some outcome or treatment is missing (a point-treatment fit) or some unit is
        censored (a longitudinal fit). A continuous-time survival fit leaves it ``False``:
        censoring is part of that family's every law. Until X129 PR 4 only the learner
        fingerprints kept a missing-outcome fit off a row whose cells recorded every outcome.
    observed_share : float or None
        On a censored PIT reading (:func:`censored_pit_configuration`), the run's observed
        occurrences over ``n``: the events of any cause at or before the grid's end in the
        survival run, the censorings before the fit's last time in the censoring run. ``None``
        on every other reading.
    ratio_route : str or None
        Resolved density ratio method, or None if unavailable.
    """

    method: str
    estimand_kind: str
    outcome_family: str
    treatment_kind: str
    learners: tuple[str, ...]
    cross_fitting: str
    inference: str
    known_mechanism: bool
    n: int
    covariates_per_row: float
    min_event_count: int | None
    clusters: int | None
    arms: int
    replicates: int | None = None
    nodes: int | None = None
    decisions: int | None = None
    horizon: int | None = None
    survival_model: str | None = None
    regimens: str | None = None
    procedure: str | None = None
    target: str | None = None
    placebo_draw: str | None = None
    event_share: float | None = None
    causes: int | None = None
    variance: str | None = None
    rule_learner: str | None = None
    intermediate_learner: str | None = None
    weighted: bool = False
    targeting: str | None = None
    strength: float | None = None
    tilt: float | None = None
    level: float | None = None
    in_sample_adaptive: bool = False
    coarsened: bool = False
    observed_share: float | None = None
    ratio_route: str | None = None
    fitted_columns: float | None = None
    uncounted_models: frozenset[str] = frozenset()


def event_count(data: Any) -> int | None:
    """Return the smallest count of events or non-events in any arm.

    Parameters
    ----------
    data : CausalData
        The analysis rows.

    Returns
    -------
    int or None
        ``None`` unless the outcome family is binomial.
    """
    arm_codes = tuple(getattr(data, "arm_codes", ()) or ())
    if str(data.family) != "binomial" or not arm_codes:
        return None
    counts: list[int] = []
    outcome = np.asarray(data.outcome, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    observed = np.asarray(data.observed, dtype=bool)
    for code in arm_codes:
        in_arm = observed & (treatment == code)
        events = int(np.count_nonzero(outcome[in_arm] > 0.5))
        counts.extend((events, int(in_arm.sum()) - events))
    return min(counts)


def method_axis(estimator: Any) -> str:
    """Name the method scope axis of a point-treatment estimator.

    The class name is not enough where one class runs estimators whose rules behave
    differently. A ``CTMLE`` names its strategy, and an outcome-adaptive one also names its
    design, for example ``"CTMLE[greedy]"`` or ``"CTMLE[oat:shared]"``. An ``AdaptiveIPTW``
    names a form other than the default ``"targeted"``, as ``"AdaptiveIPTW[one_step]"``.
    A registry row then covers only the variant its cells ran.

    Parameters
    ----------
    estimator : object
        The fitted estimator.

    Returns
    -------
    str
        The class name, with the variant in brackets where the class has variants.
    """
    name = type(estimator).__name__
    kind = getattr(estimator, "_assessment_method", None)
    if kind == "collaborative_tmle":
        strategy = str(getattr(estimator, "strategy", ""))
        if strategy == "oat":
            strategy = f"oat:{getattr(estimator, 'oat_design', None)}"
        return f"{name}[{strategy}]"
    if kind == "adaptive_iptw":
        form = str(getattr(estimator, "form", "targeted"))
        return name if form == "targeted" else f"{name}[{form}]"
    return name


def _ratio_route(result: Any) -> str | None:
    """Read the resolved method, never the request or the learner's name."""
    config = getattr(result, "config", None)
    route = getattr(getattr(config, "ratio_route", None), "route", None)
    return route if isinstance(route, str) and route in ("classifier", "density") else None


def fit_configuration(result: TMLEResult, estimand: str) -> FitConfiguration:
    """Read the configuration of ``result`` for one estimand.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    estimand : str
        The alias the test runs for.

    Returns
    -------
    FitConfiguration
        The scope axes as the fitted result records them.
    """
    if getattr(result, "assessment_family", None) == "longitudinal":
        return _longitudinal_configuration(result, estimand)
    if getattr(result, "assessment_family", None) == "structural":
        from ._structural_refute import structural_configuration

        return structural_configuration(result, estimand)
    if is_continuous_survival(result):
        return continuous_survival_configuration(result, estimand)
    # An adaptive working-model fit has no refutation, so no test reads its configuration.
    refuse_augmented_trial(result, "refute", "refutation")
    data = result.data
    estimator = result.estimator
    estimate = result[estimand]
    n = int(data.n)
    # Only a learner that the fit runs enters the fingerprint: a declared known mechanism
    # fits no treatment learner, and a fully observed outcome fits no missingness learner.
    # A declaration read in the sample beside weights fits the treatment learner as the
    # tilt classifier.
    known = divides_by_declaration(data)
    used = ["outcome_learner"]
    if not known:
        used.append("treatment_learner")
    if not bool(np.all(data.observed)):
        used.append("missingness_learner")
    fitted = [getattr(estimator, name, None) for name in used]
    if getattr(estimator, "_assessment_method", None) == "adaptive_iptw":
        # AdaptiveIPTW fits no outcome regression. Its reduced regression of the outcome on
        # the fitted propensity takes ``reduced_outcome_learner``, else ``outcome_learner``.
        reduced = getattr(estimator, "reduced_outcome_learner", None)
        if reduced is not None:
            fitted[0] = reduced
    learners = tuple(learner_fingerprint(learner, n) for learner in fitted)
    in_sample = not getattr(estimator, "cross_fit", True)
    if in_sample:
        cross_fitting = "off"
    else:
        folds = int(getattr(estimator, "n_folds", 0))
        cross_fitting = _cross_fitting_axis(folds, len(result._repeats))
    arm_codes = tuple(getattr(data, "arm_codes", ()) or ())
    family = str(data.family)
    min_events = event_count(data)
    clusters = None if data.cluster is None else int(np.unique(data.cluster).size)
    rule = getattr(estimator, "learned_rule", None)
    rule_learner = None
    if rule is not None:
        loss = str(getattr(rule, "loss", "plug_in"))
        rule_learner = (
            loss if loss == "plug_in" else f"{loss}:{learner_fingerprint(rule.learner, n)}"
        )
    intermediate_learner = None
    if bool(getattr(data, "has_intermediate", False)):
        # The intermediate's mechanism falls back to the treatment learner, as the fit does.
        chosen = getattr(estimator, "intermediate_learner", None)
        if chosen is None:
            chosen = getattr(estimator, "treatment_learner", None)
        intermediate_learner = learner_fingerprint(chosen, n)
    scheme = getattr(estimator, "targeting_scheme", None)
    # The fit's own record. A learner changed since then changes no prediction of the fit.
    config = getattr(result, "config", None)
    columns = getattr(config, "fitted_columns", "unread")
    uncounted = getattr(config, "uncounted_models", "unread")
    if isinstance(columns, str) or isinstance(uncounted, str):
        columns, uncounted = model_columns(estimator, data, _ratio_route(result))
    return FitConfiguration(
        method=method_axis(estimator),
        estimand_kind=str(getattr(estimate, "name", estimand)),
        outcome_family=family,
        treatment_kind=str(data.treatment_kind),
        learners=learners,
        ratio_route=_ratio_route(result),
        in_sample_adaptive=in_sample
        and not all(donsker(item) for item in _in_sample_learners(estimator, data)),
        coarsened=not bool(np.all(data.observed))
        or bool(getattr(data, "has_missing_treatment", False)),
        cross_fitting=cross_fitting,
        inference=str(estimate.inference),
        known_mechanism=known,
        n=n,
        covariates_per_row=float(data.covariates.shape[1]) / max(1, n),
        min_event_count=min_events,
        clusters=clusters,
        arms=max(1, len(arm_codes)),
        rule_learner=rule_learner,
        intermediate_learner=intermediate_learner,
        weighted=bool(getattr(data, "is_weighted", False)),
        targeting=None if scheme is None else str(scheme),
        procedure=", ".join(point_settings(result)) or None,
        target=declared_target(result, estimand),
        fitted_columns=columns,
        uncounted_models=frozenset(uncounted),
    )


def _longitudinal_event_count(data: Any) -> int | None:
    """Return the smaller of the event and non-event counts at the last node, or ``None``.

    A survival panel counts the units with an event by ``T`` among those uncensored
    through ``T``. A binomial end-of-study outcome counts the uncensored outcome values.
    A Gaussian or repeated outcome has no event count.
    """
    if data.is_repeated:
        return None
    observed = np.asarray(data.uncensored_through(data.n_times), dtype=bool)
    if data.is_survival:
        events = np.asarray(data.event_by(data.n_times), dtype=float)[observed]
    elif str(data.family) == "binomial":
        events = np.asarray(data.outcome, dtype=float)[observed]
    else:
        return None
    count = int(np.count_nonzero(events > 0.5))
    return min(count, int(events.size) - count)


def _longitudinal_learners(estimator: Any, data: Any) -> tuple[Any, ...]:
    """The learners whose fits move a longitudinal estimate, in a fixed order.

    The targeted estimators fit the outcome, pseudo-outcome, treatment and censoring
    regressions. An unset pseudo learner defaults to the outcome learner. The baselines fit
    fewer. Sequential g-computation fits only its outcome
    regressions, and its pseudo learner defaults to the outcome learner. Its mechanisms feed
    the positivity diagnostics only. Sequential IPW fits only the mechanisms. The parametric
    g-formula fits a covariate model per time-varying column, an outcome or hazard model,
    and the natural-treatment models.
    """
    method = type(estimator).__name__
    # A declaration read in the sample beside weights fits its tilt with the treatment
    # learner, so only a declaration the fit divides by at every node drops the learner.
    fits_treatment = not all(
        divided_treatment_at(data, time) is not None
        for time in range(1, data.n_times + 1)
        if not data.is_held_node(time)
    )
    mechanisms = []
    # A Deep LTMLE joint learner fits every sequential mean, and its heads supply each
    # mechanism whose learner is unset.
    joint = getattr(estimator, "joint_learner", None)
    if fits_treatment:
        treatment = estimator.treatment_learner
        mechanisms.append(joint if joint is not None and treatment is None else treatment)
    if data.has_censoring:
        # An unset censoring learner is the joint learner's head when one is set, and
        # otherwise the treatment learner, as the fit resolves it.
        censoring = estimator.censoring_learner
        if censoring is None:
            censoring = joint if joint is not None else estimator.treatment_learner
        mechanisms.append(censoring)
    if data.eliminated and estimator.competing_learner is not None:
        mechanisms.append(estimator.competing_learner)
    if joint is not None:
        return (joint, joint, *mechanisms)
    # An unset pseudo learner reads the outcome learner: g-computation uses it as it is, and
    # the targeted estimators read its library as a regression.
    pseudo = getattr(estimator, "pseudo_learner", None)
    regressions = (
        estimator.outcome_learner,
        estimator.outcome_learner if pseudo is None else pseudo,
    )
    if method == "SequentialGComputation":
        return regressions
    if method == "SequentialIPW":
        return tuple(mechanisms)
    if method == "ParametricGFormula":
        from ..learners import GLM

        # ``None`` is the documented main-terms GLM default of each of these models.
        def resolved(learner: Any) -> Any:
            return GLM() if learner is None else learner

        has_covariates = any(block.shape[1] for block in data.time_varying)
        models = [resolved(estimator.covariate_learner)] if has_covariates else []
        outcome = estimator.hazard_learner if data.is_survival else estimator.outcome_learner
        models.append(resolved(outcome))
        return (*models, *mechanisms)
    return (*regressions, *mechanisms)


def _longitudinal_procedure(result: Any) -> list[str]:
    """The method settings behind the initial fits, for :attr:`FitConfiguration.procedure`."""
    estimator = result.estimator
    data = result.data
    method = type(estimator).__name__
    settings: list[str] = []
    if method == "SequentialIPW":
        settings.append(str(result.config.normalization))
    elif method == "ParametricGFormula":
        settings.append(f"draws={int(estimator.n_draws)}")
        if int(estimator.n_derivative_draws) != max(int(estimator.n_draws), 10):
            settings.append(f"derivative draws={int(estimator.n_derivative_draws)}")
    elif _survival_model(result) == "hazard":
        pooled = getattr(estimator, "hazard_pooling", "node") == "pooled"
        settings.append("pooled hazards" if pooled else "hazards by node")
    if getattr(estimator, "joint_learner", None) is not None:
        # One network fits every sequential mean in place of the backward regressions, so this
        # is another algorithm and not another learner.
        settings.append("joint network")
    if data.markov_order is not None:
        settings.append(f"markov order {int(data.markov_order)}")
    if data.eliminated:
        settings.append("eliminated event")
    return settings


def _named_class(estimator: Any) -> type:
    """The class a longitudinal fit is named after on the method axis.

    ``SurvivalDRTMLE(guard=())`` runs hazard ``LTMLE`` and reads the same numbers, so it takes
    that name on every axis, and its settings are compared with that class's defaults.
    """
    from ..longitudinal import LTMLE, SurvivalDRTMLE

    if isinstance(estimator, SurvivalDRTMLE) and not estimator.guard:
        return LTMLE
    return type(estimator)


def _targeting_settings(result: Any) -> list[str]:
    """The settings that change the targeted fit and not the initial one."""
    config = result.config
    estimator = result.estimator
    settings = []
    # Recorded here and not with the initial fit, because the path readings take the hazards
    # before any targeting, where no bound applies.
    if config.g_bounds_spec != "auto":
        settings.append(propensity_bounds(config.g_bounds))
    if config.isotonic:
        settings.append("isotonic")
    # Bounds at the full range do nothing.
    if any((lower, upper) != (0.0, 1.0) for _, _, lower, upper in config.node_bounds):
        settings.append("node bounds")
    defaults = _defaults(_named_class(estimator))
    if getattr(estimator, "alpha", None) != defaults.get("alpha"):
        settings.append("prediction bounds")
    # The studies ran the default settings whether or not a walk of theirs converged, so an
    # unconverged walk counts only where a bounded step can be the cause.
    unsolved = getattr(estimator, "step_bound", None) is not None and not result.converged
    if "tol" in defaults and looser_than(estimator, defaults, converged=not unsolved):
        settings.append("looser targeting")
    return settings


def _survival_model(result: Any) -> str | None:
    """The survival model of a survival or competing-risk outcome, and ``None`` otherwise."""
    if str(result.config.outcome_kind) not in ("survival", "competing"):
        return None
    return str(result.config.survival_model)


def _declared_censoring(data: Any) -> bool:
    """Whether the fit divides by a declared censoring factor.

    A declaration read in the sample beside weights is estimated, so it is not one. Neither is
    a declared retention of one at a node that censors no row at risk, where an undeclared fit
    also divides by one.
    """
    if not data.has_censoring:
        return False
    for time in range(1, data.n_times + 1):
        values = divided_censoring_at(data, time)
        if values is None:
            continue
        at_risk = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
        censors = bool(np.any(at_risk & ~data.censoring_target[:, time - 1]))
        if censors or bool(np.any(values[np.isfinite(values)] != 1.0)):
            return True
    return False


def _longitudinal_configuration(result: Any, estimand: str) -> FitConfiguration:
    """Read the scope axes of a longitudinal fit for one estimand.

    The estimand kind is the parameter stem, such as ``"ate_regimen"``, because a
    regimen's label is the user's own text. The outcome family is the outcome kind of a
    survival, competing-risk or repeated panel, and the outcome family otherwise.
    """
    from ..targets.base import parameter_stem

    axes = _longitudinal_axes(result)
    config = result.config
    # A working-model coefficient has no entry: it reads no one regimen or node.
    label, _, horizon = (result.parameter_index or {}).get(estimand, (None, None, None))
    # The path readings, which share ``axes``, read the initial hazards and not these settings.
    settings = [*_longitudinal_procedure(result), *_targeting_settings(result)]
    return replace(
        axes,
        estimand_kind=parameter_stem(estimand),
        inference=str(result[estimand].inference),
        known_mechanism=axes.known_mechanism or _declared_censoring(result.data),
        horizon=None if horizon is None else int(horizon),
        regimens=None if label is None else regimen_kinds(config.regimens, label) or UNNAMED,
        procedure=", ".join(settings) or None,
        target=declared_target(result, estimand),
    )


def _longitudinal_axes(result: Any) -> FitConfiguration:
    """The scope axes of a longitudinal fit that do not depend on an estimand.

    The estimand kind and the inference tag are left empty for the caller to set, and so are
    the horizon and the regimens.
    """
    data = result.data
    estimator = result.estimator
    n = int(data.n)
    used = _longitudinal_learners(estimator, data)
    learners = tuple(learner_fingerprint(learner, n) for learner in used)
    folds = int(getattr(estimator, "n_folds", 1))
    repeats = int(result.config.repeats)
    survival_model = _survival_model(result)
    kind = str(result.config.outcome_kind)
    if data.has_continuous_node:
        treatment_kind = "continuous"
    elif any(len(columns) > 1 for columns in data.treatment_components):
        treatment_kind = "vector"
    else:
        treatment_kind = "discrete"
    width = data.baseline.shape[1] + sum(block.shape[1] for block in data.time_varying)
    arms = max((len(levels) for levels in data.treatment_levels), default=1)
    return FitConfiguration(
        method=_named_class(estimator).__name__,
        estimand_kind="",
        outcome_family=kind if kind != "end_of_study" else str(data.family),
        treatment_kind=treatment_kind,
        learners=learners,
        ratio_route=_ratio_route(result),
        in_sample_adaptive=folds <= 1 and not all(donsker(item) for item in used),
        coarsened=bool(data.has_censoring),
        cross_fitting=_cross_fitting_axis(folds, repeats),
        inference="",
        known_mechanism=any(
            divided_treatment_at(data, time) is not None
            for time in range(1, data.n_times + 1)
            if not data.is_held_node(time)
        ),
        n=n,
        covariates_per_row=float(width) / max(1, n),
        min_event_count=_longitudinal_event_count(data),
        clusters=None if data.cluster is None else int(np.unique(data.cluster).size),
        arms=max(1, arms),
        nodes=int(data.n_times),
        decisions=int(data.n_decisions),
        survival_model=survival_model,
        procedure=", ".join(_longitudinal_procedure(result)) or None,
        weighted=bool(data.is_weighted),
        # Every other fit records a value of ``targeting`` that it does not use.
        targeting=str(result.config.targeting) if survival_model == "hazard" else None,
    )


def _hazard_targeting(scope: CalibrationScope) -> frozenset[str | None] | None:
    """The targeting schemes a scope prints: those of a longitudinal hazard fit.

    A point row's scheme prints only where a fit differs on it.
    """
    return None if scope.decisions is None else scope.targeting_schemes


def _cross_fitting_axis(folds: int, repeats: int) -> str:
    """The cross-fitting axis of a fit of ``folds`` folds that combines ``repeats`` splits."""
    if folds <= 1:
        return "off"
    return f"folds={folds},repeats={repeats}" if repeats > 1 else f"folds={folds}"


def continuous_survival_learners(estimator: Any, n: int) -> tuple[str, str, str]:
    """Name a continuous-time survival estimator's three learners, each library as one.

    A library is named whole, as ``hazard=[...]`` and ``censoring=[...]`` over its members'
    ``repr`` in order, so a scope that lists the default library does not cover a subset of
    it. A hazard member's ``repr`` tells ``CoxHazard`` settings apart where
    :func:`learner_fingerprint` reads a class with no ``get_params`` by its name alone.

    Parameters
    ----------
    estimator : ContinuousSurvivalTMLE
        The estimator, fitted or not.
    n : int
        The sample size, which :func:`learner_fingerprint` reads for the treatment learner.

    Returns
    -------
    tuple of str
        The hazard library, the censoring library and the treatment learner.
    """
    treatment = (
        "default"
        if estimator.treatment_learner is None
        else learner_fingerprint(estimator.treatment_learner, n)
    )
    return (
        "hazard=[" + ", ".join(repr(member) for member in estimator.hazard_library) + "]",
        "censoring=[" + ", ".join(repr(member) for member in estimator.censoring_library) + "]",
        f"treatment={treatment}",
    )


def continuous_survival_configuration(result: Any, estimand: str) -> FitConfiguration:
    """Read the scope axes of a continuous-time survival fit for one estimand.

    The estimand kind is ``"continuous:"`` and the parameter stem (``risk``, ``ate_regimen``
    or ``rr_regimen``), since an arm or cause label is the user's own text. The learners are
    named by :func:`continuous_survival_learners`, each library as one learner. The
    event count is the fewest events of any arm and cause at or before the estimand's time,
    and the event share is the share of observed events, of any cause, by that time.

    Parameters
    ----------
    result : ContinuousSurvivalResult
        The fit, with its stored estimator and data.
    estimand : str
        A reported parameter name.

    Returns
    -------
    FitConfiguration
        The scope axes as the fit records them.
    """
    from ..targets.base import parameter_stem

    estimator = result.estimator
    data = result.data
    estimate = result[estimand]
    n = int(result.n)
    stem = parameter_stem(estimand)
    times = (
        result.restricted_horizons if stem in ("rmtl_regimen", "rmst_regimen") else result.horizons
    )
    time = next(t for t in times if estimand.endswith(f" @ t={time_token(t)}]"))
    kind = "risk" if stem in ("risk_regimen", "cif_regimen") else stem
    T = np.asarray(data.time, dtype=float)
    D = np.asarray(data.event, dtype=int)
    arm = np.asarray(result.record.arm)
    codes = sorted(int(code) for code in np.unique(D) if code != 0)
    counts = [
        int(np.count_nonzero((arm == a) & (code == D) & (time >= T)))
        for a in (0, 1)
        for code in codes
    ]
    observed = T[D > 0]
    learners = continuous_survival_learners(estimator, n)
    return FitConfiguration(
        method="ContinuousSurvivalTMLE",
        estimand_kind=f"continuous:{kind}",
        outcome_family="survival" if len(result.causes) == 1 else "competing_risks",
        treatment_kind="discrete",
        learners=learners,
        # The engine's own Donsker reading (survival/engine.py): the hazard and censoring
        # libraries. The treatment learner is not read: the engine refuses a user treatment
        # learner in sample.
        in_sample_adaptive=not result.record.cross_fitted
        and not donsker((*estimator.hazard_library, *estimator.censoring_library)),
        cross_fitting=f"folds={result.record.n_folds}" if result.record.cross_fitted else "off",
        inference=str(estimate.inference),
        known_mechanism=False,
        n=n,
        covariates_per_row=float(np.asarray(data.baseline).shape[1]) / max(1, n),
        min_event_count=min(counts),
        clusters=None,
        arms=2,
        nodes=None,
        event_share=float(np.mean(observed <= time)),
        causes=len(result.causes),
        variance=str(estimator.variance),
        procedure=", ".join(continuous_survival_settings(result)),
    )


#: The instrument of the censored PIT readings of a continuous-time survival fit's survival
#: and censoring curves (X131), with one rule per curve: ``"survival"`` and ``"censoring"``.
#: Its rows in :data:`VERDICT_EVIDENCE` come from the registered studies
#: ``survival-calibration-continuous`` and ``calibration-columns``; a reading outside
#: their scope is descriptive.
CENSORED_PIT_INSTRUMENT: Final[str] = "censored_pit"
#: The estimand kind a censored PIT reading records: it reads a curve, not an estimand.
CENSORED_PIT_KIND: Final[str] = "continuous:censored_pit"
#: The instrument of the local calibration test of the same curves (X131 Part B), with the
#: same two rules. Its rows come from the registered study ``survival-calibration-local``.
CENSORED_PIT_LOCAL_INSTRUMENT: Final[str] = "censored_pit_local"
#: The estimand kind a local calibration reading records.
CENSORED_PIT_LOCAL_KIND: Final[str] = "continuous:censored_pit_local"
#: The kinds whose rows read the observed-share axis in place of the event share.
#: The instrument of the global path reading of a longitudinal or continuous-time longitudinal
#: fit's hazards (X131 Part C): :func:`cleverly.survival.diagnostics.censored_pit` on those
#: families, with one rule per clock (``"survival"``, ``"censoring"``, ``"visit"``). Its rows come
#: from the registered study ``longitudinal-calibration``.
PATH_PIT_INSTRUMENT: Final[str] = "path_pit"
#: The estimand kind a global path reading records.
PATH_PIT_KIND: Final[str] = "longitudinal:path_pit"
#: The instrument of the per-step path reading (:func:`~cleverly.survival.diagnostics.
#: local_calibration` on the same families), with the same rules.
PATH_STEP_INSTRUMENT: Final[str] = "path_step"
#: The estimand kind a per-step path reading records.
PATH_STEP_KIND: Final[str] = "longitudinal:path_step"
#: The kinds whose rows read the observed-share axis in place of the event share.
_CENSORED_PIT_KINDS: Final[frozenset[frozenset[str]]] = frozenset(
    {
        frozenset({CENSORED_PIT_KIND}),
        frozenset({CENSORED_PIT_LOCAL_KIND}),
        frozenset({PATH_PIT_KIND}),
        frozenset({PATH_STEP_KIND}),
    }
)
#: The kinds of the path readings, whose rows must restrict the observed share whatever their
#: method (X131 Part C registration review, m3).
_PATH_KINDS: Final[frozenset[frozenset[str]]] = frozenset(
    {frozenset({PATH_PIT_KIND}), frozenset({PATH_STEP_KIND})}
)


def censored_pit_configuration(result: Any, curve: str, *, local: bool = False) -> FitConfiguration:
    """Read the scope axes of a continuous-time survival fit for one censored PIT run.

    The reading has no estimand, so the configuration is the fit's own: its method, learners,
    cross-fitting, size, covariates and causes, with the estimand kind
    :data:`CENSORED_PIT_KIND`, the inference tag ``"censored_pit"`` and no variance rule. Its
    burden axis is :attr:`FitConfiguration.observed_share`, the run's observed occurrences over
    ``n``: events at or before the grid's end, or censorings before the fit's last time. The
    event count is left ``None``: the observed share alone bounds the censoring burden.

    Parameters
    ----------
    result : ContinuousSurvivalResult
        The fit, with its stored estimator and data.
    curve : {"survival", "censoring"}
        The run: the all-cause survival curve, whose occurrences are events of any cause, or
        the censoring curve, whose occurrences are censorings.
    local : bool, default=False
        Whether the reading is the local calibration test, whose kind is
        :data:`CENSORED_PIT_LOCAL_KIND` and whose inference tag is ``"censored_pit_local"``.

    Returns
    -------
    FitConfiguration
        The scope axes as the fit records them.
    """
    estimator = result.estimator
    data = result.data
    record = result.record
    n = int(result.n)
    T = np.asarray(data.time, dtype=float)
    D = np.asarray(data.event, dtype=int)
    occurred = D > 0 if curve == "survival" else D == 0
    # The rows the run observes as occurrences, as the reading counts them
    # (``survival._pit._intervals``): an event at or before the grid's end; a censoring before
    # the last time, which the censoring fit stops short of.
    if curve == "survival":
        observed_time = float(record.grid_end) >= T
    else:
        last = max((*result.horizons, *result.restricted_horizons))
        observed_time = (float(record.grid_end) >= T) & (float(last) > T)
    return FitConfiguration(
        method="ContinuousSurvivalTMLE",
        estimand_kind=CENSORED_PIT_LOCAL_KIND if local else CENSORED_PIT_KIND,
        outcome_family="survival" if len(result.causes) == 1 else "competing_risks",
        treatment_kind="discrete",
        learners=continuous_survival_learners(estimator, n),
        in_sample_adaptive=not record.cross_fitted
        and not donsker((*estimator.hazard_library, *estimator.censoring_library)),
        cross_fitting=f"folds={record.n_folds}" if record.cross_fitted else "off",
        inference=CENSORED_PIT_LOCAL_INSTRUMENT if local else CENSORED_PIT_INSTRUMENT,
        known_mechanism=False,
        n=n,
        covariates_per_row=float(np.asarray(data.baseline).shape[1]) / max(1, n),
        min_event_count=None,
        clusters=None,
        arms=2,
        nodes=None,
        causes=len(result.causes),
        variance=None,
        coarsened=False,
        observed_share=float(np.mean(occurred & observed_time)),
        fitted_columns=_clock_columns(record, curve),
    )


def _clock_columns(record: Any, clock: str) -> float | None:
    """The columns of the models behind one clock, as the fit counted them.

    The survival clock reads the hazards of the events and the censoring clock those of the
    censoring. The visit clock has no global test, so its models are not counted.
    """
    names = {"survival": "hazard_columns", "censoring": "censoring_columns"}
    if clock not in names:
        return None
    found = getattr(record, names[clock])
    return float("inf") if isinstance(found, str) else found


def path_method(result: Any) -> str:
    """Name a longitudinal fit's method on the path readings' method axis.

    A ``LTMLE`` with ``survival_model="hazard"`` and TMLE targeting is ``"LTMLE"``. Any other
    form of the class carries its form after a colon (``"LTMLE:iterated_mean"``,
    ``"LTMLE:sdr"``), so that a row of one form never covers another. A ``SurvivalDRTMLE`` with
    ``guard=()`` runs hazard ``LTMLE`` and takes its name.

    Parameters
    ----------
    result : LongitudinalResult
        The fit.

    Returns
    -------
    str
        The method's name on the axis.
    """
    estimator = result.estimator
    name = type(estimator).__name__
    method = str(getattr(result, "fitted_method", "tmle"))
    if method != "tmle":
        return f"{name}:{method}"
    if name == "LTMLE" and getattr(estimator, "survival_model", None) != "hazard":
        return f"{name}:{getattr(estimator, 'survival_model', None)}"
    return _named_class(estimator).__name__


def path_calibration_configuration(result: Any, clock: Any, *, step: bool) -> FitConfiguration:
    """Read the scope axes of a longitudinal or continuous-time longitudinal fit for one clock.

    The reading has no estimand, so the configuration is the fit's own, with the estimand kind
    :data:`PATH_PIT_KIND` or :data:`PATH_STEP_KIND` and the instrument as the inference tag. Its
    burden axis is :attr:`FitConfiguration.observed_share`, the share of the clock's paths
    that fire: units, or on the visit clock the gaps between visits. A fit whose censoring
    nodes are declared records ``known_mechanism=True`` on its censoring clock, so no row covers
    that clock.

    Parameters
    ----------
    result : LongitudinalResult or ContinuousLongitudinalResult
        The fit, with its stored estimator and data.
    clock : Clock
        The clock's arrays (:class:`cleverly.survival._path_calibration.Clock`).
    step : bool
        Whether the reading is the per-step one.

    Returns
    -------
    FitConfiguration
        The scope axes as the fit records them.
    """
    from .._continuous_longitudinal_family import CONTINUOUS_LONGITUDINAL_FAMILY

    kind = PATH_STEP_KIND if step else PATH_PIT_KIND
    instrument = PATH_STEP_INSTRUMENT if step else PATH_PIT_INSTRUMENT
    share = float(np.mean(np.asarray(clock.fired, dtype=bool)))
    if getattr(result, "assessment_family", None) == CONTINUOUS_LONGITUDINAL_FAMILY:
        estimator = result.estimator
        data = result.data
        n = int(data.n)
        codes = np.unique(np.asarray(data.event, dtype=int))
        causes = len(data.causes) if data.causes else int(np.sum(codes != 0))
        weight = getattr(data, "_weight", None)
        libraries = (
            ("hazard", estimator.hazard_library),
            ("censoring", estimator.censoring_library),
            ("visit", estimator.visit_library),
        )
        return FitConfiguration(
            method=type(estimator).__name__,
            estimand_kind=kind,
            outcome_family="competing_risks" if causes > 1 else "survival",
            treatment_kind="discrete",
            learners=tuple(
                f"{label}=[" + ", ".join(repr(member) for member in library) + "]"
                for label, library in libraries
            ),
            cross_fitting=f"folds={estimator.n_folds}" if estimator.cross_fit else "off",
            inference=instrument,
            known_mechanism=False,
            n=n,
            covariates_per_row=float(data.baseline.shape[1] + data.covariates.shape[1]) / max(1, n),
            min_event_count=None,
            clusters=None,
            arms=2,
            nodes=None,
            causes=causes,
            weighted=weight is not None and not bool(np.allclose(np.asarray(weight), 1.0)),
            coarsened=True,
            observed_share=share,
            fitted_columns=_clock_columns(result.record, clock.name),
        )
    # A declared retention leaves the censoring clock's steps unmodelled, which no cell ran. A
    # node with no censoring in the data (``no_censoring_nodes``, which the fit fills itself) is
    # not a declaration, and the event clock never reads the censoring model.
    mechanism = getattr(result, "mechanism", None)
    declared = clock.name == "censoring" and bool(
        getattr(mechanism, "known_censoring_nodes", ()) or ()
    )
    axes = _longitudinal_axes(result)
    # The path readings take the first split's initial hazards, before any targeting.
    return replace(
        axes,
        method=path_method(result),
        cross_fitting=axes.cross_fitting.split(",", 1)[0],
        targeting=None,
        estimand_kind=kind,
        inference=instrument,
        known_mechanism=axes.known_mechanism or declared,
        min_event_count=None,
        observed_share=share,
        fitted_columns=_clock_columns(result.config, clock.name),
    )


def _frozen(values: Iterable[Any] | None) -> frozenset[Any] | None:
    return None if values is None else frozenset(values)


def _within(value: float | None, bounds: tuple[float, float]) -> bool:
    """Whether ``value`` lies in the closed range ``bounds``; ``None`` never does."""
    return value is not None and bounds[0] <= value <= bounds[1]


def exceeds_studied(strength: float, limit: float) -> bool:
    """Whether a sensitivity strength lies above the largest one a study measured.

    Parameters
    ----------
    strength : float
        The strength of the reading.
    limit : float
        The largest measured strength.

    Returns
    -------
    bool
        ``False`` also for a strength that differs from ``limit`` by rounding only.
    """
    return strength > limit * (1.0 + 1e-9)


def _covariates_squared_per_row(fit: FitConfiguration) -> float:
    """``p**2 / n``, from the recorded ``p / n``."""
    return fit.covariates_per_row**2 * fit.n


def _columns_squared_per_row(fit: FitConfiguration) -> float:
    """``d**2 / n`` for the ``d`` columns that the fit's models build, 0 where none is counted."""
    return (fit.fitted_columns or 0.0) ** 2 / max(1, fit.n)


def _in_order(models: Iterable[str]) -> list[str]:
    """Nuisance models in the order in which their cause is named."""
    order = ("treatment", "intermediate", "outcome", "response")
    return sorted(models, key=order.index)


def _named_uncounted(scope: CalibrationScope, fit: FitConfiguration) -> list[str]:
    """The models of ``fit`` with no column count for which ``scope`` asks for one."""
    return _in_order((scope.counted_models or frozenset()) & fit.uncounted_models)


def _models(names: list[str]) -> str:
    """Such as ``"treatment model"`` or ``"treatment and intermediate models"``."""
    return f"{_joined(names)} model{'s' if len(names) > 1 else ''}"


def _joined(parts: list[str]) -> str:
    if len(parts) <= 1:
        return "".join(parts)
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def level_texts(levels: Iterable[float], beside: Iterable[float] = ()) -> str:
    """Confidence levels as percentages, such as ``"95%"`` or ``"90% and 95%"``.

    Parameters
    ----------
    levels : iterable of float
        The levels to print, as proportions.
    beside : iterable of float
        Levels printed elsewhere in the same sentence, from which the texts must differ.

    Returns
    -------
    str
        The levels in increasing order.
    """
    # Rounded to the tolerance that makes two levels one, so ``1 - 0.05`` prints as 95%.
    shown = sorted({round(100.0 * value, 7) for value in levels})
    texts = distinct_texts((*shown, *(round(100.0 * value, 7) for value in beside)))
    return _joined([f"{texts[value]}%" for value in shown])


#: Two tilts, or two confidence levels, that differ by no more than this are one value: a
#: ``linspace`` end and ``1 - 0.05`` miss the value they stand for by rounding only.
_SAME_VALUE: Final[float] = 1e-9


def _measured(value: float, studied: Iterable[float]) -> bool:
    """Whether ``value`` is one of the ``studied`` values, up to rounding."""
    return any(abs(value - item) <= _SAME_VALUE for item in studied)


def _outside(value: float, studied: Iterable[float]) -> bool:
    """Whether ``value`` lies outside the closed, signed range of the ``studied`` values."""
    values = tuple(studied)
    return value < min(values) - _SAME_VALUE or value > max(values) + _SAME_VALUE


def _listed(values: Iterable[float]) -> str:
    """The values in increasing order, such as ``"-1, 1 and 2"``."""
    texts = distinct_texts(values)
    return _joined([texts[value] for value in sorted(texts)])


@dataclass(frozen=True)
class CalibrationScope:
    """The configurations a rule's calibration cells covered.

    A categorical axis holds the set of covered values. ``None`` leaves an axis unrestricted,
    which only a row with an exact reference may do. A fit matches a row only when every axis
    matches. The numeric axes follow the plan's match rules: a lower bound on ``n``, the
    event count and the cluster count, and an upper bound on the covariate count over ``n``
    and, where a learner's behaviour switches with ``n``, on ``n``.

    Parameters
    ----------
    methods, estimand_kinds, outcome_families, treatment_kinds : frozenset of str or None
        The covered values of the first four axes of :class:`FitConfiguration`.
    in_sample_adaptive : bool
        Whether the row covers an in-sample fit with a learner outside the Donsker classes
        (:attr:`FitConfiguration.in_sample_adaptive`). Every row whose cells ran parametric
        nuisance fits sets ``False``: its readings were measured where the remainder of an
        in-sample fit vanishes (X129, B2). No row pins the learners themselves.
    coarsened : bool
        Whether the row covers a fit with missing or censored data
        (:attr:`FitConfiguration.coarsened`). A row sets ``False`` unless its cells ran such
        data.
    cross_fitting, inference : frozenset of str or None
        The covered cross-fitting settings and inference statuses.
    known_mechanism : frozenset of bool or None
        The covered values of the known-mechanism declaration.
    arms : frozenset of int or None
        The covered treatment level counts.
    replicates : frozenset of int or None, or None
        The covered replicate counts R. A row calibrated at one R covers no other. ``None``
        inside the set stands for a reading that is not about a replicate count.
    nodes : frozenset of int or None, or None
        The covered treatment node counts ``T``. ``None`` inside the set stands for a
        point-treatment fit, which has no node count, so a point row holds
        ``frozenset({None})``.
    decisions : frozenset of int or None, or None
        The covered treatment decision counts (:attr:`FitConfiguration.decisions`). In this
        and the next four axes, ``None`` inside the set stands for a fit that records none.
    horizons : frozenset of int or None, or None
        The covered nodes whose outcome the estimand reads (:attr:`FitConfiguration.horizon`).
    survival_models : frozenset of str or None, or None
        The covered survival models (:attr:`FitConfiguration.survival_model`).
    regimens : frozenset of str or None, or None
        The covered kinds of regimen (:attr:`FitConfiguration.regimens`).
    procedures : frozenset of str or None, or None
        The covered method settings (:attr:`FitConfiguration.procedure`).
    targets : frozenset of str or None, or None
        The covered declared targets (:attr:`FitConfiguration.target`). ``"unnamed"`` stands
        for many different declarations, so no row may hold it.
    n_min : int
        The smallest covered ``n``.
    n_max : int or None
        The largest covered ``n``, or ``None`` where no learner switches behaviour with ``n``.
    covariates_per_row_max : float or None
        The largest covered adjustment columns over ``n``.
    covariates_squared_per_row_max : float or None
        The largest covered square of the adjustment columns over ``n``. The second-order bias
        of an omitted-variable bound, of a tilted interval and of a global calibration test is
        of order ``p / sqrt(n)`` standard errors, which a cap on ``p / n`` alone lets grow with
        ``n``.
    columns_squared_per_row_max : float or None
        The largest covered square of the columns that a nuisance model builds
        (:attr:`FitConfiguration.fitted_columns`) over ``n``. The same bias follows these
        columns, so ten covariates with all their products are as wide as 65 covariates. The
        count covers a point fit with arms or atoms of a dose, the Cox libraries of a
        continuous-time fit and the node models of a hazard ``LTMLE``. A model with no such count
        passes this cap, so ``counted_models`` names those that need one.
    counted_models : frozenset of str or None
        The nuisance models that must have a column count (:attr:`FitConfiguration.uncounted_models`
        names those without one). They are the models whose error the interval carries beyond a
        product of two errors, in a direction that can lose coverage. For any other model a
        learner with no count is covered. ``None`` where the row caps no columns, and on
        the global calibration tests, where the covariate caps answer for such a learner.
    min_event_count_min : int or None
        The smallest covered event count, for a binary or event outcome.
    clusters_min : int or None
        The smallest covered cluster count. ``None`` leaves a clustered fit uncovered.
    placebo_draws : frozenset of str or None
        The covered placebo draws (:attr:`FitConfiguration.placebo_draw`). A placebo row
        restricts it; every other row leaves it ``None``.
    causes : frozenset of int or None
        The covered event-type counts of a continuous-time survival fit
        (:attr:`FitConfiguration.causes`).
    event_share_range : tuple of float or None
        The covered range ``(low, high)`` of :attr:`FitConfiguration.event_share`, both ends
        included. A fit that records no event share lies outside a restricted range.
    variances : frozenset of str or None, or None
        The covered variance rules of a continuous-time survival fit
        (:attr:`FitConfiguration.variance`). ``None`` inside the set stands for a reading
        with no variance rule, such as a censored PIT reading.
    rule_learners : frozenset of str or None
        The covered rule learners (:attr:`FitConfiguration.rule_learner`).
    weighted : frozenset of bool or None
        The covered values of :attr:`FitConfiguration.weighted`.
    targeting_schemes : frozenset of str or None, or None
        The covered targeting schemes (:attr:`FitConfiguration.targeting`). ``None`` inside
        the set stands for a fit that records none.
    strength_max : float or None
        The largest covered sensitivity strength (:attr:`FitConfiguration.strength`): a bias
        multiplier or a ``Gamma``. A fit that records no strength lies outside a restricted
        bound.
    tilts : frozenset of float or None
        The measured missingness tilts (:attr:`FitConfiguration.tilt`). The scope covers the
        closed, signed range from the smallest to the largest of them, and
        :func:`cap_tilt` adds the conditions that the estimate's support label sets. A fit that
        records no tilt lies outside a restricted range.
    levels : frozenset of float or None
        The covered confidence levels (:attr:`FitConfiguration.level`), which are the levels the
        cells ran. An empty set raises ``ValueError``. The level is the number that the user
        passed, and each instrument gives it one meaning: the coverage of each one-sided limit
        for ``ovb_limit``, and of a two-sided interval for ``msm_bound_limit``,
        ``evalue_limit`` and the missingness tilt. A fit that records no level lies outside a
        restricted set, and coverage at one level says nothing certain about another.
    observed_share_range : tuple of float or None
        The covered range ``(low, high)`` of :attr:`FitConfiguration.observed_share`, both
        ends included. A fit that records no observed share lies outside a restricted range.
    ratio_routes : frozenset of str or None
        Density ratio methods covered for the original fit and every placebo refit.
    """

    methods: frozenset[str] | None = None
    estimand_kinds: frozenset[str] | None = None
    outcome_families: frozenset[str] | None = None
    treatment_kinds: frozenset[str] | None = None
    in_sample_adaptive: bool = True
    coarsened: bool = True
    cross_fitting: frozenset[str] | None = None
    inference: frozenset[str] | None = None
    known_mechanism: frozenset[bool] | None = None
    arms: frozenset[int] | None = None
    replicates: frozenset[int | None] | None = None
    nodes: frozenset[int | None] | None = None
    decisions: frozenset[int | None] | None = None
    horizons: frozenset[int | None] | None = None
    survival_models: frozenset[str | None] | None = None
    regimens: frozenset[str | None] | None = None
    procedures: frozenset[str | None] | None = None
    targets: frozenset[str | None] | None = None
    n_min: int = 0
    n_max: int | None = None
    covariates_per_row_max: float | None = None
    covariates_squared_per_row_max: float | None = None
    columns_squared_per_row_max: float | None = None
    counted_models: frozenset[str] | None = None
    min_event_count_min: int | None = None
    clusters_min: int | None = None
    placebo_draws: frozenset[str] | None = None
    causes: frozenset[int] | None = None
    event_share_range: tuple[float, float] | None = None
    variances: frozenset[str | None] | None = None
    rule_learners: frozenset[str] | None = None
    weighted: frozenset[bool] | None = None
    targeting_schemes: frozenset[str | None] | None = None
    strength_max: float | None = None
    tilts: frozenset[float] | None = None
    levels: frozenset[float] | None = None
    observed_share_range: tuple[float, float] | None = None
    ratio_routes: frozenset[str] | None = None

    def __post_init__(self) -> None:
        for name in (
            "methods",
            "estimand_kinds",
            "outcome_families",
            "treatment_kinds",
            "cross_fitting",
            "inference",
            "known_mechanism",
            "arms",
            "replicates",
            "nodes",
            "decisions",
            "horizons",
            "survival_models",
            "regimens",
            "procedures",
            "targets",
            "placebo_draws",
            "ratio_routes",
            "causes",
            "variances",
            "rule_learners",
            "weighted",
            "targeting_schemes",
            "tilts",
            "levels",
            "counted_models",
        ):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        if self.levels is not None and not self.levels:
            raise ValueError("a scope with no confidence level covers no fit; drop its row")

    @classmethod
    def unrestricted(cls) -> CalibrationScope:
        """Return the scope that covers every fit.

        Returns
        -------
        CalibrationScope
            Only a row with an exact reference may use it.
        """
        return cls()

    def mismatches(self, fit: FitConfiguration | None) -> list[str]:
        """Name every axis on which ``fit`` lies outside this scope, in axis order.

        Parameters
        ----------
        fit : FitConfiguration or None
            The configuration to test. ``None`` is a fit whose configuration could not be
            read, which only an unrestricted scope covers.

        Returns
        -------
        list of str
            The axis name and the fit's value for each axis, empty when the fit is covered.
        """
        if fit is None:
            return [] if self == CalibrationScope.unrestricted() else ["an unreadable fit"]
        found: list[str] = []
        pairs: tuple[tuple[str, frozenset[Any] | None, Any], ...] = (
            ("method", self.methods, fit.method),
            ("estimand kind", self.estimand_kinds, fit.estimand_kind),
            ("outcome family", self.outcome_families, fit.outcome_family),
            ("treatment kind", self.treatment_kinds, fit.treatment_kind),
            ("cross-fitting", self.cross_fitting, fit.cross_fitting),
            ("inference status", self.inference, fit.inference),
            ("known mechanism", self.known_mechanism, fit.known_mechanism),
            ("arm count", self.arms, fit.arms),
            ("replicate count", self.replicates, fit.replicates),
            ("node count", self.nodes, fit.nodes),
            ("treatment decision count", self.decisions, fit.decisions),
            ("horizon", self.horizons, fit.horizon),
            ("survival model", self.survival_models, fit.survival_model),
            ("regimen kinds", self.regimens, fit.regimens),
            ("procedure", self.procedures, fit.procedure),
            ("declared target", self.targets, fit.target),
            ("placebo draw", self.placebo_draws, fit.placebo_draw),
            ("density ratio method", self.ratio_routes, fit.ratio_route),
            ("rule learner", self.rule_learners, fit.rule_learner),
            ("weighted", self.weighted, fit.weighted),
            ("targeting scheme", self.targeting_schemes, fit.targeting),
        )
        for axis, covered, value in pairs:
            if covered is not None and value not in covered:
                found.append(f"{axis} {value!r}")
        if fit.in_sample_adaptive and not self.in_sample_adaptive:
            found.append("in-sample learner outside the Donsker classes")
        if fit.coarsened and not self.coarsened:
            found.append("missing or censored data")
        if fit.n < self.n_min:
            found.append(f"n = {fit.n} (below {self.n_min})")
        if self.n_max is not None and fit.n > self.n_max:
            found.append(f"n = {fit.n} (above {self.n_max})")
        if (
            self.covariates_per_row_max is not None
            and fit.covariates_per_row > self.covariates_per_row_max
        ):
            found.append(f"covariates per row {fit.covariates_per_row:.4g}")
        if self.covariates_squared_per_row_max is not None and exceeds_studied(
            _covariates_squared_per_row(fit), self.covariates_squared_per_row_max
        ):
            found.append(f"squared covariates per row {_covariates_squared_per_row(fit):.4g}")
        if self.columns_squared_per_row_max is not None and exceeds_studied(
            _columns_squared_per_row(fit), self.columns_squared_per_row_max
        ):
            found.append(f"squared fitted columns per row {_columns_squared_per_row(fit):.4g}")
        flexible = _named_uncounted(self, fit)
        if flexible:
            found.append(f"no column count for the {_models(flexible)}")
        if self.min_event_count_min is not None and (
            fit.min_event_count is None or fit.min_event_count < self.min_event_count_min
        ):
            found.append(f"minimum event count {fit.min_event_count}")
        if fit.clusters is not None and (
            self.clusters_min is None or fit.clusters < self.clusters_min
        ):
            found.append(f"cluster count {fit.clusters}")
        # The order follows plain_mismatches, which names the same axes in plain words.
        if self.causes is not None and fit.causes not in self.causes:
            found.append(f"cause count {fit.causes!r}")
        # A fit with no variance rule (any method but ContinuousSurvivalTMLE) differs on its
        # method already, so the variance axis does not name it again.
        if (
            self.variances is not None
            and fit.variance is not None
            and fit.variance not in self.variances
        ):
            found.append(f"variance rule {fit.variance!r}")
        if self.event_share_range is not None and not _within(
            fit.event_share, self.event_share_range
        ):
            found.append(f"event share {fit.event_share!r}")
        if self.observed_share_range is not None and not _within(
            fit.observed_share, self.observed_share_range
        ):
            found.append(f"observed share {fit.observed_share!r}")
        if self.strength_max is not None:
            if fit.strength is None:
                found.append("strength None (no single strength)")
            elif exceeds_studied(fit.strength, self.strength_max):
                texts = distinct_texts((fit.strength, self.strength_max), digits=4)
                found.append(f"strength {texts[fit.strength]} (above {texts[self.strength_max]})")
        if self.tilts is not None:
            if fit.tilt is None:
                found.append("tilt None (no single tilt)")
            elif _outside(fit.tilt, self.tilts):
                below = fit.tilt < min(self.tilts)
                end = min(self.tilts) if below else max(self.tilts)
                texts = distinct_texts((fit.tilt, end))
                found.append(
                    f"tilt {texts[fit.tilt]} ({'below' if below else 'above'} {texts[end]})"
                )
        if self.levels is not None:
            if fit.level is None:
                found.append("confidence level None (no single level)")
            elif not _measured(fit.level, self.levels):
                texts = distinct_texts((fit.level, *self.levels))
                covered_levels = ", ".join(texts[value] for value in sorted(self.levels))
                found.append(f"confidence level {texts[fit.level]} (not {covered_levels})")
        return found

    def mismatch(self, fit: FitConfiguration | None) -> str | None:
        """Name the first axis on which ``fit`` lies outside this scope.

        Parameters
        ----------
        fit : FitConfiguration or None
            The configuration to test. ``None`` is a fit whose configuration could not be
            read, which only an unrestricted scope covers.

        Returns
        -------
        str or None
            The axis name and the fit's value, or ``None`` when the fit is covered.
        """
        found = self.mismatches(fit)
        return found[0] if found else None

    def covers(self, fit: FitConfiguration | None) -> bool:
        """Return whether ``fit`` lies inside this scope.

        Parameters
        ----------
        fit : FitConfiguration or None
            The configuration to test.

        Returns
        -------
        bool
            ``True`` when every axis matches.
        """
        return self.mismatch(fit) is None

    def describe(self) -> str:
        """Return the covered configuration in one line.

        Returns
        -------
        str
            The restricted axes, or ``"every configuration"``.
        """
        parts: list[str] = []
        for label, values in (
            ("methods", self.methods),
            ("estimands", self.estimand_kinds),
            ("outcome families", self.outcome_families),
            ("treatment kinds", self.treatment_kinds),
            ("cross-fitting", self.cross_fitting),
            ("inference", self.inference),
            ("density ratio methods", self.ratio_routes),
        ):
            if values is not None:
                parts.append(f"{label} {sorted(map(str, values))}")
        for label, recorded in (
            ("node counts", self.nodes),
            ("treatment decision counts", self.decisions),
            ("horizons", self.horizons),
            ("survival models", self.survival_models),
            ("regimen kinds", self.regimens),
            ("procedures", self.procedures),
            ("declared targets", self.targets),
            ("weighted", self.weighted),
            ("targeting schemes", _hazard_targeting(self)),
        ):
            # An axis that covers only fits that record no value says nothing about them.
            if recorded is not None and recorded != {None}:
                parts.append(f"{label} {sorted(map(str, recorded))}")
        if not self.in_sample_adaptive:
            parts.append("in-sample learners in the Donsker classes")
        if not self.coarsened and not _censored_family(self):
            parts.append("no missing or censored data")
        if self.n_min:
            parts.append(f"n >= {self.n_min}")
        if self.n_max is not None:
            parts.append(f"n <= {self.n_max}")
        if self.covariates_per_row_max is not None:
            parts.append(f"covariates per row <= {self.covariates_per_row_max:.4g}")
        if self.covariates_squared_per_row_max is not None:
            parts.append(f"squared covariates per row <= {self.covariates_squared_per_row_max:.4g}")
        if self.columns_squared_per_row_max is not None:
            parts.append(
                f"squared fitted columns per row <= {self.columns_squared_per_row_max:.4g}"
            )
        if self.counted_models:
            parts.append(f"a column count for the {_models(_in_order(self.counted_models))}")
        if self.causes is not None:
            parts.append(f"causes {sorted(self.causes)}")
        for label, bounds in (
            ("event share", self.event_share_range),
            ("observed share", self.observed_share_range),
        ):
            if bounds is not None:
                parts.append(f"{label} {bounds[0]:.4g} to {bounds[1]:.4g}")
        if self.tilts is not None:
            texts = distinct_texts(self.tilts)
            parts.append(f"tilt {texts[min(self.tilts)]} to {texts[max(self.tilts)]}")
        if self.levels is not None:
            parts.append(f"confidence level {_listed(self.levels)}")
        return "; ".join(parts) if parts else "every configuration"


@dataclass(frozen=True)
class StudyCells:
    """The cells of one registered study that a row cites.

    Parameters
    ----------
    study : str
        The registered study id.
    cells : tuple of str
        The ids of its size, power or coverage cells.
    """

    study: str
    cells: tuple[str, ...] = ()


@dataclass(frozen=True)
class VerdictEvidence:
    """One row of evidence that licenses a verdict.

    Parameters
    ----------
    instrument : str
        The refutation test name, for example ``"placebo"``.
    rule : str
        The reading the row licenses, for example ``"t"`` or ``"bias_band"``.
    rung : {"L0", "L1", "L2", "L3"}
        The evidence rung. A verdict needs ``"L2"`` or ``"L3"``.
    theory : str
        A locator for the theory of the rule, and a statement of what is measured, not proved.
    scope : CalibrationScope
        The configurations the evidence covers.
    sentence : str
        The only interpretation text the test may print when the row covers the fit.
    studies : tuple of StudyCells
        The registered studies that measured the row, each with the cells it cites. Required for
        ``"L2"`` and ``"L3"`` unless ``exact`` is true.
    exact : bool
        Whether the reference follows from the construction, so no study is needed.
    """

    instrument: str
    rule: str
    rung: Rung
    theory: str
    scope: CalibrationScope
    sentence: str
    studies: tuple[StudyCells, ...] = ()
    exact: bool = False

    def __post_init__(self) -> None:
        if self.rung not in RUNGS:
            raise ValueError(f"unknown rung {self.rung!r}; choose from {list(RUNGS)}")
        if self.rung in ("L2", "L3") and not (self.exact or self.studies):
            raise ValueError(
                f"{self.instrument}/{self.rule} claims {self.rung} without a registered study "
                "and without an exact reference"
            )
        if self.scope == CalibrationScope.unrestricted() and not self.exact:
            raise ValueError(
                f"{self.instrument}/{self.rule} declares an unrestricted scope without an "
                "exact reference"
            )
        if len(set(self.study_ids)) < len(self.studies):
            raise ValueError(f"{self.instrument}/{self.rule} cites one study in two records")

    @property
    def study_ids(self) -> tuple[str, ...]:
        """The ids of the cited studies, in order."""
        return tuple(record.study for record in self.studies)

    @property
    def cells(self) -> tuple[str, ...]:
        """The cited cells of every study, in order."""
        return tuple(cell for record in self.studies for cell in record.cells)


@dataclass(frozen=True)
class Resolution:
    """The answer of :func:`resolve` for one reading.

    Parameters
    ----------
    rung : {"L0", "L1", "L2", "L3"}
        The rung the reading prints at.
    licensed : bool
        Whether the rung licenses a verdict.
    sentence : str
        The interpretation sentence the test may print.
    evidence : VerdictEvidence or None
        The covering row, or ``None`` when the reading is descriptive.
    plain : str
        What sets the reading's pass or fail, or what the nearest studied fits were and
        how this fit differs, in plain words for a printed summary.
    causes : LimitCauses or None
        Why the confidence limits of a sensitivity analysis are descriptive
        (:func:`read_limits`). ``None`` on a licensed reading, on every other instrument, and
        where no cause has a name of its own.
    """

    rung: Rung
    licensed: bool
    sentence: str
    evidence: VerdictEvidence | None = None
    plain: str = ""
    causes: LimitCauses | None = None


DESCRIPTIVE_SENTENCE = (
    "No calibration covers this configuration, so the numbers are descriptive and the "
    "report states no verdict."
)

#: The setting text of a fit whose curve reads the raw propensity (``calibrate_propensity``).
#: The cells of the studies that ``tests/canonical/recorded-before.md`` lists for X151-F18 ran
#: it, and the ledger carries their result to today's calibrated default, so their rows cover
#: both. Only a fit that would calibrate records it.
_RAW_CURVE: Final[str] = "raw propensity curve"

#: The bounds that the omitted-variable and stratum E-value cells declared. On those cells the
#: pair and ``"auto"`` give the same estimates and standard errors, so their rows cover both.
_DECLARED_BOUNDS: Final[str] = "propensity bounds (0.01, 0.99)"


def _settings(*held: str, bounds: bool = False, raw: bool = False) -> frozenset[str | None]:
    """The setting texts of a row whose cells ran ``held``.

    ``bounds`` and ``raw`` add the two settings that a row covers with and without:
    :data:`_DECLARED_BOUNDS` and :data:`_RAW_CURVE`. The order is that of
    :func:`~cleverly.validation._fit_record.point_settings`.
    """
    return frozenset(
        ", ".join((*before, *held, *after)) or None
        for before in (((), (_DECLARED_BOUNDS,)) if bounds else ((),))
        for after in (((), (_RAW_CURVE,)) if raw else ((),))
    )


#: The declared target of the study cells that contrast the static plans ``always`` and
#: ``never`` of a two-level treatment.
_OPPOSITE_PLANS: Final[str] = "static plans that differ at every decision"

#: The registered study that calibrated the longitudinal refutation rules (X82 SL).
_LONGITUDINAL_STUDY = "refuter-calibration-longitudinal"

#: Its declared thresholds, as the registry ``theory`` line states them (X82 plan 8.3 and 8.5).
_GROSS_MISCALIBRATION = (
    "Checked against gross miscalibration only: 200 trials, pass at no more than 17 "
    "rejections. True size 0.05 passes with probability 0.988, 0.08 with 0.663, 0.10 with "
    "0.285, and 0.15 with 0.004. Power: 50 trials of the same configuration under {defect}, "
    "pass at no fewer than 38 detections."
)

#: The calibrated cells of the study: method, outcome family, cross-fitting, learner
#: fingerprints, the law the sentence names, and the smallest event count of the size cell.
_LONGITUDINAL_CELLS: Final[dict[str, tuple[str, str, str, tuple[str, ...], str, int | None]]] = {
    "L1": (
        "LTMLE",
        "survival",
        "folds=5",
        ("GLM()",),
        "the registered censored survival law, iterated-mean risk contrast at t = 2",
        122,
    ),
    "S1": (
        "SDR",
        "gaussian",
        "folds=5",
        ("GLM(family='gaussian')", "GLM()"),
        "the study's end-of-study law E",
        None,
    ),
    "I1": (
        "IPSI",
        "gaussian",
        "folds=5",
        ("GLM(family='gaussian')", "GLM()"),
        "the study's end-of-study law E, odds x2 against the natural course",
        None,
    ),
    "B1": (
        "SequentialGComputation",
        "gaussian",
        "off",
        ("GLM(family='gaussian')",),
        "the study's end-of-study law E",
        None,
    ),
    "B2": (
        "SequentialIPW",
        "gaussian",
        "off",
        ("GLM()",),
        "the study's end-of-study law E, Hajek weights",
        None,
    ),
    "B3": (
        "ParametricGFormula",
        "gaussian",
        "off",
        ("GLM()", "GLM(family='gaussian')"),
        "the study's end-of-study law E, 10 simulation draws per unit",
        None,
    ),
    # X82 follow-up SD. The resolved regression learner is the Gaussian outcome GLM.
    "SN1": (
        "StructuralNestedMean",
        "gaussian",
        "folds=5",
        ("GLM(family='gaussian')", "GLM()"),
        "the study's end-of-study law E, intercept-only blips",
        None,
    ),
}

#: The regimen kinds, the method settings and the declared target each cell of the study
#: fitted, on the axes of :attr:`FitConfiguration.regimens`, :attr:`FitConfiguration.procedure`
#: and :attr:`FitConfiguration.target`. The registry test reads them off one fresh fit per cell.
_LONGITUDINAL_DESIGNS: Final[dict[str, tuple[str, str | None, str]]] = {
    "L1": ("static and static", None, _OPPOSITE_PLANS),
    "S1": ("static and static", None, _OPPOSITE_PLANS),
    "I1": (
        "incremental x1 and incremental x2",
        None,
        "incremental x1 and incremental x2",
    ),
    "B1": ("static and static", None, _OPPOSITE_PLANS),
    "B2": ("static and static", "hajek", _OPPOSITE_PLANS),
    "B3": ("static and static", "draws=10", _OPPOSITE_PLANS),
    "SN1": ("static and static", "intercept blips", _OPPOSITE_PLANS),
}

#: The readings each instrument calibrates: rule, size reading, power readings, refit count,
#: plan section, and the defect its power cell injects. The study also registered ``subset``;
#: its rows were withdrawn because a valid SDR pipeline on another law inside the same scope
#: was rejected at 0.127 against the study law's 0.045 (X130 plan 2.2).
_LONGITUDINAL_READINGS: Final[dict[str, tuple[str, str, tuple[str, ...], int, str, str]]] = {
    "placebo": (
        "t",
        "placebo",
        ("placebo_stale_rows",),
        20,
        "5.1.3",
        "a stale-row placebo that keeps a declared share of recorded treatments",
    ),
    "negative_control_outcome": (
        "z",
        "negative_control",
        ("negative_control_confounded",),
        1,
        "5.7",
        "a control that also reads an unmeasured cause of the first treatment",
    ),
}


def _longitudinal_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the X82 SL study's passing size and power cells license."""
    rows: list[VerdictEvidence] = []
    for instrument, (rule, size, powers, refits, section, defect) in _LONGITUDINAL_READINGS.items():
        for cell, (method, family, folds, _learners, law, events) in _LONGITUDINAL_CELLS.items():
            if instrument == "negative_control_outcome" and family == "survival":
                # ``refute`` refuses a negative-control outcome on a survival fit.
                continue
            # A negative-control reading is scoped by the control's own outcome family and
            # event count, and the control of law E is Gaussian.
            fitting = "five-fold cross-fitting" if folds == "folds=5" else "no cross-fitting"
            regimens, procedure, target = _LONGITUDINAL_DESIGNS[cell]
            rows.append(
                VerdictEvidence(
                    instrument=instrument,
                    rule=rule,
                    rung="L2",
                    theory=(
                        f"X82 plan {section}, 8.3 and 8.5. "
                        + _GROSS_MISCALIBRATION.format(defect=defect)
                    ),
                    scope=CalibrationScope(
                        methods=frozenset({method}),
                        estimand_kinds=frozenset({"ate_regimen"}),
                        outcome_families=frozenset({family}),
                        treatment_kinds=frozenset({"discrete"}),
                        in_sample_adaptive=False,
                        coarsened=family == "survival",
                        cross_fitting=frozenset({folds}),
                        inference=frozenset({"influence_curve"}),
                        known_mechanism=frozenset({False}),
                        arms=frozenset({2}),
                        replicates=frozenset({refits}),
                        nodes=frozenset({2}),
                        decisions=frozenset({2}),
                        horizons=frozenset({2}),
                        survival_models=frozenset(
                            {"iterated_mean" if family == "survival" else None}
                        ),
                        regimens=frozenset({regimens}),
                        procedures=frozenset({procedure}),
                        targets=frozenset({target}),
                        weighted=frozenset({False}),
                        targeting_schemes=frozenset({None}),
                        placebo_draws=(frozenset({"markov"}) if instrument == "placebo" else None),
                        n_min=1000,
                        covariates_per_row_max=0.003,
                        min_event_count_min=events,
                    ),
                    sentence=(
                        f"Calibrated against gross miscalibration on {law} at n = 1,000 with "
                        f"two treatment decisions: {method}, GLM nuisances, {fitting}. A rule "
                        "with true size 0.15 fails this check with probability above 0.99."
                    ),
                    studies=(
                        StudyCells(
                            _LONGITUDINAL_STUDY,
                            (
                                f"refuter_size/{cell}__{size}",
                                *(f"refuter_power/{cell}__{power}" for power in powers),
                            ),
                        ),
                    ),
                )
            )
    return tuple(rows)


#: The registered study that calibrated the point-treatment refutation rules (X82 SP).
_POINT_STUDY = "refuter-calibration-point"

_LOGISTIC = "LogisticRegression(C=inf,max_iter=2000)"
_BOOSTER = (
    "HistGradientBoostingClassifier(categorical_features='from_dtype',class_weight=None,"
    "early_stopping=False,interaction_cst=None,l2_regularization=0.0,learning_rate=0.1,"
    "loss='log_loss',max_bins=255,max_depth=2,max_features=1.0,max_iter=100,"
    "max_leaf_nodes=31,min_samples_leaf=20,monotonic_cst=None,n_iter_no_change=10,"
    "random_state=None,scoring='loss',tol=1e-07,validation_fraction=0.1,verbose=0,"
    "warm_start=False)"
)

#: The calibrated cells of the SP study: method, outcome family, learner fingerprints,
#: inference, whether the mechanism is declared known, the fit the sentence names, the
#: smallest arm event count of the outcome over the cell's trials, and the floor of the binary
#: negative-control readings. That floor is the larger of two minima, so the row lies inside
#: both of its cells: the valid control over the 200 size trials and the confounded control
#: over the 50 power trials. ``cells.csv`` records neither, so
#: ``tests/unit/test_refuter_calibration_point_registry.py`` recomputes both from the draws.
_POINT_CELLS: Final[
    dict[str, tuple[str, str, tuple[str, ...], str, bool, str, int | None, int | None]]
] = {
    "T1": (
        "TMLE",
        "gaussian",
        ("LinearRegression()", _LOGISTIC),
        "influence_curve",
        False,
        "TMLE, linear and logistic GLM nuisances",
        None,
        None,
    ),
    "T2": (
        "TMLE",
        "binomial",
        (_LOGISTIC,),
        "influence_curve",
        False,
        "TMLE, logistic GLM nuisances",
        54,
        74,
    ),
    "T3": (
        "TMLE",
        "binomial",
        (_BOOSTER,),
        "influence_curve",
        False,
        "TMLE, depth-2 HistGradientBoosting nuisances with early stopping off",
        51,
        None,
    ),
    "C1": (
        "CTMLE[greedy]",
        "binomial",
        (_LOGISTIC,),
        "working_mechanism_plugin",
        False,
        "greedy C-TMLE, logistic GLM nuisances",
        50,
        None,
    ),
    "D1": (
        "DRTMLE",
        "binomial",
        (_LOGISTIC,),
        "influence_curve",
        True,
        "DR-TMLE with a declared treatment mechanism, a logistic GLM outcome, pooled reduced "
        "regressions",
        54,
        78,
    ),
    "D2": (
        "DRTMLE",
        "binomial",
        (_LOGISTIC,),
        "influence_curve",
        False,
        "DR-TMLE, logistic GLM nuisances, pooled reduced regressions",
        51,
        None,
    ),
}

#: The setting texts each SP cell ran. ``T3`` has none of its own: its cells back ``T2``'s row.
#: The two ``DRTMLE`` cells ran pooled reduced regressions, so the default
#: ``reduced_crossfit="foldwise"`` is outside their rows.
_POINT_SETTINGS: Final[dict[str, frozenset[str | None]]] = {
    "T1": _settings(raw=True),
    "T2": _settings(raw=True),
    "C1": _settings(),
    "D1": _settings("guard Q and g, univariate reduction, pooled reduced regressions"),
    "D2": _settings("guard Q and g, univariate reduction, pooled reduced regressions"),
}

#: The readings of each SP cell that license a verdict. The study also registered ``subset``
#: on T1, T2 and D1; its rows were withdrawn because the rate measured on another law inside
#: the same scope was 0.14 (X130 plan 2.2), so a point subset test is a reading.
_POINT_CELL_READINGS: Final[dict[str, tuple[str, ...]]] = {
    "T1": ("placebo", "negative_control_outcome"),
    "T2": ("placebo", "negative_control_outcome"),
    # T3's placebo cells back T2's placebo row: without the learner axis the two rows would
    # cover the same fits (X129 PR 4), and T2's event floor is the higher one.
    "T3": (),
    "C1": ("placebo",),
    "D1": ("placebo", "negative_control_outcome"),
    "D2": ("placebo",),
}

#: What a point row says of a learner its cells did not run (X129 PR 4). A placebo's size
#: depends on the learner only through the remainder, which the shuffled treatment makes small.
_UNMEASURED_LEARNER_SIZE: Final[str] = (
    " Another learner is covered under the rate condition; its size with that learner was not "
    "measured."
)

#: A cell whose passing cells of one instrument also back another cell's row, and the clause
#: its row's sentence adds.
_POINT_SHARED: Final[dict[tuple[str, str], tuple[str, str]]] = {
    ("T2", "placebo"): (
        "T3",
        " The same check on a depth-2 HistGradientBoosting fit with early stopping off passed too.",
    ),
}

#: Per instrument: rule, size reading, power readings, refit count, plan section, defect.
_POINT_READINGS: Final[dict[str, tuple[str, str, tuple[str, ...], int, str, str]]] = {
    "placebo": (
        "t",
        "placebo",
        ("placebo_stale_rows",),
        20,
        "5.1.1",
        "a stale-row placebo that keeps a declared share of recorded treatments",
    ),
    "negative_control_outcome": (
        "z",
        "negative_control",
        ("negative_control_confounded",),
        1,
        "5.7",
        "a control that also reads an unmeasured cause of the treatment",
    ),
}


def _point_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the X82 SP study's passing size and power cells license."""
    rows: list[VerdictEvidence] = []
    for instrument, (rule, size, powers, refits, section, defect) in _POINT_READINGS.items():
        for cell, values in _POINT_CELLS.items():
            if instrument not in _POINT_CELL_READINGS[cell]:
                continue
            method, family, _learners, inference, known, fit, events, control_events = values
            # A negative-control reading is scoped by the control's own event count; the
            # control has the outcome's family.
            floor = control_events if instrument == "negative_control_outcome" else events
            shared = _POINT_SHARED.get((cell, instrument))
            shared_cells = () if shared is None else (shared[0],)
            shared_clause = "" if shared is None else shared[1]
            rows.append(
                VerdictEvidence(
                    instrument=instrument,
                    rule=rule,
                    rung="L2",
                    theory=(
                        f"X82 plan {section}, 8.3 and 8.5. "
                        + _GROSS_MISCALIBRATION.format(defect=defect)
                    ),
                    scope=CalibrationScope(
                        methods=frozenset({method}),
                        estimand_kinds=frozenset({"ate"}),
                        outcome_families=frozenset({family}),
                        treatment_kinds=frozenset({"discrete"}),
                        in_sample_adaptive=False,
                        coarsened=False,
                        cross_fitting=frozenset({"folds=5"}),
                        inference=frozenset({inference}),
                        known_mechanism=frozenset({known}),
                        arms=frozenset({2}),
                        replicates=frozenset({refits}),
                        nodes=frozenset({None}),
                        procedures=_POINT_SETTINGS[cell],
                        targets=frozenset({None}),
                        weighted=frozenset({False}),
                        targeting_schemes=frozenset({"pooled"}),
                        placebo_draws=(frozenset({"permute"}) if instrument == "placebo" else None),
                        n_min=2000,
                        covariates_per_row_max=0.01,
                        min_event_count_min=floor,
                    ),
                    sentence=(
                        f"Calibrated against gross miscalibration on the study's point law "
                        f"with a {family} outcome at n = 2,000 with 20 covariates: "
                        f"unweighted {fit}, "
                        "five-fold cross-fitting. A rule with true size 0.15 fails this check "
                        "with probability above 0.99." + shared_clause + _UNMEASURED_LEARNER_SIZE
                    ),
                    studies=(
                        StudyCells(
                            _POINT_STUDY,
                            (
                                *(
                                    name
                                    for source in (cell, *shared_cells)
                                    for name in (
                                        f"refuter_size/{source}__{size}",
                                        *(f"refuter_power/{source}__{power}" for power in powers),
                                    )
                                ),
                            ),
                        ),
                    ),
                )
            )
    return tuple(rows)


#: The registered study that calibrated the band-rank placebo (X82 SJ).
_BAND_STUDY = "refuter-calibration-band"

#: Its declared thresholds, as the registry ``theory`` line states them (X82-J-plan.md rev 2,
#: section 5, and the design review that set the size cutoff to 20).
_BAND_MISCALIBRATION = (
    "Checked against gross miscalibration only: 200 trials, pass at no more than 20 "
    "rejections. True size 0.05 passes with probability 0.999, 0.07 with 0.958, 0.10 with "
    "0.559, and 0.15 with 0.025. Power: 50 trials of the same configuration under a "
    "stale-row placebo that keeps a declared share of recorded doses, pass at no fewer than "
    "38 detections."
)

#: The calibrated cells of the SJ study: method, estimand kind, outcome family, learner
#: fingerprints, node count, placebo draw, covariates per row, the smallest event count of the
#: size cell, and the fit the sentence names. The estimand kind is the recorded parameter name,
#: as for the SG policy rows, so the PJ1 row covers a policy named ``up``. The name is the user's
#: text; :data:`_BAND_DESIGNS` holds what the policy does.
_BAND_CELLS: Final[
    dict[str, tuple[str, str, str, tuple[str, ...], int | None, str, float, int | None, str]]
] = {
    "PJ1": (
        "TMLE",
        "ate_policy[up vs natural course]",
        "gaussian",
        ("LinearRegression()", "QuadraticLogistic()"),
        None,
        "band_permute",
        0.001,
        None,
        "unweighted TMLE of a +0.5 dose shift, held at the upper end of its band, against the "
        "natural course on the study's law P, "
        "an OLS outcome and a classifier density ratio from a quadratic logistic regression",
    ),
    "LJ1": (
        "LTMLE",
        "ate_regimen",
        "binomial",
        ("GLM()", "GLM()", "QuadraticLogistic(law='panel')"),
        3,
        "band_markov",
        0.002,
        688,
        "unweighted LTMLE of a +0.25 dose shift, held at the upper end of its band, at each of "
        "three nodes on the study's pricing-shaped law L, "
        "logistic GLM nuisances and a classifier density ratio from a quadratic logistic "
        "regression",
    ),
}


#: What each SJ cell declared, and the axes that only a longitudinal fit records.
_BAND_DESIGNS: Final[dict[str, dict[str, Any]]] = {
    "PJ1": {
        "targets": frozenset({"band-capped shift +0.5 and natural course"}),
        "targeting_schemes": frozenset({"pooled"}),
    },
    "LJ1": {
        "targets": frozenset({"band-capped shift +0.25 at every node and natural course"}),
        "targeting_schemes": frozenset({None}),
        "decisions": frozenset({3}),
        "horizons": frozenset({3}),
        "survival_models": frozenset({None}),
        "regimens": frozenset({"policy and policy"}),
    },
}


def _band_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the X82 SJ study's passing size and power cells license."""
    rows: list[VerdictEvidence] = []
    for cell, values in _BAND_CELLS.items():
        method, kind, family, _learners, nodes, draw, covariates, events, fit = values
        rows.append(
            VerdictEvidence(
                instrument="placebo",
                rule="t",
                rung="L2",
                theory="X82-J-plan.md rev 2, section 5. " + _BAND_MISCALIBRATION,
                scope=CalibrationScope(
                    methods=frozenset({method}),
                    estimand_kinds=frozenset({kind}),
                    outcome_families=frozenset({family}),
                    treatment_kinds=frozenset({"continuous"}),
                    in_sample_adaptive=False,
                    coarsened=False,
                    cross_fitting=frozenset({"folds=5"}),
                    inference=frozenset({"influence_curve"}),
                    known_mechanism=frozenset({False}),
                    arms=frozenset({1}),
                    replicates=frozenset({20}),
                    nodes=frozenset({nodes}),
                    procedures=frozenset({None}),
                    weighted=frozenset({False}),
                    ratio_routes=frozenset({"classifier"}),
                    placebo_draws=frozenset({draw}),
                    n_min=2000,
                    covariates_per_row_max=covariates,
                    min_event_count_min=events,
                    **_BAND_DESIGNS[cell],
                ),
                sentence=(
                    f"Calibrated against gross miscalibration at n = 2,000 with a band-rank "
                    f"placebo: {fit}, five-fold cross-fitting. Another classifier is covered "
                    "under the product-rate condition, which no cell measured. A rule with true "
                    "size 0.15 fails this check with probability above 0.97."
                ),
                studies=(
                    StudyCells(
                        _BAND_STUDY,
                        (
                            f"refuter_size/{cell}__placebo",
                            f"refuter_power/{cell}__placebo_stale_rows",
                        ),
                    ),
                ),
            )
        )
    return tuple(rows)


#: The registered study that calibrated the continuous-time survival refutation rules (X101).
_CONTINUOUS_SURVIVAL_STUDY = "refuter-calibration-continuous-survival"

#: Its declared thresholds (X101 plan rev 2, section 5, amended for the Fix-21 rerun to 1,000
#: trials: the largest count under the 99% Clopper-Pearson ceiling of the X82 rule's 17 of 200).
_CONTINUOUS_SURVIVAL_MISCALIBRATION = (
    "Checked against gross miscalibration only: 1,000 trials, pass at no more than 122 "
    "rejections. True size 0.05 or 0.08 passes with probability 1.000, 0.10 with 0.990, "
    "0.12 with 0.601, and 0.15 with 0.006, a looser tolerance than the X82 rule's 17 of 200. "
    "Power: 50 trials under {defect}, pass at no fewer than 38 detections."
)

#: The four calibrated estimands: the risk difference of each cause at the median and upper
#: quartile of the observed event times.
_CONTINUOUS_SURVIVAL_ESTIMANDS: Final[tuple[str, ...]] = (
    "c1_t1.12",
    "c1_t2.32",
    "c2_t1.12",
    "c2_t2.32",
)

#: The default hazard and censoring libraries and treatment learner of
#: ``ContinuousSurvivalTMLE``, each named whole by :func:`continuous_survival_learners`, so a
#: fit with a subset of a default library is outside the scope.
_CONTINUOUS_SURVIVAL_LEARNERS: Final[tuple[str, ...]] = (
    "hazard=[CoxHazard('treatment'), CoxHazard('main'), CoxHazard('interaction')]",
    "censoring=[CoxHazard('treatment'), CoxHazard('main'), CoxHazard('interaction')]",
    "treatment=default",
)

#: Each instrument: rule, size reading, power readings, the defect, and the measured size
#: over the four estimands' size cells.
_CONTINUOUS_SURVIVAL_READINGS: Final[dict[str, tuple[str, str, tuple[str, ...], str, str]]] = {
    "placebo": (
        "t",
        "placebo",
        ("placebo_stale_rows",),
        "a stale-row placebo that keeps 35% of recorded treatments",
        "The study measured its false-alarm rate at 0.045 to 0.055.",
    ),
    "subset": (
        "rho",
        "subset",
        ("subset_half_se", "subset_double_se"),
        "a reported standard error halved and doubled",
        "The study measured its false-alarm rate at 0.076 to 0.093, above the nominal 0.05, "
        "so about one fit in twelve fails this check with nothing wrong.",
    ),
}


def _continuous_survival_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the X101 study's passing size and power cells license."""
    rows: list[VerdictEvidence] = []
    for instrument, (rule, size, powers, defect, measured) in _CONTINUOUS_SURVIVAL_READINGS.items():
        rows.append(
            VerdictEvidence(
                instrument=instrument,
                rule=rule,
                rung="L2",
                theory=(
                    "X101 plan rev 2, section 5. "
                    + _CONTINUOUS_SURVIVAL_MISCALIBRATION.format(defect=defect)
                ),
                scope=CalibrationScope(
                    methods=frozenset({"ContinuousSurvivalTMLE"}),
                    estimand_kinds=frozenset({"continuous:ate_regimen"}),
                    outcome_families=frozenset({"competing_risks"}),
                    treatment_kinds=frozenset({"discrete"}),
                    in_sample_adaptive=False,
                    coarsened=False,
                    cross_fitting=frozenset({"folds=10"}),
                    inference=frozenset({"influence_curve"}),
                    known_mechanism=frozenset({False}),
                    arms=frozenset({2}),
                    replicates=frozenset({20}),
                    nodes=frozenset({None}),
                    placebo_draws=(frozenset({"permute"}) if instrument == "placebo" else None),
                    n_min=1000,
                    covariates_per_row_max=0.004,
                    min_event_count_min=17,
                    causes=frozenset({2}),
                    event_share_range=(0.4336, 0.7946),
                    variances=frozenset({"switched"}),
                    procedures=frozenset({"3 target times"}),
                    targets=frozenset({None}),
                    weighted=frozenset({False}),
                ),
                sentence=(
                    "Calibrated against gross miscalibration on the registered two-cause "
                    "continuous-time survival law at n = 1,000: the default "
                    "ContinuousSurvivalTMLE with its switched variance, ten-fold "
                    "cross-fitting, three target times, risk differences at times holding 43% to "
                    f"79% of the observed events. {measured}"
                ),
                studies=(
                    StudyCells(
                        _CONTINUOUS_SURVIVAL_STUDY,
                        (
                            *(f"refuter_size/{e}__{size}" for e in _CONTINUOUS_SURVIVAL_ESTIMANDS),
                            *(
                                f"refuter_power/{e}__{power}"
                                for e in _CONTINUOUS_SURVIVAL_ESTIMANDS
                                for power in powers
                            ),
                        ),
                    ),
                ),
            )
        )
    return tuple(rows)


#: The registered study of the censored PIT of a continuous-time survival fit's curves (X131).
_CENSORED_PIT_STUDY = "survival-calibration-continuous"

#: Its declared gates (X131 plan rev 8, section 5), shared by both rules.
_CENSORED_PIT_THEORY = (
    "X131 plan rev 8, sections 2 and 5. The interval form of the PIT is exact for any law; the "
    "Wald reference is asymptotic, so its size is measured, not proved. Size: 3,000 fits per "
    "law, the 95% Wilson upper limit of the rejection rate at most 0.075, on fitted curves "
    "and, as study-level gates, on the true curves. Power: 1,000 fits per law, the Wilson "
    "lower limit at least 0.75. A mutation control that drops the censored rows' spreading "
    "rejects on all 500 fits of each run. Python property evidence only: no maintained "
    "package computes a censored PIT Wald test, so the study has no comparator."
)

#: The registered study of the global tests under models with many columns (X344).
_COLUMNS_STUDY = "calibration-columns"

#: Its declared gates, for the two rows of each global test. They differ in the caps that moved and
#: in the largest n of a size cell.
_COLUMNS_THEORY = (
    "The error of a correct model with d columns moves the statistic by a noncentrality of order d "
    "squared over n, so the caps are those of cells that fitted that many columns on every fold, "
    "under the same size and power gates."
)
_COLUMNS_THEORY_PIT = (
    f"The caps on covariates and columns: X344 plan rev 5, section 5. {_COLUMNS_THEORY} Sizes "
    "above n = 8,000 rest on that scaling."
)
_COLUMNS_THEORY_PATH = (
    f"The cap on columns: X344 plan rev 5, section 5. {_COLUMNS_THEORY} The size of wide models "
    "was gated at n = 2,000, and above it rests on that scaling."
)


def _columns_cells(clock: str, cells: tuple[str, ...]) -> StudyCells:
    """The readings of one clock in the named cells of :data:`_COLUMNS_STUDY`."""
    return StudyCells(
        _COLUMNS_STUDY, tuple(f"calibration_columns/{cell}__{clock}" for cell in cells)
    )


#: Each rule of the censored PIT: the cells of :data:`_COLUMNS_STUDY` behind its caps, with those
#: of the default library last, and what they measured.
#: ``tests/unit/test_calibration_columns_registry.py`` recomputes both.
_CENSORED_PIT_WIDE: Final[dict[str, tuple[tuple[str, ...], str]]] = {
    "survival": (
        ("S1", "S2", "S3", "S4", "S5", "P1", "P2", "D1", "D2", "D3"),
        "A second study fitted 8 to 16 covariates and models of up to 16 columns at n = 2,000, "
        "and 32 at n = 8,000. It measured a false-alarm rate of 0.013 to 0.036 on the fitted "
        "curves. It detected the change of sign in 93% to 94% of fits whose models all hold the "
        "products of the covariates with the treatment, and in 94% to 95% of fits with the "
        "default library.",
    ),
    "censoring": (
        ("S1", "S2", "S3", "S4", "S5", "P3", "P4", "D1", "D2", "D3"),
        "A second study fitted 8 to 16 covariates and models of up to 16 columns at n = 2,000, "
        "and 32 at n = 8,000. It measured a false-alarm rate of 0.011 to 0.031 on the fitted "
        "curves. With 8 covariates the test detects less: at the change of sign of the first "
        "study, fits with the default library failed it in only 61% to 63% of samples. At a "
        "larger change it detected the error in 90% to 91% of fits whose models all hold the "
        "products of the covariates with the treatment, and in 89% to 90% of fits with the "
        "default library.",
    ),
}

#: Each rule: its passing size and power cells, the observed-share range of the size cells'
#: fits (each run's occurrences at or before the grid's end over ``n``, rounded outward to
#: :data:`EVENT_SHARE_STEP`), and the sentence. The cells and ranges are those of the
#: committed run (``tests/canonical/survival_calibration_continuous``);
#: ``tests/unit/test_survival_calibration_continuous_registry.py`` recomputes them.
_CENSORED_PIT_READINGS: Final[dict[str, tuple[tuple[str, ...], tuple[float, float], str]]] = {
    "survival": (
        ("F1", "F2", "F3", "D1", "D4"),
        (0.1725, 0.5705),
        "Calibrated at n = 2,000 on registered Weibull-type laws with one cause and two: ten-fold "
        "cross-fitted ContinuousSurvivalTMLE with main-terms Cox hazard and censoring models, 10 "
        "bins, events of any cause at or before the grid's end in 17% to 57% of the rows. The "
        "study measured a false-alarm rate of 0.009 to 0.016 on the fitted curves and 0.048 to "
        "0.063 on the true curves, and detected a covariate effect that changes sign over time in "
        "93% to 94% of fits. It rejected an event model that omits an interaction between "
        "covariates in only 2% to 5% of fits: this global test rarely sees that error.",
    ),
    "censoring": (
        ("F1", "F2", "F3", "D3", "D6"),
        (0.236, 0.6375),
        "Calibrated at n = 2,000 on registered Weibull-type laws with one cause and two: "
        "ten-fold cross-fitted ContinuousSurvivalTMLE with main-terms Cox hazard and censoring "
        "models, 10 bins, censorings at or before the grid's end in 24% to 64% of the rows. The "
        "study measured a false-alarm rate of 0.012 to 0.015 on the fitted curves and 0.056 to "
        "0.064 on the true curves, and detected a censoring covariate effect that changes sign "
        "over time in 88% of fits. An omitted interaction between covariates can leave "
        "the curve close to the law given fewer covariates, which this global test passes.",
    ),
}


def _crowding_of_a_test(
    covariates: int, columns: int, rows: int, measured: str, *, trees: bool = False
) -> str:
    """The clause of a global calibration test whose false alarms grow with its models' columns.

    Parameters
    ----------
    covariates, columns, rows : int
        The covariates, the columns beside the treatment and the rows that the caps are read from.
    measured : str
        What the test did to correct models with more columns.
    trees : bool, default False
        Whether the fit takes a learner with no count of columns, such as a tree. The covariate caps
        alone answer for it.
    """
    uncounted = (
        "A model that has no count of columns, such as a tree, nearest neighbors, a neural "
        "network or the default library, answers to the limit on covariates alone. A model whose "
        "columns cleverly cannot read is not covered."
        if trees
        else "One whose columns cannot be counted is not either."
    )
    return (
        f"It covers at most {covariates} covariates and models of at most {columns} columns "
        f"beside the treatment at n = {rows:,}, and more only as the square root of n: with many "
        f"columns for the rows this test rejects a correct model more often. {measured} A model "
        "with more columns than its rows allow, such as one with many product terms, is not "
        f"covered. {uncounted}"
    )


#: What each global test did to correct models with 45 columns. The two Cox sentences are the
#: controls K1 and K2 of :data:`_COLUMNS_STUDY`; the panel sentence comes from pilot fits.
_WIDE_CENSORED_PIT = (
    "At n = 2,000, correct Cox models with 45 columns failed it in 14% (survival) and 19% "
    "(censoring) of fits."
)
_WIDE_PATH_CT = (
    "At n = 2,000, correct Cox models with 45 columns failed it in 27% (survival) and 35% "
    "(censoring) of fits."
)
_WIDE_PATH_LD = (
    "In simulations at n = 2,000, correct logistic models with 45 columns failed it in 97% "
    "(survival) and more than 99% (censoring) of fits, and with 16 columns in 3% and 6%."
)


def _censored_pit_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the X131 and X344 studies' passing size and power cells license.

    Each rule covers ten-fold cross-fitted fits at ``n >= 2000`` with the studies' covariates and
    columns per row and observed share. An in-sample fit is outside the scope, and its reading
    withholds the test before the registry is asked (:mod:`cleverly.survival.diagnostics`).
    """
    rows: list[VerdictEvidence] = []
    for curve, (cells, shares, sentence) in _CENSORED_PIT_READINGS.items():
        wide_cells, wide = _CENSORED_PIT_WIDE[curve]
        rows.append(
            VerdictEvidence(
                instrument=CENSORED_PIT_INSTRUMENT,
                rule=curve,
                rung="L2",
                theory=f"{_CENSORED_PIT_THEORY} {_COLUMNS_THEORY_PIT}",
                scope=CalibrationScope(
                    methods=frozenset({"ContinuousSurvivalTMLE"}),
                    estimand_kinds=frozenset({CENSORED_PIT_KIND}),
                    outcome_families=frozenset({"survival", "competing_risks"}),
                    treatment_kinds=frozenset({"discrete"}),
                    in_sample_adaptive=False,
                    coarsened=False,
                    cross_fitting=frozenset({"folds=10"}),
                    inference=frozenset({CENSORED_PIT_INSTRUMENT}),
                    known_mechanism=frozenset({False}),
                    arms=frozenset({2}),
                    replicates=frozenset({None}),
                    nodes=frozenset({None}),
                    n_min=2000,
                    # The power cells P1 to P4 fitted eight covariates at n = 2,000, and sixteen
                    # columns on every fold: each covariate and its product with the treatment.
                    covariates_per_row_max=8 / 2000,
                    covariates_squared_per_row_max=8**2 / 2000,
                    columns_squared_per_row_max=16**2 / 2000,
                    causes=frozenset({1, 2}),
                    observed_share_range=shares,
                    variances=frozenset({None}),
                    targets=frozenset({None}),
                    weighted=frozenset({False}),
                ),
                sentence=(
                    f"{sentence} {wide} {_crowding_of_a_test(8, 16, 2000, _WIDE_CENSORED_PIT)}"
                ),
                studies=(
                    StudyCells(_CENSORED_PIT_STUDY, tuple(f"{cell}/{curve}" for cell in cells)),
                    _columns_cells(curve, wide_cells),
                ),
            )
        )
    return tuple(rows)


#: The registered study of the local calibration test of the same curves (X131 Part B).
_CENSORED_PIT_LOCAL_STUDY = "survival-calibration-local"

#: Its declared gates (X131 plan-B rev 4, sections 2 and 5), shared by both rules.
_CENSORED_PIT_LOCAL_THEORY = (
    "X131 plan-B rev 4, sections 2 and 5. Under a calibrated curve, and censoring independent "
    "of the event times given the arm and baseline covariates, each row's bin masses have mean "
    "1/B given its arm and baseline covariates; the held-out studentized mean of the "
    "split regression is asymptotically normal under that null (Kim and Ramdas 2024, Lemma "
    "2.1), so its size is measured, not proved. Size: 3,000 fits per law, the 95% Wilson upper "
    "limit of the rejection rate at most 0.075, on fitted curves and, as study-level gates, on "
    "the true curves. Power: 1,000 fits per law, the Wilson lower limit at least 0.75. A "
    "mutation that fits the regression on the rows it tests rejects on all 500 draws of each "
    "run, and a control that permutes the covariates' rows rejects D1's fits in 0.035, under "
    "its 0.20 ceiling. Python property evidence only: no maintained package computes a "
    "censored local calibration test, so the study has no comparator."
)

#: Each rule: its passing size and power cells, the observed-share range of the size cells'
#: fits (rounded outward to :data:`EVENT_SHARE_STEP`), and the sentence. The cells and ranges
#: are those of the committed run (``tests/canonical/survival_calibration_local``);
#: ``tests/unit/test_survival_calibration_local_registry.py`` recomputes them.
_CENSORED_PIT_LOCAL_READINGS: Final[dict[str, tuple[tuple[str, ...], tuple[float, float], str]]] = {
    "survival": (
        ("F1", "F2", "F3", "D1", "D2"),
        (0.1735, 0.5685),
        "Measured at n = 2,000 on registered Weibull-type laws with one cause and two: ten-fold "
        "cross-fitted ContinuousSurvivalTMLE with main-terms Cox hazard and censoring models, "
        "the default regressor, events of any cause at or before the grid's end in 17% to 57% "
        "of the rows. The study measured a false-alarm rate of 0.024 to 0.032 on the fitted "
        "curves (0.032 at n = 8,000) and 0.046 to 0.051 on the true curves, and detected an "
        "interaction between covariates of size 0.55 (0.7 with a competing cause) that the event "
        "model omits in 87% to 99% of fits, where "
        "the global censored PIT rejected 2% of them.",
    ),
    "censoring": (
        ("F1", "F2", "F3", "D3", "D4"),
        (0.2355, 0.636),
        "Measured at n = 2,000 on registered Weibull-type laws with one cause and two: "
        "ten-fold cross-fitted ContinuousSurvivalTMLE with main-terms Cox hazard and censoring "
        "models, the default regressor, censorings at or before the grid's end in 24% to 64% of "
        "the rows. The study measured a false-alarm rate of 0.026 to 0.030 on the fitted curves "
        "(0.030 at n = 8,000) and 0.037 to 0.042 on the true curves, and detected an interaction "
        "between covariates of size 0.55 that the censoring model omits in 94% to 98% of fits, "
        "where the global censored PIT rejected 2% to 3% of them.",
    ),
}


def _censored_pit_local_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the X131 Part B study's passing size and power cells license.

    The scope is Part A's (:func:`_censored_pit_rows`) with the local instrument's kind and
    inference tag. The default regressor is the only one licensed, and the reading checks that
    before the registry is asked (:mod:`cleverly.survival.diagnostics`).
    """
    rows: list[VerdictEvidence] = []
    for curve, (cells, shares, sentence) in _CENSORED_PIT_LOCAL_READINGS.items():
        rows.append(
            VerdictEvidence(
                instrument=CENSORED_PIT_LOCAL_INSTRUMENT,
                rule=curve,
                rung="L2",
                theory=_CENSORED_PIT_LOCAL_THEORY,
                scope=CalibrationScope(
                    methods=frozenset({"ContinuousSurvivalTMLE"}),
                    estimand_kinds=frozenset({CENSORED_PIT_LOCAL_KIND}),
                    outcome_families=frozenset({"survival", "competing_risks"}),
                    treatment_kinds=frozenset({"discrete"}),
                    in_sample_adaptive=False,
                    coarsened=False,
                    cross_fitting=frozenset({"folds=10"}),
                    inference=frozenset({CENSORED_PIT_LOCAL_INSTRUMENT}),
                    known_mechanism=frozenset({False}),
                    arms=frozenset({2}),
                    replicates=frozenset({None}),
                    nodes=frozenset({None}),
                    n_min=2000,
                    covariates_per_row_max=0.0015,
                    causes=frozenset({1, 2}),
                    observed_share_range=shares,
                    variances=frozenset({None}),
                    targets=frozenset({None}),
                    weighted=frozenset({False}),
                ),
                sentence=sentence,
                studies=(
                    StudyCells(
                        _CENSORED_PIT_LOCAL_STUDY, tuple(f"{cell}/{curve}" for cell in cells)
                    ),
                ),
            )
        )
    return tuple(rows)


#: The registered study of the path readings of the longitudinal families (X131 Part C).
_PATH_STUDY = "longitudinal-calibration"

#: Its declared gates (X131 plan-C rev 4, sections 2 and 6), shared by every rule.
_PATH_THEORY = (
    "X131 plan-C rev 4, sections 2 and 6. Each clock's path censored PIT interval is exact for "
    "any law, and the per-step residuals have mean zero given the observed history under a "
    "calibrated hazard; the unit-sum Wald reference and the held-out studentized mean of the "
    "split regression (Kim and Ramdas 2024, Lemma 2.1) are asymptotic, so their size is "
    "measured, not proved. Size: 3,000 fits per law, the 95% Wilson upper limit of the "
    "rejection rate at most 0.075, on fitted hazards and, as study-level gates, on the true "
    "hazards (6,000 draws each). Power: 1,000 fits per law, the Wilson lower limit at least "
    "0.75. Mutations (a regime's hazards read as the observed ones, visit gaps not reset, the "
    "split regression tested on its own half) reject on at least 99.9% of 3,000 draws, and "
    "controls that restrict the regression to baseline history or permute its rows reject at "
    "most 0.046, under their 0.20 ceiling. Python property evidence only: no maintained package "
    "computes these readings, so the study has no comparator."
)

_PATH_LD = (
    "Measured at n = 2,000 on registered law LD (six nodes, a binary treatment decided at "
    "baseline and held, a covariate measured at every node that drives the event and the "
    "censoring): ten-fold cross-fitted LTMLE with a hazard model and main-terms logistic "
    "hazards and retention, "
)
_PATH_CT = (
    "Measured on the registered continuous-time law with two causes and its visits stopped "
    "after three: ten-fold cross-fitted ContinuousLongitudinalTMLE with main-terms Cox "
    "intensities, "
)

#: Each row: its instrument, its rule, its method, its size and power cells, the range of the
#: size cells' observed shares (each fit's share of the clock's paths that fire, rounded outward
#: to :data:`EVENT_SHARE_STEP`), its smallest ``n`` and its sentence. The cells and ranges are
#: those of the committed run (``tests/canonical/longitudinal_calibration``);
#: ``tests/unit/test_longitudinal_calibration_registry.py`` recomputes them.
_PATH_READINGS: Final[
    tuple[tuple[str, str, str, tuple[str, ...], tuple[float, float], int, str], ...]
] = (
    (
        PATH_PIT_INSTRUMENT,
        "survival",
        "LTMLE",
        ("LF1", "LF4h"),
        (0.4075, 0.48),
        2000,
        _PATH_LD + "10 bins, events in 41% to 48% of the units. The study measured a "
        "false-alarm rate of 0.018 on the fitted hazards (0.004 at n = 8,000) and 0.054 on the "
        "true hazards, and detected a quadratic term in the event hazard that the fit leaves "
        "linear in 98.4% of fits. Power was measured on this law only.",
    ),
    (
        PATH_STEP_INSTRUMENT,
        "survival",
        "LTMLE",
        ("LF1", "LF2"),
        (0.4075, 0.48),
        2000,
        _PATH_LD + "the default regressor, events in 41% to 48% of the units. The study "
        "measured a false-alarm rate of 0.001 on the fitted hazards (0 at n = 8,000) and 0.048 "
        "on the true hazards, and detected a covariate measured after baseline that the event "
        "hazard omits in 96.5% of fits; given only the baseline history, or with its rows "
        "permuted, the regression rejected those fits in at most 4.4%. Power was measured on "
        "this law only.",
    ),
    (
        PATH_PIT_INSTRUMENT,
        "censoring",
        "LTMLE",
        ("LF1", "LF4c"),
        (0.2505, 0.3245),
        2000,
        _PATH_LD + "10 bins, censorings in 25% to 32% of the units. The study measured a "
        "false-alarm rate of 0.015 on the fitted retention (0.006 at n = 8,000) and 0.056 on "
        "the true retention, and detected a quadratic term in the retention that the fit "
        "leaves linear in 87.5% of fits. Power was measured on this law only.",
    ),
    (
        PATH_STEP_INSTRUMENT,
        "censoring",
        "LTMLE",
        ("LF1", "LF3"),
        (0.2505, 0.3245),
        2000,
        _PATH_LD + "the default regressor, censorings in 25% to 32% of the units. The study "
        "measured a false-alarm rate of 0.003 on the fitted retention (0.006 at n = 8,000) and "
        "0.044 on the true retention, and detected a covariate measured after baseline that "
        "the retention omits in 99.2% of fits; given only the baseline history, or with its "
        "rows permuted, the regression rejected those fits in at most 3.3%. Power was measured "
        "on this law only.",
    ),
    (
        PATH_PIT_INSTRUMENT,
        "survival",
        "ContinuousLongitudinalTMLE",
        ("CF1", "CF5d"),
        (0.3095, 0.381),
        4000,
        _PATH_CT + "10 bins, deaths in 31% to 38% of the units. The study measured a "
        "false-alarm rate of 0.006 on the fitted intensities at n = 2,000 (0.006 at n = 8,000) "
        "and 0.054 to 0.057 on the true intensities, and detected a coefficient of the "
        "time-varying covariate in the death intensities that changes by 0.7 at day 10, "
        "which a proportional fit averages, in 94.8% of fits at n = 4,000, the smallest n the "
        "verdict covers.",
    ),
    (
        PATH_STEP_INSTRUMENT,
        "survival",
        "ContinuousLongitudinalTMLE",
        ("CF1", "CF2"),
        (0.3095, 0.381),
        2000,
        _PATH_CT + "the default regressor, deaths in 31% to 38% of the units. The study "
        "measured a false-alarm rate of 0.014 on the fitted intensities at n = 2,000 (0.018 at "
        "n = 8,000) and 0.048 to 0.053 on the true intensities, and detected a time-varying "
        "covariate that the death intensities omit in 88.8% of fits; given only the baseline "
        "history, or with its rows permuted, the regression rejected those fits in at most "
        "4.4%.",
    ),
    (
        PATH_PIT_INSTRUMENT,
        "censoring",
        "ContinuousLongitudinalTMLE",
        ("CF1", "CF5c"),
        (0.095, 0.1535),
        8000,
        _PATH_CT + "10 bins, censorings in 10% to 15% of the units at n = 2,000. The study "
        "measured a false-alarm rate of 0.001 on the fitted intensities at n = 2,000 (0 of 500 "
        "at n = 8,000) and 0.050 to 0.052 on the true intensities, and detected a coefficient "
        "of the time-varying covariate in the censoring intensity that changes by 1.5 at day "
        "10, which a proportional fit averages, in 96.7% of fits at n = 8,000, the smallest n "
        "the verdict covers.",
    ),
    (
        PATH_STEP_INSTRUMENT,
        "censoring",
        "ContinuousLongitudinalTMLE",
        ("CF1", "CF3"),
        (0.095, 0.1535),
        2000,
        _PATH_CT + "the default regressor, censorings in 10% to 15% of the units. The study "
        "measured a false-alarm rate of 0.013 on the fitted intensities at n = 2,000 (0.020 at "
        "n = 8,000) and 0.048 to 0.051 on the true intensities, and detected a time-varying "
        "covariate that the censoring intensity omits in 84.9% of fits; given only the "
        "baseline history, or with its rows permuted, the regression rejected those fits in at "
        "most 3.9%.",
    ),
    (
        PATH_STEP_INSTRUMENT,
        "visit",
        "ContinuousLongitudinalTMLE",
        ("CF1", "CF4"),
        (0.5027, 0.5552),
        2000,
        _PATH_CT + "the default regressor, a visit ending 50% to 56% of the gaps between "
        "visits. The study measured a false-alarm rate of 0.013 on the fitted intensities at "
        "n = 2,000 (0.024 at n = 8,000) and 0.048 to 0.050 on the true intensities, and "
        "detected a time-varying covariate that the visit intensity omits in 89.1% of fits; "
        "given only the baseline history, or with its rows permuted, the regression rejected "
        "those fits in at most 4.6%.",
    ),
)


#: Each global rule in continuous time: its cells of :data:`_COLUMNS_STUDY`, with that of the
#: default library last, and what they measured.
#: ``tests/unit/test_calibration_columns_registry.py`` recomputes both.
_PATH_WIDE: Final[dict[str, tuple[tuple[str, ...], str]]] = {
    "survival": (
        ("T1", "T2", "T4"),
        "With models of up to 14 columns a second study measured a false-alarm rate of 0.006 to "
        "0.011 at n = 2,000, and detected the same change in 95.7% of fits at n = 4,000 whose "
        "models all hold the products with the treatment. Power with the default library was not "
        "measured.",
    ),
    "censoring": (
        ("T1", "T3", "T4"),
        "With models of up to 14 columns a second study measured a false-alarm rate of 0.002 to "
        "0.005 at n = 2,000, and detected the same change in 94.9% of fits at n = 8,000 whose "
        "models all hold the products with the treatment. Power with the default library was not "
        "measured.",
    ),
}

#: The node axis of each family's rows: none in continuous time, law LD's six nodes otherwise.
_PATH_NODES_CT: Final[frozenset[int | None]] = frozenset({None})
_PATH_NODES_LD: Final[frozenset[int | None]] = frozenset({6})


def _path_calibration_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the X131 Part C study's passing size and power cells license.

    Each row covers ten-fold cross-fitted fits of one method on its law's axes: the
    longitudinal rows six-node survival panels of ``LTMLE`` with a hazard model and a treatment
    decided at baseline, the continuous-time rows fits with two causes. A composition no power
    cell ran (competing risks, ``SurvivalCTMLE``, an end-of-study outcome, clusters, weights,
    declared censoring) reads descriptive; the reading checks the treatment's decision nodes
    before the registry is asked (:mod:`cleverly.survival.diagnostics`).
    """
    rows: list[VerdictEvidence] = []
    for instrument, rule, method, cells, shares, n_min, sentence in _PATH_READINGS:
        reading = "step" if instrument == PATH_STEP_INSTRUMENT else "global"
        continuous = method == "ContinuousLongitudinalTMLE"
        wide_cells, wide = _PATH_WIDE[rule] if continuous and reading == "global" else ((), "")
        rows.append(
            VerdictEvidence(
                instrument=instrument,
                rule=rule,
                rung="L2",
                theory=f"{_PATH_THEORY} {_COLUMNS_THEORY_PATH}" if wide else _PATH_THEORY,
                scope=CalibrationScope(
                    methods=frozenset({method}),
                    estimand_kinds=frozenset(
                        {PATH_STEP_KIND if reading == "step" else PATH_PIT_KIND}
                    ),
                    outcome_families=frozenset({"competing_risks"} if continuous else {"survival"}),
                    treatment_kinds=frozenset({"discrete"}),
                    in_sample_adaptive=False,
                    coarsened=True,
                    cross_fitting=frozenset({"folds=10"}),
                    inference=frozenset({instrument}),
                    known_mechanism=frozenset({False}),
                    arms=frozenset({2}),
                    replicates=frozenset({None}),
                    nodes=_PATH_NODES_CT if continuous else _PATH_NODES_LD,
                    # The readings have no estimand and read the hazards before targeting.
                    decisions=None if continuous else frozenset({1}),
                    horizons=None if continuous else frozenset({None}),
                    survival_models=None if continuous else frozenset({"hazard"}),
                    regimens=None if continuous else frozenset({None}),
                    procedures=None if continuous else frozenset({"hazards by node"}),
                    targeting_schemes=None if continuous else frozenset({None}),
                    n_min=n_min,
                    # The law's columns (W1, W2 and L; W, L1 and L2 to L6) over the
                    # smallest n of a passing cell of each kind.
                    covariates_per_row_max=(3 if continuous else 7) / n_min,
                    # Only the global test drifts toward rejection as the covariates grow.
                    covariates_squared_per_row_max=(
                        None if reading == "step" else (3 if continuous else 7) ** 2 / n_min
                    ),
                    # Law LD: main terms of its seven columns. Continuous time: the three
                    # covariates and the four columns that a model reads of the visits, each
                    # with its product with the treatment, as T1 to T3 fitted on every fold.
                    columns_squared_per_row_max=(
                        None if reading == "step" else (14 if continuous else 7) ** 2 / n_min
                    ),
                    causes=frozenset({2}) if continuous else None,
                    observed_share_range=shares,
                    targets=frozenset({None}),
                    weighted=frozenset({False}),
                ),
                sentence=(
                    sentence
                    if reading == "step"
                    else f"{sentence} "
                    + (
                        f"{wide} {_crowding_of_a_test(3, 14, n_min, _WIDE_PATH_CT)}"
                        if continuous
                        else _crowding_of_a_test(7, 7, n_min, _WIDE_PATH_LD, trees=True)
                    )
                ),
                studies=(
                    StudyCells(_PATH_STUDY, (*(f"{cell}/{rule}_{reading}" for cell in cells),)),
                    *((_columns_cells(rule, wide_cells),) if wide else ()),
                ),
            )
        )
    return tuple(rows)


#: The saturated logistic learner of the X82 SG omitted-variable cells: a logistic regression on
#: every pairwise product of its inputs, practically unpenalized.
_SG_SATURATED = (
    "Pipeline(memory=None,steps=[('polynomialfeatures', PolynomialFeatures(include_bias=False, "
    "interaction_only=True)), ('logisticregression', LogisticRegression(C=100000000.0, "
    "max_iter=10000))],transform_input=None,verbose=False)"
)

#: The theory line of every X82 SG coverage row.
_SG_THEORY = (
    "X82-SG-plan.md rev 2. Measured, not proved: 1,600 replications at n = 2,000, each "
    "row's 99% exact coverage limit above 0.90, and 4,000 further draws per cell whose SE "
    "ratio and coverage intervals lie inside the calibration bands."
)

#: The ``ovb_limit`` cells of ``ovb-limit-coverage``: rule, estimand kinds, treatment kind,
#: arm count, smallest event count, the law the sentence names, and the cell's rows.  The
#: event floor lies between the minimum and the 5th percentile of the smallest arm event
#: count over the cell's 1,600 primary draws, so every licensed fit has an event count the
#: coverage rows pooled.  Min / p1 / p5: O1 239 / 254 / 266, O2 245 / 262 / 271, O3
#: 296 / 313 / 325, O4 295 / 314 / 325.  O3 and O4 take the conservative end, p5: about 72
#: draws per cell lie below it, too few to read coverage in that tail on its own.
#: ``tests/unit/test_sensitivity_limit_coverage_registry.py`` recomputes these bounds.
_SG_OVB_CELLS: Final[
    dict[str, tuple[str, tuple[str, ...], str, int, int | None, str, tuple[str, ...]]]
] = {
    "O1": (
        "response",
        ("ate", "ey1"),
        "discrete",
        2,
        250,
        "a binary law with the outcome missing at random given A and W",
        ("ate", "ey1"),
    ),
    "O2": (
        "intermediate",
        ("ate",),
        "discrete",
        2,
        250,
        "a binary law, at level z = 0 of a binary intermediate Z (at z = 1 few of its fits had "
        "enough rows in each arm, and their limits covered less often under the stronger "
        "confounder)",
        # The fits of cde_z1 fall below the arm floor that shipped after the run, so their
        # interval reads experimental, and the row does not cite that cell.
        ("cde_z0",),
    ),
    "O3": (
        "regime",
        ("ey_regime[coin]", "ate_regime[coin vs always]"),
        "discrete",
        2,
        325,
        "a binary law with a stochastic regime named coin",
        ("coin", "coin_vs_always"),
    ),
    "O4": (
        "msm",
        ("msm[W2]", "msm[a:W2]"),
        "discrete",
        2,
        325,
        "a binary law with the linear MSM of modifier W2",
        ("w2", "a_w2"),
    ),
    "O5": (
        "shift",
        ("ey_policy[+1]", "ate_policy[+1 vs natural course]"),
        "continuous",
        1,
        None,
        "a binary-outcome law with four declared dose atoms and the shift +1",
        ("plus1", "plus1_vs_natural"),
    ),
}


#: The rules of an omitted-variable bound with no feature, one per estimator of ``nu**2``.
PLAIN_BOUND = "plain"
PLUGIN_BOUND = "plugin"

#: The bias multiplier of the strongest confounder that the ``ovb_limit`` cells measured, cf_y 0.3,
#: cf_d 0.2 and rho 1. A row covers it and every weaker one. The cells measured this multiplier and
#: that of the default strengths, 0.030. Another strength up to it rests on the pointwise theory
#: (Theorem 4 holds at every fixed strength) and was not measured; coverage need not be monotone in
#: the strength.
_OVB_STRENGTH = float(np.sqrt(0.3 * 0.2 / (1.0 - 0.2)))

#: The study that measured the ``ovb_limit`` rows one side at a time, at both levels and both
#: strengths. The study behind each row read the two limits of an end together, as one interval.
_OVB_LEVEL_STUDY = "ovb-limit-default-level"

#: For each ``ovb_limit`` rule, the one-sided levels its cells measured, each with the lowest
#: coverage of a cited cell of :data:`_OVB_LEVEL_STUDY` at that level.
#: ``tests/unit/test_ovb_limit_default_level_registry.py`` recomputes them.
_OVB_LOWEST: Final[dict[str, dict[float, float]]] = {
    "response": {0.95: 0.942, 0.975: 0.969},
    "intermediate": {0.95: 0.948, 0.975: 0.973},
    "regime": {0.95: 0.948, 0.975: 0.973},
    "msm": {0.95: 0.946, 0.975: 0.972},
    "shift": {0.95: 0.947, 0.975: 0.971},
    "learned_rule": {0.95: 0.946, 0.975: 0.972},
    "learned_rule+stacked_report": {0.95: 0.945, 0.975: 0.971},
    "learned_rule+split_mean": {0.95: 0.945, 0.975: 0.971},
    "learned_rule+stratum+fold_evaluated_strata": {0.95: 0.950, 0.975: 0.974},
    "learned_rule+fold_evaluated_strata": {0.95: 0.951, 0.975: 0.975},
    "intermediate+learned_rule": {0.95: 0.938, 0.975: 0.968},
    "learned_rule+rule_contrast": {0.95: 0.943, 0.975: 0.970},
    "learned_rule+optimal_rule": {0.95: 0.934, 0.975: 0.964},
}


def _ovb_coverage(rule: str) -> str:
    """What the cells of an ``ovb_limit`` rule measured, as the opening of its sentence."""
    lowest = " and ".join(
        f"{100 * coverage:.1f}% for a {100 * level:g}% limit"
        for level, coverage in sorted(_OVB_LOWEST[rule].items())
    )
    return (
        "The one-sided 95% and 97.5% limits of this bound passed the coverage bands of a "
        f"simulation study. The lowest coverage it measured was {lowest}. It ran"
    )


def _crowding(covariates: int, rows: int, *, optimal: bool = False) -> str:
    """The clause of a row whose reading drifts as the covariates grow against the rows.

    Parameters
    ----------
    covariates, rows : int
        The adjustment covariates and the rows of the row's cells.
    optimal : bool, default False
        Whether the row reads the value of the optimal rule, whose learned rule falls short.
    """
    return (
        f"It covers at most {covariates} adjustment covariates at n = {rows:,}, and more only as "
        "the square root of n, because the bias that the standard error leaves out grows with "
        "them. "
        + ("So does the loss of the learned rule against the optimal one. " if optimal else "")
        + "A model with more columns than its rows allow, such as one with many product terms, "
        "is not covered, and one whose columns cannot be counted is not either."
    )


def _ovb_level_cells(cells: tuple[str, ...]) -> StudyCells:
    """The cells of :data:`_OVB_LEVEL_STUDY` for the bound parameters that a row cites.

    Parameters
    ----------
    cells : tuple of str
        The parameters, as ``<cell>_<parameter>``.

    Returns
    -------
    StudyCells
        Both ends of each, at both levels and both strengths.
    """
    return StudyCells(
        _OVB_LEVEL_STUDY,
        tuple(
            f"{family}/{cell}_{end}__{strength}"
            for family in ("default_level_coverage", "upper_level_coverage")
            for cell in cells
            for end in ("lower", "upper")
            for strength in ("default", "measured")
        ),
    )


#: The two-sided level of the risk-ratio intervals that ``evalue-limit-coverage`` measured.
_EVALUE_LEVELS: Final[frozenset[float]] = frozenset({0.95})


#: What each cell declared: the setting texts and the declared targets of its rows, and the
#: density ratio method of the one with a policy.
_SG_DESIGNS: Final[dict[str, dict[str, Any]]] = {
    "O1": {
        "procedures": _settings(bounds=True, raw=True),
        "targets": frozenset({None}),
    },
    "O2": {
        "procedures": _settings("intermediate held", bounds=True),
        "targets": frozenset({None}),
    },
    "O3": {
        "procedures": _settings(bounds=True),
        "targets": frozenset({"density (0.3, 0.7)", "density (0, 1) and density (0.3, 0.7)"}),
    },
    "O4": {
        "procedures": _settings(bounds=True),
        "targets": frozenset(
            {
                "linear model, 1 modifier, interactions, identity link, no projection weights",
            }
        ),
    },
    "O5": {
        "procedures": _settings(bounds=True),
        "targets": frozenset({"shift +1 capped at 3", "natural course and shift +1 capped at 3"}),
        "ratio_routes": frozenset({"density"}),
    },
}


#: The squared column count over n of each cell's models: every pairwise product of two covariates
#: and the treatment, and of the intermediate too in O2. The four atoms of the dose in O5 count as
#: four arms.
_SG_COLUMNS: Final[dict[str, float]] = {
    "O1": 5**2 / 2000,
    "O2": 9**2 / 2000,
    "O3": 5**2 / 2000,
    "O4": 5**2 / 2000,
    "O5": 9**2 / 2000,
}


def _bound_models(*, held: bool = False, coarsened: bool = False) -> frozenset[str]:
    """The models that an omitted-variable bound needs a column count for.

    With cross-fitting ``nu**2`` is low by the squared error of the representer, which pulls both
    ends toward the estimate. The representer holds the treatment model, the model of the
    intermediate where one is ``held``, and the response model where outcomes are missing
    (``coarsened``). The squared error of the outcome model raises ``sigma**2`` and pushes the
    ends out.
    """
    models = {"treatment"}
    if held:
        models.add("intermediate")
    if coarsened:
        models.add("response")
    return frozenset(models)


def _uncounted_clause(models: Iterable[str]) -> str:
    """The sentence of a row that leaves out a learner with no column count."""
    names = " or ".join(_in_order(models))
    return (
        f"{'An' if names[0] in 'aeiou' else 'A'} {names} model with no column count, such as a "
        "tree, a forest, boosting, a network, isotonic calibration or the default library, is not "
        "covered."
    )


def _sg_scope(**axes: Any) -> CalibrationScope:
    return CalibrationScope(
        weighted=frozenset({False}),
        cross_fitting=frozenset({"off"}),
        inference=frozenset({"influence_curve"}),
        known_mechanism=frozenset({False}),
        n_min=2000,
        covariates_per_row_max=0.001,
        **axes,
    )


def _sg_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the passing cells of the X82 SG coverage studies license."""
    rows: list[VerdictEvidence] = []
    for cell, (rule, kinds, treatment, arms, events, law, labels) in _SG_OVB_CELLS.items():
        rows.append(
            VerdictEvidence(
                instrument="ovb_limit",
                rule=rule,
                rung="L2",
                theory=_SG_THEORY,
                scope=_sg_scope(
                    methods=frozenset({"TMLE"}),
                    estimand_kinds=frozenset(kinds),
                    outcome_families=frozenset({"binomial"}),
                    treatment_kinds=frozenset({treatment}),
                    in_sample_adaptive=False,
                    coarsened=cell == "O1",
                    arms=frozenset({arms}),
                    nodes=frozenset({None}),
                    targeting_schemes=frozenset({"pooled"}),
                    min_event_count_min=events,
                    **_SG_DESIGNS[cell],
                    # Two covariates at n = 2,000. An evalue_limit row, which shares _sg_scope,
                    # reads an estimate over its standard error, and that ratio has no such drift.
                    covariates_squared_per_row_max=2**2 / 2000,
                    columns_squared_per_row_max=_SG_COLUMNS[cell],
                    counted_models=_bound_models(held=cell == "O2", coarsened=cell == "O1"),
                    strength_max=_OVB_STRENGTH,
                    levels=frozenset(_OVB_LOWEST[rule]),
                ),
                sentence=(
                    f"{_ovb_coverage(rule)} on {law} at n = 2,000: unweighted in-sample TMLE, "
                    "saturated logistic nuisances, at cf_y 0.03, cf_d 0.03 and at cf_y 0.3, cf_d "
                    "0.2. Another confounder no stronger than the second is licensed on the "
                    "pointwise theory and was not measured; another level or a stronger confounder "
                    "is not covered. Another "
                    "learner in the Donsker classes is covered under the rate "
                    "condition, which no cell measured; another law is not covered. "
                    + _crowding(2, 2000)
                ),
                studies=(
                    StudyCells(
                        "ovb-limit-coverage",
                        (
                            *(
                                f"interval_calibration/{cell}_{label}_{end}__correctly_specified"
                                for label in labels
                                for end in ("lower", "upper")
                            ),
                        ),
                    ),
                    _ovb_level_cells(tuple(f"{cell}_{label}" for label in labels)),
                ),
            )
        )
    rows.append(
        VerdictEvidence(
            instrument="evalue_limit",
            rule="stratum",
            rung="L2",
            theory=_SG_THEORY,
            scope=_sg_scope(
                methods=frozenset({"TMLE"}),
                # The fits of rr[V=2] fall below the arm floor that shipped after the run.
                estimand_kinds=frozenset({"rr[V=0]", "rr[V=1]"}),
                outcome_families=frozenset({"binomial"}),
                treatment_kinds=frozenset({"discrete"}),
                in_sample_adaptive=False,
                coarsened=False,
                arms=frozenset({2}),
                nodes=frozenset({None}),
                procedures=_settings("baseline strata", bounds=True, raw=True),
                targets=frozenset({None}),
                targeting_schemes=frozenset({"pooled"}),
                min_event_count_min=200,
                levels=_EVALUE_LEVELS,
            ),
            sentence=(
                "The two-sided 95% risk-ratio interval behind this limit covered at the nominal "
                "level in two strata of a binary law at n = 2,000: unweighted in-sample TMLE, "
                "logistic nuisances. Another level is not covered. Another learner in the Donsker "
                "classes is covered under the rate condition, which no cell measured; another law "
                "is not covered."
            ),
            studies=(
                StudyCells(
                    "evalue-limit-coverage",
                    (
                        *(
                            f"interval_calibration/E3_rr[V={stratum}]__correctly_specified"
                            for stratum in (0, 1)
                        ),
                    ),
                ),
            ),
        )
    )
    rows.append(
        VerdictEvidence(
            instrument="evalue_limit",
            rule="time_to_event",
            rung="L2",
            theory=_SG_THEORY,
            scope=_sg_scope(
                methods=frozenset({"LTMLE"}),
                estimand_kinds=frozenset({"risk_regimen"}),
                outcome_families=frozenset({"survival"}),
                treatment_kinds=frozenset({"discrete"}),
                in_sample_adaptive=False,
                # The point-treatment survival law censors (canonical_point_survival_hazard).
                coarsened=True,
                arms=frozenset({2}),
                nodes=frozenset({5}),
                decisions=frozenset({1}),
                horizons=frozenset({5}),
                survival_models=frozenset({"hazard"}),
                regimens=frozenset({"static"}),
                procedures=frozenset({"hazards by node"}),
                targets=frozenset({"one static plan"}),
                targeting_schemes=frozenset({"iterative"}),
                min_event_count_min=100,
                levels=_EVALUE_LEVELS,
            ),
            sentence=(
                "The two-sided 95% risk-ratio interval behind this limit covered at the nominal "
                "level for two static regimens at t = 5 on the registered point-treatment "
                "survival law at n = 2,000: in-sample hazard LTMLE, unpenalized logistic "
                "hazards. Another level is not covered. Another "
                "learner in the Donsker classes is covered under the rate condition, which no "
                "cell measured; another law is not covered."
            ),
            studies=(
                StudyCells(
                    "evalue-limit-coverage", ("interval_calibration/E4_rr_t5__correctly_specified",)
                ),
            ),
        )
    )
    return tuple(rows)


#: The theory line of every X82 SH coverage row.
_SH_THEORY = (
    "X82-H-plan.md rev 2.5, section 8. Measured, not proved: 2,000 replications at n = 8,000, "
    "each row's 99% exact coverage limit above 0.90 and its bias inside 0.25 SD, and 6,800 "
    "further draws per cell whose SE ratio and coverage intervals lie inside the calibration "
    "bands."
)

#: The sensitivity parameter the ``marginal-bound-limit-coverage`` cells measured, the
#: study's declared ``GAMMA`` (``tests/unit/test_marginal_bound_limit_registry.py`` checks the
#: two agree). A row covers it and every smaller ``Gamma``: at ``Gamma = 1`` the limits are the
#: fit's own interval of the AIPW estimate. Values in between rest on the pointwise theory (the
#: bound's limits are valid at each fixed ``Gamma``) with those two anchors and were not
#: measured; coverage need not be monotone in ``Gamma``. A larger ``Gamma`` moves the quantile
#: level ``Gamma / (1 + Gamma)`` into the tail, where no cell measured the quantile and tail
#: regressions, so it stays descriptive.
_SH_GAMMA = 1.5

#: The two-sided level of the interval about each end that the same cells measured.
_SH_LEVELS: Final[frozenset[float]] = frozenset({0.95})

#: The GLM fingerprint of ``marginal-bound-limit-coverage``.
_SH_LOGISTIC = "LogisticRegression(C=1000000.0,max_iter=2000)"

#: The ``msm_bound_limit`` cells of ``marginal-bound-limit-coverage``: rule, outcome family,
#: nuisance learners, smallest event count, the law the sentence names, and the cell.  The
#: SH2 event floor lies between the minimum and the 5th percentile of the smallest arm event
#: count over the cell's 2,000 primary draws (827 / 863 / 884 at min / p1 / p5), so every
#: licensed fit has an event count the coverage rows pooled.
#: ``tests/unit/test_marginal_bound_limit_registry.py`` recomputes this floor.
_SH_CELLS: Final[dict[str, tuple[str, str, tuple[str, ...], int | None, str]]] = {
    "SH1": (
        "continuous",
        "gaussian",
        ("LinearRegression()", _SH_LOGISTIC),
        None,
        "a Gaussian linear outcome with 20 covariates",
    ),
    "SH2": (
        "binary",
        "binomial",
        (_SH_LOGISTIC,),
        875,
        "a logistic outcome with 20 covariates and prevalence near 0.33",
    ),
}


#: The outcome learner of the RM30 and intermediate laws of ``learned-rule-ovb-limits``: a
#: logistic regression on the pairwise products of the covariates and the treatment.
_LR_OUTCOME = (
    "Pipeline(memory=None,steps=[('features', PolynomialFeatures(include_bias=False, "
    "interaction_only=True)), ('model', LogisticRegression(C=1000000.0, max_iter=5000, "
    "tol=1e-10))],transform_input=None,verbose=False)"
)
#: The same products under a quasi-binomial GLM, the outcome learner of the strata law.
_LR_STRATA_OUTCOME = (
    "Pipeline(memory=None,steps=[('features', PolynomialFeatures(include_bias=False, "
    "interaction_only=True)), ('model', QuasiBinomialGLM())],transform_input=None,verbose=False)"
)
#: The treatment learner of every cell, which S5 also fits as the intermediate's mechanism.
_LR_TREATMENT = "LogisticRegression(C=1000000.0,max_iter=1000)"

#: The theory line of every ``learned-rule-ovb-limits`` row.
_LR_THEORY = (
    "X11 plan (n2) rev 5, sections 2.3 and 2.7: the fold-norm scale, the exact known upper "
    "scale and the delta method on a fixed-dimension stack. Measured, not proved: 4,000 draws "
    "per cell at n = 2,000 whose SE ratio, coverage and standardized-bias intervals lie inside "
    "the calibration bands."
)

#: The ``ovb_limit`` cells of ``learned-rule-ovb-limits``, one row per feature-joined rule of
#: a gated cell (S1 to S7; S6's value reads S1's rule): rule, estimand kinds, outcome family,
#: outcome learner, folds, known mechanism, smallest event count, the fit the sentence names,
#: and the cell rows ``<scenario>_<parameter>``.  The event floor lies between the minimum and
#: the 5th percentile of the smallest arm event count over each named cell's 4,000 property
#: draws.  Min / p5: S1 363 / 396, S2 357 / 397, S3 371 / 397, S6 356 / 397, S7 361 / 397,
#: S5 398 / 434.  ``tests/unit/test_learned_rule_ovb_limits_registry.py`` recomputes these
#: bounds.  The reporting cells S8 to S10 add no row: their estimates read experimental.
_LR_OVB_CELLS: Final[
    dict[
        str,
        tuple[tuple[str, ...], str, str, str, bool, int | None, str, tuple[str, ...]],
    ]
] = {
    "learned_rule": (
        ("ey_learned_rule[learned rule]",),
        "binomial",
        _LR_OUTCOME,
        "folds=10",
        False,
        390,
        "the fold-evaluated value of a rule learned in each of 10 folds",
        ("S1_value", "S6_value"),
    ),
    "learned_rule+stacked_report": (
        ("ey_learned_rule[learned rule]",),
        "binomial",
        _LR_OUTCOME,
        "folds=10",
        False,
        390,
        "the stacked report (cv_evaluation=False) of a rule learned in each of 10 folds",
        ("S2_value",),
    ),
    "learned_rule+split_mean": (
        ("ey_learned_rule[learned rule]",),
        "binomial",
        _LR_OUTCOME,
        "folds=10,repeats=5",
        False,
        390,
        "the mean over five splits of a rule learned in each of 10 folds",
        ("S3_value",),
    ),
    "learned_rule+stratum+fold_evaluated_strata": (
        tuple(f"ey_learned_rule[learned rule][S={code}]" for code in (0, 1, 2)),
        "gaussian",
        _LR_STRATA_OUTCOME,
        "folds=5",
        False,
        None,
        "each of three strata of a bounded outcome, with a rule learned in each of 5 folds",
        ("S4_s0", "S4_s1", "S4_s2"),
    ),
    "learned_rule+fold_evaluated_strata": (
        ("ey_learned_rule[learned rule]",),
        "gaussian",
        _LR_STRATA_OUTCOME,
        "folds=5",
        False,
        None,
        "the marginal value of a stratified fit of a bounded outcome, with a rule learned in "
        "each of 5 folds",
        ("S4_all",),
    ),
    "intermediate+learned_rule": (
        ("ey_learned_rule[learned rule]",),
        "binomial",
        _LR_OUTCOME,
        "folds=10",
        False,
        420,
        "the value at each level of a binary intermediate Z, with a rule learned in each of 10 "
        "folds; at Z = 0 about 5% of fits refuse their limits, and the coverage is that of the "
        "fits that report them",
        ("S5_z0", "S5_z1"),
    ),
    "learned_rule+rule_contrast": (
        (
            "ate_learned_rule[learned rule vs always 0]",
            "ate_learned_rule[learned rule vs natural course]",
        ),
        "binomial",
        _LR_OUTCOME,
        "folds=10",
        False,
        390,
        "the contrasts of a rule learned in each of 10 folds with always 0 and with the "
        "natural course",
        ("S6_static0", "S6_natural"),
    ),
    "learned_rule+optimal_rule": (
        ("ey_optimal_rule[learned rule]",),
        "binomial",
        _LR_OUTCOME,
        "folds=10",
        True,
        390,
        "the value of the optimal rule with the treatment mechanism known, a rule learned in "
        "each of 10 folds",
        ("S7_optimal",),
    ),
}


#: The setting text and the declared targets of each ``learned-rule-ovb-limits`` row. A learned
#: rule has no fixed density, so the value names no target and a contrast names its comparator.
_LR_DESIGNS: Final[dict[str, tuple[str | None, frozenset[str | None]]]] = {
    "learned_rule": ("cv evaluation", frozenset({None})),
    "learned_rule+stacked_report": (None, frozenset({None})),
    "learned_rule+split_mean": ("cv evaluation", frozenset({None})),
    "learned_rule+stratum+fold_evaluated_strata": (
        "baseline strata, cv evaluation",
        frozenset({None}),
    ),
    "learned_rule+fold_evaluated_strata": ("baseline strata, cv evaluation", frozenset({None})),
    "intermediate+learned_rule": ("intermediate held, cv evaluation", frozenset({None})),
    "learned_rule+rule_contrast": (
        "cv evaluation",
        frozenset({"density (1, 0)", "natural course"}),
    ),
    "learned_rule+optimal_rule": ("cv evaluation", frozenset({None})),
}


def _lr_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the gated cells of ``learned-rule-ovb-limits`` license (X11 (n2))."""
    rows: list[VerdictEvidence] = []
    for rule, (kinds, family, _outcome, folds, known, events, fit, cells) in _LR_OVB_CELLS.items():
        covariates = 3 if family == "gaussian" else 2
        # The regret of the learned rule against the optimal one grows with the squared error of the
        # outcome model near the switch of the rule. The study declares the treatment mechanism.
        counted = (
            frozenset({"outcome"})
            if "optimal" in rule
            else _bound_models(held="intermediate" in rule)
        )
        rows.append(
            VerdictEvidence(
                instrument="ovb_limit",
                rule=rule,
                rung="L2",
                theory=_LR_THEORY,
                scope=CalibrationScope(
                    methods=frozenset({"TMLE"}),
                    estimand_kinds=frozenset(kinds),
                    outcome_families=frozenset({family}),
                    treatment_kinds=frozenset({"discrete"}),
                    in_sample_adaptive=False,
                    coarsened=False,
                    cross_fitting=frozenset({folds}),
                    inference=frozenset({"influence_curve"}),
                    known_mechanism=frozenset({known}),
                    arms=frozenset({2}),
                    nodes=frozenset({None}),
                    n_min=2000,
                    # Two covariates on the RM30 and intermediate laws, three on the strata law.
                    covariates_per_row_max=covariates / 2000,
                    covariates_squared_per_row_max=covariates**2 / 2000,
                    # Every pairwise product of them and the treatment, and of Z where it is held.
                    columns_squared_per_row_max=(
                        9 if covariates == 3 or "intermediate" in rule else 5
                    )
                    ** 2
                    / 2000,
                    counted_models=counted,
                    min_event_count_min=events,
                    # Each cell ran the plug-in rule, unweighted, under pooled targeting.
                    rule_learners=frozenset({"plug_in"}),
                    procedures=frozenset({_LR_DESIGNS[rule][0]}),
                    targets=_LR_DESIGNS[rule][1],
                    weighted=frozenset({False}),
                    targeting_schemes=frozenset({"pooled"}),
                    strength_max=_OVB_STRENGTH,
                    levels=frozenset(_OVB_LOWEST[rule]),
                ),
                sentence=(
                    f"{_ovb_coverage(rule)} on {fit}, with logistic nuisances on a binary "
                    "treatment at n = 2,000, at cf_y 0.03, cf_d 0.03 and at cf_y 0.3, cf_d 0.2. "
                    "Another confounder no stronger than the second is licensed on the pointwise "
                    "theory and was not measured. Another "
                    + ("linear or logistic" if "optimal" in rule else "outcome")
                    + " model is covered under the rate condition, which no cell measured. "
                    + _uncounted_clause(counted)
                    + (
                        " The value of the optimal rule also needs the rule to converge under a "
                        "margin condition."
                        if "optimal" in rule
                        else ""
                    )
                    + " Another rule learner, fold count, "
                    "weighting, targeting scheme, level or a stronger confounder is not covered, "
                    "and the law of the data is not checked. "
                    + _crowding(covariates, 2000, optimal="optimal" in rule)
                ),
                studies=(
                    StudyCells(
                        "learned-rule-ovb-limits",
                        (
                            *(
                                f"interval_calibration/{cell}_{end}__declared"
                                for cell in cells
                                for end in ("lower", "upper")
                            ),
                        ),
                    ),
                    _ovb_level_cells(cells),
                ),
            )
        )
    return tuple(rows)


#: The study that measured the limits of a bound with no feature under the doubly robust
#: estimator of ``nu**2``, and the lowest coverage of a cell of each of its rows at each level.
#: A row holds the levels named here, and a row with no level is not built.
#: ``tests/unit/test_ovb_limit_plain_registry.py`` recomputes them.
_PLAIN_STUDY = "ovb-limit-plain"
_PLAIN_LOWEST: Final[dict[str, dict[float, float]]] = {
    "cross-fitted continuous": {0.95: 0.941, 0.975: 0.970},
    "cross-fitted binary": {0.95: 0.939, 0.975: 0.969},
    "in-sample binary": {0.95: 0.948, 0.975: 0.973},
}

#: The rows of :data:`_PLAIN_STUDY`: outcome family, cross-fitting settings, smallest event
#: count, cells, and the strengths ``(cf_y, cf_d)`` that they measured, weakest first. The event
#: floor is the largest multiple of 25 that is at most the 5th percentile, and at least the
#: minimum, of the smallest arm event count over the primary draws of the cells at n = 2,000.
_PLAIN_CELLS: Final[
    dict[
        str,
        tuple[
            str,
            tuple[str, ...],
            int | None,
            dict[str, tuple[str, ...]],
            tuple[tuple[float, float], ...],
        ],
    ]
] = {
    "cross-fitted continuous": (
        "gaussian",
        ("folds=5", "folds=10"),
        None,
        dict.fromkeys(("C5", "C10", "LC10"), ("default", "measured")),
        ((0.03, 0.03), (0.3, 0.2)),
    ),
    "cross-fitted binary": (
        "binomial",
        ("folds=5", "folds=10"),
        275,
        dict.fromkeys(("B5", "B10", "LB10"), ("default", "measured")),
        ((0.03, 0.03), (0.3, 0.2)),
    ),
    "in-sample binary": (
        "binomial",
        ("off",),
        275,
        {"B0": ("default", "measured", "strong"), "LB0": ("default", "strong")},
        ((0.03, 0.03), (0.3, 0.2), (0.5, 0.5)),
    ),
}

#: The estimands of a two-arm fit that the cells read.
_PLAIN_ESTIMANDS: Final[tuple[str, ...]] = ("ate", "att", "atc", "ey1", "ey0")
#: The largest squared covariate count over n that the cells measured: 10 covariates at n = 2,000
#: and 20 at 8,000. Each covariate gave one column, so it caps the columns of a model too.
_PLAIN_WIDTH: Final[float] = 0.05

#: What the coverage of a row of a bound with no feature is stated for.
_FIXED_STRENGTHS = (
    " The strengths are taken as fixed: the sampling error of a benchmark() that supplied them is "
    "not covered."
)

#: The theory line of every row of a bound with no feature.
_PLAIN_THEORY = (
    "Chernozhukov et al. (2026), Theorem 4: pointwise limits at every fixed strength. A limit of a "
    "binary mean moves the mean and the bias term each on its own scale, which is the same limit "
    "to first order. Measured, not proved: at least 20,000 draws per cell whose one-sided coverage "
    "intervals lie inside 0.92 to 0.98 at 95% and above 0.955 at 97.5%."
)


#: The lowest one-sided coverage of a cell of the plug-in row, at 1.96 standard errors.
_PLUGIN_LOWEST: Final[float] = 0.975


def _plain_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the passing cells of :data:`_PLAIN_STUDY` license."""
    families = {0.95: "default_level_coverage", 0.975: "upper_level_coverage"}
    rows: list[VerdictEvidence] = []
    for name, (family, folds, events, cells, strengths) in _PLAIN_CELLS.items():
        lowest = _PLAIN_LOWEST[name]
        if not lowest:
            continue
        crossed = "off" not in folds
        cf_y, cf_d = strengths[-1]
        shown = "; ".join(f"cf_y {y:g}, cf_d {d:g}" for y, d in strengths)
        measured = " and ".join(
            f"{100 * coverage:.1f}% for a {100 * level:g}% limit"
            for level, coverage in sorted(lowest.items())
        )
        outcome = "a continuous" if family == "gaussian" else "a binary"
        rows.append(
            VerdictEvidence(
                instrument="ovb_limit",
                rule=PLAIN_BOUND,
                rung="L2",
                theory=_PLAIN_THEORY,
                scope=CalibrationScope(
                    methods=frozenset({"TMLE"}),
                    estimand_kinds=frozenset(_PLAIN_ESTIMANDS),
                    outcome_families=frozenset({family}),
                    treatment_kinds=frozenset({"discrete"}),
                    in_sample_adaptive=False,
                    coarsened=False,
                    cross_fitting=frozenset(folds),
                    inference=frozenset({"influence_curve"}),
                    known_mechanism=frozenset({False}),
                    arms=frozenset({2}),
                    nodes=frozenset({None}),
                    n_min=2000,
                    covariates_squared_per_row_max=_PLAIN_WIDTH,
                    columns_squared_per_row_max=_PLAIN_WIDTH,
                    counted_models=_bound_models(),
                    min_event_count_min=events,
                    procedures=frozenset({None}),
                    targets=frozenset({None}),
                    weighted=frozenset({False}),
                    targeting_schemes=frozenset({"pooled"}),
                    strength_max=float(np.sqrt(cf_y * cf_d / (1.0 - cf_d))),
                    levels=frozenset(lowest),
                ),
                sentence=(
                    f"The one-sided {level_texts(lowest)} limits of this bound passed the coverage "
                    "bands of a simulation study. The lowest coverage it measured was "
                    f"{measured}. It ran {outcome} outcome with correct main-terms linear or "
                    "logistic nuisances, 10 covariates at n = 2,000 and 20 at n = 8,000, "
                    + ("in 5 and 10 folds" if crossed else "in sample")
                    + f", at {shown}. Another confounder no stronger than the last is licensed on "
                    "the pointwise theory and was not measured; another level or a stronger "
                    "confounder is not covered. "
                    + (
                        "A penalized model within the column cap, and an outcome model that is "
                        "not linear, such as a tree, are covered under the rate condition, which "
                        f"no cell measured. {_uncounted_clause(_bound_models())[:-1]}"
                        if crossed
                        else "Another learner in the Donsker classes is covered under the rate "
                        "condition, which no cell measured"
                    )
                    + ". A linear or logistic model with more columns than its rows allow, such as "
                    "one with many product terms or spline columns, is not covered, and a model "
                    "whose columns cannot be counted is not either; nor is another law."
                    + _FIXED_STRENGTHS
                ),
                studies=(
                    StudyCells(
                        _PLAIN_STUDY,
                        tuple(
                            f"{families[level]}/{cell}_{estimand}_{end}__{strength}"
                            for level in sorted(lowest)
                            for cell, held in cells.items()
                            for estimand in _PLAIN_ESTIMANDS
                            for end in ("lower", "upper")
                            for strength in held
                        ),
                    ),
                ),
            )
        )
    return tuple(rows)


def _plugin_rows() -> tuple[VerdictEvidence, ...]:
    """The row of a bound with no feature under the plug-in estimator of ``nu**2``."""
    scenarios = ("binary_logistic_crossfit", "binary_logistic_ridge_crossfit")
    estimands = ("ate", "att", "atc")
    return (
        VerdictEvidence(
            instrument="ovb_limit",
            rule=PLUGIN_BOUND,
            rung="L2",
            theory=(
                "The plug-in representer's curve includes the fitted mechanism's own error. "
                "Measured, not proved: about 10,000 draws per cell at n = 1,000 whose SE ratio "
                "and coverage intervals lie inside the calibration bands."
            ),
            scope=CalibrationScope(
                methods=frozenset({"TMLE"}),
                estimand_kinds=frozenset(estimands),
                outcome_families=frozenset({"gaussian"}),
                treatment_kinds=frozenset({"discrete"}),
                in_sample_adaptive=False,
                coarsened=False,
                cross_fitting=frozenset({"folds=5"}),
                inference=frozenset({"influence_curve"}),
                known_mechanism=frozenset({False}),
                arms=frozenset({2}),
                nodes=frozenset({None}),
                n_min=1000,
                covariates_per_row_max=0.004,
                covariates_squared_per_row_max=0.016,
                columns_squared_per_row_max=0.016,
                counted_models=_bound_models(),
                procedures=frozenset({None}),
                targets=frozenset({None}),
                weighted=frozenset({False}),
                targeting_schemes=frozenset({"pooled"}),
                strength_max=float(np.sqrt(0.5 * 0.5 / (1.0 - 0.5))),
                levels=frozenset({0.975}),
            ),
            sentence=(
                "The standard errors behind the limits of this bound passed the calibration bands "
                "of a simulation study. It read each end plus and minus 1.96 standard errors, "
                f"and one side of that covered at least {100 * _PLUGIN_LOWEST:.1f}% of the time, "
                "against 97.5%. The limit reported here reads the estimate's own interval rule, "
                "which is no narrower, and the study did not measure its coverage. It ran a "
                "continuous outcome with a correct linear outcome model and a "
                "LogisticRegression treatment model, with and without a ridge penalty, in 5 "
                "folds with 4 covariates at n = 1,000, at cf_y 0.5, cf_d 0.5. A weaker "
                "confounder is licensed on the pointwise theory and was not measured; another "
                "level or a stronger confounder is not covered, and another law is not covered. "
                + _uncounted_clause(_bound_models())
                + _FIXED_STRENGTHS
            ),
            studies=(
                StudyCells(
                    "omitted-variable-bound-plugin-se",
                    tuple(
                        f"interval_calibration/{scenario}_{estimand}_{end}__correctly_specified"
                        for scenario in scenarios
                        for estimand in estimands
                        for end in ("lower", "upper")
                    ),
                ),
            ),
        ),
    )


def _sh_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the passing cells of the X82 SH coverage study license."""
    return tuple(
        VerdictEvidence(
            instrument="msm_bound_limit",
            rule=rule,
            rung="L2",
            theory=_SH_THEORY,
            scope=CalibrationScope(
                methods=frozenset({"TMLE"}),
                estimand_kinds=frozenset({"ate"}),
                outcome_families=frozenset({family}),
                treatment_kinds=frozenset({"discrete"}),
                in_sample_adaptive=False,
                coarsened=False,
                cross_fitting=frozenset({"folds=5"}),
                inference=frozenset({"influence_curve"}),
                known_mechanism=frozenset({False}),
                arms=frozenset({2}),
                nodes=frozenset({None}),
                n_min=8000,
                covariates_per_row_max=0.0025,
                procedures=_settings(raw=True),
                targets=frozenset({None}),
                weighted=frozenset({False}),
                targeting_schemes=frozenset({"pooled"}),
                min_event_count_min=events,
                strength_max=_SH_GAMMA,
                levels=_SH_LEVELS,
            ),
            sentence=(
                "The two-sided 95% limits of each end of the ATE bound covered at the nominal "
                f"level on {law} at Gamma = {_SH_GAMMA:g} and n = 8,000: unweighted "
                "five-fold cross-fitted TMLE, correctly specified GLM nuisances, the default "
                "quantile and tail learners. "
                f"The row covers Gamma up to {_SH_GAMMA:g}: at Gamma = 1 the limits are the "
                "fit's own interval, and the values in between rest on the pointwise theory "
                "with those two anchors, not on a measurement. A larger Gamma or another level is "
                "not covered. "
                "Another learner is covered under the rate condition, which no cell measured; "
                "another law is not covered."
            ),
            studies=(
                StudyCells(
                    "marginal-bound-limit-coverage",
                    (
                        *(
                            f"interval_calibration/{cell}_ate_{end}__correctly_specified"
                            for end in ("lower", "upper")
                        ),
                    ),
                ),
            ),
        )
        for cell, (rule, family, learners, events, law) in _SH_CELLS.items()
    )


#: The theory line of every A2 targeted missingness tilt row. The tilted parameter is not linear in
#: the outcome regression Q, so its error keeps a term in the square of the error of Q beside the
#: usual products: -(1 - pi) h''(Q) (Q_hat - Q)^2 / 2, with h(Q) = expit(logit Q + gamma). That term
#: is of the order of the model's columns over n, so in standard errors it grows as the columns over
#: the square root of n. The caps of these rows hold that factor at what the cells ran.
_TILT_THEORY = (
    "docs/technical-reference/validation-methods.md, Targeted missingness tilt: the tilted "
    "parameter's efficient influence curve and the shared-coefficient submodel whose score is "
    "its residual block. Measured, not proved: 8,400 replications per cell at n = 1,000 (and "
    "4,000 on the in-sample ladder), at gamma = -1, 1 and 2, each row's coverage, SE ratio and "
    "standardized bias inside the shared margins, with 4,000 calibration draws at gamma = 2 "
    "and a targeting-necessity control. Every cell read 95% intervals. Between the three "
    "gammas the interval rests on the pointwise theory and was not measured."
)

#: The declared GLM fingerprints of ``missingness-tilt-inference``: the outcome regression's
#: interaction expansion and the main-terms treatment and response mechanisms.
_TILT_LEARNERS = (
    "Pipeline(memory=None,steps=[('polynomialfeatures', PolynomialFeatures(include_bias=False, "
    "interaction_only=True)), ('standardscaler', StandardScaler()), ('logisticregression', "
    "LogisticRegression(C=10000.0, max_iter=5000))],transform_input=None,verbose=False)",
    "LogisticRegression(C=10000.0,max_iter=5000)",
)

#: The tilt rule's base kind: the estimand kinds it covers and the targets the cells name.
_TILT_KINDS: Final[dict[str, tuple[str, ...]]] = {
    "level": ("ey1", "ey0"),
    "contrast": ("ate",),
    "conditional": ("att",),
    "ratio": ("rr",),
    "natural_course": ("ey_obs",),
    "par": ("par",),
}

#: The primary scenarios of ``missingness-tilt-inference``: the rule suffix, the
#: cross-fitting the fit records, and the base kinds the scenario licenses.
_TILT_SCENARIOS: Final[dict[str, tuple[str, str, tuple[str, ...]]]] = {
    "in_sample": ("", "off", ("level", "contrast", "conditional", "ratio")),
    "in_sample_4k": ("", "off", ("level", "contrast", "conditional", "ratio")),
    "natural_course": ("", "off", ("level", "natural_course", "par")),
    "cross_fit": ("+cross_fit", "folds=10", ("level", "contrast", "conditional", "ratio")),
    "cv_evaluation": ("+cv_evaluation", "folds=10", ("level", "contrast", "conditional")),
    "weighted": ("+weighted", "off", ("level", "contrast", "conditional", "ratio")),
}

#: The gammas every primary cell of ``missingness-tilt-inference`` reports.
_TILT_GAMMAS = (-1, 1, 2)
#: The confidence level of every interval the study read.
_TILT_LEVEL = 0.95


def _tilt_rows() -> tuple[VerdictEvidence, ...]:
    """The rows that the passing cells of the A2 targeted missingness tilt study license."""
    cells: dict[str, list[str]] = {}
    folds: dict[str, str] = {}
    for scenario, (suffix, cross_fitting, kinds) in _TILT_SCENARIOS.items():
        for kind in kinds:
            rule = kind + suffix
            folds[rule] = cross_fitting
            if kind == "level" and scenario == "natural_course":
                targets: tuple[str, ...] = ("ey0",)
            else:
                targets = _TILT_KINDS[kind]
            cells.setdefault(rule, []).extend(
                f"primary/{scenario}/{target}[gamma={gamma}]"
                for target in targets
                for gamma in _TILT_GAMMAS
            )
    return tuple(
        VerdictEvidence(
            instrument="missingness_tilt_interval",
            rule=rule,
            rung="L2",
            theory=_TILT_THEORY,
            scope=CalibrationScope(
                methods=frozenset({"TMLE"}),
                estimand_kinds=frozenset(_TILT_KINDS[rule.split("+", 1)[0]]),
                outcome_families=frozenset({"binomial"}),
                treatment_kinds=frozenset({"discrete"}),
                in_sample_adaptive=False,
                cross_fitting=frozenset({folds[rule]}),
                inference=frozenset({"influence_curve"}),
                known_mechanism=frozenset({False}),
                arms=frozenset({2}),
                nodes=frozenset({None}),
                procedures=(
                    _settings("cv evaluation", raw=True)
                    if rule.endswith("+cv_evaluation")
                    else _settings(raw=True)
                ),
                targets=frozenset({None}),
                weighted=frozenset({rule.endswith("+weighted")}),
                targeting_schemes=frozenset({"pooled"}),
                n_min=1000,
                # Two covariates at n = 1,000, with every pairwise product of them and the
                # treatment in the outcome model. The cells at n = 4,000 ran the same two.
                covariates_per_row_max=2 / 1000,
                covariates_squared_per_row_max=2**2 / 1000,
                columns_squared_per_row_max=5**2 / 1000,
                # The remainder squares the error of the outcome model alone. The other two
                # models enter it through products.
                counted_models=frozenset({"outcome"}),
                tilts=frozenset(map(float, _TILT_GAMMAS)),
                levels=frozenset({_TILT_LEVEL}),
            ),
            sentence=(
                "The 95% interval of the targeted tilt covered the tilted parameter at the "
                "nominal level at gamma = -1, 1 and 2 and n = 1,000 on a binary outcome missing "
                "at random given treatment and two covariates, with correctly specified GLM "
                "nuisances. The values between them rest on the pointwise theory, were not "
                "measured, and are covered only when the estimate itself is supported. A gamma "
                "below -1 or above 2, or another confidence level, is not covered. Another "
                + (
                    "learner in the Donsker classes is covered under the rate condition, which no "
                    "cell measured."
                    if folds[rule] == "off"
                    else "treatment or response model is covered under the rate condition, which "
                    f"no cell measured. {_uncounted_clause({'outcome'})}"
                )
                + " Another law or composition is not covered, and the tilted parameter "
                f"is not doubly robust in the outcome regression. {_crowding(2, 1000)}"
            ),
            studies=(
                StudyCells(
                    "missingness-tilt-inference",
                    (
                        *cells[rule],
                        "interval_calibration/ate_gamma2__correctly_specified",
                    ),
                ),
            ),
        )
        for rule in cells
    )


#: The plasmode rows cover every fit, a clustered one included: the readings are exact
#: whatever the cluster count, because whole clusters are the i.i.d. units of a draw.
_PLASMODE_SCOPE = CalibrationScope(clusters_min=1)

#: Rows that license a verdict. A row with ``exact=False`` is added by the registered study
#: that measured its size and power, in the pull request that registers the study.
#: The X130 A3 registered study of the reassignment refutation
#: (``learner-assessment-reassignment``, rows committed in
#: ``tests/canonical/learner_assessment_reassignment/run``): per outcome family, its size cells
#: (valid pipelines' false-alarm gates), its power cells (P-mis's detection and keep gates) and
#: the scope they cover. Every cell ran six covariates, so no row admits more covariates at a size
#: than the cells of that size ran: the continuous family's rows are one from 1,000 to 4,000 rows
#: with at most six covariates per 4,000 rows, and one at 1,000 rows with six. Binary detection
#: ran at ``n = 4000`` only, so a binary outcome is covered there; the event-count bound is the
#: smallest count over the power cell's samples, which lies above the size cells' smallest.
_REASSIGNMENT_STUDY: Final[dict[str, dict[str, Any]]] = {
    "gaussian": {
        "family": "gaussian",
        "cells": (
            "L1-1000-P-ok2",
            "L1-1000-P-qg",
            "L1-4000-P-ok2",
            "L1-4000-P-ok4",
            "L1-4000-P-qg",
            "L1-1000-P-mis",
            "L1-4000-P-mis",
        ),
        "n_min": 1_000,
        "n_max": 4_000,
        "covariates_per_row_max": 0.0015,
        "min_event_count_min": None,
    },
    "gaussian at 1,000": {
        "family": "gaussian",
        "cells": ("L1-1000-P-ok2", "L1-1000-P-qg", "L1-1000-P-mis"),
        "n_min": 1_000,
        "n_max": 1_000,
        "covariates_per_row_max": 0.006,
        "min_event_count_min": None,
    },
    "binomial": {
        "family": "binomial",
        "cells": ("L2-4000-P-ok3", "L2-4000-P-ok4", "L2-4000-P-qg", "L2-4000-P-mis"),
        "n_min": 4_000,
        "n_max": 4_000,
        "covariates_per_row_max": 0.0015,
        "min_event_count_min": 565,
    },
}

_REASSIGNMENT_THEORY = (
    "X130 plan A3, sections 2.3 and 6. The truth of the reassignment law is an exact finite sum, "
    "but the bias and standard-error-ratio intervals add the withheld variance U_n, a "
    "first-order plug-in that is conservative, so the false-fail rate is measured, not proved. "
    "The registered study measured it at 400 draws per sample: no false alarm in any of the 80 "
    "to 120 samples of each valid pipeline's gated arm, at n = 1000 and 4000 on the continuous "
    "law and at n = 1000 and 4000 on the binary law, and P-mis detected in at least 27 of 30 "
    "where binary detection was measured, n = 4000. The scope stops at the largest n each "
    "family's cells ran: a valid pipeline's product of nuisance errors can grow with n in SD "
    "units, so the false-fail rate at a larger n is unmeasured. Every cell ran six covariates, "
    "and no row admits more covariates at a size than the cells of that size ran. The "
    "standard-error ratio's "
    "power cell is the in-sample P-ins of the continuous law (S6) for both families. A "
    "confident fail is the only verdict; the rule never states a pass."
)

_REASSIGNMENT_SENTENCES = {
    "bias_band": "standardized bias",
    "se_ratio_band": "standard-error ratio",
    "coverage_band": "95% interval coverage",
}


def _reassignment_rows() -> tuple[VerdictEvidence, ...]:
    """The rows the X130 A3 study licenses: a confident fail of each reading, per scope row."""
    rows = []
    for measured in _REASSIGNMENT_STUDY.values():
        family = measured["family"]
        for rule, label in _REASSIGNMENT_SENTENCES.items():
            cells = measured["cells"] + (("L1-1000-P-ins",) if rule == "se_ratio_band" else ())
            rows.append(
                VerdictEvidence(
                    instrument="reassignment",
                    rule=rule,
                    rung="L2",
                    theory=_REASSIGNMENT_THEORY,
                    scope=CalibrationScope(
                        methods=frozenset({"TMLE"}),
                        estimand_kinds=frozenset({"ate"}),
                        outcome_families=frozenset({family}),
                        treatment_kinds=frozenset({"discrete"}),
                        in_sample_adaptive=False,
                        coarsened=False,
                        cross_fitting=frozenset({"folds=5"}),
                        inference=frozenset({"influence_curve"}),
                        known_mechanism=frozenset({False}),
                        arms=frozenset({2}),
                        replicates=frozenset({400}),
                        nodes=frozenset({None}),
                        n_min=measured["n_min"],
                        n_max=measured["n_max"],
                        covariates_per_row_max=measured["covariates_per_row_max"],
                        min_event_count_min=measured["min_event_count_min"],
                        procedures=frozenset({None}),
                        targets=frozenset({None}),
                        weighted=frozenset({False}),
                        targeting_schemes=frozenset({"pooled"}),
                    ),
                    sentence=(
                        f"On the reassignment law named here, a {label} wholly outside its band "
                        "is a confident fail; a reading inside or near it states nothing."
                    ),
                    studies=(StudyCells("learner-assessment-reassignment", (*cells,)),),
                )
            )
    return tuple(rows)


VERDICT_EVIDENCE: tuple[VerdictEvidence, ...] = (
    VerdictEvidence(
        instrument="generated_outcome",
        rule="bias_band",
        rung="L2",
        theory=(
            "X82 plan 4.2.1. The draws are i.i.d. given the held design, so the bias and its "
            "Monte Carlo standard error are exact for every target."
        ),
        scope=CalibrationScope(nodes=frozenset({None})),
        sentence=(
            "On the generated law named here, the standardized bias (the bias over the standard "
            "deviation of the draws) lies inside its equivalence band."
        ),
        exact=True,
    ),
    VerdictEvidence(
        instrument="generated_outcome",
        rule="se_ratio_band",
        rung="L2",
        theory=(
            "X82 plan 4.2.1 and 5.5.1. Where the covariate part of the influence curve is "
            "identically zero on the generated law, the held-design standard error "
            "reference is the unconditional one."
        ),
        scope=CalibrationScope(inference=frozenset({"influence_curve"}), nodes=frozenset({None})),
        sentence=(
            "On the generated law named here, the standard-error ratio lies inside its "
            "equivalence band."
        ),
        exact=True,
    ),
    VerdictEvidence(
        instrument="generated_outcome",
        rule="coverage_band",
        rung="L2",
        theory=(
            "X82 plan 4.2.1 and 5.5.1. The Clopper-Pearson interval of the coverage is "
            "exact given i.i.d. draws, on a law with a zero covariate part."
        ),
        scope=CalibrationScope(inference=frozenset({"influence_curve"}), nodes=frozenset({None})),
        sentence=(
            "On the generated law named here, the 95% interval coverage lies inside its "
            "equivalence band."
        ),
        exact=True,
    ),
    VerdictEvidence(
        instrument="plasmode",
        rule="bias_band",
        rung="L2",
        theory=(
            "X82 plan 4.2.1 and 5.6. The plasmode draws are i.i.d. units from a law whose "
            "covariates are the empirical support, so the truth is an exact finite sum and "
            "the bias and its Monte Carlo standard error are exact. A clustered draw "
            "resamples whole clusters, which are then the i.i.d. units."
        ),
        scope=_PLASMODE_SCOPE,
        sentence=(
            "On the plasmode law named here, the standardized bias (the bias over the standard "
            "deviation of the draws) lies inside its equivalence band."
        ),
        exact=True,
    ),
    VerdictEvidence(
        instrument="plasmode",
        rule="se_ratio_band",
        rung="L2",
        theory=(
            "X82 plan 4.2.1 and 5.6. The plasmode resamples the covariates, so the fit's "
            "standard error targets the unconditional variance across the i.i.d. draws."
        ),
        scope=replace(_PLASMODE_SCOPE, inference=frozenset({"influence_curve"})),
        sentence=(
            "On the plasmode law named here, the standard-error ratio lies inside its "
            "equivalence band."
        ),
        exact=True,
    ),
    VerdictEvidence(
        instrument="plasmode",
        rule="coverage_band",
        rung="L2",
        theory=(
            "X82 plan 4.2.1 and 5.6. The Clopper-Pearson interval of the coverage is exact "
            "given i.i.d. plasmode draws."
        ),
        scope=replace(_PLASMODE_SCOPE, inference=frozenset({"influence_curve"})),
        sentence=(
            "On the plasmode law named here, the 95% interval coverage lies inside its "
            "equivalence band."
        ),
        exact=True,
    ),
    *_longitudinal_rows(),
    *_point_rows(),
    *_band_rows(),
    *_continuous_survival_rows(),
    *_censored_pit_rows(),
    *_censored_pit_local_rows(),
    *_path_calibration_rows(),
    *_sg_rows(),
    *_lr_rows(),
    *_plain_rows(),
    *_plugin_rows(),
    *_sh_rows(),
    *_tilt_rows(),
    *_reassignment_rows(),
)


def _design_mismatches(scope: CalibrationScope, fit: FitConfiguration | None) -> int:
    """How many of method, outcome family and treatment kind put ``fit`` outside ``scope``.

    A longitudinal row restricts more axes than a point row, and two methods' rows can differ
    from a fit on as many axes, so the count of all mismatches alone would name the row of an
    unrelated method as the nearest.
    """
    if fit is None:
        return 0
    return sum(
        covered is not None and value not in covered
        for covered, value in (
            (scope.methods, fit.method),
            (scope.outcome_families, fit.outcome_family),
            (scope.treatment_kinds, fit.treatment_kind),
        )
    )


def _band_design(row: VerdictEvidence, fit: FitConfiguration | None, draw: str | None) -> bool:
    """Does this reading concern the method, estimand and draw of PJ1 or LJ1?"""
    return (
        _BAND_STUDY in row.study_ids
        and fit is not None
        and fit.method in (row.scope.methods or ())
        and fit.estimand_kind in (row.scope.estimand_kinds or ())
        and draw in (row.scope.placebo_draws or ())
    )


def resolve(
    instrument: str,
    rule: str,
    fit: FitConfiguration | None,
    *,
    evidence: Iterable[VerdictEvidence] | None = None,
) -> Resolution:
    """Ask the registry what a reading may print for ``fit``.

    Parameters
    ----------
    instrument : str
        The refutation test name, or ``"generated_outcome"`` for the two held-design
        generated tests.
    rule : str
        The reading.
    fit : FitConfiguration or None
        The configuration of the fit under test, or ``None`` when it cannot be read.
    evidence : iterable of VerdictEvidence or None
        The rows to search. ``None`` reads :data:`VERDICT_EVIDENCE` at call time, so a test
        may patch the module attribute.

    Returns
    -------
    Resolution
        A licensed resolution when a row of rung ``L2`` or above covers the fit. Otherwise a
        descriptive resolution whose sentence names the nearest row's covered configuration.
    """
    rows = VERDICT_EVIDENCE if evidence is None else tuple(evidence)
    candidates = [row for row in rows if row.instrument == instrument and row.rule == rule]
    nearest: VerdictEvidence | None = None
    for row in candidates:
        if row.scope.covers(fit):
            if row.rung in ("L2", "L3"):
                return Resolution(
                    rung=row.rung,
                    licensed=True,
                    sentence=" ".join((row.sentence, *pending_limits(row.study_ids))),
                    evidence=row,
                    plain=PLAIN_LICENSED,
                )
            nearest = nearest or row
    if nearest is not None:
        return Resolution(
            rung=nearest.rung,
            licensed=False,
            sentence=DESCRIPTIVE_SENTENCE,
            evidence=nearest,
            plain=PLAIN_UNMEASURED,
        )
    if candidates:
        # Prefer the study's own design even when several other conditions fail.
        # For other designs preserve the nearest-row comparison without attributing
        # a ratio procedure to them. This affects only the explanation, after licensing.
        # The nearest scope differs least on method, outcome family and treatment kind, then on
        # the fewest axes; a tie keeps registry order.
        draw = fit.placebo_draw if fit is not None else None
        scopes = [row.scope for row in candidates if _band_design(row, fit, draw)]
        if not scopes:
            scopes = [
                replace(row.scope, ratio_routes=None) if _BAND_STUDY in row.study_ids else row.scope
                for row in candidates
            ]
        scope = min(
            scopes,
            key=lambda candidate: (
                _design_mismatches(candidate, fit),
                len(candidate.mismatches(fit)),
            ),
        )
        found = scope.mismatches(fit)
        mismatch = found[0] if len(found) == 1 else ", ".join(found[:-1]) + " and " + found[-1]
        return Resolution(
            rung="L0",
            licensed=False,
            sentence=(
                f"{DESCRIPTIVE_SENTENCE} Covered: {scope.describe()}. "
                f"This fit differs on {mismatch}."
            ),
            plain=(
                f"The nearest fits studied: {plain_scope(scope)}. "
                f"Where this fit differs, it has "
                f"{_joined(plain_mismatches(scope, fit))}."
            ),
        )
    return Resolution(rung="L0", licensed=False, sentence=DESCRIPTIVE_SENTENCE, plain=PLAIN_NONE)


#: What a missingness tilt's interval prints at a gamma between two measured ones when the
#: estimate itself is not supported (X286).
BETWEEN_CELLS_SENTENCE = (
    "The study measured the interval at gamma = {measured} only. At a gamma between them the "
    "tilted interval approaches the estimate's own as gamma nears zero, so it is covered only "
    "when the estimate itself reads supported. This estimate does not, so this interval is "
    "descriptive."
)
#: The same, in plain words for a printed summary.
PLAIN_BETWEEN_CELLS = (
    "The study measured gamma {measured} only, and a gamma between them is covered only when "
    "the estimate itself is supported, which this one is not."
)
#: How the outcome model of the fit's own estimate stands against the width limit, when that
#: withdraws every interval that reads its training residuals.
WidthFault = Literal["wide", "unread"]
#: The same, as the clause that a sentence, a summary note and an assessment row print. The slot
#: names what the width makes too narrow.
WIDTH_CLAUSES: Final[Mapping[WidthFault, str]] = {
    "wide": (
        "the outcome model has too many columns for the rows, clusters or events it was both "
        "fitted and evaluated on, which can make {narrow}"
    ),
    "unread": (
        "the number of columns in the outcome model, which was fitted and evaluated on the same "
        "rows, could not be checked, and too many can make {narrow}"
    ),
}
#: What the width makes too narrow on a missingness tilt, and on the limits of a bound.
TILT_NARROW: Final = "a tilted interval too narrow at every gamma"
LIMIT_NARROW: Final = (
    "these limits too narrow when their standard error reads that model's residuals"
)


#: How a fit is too crowded for the study of its tilt: more covariates for its rows, or a model with
#: more columns for them, than the study ran, or a model whose columns cannot be read. The
#: ``flexible_*`` kinds are a model that has no column count where the row asks for one.
Crowding = Literal[
    "covariates",
    "flexible_treatment",
    "flexible_intermediate",
    "flexible_outcome",
    "flexible_response",
    "columns",
    "uncounted",
]
_FLEXIBLE: Final = (
    "the {model} model has no column count to check, as with a tree, a forest, boosting, isotonic "
    "calibration or the default library"
)
_FLEXIBLE_KINDS: Final[Mapping[str, Crowding]] = {
    "treatment": "flexible_treatment",
    "intermediate": "flexible_intermediate",
    "outcome": "flexible_outcome",
    "response": "flexible_response",
}
#: The same, as the clause that a summary note and an assessment row print.
CROWDING_CLAUSES: Final[Mapping[Crowding, str]] = {
    "covariates": "the fit has more covariates for its rows than the study ran",
    **{kind: _FLEXIBLE.format(model=model) for model, kind in _FLEXIBLE_KINDS.items()},
    "columns": "a nuisance model builds more columns for its rows than the study ran",
    "uncounted": (
        "the columns that a nuisance model builds could not be counted, and the study ran few "
        "for its rows"
    ),
}


def _reads_supported(support: Any) -> bool:
    """Whether a support label reads ``supported``; an unreadable one does not."""
    return getattr(support, "label", None) == "supported"


def width_fault(support: Any) -> WidthFault | None:
    """How a support label states an outcome model past the width limit, if it does.

    Only the label of an in-sample fit states a width. A label that could not be read leaves the
    width unchecked.

    Parameters
    ----------
    support : Support or None
        The support label of the estimate behind the interval.

    Returns
    -------
    {"wide", "unread"} or None
        ``"wide"`` past the limit, ``"unread"`` when no limit was checked.
    """
    reason = getattr(support, "reason", None)
    if not isinstance(reason, str) or states_unread_width(reason):
        return "unread"
    return "wide" if states_wide_design(reason) else None


#: The design past the limit on events that ``missingness-tilt-inference`` ran and passed at every
#: measured gamma: the columns of the outcome model within an arm, and the fewest effective events,
#: or non-events, of an arm. At least 99.5% of its 8,400 unweighted draws of 1,000 rows hold as
#: many. A weighted fit takes the same floor. No other ratio of the study's model is past a limit,
#: so a fit with a second one is not answered.
_TILT_STUDIED_EVENTS: Final[tuple[int, float]] = (3, 34.0)


def without_columns(fit: FitConfiguration, width: WidthFault | None) -> FitConfiguration:
    """``fit`` without its column count where a width fault already withdraws the reading.

    A model past the width limit of an in-sample fit is past the cap on columns too, or cannot be
    counted. The width says why that matters in sample, so it stands alone, and the row still
    judges the fit on every other axis.

    Parameters
    ----------
    fit : FitConfiguration
        The configuration.
    width : {"wide", "unread"} or None
        The width fault of the estimate, which the caller must turn into a descriptive reading.

    Returns
    -------
    FitConfiguration
        The configuration to ask the registry about.
    """
    if width is None:
        return fit
    return replace(fit, fitted_columns=None, uncounted_models=frozenset())


def tilt_width(support: Any) -> WidthFault | None:
    """The width fault of a tilted interval: :func:`width_fault`, less what its study ran."""
    fault = width_fault(support)
    if fault != "wide":
        return fault
    most, fewest = _TILT_STUDIED_EVENTS
    ran = wide_arm_events(support.reason)
    if ran is not None and all(columns <= most and events >= fewest for columns, events in ran):
        return None
    return fault


def cap_tilt(reading: Resolution, support: Any, gamma: float) -> Resolution:
    """Withdraw a tilted interval's license where the estimate's support label rules it out.

    The label acts in two ways.

    *Width.* An in-sample outcome model with too many columns leaves training residuals that
    are too small, and the tilted influence curve reads them at every gamma as the estimate's
    own curve does.  A width past its limit, or one that could not be checked, therefore
    withdraws the license at every gamma, measured ones too, unless the study of the tilt ran
    that width (:data:`_TILT_STUDIED_EVENTS`).

    *Between the cells.* As gamma tends to zero the tilted interval tends to the estimate's own,
    for which the study of the tilt has no cell, so near zero the evidence is the estimate's
    support label. No cell says how far from zero that stops mattering, so the rule covers every
    gamma that the row's study did not measure. A measured gamma rests on its own cells,
    whatever else the label says.

    Parameters
    ----------
    reading : Resolution
        What :func:`resolve` returned at ``gamma``.
    support : Support or None
        The support label of the estimate that the tilt moves. ``None``, a label that could
        not be read, counts as not supported.
    gamma : float
        The nonzero tilt.

    Returns
    -------
    Resolution
        ``reading``, or an unlicensed ``L0`` reading that keeps its evidence row.
    """
    row = reading.evidence
    if not reading.licensed or row is None or row.scope.tilts is None:
        return reading
    width = tilt_width(support)
    if width is not None:
        clause = WIDTH_CLAUSES[width].format(narrow=TILT_NARROW)
        text = f"{clause[0].upper()}{clause[1:]}, so this interval is descriptive."
        return Resolution(rung="L0", licensed=False, sentence=text, evidence=row, plain=text)
    if _measured(gamma, row.scope.tilts) or _reads_supported(support):
        return reading
    measured = _listed(row.scope.tilts)
    return Resolution(
        rung="L0",
        licensed=False,
        sentence=BETWEEN_CELLS_SENTENCE.format(measured=measured),
        evidence=row,
        plain=PLAIN_BETWEEN_CELLS.format(measured=measured),
    )


@dataclass(frozen=True)
class TiltCauses:
    """Why a covered fit's tilted intervals are not licensed.

    Parameters
    ----------
    level : bool
        Whether the study measured no interval at the requested confidence level.
    outside : tuple of float
        The gammas outside the range the study measured.
    between : tuple of float
        The unmeasured gammas inside that range, when the estimate is not supported. Empty
        beside a ``width``, which already covers them.
    width : {"wide", "unread"} or None
        Why the fit's outcome model withdraws every interval: ``"wide"`` for one past the
        width limit and ``"unread"`` for one that could not be checked.
    crowding : str or None
        Why the fit is too crowded for its rows (:data:`CROWDING_CLAUSES`), which withdraws every
        interval. ``None`` beside a ``width``, which already says that a model has too many
        columns, unless the covariates themselves are too many.
    """

    level: bool = False
    outside: tuple[float, ...] = ()
    between: tuple[float, ...] = ()
    width: WidthFault | None = None
    crowding: Crowding | None = None


@dataclass(frozen=True)
class StudiedTilts:
    """What the study of one kind of fit measured of the missingness tilt's intervals.

    Parameters
    ----------
    gammas : tuple of float or None
        The measured gammas in increasing order, or ``None`` where the row restricts none.
    levels : tuple of float or None
        The measured confidence levels, or ``None`` where the row restricts none.
    supported : bool
        Whether the estimate that the tilt moves reads ``supported``.
    width : {"wide", "unread"} or None
        How the estimate's support label states an in-sample outcome model that is past the
        width limit or could not be checked, or ``None`` when it states neither.
    crowding : str or None
        How the fit is more crowded than the study's cells, or ``None`` when it is not.
    """

    gammas: tuple[float, ...] | None
    levels: tuple[float, ...] | None
    supported: bool
    width: WidthFault | None = None
    crowding: Crowding | None = None

    def causes(self, gammas: Iterable[float], level: float) -> TiltCauses:
        """Every reason why the intervals at ``gammas`` and ``level`` are not licensed.

        Parameters
        ----------
        gammas : iterable of float
            The nonzero tilts.
        level : float
            The confidence level.

        Returns
        -------
        TiltCauses
            The causes, all of them empty exactly when every interval is licensed.
        """
        studied = self.gammas
        outside: tuple[float, ...] = ()
        between: tuple[float, ...] = ()
        if studied is not None:
            values = tuple(gammas)
            outside = tuple(value for value in values if _outside(value, studied))
            if not self.supported and self.width is None:
                between = tuple(
                    value
                    for value in values
                    if not _outside(value, studied) and not _measured(value, studied)
                )
        return TiltCauses(
            level=self.levels is not None and not _measured(level, self.levels),
            outside=outside,
            between=between,
            width=self.width,
            crowding=(
                self.crowding if self.width is None or self.crowding == "covariates" else None
            ),
        )

    def unmeasured_between(self, lower: float, upper: float) -> float | None:
        """A nonzero gamma that no cell measured, inside both a span and the studied range.

        Parameters
        ----------
        lower, upper : float
            The ends of the span.

        Returns
        -------
        float or None
            The gamma, or ``None`` where the two ranges share no interval.
        """
        if self.gammas is None:
            return None
        low, high = max(lower, self.gammas[0]), min(upper, self.gammas[-1])
        if high <= low:
            return None
        # One candidate more than the values to avoid, so one of them is left.
        candidates = (low + (high - low) / k for k in range(2, len(self.gammas) + 4))
        return next(
            (value for value in candidates if value != 0.0 and not _measured(value, self.gammas)),
            None,
        )


def _crowding_fault(scope: CalibrationScope, fit: FitConfiguration) -> Crowding | None:
    """How ``fit`` passes the limits of ``scope`` on its covariates and its models' columns."""
    ratio, squared = scope.covariates_per_row_max, scope.covariates_squared_per_row_max
    if (ratio is not None and fit.covariates_per_row > ratio) or (
        squared is not None and exceeds_studied(_covariates_squared_per_row(fit), squared)
    ):
        return "covariates"
    flexible = _named_uncounted(scope, fit)
    if flexible:
        return _FLEXIBLE_KINDS[flexible[0]]
    columns = scope.columns_squared_per_row_max
    if columns is None or not exceeds_studied(_columns_squared_per_row(fit), columns):
        return None
    return "uncounted" if fit.fitted_columns == float("inf") else "columns"


def studied_tilts(
    instrument: str, rule: str, fit: FitConfiguration | None, support: Any
) -> StudiedTilts | None:
    """What the row that covers ``fit`` apart from its tilt, level and crowding measured.

    Parameters
    ----------
    instrument, rule : str
        The reading, as :func:`resolve` takes them.
    fit : FitConfiguration or None
        The configuration, or ``None`` when it cannot be read.
    support : Support or None
        The support label of the estimate that the tilt moves.

    Returns
    -------
    StudiedTilts or None
        The measured tilts and levels of the first such row, and how the fit passes its caps on
        the covariates and columns, or ``None`` when every row differs on another axis too.
    """
    if fit is None:
        return None
    for row in VERDICT_EVIDENCE:
        if row.instrument != instrument or row.rule != rule or row.rung not in ("L2", "L3"):
            continue
        tilts, levels = row.scope.tilts, row.scope.levels
        covered = replace(
            fit,
            tilt=fit.tilt if tilts is None else min(tilts),
            level=fit.level if levels is None else min(levels),
            covariates_per_row=0.0,
            fitted_columns=None,
            uncounted_models=frozenset(),
        )
        if row.scope.covers(covered):
            return StudiedTilts(
                gammas=None if tilts is None else tuple(sorted(tilts)),
                levels=None if levels is None else tuple(sorted(levels)),
                supported=_reads_supported(support),
                width=tilt_width(support),
                crowding=_crowding_fault(row.scope, fit),
            )
    return None


#: The rule parts whose limit rows license only the bias adjustment, given an estimate whose own
#: interval reads supported: the bounds of a learned rule and of the value of the optimal rule, and
#: the bounds with no feature. At zero strength those limits are the estimate's own interval, so a
#: licensed limit on an experimental estimate would print an interval that the estimate's label
#: denies. The support rows of a fit with no feature are rows for that same estimate, so the
#: argument has no exception there. Every other ``ovb_limit`` row measured the coverage of its own
#: limits.
_CAPPED_FEATURES = frozenset({"learned_rule", "optimal_rule", PLAIN_BOUND, PLUGIN_BOUND})

#: How each sensitivity instrument names its limits at given levels.
_LIMIT_KINDS: Final[Mapping[str, str]] = {
    "ovb_limit": "one-sided {levels} limits",
    "evalue_limit": "{levels} intervals",
    "msm_bound_limit": "{levels} intervals",
}


@dataclass(frozen=True)
class LimitCauses:
    """Every reason why the confidence limits of a sensitivity analysis are descriptive.

    Parameters
    ----------
    levels : tuple of float or None
        The confidence levels the study of this kind of fit measured, when the requested one is
        not among them.
    strength : float or None
        The largest sensitivity strength that study measured, when the limits are read at a
        stronger one or at no single strength.
    width : {"wide", "unread"} or None
        Why the outcome model of an in-sample fit withdraws the limits: ``"wide"`` for one past
        the width limit and ``"unread"`` for one that could not be checked.
    estimate : bool
        Whether the limits read the license of an estimate that is not supported. ``False``
        beside a ``width``, which is why that estimate is not supported.
    configuration : bool
        Whether no study covers this kind of fit, whatever its level and strength.
    crowding : str or None
        How an omitted-variable bound is too crowded for its row (:data:`CROWDING_CLAUSES`).
        ``None`` beside a ``width``, unless the covariates themselves are too many.
    """

    levels: tuple[float, ...] | None = None
    strength: float | None = None
    width: WidthFault | None = None
    estimate: bool = False
    configuration: bool = False
    crowding: Crowding | None = None


def limit_kind_text(instrument: str, levels: Iterable[float], beside: Iterable[float] = ()) -> str:
    """The limits of an instrument at some levels, such as ``"one-sided 97.5% limits"``.

    Parameters
    ----------
    instrument : str
        The sensitivity instrument.
    levels : iterable of float
        The confidence levels, as proportions.
    beside : iterable of float
        Levels printed elsewhere in the same sentence, from which the texts must differ.

    Returns
    -------
    str
        The levels in increasing order, in the words of the instrument.
    """
    return _LIMIT_KINDS[instrument].format(levels=level_texts(levels, beside=beside))


def limit_cause_clauses(causes: LimitCauses, instrument: str, level: float) -> list[str]:
    """One clause per named cause, for the reading's sentence and an assessment row.

    Parameters
    ----------
    causes : LimitCauses
        The causes.
    instrument : str
        The sensitivity instrument.
    level : float
        The confidence level of the limits.

    Returns
    -------
    list of str
        The clauses, without the ``configuration`` cause, which has no clause of its own.
    """
    clauses = []
    if causes.levels is not None:
        clauses.append(
            "the study of this kind of fit measured "
            f"{limit_kind_text(instrument, causes.levels, beside=[level])} and not "
            f"{level_texts([level], beside=causes.levels)}"
        )
    if causes.strength is not None:
        if instrument == "msm_bound_limit":
            clauses.append(
                f"the study of this kind of fit measured no gamma above {causes.strength:g}"
            )
        else:
            clauses.append(
                "the study of this kind of fit measured no combined confounding strength, "
                f"|rho| sqrt(cf_y cf_d / (1 - cf_d)), above {causes.strength:.4g}"
            )
    if causes.width is not None:
        clauses.append(WIDTH_CLAUSES[causes.width].format(narrow=LIMIT_NARROW))
    if causes.crowding is not None:
        clauses.append(CROWDING_CLAUSES[causes.crowding])
    if causes.estimate:
        clauses.append(
            "the estimate that these limits adjust is experimental, and a limit cannot read "
            "better than the estimate it adjusts"
        )
    return clauses


def limit_causes(
    instrument: str,
    rule: str,
    fit: FitConfiguration | None,
    *,
    width: WidthFault | None = None,
    supported: bool = True,
) -> LimitCauses:
    """Every reason why the limits of ``fit`` are not licensed.

    The level, the strength and, for an omitted-variable bound, the crowding are judged against
    the row that covers the fit on every other axis. At most one row of a rule does: the rows of
    one rule are disjoint on a categorical axis (``tests/unit/test_sensitivity_limit_causes.py``
    holds that).

    Parameters
    ----------
    instrument, rule : str
        The reading, as :func:`resolve` takes them.
    fit : FitConfiguration or None
        The configuration at its strength and level, or ``None`` when it cannot be read.
    width : {"wide", "unread"} or None
        The width fault of the estimate behind the limits (:func:`width_fault`).
    supported : bool
        Whether that estimate reads ``supported``, which only the rows of a learned rule, of
        the optimal rule and of a bound with no feature read.

    Returns
    -------
    LimitCauses
        The causes, all of them empty exactly when the limits are licensed.
    """
    for row in VERDICT_EVIDENCE:
        if row.instrument != instrument or row.rule != rule or row.rung not in ("L2", "L3"):
            continue
        levels, strongest = row.scope.levels, row.scope.strength_max
        covered, crowding = fit, None
        if fit is not None:
            covered = replace(
                fit,
                level=fit.level if levels is None else min(levels),
                strength=fit.strength if strongest is None else strongest,
            )
            covered = without_columns(covered, width)
            # The other instruments carry no such bias, so a crowded fit is another kind of fit.
            if instrument == "ovb_limit":
                crowding = _crowding_fault(row.scope, covered)
                covered = replace(
                    covered,
                    covariates_per_row=0.0,
                    fitted_columns=None,
                    uncounted_models=frozenset(),
                )
        if not row.scope.covers(covered):
            continue
        return LimitCauses(
            levels=(
                tuple(sorted(levels))
                if levels is not None
                and (fit is None or fit.level is None or not _measured(fit.level, levels))
                else None
            ),
            strength=(
                strongest
                if strongest is not None
                and (
                    fit is None or fit.strength is None or exceeds_studied(fit.strength, strongest)
                )
                else None
            ),
            width=width,
            estimate=(
                not supported and width is None and not _CAPPED_FEATURES.isdisjoint(rule.split("+"))
            ),
            crowding=crowding,
        )
    return LimitCauses(width=width, configuration=True)


def read_limits(
    instrument: str,
    rule: str,
    fit: FitConfiguration | None,
    level: float,
    *,
    width: WidthFault | None = None,
    supported: bool = True,
) -> Resolution:
    """What the registry licenses for the confidence limits of a sensitivity analysis.

    :func:`resolve` reads the fit's configuration. The support label of the estimate behind the
    limits can then withdraw the license in two ways. An in-sample outcome model past its width
    limit, or one that could not be checked, leaves training residuals that are too small, and
    the limits read them where the estimate's own interval does; no cell measured such a fit. And a
    limit of a learned rule, of the optimal rule or of a bound with no feature never reads
    better than the estimate it adjusts.

    Parameters
    ----------
    instrument, rule : str
        The reading, as :func:`resolve` takes them.
    fit : FitConfiguration or None
        The configuration at its strength, or ``None`` when it cannot be read.
    level : float
        The confidence level of the limits, one-sided or two-sided as the instrument reports
        them.
    width : {"wide", "unread"} or None
        The width fault of the estimate behind the limits (:func:`width_fault`).
    supported : bool
        Whether that estimate reads ``supported``.

    Returns
    -------
    Resolution
        A licensed reading, or a descriptive one whose sentence names every cause.
    """
    if fit is not None:
        fit = without_columns(replace(fit, level=float(level)), width)
    reading = resolve(instrument, rule, fit)
    causes = limit_causes(instrument, rule, fit, width=width, supported=supported)
    if causes == LimitCauses():
        return reading
    clauses = limit_cause_clauses(causes, instrument, level)
    if not clauses:
        return replace(reading, causes=causes)
    if causes.configuration:
        text = _limits_sentence(clauses)
        return replace(
            reading,
            sentence=f"{reading.sentence} {text}",
            plain=f"{reading.plain} {text}",
            causes=causes,
        )
    return _descriptive_limits(causes, clauses, reading.evidence)


def _limits_sentence(clauses: list[str]) -> str:
    return f"These limits are descriptive: {'; '.join(clauses)}."


def _descriptive_limits(
    causes: LimitCauses, clauses: list[str], evidence: VerdictEvidence | None
) -> Resolution:
    text = _limits_sentence(clauses)
    return Resolution(
        rung="L0", licensed=False, sentence=text, evidence=evidence, plain=text, causes=causes
    )


def read_width(width: WidthFault | None) -> Resolution | None:
    """The reading of limits that ask the registry nothing: those of a plain E-value.

    The limit of an E-value with no feature is computed from one end of the estimate's own
    interval, whose support label is printed beside it. It has no coverage claim of its own: one
    end covers on one side only, the data choose the end, and a conversion treats a standard
    deviation or a baseline risk as known. A width fault of the estimate is still named.

    Parameters
    ----------
    width : {"wide", "unread"} or None
        The width fault of that estimate (:func:`width_fault`).

    Returns
    -------
    Resolution or None
        A descriptive reading that names the width, or ``None`` without a fault.
    """
    if width is None:
        return None
    causes = LimitCauses(width=width)
    return _descriptive_limits(causes, [WIDTH_CLAUSES[width].format(narrow=LIMIT_NARROW)], None)


#: What sets a licensed reading's pass or fail, in plain words.
PLAIN_LICENSED = (
    "An exact reference or a simulation study of this kind of fit sets its pass or fail."
)
#: A reading whose covering study measures no failure rate.
PLAIN_UNMEASURED = (
    "Studies cover this kind of fit, but none measures how often the test fails a correct fit."
)
#: A reading no study covers at all.
PLAIN_NONE = "No study covers this test."

_PLAIN_FAMILIES = {
    "gaussian": "continuous",
    "binomial": "binary",
    "survival": "survival",
    "competing": "competing risks",
    "competing_risks": "competing risks",
}


def _censored_family(scope: CalibrationScope) -> bool:
    """Whether the scope covers only continuous-time survival fits, where every law censors.

    That family records ``coarsened=False`` by convention (:attr:`FitConfiguration.coarsened`),
    so a scope of it never says "no missing or censored data".
    """
    return scope.methods is not None and bool(scope.methods) and scope.methods <= _SHARE_METHODS


def _plain_cross_fitting(value: str) -> str:
    if value == "off":
        return "no out-of-fold predictions"
    if value.startswith("folds="):
        folds, _, repeats = value.removeprefix("folds=").partition(",repeats=")
        repeated = f", repeated {repeats} times" if repeats else ""
        return f"out-of-fold predictions in {folds} folds{repeated}"
    return f"cross-fitting {value}"


def _plain_inference(value: str) -> str:
    if value == "influence_curve":
        return "an interval"
    if value == CENSORED_PIT_INSTRUMENT:
        return "a censored PIT reading"
    if value == CENSORED_PIT_LOCAL_INSTRUMENT:
        return "a local censored PIT reading"
    if value == PATH_PIT_INSTRUMENT:
        return "a global path calibration reading"
    if value == PATH_STEP_INSTRUMENT:
        return "a per-step path calibration reading"
    try:
        shown = supplies_inference(value)
    except KeyError:
        return f"inference {value}"
    return "an interval from a plug-in standard error" if shown else "no interval"


def _either(values: Iterable[str]) -> str:
    items = sorted(set(values))
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " or " + items[-1]


def _count(value: int, noun: str) -> str:
    return f"{value} {noun}" if value == 1 else f"{value} {noun}s"


def _plain_recorded(scope: CalibrationScope) -> list[str]:
    """The design axes of a scope in plain words, without those that record no value."""
    phrases: tuple[tuple[frozenset[Any] | None, Callable[[Any], str]], ...] = (
        (scope.nodes, lambda value: _count(value, "time point")),
        (scope.decisions, lambda value: _count(value, "treatment decision")),
        (scope.horizons, lambda value: f"an estimate at time point {value}"),
        (scope.survival_models, lambda value: f"survival model {value.replace('_', ' ')}"),
        (scope.regimens, lambda value: f"treatment plans {value}"),
        (scope.procedures, lambda value: f"setting {value}"),
        (scope.targets, lambda value: f"declared target {value}"),
        (scope.weighted, lambda value: "weighted rows" if value else "unweighted rows"),
        (_hazard_targeting(scope), lambda value: f"targeting scheme {value}"),
    )
    parts = []
    for covered, phrase in phrases:
        if covered is None or covered == {None}:
            continue
        text = _either(phrase(value) for value in covered if value is not None)
        # A row that also covers the default must not read as if it required the setting.
        parts.append(f"no special setting or {text}" if None in covered else text)
    return parts


def plain_scope(scope: CalibrationScope) -> str:
    """The covered configuration of a scope in plain words, for a printed summary.

    Parameters
    ----------
    scope : CalibrationScope
        The scope.

    Returns
    -------
    str
        One clause, or ``"every kind of fit"``.
    """
    parts: list[str] = []
    if scope.methods is not None:
        parts.append(f"method {_either(scope.methods)}")
    if scope.estimand_kinds is not None:
        parts.append(f"estimate {_either(scope.estimand_kinds)}")
    if scope.outcome_families is not None:
        families = {_PLAIN_FAMILIES.get(value, value) for value in scope.outcome_families}
        parts.append(f"a {_either(families)} outcome")
    if scope.ratio_routes is not None:
        parts.append(f"a {_either(scope.ratio_routes)} density ratio")
    if scope.treatment_kinds is not None:
        parts.append(f"a {_either(scope.treatment_kinds)} treatment")
    parts.extend(_plain_recorded(scope))
    if not scope.in_sample_adaptive:
        parts.append("learners in the Donsker classes when fitted in sample")
    if not scope.coarsened and not _censored_family(scope):
        parts.append("no missing or censored data")
    if scope.cross_fitting is not None:
        parts.append(_either(_plain_cross_fitting(value) for value in scope.cross_fitting))
    if scope.inference is not None:
        parts.append(_either(_plain_inference(value) for value in scope.inference))
    if scope.n_min:
        parts.append(f"{scope.n_min:,} rows or more")
    if scope.n_max is not None:
        parts.append(f"{scope.n_max:,} rows or fewer")
    if scope.counted_models:
        counted = _models(_in_order(scope.counted_models))
        parts.append(f"a column count for the {counted}")
    if scope.tilts is not None:
        texts = distinct_texts(scope.tilts)
        parts.append(f"a gamma from {texts[min(scope.tilts)]} to {texts[max(scope.tilts)]}")
    if scope.levels is not None:
        parts.append(f"{level_texts(scope.levels)} intervals")
    return ", ".join(parts) if parts else "every kind of fit"


def plain_mismatches(scope: CalibrationScope, fit: FitConfiguration | None) -> list[str]:
    """The axes on which ``fit`` lies outside ``scope``, in plain words.

    The plain form of :meth:`CalibrationScope.mismatches`, axis for axis.

    Parameters
    ----------
    scope : CalibrationScope
        The scope.
    fit : FitConfiguration or None
        The configuration to test.

    Returns
    -------
    list of str
        One phrase per axis, empty when the fit is covered.
    """
    if fit is None:
        return [] if scope == CalibrationScope.unrestricted() else ["a fit cleverly cannot read"]
    found: list[str] = []
    if scope.methods is not None and fit.method not in scope.methods:
        found.append(f"another method ({fit.method})")
    if scope.estimand_kinds is not None and fit.estimand_kind not in scope.estimand_kinds:
        found.append(f"another estimate ({fit.estimand_kind})")
    if scope.outcome_families is not None and fit.outcome_family not in scope.outcome_families:
        family = _PLAIN_FAMILIES.get(fit.outcome_family, fit.outcome_family)
        found.append(f"another kind of outcome ({family})")
    if scope.treatment_kinds is not None and fit.treatment_kind not in scope.treatment_kinds:
        found.append(f"another kind of treatment ({fit.treatment_kind})")
    if scope.cross_fitting is not None and fit.cross_fitting not in scope.cross_fitting:
        found.append(_plain_cross_fitting(fit.cross_fitting))
    if scope.inference is not None and fit.inference not in scope.inference:
        found.append(_plain_inference(fit.inference))
    if scope.known_mechanism is not None and fit.known_mechanism not in scope.known_mechanism:
        found.append(
            f"{'a' if fit.known_mechanism else 'no'} declared treatment or censoring model"
        )
    if scope.arms is not None and fit.arms not in scope.arms:
        found.append(f"{fit.arms} treatment levels")
    if scope.replicates is not None and fit.replicates not in scope.replicates:
        found.append("no repeats" if fit.replicates is None else f"{fit.replicates} repeats")
    if scope.nodes is not None and fit.nodes not in scope.nodes:
        found.append("no time points" if fit.nodes is None else f"{fit.nodes} time points")
    if scope.decisions is not None and fit.decisions not in scope.decisions:
        found.append(
            "no treatment decisions"
            if fit.decisions is None
            else _count(fit.decisions, "treatment decision")
        )
    if scope.horizons is not None and fit.horizon not in scope.horizons:
        found.append(
            "an estimate with no single time"
            if fit.horizon is None
            else f"an estimate at another time (time point {fit.horizon})"
        )
    if scope.survival_models is not None and fit.survival_model not in scope.survival_models:
        found.append(
            "no survival model"
            if fit.survival_model is None
            else f"another survival model ({fit.survival_model.replace('_', ' ')})"
        )
    if scope.regimens is not None and fit.regimens not in scope.regimens:
        if fit.regimens is None:
            found.append("an estimate of no single treatment plan")
        elif fit.regimens == UNNAMED:
            found.append("treatment plans cleverly cannot name")
        else:
            found.append(f"other treatment plans ({fit.regimens})")
    if scope.procedures is not None and fit.procedure not in scope.procedures:
        found.append(
            "no such setting" if fit.procedure is None else f"another setting ({fit.procedure})"
        )
    if scope.targets is not None and fit.target not in scope.targets:
        if fit.target is None:
            found.append("no declared policy, plan or working model")
        elif fit.target == UNNAMED:
            found.append("a policy, plan or working model cleverly cannot describe")
        else:
            found.append(f"another policy, plan or working model ({fit.target})")
    if scope.placebo_draws is not None and fit.placebo_draw not in scope.placebo_draws:
        found.append(
            "another way of drawing the shuffled treatment"
            + ("" if fit.placebo_draw is None else f" ({fit.placebo_draw})")
        )
    if scope.ratio_routes is not None and fit.ratio_route not in scope.ratio_routes:
        found.append(
            {
                "density": "conditional density estimation",
                "classifier": "a classifier density ratio",
            }.get(str(fit.ratio_route), "an unverified density ratio method")
        )
    if scope.rule_learners is not None and fit.rule_learner not in scope.rule_learners:
        found.append("another way of learning the rule")
    if scope.weighted is not None and fit.weighted not in scope.weighted:
        found.append("weighted rows" if fit.weighted else "unweighted rows")
    if scope.targeting_schemes is not None and fit.targeting not in scope.targeting_schemes:
        found.append(
            "no hazard targeting"
            if fit.targeting is None
            else f"another targeting scheme ({fit.targeting})"
        )
    if fit.in_sample_adaptive and not scope.in_sample_adaptive:
        found.append("a learner outside the Donsker classes, fitted in sample")
    if fit.coarsened and not scope.coarsened:
        found.append("missing or censored data")
    if fit.n < scope.n_min:
        found.append(f"{fit.n:,} rows (fewer than {scope.n_min:,})")
    if scope.n_max is not None and fit.n > scope.n_max:
        found.append(f"{fit.n:,} rows (more than {scope.n_max:,})")
    if (
        scope.covariates_per_row_max is not None
        and fit.covariates_per_row > scope.covariates_per_row_max
    ):
        found.append("more covariates per row than studied")
    if scope.covariates_squared_per_row_max is not None and exceeds_studied(
        _covariates_squared_per_row(fit), scope.covariates_squared_per_row_max
    ):
        found.append("more covariates for this number of rows than studied")
    if scope.columns_squared_per_row_max is not None and exceeds_studied(
        _columns_squared_per_row(fit), scope.columns_squared_per_row_max
    ):
        found.append(
            "a model whose columns for this number of rows cleverly cannot count"
            if fit.fitted_columns == float("inf")
            else "a model with more columns for this number of rows than studied"
        )
    flexible = _named_uncounted(scope, fit)
    if flexible:
        found.append(f"no column count for the {_models(flexible)}, as with a tree")
    if scope.min_event_count_min is not None and (
        fit.min_event_count is None or fit.min_event_count < scope.min_event_count_min
    ):
        found.append("fewer events than studied")
    if fit.clusters is not None and (
        scope.clusters_min is None or fit.clusters < scope.clusters_min
    ):
        found.append(f"{fit.clusters} clusters")
    if scope.causes is not None and fit.causes not in scope.causes:
        found.append(f"{fit.causes} event types")
    if (
        scope.variances is not None
        and fit.variance is not None
        and fit.variance not in scope.variances
    ):
        found.append(f"another standard-error rule ({fit.variance})")
    if scope.event_share_range is not None and not _within(
        fit.event_share, scope.event_share_range
    ):
        found.append("a target time outside the measured share of events")
    if scope.observed_share_range is not None and not _within(
        fit.observed_share, scope.observed_share_range
    ):
        found.append("a share of observed events, censorings or visits outside the measured range")
    if scope.strength_max is not None and (
        fit.strength is None or exceeds_studied(fit.strength, scope.strength_max)
    ):
        found.append(
            "no single sensitivity strength"
            if fit.strength is None
            else "a sensitivity strength above the studied one"
        )
    if scope.tilts is not None:
        if fit.tilt is None:
            found.append("no single gamma")
        elif _outside(fit.tilt, scope.tilts):
            text = distinct_texts((fit.tilt, min(scope.tilts), max(scope.tilts)))[fit.tilt]
            found.append(f"a gamma of {text}, outside the studied range")
    if scope.levels is not None:
        if fit.level is None:
            found.append("no single interval level")
        elif not _measured(fit.level, scope.levels):
            found.append(f"an interval level of {level_texts([fit.level], beside=scope.levels)}")
    return found


@dataclass(frozen=True)
class CalibrationCell:
    """One calibration cell as a study recorded it, for :func:`check_scope_containment`.

    Parameters
    ----------
    kind : {"size", "power"}
        Whether the cell measures the rule's size under the null or its power.
    passed : bool
        Whether the cell passed its declared threshold.
    configuration : FitConfiguration
        The configuration the fit recorded, read off the fitted result.
    event_shares : tuple of float, optional
        The smallest and largest event share the cell's trials recorded, for a cell whose
        trials draw their event share. ``None`` when the cell records none.
    observed_shares : tuple of float, optional
        The smallest and largest observed share
        (:attr:`FitConfiguration.observed_share`) the cell's fits recorded, for a censored
        PIT cell. ``None`` when the cell records none.
    """

    kind: Literal["size", "power"]
    passed: bool
    configuration: FitConfiguration = field(repr=False)
    event_shares: tuple[float, float] | None = None
    observed_shares: tuple[float, float] | None = None


#: The grid a row's event-share or observed-share range is printed on. A row rounds its range
#: outward to it, so containment allows the range to pass the size trials' shares by less than
#: one step.
EVENT_SHARE_STEP: Final[float] = 1e-4

#: Methods whose rows must restrict the variance rule, the cause count and the event share,
#: since each moves the reading's size (X101, design review M2).
_SHARE_METHODS: Final[frozenset[str]] = frozenset({"ContinuousSurvivalTMLE"})


#: The continuous-time methods, whose configurations record no targeting scheme.
_CONTINUOUS_TIME_METHODS: Final[frozenset[str]] = frozenset(
    {"ContinuousSurvivalTMLE", "ContinuousLongitudinalTMLE"}
)


def _reads_before_targeting(scope: CalibrationScope) -> bool:
    """Whether a row reads the hazards of a continuous-time fit from before its targeting.

    No targeting setting reaches the censored PIT and the path readings of these two classes,
    so their rows leave ``procedures`` unset. The path rows of ``LTMLE`` are not among them:
    they name ``"hazards by node"``, which changes the hazards they read.
    """
    return bool(
        scope.methods
        and scope.methods <= _CONTINUOUS_TIME_METHODS
        and scope.estimand_kinds in _CENSORED_PIT_KINDS
    )


def check_scope_containment(
    row: VerdictEvidence,
    cells: Mapping[str, CalibrationCell] | Iterable[tuple[str, CalibrationCell]],
) -> list[str]:
    """List the ways a non-exact row's scope is wider than its named cells.

    Parameters
    ----------
    row : VerdictEvidence
        The row to check.
    cells : mapping of str to cell
        The recorded cells, by id. Each holds the cell kind, whether it passed, and the
        configuration the fit recorded. An iterable of pairs may name one id more than once,
        for a cell whose result a change ledger carries to a second configuration.

    Returns
    -------
    list of str
        One message per violation. An empty list means the scope lies inside the cells.
        An exact row has nothing to contain and returns an empty list.
    """
    if row.exact:
        return []
    pairs = list(cells.items() if isinstance(cells, Mapping) else cells)
    named = [cell for cell_id in row.cells for name, cell in pairs if name == cell_id]
    problems: list[str] = []
    for kind in ("size", "power"):
        passing = [cell for cell in named if cell.kind == kind and cell.passed]
        if not passing:
            problems.append(f"{row.instrument}/{row.rule}: no passing {kind} cell")
            continue
        scope = row.scope
        axes: tuple[tuple[str, frozenset[Any] | None, Any], ...] = (
            ("methods", scope.methods, lambda c: c.method),
            ("estimand_kinds", scope.estimand_kinds, lambda c: c.estimand_kind),
            ("outcome_families", scope.outcome_families, lambda c: c.outcome_family),
            ("treatment_kinds", scope.treatment_kinds, lambda c: c.treatment_kind),
            ("cross_fitting", scope.cross_fitting, lambda c: c.cross_fitting),
            ("inference", scope.inference, lambda c: c.inference),
            ("known_mechanism", scope.known_mechanism, lambda c: c.known_mechanism),
            ("arms", scope.arms, lambda c: c.arms),
            ("replicates", scope.replicates, lambda c: c.replicates),
            ("nodes", scope.nodes, lambda c: c.nodes),
            # A size or a coverage depends on the spread of the influence curve, which the
            # weights, the declared target and the settings of the fit all change.
            ("weighted", scope.weighted, lambda c: c.weighted),
            ("targets", scope.targets, lambda c: c.target),
        )
        if not _reads_before_targeting(scope):
            axes = (*axes, ("procedures", scope.procedures, lambda c: c.procedure))
        if UNNAMED in (scope.targets or ()):
            problems.append(
                f"{row.instrument}/{row.rule}: axis targets holds {UNNAMED!r}, which stands for "
                "any declaration cleverly cannot describe"
            )
        if any(value is not None for value in scope.nodes or ()):
            # A longitudinal row names the design and the algorithm its cells ran, because a
            # rate measured for one does not carry to another.
            axes = (
                *axes,
                ("decisions", scope.decisions, lambda c: c.decisions),
                ("horizons", scope.horizons, lambda c: c.horizon),
                ("survival_models", scope.survival_models, lambda c: c.survival_model),
                ("regimens", scope.regimens, lambda c: c.regimens),
                ("targeting_schemes", scope.targeting_schemes, lambda c: c.targeting),
            )
        elif not (scope.methods or frozenset()) & _CONTINUOUS_TIME_METHODS:
            axes = (
                *axes,
                ("targeting_schemes", scope.targeting_schemes, lambda c: c.targeting),
            )
        if row.instrument == "placebo":
            # The placebo draw moves the reading's size, so a placebo row names the draws
            # its cells ran (X82 part J, section 5).
            axes = (*axes, ("placebo_draws", scope.placebo_draws, lambda c: c.placebo_draw))
        elif scope.placebo_draws is not None:
            problems.append(
                f"{row.instrument}/{row.rule}: axis placebo_draws restricts a test that draws "
                "no placebo"
            )
        if "continuous" in (scope.treatment_kinds or ()):
            axes = (*axes, ("ratio_routes", scope.ratio_routes, lambda c: c.ratio_route))
        unrestricted = False
        for axis, covered, _read in axes:
            if covered is None:
                problems.append(f"{row.instrument}/{row.rule}: axis {axis} is unrestricted")
                unrestricted = True
        if scope.in_sample_adaptive and not any(
            c.configuration.in_sample_adaptive for c in passing
        ):
            problems.append(
                f"{row.instrument}/{row.rule}: covers an in-sample fit with a learner outside "
                f"the Donsker classes, which no passing {kind} cell ran"
            )
        if scope.coarsened and not any(c.configuration.coarsened for c in passing):
            problems.append(
                f"{row.instrument}/{row.rule}: covers missing or censored data, which no "
                f"passing {kind} cell ran"
            )
        if not unrestricted:
            # A fit is covered when its whole combination of categorical values is, so every
            # tuple in the product of the row's axes must be one passing cell's configuration.
            # Each axis passing alone is not enough: cells TMLE-gaussian and CTMLE-binomial
            # leave TMLE-binomial uncovered. The learners are not an axis (X129 PR 4).
            recorded = {tuple(read(c.configuration) for _, _, read in axes) for c in passing}
            for values in product(*(sorted(covered, key=str) for _, covered, _ in axes if covered)):
                if values not in recorded:
                    problems.append(
                        f"{row.instrument}/{row.rule}: the combination "
                        f"{[str(v) for v in values]} has no passing {kind} cell"
                    )
        smallest = min(c.configuration.n for c in passing)
        if scope.n_min < smallest:
            problems.append(f"{row.instrument}/{row.rule}: n_min {scope.n_min} < cell n {smallest}")
        if scope.n_max is not None and scope.n_max > max(c.configuration.n for c in passing):
            problems.append(f"{row.instrument}/{row.rule}: n_max above every {kind} cell")
        ratio = max(c.configuration.covariates_per_row for c in passing)
        if scope.covariates_per_row_max is None or scope.covariates_per_row_max > ratio:
            problems.append(
                f"{row.instrument}/{row.rule}: covariates per row bound above the {kind} cells"
            )
        squared = max(_covariates_squared_per_row(c.configuration) for c in passing)
        if scope.covariates_squared_per_row_max is not None and exceeds_studied(
            scope.covariates_squared_per_row_max, squared
        ):
            problems.append(
                f"{row.instrument}/{row.rule}: squared covariates per row bound above the "
                f"{kind} cells"
            )
        squared = max(_columns_squared_per_row(c.configuration) for c in passing)
        if scope.columns_squared_per_row_max is not None and exceeds_studied(
            scope.columns_squared_per_row_max, squared
        ):
            problems.append(
                f"{row.instrument}/{row.rule}: squared fitted columns per row bound above the "
                f"{kind} cells"
            )
        events = [
            c.configuration.min_event_count
            for c in passing
            if c.configuration.min_event_count is not None
        ]
        if events and (
            scope.min_event_count_min is None or scope.min_event_count_min < min(events)
        ):
            problems.append(
                f"{row.instrument}/{row.rule}: event-count bound below the {kind} cells"
            )
        clusters = [c.configuration.clusters for c in passing if c.configuration.clusters]
        if scope.clusters_min is not None and (not clusters or scope.clusters_min < min(clusters)):
            problems.append(f"{row.instrument}/{row.rule}: cluster bound below the {kind} cells")
        problems.extend(_share_axis_problems(row, kind, passing))
    return problems


def _share_axis_problems(
    row: VerdictEvidence, kind: str, passing: list[CalibrationCell]
) -> list[str]:
    """The variance-rule, cause-count and share violations of one kind's cells.

    A row whose methods include a :data:`_SHARE_METHODS` method must restrict the variance
    rules, the cause counts and its share: the event-share range on an estimator row, the
    observed-share range on a censored PIT row (estimand kinds
    ``{"continuous:censored_pit"}`` or ``{"continuous:censored_pit_local"}``). The
    variance rules and cause counts must each be ones a passing cell ran. Both share ranges are
    read against the size cells alone: the size cells fix the false-alarm rate across the
    shares a fit can have, while a power cell may run a law of its own (the X101 placebo power
    law), whose shares its page states as a limitation. For a censored PIT row the observed
    share bounds the censoring burden under which the size was measured; a rejection is the
    only verdict read, and a non-rejection never certifies a curve.
    """
    scope = row.scope
    label = f"{row.instrument}/{row.rule}"
    problems: list[str] = []
    pit = scope.estimand_kinds in _CENSORED_PIT_KINDS
    if scope.estimand_kinds in _PATH_KINDS and scope.observed_share_range is None:
        problems.append(f"{label}: axis observed_share_range is unrestricted")
    if scope.methods is not None and scope.methods & _SHARE_METHODS:
        for axis, covered in (
            ("variances", scope.variances),
            ("causes", scope.causes),
            (
                ("observed_share_range", scope.observed_share_range)
                if pit
                else ("event_share_range", scope.event_share_range)
            ),
        ):
            if covered is None:
                problems.append(f"{label}: axis {axis} is unrestricted")
    for axis, covered, ran in (
        ("variances", scope.variances, {c.configuration.variance for c in passing}),
        ("causes", scope.causes, {c.configuration.causes for c in passing}),
    ):
        if covered is not None and not covered <= ran:
            problems.append(f"{label}: axis {axis} has a value no passing {kind} cell ran")
    if kind == "size" and scope.event_share_range is not None:
        shares = [c.event_shares for c in passing if c.event_shares is not None]
        if len(shares) < len(passing):
            problems.append(f"{label}: a passing size cell records no event shares")
        elif shares:
            low, high = scope.event_share_range
            if low <= min(s[0] for s in shares) - EVENT_SHARE_STEP or (
                high >= max(s[1] for s in shares) + EVENT_SHARE_STEP
            ):
                problems.append(f"{label}: event-share range outside the size cells' shares")
    if kind == "size" and scope.observed_share_range is not None:
        observed = [c.observed_shares for c in passing if c.observed_shares is not None]
        if len(observed) < len(passing):
            problems.append(f"{label}: a passing size cell records no observed shares")
        elif observed:
            low, high = scope.observed_share_range
            if low <= min(s[0] for s in observed) - EVENT_SHARE_STEP or (
                high >= max(s[1] for s in observed) + EVENT_SHARE_STEP
            ):
                problems.append(f"{label}: observed-share range outside the size cells' shares")
    return problems
