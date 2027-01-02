"""What a fitted result records of its declared targets and its settings (X322).

A calibration row speaks for the fits its study ran. The estimand's name does not say which
fit that was: a policy, a regime, a treatment plan and a working model carry the name the user
gives them, and most settings of a fit appear in no name. This module reads both off the
result, as short texts that :class:`~cleverly.validation._interpretation.FitConfiguration`
holds on its ``target`` and ``procedure`` axes.

:func:`declared_target` describes what a policy did to the recorded doses, not how it was
declared, because a :class:`~cleverly.interventions.ModifiedPolicy` holds functions, which have
no stable text. What it cannot describe reads :data:`UNNAMED`, which no row may hold.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import fields
from numbers import Real
from typing import Any, Final, cast

import numpy as np

from .._support import _calibrates_variance_of
from .._typing import BoolArray, FloatArray
from ..estimators.targeting import TargetingSpec
from ..interventions.base import _covariate_frame, lazy_frame
from ..interventions.policy import (
    Shift,
    is_identity_policy,
    policy_branches,
    recorded_dose_rows,
)
from ..survival._targeting import default_cutoff
from ..targets.base import parameter_stem

__all__ = [
    "UNNAMED",
    "continuous_survival_settings",
    "declared_target",
    "looser_than",
    "point_settings",
    "propensity_bounds",
    "regimen_kinds",
]

#: The text of a declared policy, plan or working model that cleverly cannot describe, and of
#: a label that names no one plan of the fit.
UNNAMED: Final[str] = "unnamed"

NATURAL_COURSE: Final[str] = "natural course"

#: Two moves of one shift agree to this share of the shift or of the dose, whichever is larger,
#: because ``(a + d) - a`` is not ``d`` in floating point.
_SAME_MOVE: Final[float] = 1e-9


def _named(declared: Sequence[Any], label: str) -> tuple[Any, ...] | None:
    """The regimens that ``label`` names: one, or the two of a contrast.

    ``None`` when the label matches nothing, or can be read in more than one way.
    """
    found = _matched([item.label for item in declared], label, "{}", "{} vs {}")
    return None if found is None else tuple(declared[index] for index in found)


def _matched(labels: Sequence[str], name: str, level: str, contrast: str) -> tuple[int, ...] | None:
    """The positions of the one or two ``labels`` that build ``name``, compared whole.

    A label is the user's text, so a name is built from the labels and never split.
    """
    found: list[tuple[int, ...]] = [
        (i,) for i, label in enumerate(labels) if level.format(label) == name
    ]
    found += [
        (i, j)
        for i, label in enumerate(labels)
        for j, other in enumerate(labels)
        if i != j and contrast.format(label, other) == name
    ]
    return found[0] if len(found) == 1 else None


def _joined(texts: Iterable[str]) -> str:
    """The texts of a level or a contrast, in sorted order; :data:`UNNAMED` if one is."""
    parts = sorted(texts)
    return UNNAMED if UNNAMED in parts else " and ".join(parts)


# ---- treatment plans ------------------------------------------------------------------------


def _regimen_kind(regimen: Any) -> str:
    """Name the kind of one regimen, without its label."""
    from ..interventions import Incremental
    from ..longitudinal.regimen import DynamicRegimen, Regimen
    from ..longitudinal.structural import _StaticRegimen

    if isinstance(regimen, (Regimen, _StaticRegimen)):
        return "static"
    if not isinstance(regimen, DynamicRegimen):
        return "mixed"
    times = range(1, regimen.n_times + 1)
    if any(regimen.is_tilt(time) for time in times):
        deltas = {node.delta if isinstance(node, Incremental) else None for node in regimen.plan}
        delta = deltas.pop()
        if deltas or not isinstance(delta, Real):
            return "mixed"
        # ``repr`` keeps 2.0000001 apart from 2, and the float makes 2 and 2.0 one text.
        return f"incremental x{repr(float(delta)).removesuffix('.0')}"
    kinds = {
        kind
        for kind, holds in (
            ("dynamic", regimen.is_rule),
            ("stochastic", regimen.is_policy),
            ("policy", regimen.is_mtp),
        )
        if any(holds(time) for time in times)
    }
    if not kinds:
        return "static"
    return kinds.pop() if len(kinds) == 1 else "mixed"


def regimen_kinds(regimens: Iterable[Any], label: str) -> str | None:
    """Name the kinds of the regimens that a reported label reads.

    A label is a regimen's own or the contrast ``"<a> vs <b>"``. It is matched against the
    labels of ``regimens`` and never split, because a regimen's label is the user's text.

    The kinds are ``"static"``, ``"dynamic"`` (a rule), ``"stochastic"`` (a known density),
    ``"policy"`` (a modified treatment policy), ``"incremental x<delta>"`` (one odds tilt at
    every decision) and ``"mixed"``. Constants may stand beside a rule, a density or a policy.

    Parameters
    ----------
    regimens : iterable
        The regimens of the fit.
    label : str
        The regimen or contrast the estimand names.

    Returns
    -------
    str or None
        The kind of a level, or the two kinds of a contrast in sorted order, joined by
        ``" and "``. The order is dropped because swapping the reference changes only the sign
        of the estimate and of every refit. ``None`` when the label matches no regimen or
        contrast, or more than one.
    """
    found = _named(tuple(regimens), label)
    return None if found is None else " and ".join(sorted(_regimen_kind(item) for item in found))


def _static_values(regimen: Any) -> tuple[Any, ...]:
    """The arm of a static regimen at each decision."""
    values = getattr(regimen, "values", None)
    return tuple(regimen.plan if values is None else values)


def _plan_text(regimen: Any, data: Any) -> str:
    """What one longitudinal regimen does."""
    kind = _regimen_kind(regimen)
    if kind == "static":
        return "one static plan"
    if kind.startswith("incremental x"):
        return kind
    times = range(1, regimen.n_times + 1)
    if kind != "policy" or not all(regimen.is_mtp(time) for time in times):
        return UNNAMED
    texts = {_node_text(regimen.plan[time - 1], data, time) for time in times}
    if len(texts) != 1:
        return UNNAMED
    (text,) = texts
    return text if text in (UNNAMED, NATURAL_COURSE) else f"{text} at every node"


def _plans_text(plans: tuple[Any, ...], data: Any) -> str:
    """What the one or two regimens of an estimand do."""
    if len(plans) == 2 and all(_regimen_kind(plan) == "static" for plan in plans):
        first, second = map(_static_values, plans)
        differ = sum(a != b for a, b in zip(first, second, strict=True))
        # Which level of a node comes first is arbitrary and does not change the fit, so the
        # text counts the decisions and names no arm.
        where = "every decision" if differ == len(first) else f"{differ} of {len(first)} decisions"
        return f"static plans that differ at {where}"
    return _joined(_plan_text(plan, data) for plan in plans)


# ---- modified treatment policies ------------------------------------------------------------


def _policy_text(
    policy: Any,
    dose: FloatArray,
    frame: Callable[[], Any],
    support: Any,
    rows: BoolArray,
) -> str:
    """What a policy does to the recorded doses of ``rows``.

    Parameters
    ----------
    policy : object
        The declared policy.
    dose : ndarray
        ``(n,)`` the recorded doses.
    frame : callable
        Returns the frame the policy reads.
    support : Support or None
        The declared support of the dose.
    rows : ndarray of bool
        ``(n,)`` the rows whose dose the fit reads.

    Returns
    -------
    str
        ``"natural course"``, ``"shift +1"``, ``"shift +1 capped at 3"``, ``"band-capped shift
        +0.5"``, or :data:`UNNAMED`.
    """
    if is_identity_policy(policy):
        return NATURAL_COURSE
    band = callable(getattr(support, "upper", None))
    try:
        branches = policy_branches(policy)
        if len(branches) != 1:
            return UNNAMED
        moved_to = np.asarray(branches[0][1].assign(dose, frame), dtype=float)
        upper = np.asarray(support.bounds(frame, dose.size)[1], dtype=float) if band else None
    except Exception:
        # The functions of a policy or a support are the user's. The fit evaluated them on
        # frames of its own, so one that fails here is a policy without a text, not an error.
        return UNNAMED
    if moved_to.shape != dose.shape:
        return UNNAMED
    a, b = dose[rows], moved_to[rows]
    moved = a != b
    if not moved.any():
        return UNNAMED
    sizes = (b - a)[moved]
    size = float(np.median(sizes))
    if not np.all(np.abs(sizes - size) <= _SAME_MOVE * np.maximum(abs(size), np.abs(a[moved]))):
        return UNNAMED
    text = f"shift {size:+.9g}"
    if moved.all():
        return text
    # Some rows are held. A cap explains them when each held row would pass it and no moved
    # row does; otherwise the policy also reads something else, such as a subgroup.
    cap = policy.cap if isinstance(policy, Shift) else None
    if cap is not None:
        limit = np.full(a.size, float(cast(float, cap)))
        text = f"{text} capped at {limit[0]:.9g}"
    elif upper is not None:
        limit = upper[rows]
        text = f"band-capped {text}"
    else:
        return UNNAMED
    # A support with no upper end on some rows gives an infinite limit there.
    slack = _SAME_MOVE * np.maximum(1.0, np.abs(np.where(np.isfinite(limit), limit, 0.0)))
    aimed = a + size
    explained = np.where(moved, aimed <= limit + slack, aimed >= limit - slack)
    return text if explained.all() else UNNAMED


def _node_text(policy: Any, data: Any, time: int) -> str:
    """What a policy does at one node of a panel."""
    if data.node_kind(time) != "continuous":
        return NATURAL_COURSE if is_identity_policy(policy) else UNNAMED
    rows = np.asarray(
        data.uncensored_through(time - 1) & data.event_free_through(time - 1), dtype=bool
    )
    dose = np.asarray(data.treatment, dtype=float)[:, time - 1]
    frame = lazy_frame(lambda: data.policy_frame(time))
    return _policy_text(policy, dose, frame, data.node_support(time), rows)


def _dose_text(policy: Any, data: Any) -> str:
    """What a policy does on a point-treatment fit."""
    if not data.is_continuous_treatment:
        return NATURAL_COURSE if is_identity_policy(policy) else UNNAMED
    return _policy_text(
        policy,
        np.asarray(data.treatment, dtype=float),
        lazy_frame(lambda: _covariate_frame(data)),
        data.treatment_support,
        recorded_dose_rows(data),
    )


# ---- regimes and working models -------------------------------------------------------------


def _density_text(table: FloatArray) -> str:
    """The treatment density of one regime, ``(n, K)``, when it is the same on every row."""
    if np.ptp(table, axis=0).max() > 1e-12:
        return UNNAMED
    return "density (" + ", ".join(f"{value:.9g}" for value in table[0]) + ")"


def _model_text(model: Any) -> str:
    """A working model that :meth:`cleverly.msm.MSM.linear` built, read from its fields."""
    from ..msm import MSM, _LinearDesign

    design = model.design
    # The exact type, as ``msm._design_kind`` tests it: a subclass can hold another design.
    if type(design) is not _LinearDesign or model.doses:
        return UNNAMED
    built = MSM.linear(modifiers=design.modifiers, interaction=design.interaction)
    if model.terms != built.terms:
        # A swapped name reports one coefficient under the name of another.
        return UNNAMED
    count = len(design.modifiers)
    return ", ".join(
        (
            "linear model",
            f"{count} modifier" if count == 1 else f"{count} modifiers",
            "interactions" if design.interaction else "no interactions",
            f"{model.link} link",
            "no projection weights" if model.weights is None else "projection weights",
        )
    )


# ---- the declared target --------------------------------------------------------------------


def declared_target(result: Any, estimand: str) -> str | None:
    """Say what the declared policy, plan or working model of an estimand does.

    Parameters
    ----------
    result : object
        A point-treatment, longitudinal or structural fit.
    estimand : str
        A reported parameter name.

    Returns
    -------
    str or None
        The text, with the two sides of a contrast in sorted order because swapping them
        changes only the sign. ``None`` when the estimand reads no declared policy, regime,
        plan or working model, such as ``"ate"`` or a blip coefficient, and :data:`UNNAMED`
        when cleverly cannot describe what it reads.
    """
    family = getattr(result, "assessment_family", None)
    if family == "structural":
        if parameter_stem(estimand) not in ("ey_regimen", "ate_regimen"):
            return None
        plans = _named(tuple(result.static_regimens), estimand.partition("[")[2][:-1])
        return UNNAMED if plans is None else _plans_text(plans, result.data)
    if family == "longitudinal":
        label = (result.parameter_index or {}).get(estimand, (None,))[0]
        if label is None:
            return UNNAMED if parameter_stem(estimand) == "msm" else None
        plans = _named(tuple(result.config.regimens), label)
        return UNNAMED if plans is None else _plans_text(plans, result.data)
    return _point_target(result, estimand)


def _point_target(result: Any, estimand: str) -> str | None:
    """:func:`declared_target` of a point-treatment fit."""
    estimator, data = result.estimator, result.data
    stem = parameter_stem(estimand)
    axis = str(getattr(result.config, "parameter_axis", "arm"))
    if axis == "arm" or stem in ("ey_learned_rule", "ey_optimal_rule"):
        return None
    if axis == "msm":
        return _model_text(estimator.msm)
    texts: dict[str, Callable[[], str]] = {}
    if axis in ("policy", "rr_tilt"):
        for policy in estimator.policies:
            texts[policy.name] = _bound(_dose_text, policy, data)
    elif axis in ("regime", "learned_rule"):
        regimes = result.nuisance.regimes
        for index, name in enumerate(regimes.names):
            texts[name] = _bound(_density_text, regimes.values[:, :, index])
    if axis == "learned_rule":
        # The learned rule itself has no fixed density: the text is its comparator's.
        record = result.extra["learned_rule"]
        rule = result.nuisance.regimes.names[0]
        texts[rule] = lambda: ""
        if record.natural_course is not None:
            texts[record.natural_course] = lambda: NATURAL_COURSE
    labels = tuple(texts)
    found = _matched(labels, estimand, f"{stem}[{{}}]", f"{stem}[{{}} vs {{}}]")
    if found is None:
        return UNNAMED
    return _joined(filter(None, (texts[labels[index]]() for index in found))) or None


def _bound(function: Callable[..., str], *arguments: Any) -> Callable[[], str]:
    return lambda: function(*arguments)


# ---- the settings ---------------------------------------------------------------------------


def _defaults(cls: type) -> Mapping[str, Any]:
    """The default of every constructor parameter of ``cls``."""
    return {
        name: parameter.default
        for name, parameter in inspect.signature(cls.__init__).parameters.items()  # type: ignore[misc]
    }


def looser_than(settings: Any, defaults: Mapping[str, Any], *, converged: bool) -> bool:
    """Whether a targeting walk can stop earlier than the default one.

    A tighter setting changes nothing, because the walk stops at the solution of the same
    equations. ``iterate``, ``step_search`` and ``step_bound`` choose the path to it, so they
    matter only on a walk that did not converge.

    Parameters
    ----------
    settings : object
        The holder of ``tol``, ``max_iter`` and ``stopping``.
    defaults : mapping
        The default of each of them.
    converged : bool
        Whether every walk of the fit converged.

    Returns
    -------
    bool
        ``True`` when the fit's targeting is looser than the default.
    """
    return bool(
        settings.tol > defaults["tol"]
        or settings.max_iter < defaults["max_iter"]
        or getattr(settings, "stopping", "relative") != "relative"
        or not converged
    )


def propensity_bounds(bounds: tuple[float, float]) -> str:
    """The text of a declared pair of propensity bounds.

    A declared pair is recorded whether or not it clips a fitted value, because the calibrated
    propensity and the rejected C-TMLE candidates read it too and the result does not keep them.

    Parameters
    ----------
    bounds : tuple of float
        The resolved pair.

    Returns
    -------
    str
        For example ``"propensity bounds (0.01, 0.99)"``.
    """
    lower, upper = bounds
    return f"propensity bounds ({lower:.9g}, {upper:.9g})"


def point_settings(result: Any) -> list[str]:
    """The settings of a point-treatment fit that no other axis holds.

    Parameters
    ----------
    result : TMLEResult
        The fit.

    Returns
    -------
    list of str
        One text per setting, in a fixed order, and empty for a fit at the defaults.
    """
    from ..estimators.ctmle import CTMLE
    from ..estimators.drtmle import DRTMLE

    estimator, config, data = result.estimator, result.config, result.data
    texts: list[str] = []
    spec = config.targeting_spec
    default = {item.name: item.default for item in fields(TargetingSpec)}
    if spec.targeting != default["targeting"]:
        texts.append(f"{str(spec.targeting).replace('_', '-')} targeting")
    if spec.fluctuation != default["fluctuation"]:
        texts.append(f"{spec.fluctuation} fluctuation")
    if spec.target_weights:
        texts.append("target weights")
    if spec.alpha != default["alpha"]:
        texts.append("prediction bounds")
    is_drtmle = isinstance(estimator, DRTMLE)
    # ``result.fluctuations`` holds the first split only.
    converged = all(
        step.converged for draw in result._repeats for step in draw.fluctuations.values()
    )
    if looser_than(spec, default, converged=converged) or (
        # A fit that leaves at the cap of the outer loop still reads as converged.
        is_drtmle
        and result.solved_corrections
        and estimator.max_outer < _defaults(DRTMLE)["max_outer"]
    ):
        texts.append("looser targeting")
    fitted = result.extra.get("drtmle") if is_drtmle else None
    if fitted is not None:
        guard = fitted.guard_in_force
        if fitted.arm_decision is not None and fitted.arm_decision.notice:
            texts.append(fitted.arm_decision.notice)
        elif guard != fitted.guard:
            texts.append("declared probabilities leave out equation (10)")
        texts.append(f"guard {' and '.join(guard)}" if guard else "no guard")
        if guard:
            texts.append(f"{fitted.reduction} reduction")
            texts.append(f"{fitted.reduced_crossfit} reduced regressions")
        if guard and estimator.update_order != _defaults(DRTMLE)["update_order"]:
            texts.append(f"{estimator.update_order} update order")
    if isinstance(estimator, CTMLE):
        texts.extend(_selection_settings(estimator, _defaults(CTMLE)))
    if not _is_auto(getattr(estimator, "g_bounds", "auto")):
        texts.append(propensity_bounds(config.g_bounds))
    if config.bounded_mechanisms and config.missingness_bound != _NUISANCE_BOUND:
        texts.append(f"nuisance bound {config.missingness_bound:.9g}")
    if config.screen_treatment:
        texts.append("treatment screening")
    if data.has_intermediate:
        texts.append("intermediate held")
    if data.has_strata:
        texts.append("baseline strata")
    if data.declares_estimated_weights:
        texts.append("estimated weights")
    if config.cv_evaluation:
        texts.append("cv evaluation")
    if config.outcome_by_arm:
        texts.append("outcome by arm")
    if not getattr(estimator, "calibrate_propensity", True) and _calibrates_variance_of(
        estimator, data
    ):
        texts.append("raw propensity curve")
    return texts


#: The default ``nuisance_bound`` of the point-treatment estimators.
_NUISANCE_BOUND: Final[float] = 0.01


def _is_auto(bounds: Any) -> bool:
    return isinstance(bounds, str) and bounds == "auto"


def _selection_settings(estimator: Any, defaults: Mapping[str, Any]) -> list[str]:
    """Each setting of a C-TMLE's selection that is not the default."""
    texts = []
    if estimator.loss != defaults["loss"]:
        texts.append(f"selection loss {estimator.loss}")
    if estimator.penalty != defaults["penalty"]:
        texts.append("no selection penalty")
    for name in ("selection_folds", "selection_inner_folds", "selection_estimand", "patience"):
        value = getattr(estimator, name)
        if value != defaults[name]:
            label = name.replace("_", " ")
            texts.append(
                f"{label if label.startswith('selection') else f'selection {label}'} {value}"
            )
    if estimator.selection_split is not None:
        texts.append("declared selection split")
    return texts


def continuous_survival_settings(result: Any) -> list[str]:
    """The settings of a continuous-time survival fit that no other axis holds.

    The number of target times is always recorded: the default cutoff ``1 / (sqrt(n) log n)``
    leaves two converged walks up to about ``1 / log n`` standard errors apart, and each walk
    stops where every time it targets is solved.

    Parameters
    ----------
    result : ContinuousSurvivalResult
        The fit.

    Returns
    -------
    list of str
        One text per setting, in a fixed order.
    """
    from ..survival.engine import ContinuousSurvivalTMLE

    estimator = result.estimator
    defaults = _defaults(ContinuousSurvivalTMLE)
    texts = []
    if (
        (estimator.tol is not None and estimator.tol > default_cutoff(int(result.n)))
        or estimator.max_iter < defaults["max_iter"]
        or not result.record.converged
    ):
        texts.append("looser targeting")
    if estimator.norm != defaults["norm"]:
        texts.append(f"{estimator.norm} norm")
    if estimator.step_size != defaults["step_size"]:
        texts.append(f"step size {estimator.step_size:.9g}")
    if estimator.tilt != defaults["tilt"]:
        texts.append(f"{estimator.tilt} tilt")
    if not _is_auto(estimator.g_bounds):
        texts.append(f"propensity bound {float(estimator.g_bounds):.9g}")
    times = len(result.horizons)
    texts.append(f"{times} target time" if times == 1 else f"{times} target times")
    if result.restricted_horizons:
        texts.append("restricted horizons")
    return texts
