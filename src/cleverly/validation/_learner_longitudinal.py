r"""The learner checks of a longitudinal TMLE fit (roadmap X130, Part C).

:mod:`cleverly.validation._learner_assessment` runs the checks and words the shared readings.
This module holds what a longitudinal fit needs on top: which role learners the share refits
wrap, the movement entries of the drift, the per-node calibration family, the history test of
every binary or categorical node mechanism, the per-node density coverage and ratio balance, the
cumulative-weight readings, and the refusals of the X130 Part C plan.

Every check reads the fitted pipeline per node. A finding is evidence of a problem in that
nuisance, not of a biased estimate: the remainders of LTMLE (Luedtke, Sofrygin, van der Laan and
Carone, arXiv 1705.02459v2, Lemma 1), SDR (Díaz, Williams, Hoffman and Schenck 2023, JASA,
Lemma 3 and Theorem 4) and IPSI (Kennedy 2019, JASA, Theorem 3 and appendix Lemmas 5 and 6) are
sums of products over nodes, except IPSI's squared propensity term. No check says that a
learner is adequate.
"""

from __future__ import annotations

import copy
import time as _time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Final, Literal

import numpy as np

__all__ = [
    "HISTORY_CANNOT_SHOW",
    "HISTORY_WARNING_SECONDS",
    "IPSI_CENSORED_LINE",
    "RC3_JOINT_LEARNER",
    "RC4_DIRECT_REPRESENTER",
    "RC5_WEIGHTED_HISTORY",
    "RC7_IPSI_WEIGHTS",
    "RC8_COLLABORATIVE_HISTORY",
    "RC10_NO_CONTINUOUS_NODE",
    "RC11_LADDER",
    "RC11_NOT_RUN",
    "RC11_NO_BEARING",
    "is_longitudinal",
]

# ------------------------------------------------------------------ refusal and reading texts

#: R-C3: drift, the overfit gap and the swaps on a Deep LTMLE joint learner.
RC3_JOINT_LEARNER: Final = (
    "Refused: the Deep LTMLE joint learner trains one network for every node and both "
    "mechanisms, so it has no per-role share to thin and no role to swap, and it runs only "
    "cross-fitted. The ladder refits the whole fit and runs; calibration reads the network's "
    "node predictions."
)

#: R-C4: every check that refits, on a direct Riesz representer.
RC4_DIRECT_REPRESENTER: Final = (
    "Refused: a direct representer is learned with no mechanism, and the representer's learner "
    "is not a role the share refits wrap; no derivation in X130 says what thinning it reads."
)

#: R-C5: the history test on a weighted fit.
RC5_WEIGHTED_HISTORY: Final = (
    "Refused: a weighted fit's mechanism describes the weighted law, and the test's null "
    "redraws each row's label from its fitted probability as one draw from the law the "
    "mechanism describes; no derivation here covers observation weights."
)

#: R-C7: the weight readings on an IPSI fit (an omission).
RC7_IPSI_WEIGHTS: Final = (
    "No weight reading: the incremental tilt's node factor is at most max(delta, 1/delta) by "
    "construction (Kennedy 2019), and g_bounds bounds the cumulative product of the remaining "
    "factors, censoring included, so the weight has every moment."
)

#: R-C8: the history test on SurvivalCTMLE (an omission).
RC8_COLLABORATIVE_HISTORY: Final = (
    "No history test: the collaborative fit's treatment and censoring models are main-term "
    "candidates the estimator selects and fits itself, so they are parts of the estimator, not "
    "learners you chose."
)

#: R-C10: a density check requested on a fit with no continuous node (Part B's R-B8 text).
RC10_NO_CONTINUOUS_NODE: Final = (
    "Refused: every node is arm-coded, so each node's mechanism is a probability per arm, which "
    "the calibration check and the history test read; the density checks read a fitted node "
    "density or ratio."
)

#: R-C11: drift, the overfit gap and the swaps on an uncensored end-of-study IPSI fit at
#: delta = 1.
RC11_NOT_RUN: Final = (
    "Not run: on this fit the incremental estimate at delta = 1 is the sample mean of the "
    "outcome (no unit is censored), and its influence function reads no nuisance "
    "(Kennedy 2019, Theorem 2), so a refit of the learners cannot move it."
)

#: R-C11: the line calibration and the history test carry there.
RC11_NO_BEARING: Final = (
    "These readings describe the fitted nuisances; on this fit at delta = 1 they have no "
    "bearing on the estimate."
)

#: R-C11: the line the ladder carries there.
RC11_LADDER: Final = (
    "At delta = 1 with no censored unit this reads the standard error of a mean of the "
    "outcome, which reads no nuisance."
)

#: The line every check carries on a censored IPSI fit at delta = 1.
IPSI_CENSORED_LINE: Final = (
    "At delta = 1 the estimate is an augmented inverse-censoring-weighted mean: the censoring "
    "mechanism (when estimated) and the outcome regressions enter it, and the propensity "
    "enters only through the regressions' average over its levels."
)

#: The line the history test carries on an IPSI fit with some tilt away from 1.
IPSI_HISTORY_LINE: Final = (
    "On an incremental fit the propensity's own error enters the remainder squared and through "
    "products across nodes (Kennedy 2019, Theorem 3, assumption 4), so this test reads the "
    "nuisance whose rate that assumption constrains."
)

#: The markov_order line of the history test's default window.
MARKOV_WINDOW_LINE: Final = (
    "Under the declared markov_order this test reads your learner given that restriction; it "
    "does not test the restriction."
)

#: The markov_order line of history_basis="full".
MARKOV_FULL_LINE: Final = (
    "history_basis='full' reads the full history although the data declare a markov_order, so "
    "a flag may mean that the declared restriction fails."
)

#: What the history test cannot show (plan sec. 2.4).
HISTORY_CANNOT_SHOW: Final = (
    "A mechanism can go unflagged and still be wrong in a direction this basis cannot see, "
    "such as an interaction of history columns. A cross-fitted parametric mechanism reads "
    "conservatively here and cannot be flagged in the directions its own model spans. A "
    "learned mechanism never meets the null exactly: at a large n almost any learned mechanism "
    "is flagged, and at a small n a poor one may go unflagged. A flag says the node's mechanism "
    "is miscalibrated given the history by more than this n can hide. Whether that moves the "
    "estimate depends on the regressions as well, except for an incremental fit's squared "
    "propensity term; drift and the swaps read the estimate's response."
)

#: The carry-over sentence of every sequential-regression slope (plan sec. 2.3).
CARRY_OVER_LINE: Final = (
    "A slope flag at node t can come from overfitting at a later node; read the later nodes' "
    "slopes first."
)

#: The conservative direction of a cross-fitted parametric slope (plan sec. 2.3).
CROSS_FIT_SLOPE_LINE: Final = (
    "For a cross-fitted parametric regression the other folds' score equations make the "
    "stitched residuals nearly orthogonal to its regressors, so its slope reads attenuated and "
    "its standard error too wide: a correct parametric recursion is flagged far less often "
    "than the nominal rate."
)

#: The measured text of an LTMLE sequential-regression slope.
LTMLE_SLOPE_MEASURED: Final = (
    "regression step[t]: the calibration slope of node t's regression against its own fold's "
    "composed target: one regression step. The error that enters the remainder at node t is "
    "the node's total error, which also carries every later node's error through the target "
    "(Luedtke et al., Lemma 1); this slope does not read that total."
)

#: The measured text of an SDR sequential-regression slope.
SDR_SLOPE_MEASURED: Final = (
    "regression[t]: the calibration slope of node t's regression against its estimated "
    "pseudo-outcome: the regression's own error, the outcome factor of the rate condition "
    "(Díaz et al. 2023, Lemma 3 and Theorem 4)."
)

#: The measured text of an IPSI sequential-regression slope.
IPSI_SLOPE_MEASURED: Final = (
    "regression[t]: the calibration slope of node t's regression against its estimated next "
    "stage: the regression's own error, the term m*_t - mbar_t of Kennedy (2019), Lemma 5."
)

#: The cumulative-ratio Hill reading, with ``{node}``, ``{index}`` and ``{theorem}`` filled.
CUMULATIVE_HILL: Final = (
    "The cumulative ratio's estimated tail index at node {node} is {index}. The fit's interval "
    "assumes ratios bounded by one constant (Díaz et al. 2023, {theorem}). A low estimate says "
    "the largest cumulative ratios dominate; at this panel length, a product of ratios with "
    "every moment finite reads below 2.5 at the rate the documentation gives."
)

#: The bound of a history check's whole call, in seconds, above which ``learners()`` warns
#: before the first node runs.
HISTORY_WARNING_SECONDS: Final = 600.0

#: The roles the share refits wrap on a longitudinal fit, with the task each is resolved for
#: (``None``: the outcome's family decides).
_ROLES: Final[tuple[tuple[str, str | None], ...]] = (
    ("outcome_learner", None),
    ("treatment_learner", "classification"),
    ("censoring_learner", "classification"),
    ("competing_learner", "classification"),
)

#: The swap roles, by the short names ``alternatives=`` takes.
SWAP_ROLES: Final = ("outcome", "pseudo", "treatment", "censoring", "competing")


def is_longitudinal(result: Any) -> bool:
    """Whether ``result`` is a longitudinal fit the Part C checks read.

    Parameters
    ----------
    result : Any
        A fitted result.

    Returns
    -------
    bool
        ``True`` on the longitudinal family.
    """
    return str(getattr(result, "assessment_family", "point")) == "longitudinal"


def method(result: Any) -> str:
    """The fit's ``config.estimator``: ``"tmle"``, ``"sdr"``, ``"ipsi"`` or ``"riesz_tmle"``."""
    return str(getattr(getattr(result, "config", None), "estimator", "tmle"))


def variant(result: Any) -> str:
    """The estimator class's name, such as ``"LTMLE"`` or ``"SurvivalCTMLE"``."""
    return type(getattr(result, "estimator", None)).__name__


def in_sample(result: Any) -> bool:
    """Whether the fit's nuisances were fitted in sample (one fold)."""
    return int(result.folds.n_folds) <= 1


def slope_label(result: Any) -> str:
    """``"regression step"`` on an LTMLE fit, ``"regression"`` on an SDR or IPSI fit."""
    return "regression" if method(result) in ("sdr", "ipsi") else "regression step"


def slope_measured(result: Any) -> str:
    """The measured text of the fit's sequential-regression slopes (plan sec. 2.3, S1)."""
    kind = method(result)
    if kind == "sdr":
        return SDR_SLOPE_MEASURED
    if kind == "ipsi":
        return IPSI_SLOPE_MEASURED
    return LTMLE_SLOPE_MEASURED


# ------------------------------------------------------------------ IPSI at delta = 1


def _ipsi_deltas(result: Any, estimand: str) -> tuple[float, ...]:
    regimens = getattr(result.estimator, "regimens", None) or {}
    key = (getattr(result, "parameter_keys", None) or {}).get(estimand)
    if key is not None:
        names = [name for name in (key.regimen, key.reference) if name is not None]
    else:
        # An estimator's own fit carries no study keys: its parameter index records the
        # regimen label, or the composed "<label> vs <reference>" of a contrast.
        indexed = (getattr(result, "parameter_index", None) or {}).get(estimand)
        if indexed is None:
            return ()
        from ..longitudinal._target_descriptors import _regimen_roles

        roles = _regimen_roles(
            (plan.label for plan in result.config.regimens), result.config.reference
        )
        names = list(roles[result.estimates[estimand].scale, indexed[0]])
    found = []
    for name in names:
        entry = regimens.get(name) if isinstance(regimens, Mapping) else None
        delta = getattr(entry, "delta", None)
        if delta is not None:
            found.append(float(delta))
    return tuple(found)


def _anyone_leaves(result: Any) -> bool:
    """Whether some unit is censored or removed by a competing event (R-C11's condition)."""
    data, mechanism = result.data, result.mechanism
    nodes = range(1, int(data.n_times) + 1)
    if data.censoring_names and not all(t in mechanism.no_censoring_nodes for t in nodes):
        return True
    return bool(getattr(data, "eliminated", False)) and not all(
        t in mechanism.no_competing_nodes for t in nodes
    )


def ipsi_delta_one(result: Any, estimand: str) -> Literal["uncensored", "censored"] | None:
    """Where the estimand sits at ``delta = 1`` on an IPSI fit, or ``None``.

    ``"uncensored"`` is R-C11's case: a fit whose every tilt of the estimand is 1 and on which
    no unit is censored or removed by a competing event, so the estimate is the sample mean of
    the outcome (on a survival fit, of the event indicator at the horizon: units that leave
    the risk set through the event keep their indicator, and the transform telescopes to it,
    which the unit tests check row by row). ``"censored"`` is every other fit at
    ``delta = 1``: a censored unit, or a known censoring node (units are still censored there).

    Parameters
    ----------
    result : LongitudinalResult
        The fit.
    estimand : str
        The reported alias.

    Returns
    -------
    {"uncensored", "censored"} or None
        ``None`` off IPSI or when some tilt differs from 1.
    """
    if method(result) != "ipsi":
        return None
    deltas = _ipsi_deltas(result, estimand)
    if not deltas or any(delta != 1.0 for delta in deltas):
        return None
    if _anyone_leaves(result):
        return "censored"
    return "uncensored"


def default_estimand(result: Any) -> str:
    """The first reported parameter; on IPSI the first whose tilt is not all at 1."""
    aliases = list(result.estimates)
    if method(result) == "ipsi":
        for alias in aliases:
            deltas = _ipsi_deltas(result, alias)
            if deltas and any(delta != 1.0 for delta in deltas):
                return alias
    return aliases[0]


# ------------------------------------------------------------------ refit checks: refusals


def learned_regimen_text(result: Any) -> str | None:
    """R-C6 for a learned regimen: the estimator's own refusal text, or ``None``."""
    from ..longitudinal.learned import learned_regimen_refusal

    refusal = learned_regimen_refusal(result, "a refit")
    return None if refusal is None else refusal.message()


def refit_refusal(result: Any, name: str, estimand: str) -> str | None:
    """The reading of a refit check this fit refuses as a status, or ``None``.

    Parameters
    ----------
    result : LongitudinalResult
        The fit.
    name : str
        ``"overfit_gap"``, ``"drift"``, ``"swaps"`` or ``"subsample"``.
    estimand : str
        The reported alias.

    Returns
    -------
    str or None
        R-C4 (a direct representer, every refit check), R-C3 (a joint learner: drift, the gap
        and the swaps), R-C6 (a learned regimen), R-C11 (an uncensored IPSI fit at
        ``delta = 1``: drift, the gap and the swaps), or ``None``.
    """
    from ..riesz.assessment import strategy

    if strategy(result) == "direct":
        return RC4_DIRECT_REPRESENTER
    if name == "subsample":
        return None
    if getattr(result.estimator, "joint_learner", None) is not None:
        return RC3_JOINT_LEARNER
    learned = learned_regimen_text(result)
    if learned is not None:
        return f"Refused before any refit: {learned}"
    if ipsi_delta_one(result, estimand) == "uncensored":
        return RC11_NOT_RUN
    return None


def preflight(estimator: Any, data: Any) -> str | None:
    """The estimator's refusal of ``data`` before its first learner, or ``None`` (R-C6).

    Runs the planned-fit preview, which raises what the fit would raise before any learner
    and fits nothing.
    """
    from ..exceptions import CleverlyError

    scale = getattr(estimator, "_refuse_unbounded_cross_fitted_scale", None)
    try:
        if scale is not None:
            scale(data)
        planned = getattr(estimator, "_planned_fits", None)
        if planned is not None:
            planned(data)
    except (CleverlyError, ValueError) as error:
        return str(error)
    return None


# ------------------------------------------------------------------ share refits


def fits_pseudo_regression(result: Any) -> bool:
    """Whether the fit's estimator fits a pseudo-outcome regression (the H6 predicate)."""
    predicate = getattr(result.estimator, "_fits_pseudo_regression", None)
    return True if predicate is None else bool(predicate(result.data))


def shared_estimator(result: Any, share: float, seed: int) -> Any:
    """A copy of the fit's estimator whose role learners train on ``share`` of their units.

    Every role learner is wrapped with one seed, so every fit of one refit (each node, role,
    fold and pooled or long-format fit) keeps the same units: the engine passes ``units``, the
    panel unit of each training record, and :class:`~cleverly.learners._training_share
    ._TrainingShare` keeps a unit ``u`` with ``keys[u] < share``. An unset censoring learner
    falls back to the wrapped treatment learner, and an unset competing learner to the
    censoring learner. A set ``pseudo_learner`` is wrapped as it is; an unset one is resolved
    from the outcome learner and wrapped only where the estimator fits a pseudo regression
    (X130 Part C plan, sec. 2.2).
    """
    from ..learners._training_share import _TrainingShare
    from ..learners.super_learner import resolve_learner
    from .refute import _bandless

    estimator = copy.copy(_bandless(result))
    folds = int(getattr(estimator, "learner_folds", 5))
    outcome_task = "classification" if result.data.family == "binomial" else "regression"
    pseudo_spec = getattr(estimator, "pseudo_learner", None)
    outcome_spec = getattr(estimator, "outcome_learner", None)
    if hasattr(estimator, "pseudo_learner") and (
        pseudo_spec is not None or fits_pseudo_regression(result)
    ):
        # The estimator's own resolution, so SDR's unclipped default stays unclipped.
        own = getattr(estimator, "_pseudo_learner", None)
        resolved = (
            own(None)
            if own is not None
            else resolve_learner(
                pseudo_spec, task="regression", n_folds=folds, fallback=outcome_spec
            )
        )
        estimator.pseudo_learner = _TrainingShare(
            resolved, share=share, seed=seed, classification=False
        )
    for attr, task in _ROLES:
        if not hasattr(estimator, attr):
            continue
        spec = getattr(estimator, attr)
        if spec is None and attr in ("censoring_learner", "competing_learner"):
            continue
        role_task = outcome_task if task is None else task
        resolved = resolve_learner(spec, task=role_task, n_folds=folds)  # type: ignore[arg-type]
        setattr(
            estimator,
            attr,
            _TrainingShare(
                resolved, share=share, seed=seed, classification=role_task == "classification"
            ),
        )
    return estimator


def drift_lines(result: Any, thinned: Sequence[bool]) -> list[str]:
    """The drift's longitudinal detail lines: thinning, and what the variants rerun."""
    from ._learner_families import design_thinning

    if design_thinning(result.data) is not None:
        # A replicate panel thins by the design's fixed-count rule, not by Bernoulli keys.
        lines = [
            "Every learner fit of a share refit (each node, role and fold, and every pooled or "
            "long-format fit) drew one global set of whole PSUs, floor(f n_s) of each design "
            "stratum, so a node's regression and the later node's regression that composed its "
            "target train on the same units."
        ]
    else:
        lines = [
            "Every learner fit of a share refit (each node, role and fold, and every pooled or "
            "long-format fit) drew whole panel units (whole clusters on a clustered fit), each "
            "kept with probability f, so a node's regression and the later node's regression that "
            "composed its target train on the same units"
            + (
                f"; {sum(thinned)} of {len(thinned)} share fits were padded to keep a class."
                if any(thinned)
                else "."
            )
        ]
    name = variant(result)
    if name == "SurvivalCTMLE":
        lines.append(
            "SurvivalCTMLE: the share applies to the outcome learner; the collaborative "
            "selection of the in-house treatment and censoring candidates reruns on all rows, "
            "so the drift includes its response. Every reading is in units of the fit's "
            "plugin_std_error, a diagnostic: the collaborative estimate reports no standard "
            "error."
        )
    elif name == "SurvivalDRTMLE" and result.drift is not None:
        lines.append(
            "SurvivalDRTMLE: the share applies to the user learners; the in-house kernel "
            "regressions of the drift correction rerun on all rows and are not shrunk, so the "
            "drift includes their response."
        )
    lines.extend(line for line in stagewise_lines(result) if not line.startswith("The stagewise"))
    if hasattr(result.estimator, "pseudo_learner") and not fits_pseudo_regression(result):
        lines.append(
            "This hazard fit regresses no pseudo-outcome, so no pseudo learner was wrapped; the "
            "wrapped outcome learner fits every hazard."
        )
    return lines


def _log_positive(values: Any, rows: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=float).reshape(-1)
    out = np.full(array.shape, np.nan)
    keep = rows & (array > 0)
    out[keep] = np.log(array[keep])
    return out


def _at_risk(data: Any, time: int) -> np.ndarray:
    masks = data.regimen_masks(data.treatment)
    return np.asarray(masks.uncensored[:, time - 1] & masks.event_free[:, time - 1], dtype=bool) & (
        np.asarray(data.weights, dtype=float) > 0
    )


def predictions(result: Any) -> dict[str, np.ndarray]:
    """The movement entries of a longitudinal fit, ``NaN`` off the rows each is defined on.

    Each node's log mechanism at the observed treatment, the log retention and competing
    factors, each regimen's node regressions on their training rows, the log ratio at a
    policy node, and the log cumulative weight per regimen at its last node read before
    ``g_bounds`` (``RegimenFit.cumulative_unbounded``).
    """
    data, mechanism = result.data, result.mechanism
    found: dict[str, np.ndarray] = {}
    n = int(data.n)
    for t in range(1, int(data.n_times) + 1):
        rows = _at_risk(data, t)
        if t <= len(mechanism.treatment_observed) and data.node_kind(t) == "categorical":
            probabilities = np.asarray(mechanism.treatment_observed[t - 1], dtype=float)
            # A held, known or supplied node can store no column (``(n, 0)``): nothing to read.
            if probabilities.ndim == 2 and probabilities.shape[0] == n and probabilities.shape[1]:
                codes = np.nan_to_num(data.node_codes(t), nan=0.0).astype(np.int64)
                codes = np.clip(codes, 0, probabilities.shape[1] - 1)
                found[f"log g[t={t}]"] = _log_positive(probabilities[np.arange(n), codes], rows)
        if t <= len(mechanism.censoring_observed):
            found[f"log retention[t={t}]"] = _log_positive(
                mechanism.censoring_observed[t - 1], rows
            )
        if t <= len(mechanism.competing_observed):
            found[f"log competing[t={t}]"] = _log_positive(
                mechanism.competing_observed[t - 1], rows
            )
    for label, numerators in mechanism.policy_numerators.items():
        for t in numerators:
            if data.node_kind(t) != "categorical":
                found[f"log ratio[{label}, t={t}]"] = _log_positive(
                    node_ratio(result, label, t), _at_risk(data, t)
                )
    for fit in result.fits.values():
        label = fit.regimen.label + (f", cause={fit.cause}" if fit.cause is not None else "")
        if data.reports_curve:
            label += f", horizon={fit.horizon}"
        for step in fit.steps:
            values = np.full(n, np.nan)
            mask = np.asarray(step.trained_on, dtype=bool)
            values[mask] = np.asarray(step.initial, dtype=float)[mask]
            found[f"regression[{label}, t={step.time}]"] = values
        unbounded = np.asarray(fit.cumulative_unbounded, dtype=float)
        if unbounded.ndim == 2 and fit.steps:
            last = max(fit.steps, key=lambda step: step.time)
            followers = np.asarray(last.trained_on, dtype=bool)
            column = unbounded[:, min(last.time, unbounded.shape[1]) - 1]
            weight = np.full(n, np.nan)
            keep = followers & (column > 0)
            weight[keep] = -np.log(column[keep])
            found[f"log cumulative weight[{label}]"] = weight
    return found


def stagewise_lines(result: Any) -> list[str]:
    """Per regimen, the node with the smallest effective sample size and the largest share
    bounded by ``g_bounds`` (plan sec. 2.6, item 1), or R-C7 on an IPSI fit."""
    if method(result) == "ipsi":
        return [RC7_IPSI_WEIGHTS]
    lower = float((getattr(result.config, "g_bounds", None) or (0.0, 1.0))[0])
    lines = []
    for fit in result.fits.values():
        if fit.cause is not None or (
            result.data.reports_curve
            and fit.horizon != max(f.horizon for f in result.fits.values())
        ):
            continue
        unbounded = np.asarray(fit.cumulative_unbounded, dtype=float)
        if unbounded.ndim != 2:
            continue
        worst_ess: tuple[float, int] | None = None
        worst_share: tuple[float, int] | None = None
        for step in fit.steps:
            followers = np.asarray(step.trained_on, dtype=bool)
            if not followers.any():
                continue
            column = unbounded[followers, min(step.time, unbounded.shape[1]) - 1]
            weights = 1.0 / np.maximum(column, lower if lower > 0 else 1e-300)
            ess = float(weights.sum() ** 2 / np.sum(weights**2)) if weights.size else 0.0
            share = float(np.mean(column < lower)) if lower > 0 else 0.0
            if worst_ess is None or ess < worst_ess[0]:
                worst_ess = (ess, step.time)
            if worst_share is None or share > worst_share[0]:
                worst_share = (share, step.time)
        if worst_ess is None or worst_share is None:
            continue
        lines.append(
            f"{fit.regimen.label}: smallest effective sample size {worst_ess[0]:.1f} at node "
            f"{worst_ess[1]}; largest share of followers bounded by g_bounds {worst_share[0]:.3f} "
            f"at node {worst_share[1]}."
        )
    if lines:
        lines.append(
            "The stagewise diagnostics (diagnostics.stagewise()) give every node. Truncation "
            "bias is the estimator setting's, and no learner check reads it."
        )
    return lines


# ------------------------------------------------------------------ calibration


def calibration_reports(result: Any, report: Any = None) -> tuple[list[Any], list[str]]:
    """The tested reports of the longitudinal calibration family, and their display names.

    Every mechanism report with a tested slope (treatment, censoring, competing, hazard and a
    binary end outcome), every sequential regression with a tested slope (cross-fitted fits
    only, against the fold's own composed target), and one one-vs-rest report per
    non-reference level at a node with more than two levels. ``report`` is the fit's
    :class:`~cleverly.validation.longitudinal.LongitudinalNuisanceDiagnostics` when the caller
    holds it.
    """
    from .longitudinal import _longitudinal_nuisances
    from .nuisance import _binary_report

    if in_sample(result):
        return [], []
    if report is None:
        report = _longitudinal_nuisances(result)
    label = slope_label(result)
    tested: list[Any] = []
    names: list[str] = []
    for row in report.rows:
        model = row.model
        if model is None:
            continue
        slope = model.metrics.get("calibration_slope", float("nan"))
        se = model.metrics.get("calibration_slope_se", float("nan"))
        if not (np.isfinite(slope) and np.isfinite(se)):
            continue
        tested.append(model)
        if row.role in ("outcome", "pseudo_outcome") and model.kind == "conditional mean":
            names.append(model.name.replace(f"{row.role}[", f"{label}[", 1))
        else:
            names.append(model.name)
    data, mechanism = result.data, result.mechanism
    for t in range(1, int(data.n_times) + 1):
        if data.is_held_node(t) or t in mechanism.known_treatment_nodes:
            continue
        if data.node_kind(t) != "categorical":
            continue
        probabilities = np.asarray(mechanism.treatment_observed[t - 1], dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[1] <= 2:
            continue
        rows = _at_risk(data, t)
        codes = np.nan_to_num(data.node_codes(t), nan=0.0).astype(np.int64)
        for level in range(1, probabilities.shape[1]):
            model = _binary_report(
                f"treatment[t={t}, level={level}]",
                probabilities[:, level],
                (codes == level).astype(float),
                data.weights,
                (),
                mask=rows,
                folds=result.folds.assignment,
                cluster=data.cluster,
            )
            if np.isfinite(model.metrics.get("calibration_slope", float("nan"))) and np.isfinite(
                model.metrics.get("calibration_slope_se", float("nan"))
            ):
                tested.append(model)
                names.append(model.name)
    return tested, names


def calibration_lines(result: Any, estimand: str) -> list[str]:
    """The longitudinal sentences the calibration reading adds."""
    lines = [slope_measured(result), CARRY_OVER_LINE, CROSS_FIT_SLOPE_LINE]
    if method(result) == "ipsi":
        lines.append(
            "On an incremental fit the propensity's own error enters the remainder squared and "
            "through products across nodes (Kennedy 2019, Theorem 3, assumption 4)."
        )
    lines.extend(ipsi_lines(result, estimand))
    return lines


def ipsi_lines(result: Any, estimand: str) -> list[str]:
    """R-C11's no-bearing line, or the censored line at ``delta = 1``, or nothing."""
    case = ipsi_delta_one(result, estimand)
    if case == "uncensored":
        return [RC11_NO_BEARING]
    if case == "censored":
        return [IPSI_CENSORED_LINE]
    return []


# ------------------------------------------------------------------ the history test


@dataclass(frozen=True)
class NodeModel:
    """One binary or categorical node mechanism the history test reads, or its omission."""

    name: str
    role: str
    time: int
    rows: np.ndarray
    labels: np.ndarray | None = None
    probabilities: np.ndarray | None = None
    x: np.ndarray | None = None
    omission: str | None = None


def _window(data: Any, time: int, include_current: bool, basis: Any) -> np.ndarray:
    if basis == "full":
        return np.asarray(data.full_history_design(time, include_current=include_current))
    return np.asarray(data.history_design(time, include_current=include_current))


#: The omission of a mixed node's categorical factor on the classifier route.
MIXED_CLASSIFIER_OMISSION: Final = (
    "mixed node on the classifier route: its categorical factor sits inside the stacked "
    "classifier's ratio, so no fitted factor exists to test"
)

#: The omission of a mixed node with no categorical component (one observed cell).
MIXED_ONE_CELL_OMISSION: Final = "mixed node with one observed cell: no categorical factor"


def _mixed_factor(result: Any, time: int, rows: np.ndarray, name: str, basis: Any) -> NodeModel:
    """The categorical factor ``g_C(c | H_t)`` of mixed node ``time``, or its omission.

    On the density route the node's law factors by the chain rule, and its categorical factor
    is one multinomial over the observed cells of its categorical components, sorted, fitted
    out of fold on :meth:`history_design` (``_mixed_node_density``). It is a categorical node
    mechanism of its own, so the history test reads it as one; the doses' factors are the
    density checks'. The classifier route fits no such factor. Every row at risk defines
    the fitted column order. Only the positive-weight subset in ``rows`` enters the check.
    """
    data, mechanism = result.data, result.mechanism
    probabilities = np.asarray(mechanism.treatment_observed[time - 1], dtype=float)
    if probabilities.ndim != 2 or probabilities.shape[1] == 0:
        return NodeModel(name, "treatment", time, rows, omission=MIXED_CLASSIFIER_OMISSION)
    components = data.node_components(time)
    categorical = [i for i, component in enumerate(components) if not component.continuous]
    values = np.asarray(data.node_values(time), dtype=float)
    codes = np.nan_to_num(values[:, categorical], nan=0.0).astype(np.int64)
    masks = data.regimen_masks(data.treatment)
    at_risk = masks.uncensored[:, time - 1] & masks.event_free[:, time - 1]
    cells = sorted({tuple(int(v) for v in row) for row in codes[at_risk]})
    if not categorical or len(cells) < 2:
        return NodeModel(name, "treatment", time, rows, omission=MIXED_ONE_CELL_OMISSION)
    if len(cells) != probabilities.shape[1]:
        raise AssertionError(
            f"mixed node {time}: {len(cells)} observed cells but {probabilities.shape[1]} "
            "fitted cell probabilities"
        )
    lookup = {cell: index for index, cell in enumerate(cells)}
    labels = np.array([lookup.get(tuple(int(v) for v in row), 0) for row in codes], dtype=np.int64)
    return NodeModel(
        name,
        "treatment",
        time,
        rows,
        labels,
        probabilities,
        _window(data, time, False, basis),
    )


def node_ratio(result: Any, label: str, time: int) -> np.ndarray:
    """The policy's whole density ratio ``r_t = g^d_t / g_t`` at a continuous or mixed node.

    ``policy_numerators`` holds the whole ratio at a continuous node and at a mixed node on the
    classifier route. At a mixed node on the density route it holds
    ``g^d / prod_k g_k`` and the fit puts the categorical factor ``g_C(C_t | H_t)`` into the
    bounded running denominator, so the ratio divides by ``g_C`` at the observed cell.
    """
    data, mechanism = result.data, result.mechanism
    numerator = np.asarray(mechanism.policy_numerators[label][time], dtype=float)
    if data.node_kind(time) != "mixed":
        return numerator
    rows = _at_risk(data, time)
    factor = _mixed_factor(result, time, rows, "", None)
    if factor.probabilities is None or factor.labels is None:
        # The classifier route's numerator is the whole ratio; one observed cell has g_C = 1.
        return numerator
    g_cell = factor.probabilities[np.arange(data.n), factor.labels]
    return np.where(rows, numerator / np.where(rows, g_cell, 1.0), 0.0)


def node_models(result: Any, basis: Any = None) -> list[NodeModel]:
    """Every node mechanism the history test reads, with its rows, labels and probabilities.

    Known, held, uncensored, continuous and constant-target nodes come back with their
    omission text.
    """
    data, mechanism = result.data, result.mechanism
    found: list[NodeModel] = []
    for t in range(1, int(data.n_times) + 1):
        rows = _at_risk(data, t)
        name = f"treatment[t={t}]"
        if data.is_held_node(t):
            found.append(NodeModel(name, "treatment", t, rows, omission="held decision"))
        elif t in mechanism.known_treatment_nodes:
            found.append(NodeModel(name, "treatment", t, rows, omission="known mechanism"))
        elif data.node_kind(t) == "continuous":
            found.append(
                NodeModel(name, "treatment", t, rows, omission="continuous node (density checks)")
            )
        elif data.node_kind(t) == "mixed":
            found.append(_mixed_factor(result, t, rows, name, basis))
        else:
            probabilities = np.asarray(mechanism.treatment_observed[t - 1], dtype=float)
            codes = np.nan_to_num(data.node_codes(t), nan=0.0).astype(np.int64)
            found.append(
                NodeModel(
                    name,
                    "treatment",
                    t,
                    rows,
                    codes,
                    probabilities,
                    _window(data, t, False, basis),
                )
            )
        if data.censoring_names:
            cname = f"censoring[t={t}]"
            if t in mechanism.no_censoring_nodes:
                found.append(NodeModel(cname, "censoring", t, rows, omission="no censored unit"))
            elif t in mechanism.known_censoring_nodes:
                found.append(NodeModel(cname, "censoring", t, rows, omission="known retention"))
            elif t <= len(mechanism.censoring_observed):
                alone = mechanism.censoring_factor_observed
                retention = np.asarray(
                    alone[t - 1] if alone else mechanism.censoring_observed[t - 1], dtype=float
                )
                labels = np.asarray(data.censoring_target[:, t - 1], dtype=float)
                found.append(
                    NodeModel(
                        cname,
                        "censoring",
                        t,
                        rows,
                        np.nan_to_num(labels, nan=0.0).astype(np.int64),
                        np.column_stack([1.0 - retention, retention]),
                        _window(data, t, True, basis),
                    )
                )
        if getattr(data, "eliminated", False) and data.retained is not None:
            kname = f"competing[t={t}]"
            passed = rows & np.asarray(data.retained[:, t - 1], dtype=bool)
            if t in mechanism.no_competing_nodes:
                found.append(
                    NodeModel(kname, "competing", t, passed, omission="no eliminated event")
                )
            elif t <= len(mechanism.competing_observed):
                stayed = np.asarray(mechanism.competing_observed[t - 1], dtype=float)
                labels = np.nan_to_num(np.asarray(data.uncensored[:, t - 1], dtype=float))
                found.append(
                    NodeModel(
                        kname,
                        "competing",
                        t,
                        passed,
                        labels.astype(np.int64),
                        np.column_stack([1.0 - stayed, stayed]),
                        _window(data, t, True, basis),
                    )
                )
    out = []
    for model in found:
        if model.omission is None and model.labels is not None:
            seen = np.unique(model.labels[model.rows])
            if seen.size < 2:
                model = NodeModel(
                    model.name, model.role, model.time, model.rows, omission="constant target"
                )
        out.append(model)
    return out


_RATE: dict[str, float] = {}

#: The least wall time each rate is measured over.  A burst of a few milliseconds fits inside one
#: period of a CPU quota (CFS, 100 ms) and runs unthrottled, while a history test of seconds is
#: throttled to the quota: a rate timed on such a burst overstated the throughput the call got on
#: a quota-limited CI runner, and the bound fell 10 to 30% short of the call.
#: In a fresh process, the default basis needs four windows (at least a second).
#: A callable basis supplies its own elapsed time, leaving three windows.
#: A block runs to completion even when it takes longer than the window.
RATE_WINDOW_SECONDS: Final = 0.25


def _sustained(step: Callable[[], object], work: float, least: int) -> float:
    """Units of ``work`` per second of ``step``, run at least ``least`` times and for at least
    :data:`RATE_WINDOW_SECONDS` of wall time."""
    runs = 0
    start = _time.perf_counter()
    while True:
        step()
        runs += 1
        elapsed = _time.perf_counter() - start
        if runs >= least and elapsed >= RATE_WINDOW_SECONDS:
            return runs * work / max(elapsed, 1e-6)


def _history_rates() -> None:
    """Time label generation and projection separately in the history test's block order.

    Pair the phases until one has a full window. Then finish each short measurement
    independently so a slow matrix multiply cannot dominate every draw. Each phase
    targets at least five blocks unless it has already used two windows.
    """
    if "draw" in _RATE and "rate" in _RATE:
        return

    from ._density_checks import BLOCK_ROWS, HISTORY_CHUNK, Projection, _redraw_rows

    rows, width, columns = BLOCK_ROWS, HISTORY_CHUNK, 33
    rng = np.random.default_rng(0)
    # Only the layout and dense products matter here. No factorization is timed.
    projected = Projection(
        q=rng.normal(size=(2 * rows, columns)),
        bounds=((0, rows), (rows, 2 * rows)),
        weights=tuple(rng.normal(size=(columns, columns)) for _ in range(2)),
        singular=np.ones(columns),
        vt=np.eye(columns),
        ones=np.zeros(columns),
        residual=0.0,
    )
    p = np.full((2 * rows, 2), 0.5)
    cumulative = np.cumsum(p, axis=1)
    draw_seconds = project_seconds = 0.0
    draws = projections = 0

    def needed(seconds: float, blocks: int) -> bool:
        return seconds < RATE_WINDOW_SECONDS or (blocks < 5 and seconds < 2 * RATE_WINDOW_SECONDS)

    def chunk() -> None:
        # As in history_test, the previous sample and residual stay live through
        # the next assignments within this chunk and are released on return.
        nonlocal draws, projections, draw_seconds, project_seconds
        sums = np.zeros((1, columns, width))
        for block, (start, stop) in enumerate(projected.bounds):
            paired = max(draw_seconds, project_seconds) < RATE_WINDOW_SECONDS
            before = _time.perf_counter()
            sample = _redraw_rows(cumulative, rng, width, start, stop)
            residual = (sample == 1).astype(float) - p[start:stop, [1]]
            draw_seconds += _time.perf_counter() - before
            draws += 1
            if paired:
                before = _time.perf_counter()
                sums[0] += projected.block_coefficients(block, residual)
                project_seconds += _time.perf_counter() - before
                projections += 1
            if not needed(draw_seconds, draws):
                return

    while needed(draw_seconds, draws):
        chunk()

    if needed(project_seconds, projections):
        residuals = tuple(rng.normal(size=(rows, width)) for _ in range(2))
        while needed(project_seconds, projections):
            sums = np.zeros((1, columns, width))
            for block, values in enumerate(residuals):
                before = _time.perf_counter()
                sums[0] += projected.block_coefficients(block, values)
                project_seconds += _time.perf_counter() - before
                projections += 1
                if not needed(project_seconds, projections):
                    break

    _RATE["draw"] = draws * rows * width / draw_seconds
    _RATE["rate"] = projections * (rows * columns + columns**2) * width / project_seconds


def redraw_rate() -> float:
    """Projection and merge multiply-adds per second, measured with :func:`draw_rate`."""
    _history_rates()
    return _RATE["rate"]


def basis_rate() -> float:
    """Design cells per second of the default spline basis, its fit and one pass of its map at
    :data:`~cleverly.validation._density_checks.BLOCK_ROWS` rows, measured once per session."""
    if "basis" not in _RATE:
        from ._density_checks import BLOCK_ROWS, coverage_basis

        x = np.random.default_rng(0).normal(size=(BLOCK_ROWS, 8))
        columns = coverage_basis(x, [False] * 8).columns

        def step() -> None:
            coverage_basis(x, [False] * 8).transform(x)

        _RATE["basis"] = _sustained(step, BLOCK_ROWS * columns, 3)
    return _RATE["basis"]


def draw_rate() -> float:
    """Redrawn cells per second including residuals, measured with :func:`redraw_rate`."""
    _history_rates()
    return _RATE["draw"]


def qr_rate() -> float:
    """Multiply-adds per second of a block's Householder QR, measured once at 64 columns."""
    if "qr" not in _RATE:
        from ._density_checks import BLOCK_ROWS

        block = np.random.default_rng(0).normal(size=(BLOCK_ROWS, 64))
        _RATE["qr"] = _sustained(lambda: np.linalg.qr(block), 2 * BLOCK_ROWS * 64 * 64, 3)
    return _RATE["qr"]


#: Fixed seconds per row block, redraw chunk and level (Python and array set-up).
BLOCK_OVERHEAD_SECONDS: Final = 1e-3
#: The factor the summed estimate is multiplied by, for load that changes after the rates are
#: measured.
NOISE_MARGIN: Final = 1.25


def history_seconds(
    rows: int,
    columns: int,
    draws: int,
    levels: int = 1,
    basis_seconds: float | None = None,
    *,
    form: str = "spline",
    features: int | None = None,
) -> float:
    """The upper bound of a node's history test, at the measured rates (X142 part 1).

    The sum, times :data:`NOISE_MARGIN`, of:

    - the basis: a spline basis's fit and map at :func:`basis_rate` per design cell; a linear
      basis's ``n p`` cells at that rate; a principal-components basis's SVD (``2 n p^2``) and map
      (``n p c``) at :func:`qr_rate`; or ``basis_seconds`` measured on a user basis;
    - its blocked QR, ``2 n c^2`` multiply-adds, the merge of ``k`` blocks' triangular factors
      (``2 k c^3``) and the SVD of the last one (``10 c^3``), at :func:`qr_rate`;
    - per redraw and level, the projection (``n c``) and the merge (``c^2`` per block) at
      :func:`redraw_rate`, and the redrawn labels and residuals (``n`` cells) at
      :func:`draw_rate`;
    - :data:`BLOCK_OVERHEAD_SECONDS` per block, 256-redraw chunk and level.

    Parameters
    ----------
    rows : int
        ``n_t``.
    columns : int
        ``c``, the basis's columns before collinear ones are dropped.
    draws : int
        ``M``.
    levels : int
        Residual blocks (``K - 1``).
    basis_seconds : float or None
        The time a user basis took on these rows, in place of the default basis's price.
    form : str
        The default basis's form, ``"spline"``, ``"linear"`` or ``"pc"``.
    features : int or None
        ``p``, the regressors the basis reads; ``None`` reads ``c``.

    Returns
    -------
    float
        Seconds, an upper bound of the call when the redraws run to ``M``.
    """
    from ._density_checks import HISTORY_CHUNK, block_bounds

    n, c, m, k = float(rows), float(columns), float(draws), float(max(levels, 1))
    p = float(columns if features is None else features)
    blocks = float(len(block_bounds(int(rows), int(columns))))
    if basis_seconds is not None:
        built = float(basis_seconds)
    elif form == "pc":
        # Priced at the QR rate, measured at 64 columns; an SVD this wide runs faster per
        # multiply-add, so the bound can overstate a principal-components basis several times.
        built = n * p / basis_rate() + (2.0 * n * p * p + n * p * c) / qr_rate()
    elif form == "linear":
        built = n * p / basis_rate()
    else:
        built = n * c / basis_rate()
    factor = (2.0 * n * c * c + 2.0 * blocks * c**3 + 10.0 * c**3) / qr_rate()
    redraws = m * k * (n * c + blocks * c * c) / redraw_rate() + n * m * k / draw_rate()
    chunks = float(-(-int(draws) // HISTORY_CHUNK))
    overhead = BLOCK_OVERHEAD_SECONDS * blocks * (chunks + 1) * k
    return NOISE_MARGIN * (built + factor + redraws + overhead)


def _basis_width(
    x: np.ndarray, indicator: Sequence[bool], basis: Any
) -> tuple[int, float | None, str]:
    """``c`` of a node's basis, the seconds a user basis took (it is called on all rows), and
    the default basis's form (``"user"`` for a callable)."""
    from ._density_checks import basis_form

    if not callable(basis):
        width, form = basis_form(x, indicator)
        return width, None, form
    start = _time.perf_counter()
    design = np.asarray(basis(x), dtype=float)
    seconds = _time.perf_counter() - start
    width = 1 if design.ndim == 1 else int(design.shape[1])
    del design
    return width, seconds, "user"


@dataclass(frozen=True)
class HistoryRun:
    """What the history check read: the tests, the omissions and the planned redraws."""

    tests: dict[str, Any]
    omissions: dict[str, str]
    draws: int
    estimates: dict[str, float]
    rows: dict[str, int]
    columns: dict[str, int]


def history_check(
    result: Any,
    estimand: str,
    seed: int,
    plan_only: bool,
    *,
    basis: Any = None,
    measured: str,
    would_show: str,
) -> Any:
    """The history test of every binary or categorical node mechanism (plan sec. 2.4)."""
    from ._learner_assessment import LearnerCheck

    def refused(reading: str) -> Any:
        return LearnerCheck(
            name="history",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=HISTORY_CANNOT_SHOW,
        )

    if variant(result) == "SurvivalCTMLE":
        return refused(RC8_COLLABORATIVE_HISTORY)
    from ..riesz.assessment import strategy

    if strategy(result) == "direct":
        from ..riesz.report import REPRESENTER_OMISSION

        return refused(f"Refused: {REPRESENTER_OMISSION}")
    data = result.data
    if bool(getattr(data, "is_weighted", False)):
        return refused(RC5_WEIGHTED_HISTORY)
    from ._learner_families import run_history

    window = basis if basis == "full" else None
    after: list[str] = []
    if getattr(data, "markov_order", None) is not None:
        after.append(MARKOV_FULL_LINE if basis == "full" else MARKOV_WINDOW_LINE)
    case = ipsi_delta_one(result, estimand)
    if case is not None:
        after.append(" ".join(ipsi_lines(result, estimand)))
    elif method(result) == "ipsi":
        after.append(IPSI_HISTORY_LINE)
    return run_history(
        node_models(result, window),
        cluster=getattr(data, "cluster", None),
        seed=seed,
        plan_only=plan_only,
        basis=basis,
        measured=measured,
        would_show=would_show,
        cannot_show=HISTORY_CANNOT_SHOW,
        lines_after=after,
    )


def history_applies(result: Any) -> bool:
    """Whether ``checks=None`` adds the history test: some estimated binary or categorical
    node mechanism, off SurvivalCTMLE."""
    if not is_longitudinal(result) or variant(result) == "SurvivalCTMLE":
        return False
    from ..riesz.assessment import strategy

    if strategy(result) == "direct":
        return False
    return any(model.omission is None for model in node_models(result))


# ------------------------------------------------------------------ continuous nodes


@dataclass(frozen=True)
class NodeDensity:
    """One continuous node's dose density, with its rows and history window."""

    name: str
    time: int
    density: Any
    dose: np.ndarray
    rows: np.ndarray
    x: np.ndarray
    refusal: str | None = None


def continuous_nodes(data: Any) -> list[int]:
    """The continuous and mixed nodes."""
    return [t for t in range(1, int(data.n_times) + 1) if data.node_kind(t) != "categorical"]


def node_densities(result: Any) -> list[NodeDensity]:
    """Every stored node density: one per continuous node, one per dose of a mixed node."""
    data, mechanism = result.data, result.mechanism
    found = []
    for t in continuous_nodes(data):
        rows = _at_risk(data, t)
        window = np.asarray(data.history_design(t))
        if data.node_kind(t) == "continuous":
            name = data.treatment_names[t - 1]
            density = mechanism.densities.get((t, name))
            if density is None:
                continue
            dose = np.nan_to_num(np.asarray(data.node_codes(t), dtype=float), nan=0.0)
            found.append(NodeDensity(f"{name} (node {t})", t, density, dose, rows, window))
            continue
        components = data.node_components(t)
        values = np.nan_to_num(np.asarray(data.node_values(t), dtype=float), nan=0.0)
        atoms = data.component_atoms(t) or {}
        for index, component in enumerate(components):
            if not component.continuous:
                continue
            density = mechanism.densities.get((t, component.name))
            if density is None:
                continue
            others = [
                values[:, j]
                for j in range(values.shape[1])
                if j < index or (j != index and not components[j].continuous)
            ]
            x = np.column_stack([window, *others]) if others else window
            from ._learner_assessment import COVERAGE_VECTOR_ATOMS

            found.append(
                NodeDensity(
                    f"{component.name} (node {t})",
                    t,
                    density,
                    values[:, index],
                    rows,
                    x,
                    COVERAGE_VECTOR_ATOMS if atoms.get(component.name) else None,
                )
            )
    return found


def density_check(
    result: Any, seed: int, plan_only: bool, *, basis: Any, measured: str, would_show: str
) -> Any:
    """Part B's coverage tests per continuous node, ``M`` by the family rule (plan sec. 2.5)."""
    from ._density_checks import (
        COVERAGE_LEVEL,
        COVERAGE_MIN_CLUSTERS,
        coverage_test,
        family_draws,
        one_row_per_cluster,
    )
    from ._learner_assessment import (
        COVERAGE_CANNOT_SHOW,
        COVERAGE_CLASSIFIER,
        COVERAGE_IN_SAMPLE,
        COVERAGE_WEIGHTED,
        LearnerCheck,
        _histogram_values,
        _indicator_flags,
        _pit_of,
    )

    def refused(reading: str, values: Mapping[str, float] | None = None) -> Any:
        return LearnerCheck(
            name="density",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=COVERAGE_CANNOT_SHOW,
            values=dict(values or {}),
        )

    data = result.data
    if not continuous_nodes(data):
        return refused(RC10_NO_CONTINUOUS_NODE)
    entries = node_densities(result)
    if not entries:
        return refused(COVERAGE_CLASSIFIER.replace("dose density", "node density"))
    testable = [entry for entry in entries if entry.refusal is None]
    draws = family_draws(len(testable))
    if plan_only:
        return LearnerCheck(
            name="density",
            status="planned",
            measured=measured,
            reading=(
                f"Plans the coverage tests of {len(entries)} node density(ies), at most "
                f"{draws} redraws each; no refit."
            ),
            would_show=would_show,
            cannot_show=COVERAGE_CANNOT_SHOW,
        )
    rng = np.random.default_rng(seed)
    weighted = bool(getattr(data, "is_weighted", False))
    pits = {}
    picture: dict[str, float] = {}
    for entry in testable:
        from ._learner_assessment import _DoseDensity

        shaped = _DoseDensity(entry.name, entry.density, entry.dose, entry.x, ())
        pits[entry.name] = _pit_of(shaped, rng)
        u = pits[entry.name][entry.rows]
        picture.update(
            _histogram_values(
                entry.name, u, np.asarray(data.weights)[entry.rows] if weighted else None
            )
        )
    if weighted:
        return refused(
            COVERAGE_WEIGHTED.replace("treats each row", "treats each row at risk"), picture
        )
    if in_sample(result):
        return refused(COVERAGE_IN_SAMPLE, picture)
    cluster = getattr(data, "cluster", None)
    if cluster is not None:
        clusters = len(np.unique(np.asarray(cluster)))
        if clusters < COVERAGE_MIN_CLUSTERS:
            from ._learner_assessment import COVERAGE_FEW_CLUSTERS

            return refused(COVERAGE_FEW_CLUSTERS.format(clusters=clusters), picture)
    values: dict[str, float] = dict(picture)
    values["max_draws"] = float(draws)
    lines: list[str] = []
    detail: list[str] = []
    pvalues: list[float] = []
    for entry in entries:
        if entry.refusal is not None:
            lines.append(f"{entry.name}: {entry.refusal}")
            continue
        rows = np.flatnonzero(entry.rows)
        if cluster is not None:
            rows = rows[one_row_per_cluster(np.asarray(cluster)[rows], rng)]
        u, x = pits[entry.name][rows], entry.x[rows]
        test = coverage_test(
            u, x, _indicator_flags(x), rng, basis=basis, draws=draws, sequential=True
        )
        pvalues.append(test.pvalue)
        values[f"coverage_statistic[{entry.name}]"] = test.statistic
        values[f"coverage_pvalue[{entry.name}]"] = test.pvalue
        lines.append(
            f"{entry.name}: S = {test.statistic:.4g}, p = {test.pvalue:.3g} on {test.rows} rows"
        )
        detail.append(
            f"{entry.name}: basis {test.basis} ({test.columns} columns) on the node's history "
            f"window, PIT histogram {', '.join(str(c) for c in test.histogram)}."
        )
    tested = len(pvalues)
    flagged = bool(tested and min(pvalues) <= COVERAGE_LEVEL / max(tested, 1))
    reading = (
        f"Bonferroni over {tested} node density(ies), {draws} redraws at most each: "
        + "; ".join(lines)
        + ". The redraws come from the fitted density held fixed, a plug-in redraw null exact "
        "only for the true density. The coverage tests keep their own 5% family."
    )
    return LearnerCheck(
        name="density",
        status="ran" if tested else "refused",
        measured=measured,
        reading=reading,
        would_show=would_show,
        cannot_show=COVERAGE_CANNOT_SHOW,
        values=values,
        flagged=True if tested and flagged else None,
        detail=tuple(detail),
    )


def balance_components(
    result: Any, functions: Mapping[str, Callable[..., Any]] | None = None
) -> list[tuple[str, np.ndarray, Any, np.ndarray]]:
    """``(name, ratio, columns, rows)`` by final policy label and dose node on rows at risk.

    Labels must remain distinct. A mixed density node keeps the fitted column of
    every categorical cell at risk, even when its rows all have zero weight.

    The moments read ``policy_numerators[plan][t]`` and the policy's dose ``d_t`` on the
    observed history, with Part B's bounded functions on ``(A_t, H_t)``.
    """
    from ._density_checks import BalanceColumns, balance_columns
    from ._learner_assessment import _indicator_flags
    from ._weight_longitudinal import _plans

    data, mechanism = result.data, result.mechanism
    plans = {plan.label: plan for plan in _plans(result)}
    out = []
    for label, numerators in mechanism.policy_numerators.items():
        plan = plans.get(label)
        if plan is None:
            continue
        for t in sorted(numerators):
            kind = data.node_kind(t)
            if kind == "categorical":
                continue
            targets = plan.carry_targets(t)
            if not targets:
                continue
            rows = _at_risk(data, t)
            window = np.asarray(data.history_design(t), dtype=float)
            names = [f"H{j}" for j in range(window.shape[1])]
            probabilities = plan.policy_at(t) if len(targets) > 1 else None
            mixture = None
            for branch, target in enumerate(targets):
                if kind == "continuous":
                    observed = np.nan_to_num(np.asarray(data.node_codes(t), dtype=float), nan=0.0)
                    assigned = np.asarray(target, dtype=float)
                    doses = {f"A{t}": (observed[rows], assigned[rows])}
                    categorical: dict[str, tuple[np.ndarray, np.ndarray, bool]] = {}
                else:
                    # A mixed node: one block per dose, with the other doses and the categorical
                    # components' indicators among its regressors, as Part B's vector balance.
                    observed = np.nan_to_num(np.asarray(data.node_values(t), dtype=float), nan=0.0)
                    assigned = np.asarray(target, dtype=float).reshape(observed.shape)
                    doses, categorical = {}, {}
                    for k, component in enumerate(data.node_components(t)):
                        if component.continuous:
                            doses[component.name] = (observed[rows, k], assigned[rows, k])
                            continue
                        for code in np.unique(observed[rows, k])[1:]:
                            categorical[f"{component.name}={int(code)}"] = (
                                (observed[rows, k] == code).astype(float),
                                (assigned[rows, k] == code).astype(float),
                                True,
                            )
                columns = balance_columns(
                    doses,
                    window[rows],
                    names,
                    _indicator_flags(window[rows]),
                    categorical or None,
                )
                if functions:
                    extra = list(columns.names)
                    left, right = [columns.left], [columns.right]
                    for fname, function in functions.items():
                        at_left = np.asarray(function(observed[rows], window[rows], t), dtype=float)
                        at_right = np.asarray(
                            function(assigned[rows], window[rows], t), dtype=float
                        )
                        extra.append(str(fname))
                        left.append(at_left.reshape(-1, 1))
                        right.append(at_right.reshape(-1, 1))
                    columns = BalanceColumns(tuple(extra), np.hstack(left), np.hstack(right))
                if probabilities is not None:
                    weighted = probabilities[rows, branch, None] * columns.right
                    mixture = weighted if mixture is None else mixture + weighted
            if mixture is not None:
                columns = BalanceColumns(columns.names, columns.left, mixture)
            full_left = np.zeros((data.n, columns.left.shape[1]))
            full_right = np.zeros((data.n, columns.right.shape[1]))
            full_left[rows], full_right[rows] = columns.left, columns.right
            out.append(
                (
                    f"{label} t={t}",
                    np.where(rows, node_ratio(result, label, t), 0.0),
                    BalanceColumns(columns.names, full_left, full_right),
                    rows,
                )
            )
    return out


def cumulative_hill_lines(result: Any) -> tuple[list[str], dict[str, float]]:
    """The cumulative-ratio Hill reading per policy and node (plan sec. 2.6, item 3)."""
    from ._density_checks import hill_tail_index

    data, mechanism = result.data, result.mechanism
    theorem = "Theorem 4 for SDR" if method(result) == "sdr" else "Theorem 3 for the TMLE"
    lines: list[str] = []
    values: dict[str, float] = {}
    for label, numerators in mechanism.policy_numerators.items():
        product = np.ones(data.n)
        for t in sorted(numerators):
            if data.node_kind(t) == "categorical":
                continue
            rows = _at_risk(data, t)
            product = product * np.where(rows, node_ratio(result, label, t), 1.0)
            at_risk = product[rows]
            if at_risk.size == 0 or np.ptp(at_risk) <= 1e-9 * max(1.0, float(np.max(at_risk))):
                # A ratio that is one value, such as the natural course's, has no tail.
                continue
            index = hill_tail_index(at_risk)
            if index is None:
                continue
            values[f"cumulative_tail_index[{label} t={t}]"] = index
            lines.append(
                f"{label}: " + CUMULATIVE_HILL.format(node=t, index=f"{index:.2f}", theorem=theorem)
            )
    if mechanism.ratio_trims:
        lines.append(
            "The fit declares ratio_trim=; the balance moments and tail readings read the "
            "untrimmed ratios."
        )
    return lines, values


def balance_check(
    result: Any, plan_only: bool, *, functions: Any, measured: str, would_show: str
) -> Any:
    """Part B's balance identity per node on the rows at risk (plan sec. 2.5)."""
    from ._density_checks import BALANCE_LEVEL, BALANCE_TAIL_INDEX, balance_test
    from ._learner_assessment import (
        BALANCE_CANNOT_SHOW,
        BALANCE_NO_POLICY,
        BALANCE_TAIL_WARNING,
        LearnerCheck,
    )

    def refused(reading: str) -> Any:
        return LearnerCheck(
            name="ratio_balance",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=BALANCE_CANNOT_SHOW,
        )

    data = result.data
    if not continuous_nodes(data):
        return refused(RC10_NO_CONTINUOUS_NODE)
    if method(result) == "ipsi":
        return refused(BALANCE_NO_POLICY)
    if plan_only:
        return LearnerCheck(
            name="ratio_balance",
            status="planned",
            measured=measured,
            reading="Plans the balance moments of every policy at every continuous node; no refit.",
            would_show=would_show,
            cannot_show=BALANCE_CANNOT_SHOW,
        )
    components = balance_components(result, functions)
    if not components:
        return refused(
            BALANCE_NO_POLICY.replace("modified treatment policy", "policy at a continuous node")
        )
    weighted = bool(getattr(data, "is_weighted", False))
    test = balance_test(
        components,
        weights=np.asarray(data.weights, dtype=float) if weighted else None,
        cluster=getattr(data, "cluster", None),
        level=BALANCE_LEVEL,
    )
    z = test.z
    worst = int(np.argmax(np.abs(z))) if z.size else 0
    values: dict[str, float] = {
        "max_abs_z": float(np.abs(z).max(initial=0.0)),
        "critical": test.critical,
        "moments": float(z.size),
        "units": float(test.units),
    }
    lines = [
        f"{z.size} moments over {len(components)} policy node(s), each on its rows at risk; "
        f"largest |z| = {values['max_abs_z']:.2f} ({test.names[worst] if z.size else 'none'}) "
        f"against the Bonferroni-t critical value {test.critical:.2f}."
    ]
    beyond = [
        f"{name} (z = {value:+.2f})"
        for name, value in zip(test.names, z, strict=True)
        if abs(value) > test.critical
    ]
    if beyond:
        lines.append("Beyond it: " + "; ".join(beyond) + ".")
    for name, index in test.tail_index.items():
        if index is None:
            continue
        values[f"tail_index[{name}]"] = index
        if index < BALANCE_TAIL_INDEX:
            lines.append(f"{name}: " + BALANCE_TAIL_WARNING.format(index=f"{index:.2f}"))
    hill, hill_values = cumulative_hill_lines(result)
    values.update(hill_values)
    lines.extend(hill)
    lines.append("The balance check keeps its own 5% family, apart from the coverage tests'.")
    detail = tuple(
        f"{name}: mean {mean:+.4g}, SE {se:.4g}, z {value:+.2f}"
        for name, mean, se, value in zip(test.names, test.means, test.std_errors, z, strict=True)
    )
    return LearnerCheck(
        name="ratio_balance",
        status="ran",
        measured=measured,
        reading=" ".join(lines),
        would_show=would_show,
        cannot_show=BALANCE_CANNOT_SHOW,
        values=values,
        flagged=True if test.flagged else None,
        detail=detail,
    )


def dose_checks_apply(result: Any) -> tuple[str, ...]:
    """The node checks ``checks=None`` adds at continuous nodes."""
    data = result.data
    if not continuous_nodes(data):
        return ()
    found = []
    if node_densities(result):
        found.append("density")
    if method(result) != "ipsi" and any(
        data.node_kind(t) != "categorical"
        for numerators in result.mechanism.policy_numerators.values()
        for t in numerators
    ):
        found.append("ratio_balance")
    return tuple(found)


# ------------------------------------------------------------------ gap and swaps


def gap_estimator(result: Any) -> tuple[Any, str]:
    """The estimator of the overfit gap's one refit, with the other evaluation, and its name."""
    from ..learners.crossfit import resolve_n_folds
    from .refute import _bandless

    estimator = copy.copy(_bandless(result))
    if in_sample(result):
        # A cluster is atomic, so the refit's folds are capped at the cluster count.
        estimator.n_folds = resolve_n_folds(5, result.data.n, cluster=result.data.cluster)
        estimator._exempt_fold_floor = True  # it reads held-out losses, and no interval
        return estimator, "cross-fitted"
    estimator.n_folds = 1
    if getattr(estimator, "repeats", 1) != 1:
        estimator.repeats = 1
    return estimator, "in-sample"


def risks(result: Any) -> dict[str, float]:
    """Each per-node model's loss, by row name: the MSE of a regression, else its log loss."""
    from .longitudinal import _longitudinal_nuisances

    found: dict[str, float] = {}
    for row in _longitudinal_nuisances(result).rows:
        model = row.model
        if model is None:
            continue
        metric = "mse" if model.kind == "conditional mean" else "log_loss"
        value = model.metrics.get(metric)
        if value is not None and np.isfinite(value):
            found[model.name] = float(value)
    return found


def _alias(role: str) -> str:
    return role if role.endswith("_learner") else f"{role}_learner"


def swapped_estimator(result: Any, learner: Any) -> tuple[Any, list[str]]:
    """The estimator of one swap, and the sentences that say what it set.

    A single learner sets the outcome and treatment learners, as on a point fit; a mapping
    sets each role it names (``outcome``, ``pseudo``, ``treatment``, ``censoring``,
    ``competing``). Where the fit leaves ``pseudo_learner`` unset and the estimator fits a
    pseudo regression, the swapped outcome learner also serves as the pseudo learner, as the
    estimator's fallback does.
    """
    from .refute import _bandless

    estimator = copy.copy(_bandless(result))
    lines: list[str] = []
    if isinstance(learner, Mapping):
        unknown = [key for key in learner if key.removesuffix("_learner") not in SWAP_ROLES]
        if unknown:
            raise ValueError(
                f"unknown swap role(s) {unknown}; a longitudinal swap sets {list(SWAP_ROLES)}"
            )
        for key, value in learner.items():
            setattr(estimator, _alias(key), value)
        chosen = {key.removesuffix("_learner") for key in learner}
    else:
        estimator.outcome_learner = learner
        estimator.treatment_learner = learner
        chosen = {"outcome", "treatment"}
    if (
        "outcome" in chosen
        and "pseudo" not in chosen
        and getattr(result.estimator, "pseudo_learner", None) is None
        and fits_pseudo_regression(result)
    ):
        lines.append("the swapped outcome learner also serves as the pseudo learner")
    return estimator, lines


# ------------------------------------------------------------------ the ladder on IPSI


def ladder_line(result: Any, estimand: str) -> str | None:
    """R-C11's ladder line on an uncensored IPSI fit at ``delta = 1``, else ``None``."""
    return RC11_LADDER if ipsi_delta_one(result, estimand) == "uncensored" else None
