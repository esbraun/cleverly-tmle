r"""The learner checks of the families X130 Part D adds, and the history test they share.

:mod:`cleverly.validation._learner_assessment` runs the checks. This module holds what each
Part D family needs on top of Parts A to C (X130 Part D plan, sec. 1.2 and 2.2):

- :func:`run_history`, the history test of a list of binary or categorical mechanisms, which
  Part C's per-node check and every Part D family call. The statistic, the plug-in redraw null,
  ``M + 1 = max(200, ceil(20 k / 0.05))``, the sequential stop, the one-row-per-cluster rule and
  the 100-cluster floor are Part C's (:func:`~cleverly.validation._density_checks.history_test`).
  What a family adds is which stored array, which level column, which rows and which window
  each mechanism reads.
- :func:`point_mechanisms`, the mechanisms of a point ``TMLE``, ``CTMLE`` or ``DRTMLE`` fit
  (plan sec. 1.2.9): the propensity on the mechanism's declared covariates, the missingness
  mechanism on ``(A, W)``, the intermediate mechanism on ``(A, W)``. A collaborative fit's
  selected propensity reads the outcome, so it is read with numbers only.

Every mechanism is read before ``g_bounds``: a bounded probability is not the fitted
mechanism, and its residuals are not the mechanism's. No check says that a learner is adequate.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, Final, Literal, cast

import numpy as np

from .._cost_check import _user_stacklevel
from .._reruns_pending import pending_limits
from .._warnings import warn as _warn
from ._learner_longitudinal import NodeModel

__all__ = [
    "CTMLE_HISTORY_LINE",
    "POINT_HISTORY_REMAINDER",
    "WEIGHTED_DESIGN_HISTORY",
    "point_history_applies",
    "point_mechanisms",
    "run_history",
]

#: The line a collaborative fit's selected propensity carries (plan sec. 1.2.9).
CTMLE_HISTORY_LINE: Final = (
    "the collaboratively selected propensity reads the outcome, so no level holds for this test"
)

#: The remainder sentence of the point history test (plan sec. 2.1, "Point").
POINT_HISTORY_REMAINDER: Final = (
    "A flag on a mechanism says it misses structure in its declared covariates. Its error "
    "enters the estimate's remainder only multiplied by the outcome regression's error; drift "
    "and the swaps read the estimate's response."
)

#: The history test on a weighted fit or a sampling design (plan R-D10, carrying R-C5).
WEIGHTED_DESIGN_HISTORY: Final = (
    "Refused: a weighted fit's mechanism describes the weighted law, and the test's null "
    "redraws each row's label from its fitted probability as one draw from the law the "
    "mechanism describes; no derivation here covers observation weights or a sampling design "
    "(two-phase, case-control or replicate weights)."
)


def _plural(unit: str, count: int) -> str:
    return f"{count} {unit} model(s)" if unit == "node" else f"{count} {unit}(s)"


def run_history(
    models: Sequence[NodeModel],
    *,
    cluster: Any,
    seed: int,
    plan_only: bool,
    basis: Any,
    measured: str,
    would_show: str,
    cannot_show: str,
    unit: str = "node",
    numbers_only: Mapping[str, str] | None = None,
    lines_after: Sequence[str] = (),
    refused_empty: str | None = None,
) -> Any:
    """The history test of every testable model in ``models`` (X130 Part C plan, sec. 2.4).

    Parameters
    ----------
    models : sequence of NodeModel
        The mechanisms, each with its rows, labels, probabilities and window, or its omission.
    cluster : array_like or None
        The cluster codes; a clustered fit tests one row per cluster.
    seed : int
        The check's seed.
    plan_only : bool
        Plan the redraws without running them.
    basis : {"full"}, callable or None
        A callable replaces the default basis of each window.
    measured : str
        What the check measures.
    would_show : str
        What a flag would show.
    cannot_show : str
        What the check cannot show.
    unit : str
        ``"node"`` (Part C's wording) or ``"mechanism"``.
    numbers_only : mapping of str to str or None
        Models read with numbers only, mapped to the line their reading carries. They run with
        the family's redraws, stay out of its Bonferroni count and never flag.
    lines_after : sequence of str
        Lines appended to the reading after the omissions.
    refused_empty : str or None
        The reading when nothing is testable; ``None`` words Part C's.

    Returns
    -------
    LearnerCheck
        The ``"history"`` check.
    """
    from ._density_checks import (
        COVERAGE_MIN_CLUSTERS,
        HISTORY_LEVEL,
        family_draws,
        history_test,
        one_row_per_cluster,
    )
    from ._learner_assessment import LearnerCheck, _indicator_flags
    from ._learner_longitudinal import HISTORY_WARNING_SECONDS, _basis_width, history_seconds

    numbers_only = dict(numbers_only or {})

    def refused(reading: str) -> Any:
        return LearnerCheck(
            name="history",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=cannot_show,
        )

    if cluster is not None:
        clusters = len(np.unique(np.asarray(cluster)))
        if clusters < COVERAGE_MIN_CLUSTERS:
            return refused(
                "Refused: on a clustered fit the history test reads one row per cluster, and "
                f"{clusters} clusters are fewer than the 100 it needs."
            )
    testable = [model for model in models if model.omission is None]
    omissions = {model.name: model.omission for model in models if model.omission is not None}
    if not testable:
        if refused_empty is not None:
            return refused(refused_empty)
        subject = "node mechanism" if unit == "node" else "mechanism"
        return refused(
            f"Refused: no {subject} is estimated and binary or categorical"
            + (f" ({'; '.join(f'{k}: {v}' for k, v in omissions.items())})" if omissions else "")
            + "."
        )
    family = [model for model in testable if model.name not in numbers_only]
    draws = family_draws(max(len(family), 1))
    rng = np.random.default_rng(seed)
    estimates: dict[str, float] = {}
    sizes: dict[str, int] = {}
    widths: dict[str, int] = {}
    for model in testable:
        assert model.x is not None and model.probabilities is not None
        x = model.x[model.rows]
        flags = _indicator_flags(x) if x.size else []
        width, basis_seconds, form = _basis_width(x, flags, basis)
        sizes[model.name] = int(model.rows.sum())
        widths[model.name] = width
        estimates[model.name] = history_seconds(
            sizes[model.name],
            width,
            draws,
            model.probabilities.shape[1] - 1,
            basis_seconds=basis_seconds,
            form=form,
            features=int(x.shape[1]) if x.ndim == 2 else 1,
        )
        if cluster is not None and not callable(basis) and x.size:
            # The test reads one row per cluster, where the basis can take another form (a
            # lower n/20 limit); the bound takes the dearer of the two. Its own draw, so the
            # check's stream is untouched.
            sample = one_row_per_cluster(
                np.asarray(cluster)[np.flatnonzero(model.rows)], np.random.default_rng(0)
            )
            sub_width, _, sub_form = _basis_width(x[sample], flags, basis)
            estimates[model.name] = max(
                estimates[model.name],
                history_seconds(
                    int(sample.size),
                    sub_width,
                    draws,
                    model.probabilities.shape[1] - 1,
                    form=sub_form,
                    features=int(x.shape[1]),
                ),
            )
    total = float(sum(estimates.values()))
    per = "node" if unit == "node" else unit
    estimate_line = (
        f"Estimated history time at most {total:.0f} s (the basis, its QR and {draws} redraws "
        f"per {per}, "
        + (f"{len(testable)} node models)." if unit == "node" else f"{len(testable)} {unit}s).")
    )
    if callable(basis):
        estimate_line += (
            " The callable history_basis was called on each node's rows to read its width; the "
            "test calls it again, so each node builds it twice."
        )
    if plan_only:
        per_node = "; ".join(
            f"{name}: n_t = {sizes[name]}, dim(B) at most {widths[name]}, at most {draws} "
            "projections"
            for name in sizes
        )
        return LearnerCheck(
            name="history",
            status="planned",
            measured=measured,
            reading=f"Plans the history test of {_plural(unit, len(testable))}; no refit. "
            + estimate_line
            + f" {per_node}.",
            would_show=would_show,
            cannot_show=cannot_show,
            values={"max_draws": float(draws), "history_seconds": total},
        )
    if total > HISTORY_WARNING_SECONDS:
        longest = max(estimates, key=estimates.__getitem__)
        _warn(
            f"the history test may take about {total / 60:.0f} minutes before it stops "
            f"({len(testable)} {per} models, M = {draws}; the longest, {longest}, has "
            f"n_t = {sizes[longest]} and dim(B) at most {widths[longest]}); pass checks= "
            "without 'history', or a callable history_basis with fewer columns.",
            UserWarning,
            stacklevel=_user_stacklevel(),
            # It is about the time ahead, not a refit, so it is shown before the work starts.
            record=False,
        )
    pvalues: dict[str, float] = {}
    lines: list[str] = []
    detail: list[str] = []
    values: dict[str, float] = {"max_draws": float(draws), "node_models": float(len(family))}
    for model in testable:
        assert model.x is not None and model.probabilities is not None
        assert model.labels is not None
        rows = np.flatnonzero(model.rows)
        if cluster is not None:
            kept = one_row_per_cluster(np.asarray(cluster)[rows], rng)
            rows = rows[kept]
        x = model.x[rows]
        flags = _indicator_flags(x) if x.size else []
        test = history_test(
            model.labels[rows],
            model.probabilities[rows],
            x,
            flags,
            rng,
            draws=draws,
            basis=basis if callable(basis) else None,
        )
        ratio = test.statistic / test.null_mean if test.null_mean > 0 else float("nan")
        values[f"history_statistic[{model.name}]"] = test.statistic
        values[f"history_pvalue[{model.name}]"] = test.pvalue
        values[f"history_ratio[{model.name}]"] = ratio
        values[f"history_draws[{model.name}]"] = float(test.draws)
        if model.name in numbers_only:
            values[f"history_null_mean[{model.name}]"] = test.null_mean
            lines.append(
                f"{model.name}: S = {test.statistic:.4g}, mean S* = {test.null_mean:.4g}, "
                f"p = {test.pvalue:.3g}, no flag ({numbers_only[model.name]})"
            )
        else:
            pvalues[model.name] = test.pvalue
            adjusted = min(1.0, len(family) * test.pvalue)
            values[f"history_adjusted[{model.name}]"] = adjusted
            lines.append(
                f"{model.name}: S = {test.statistic:.4g}, adjusted p = {adjusted:.3g}"
                + (" (sequential, plug-in redraw)" if test.stopped else "")
            )
        detail.append(
            f"{model.name}: {test.rows} rows{' (one per cluster)' if cluster is not None else ''}"
            f", basis {test.basis} ({test.columns} columns), {test.draws} of {test.max_draws} "
            f"redraws, S / mean S* = {ratio:.3f}."
        )
    threshold = HISTORY_LEVEL / max(len(family), 1)
    flagged_nodes = [name for name, p in pvalues.items() if p <= threshold]
    reading = (
        f"Bonferroni over {_plural(unit, len(family))}, {draws} redraws at most per {per}: "
        + "; ".join(lines)
        + "."
        + (f" Flagged: {', '.join(flagged_nodes)}." if flagged_nodes else "")
        + " p-values above the family threshold are sequential estimates where marked. The "
        "history test keeps its own 5% family."
    )
    if omissions:
        reading += " Not tested: " + "; ".join(f"{k} ({v})" for k, v in omissions.items()) + "."
    for line in lines_after:
        reading += " " + line
    return LearnerCheck(
        name="history",
        status="ran",
        measured=measured,
        reading=reading,
        would_show=would_show,
        cannot_show=cannot_show,
        values=values,
        # A family of numbers-only models alone sets no flag rule; no flag is never a pass.
        flagged=True if family and flagged_nodes else None,
        detail=(estimate_line, *detail),
    )


# ------------------------------------------------------------------ point fits (plan 1.2.9)


def design_weighted(data: Any) -> bool:
    """Whether the redraw tests refuse ``data``: observation weights or a sampling design."""
    designs = ("two_phase", "case_control", "replicates")
    return bool(getattr(data, "is_weighted", False)) or any(
        getattr(data, name, None) is not None for name in designs
    )


def _collaborative_working(result: Any) -> bool:
    """Whether the fit's propensity is a collaborative selection (it reads the outcome)."""
    from ..estimators.ctmle import CTMLEDerivativeFit

    selection = getattr(result, "ctmle_selection", None)
    collaborative = (
        getattr(result, "fitted_method", None) == "collaborative_tmle" or selection is not None
    )
    return collaborative and not isinstance(selection, CTMLEDerivativeFit)


def _arm_codes(data: Any, arms: Sequence[float], rows: np.ndarray) -> np.ndarray:
    """Each row's column in ``arms``; ``0`` where the treatment is not recorded."""
    treatment = np.asarray(data.treatment, dtype=float)
    codes = np.zeros(treatment.shape[0], dtype=np.int64)
    for j, arm in enumerate(arms):
        codes[rows & (treatment == float(arm))] = j
    return codes


def _at_arm(matrix: Any, data: Any, arms: Sequence[float]) -> np.ndarray:
    """An ``(n, K)`` per-arm array read at each row's own arm."""
    values = np.asarray(matrix, dtype=float)
    if values.ndim == 1:
        return values
    treatment = np.asarray(data.treatment, dtype=float)
    out = np.full(values.shape[0], np.nan)
    for j, arm in enumerate(arms):
        chosen = treatment == float(arm)
        out[chosen] = values[chosen, j]
    return out


def point_mechanisms(result: Any) -> list[NodeModel]:
    """The binary or categorical mechanisms of a point fit, each with its declared window.

    The propensity reads :attr:`~cleverly.data.CausalData.mechanism_covariates`, the
    missingness and intermediate mechanisms ``(A, W)`` (``missingness_design``). Each reads
    the stored out-of-fold array, which the fit keeps untruncated, at the rows its learner was
    fitted on.
    """
    data, nuisance = result.data, result.nuisance
    n = int(data.n)
    recorded = np.asarray(data.treatment_recorded, dtype=bool)
    found: list[NodeModel] = []
    observation = getattr(nuisance, "treatment_observation", None)
    if observation is not None:
        if np.ndim(observation) == 2:
            found.append(
                NodeModel(
                    "treatment_observation",
                    "missingness",
                    0,
                    np.ones(n, dtype=bool),
                    omission="per-arm outcome-adaptive factor (reads the outcome regression)",
                )
            )
        else:
            p = np.asarray(observation, dtype=float).reshape(-1)
            found.append(
                NodeModel(
                    "treatment_observation",
                    "missingness",
                    0,
                    np.ones(n, dtype=bool),
                    recorded.astype(np.int64),
                    np.column_stack([1.0 - p, p]),
                    np.asarray(data.mechanism_covariates, dtype=float),
                )
            )
    if nuisance.fits_treatment and nuisance.treatment_mechanism != "known":
        propensity = nuisance.propensity
        arms = tuple(float(arm) for arm in propensity.arms)
        values = np.asarray(propensity.values, dtype=float)
        if not propensity.simplex:
            found.append(
                NodeModel(
                    "propensity",
                    "treatment",
                    0,
                    recorded,
                    omission="per-arm mechanism off the simplex (no distribution to redraw from)",
                )
            )
        else:
            found.append(
                NodeModel(
                    "propensity",
                    "treatment",
                    0,
                    recorded,
                    _arm_codes(data, arms, recorded),
                    values,
                    np.asarray(data.mechanism_covariates, dtype=float),
                )
            )
    elif nuisance.fits_treatment:
        found.append(
            NodeModel("propensity", "treatment", 0, recorded, omission="declared mechanism")
        )
    arms = tuple(float(arm) for arm in getattr(nuisance, "arms", ()))
    if getattr(nuisance, "missingness", None) is not None:
        p = _at_arm(nuisance.missingness, data, arms)
        rows = recorded & np.isfinite(p)
        found.append(
            NodeModel(
                "missingness",
                "missingness",
                0,
                rows,
                np.asarray(data.observed, dtype=np.int64),
                np.column_stack([1.0 - np.nan_to_num(p), np.nan_to_num(p)]),
                np.asarray(data.treatment_design(missing_as=arms[0]), dtype=float),
            )
        )
    if getattr(nuisance, "intermediate", None) is not None and data.intermediate is not None:
        p = _at_arm(nuisance.intermediate, data, arms)
        rows = recorded & np.isfinite(p)
        found.append(
            NodeModel(
                "intermediate",
                "intermediate",
                0,
                rows,
                np.nan_to_num(np.asarray(data.intermediate, dtype=float)).astype(np.int64),
                np.column_stack([1.0 - np.nan_to_num(p), np.nan_to_num(p)]),
                np.asarray(data.treatment_design(missing_as=arms[0]), dtype=float),
            )
        )
    out = []
    for model in found:
        constant = model.labels is not None and np.unique(model.labels[model.rows]).size < 2
        if model.omission is None and constant:
            model = NodeModel(
                model.name, model.role, model.time, model.rows, omission="constant target"
            )
        out.append(model)
    return out


def point_history_applies(result: Any) -> bool:
    """Whether ``checks=None`` adds the history test on a point fit (plan sec. 1.2.9).

    An arm-coded ``TMLE``, ``CTMLE`` or ``DRTMLE`` fit with an estimated mechanism, cross-fitted
    and unweighted. A continuous dose keeps Part B's coverage test.
    """
    data = getattr(result, "data", None)
    if data is None or not bool(getattr(data, "has_arms", False)):
        return False
    if str(getattr(result, "assessment_family", "point")) != "point":
        return False
    if design_weighted(data) or _in_sample(result):
        return False
    return any(model.omission is None for model in point_mechanisms(result))


def _in_sample(result: Any) -> bool:
    folds = getattr(getattr(result, "nuisance", None), "folds", None)
    return bool(getattr(folds, "is_single", False))


#: The omission of the history test on an in-sample fit (plan R-D12, Part C's text).
IN_SAMPLE_HISTORY: Final = (
    "No history test: an in-sample fit's residuals are fitted on the rows they are read on, so "
    "neither test has a null."
)


def point_history_check(
    result: Any,
    seed: int,
    plan_only: bool,
    *,
    basis: Any,
    measured: str,
    would_show: str,
    cannot_show: str,
) -> Any:
    """The history test of a point fit's mechanisms (plan sec. 1.2.9)."""
    from ._learner_assessment import LearnerCheck

    data = result.data
    if not bool(getattr(data, "has_arms", False)):
        reading = (
            "Refused: a continuous dose has no binary or categorical mechanism; the density "
            "coverage test reads its fitted dose density."
        )
    elif design_weighted(data):
        reading = WEIGHTED_DESIGN_HISTORY
    elif _in_sample(result):
        reading = IN_SAMPLE_HISTORY
    else:
        reading = ""
    if reading:
        return LearnerCheck(
            name="history",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=cannot_show,
        )
    models = point_mechanisms(result)
    numbers_only = (
        {"propensity": CTMLE_HISTORY_LINE}
        if _collaborative_working(result)
        and any(model.name == "propensity" and model.omission is None for model in models)
        else {}
    )
    return run_history(
        models,
        cluster=getattr(data, "cluster", None),
        seed=seed,
        plan_only=plan_only,
        basis=basis,
        measured=measured,
        would_show=would_show,
        cannot_show=cannot_show,
        unit="mechanism",
        numbers_only=numbers_only,
        lines_after=(POINT_HISTORY_REMAINDER,),
    )


# ------------------------------------------------------------------ family remainders (2.1)

#: The remainder sentence every reading of a family carries (plan sec. 2.1 and T8).
FAMILY_REMAINDERS: Final = {
    "mediation": (
        "On a mediation fit each mechanism's error enters the remainder only multiplied by an "
        "outcome regression's error (Díaz et al. 2021, Theorem 2 as corrected in 2024); no check "
        "shows that the product is small."
    ),
    "incremental mediation": (
        "On an incremental mediation fit the propensity's error enters the remainder squared as "
        "well as multiplied by the intermediate's and the outcome regressions' errors (Hejazi et "
        "al., Theorem 4.1 as amended); no check shows that the remainder is small."
    ),
    "continuous_survival": (
        "On a continuous-time survival fit the propensity and censoring errors enter the "
        "remainder only multiplied by the cause-specific hazards' errors (Rytgaard, Eriksson and "
        "van der Laan 2023, Lemma 1); no check shows that the product is small."
    ),
    "continuous_longitudinal": (
        "On a continuous-time longitudinal fit the treatment mechanism's place in the remainder "
        "is not derived (Rytgaard, Gerds and van der Laan 2022), so these readings name the "
        "nuisance and claim no product form."
    ),
    "blip": (
        "On a blip projection each node panel's estimate carries an LTMLE remainder (Luedtke, "
        "Sofrygin, van der Laan and Carone 2017, Lemma 1), reached through the pre-node retention "
        "weight 1 / pi_bar_{t-1}; no check shows that the remainder is small."
    ),
    "augmented_trial": (
        "On an augmented trial the target is the working-model parameter; its distance from the "
        "trial effect is second order under the working model's approximation condition (van "
        "der Laan, Qiu, Tarp and van der Laan, Theorem 1), and no check reads that distance."
    ),
}


def check_remainders() -> tuple[str, ...]:
    """The check-specific remainder sentences that stand in for the family's on that check."""
    return (MEDIATION_HISTORY_REMAINDER, CS_REMAINDER)


def family_remainder(result: Any) -> str | None:
    """The remainder sentence of ``result``'s family, or ``None`` for a point or panel fit."""
    if is_mediation(result):
        incremental = getattr(result, "functional", None) == "incremental"
        return FAMILY_REMAINDERS["incremental mediation" if incremental else "mediation"]
    for name, test in (
        ("continuous_survival", is_continuous_survival),
        ("continuous_longitudinal", is_continuous_longitudinal),
        ("blip", is_blip),
        ("augmented_trial", is_augmented_trial),
    ):
        if test(result):
            return FAMILY_REMAINDERS[name]
    return None


# ------------------------------------------------------------------ effect curves (plan 1.2.4)

#: The first line of a projection curve's learner checks (plan sec. 1.2.4).
PROJECTION_CURVE_LINE: Final = (
    "These checks read coefficient {name} of the fit this curve came from; the curve at a "
    "modifier value is a combination of coefficients, and its reading is not this one."
)

#: The first line of an EP curve's learner checks (plan sec. 1.2.4).
EP_CURVE_LINE: Final = (
    "These checks read the projection TMLE whose cross-fitted nuisances the EP curve read; the "
    "refit checks read its coefficients, not the EP curve, which reports no standard error and "
    "has no limit law."
)


def curve_route(result: Any) -> tuple[Any, str] | None:
    """The fit a conditional effect curve's learner checks read, with their first line.

    ``None`` when ``result`` is not a curve or keeps no producing fit (R-D5 then refuses).
    A projection curve routes to its producing ``TMLEResult``; an EP curve routes to
    :attr:`~cleverly.estimators.ep.EPFit.nuisance_fit`, the projection TMLE whose nuisances
    it read fold for fold. No check reads the curve itself.
    """
    if str(getattr(result, "assessment_family", "")) != "effect_modification":
        return None
    fit = getattr(result, "fit", None)
    if fit is None:
        return None
    if getattr(result, "fitted_method", None) == "ep":
        nuisance_fit = getattr(fit, "nuisance_fit", None)
        return None if nuisance_fit is None else (nuisance_fit, EP_CURVE_LINE)
    return fit, PROJECTION_CURVE_LINE


def curve_estimand(fit: Any) -> str:
    """The default coefficient: the first one that is not the intercept, else the first."""
    aliases = list(fit.estimates)
    for alias in aliases:
        if "(intercept)" not in alias:
            return str(alias)
    return str(aliases[0])


# ------------------------------------------------------------------ mediation (plan 1.2.1)

#: The roles a mediation share refit wraps and a swap may name, by estimator attribute.
MEDIATION_ROLES: Final = (
    ("outcome_learner", None),
    ("treatment_learner", "classification"),
    ("intermediate_learner", "classification"),
    ("mediated_treatment_learner", "classification"),
    ("mediated_intermediate_learner", "classification"),
    ("pseudo_learner", "regression"),
)

#: The remainder sentence of a mediation fit's readings (plan sec. 2.1 and 2.2).
MEDIATION_HISTORY_REMAINDER: Final = (
    "A flag on h or r says that mechanism misses structure in the mediators given the "
    "covariates. Its error enters the remainder only multiplied by the outcome regression's "
    "error (Díaz et al. 2021, Theorem 2 as corrected in 2024); drift and the swaps read the "
    "estimate's response."
)

#: The omission of the incremental pseudo-regressions' tested slopes (plan sec. 1.2.1).
INCREMENTAL_PSEUDO_OMISSION: Final = (
    "no tested slope: the pairing of these targets is not derived in X130"
)


def is_mediation(result: Any) -> bool:
    """Whether ``result`` is a :class:`~cleverly.estimators.mediation.MediationResult`."""
    return str(getattr(result, "assessment_family", "")) == "mediation"


def mediation_mechanisms(result: Any) -> list[NodeModel]:
    """The mechanisms of a mediation fit, read from the out-of-fold view before any bound.

    ``g(a | W)`` on ``W``; ``h(a | M, W)`` on ``(M, W)``; with a confounder ``Z``,
    ``q(1 | a, W)`` on ``(A, W)`` and ``r(1 | a, M, W)`` on ``(A, M, W)``, each at the row's
    own arm (plan sec. 2.2). The view is bounded only inside the targeting.
    """
    data, view = result.data, result.nuisance.oof
    n = int(data.n)
    every = np.ones(n, dtype=bool)
    treatment = np.asarray(data.treatment, dtype=np.int64)
    covariates = np.asarray(data.covariates, dtype=float)
    mediators = np.asarray(data.mediators, dtype=float)
    if mediators.ndim == 1:
        mediators = mediators.reshape(-1, 1)
    arms = data.treatment_block(np.asarray(data.treatment, dtype=float))
    arms = np.asarray(arms, dtype=float).reshape(n, -1)
    found = [
        NodeModel("g", "treatment", 0, every, treatment, np.asarray(view.g), covariates),
        NodeModel(
            "h",
            "mediated_treatment",
            0,
            every,
            treatment,
            np.asarray(view.h),
            np.column_stack([mediators, covariates]),
        ),
    ]
    if data.confounder is not None:
        z = np.asarray(data.confounder, dtype=float).astype(np.int64)
        rows = np.arange(n)
        for name, role, matrix, window in (
            ("q", "intermediate", view.q, np.column_stack([arms, covariates])),
            ("r", "mediated_intermediate", view.r, np.column_stack([arms, mediators, covariates])),
        ):
            p = np.asarray(matrix, dtype=float)[rows, treatment]
            found.append(NodeModel(name, role, 0, every, z, np.column_stack([1.0 - p, p]), window))
    return [
        NodeModel(m.name, m.role, m.time, m.rows, omission="constant target")
        if m.labels is not None and np.unique(m.labels).size < 2
        else m
        for m in found
    ]


def mediation_history_check(
    result: Any,
    seed: int,
    plan_only: bool,
    *,
    basis: Any,
    measured: str,
    would_show: str,
    cannot_show: str,
) -> Any:
    """The history test of a mediation fit's mechanisms (plan sec. 1.2.1 and 2.2)."""
    from ._learner_assessment import LearnerCheck

    data = result.data
    reading = ""
    if bool(getattr(data, "is_weighted", False)) or (
        np.ptp(np.asarray(data.weights, dtype=float)) > 0
    ):
        reading = WEIGHTED_DESIGN_HISTORY
    elif not bool(result.cross_fitted):
        reading = IN_SAMPLE_HISTORY
    if reading:
        return LearnerCheck(
            name="history",
            status="refused",
            measured=measured,
            reading=reading,
            would_show=would_show,
            cannot_show=cannot_show,
        )
    return run_history(
        mediation_mechanisms(result),
        cluster=None,
        seed=seed,
        plan_only=plan_only,
        basis=basis,
        measured=measured,
        would_show=would_show,
        cannot_show=cannot_show,
        unit="mechanism",
        lines_after=(MEDIATION_HISTORY_REMAINDER,),
    )


def mediation_pseudo_reports(result: Any) -> tuple[list[Any], list[str]]:
    """The tested slopes of the static ``u`` and ``v`` regressions, and the untested lines.

    ``u_j`` regresses ``b(a', 1, M, W) - b(a', 0, M, W)`` on ``(A, W)``: on a cross-fitted
    fit each row's out-of-fold prediction is paired with the target its own validation fold's
    ``b`` built, which no model fitted on the row saw. ``v_k`` regresses block ``k``'s
    pseudo-outcome on ``(A, W)``, paired the same way, except through block ``k``'s pooled tilt
    coefficients of ``q`` and ``b``, an ``O(1/n)`` per-row leakage (plan sec. 2.3). An
    in-sample fit carries no tested slope. The incremental pseudo-regressions get untested
    lines.
    """
    from ..estimators._mediation_nuisance import arm_design
    from ..learners._fitting import predict_mean
    from .nuisance import _continuous_report

    data, nuisance, targeting = result.data, result.nuisance, result.targeting
    lines: list[str] = []
    reports: list[Any] = []
    if result.functional == "incremental":
        lines.append(
            "The incremental pseudo-regressions (ubar, dv, ds, q2): "
            + INCREMENTAL_PSEUDO_OMISSION
            + "."
        )
        return reports, lines
    if not bool(result.cross_fitted):
        return reports, lines
    folds = np.asarray(nuisance.folds.assignment, dtype=np.int64)
    weights = np.asarray(data.weights, dtype=float)
    treatment = np.asarray(data.treatment, dtype=float)
    covariates = np.asarray(data.covariates, dtype=float)
    observed = arm_design(data, treatment, covariates)
    if data.confounder is not None:
        levels = sorted({code for model in nuisance.models for code in model.u})
        labels = list(data.treatment_levels)
        for level in levels:
            target = np.empty(data.n)
            predicted = np.empty(data.n)
            for fold, model in enumerate(nuisance.models):
                rows = folds == fold
                b = nuisance.views[fold].b
                target[rows] = (b[:, level, 1] - b[:, level, 0])[rows]
                predicted[rows] = predict_mean(model.u[level], observed[rows], "regression")
            reports.append(
                _continuous_report(
                    f"pseudo u[{labels[level]}]", predicted, target, weights, (), folds=folds
                )
            )
    v_target = getattr(targeting, "v_target", None)
    v_observed = getattr(targeting, "v_observed", None)
    if v_target is not None and v_observed is not None:
        names = list(result.estimates)
        for k in range(v_target.shape[1]):
            reports.append(
                _continuous_report(
                    f"pseudo v[{names[k]}]",
                    v_observed[:, k],
                    v_target[:, k],
                    weights,
                    (),
                    folds=folds,
                )
            )
    return reports, lines


def mediation_shared_estimator(result: Any, share: float, seed: int) -> Any:
    """A copy of the fit's estimator whose six role learners train on ``share`` of the rows.

    An unset ``mediated_*`` learner falls back to the treatment or intermediate learner; its
    fallback is resolved and wrapped once, in the role's own wrapper (plan sec. 2.4). Every
    wrapper draws one global fixed-size set of rows (a single stratum).
    """
    from ..learners._training_share import _TrainingShare
    from ..learners.super_learner import resolve_learner

    estimator = copy.copy(result.estimator)
    task = "classification" if result.data.family == "binomial" else "regression"
    strata = np.zeros(int(result.data.n), dtype=np.int64)
    fallback = {
        "mediated_treatment_learner": "treatment_learner",
        "mediated_intermediate_learner": "intermediate_learner",
    }
    original = {attr: getattr(estimator, attr) for attr, _ in MEDIATION_ROLES}
    for attr, role_task in MEDIATION_ROLES:
        spec = original[attr]
        if spec is None and attr in fallback:
            spec = original[fallback[attr]]
        resolved_task = task if role_task is None else role_task
        resolved = resolve_learner(
            spec,
            task="classification" if resolved_task == "classification" else "regression",
            n_folds=estimator.learner_folds,
            random_state=estimator.random_state,
        )
        setattr(
            estimator,
            attr,
            _TrainingShare(
                resolved,
                share=share,
                seed=seed,
                classification=resolved_task == "classification",
                unit_strata=strata,
            ),
        )
    return estimator


def mediation_predictions(result: Any) -> dict[str, np.ndarray]:
    """The out-of-fold predictions a drift reads the movement of, per mechanism."""
    view = result.nuisance.oof
    found = {"g": np.asarray(view.g)[:, -1], "h": np.asarray(view.h)[:, -1]}
    if result.data.confounder is not None:
        found["q"] = np.asarray(view.q)[:, -1]
        found["r"] = np.asarray(view.r)[:, -1]
    found["b"] = np.asarray(view.b).reshape(int(result.data.n), -1)[:, 0]
    return found


def mediation_history_applies(result: Any) -> bool:
    """Whether ``checks=None`` adds the history test: a cross-fitted, unweighted fit."""
    weights = np.asarray(result.data.weights, dtype=float)
    return bool(result.cross_fitted) and not np.ptp(weights) > 0


def mediation_default_estimand(result: Any) -> str:
    """The first effect: ``ide``, ``nde`` or the first ``de_ipsi`` (plan sec. 1.2.1)."""
    from ..estimators.mediation import effect_names, incremental_effect_names

    if result.functional == "incremental":
        candidates = [incremental_effect_names(item.name)[0] for item in result.interventions]
    else:
        candidates = [effect_names(result.functional, result.scale)[0]]
    for name in candidates:
        if name in result.estimates:
            return str(name)
    return str(next(iter(result.estimates)))


#: The ladder's line on a family no registered study has measured (plan sec. 2.5).
LADDER_NOT_MEASURED: Final = (
    "No registered study has measured this ladder's rates on this family, so it gives no "
    "verdict: it is a reading."
)


def ladder_units(result: Any) -> tuple[np.ndarray | None, int]:
    """The sampling units of the ladder: the cluster codes and their count, or rows.

    A clustered fit draws whole clusters and counts ``n`` and ``m`` in clusters, as Part A's
    ladder does (:func:`~cleverly.validation._subsample_ladder.ladder_fractions`).
    """
    cluster = getattr(result.data, "cluster", None)
    if cluster is None:
        return None, int(result.data.n)
    codes = np.unique(np.asarray(cluster), return_inverse=True)[1].reshape(-1)
    return codes, int(codes.max()) + 1


def row_draw(result: Any, rng: np.random.Generator) -> Any:
    """Draw ``int(fraction * n)`` units without replacement: rows, or whole clusters.

    The callable returns the kept rows, the kept-unit count ``m`` and the kept-unit mask.
    """
    codes, n = ladder_units(result)

    def draw(fraction: float) -> tuple[np.ndarray, int, np.ndarray]:
        m = int(fraction * n)
        kept = np.zeros(n, dtype=bool)
        kept[rng.choice(n, size=m, replace=False)] = True
        index = np.flatnonzero(kept if codes is None else kept[codes])
        return index, m, kept

    return draw


def ladder_rungs(
    estimand: str,
    fractions: Sequence[float],
    draw: Any,
    refit: Any,
    read: Any,
    *,
    unit: str = "",
) -> tuple[list[str], dict[str, float]]:
    """Run the ladder's rungs: the reading parts and the values of each rung.

    ``draw(fraction)`` returns the kept rows, the kept-unit count and the kept-unit mask;
    ``refit(index)`` refits on the kept rows; ``read(values, m, kept)`` gives the
    :class:`~cleverly.validation._readings.SubsetReading` of a rung. Each rung draws
    :data:`~cleverly.validation._subsample_ladder.LADDER_DRAWS` subsamples, and a failed or
    non-finite refit is counted and reported, as Part A's ladder does.
    """
    from ._learner_assessment import _point
    from ._subsample_ladder import LADDER_DRAWS

    parts: list[str] = []
    values_out: dict[str, float] = {}
    label = f" {unit}" if unit else ""
    for fraction in fractions:
        values: list[float] = []
        failures, m, kept = 0, 0, None
        for _ in range(LADDER_DRAWS):
            index, m, kept = draw(fraction)
            try:
                value = _point(refit(index)[estimand])
            except Exception:  # a failed refit is counted and reported, as Part A's ladder does
                failures += 1
                continue
            if np.isfinite(value):
                values.append(value)
            else:
                failures += 1
        key = f"rho at {fraction:.3g}"
        values_out[f"failed at {fraction:.3g}"] = float(failures)
        if len(values) < 2:
            parts.append(f"fraction {fraction:.3g}: too few refits succeeded ({failures} failed).")
            continue
        reading = read(values, m, kept)
        values_out[key] = reading.rho
        values_out[key + ", 95% lower"] = reading.lower
        values_out[key + ", 95% upper"] = reading.upper
        values_out[key + ", p-value"] = reading.pvalue
        parts.append(
            f"rho at {fraction:.3g} (m = {m}{label}): {reading.rho:.3f} (95% interval "
            f"{reading.lower:.3f} to {reading.upper:.3f}, p = {reading.pvalue:.3g}"
            + (f"; {failures} refits failed" if failures else "")
            + ")."
        )
    return parts, values_out


def ladder_ran(values: dict[str, float]) -> Literal["ran", "failed"]:
    """The ladder's status: ``ran`` when some rung read, else ``failed``."""
    return "ran" if any(key.startswith("rho at") for key in values) else "failed"


def mediation_ladder_check(
    result: Any, estimand: str, seed: int, plan_only: bool, *, planned: Any
) -> Any:
    """The subsample ladder of a mediation, blip projection or ATMLE fit (plan 2.5).

    A mediation or ATMLE fit draws rows; a blip projection draws whole panel units (its
    rows). A clustered fit draws whole clusters, with ``n`` and ``m`` counted in clusters, as
    Part A's ladder does. Each drawn row keeps its fold label; an ATMLE refit holds the working
    models.

    Every rung is read against Part A's reference ``SE sqrt((n/m - 1) n/(n - 1))`` and sets
    no flag (``flagged=None``).
    """
    from ..learners.crossfit import Folds
    from ._learner_assessment import LearnerCheck, _fit_seed
    from ._readings import subset_reading
    from ._subsample_ladder import LADDER_DRAWS, ladder_fractions

    codes, n = ladder_units(result)
    fractions = ladder_fractions(n)
    total = LADDER_DRAWS * len(fractions)
    base = planned(total, "")
    if plan_only:
        return planned(total, f"Plans {total} refits (fractions {fractions}).")
    blip, atmle = is_blip(result), is_augmented_trial(result)
    estimator: Any = ATMLERefitter(result) if atmle else result.estimator
    if blip:
        estimator = copy.copy(estimator)
        estimator.simultaneous = False
    folds = result.folds if blip else result.fit.folds if atmle else result.nuisance.folds
    fit_seed = _fit_seed(result)
    rng = np.random.default_rng(seed)
    refit_seed = fit_seed if fit_seed is not None else int(rng.integers(0, 2**31 - 1))

    def refit(index: np.ndarray) -> Any:
        sliced = Folds(np.asarray(folds.assignment)[index], folds.n_folds)
        return estimator.refit(
            result.data.subset(index),
            random_state=refit_seed,
            frozen_folds=(sliced,) if blip else sliced,
        )

    se = float(result[estimand].plugin_std_error)
    parts, values_out = ladder_rungs(
        estimand,
        fractions,
        row_draw(result, rng),
        refit,
        lambda values, m, kept: subset_reading(values, std_error=se, n=n, m=m),
        unit="" if codes is None else "clusters",
    )
    parts.append(LADDER_NOT_MEASURED)
    return LearnerCheck(
        name="subsample",
        status=ladder_ran(values_out),
        measured=base.measured,
        reading=" ".join(parts),
        would_show=base.would_show,
        cannot_show=base.cannot_show,
        refits=total,
        values=values_out,
        flagged=None,
    )


# ------------------------------------------------------------------ continuous survival (1.2.2)

#: The study :data:`CS_LADDER_LINE` quotes.
_CS_REFUTER_STUDY: Final = "refuter-calibration-continuous-survival"

#: The registered false-alarm rate of the continuous-survival subset verdict (plan sec. 1.2.2).
CS_LADDER_LINE: Final = (
    "Inside the scope that refuter-calibration-continuous-survival measured, the scalar "
    "subset's verdict rejected 0.076 to 0.093 of fits with nothing wrong (nominal 0.05), so "
    "no rung here gives a verdict."
)

#: Where the hazard calibration is read: the censored PIT readings, not this assessment.
CS_HAZARD_OMISSION: Final = (
    "No hazard calibration here: censored_pit(result) and local_calibration(result) in "
    "cleverly.survival.diagnostics read the calibration of the cause-specific and censoring "
    "curves."
)

#: The remainder sentence of the continuous-survival readings (plan sec. 2.1, REvdL).
CS_REMAINDER: Final = (
    "The propensity and the censoring mechanism enter the estimate's remainder only multiplied "
    "by the cause-specific hazards' errors (Rytgaard, Eriksson and van der Laan 2023, Lemma 1), "
    "so a flag here shows a problem in the propensity, not a biased estimate."
)

#: The drift line of a continuous-survival fit (plan sec. 2.4).
CS_DRIFT_SELECTION_LINE: Final = (
    "Each share refit reruns the hazard library's selection and, without a user treatment "
    "learner, the propensity selection on the thinned units, so the drift includes how those "
    "selections respond to the smaller sample."
)

#: The lead of R-D6, before the estimator's own refusal of the in-sample refit.
CS_GAP_LEAD: Final = "Refused before any refit: the in-sample refit is refused by the estimator: "


def cs_treatment_refusal(estimator: Any, *, cross_fit: bool) -> str | None:
    """The estimator's own refusal of its treatment learner at ``cross_fit``, or ``None``."""
    from ..survival.engine import treatment_learner_refusal

    found = treatment_learner_refusal(estimator.treatment_learner, cross_fit=cross_fit)
    return None if found is None else str(found.refusal.condition)


def is_continuous_survival(result: Any) -> bool:
    """Whether ``result`` is a continuous-time survival fit."""
    return str(getattr(result, "assessment_family", "")) == "continuous_survival"


def cs_folds(result: Any) -> np.ndarray:
    """Each row's outer fold label (one label for an in-sample fit)."""
    folds = getattr(result.estimator, "_outer_folds", None)
    if folds is None:
        return np.zeros(int(result.n), dtype=np.int64)
    return np.asarray(folds, dtype=np.int64)


def cs_propensity_report(result: Any) -> Any:
    """The propensity's report on ``record.p1``, with one intercept per outer fold."""
    from .nuisance import EvaluationBasis, NuisanceDiagnostics, _binary_report

    record = result.record
    arm = np.asarray(record.arm, dtype=float)
    report = _binary_report(
        "propensity",
        np.asarray(record.p1, dtype=float),
        arm,
        np.ones(arm.size),
        (),
        folds=cs_folds(result),
        cluster=None,
    )
    evaluation: EvaluationBasis = "out_of_fold" if record.cross_fitted else "in_sample"
    return NuisanceDiagnostics(
        models=(replace(report, evaluation=evaluation),),
        evaluation=evaluation,
        backend=result.backend,
    )


def cs_selection_line(result: Any) -> str:
    """R-D11: the default propensity selection is a learner choice; name what it chose."""
    selection = result.record.propensity
    if selection is None:
        return ""
    return (
        f"The default propensity selection chose {selection.names[selection.chosen]!r} on the "
        "first fold; the test reads that choice as your learner."
    )


def cs_history_check(
    result: Any,
    seed: int,
    plan_only: bool,
    *,
    basis: Any,
    measured: str,
    would_show: str,
    cannot_show: str,
) -> Any:
    """The history test of the continuous-survival propensity on the baseline covariates."""
    from ._learner_assessment import LearnerCheck

    record = result.record
    if not record.cross_fitted:
        return LearnerCheck(
            name="history",
            status="refused",
            measured=measured,
            reading=IN_SAMPLE_HISTORY,
            would_show=would_show,
            cannot_show=cannot_show,
        )
    p1 = np.asarray(record.p1, dtype=float)
    arm = np.asarray(record.arm, dtype=np.int64)
    model = NodeModel(
        "propensity",
        "treatment",
        0,
        np.ones(arm.size, dtype=bool),
        arm,
        np.column_stack([1.0 - p1, p1]),
        np.asarray(result.data.baseline, dtype=float).reshape(arm.size, -1),
    )
    if np.unique(arm).size < 2:
        model = NodeModel("propensity", "treatment", 0, model.rows, omission="constant target")
    line = cs_selection_line(result)
    return run_history(
        [model],
        cluster=None,
        seed=seed,
        plan_only=plan_only,
        basis=basis,
        measured=measured,
        would_show=would_show,
        cannot_show=cannot_show,
        unit="mechanism",
        lines_after=tuple(item for item in (CS_REMAINDER, line) if item),
    )


def cs_estimator(result: Any) -> Any:
    """The stored estimator, without a bootstrap: every refit reads the Wald SE."""
    return result.estimator._for_estimate_refits()


def cs_shared_estimator(result: Any, share: float, seed: int) -> Any:
    """A copy whose every nuisance fit trains on one global fixed-size share of the units.

    The share applies at the fit sites (every hazard, censoring and propensity fit), and the
    selections' inner folds are drawn on the kept units, so the selections rerun on the thinned
    data (plan sec. 2.4).
    """
    from ..learners._training_share import stratified_kept

    estimator = cs_estimator(result)._copy(result.estimator.random_state)
    n = int(result.n)
    keys = np.random.default_rng(seed).random(n)
    estimator._training_units = stratified_kept(keys, np.zeros(n, dtype=np.int64), share)
    return estimator


def cs_frozen_options(result: Any) -> dict[str, Any]:
    """The fit's fold plan, so a refit on its rows repeats every fold draw."""
    plan = getattr(result.estimator, "_fold_plan", None)
    return {} if plan is None else {"_frozen_plan": plan}


def cs_gap_refusal(result: Any) -> str | None:
    """R-D6: a cross-fitted fit with a user treatment learner refuses the in-sample refit."""
    if not result.record.cross_fitted:
        return None
    text = cs_treatment_refusal(result.estimator, cross_fit=False)
    return None if text is None else CS_GAP_LEAD + text


def cs_ladder_check(result: Any, estimand: str, seed: int, plan_only: bool, *, planned: Any) -> Any:
    """The subsample ladder of a continuous-survival fit: ``flagged=None`` at every rung.

    Units keep their outer folds; a draw the engine's event or follow-up guard refuses is a
    failed refit, counted and reported.
    """
    from ..survival.engine import resample
    from ._continuous_survival_refute import _frozen_folds, _subset_guard
    from ._learner_assessment import LearnerCheck
    from ._readings import subset_reading
    from ._subsample_ladder import LADDER_DRAWS, ladder_fractions

    n = int(result.n)
    fractions = ladder_fractions(n)
    total = LADDER_DRAWS * len(fractions)
    base = planned(total, "")
    if plan_only:
        return planned(total, f"Plans {total} refits (fractions {fractions}).")
    estimator = cs_estimator(result)
    stored = result.estimator
    guard = _subset_guard(stored, result.data, LADDER_DRAWS)
    fit_seed = int(stored.random_state)
    rng = np.random.default_rng(seed)

    def refit(index: np.ndarray) -> Any:
        refused = guard(0, index)
        if refused is not None:
            raise refused
        return estimator.refit(
            resample(result.data, index),
            random_state=fit_seed,
            _frozen_folds=_frozen_folds(stored, index),
        )

    se = float(result[estimand].plugin_std_error)
    parts, values_out = ladder_rungs(
        estimand,
        fractions,
        row_draw(result, rng),
        refit,
        lambda values, m, kept: subset_reading(values, std_error=se, n=n, m=m),
    )
    parts.extend((CS_LADDER_LINE, *pending_limits((_CS_REFUTER_STUDY,))))
    if result.estimator.n_bootstrap:
        parts.append("The refits run with no bootstrap, so the reference is the Wald SE.")
    return LearnerCheck(
        name="subsample",
        status=ladder_ran(values_out),
        measured=base.measured,
        reading=" ".join(parts),
        would_show=base.would_show,
        cannot_show=base.cannot_show,
        refits=total,
        values=values_out,
        flagged=None,
    )


def cs_default_estimand(result: Any) -> str:
    """The first risk difference at the first horizon (plan sec. 1.2.2)."""
    for name in result.estimates:
        if str(name).startswith("ate_regimen["):
            return str(name)
    return str(next(iter(result.estimates)))


def cs_predictions(result: Any) -> dict[str, np.ndarray]:
    """The out-of-fold propensity, whose movement a drift reads."""
    return {"propensity": np.asarray(result.record.p1, dtype=float)}


def cs_default_alternatives() -> dict[str, Any]:
    """A main-terms Cox per hazard role and a main-terms GLM propensity (plan sec. 2.6)."""
    from ..learners import GLM
    from ..survival.cox import CoxHazard

    return {
        "main-terms": {
            "hazard": CoxHazard("main"),
            "censoring": CoxHazard("main"),
            "treatment": GLM(),
        }
    }


#: Why a continuous-time fit's swaps read main-terms choices only (X179-F1 plan sec. 3).
CS_NO_FLEXIBLE_HAZARD: Final = (
    "No flexible hazard learner is available to swap in: the default hazard library is Cox "
    "models, so the swaps read dependence on main-terms choices only."
)


def mediation_default_alternatives(estimator: Any) -> dict[str, Any]:
    """A main-terms GLM in every mediation role, and the default library, each where it differs.

    The default library (a Super Learner in all six roles) is the flexible swap, as on a point
    fit; its cost is stated before the checks run (X179-F1).
    """
    from ..learners import GLM
    from ._learner_assessment import _same_learner

    roles = [getattr(estimator, attr, None) for attr, _ in MEDIATION_ROLES]
    found: dict[str, Any] = {}
    if not all(role is None or _same_learner(role, GLM()) for role in roles):
        found["GLM"] = GLM()
    if not all(role is None for role in roles):
        found["default library"] = None
    return found


def cs_swapped_estimator(result: Any, learner: Any) -> tuple[Any, str | None]:
    """The estimator with ``learner`` in its roles, and the estimator's refusal of it.

    Roles: ``hazard`` (a one-member library for every cause), ``censoring`` and ``treatment``.
    A single learner replaces the treatment learner only. A user treatment learner on an
    in-sample fit is refused as the estimator refuses it.
    """
    estimator = cs_estimator(result)._copy(result.estimator.random_state)
    choices = learner if isinstance(learner, Mapping) else {"treatment": learner}
    for role, value in choices.items():
        key = str(role).removesuffix("_learner").removesuffix("_library")
        if key == "hazard":
            estimator.hazard_library = (value,)
        elif key == "censoring":
            estimator.censoring_library = (value,)
        elif key == "treatment":
            estimator.treatment_learner = value
        else:
            raise ValueError(
                f"a continuous-survival swap names hazard, censoring or treatment; got {role!r}"
            )
    return estimator, cs_treatment_refusal(estimator, cross_fit=estimator.cross_fit)


# ------------------------------------------------------------ continuous longitudinal (1.2.8)

#: R-D2: the refit checks of a continuous-time longitudinal fit.
CL_REFIT_REFUSAL: Final = (
    "Refused: the checks that refit need a replay of the fit's visit-by-visit targeting, "
    "which ContinuousLongitudinalTMLE.refit refuses (roadmap X105 (d))."
)

#: R-D2: the intensities the calibration check does not read.
CL_INTENSITY_OMISSION: Final = (
    "No intensity calibration here: censored_pit(result) and local_calibration(result) in "
    "cleverly.survival.diagnostics read the visit, death and censoring intensities along each "
    "unit's path."
)

#: The rows a decision visit needs before the history test reads it (plan 1.2.8).
CL_MIN_VISIT_ROWS: Final = 20

#: What the per-visit history test measures.
CL_HISTORY_MEASURED: Final = (
    "The treatment mechanism at each decision visit, against its own window (baseline "
    "covariates, the visit's covariates, the previous treatment, the visit index and time): "
    "whether the out-of-fold residuals project on the window beyond the plug-in redraw null, "
    "one node per decision visit, one row per unit, Bonferroni over the tested visits."
)


def is_continuous_longitudinal(result: Any) -> bool:
    """Whether ``result`` is a continuous-time longitudinal fit."""
    return str(getattr(result, "assessment_family", "")) == "continuous_longitudinal"


def _cl_rows(result: Any) -> Any:
    rows = getattr(result.record, "treatment_rows", None)
    if rows is None:
        raise ValueError(
            "this result keeps no decision-visit treatment rows; refit it with this version"
        )
    return rows


def cl_propensity_report(result: Any) -> Any:
    """The treatment mechanism's report over the decision-visit rows.

    One intercept per outer fold, and the unit as the cluster of the slope's standard error:
    a unit contributes one row per decision visit.
    """
    from .nuisance import EvaluationBasis, NuisanceDiagnostics, _binary_report

    rows = _cl_rows(result)
    labels = np.asarray(rows.treatment, dtype=float)
    report = _binary_report(
        "treatment at the visits",
        np.asarray(rows.p1, dtype=float),
        labels,
        np.ones(labels.size),
        (),
        folds=np.asarray(rows.fold, dtype=np.int64),
        cluster=np.asarray(rows.unit, dtype=np.int64),
    )
    evaluation: EvaluationBasis = "out_of_fold" if result.record.cross_fitted else "in_sample"
    return NuisanceDiagnostics(
        models=(replace(report, evaluation=evaluation),),
        evaluation=evaluation,
        backend=getattr(result, "backend", None),
    )


def cl_visit_models(result: Any) -> list[NodeModel]:
    """One node model per decision visit, or its omission."""
    rows = _cl_rows(result)
    visit = np.asarray(rows.visit, dtype=np.int64)
    labels = np.asarray(rows.treatment, dtype=np.int64)
    p1 = np.asarray(rows.p1, dtype=float)
    probabilities = np.column_stack([1.0 - p1, p1])
    window = np.asarray(rows.window, dtype=float)
    found: list[NodeModel] = []
    for k in np.unique(visit):
        mask = visit == k
        name = f"treatment at visit {int(k)}"
        count = int(mask.sum())
        if count < CL_MIN_VISIT_ROWS:
            omission = f"{count} rows, fewer than {CL_MIN_VISIT_ROWS}"
            found.append(NodeModel(name, "treatment", int(k), mask, omission=omission))
        elif np.unique(labels[mask]).size < 2:
            found.append(NodeModel(name, "treatment", int(k), mask, omission="constant target"))
        else:
            found.append(NodeModel(name, "treatment", int(k), mask, labels, probabilities, window))
    return found


def cl_history_check(
    result: Any,
    seed: int,
    plan_only: bool,
    *,
    basis: Any,
    would_show: str,
    cannot_show: str,
) -> Any:
    """The per-visit history test of the treatment mechanism (plan 1.2.8)."""
    from ._learner_assessment import LearnerCheck

    if not result.record.cross_fitted:
        return LearnerCheck(
            name="history",
            status="refused",
            measured=CL_HISTORY_MEASURED,
            reading=IN_SAMPLE_HISTORY,
            would_show=would_show,
            cannot_show=cannot_show,
        )
    return run_history(
        cl_visit_models(result),
        cluster=None,
        seed=seed,
        plan_only=plan_only,
        basis=basis,
        measured=CL_HISTORY_MEASURED,
        would_show=would_show,
        cannot_show=cannot_show,
        unit="node",
        lines_after=(CL_INTENSITY_OMISSION,),
    )


# ------------------------------------------------------------------------- blip (1.2.3)

#: The roles a blip projection's share wraps, with their task (``None``: the outcome's).
BLIP_ROLES: Final[tuple[tuple[str, str | None], ...]] = (
    ("outcome_learner", None),
    ("pseudo_learner", "regression"),
    ("treatment_learner", "classification"),
    ("censoring_learner", "classification"),
    ("competing_learner", "classification"),
)

#: The pre-node retention fit, which the per-node checks do not read on their own.
BLIP_RETENTION_OMISSION: Final = (
    "The pre-node retention fit (the censoring before each node, fitted on the full panel) is "
    "not tested in this version; its error enters the projection through the weight "
    "1 / pi_bar_{t-1}."
)


#: The calibration check's line on the pre-node retention, which it tests as members.
BLIP_RETENTION_MEMBERS: Final = (
    "The pre-node retention fit (the censoring before each node, fitted on the full panel) is "
    "tested as inverse-weight members in the same family: each step's factor (once, where a "
    "node fit reads the same model) and, over two or more steps, their running product; its "
    "error enters the projection through the weight 1 / pi_bar_{t-1}, which has no "
    "calibration slope of its own."
)


def is_blip(result: Any) -> bool:
    """Whether ``result`` is a blip projection."""
    return str(getattr(result, "assessment_family", "")) == "blip"


def _node_label(result: Any, index: int) -> str:
    return f"node {result.config.nodes[index].time}"


def blip_calibration_reports(result: Any) -> tuple[list[Any], list[str], list[str]]:
    """Every node fit's tested reports, their names prefixed by the node, and the lines."""
    from . import _learner_longitudinal as longitudinal

    tested: list[Any] = []
    names: list[str] = []
    for index, fit in enumerate(result._node_fits):
        models, labels = longitudinal.calibration_reports(fit)
        tested.extend(models)
        names.extend(f"{_node_label(result, index)}: {label}" for label in labels)
    lines = [BLIP_RETENTION_OMISSION] if getattr(result, "retention", None) is not None else []
    return tested, names, lines


def blip_history_applies(result: Any) -> bool:
    """Whether any node fit's history test applies."""
    from . import _learner_longitudinal as longitudinal

    return any(longitudinal.history_applies(fit) for fit in result._node_fits)


def blip_history_check(
    result: Any,
    seed: int,
    plan_only: bool,
    *,
    basis: Any,
    measured: str,
    would_show: str,
    cannot_show: str,
) -> Any:
    """Part C's history test on every node fit, one Bonferroni family over every node."""
    from ._learner_assessment import LearnerCheck
    from ._learner_longitudinal import in_sample, node_models

    # The fold count is on the record; reading it rebuilds no sub-panel.
    if all(in_sample(fit) for fit in result._node_fits.slim):
        return LearnerCheck(
            name="history",
            status="refused",
            measured=measured,
            reading=IN_SAMPLE_HISTORY,
            would_show=would_show,
            cannot_show=cannot_show,
        )
    models: list[NodeModel] = []
    for index, fit in enumerate(result._node_fits):
        label = _node_label(result, index)
        for model in node_models(fit, basis):
            models.append(replace(model, name=f"{label}: {model.name}"))
    lines = [BLIP_RETENTION_OMISSION] if getattr(result, "retention", None) is not None else []
    return run_history(
        models,
        cluster=result.data.cluster,
        seed=seed,
        plan_only=plan_only,
        basis=basis,
        measured=measured,
        would_show=would_show,
        cannot_show=cannot_show,
        lines_after=tuple(lines),
    )


def blip_shared_estimator(result: Any, share: float, seed: int) -> Any:
    """A copy of the blip estimator whose every role trains on ``share`` of the units.

    One seed wraps every role, so each node panel, each role, fold and the pre-node stage keep
    one global set of panel units (Part C's unit thinning). Unset fallbacks are resolved
    first, as the estimator resolves them, so the wrapped learner is the one that would run.
    """
    from ..learners._training_share import _TrainingShare
    from ..learners.super_learner import resolve_learner

    estimator = copy.copy(result.estimator)
    estimator.simultaneous = False
    folds = int(getattr(estimator, "learner_folds", 5))
    outcome_task = "classification" if result.data.family == "binomial" else "regression"
    original = {attr: getattr(estimator, attr, None) for attr, _ in BLIP_ROLES}
    fallback = {
        "pseudo_learner": original["outcome_learner"],
        "censoring_learner": original["treatment_learner"],
        "competing_learner": original["censoring_learner"]
        if original["censoring_learner"] is not None
        else original["treatment_learner"],
    }
    for attr, task in BLIP_ROLES:
        if attr == "pseudo_learner" and original[attr] is None:
            # Unset, the node fits regress with the outcome learner and the pre-node stage
            # falls back to it: both then read the wrapped outcome learner.
            continue
        role_task = outcome_task if task is None else task
        # A set learner is wrapped as given: the estimator resolves it per use, and a
        # classification resolution of the outcome learner would refuse its fractional
        # pseudo-outcomes. An unset role takes its fallback, or the default, resolved.
        given = original[attr] if original[attr] is not None else fallback.get(attr)
        resolved = (
            given
            if given is not None
            else resolve_learner(
                None,
                task=role_task,  # type: ignore[arg-type]
                n_folds=folds,
                random_state=result.config.fit_seed,
            )
        )
        setattr(
            estimator,
            attr,
            _TrainingShare(
                resolved, share=share, seed=seed, classification=role_task == "classification"
            ),
        )
    return estimator


def blip_frozen_options(result: Any) -> dict[str, Any]:
    """The fit's realized split and seed, so a refit on the fit's rows repeats the fit."""
    return {"frozen_folds": (result.folds,), "frozen_seeds": (result.config.fit_seed,)}


#: R-D3: an artifact that keeps no estimator to refit.
NO_STORED_ESTIMATOR: Final = (
    "Refused: this result keeps no estimator (or no working models) to refit; refit it with "
    "this version."
)


# --------------------------------------------------------------- augmented trial (1.2.5)

#: The line every ATMLE refit reading carries (plan 1.2.5).
ATMLE_FROZEN_LINE: Final = (
    "The working model is held at the fit's selection; the selection's own variability belongs "
    "to the estimator, not to a learner, and no check reads it."
)

#: The line the ATMLE history test carries (plan 1.2.5).
ATMLE_HISTORY_LINE: Final = (
    "The null treats trial membership as a Bernoulli draw given the covariates and the arm; "
    "trial and external samples of fixed sizes break that, so this test reads conservatively "
    "even for a correct mechanism."
)

#: How an ATMLE share thins its rows (plan 2.4).
ATMLE_SHARE_LINE: Final = (
    "Every nuisance fit of a share refit trains on one global set of rows: the trial and "
    "external rows are its strata, each keeping floor(f n_s) of its rows, so neither sample "
    "vanishes."
)

#: The overfit gap on the cross-validated form.
ATMLE_CV_GAP: Final = (
    "Refused: form='cv' selects one working model per outer fold, and an in-sample refit has "
    "no folds to hold them; fit form='pooled' to read the gap."
)

#: The roles of an ATMLE fit, by the attribute the refit adapter keeps and the result's key.
ATMLE_ROLES: Final[tuple[tuple[str, str], ...]] = (
    ("outcome_learner", "outcome"),
    ("treatment_learner", "treatment"),
    ("source_learner", "trial membership"),
    ("missingness_learner", "missingness"),
)


def is_augmented_trial(result: Any) -> bool:
    """Whether ``result`` is an adaptive TMLE fit of a trial with external data."""
    return str(getattr(result, "assessment_family", "")) == "augmented_trial"


def atmle_has_working_models(result: Any) -> bool:
    """Whether the fit stores the working models a frozen refit needs (R-D7)."""
    return bool(getattr(result.fit, "working_models", ()))


class ATMLERefitter:
    """The estimator interface the learner checks refit an ATMLE fit through.

    Each role learner is an attribute, so the share and the swaps set it as on any estimator;
    :meth:`refit` runs :func:`~cleverly.estimators.atmle_result.refit_trial_effect` with the
    fit's working models frozen.

    Parameters
    ----------
    result : AdaptiveTMLEResult
        The fit.
    """

    def __init__(self, result: Any) -> None:
        self.result = result
        for attr, key in ATMLE_ROLES:
            setattr(self, attr, result.learners.get(key))
        self.single = bool(result.fit.folds.is_single)

    def _learners(self) -> dict[str, Any]:
        """The learner of every role the fit has, by role key.

        A role the fit has is passed even at ``None``, which is the default library (the
        swaps' ``"default library"`` set); a role the fit lacks (missingness under observed
        outcomes) is passed only when set.
        """
        return {
            key: getattr(self, attr)
            for attr, key in ATMLE_ROLES
            if key in self.result.learners or getattr(self, attr) is not None
        }

    def refit(
        self,
        data: Any,
        *,
        random_state: int | None = None,
        frozen_folds: Any = None,
        **_: Any,
    ) -> Any:
        """Refit on ``data`` with this adapter's learners and the frozen working models."""
        from ..estimators.atmle_result import refit_trial_effect
        from ..learners.crossfit import Folds

        result = self.result
        learners = self._learners()
        if frozen_folds is not None:
            folds = frozen_folds
        elif self.single == bool(result.fit.folds.is_single) and int(data.n) == int(result.n):
            folds = result.fit.folds
        elif self.single:
            folds = Folds.single(int(data.n))
        else:
            from ..estimators.atmle import stratified_partition

            folds = stratified_partition(
                data.source.astype(float),
                data.outcome,
                data.observed if "missingness" in learners else None,
                "binomial" if data.family == "binomial" else "gaussian",
                5,
                int(result.provenance.random_state),
            )
        del random_state  # the selection's seed is the fit's: its models are frozen
        return refit_trial_effect(result, data=data, learners=learners, folds=folds)

    def _planned_refit(self, data: Any, **_: Any) -> Any:
        """The learner fits of :meth:`refit` on the fit's own rows, counted without fitting.

        The working models are frozen and selected by a lasso that fits no learner, so the
        refit makes the fits of the trial effect's nuisances with this adapter's learners.
        """
        from ..estimators.atmle_result import plan_trial_effect

        result = self.result
        if int(data.n) != int(result.n):
            raise ValueError("the trial effect's refit is priced on the fit's own rows only")
        keys = {key: attr for attr, key in ATMLE_ROLES}
        overrides: dict[str, Any] = {
            keys[key]: learner for key, learner in self._learners().items()
        }
        if self.single != bool(result.fit.folds.is_single):
            # The overfit gap's other mode: one in-sample fit, or the fit's K folds.
            overrides["cross_fit"] = not self.single
            overrides["split_plan"] = None
            if not self.single:
                overrides["n_folds"] = 5
        method = cast("Any", _MethodWithLearners(result.method, overrides))
        return plan_trial_effect(result.identified_effect, method)


class _MethodWithLearners:
    """A trial method whose engine request carries other role learners; else the method."""

    def __init__(self, method: Any, learners: Mapping[str, Any]) -> None:
        self._method = method
        self._learners = dict(learners)

    def estimator_kwargs(self, **options: Any) -> dict[str, Any]:
        return {**self._method.estimator_kwargs(**options), **self._learners}

    def __getattr__(self, name: str) -> Any:
        return getattr(self._method, name)


def atmle_shared_estimator(result: Any, share: float, seed: int) -> Any:
    """The adapter with every role learner wrapped in one global row share.

    The trial and external rows are the strata of the share (plan 2.4): each keeps
    ``floor(share * n_s)`` of its rows, the smallest keys of one global draw, so neither
    sample can vanish or drift far from the share as a Bernoulli draw over rows could.
    """
    from ..learners._training_share import _TrainingShare

    adapter = ATMLERefitter(result)
    binomial = result.data.family == "binomial"
    strata = np.asarray(result.data.source, dtype=np.int64)
    for attr, _ in ATMLE_ROLES:
        learner = getattr(adapter, attr)
        if learner is None:
            continue
        classification = attr != "outcome_learner" or binomial
        setattr(
            adapter,
            attr,
            _TrainingShare(
                learner,
                share=share,
                seed=seed,
                classification=classification,
                unit_strata=strata,
            ),
        )
    return adapter


def _atmle_parts(result: Any) -> dict[str, Any]:
    fit, data = result.fit, result.data
    a = np.asarray(data.treatment, dtype=float)
    s = np.asarray(data.source, dtype=float)
    observed = (
        None
        if fit.out_of_fold is None or fit.out_of_fold.g_delta is None
        else (np.asarray(data.observed, dtype=bool))
    )
    return {
        "a": a,
        "s": s,
        "w": np.asarray(data.covariates, dtype=float).reshape(a.size, -1),
        "y": np.asarray(data.outcome, dtype=float),
        "observed": observed,
        "controls_only": bool(fit.diagnostics.controls_only),
        "folds": np.asarray(fit.folds.assignment, dtype=np.int64),
    }


def _raw_missingness(result: Any) -> np.ndarray:
    """The cross-fitted ``P(Delta = 1 | S, W, A)`` before its lower bound (plan 2.2)."""
    raw = result.fit.missingness_raw
    if raw is None:
        raise ValueError("this ATMLE fit stores no unbounded missingness probability")
    return np.asarray(raw, dtype=float)


def atmle_nuisance_report(result: Any) -> Any:
    """Every ATMLE nuisance's report, out of fold, with fold intercepts (plan 1.2.5)."""
    from .nuisance import (
        EvaluationBasis,
        NuisanceDiagnostics,
        _binary_report,
        _continuous_report,
    )

    fit = result.fit
    parts = _atmle_parts(result)
    a, s, y, folds = parts["a"], parts["s"], parts["y"], parts["folds"]
    ones = np.ones(a.size)
    models = [
        _binary_report(
            "treatment mechanism g",
            np.asarray(fit.treatment_probability, dtype=float),
            a,
            ones,
            (),
            folds=folds,
            cluster=None,
        ),
        _binary_report(
            "trial membership pi",
            np.asarray(fit.source_probability, dtype=float),
            s,
            ones,
            (),
            folds=folds,
            cluster=None,
        ),
    ]
    if fit.source_raw is not None:
        raw = np.asarray(fit.source_raw, dtype=float)
        if parts["controls_only"]:
            # Pi(W, 1) = 1 is fixed; Pi(W, 0) is fitted on the control rows.
            models.append(
                _binary_report(
                    "trial membership Pi(W, 0)",
                    raw[:, 0],
                    s,
                    ones,
                    (),
                    folds=folds,
                    cluster=None,
                    mask=a == 0.0,
                )
            )
        else:
            models.append(
                _binary_report(
                    "trial membership Pi(W, A)",
                    np.where(a == 1.0, raw[:, 1], raw[:, 0]),
                    s,
                    ones,
                    (),
                    folds=folds,
                    cluster=None,
                )
            )
    oof = fit.out_of_fold
    if oof is not None:
        observed = parts["observed"]
        binomial = result.data.family == "binomial"
        if observed is None:
            for name, values in (("outcome theta(W)", oof.theta), ("outcome Qt(W, A)", oof.qt)):
                if binomial:
                    report = _binary_report(
                        name,
                        np.asarray(values, dtype=float),
                        y,
                        ones,
                        (),
                        folds=folds,
                        cluster=None,
                    )
                else:
                    report = _continuous_report(
                        name, np.asarray(values, dtype=float), y, ones, (), folds=folds
                    )
                models.append(report)
        else:
            q = np.asarray(oof.q, dtype=float)
            y_seen = np.where(observed, y, 0.0)
            models.append(
                _binary_report(
                    "outcome Q(S, W, A)",
                    q,
                    y_seen,
                    ones,
                    (),
                    folds=folds,
                    cluster=None,
                    mask=observed,
                )
                if binomial
                else _continuous_report(
                    "outcome Q(S, W, A)", q, y_seen, ones, (), folds=folds, mask=observed
                )
            )
            models.append(
                _binary_report(
                    "missingness g_delta",
                    _raw_missingness(result),
                    observed.astype(float),
                    ones,
                    (),
                    folds=folds,
                    cluster=None,
                )
            )
    evaluation: EvaluationBasis = "in_sample" if fit.folds.is_single else "out_of_fold"
    return NuisanceDiagnostics(
        models=tuple(replace(model, evaluation=evaluation) for model in models),
        evaluation=evaluation,
        backend=getattr(result.data, "backend", None),
    )


def atmle_mechanisms(result: Any) -> list[NodeModel]:
    """The binary mechanisms the ATMLE history test reads, each on its own window."""
    fit = result.fit
    parts = _atmle_parts(result)
    a, s, w = parts["a"], parts["s"], parts["w"]
    n = a.size
    every = np.ones(n, dtype=bool)

    def model(
        name: str, rows: np.ndarray, labels: np.ndarray, p1: np.ndarray, x: np.ndarray
    ) -> NodeModel:
        labels = labels.astype(np.int64)
        if np.unique(labels[rows]).size < 2:
            return NodeModel(name, "treatment", 0, rows, omission="constant target")
        return NodeModel(name, "treatment", 0, rows, labels, np.column_stack([1 - p1, p1]), x)

    found = [
        model("treatment mechanism g", every, a, np.asarray(fit.treatment_probability), w),
        model("trial membership pi", every, s, np.asarray(fit.source_probability), w),
    ]
    if fit.source_raw is not None:
        raw = np.asarray(fit.source_raw, dtype=float)
        if parts["controls_only"]:
            found.append(model("trial membership Pi(W, 0)", a == 0.0, s, raw[:, 0], w))
        else:
            own = np.where(a == 1.0, raw[:, 1], raw[:, 0])
            found.append(model("trial membership Pi(W, A)", every, s, own, np.column_stack([w, a])))
    observed = parts["observed"]
    if observed is not None and fit.out_of_fold is not None:
        found.append(
            model(
                "missingness g_delta",
                every,
                observed.astype(np.int64),
                _raw_missingness(result),
                np.column_stack([s, w, a]),
            )
        )
    return found


def atmle_history_check(
    result: Any,
    seed: int,
    plan_only: bool,
    *,
    basis: Any,
    measured: str,
    would_show: str,
    cannot_show: str,
) -> Any:
    """The ATMLE history test over its mechanisms, one family (plan 1.2.5)."""
    from ._learner_assessment import LearnerCheck

    if result.fit.folds.is_single:
        return LearnerCheck(
            name="history",
            status="refused",
            measured=measured,
            reading=IN_SAMPLE_HISTORY,
            would_show=would_show,
            cannot_show=cannot_show,
        )
    return run_history(
        atmle_mechanisms(result),
        cluster=None,
        seed=seed,
        plan_only=plan_only,
        basis=basis,
        measured=measured,
        would_show=would_show,
        cannot_show=cannot_show,
        unit="mechanism",
        lines_after=(ATMLE_HISTORY_LINE,),
    )


def atmle_predictions(result: Any) -> dict[str, np.ndarray]:
    """The movement entries of an ATMLE fit: each nuisance on every row."""
    fit = result.fit
    found = {
        "g": np.asarray(fit.treatment_probability, dtype=float),
        "pi": np.asarray(fit.source_probability, dtype=float),
    }
    if fit.source_raw is not None:
        raw = np.asarray(fit.source_raw, dtype=float)
        found["Pi(W, 0)"] = raw[:, 0]
        if not fit.diagnostics.controls_only:
            found["Pi(W, 1)"] = raw[:, 1]
    oof = fit.out_of_fold
    if oof is not None:
        found["theta"] = np.asarray(oof.theta, dtype=float)
        found["Qt"] = np.asarray(oof.qt, dtype=float)
    if fit.missingness_raw is not None:
        found["g_delta"] = np.asarray(fit.missingness_raw, dtype=float)
    return found


# --------------------------------------------------------------- sampling designs (1.2.7)

#: R-D9: the ladder on a replicate-weight design.
REPLICATE_LADDER_REFUSAL: Final = (
    "Refused: the subsample ladder refuses a fit with replicate weights: its reference would "
    "treat PSUs within design strata as independent draws, which X130 has not shown for "
    "replicate designs."
)

#: The derivation every design reading names (plan 2.7).
DESIGN_DERIVED_LINE: Final = (
    "The design thinning is derived from the design's sampling model, not taken from a source "
    "that studies subsampling of the design."
)


@dataclass(frozen=True)
class DesignThinning:
    """How a share refit and the ladder thin a sampling design (X130 Part D plan, 1.2.7).

    Parameters
    ----------
    kind : {"replicate", "two_phase", "case_control_unmatched", "case_control_matched"}
        The design.
    groups : ndarray of int
        ``(n,)`` each row's design unit, coded ``0, ..., G - 1``.
    strata : ndarray of int
        ``(G,)`` each design unit's thinning stratum.
    unit : str
        The design unit's name in the readings.
    lines : tuple of str
        What the readings say about the thinning.
    phase_two : ndarray of bool or None, default=None
        ``(G,)`` whether each design unit is in phase two, on a two-phase design; the
        preflight checks the phase-two count a share keeps in each stratum.
    """

    kind: str
    groups: np.ndarray
    strata: np.ndarray
    unit: str
    lines: tuple[str, ...]
    phase_two: np.ndarray | None = None


#: The most sampling strata a two-phase thinning keeps; a declared ``pi(V)`` with more levels
#: (a continuous one) or more combinations of the discrete phase-one columns thin as one
#: stratum (plan 1.2.7, too-small strata).
MAX_SAMPLING_STRATA: Final = 20

#: The smallest share a check thins at, the smaller of the drift shares 1/2 and 1/4.
SMALLEST_SHARE: Final = 0.25


def _two_phase_strata(
    candidate: np.ndarray, phase_two: np.ndarray, source: str
) -> tuple[np.ndarray, str]:
    """The thinning strata, or one stratum with the reason, when ``candidate`` is too fine.

    A share keeps ``floor(share n_s)`` units of a stratum, so a stratum with fewer than
    ``1 / SMALLEST_SHARE`` units, or fewer phase-two units, would lose every unit (or every
    phase-two unit) at the smallest share, and more than :data:`MAX_SAMPLING_STRATA` levels
    are one-unit strata in practice. Thinning then falls back to one stratum and says so.
    """
    n = candidate.size
    levels = int(candidate.max()) + 1 if n else 0
    need = math.ceil(1.0 / SMALLEST_SHARE - 1e-12)
    sizes = np.bincount(candidate, minlength=levels)
    seen = np.bincount(candidate, weights=phase_two.astype(float), minlength=levels)
    if levels > MAX_SAMPLING_STRATA:
        reason = f"{levels} levels, more than {MAX_SAMPLING_STRATA}"
    elif levels > 1 and (sizes.min() < need or seen.min() < need):
        reason = f"a stratum with fewer than {need} cohort members or phase-two members"
    else:
        return candidate, source
    return (
        np.zeros(n, dtype=np.int64),
        f"{source} give {reason}, so the thinning falls back to one stratum",
    )


def _first_per_group(groups: np.ndarray, values: np.ndarray) -> np.ndarray:
    count = int(groups.max()) + 1
    out = np.zeros(count, dtype=values.dtype)
    out[groups[::-1]] = values[::-1]
    return out


def _codes(values: np.ndarray) -> np.ndarray:
    return np.unique(values, axis=0, return_inverse=True)[1].reshape(-1).astype(np.int64)


def _discrete_columns(matrix: np.ndarray, max_levels: int = 20) -> list[int]:
    found = []
    for j in range(matrix.shape[1]):
        column = matrix[:, j]
        levels = np.unique(column[np.isfinite(column)])
        if levels.size <= max_levels and np.allclose(levels, np.round(levels)):
            found.append(j)
    return found


def design_thinning(data: Any) -> DesignThinning | None:
    """The design units and strata of ``data``'s sampling design, or ``None`` without one."""
    n = int(data.n)
    replicates = getattr(data, "replicates", None)
    if replicates is not None:
        groups = _codes(np.asarray(replicates.groups))
        if replicates.strata is not None:
            strata = _codes(_first_per_group(groups, np.asarray(replicates.strata)))
            lines: tuple[str, ...] = ("The PSUs are thinned within the declared survey strata.",)
        else:
            strata = np.zeros(int(groups.max()) + 1, dtype=np.int64)
            lines = (
                "No survey strata are declared, so the PSUs are thinned unstratified; "
                "half-sample pairs are not derived from the replicate columns.",
            )
        return DesignThinning("replicate", groups, strata, "PSU", (*lines, DESIGN_DERIVED_LINE))
    record = getattr(data, "two_phase", None)
    if record is not None:
        groups = np.arange(n, dtype=np.int64)
        phase_two = np.asarray(record.phase_two, dtype=bool).reshape(-1)
        if record.sampling_probability is not None:
            # A declared pi(V) is constant within its sampling strata.
            strata = _codes(np.round(np.asarray(record.sampling_probability, dtype=float), 12))
            source = "the declared sampling probability's levels"
        else:
            columns = _discrete_columns(np.asarray(record.phase_one, dtype=float))
            strata = (
                _codes(np.asarray(record.phase_one, dtype=float)[:, columns])
                if columns
                else np.zeros(n, dtype=np.int64)
            )
            names = [record.phase_one_names[j] for j in columns]
            source = (
                "the discrete phase-one columns " + ", ".join(names)
                if names
                else "no discrete phase-one column, so one stratum"
            )
        strata, source = _two_phase_strata(strata, phase_two, source)
        lines = (
            "Cohort members, phase-two status kept, are thinned within the phase-two sampling "
            f"strata ({source}).",
            "The read models Bernoulli phase-two sampling; a second phase of fixed size drawn "
            "without replacement is outside it.",
        )
        return DesignThinning(
            "two_phase",
            groups,
            strata,
            "cohort member",
            (*lines, DESIGN_DERIVED_LINE),
            phase_two=phase_two,
        )
    record = getattr(data, "case_control", None)
    if record is not None:
        if record.design == "unmatched":
            groups = np.arange(n, dtype=np.int64)
            strata = (np.asarray(data.outcome, dtype=float) == 1.0).astype(np.int64)
            lines = (
                "Rows are thinned within the outcome strata, and J is recomputed from the kept "
                "counts.",
            )
            return DesignThinning(
                "case_control_unmatched", groups, strata, "row", (*lines, DESIGN_DERIVED_LINE)
            )
        groups = _codes(np.asarray(data.cluster))
        strata = np.zeros(int(groups.max()) + 1, dtype=np.int64)
        lines = ("Whole matched sets are kept or dropped, so J and q0(1 | m) are unchanged.",)
        return DesignThinning(
            "case_control_matched", groups, strata, "matched set", (*lines, DESIGN_DERIVED_LINE)
        )
    return None


def design_preflight(
    design: DesignThinning, shares: Sequence[float], *, name: str = "share"
) -> dict[float, str]:
    """The shares a design cannot thin at, with the omission text (plan 1.2.7, preflight).

    A share is omitted when some non-empty stratum keeps no design unit, or, on a two-phase
    design, when ``floor(share * n_{s, C=1})`` is zero in some stratum with phase-two units, so
    the kept units could hold no phase-two unit there and the positivity of ``pi(V)`` would
    fail. Both counts depend on the share and the stratum counts only, so the omission is
    known before any refit; ``name`` is ``"share"`` for drift and ``"fraction"`` for the
    ladder.
    """
    from ..learners._training_share import share_label

    sizes = np.bincount(design.strata)
    seen = (
        None
        if design.phase_two is None
        else np.bincount(
            design.strata, weights=design.phase_two.astype(float), minlength=sizes.size
        ).astype(np.int64)
    )
    omitted: dict[float, str] = {}
    for share in shares:
        label = f"{name} {share_label(share)}"
        empty = [
            int(s)
            for s, size in enumerate(sizes)
            if size > 0 and math.floor(share * size + 1e-12) == 0
        ]
        if empty:
            smallest = int(min(sizes[s] for s in empty))
            omitted[share] = (
                f"{label} keeps no {design.unit} of a {smallest}-{design.unit} stratum "
                f"({_strata_named(empty)})"
            )
            continue
        if seen is None:
            continue
        short = [
            int(s)
            for s, count in enumerate(seen)
            if count > 0 and math.floor(share * count + 1e-12) == 0
        ]
        if short:
            smallest = int(min(seen[s] for s in short))
            omitted[share] = (
                f"{label} keeps too few phase-two members for the positivity of pi(V): "
                f"floor({share_label(share)} x {smallest}) = 0 in {_strata_named(short)}"
            )
    return omitted


def _strata_named(strata: Sequence[int]) -> str:
    return (
        f"strata {strata[0] + 1}-{strata[-1] + 1}"
        if len(strata) > 1
        else f"stratum {strata[0] + 1}"
    )


def realized_share_line(design: DesignThinning, share: float) -> str:
    """The largest ``|m_s / n_s - share|`` over the strata, as the reading reports it."""
    sizes = np.bincount(design.strata)
    sizes = sizes[sizes > 0]
    deviation = float(np.max(np.abs(np.floor(share * sizes) / sizes - share)))
    return f"at f = {share:g} the largest |m_s / n_s - f| over the strata is {deviation:.3f}"


def stratified_reference_sd(influence: np.ndarray, strata: np.ndarray, kept: np.ndarray) -> float:
    """The per-stratum reference SD of ``psi_subsample - psi_full`` (plan 2.5).

    ``sqrt(sum_h W_h^2 S_h^2 (1/m_h - 1/n_h))`` with ``W_h = n_h / n``, ``S_h^2`` the
    ``n_h - 1``-denominator variance of the influence contributions in stratum ``h`` and
    ``m_h`` the realized kept count. ``influence``, ``strata`` and ``kept`` are per design
    unit; on a design whose unit is a row, the row's influence contribution.
    """
    values = np.asarray(influence, dtype=float)
    labels = np.asarray(strata)
    n = values.size
    total = 0.0
    for h in np.unique(labels):
        members = labels == h
        n_h = int(members.sum())
        m_h = int(np.count_nonzero(kept[members]))
        if n_h < 2 or m_h == 0 or m_h >= n_h:
            continue
        s2 = float(np.var(values[members], ddof=1))
        total += (n_h / n) ** 2 * s2 * (1.0 / m_h - 1.0 / n_h)
    return float(np.sqrt(total))


def ladder_contributions(result: Any, estimand: str, design: DesignThinning) -> np.ndarray:
    """Each design unit's influence contribution, as the per-stratum reference reads it.

    The stored curve is on the estimate's inference scale (the log scale of a ratio), where
    ``plugin_std_error`` is its ``n - 1``-denominator SD over ``sqrt(n)``. On design I the
    stored curve is already stratum-centred and scaled by
    ``s_y = sqrt(n_y / (n_y - 1)) sqrt((n - 1) / n)``
    (:func:`~cleverly.estimators.two_phase.case_control_estimates`), so ``s_y`` is divided out
    here: :func:`stratified_reference_sd` applies the ``n_h - 1`` denominator itself. The
    prevalence term of an estimated ``q_0`` is constant within each outcome stratum, so the
    within-stratum variance removes it (plan 2.5). The reference is built from these
    contributions, never from the reported SE.
    """
    influence = np.asarray(result[estimand].influence_curve, dtype=float)
    if design.kind == "case_control_unmatched":
        labels = design.strata[design.groups]
        n = influence.size
        sizes = np.bincount(labels).astype(float)
        s_y = np.sqrt(sizes / (sizes - 1.0)) * math.sqrt((n - 1) / n)
        influence = influence / s_y[labels]
    counts = np.bincount(design.groups)
    return np.asarray(np.bincount(design.groups, weights=influence) / counts, dtype=float)


def design_ladder_check(
    result: Any, estimand: str, seed: int, plan_only: bool, *, planned: Any
) -> Any:
    """The ladder of a two-phase or case-control fit (plan 2.5), ``flagged=None``.

    Each rung keeps ``floor(f n_h)`` design units of each stratum, drawn at random, with
    their fold labels, and reads the spread of the refits against the per-stratum reference
    at the realized counts (two-phase and design I), or against Part A's reference with the
    matched sets as units (design II). A fitted ``pi(V)`` refits on the subsample; a declared
    one is kept.
    """
    from ._learner_assessment import LearnerCheck, _fit_seed
    from ._readings import subset_reading
    from ._subsample_ladder import LADDER_DRAWS, ladder_fractions
    from .refute import _bandless, _intermediate_option, _sliced_folds

    design = design_thinning(result.data)
    assert design is not None
    if design.kind == "replicate":
        base = planned(0, "")
        return LearnerCheck(
            name="subsample",
            status="refused",
            measured=base.measured,
            reading=REPLICATE_LADDER_REFUSAL,
            would_show=base.would_show,
            cannot_show=base.cannot_show,
        )
    count = int(design.groups.max()) + 1
    # A rung at which some stratum keeps no unit (or no phase-two unit) runs no refit.
    omitted = design_preflight(design, ladder_fractions(count), name="fraction")
    fractions = tuple(f for f in ladder_fractions(count) if f not in omitted)
    omission = "Omitted before any refit: " + "; ".join(omitted.values()) + "." if omitted else ""
    total = LADDER_DRAWS * len(fractions)
    base = planned(total, "")
    if not fractions:
        return LearnerCheck(
            name="subsample",
            status="refused",
            measured=base.measured,
            reading=f"Refused before any refit: {'; '.join(omitted.values())}.",
            would_show=base.would_show,
            cannot_show=base.cannot_show,
        )
    if plan_only:
        return planned(
            total,
            " ".join(filter(None, (f"Plans {total} refits (fractions {fractions}).", omission))),
        )
    estimator = _bandless(result)
    fit_seed = _fit_seed(result)
    rng = np.random.default_rng(seed)
    refit_seed = fit_seed if fit_seed is not None else int(rng.integers(0, 2**31 - 1))
    original = result[estimand]
    se = float(original.plugin_std_error)
    unit_influence = ladder_contributions(result, estimand, design)
    from ..learners._training_share import stratified_kept

    def draw(fraction: float) -> tuple[np.ndarray, int, np.ndarray]:
        kept = stratified_kept(rng.random(count), design.strata, fraction)
        return np.flatnonzero(kept[design.groups]), int(kept.sum()), kept

    def refit(index: np.ndarray) -> Any:
        return estimator.refit(
            result.data.subset(index),
            **_intermediate_option(result),
            random_state=refit_seed,
            frozen_folds=_sliced_folds(result, index),
        )

    def read(values: list[float], m: int, kept: np.ndarray) -> Any:
        if design.kind == "case_control_matched":
            return subset_reading(values, std_error=se, n=count, m=m)
        reference = stratified_reference_sd(unit_influence, design.strata, kept)
        return subset_reading(values, std_error=se, n=count, m=m, reference_sd=reference)

    parts, values_out = ladder_rungs(estimand, fractions, draw, refit, read, unit=design.unit + "s")
    if omission:
        parts.append(omission)
    parts.append(
        "The reference is Part A's with the matched sets as units."
        if design.kind == "case_control_matched"
        else "The reference is the per-stratum variance at the realized kept counts."
    )
    parts.extend(design.lines)
    parts.append(LADDER_NOT_MEASURED)
    return LearnerCheck(
        name="subsample",
        status=ladder_ran(values_out),
        measured=base.measured,
        reading=" ".join(parts),
        would_show=base.would_show,
        cannot_show=base.cannot_show,
        refits=total,
        values=values_out,
        flagged=None,
    )
