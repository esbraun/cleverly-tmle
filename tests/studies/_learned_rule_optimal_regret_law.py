r"""The laws, the fits and the truths of the ``learned-rule-optimal-regret`` study.

The interval of ``ey_optimal_rule`` is centred on the value of the rules the folds learned, which
lies below the value of the optimal rule by their regret. The interval moves its end by an estimate
of that regret (:mod:`cleverly.inference.regret`). This module draws laws on which the regret is
large, small or impossible to estimate, fits every composition that carries the allowance, and
reads each reported interval against the fixed optimal value.

The laws, the draws and the learners are those of
:mod:`tests.studies._learned_rule_fold_covariance_law`: ``logit Qbar0(a, W) = 0.2 + 0.5 W1 - 0.3 W2
+ a b(W)``, with a known mechanism, and independent standard normal covariates that enter neither
the outcome nor the treatment. More of those make the fold rules worse and the regret larger.

Two truths are read for each parameter. The gates read the optimal one, the value of the rule that
treats where ``b(W1) > 0``. The learned one, the mean of the values of the fit's own fold rules,
gives the true regret of each fit. The harness refits each fold's rule for it and requires the
fit's own rule on every row (rule L4).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd

from cleverly.estimators import TMLE
from cleverly.inference import RegretAllowance
from cleverly.interventions import Static
from tests.studies import _learned_rule_fold_covariance_law as shared
from tests.studies.evidence.schema import reported_inference

base = shared.base

VALUE = "ey_optimal_rule[learned rule]"
CONTRASTS = {
    "none": "ate_optimal_rule[learned rule vs always 0]",
    "all": "ate_optimal_rule[learned rule vs always 1]",
}
#: The contrasts of a fit whose reference is the learned rule: the optimal value is subtracted, so
#: the allowance moves the lower end.
REVERSED = {
    "none": "ate_optimal_rule[always 0 vs learned rule]",
    "all": "ate_optimal_rule[always 1 vs learned rule]",
}


@dataclass(frozen=True)
class Cell:
    """One fitted setting of the study.

    Parameters
    ----------
    sample : tests.studies._learned_rule_fold_covariance_law.Cell
        The law, the size, the learner and the composition.
    contrasts : bool, default False
        Whether the fit also reports the contrasts with treating nobody and everybody.
    reference_learned : bool, default False
        Whether those contrasts subtract the optimal value.
    """

    sample: shared.Cell
    contrasts: bool = False
    reference_learned: bool = False


def _cell(law: str, covariates: int = 2, *, contrasts: bool = False, **settings: Any) -> Cell:
    reference_learned = settings.pop("reference_learned", False)
    settings.setdefault("learner", "treatment_products")
    return Cell(
        shared.Cell(law, covariates=covariates, regimes=False, **settings),
        contrasts,
        reference_learned,
    )


#: Every fitted setting.
CELLS: dict[str, Cell] = {
    "covariates_2": _cell("non_exceptional", 2),
    "covariates_20": _cell("non_exceptional", 20),
    "covariates_30": _cell("non_exceptional", 30),
    "covariates_20_5_folds": _cell("non_exceptional", 20, folds=5),
    "covariates_10_500_rows": _cell("non_exceptional", 10, n=500),
    "covariates_40_10000_rows": _cell("non_exceptional", 40, n=10_000),
    "weights": _cell("non_exceptional", 20, composition="weights"),
    "strata": _cell("non_exceptional", 20, composition="strata"),
    "contrasts": _cell("non_exceptional", 20, contrasts=True),
    "contrasts_reversed": _cell("non_exceptional", 20, contrasts=True, reference_learned=True),
    "levels": _cell("non_exceptional", 20, composition="levels"),
    "ep_learner": _cell("non_exceptional", 2, learner="all_products", rule="ep"),
    "weak_effect": _cell("weak_blip", contrasts=True),
    "small_constant_effect": _cell("constant_15", contrasts=True),
    "very_weak_effect": _cell("weaker_blip", contrasts=True),
    "very_small_constant_effect": _cell("constant_05", contrasts=True),
    "bic_learner": _cell("constant_20", folds=5, learner="bic", contrasts=True),
    "ridge_learner": _cell("non_exceptional", 20, learner="ridge"),
    "no_effect": _cell("exceptional", 20),
}


def tags(cell: Cell) -> dict[str, str]:
    """The reading of each reported parameter of one result, and its name in the estimates."""
    names = {"value": VALUE}
    if cell.contrasts:
        names |= REVERSED if cell.reference_learned else CONTRASTS
    if cell.sample.composition == "strata":
        names |= {f"value_w2_{int(w2)}": f"{VALUE}[W2={w2}]" for w2 in base.W2_LEVELS}
    return names


def reading_tags(cell: Cell) -> tuple[str, ...]:
    """Every reading of one fit of ``cell``, in the order :func:`measured` returns them."""
    if cell.sample.composition == "levels":
        return tuple(f"{tag}_z{int(z)}" for z in shared.LEVELS for tag in tags(cell))
    return tuple(tags(cell))


# ------------------------------------------------------------------------------ the fit


def estimator(cell: Cell, fold_seed: int) -> TMLE:
    """The declared estimator of ``cell``, with the fold seed of rule L2."""
    sample = cell.sample
    return TMLE(
        learned_rule=shared.RULES[sample.rule](),
        estimands=["ey_optimal_rule", *(["ate_optimal_rule"] if cell.contrasts else [])],
        interventions=[Static(1), Static(0)] if cell.contrasts else None,
        reference="learned rule" if cell.reference_learned else None,
        n_folds=sample.folds,
        cv_evaluation=True,
        targeting_scheme="pooled",
        g_bounds="auto",
        outcome_learner=shared.OUTCOME_LEARNERS[sample.learner](),
        treatment_learner=base.treatment_learner(),
        intermediate_learner=(
            shared.intermediate_law.intermediate_learner()
            if sample.composition == "levels"
            else None
        ),
        random_state=fold_seed,
    )


def draw(cell: Cell, seed: int) -> pd.DataFrame:
    """One sample of ``cell``."""
    return shared.draw(cell.sample, seed)


def fit(cell: Cell, frame: pd.DataFrame, fold_seed: int) -> Mapping[float, Any]:
    """Fit ``cell`` to one sample: the result of each level, or one result under the key 0."""
    sample = cell.sample
    arguments: dict[str, Any] = {
        "treatment_probabilities": shared.optimal_law.known_probabilities(frame)
    }
    if sample.composition == "weights":
        arguments |= {"weights": "w", "mechanism_law": "target"}
    elif sample.composition == "strata":
        arguments["strata"] = ["W2"]
    elif sample.composition == "levels":
        arguments["intermediate"] = "Z"
    fitted = estimator(cell, fold_seed).fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=shared.covariate_names(sample),
        **arguments,
    )
    if sample.composition == "levels":
        return {z: fitted[z] for z in shared.LEVELS}
    return {0.0: fitted.single()}


# -------------------------------------------------------------------------- the truths


def optimal_values(cell: Cell, z: float = 0.0) -> shared.Values:
    """The value of the optimal rule, which treats where the law's effect is positive."""
    treat = (shared.BLIPS[cell.sample.law](base.GRID) > 0.0).astype(float)
    return shared.share_value(cell.sample, dict.fromkeys(base.W2_LEVELS, treat), z)


def targets(cell: Cell, rule: shared.Values, z: float = 0.0) -> dict[str, float]:
    """The target of each reading, for a rule whose value is ``rule``."""
    out = {}
    for tag in tags(cell):
        kind, _, stratum = tag.partition("_")
        value = rule[f"_{stratum}" if stratum else ""]
        if kind in CONTRASTS:
            arm = float(kind == "all")
            value -= shared.static_value(cell.sample, arm, z)[""]
            value = -value if cell.reference_learned else value
        out[tag] = value
    return out


def learned_values(cell: Cell, result: Any, z: float = 0.0) -> tuple[shared.Values, int]:
    """The mean value of the fit's own fold rules, and the validation rows checked."""
    found, checked = shared.truths(cell.sample, result, z)
    return {tag.removeprefix("value"): value for tag, value in found.items()
            if tag.startswith("value")}, checked  # fmt: skip


# ------------------------------------------------------------------------ the readings


@dataclass(frozen=True)
class Reading:
    """One reported parameter of one fit beside the optimal target.

    Parameters
    ----------
    truth : float
        The optimal value, less that of the comparator.
    learned_truth : float
        The same for the fit's own fold rules.
    estimate, std_error : float
        The reported estimate and its standard error.
    low, high : float
        The limits of the reported interval.
    covered : bool
        Whether that interval holds ``truth``.
    covered_without : bool
        The same for the interval without the allowance.
    learned_covered : bool
        Whether the interval without the allowance holds ``learned_truth``.
    covered_wrong_side : bool
        Whether the interval with the allowance on its other end holds ``truth``.
    allowance : float
        What the interval adds to its end for the regret, on the reported scale.
    unsettled : float
        The fit's share of unsettled rows.
    curve_std_error : float
        The standard error of the influence curve alone, without the covariance between folds.
    withheld : bool
        Whether the package withholds the interval. The limits are then missing and no interval
        covers.
    """

    truth: float
    learned_truth: float
    estimate: float
    std_error: float
    low: float
    high: float
    covered: bool
    covered_without: bool
    learned_covered: bool
    covered_wrong_side: bool
    allowance: float
    unsettled: float
    curve_std_error: float
    withheld: bool = False


def _holds(estimate: Any, truth: float) -> bool:
    _, low, high = reported_inference(estimate)
    return bool(low - shared.COPIED_TOLERANCE <= truth <= high + shared.COPIED_TOLERANCE)


def reading(estimate: Any, truth: float, learned_truth: float) -> Reading:
    """The :class:`Reading` of one estimate.

    Raises
    ------
    RuntimeError
        When the estimate carries no allowance or no covariance between folds, so the study would
        measure another interval, or when a number is not finite.
    """
    regret = estimate.regret
    if regret is None or estimate.folds is None:
        raise RuntimeError(f"{estimate} carries no allowance or no covariance between folds")
    point, std_error, low, high, held = shared._reported(estimate, truth, learned_truth)
    swapped = RegretAllowance(regret.above, regret.below, regret.unsettled)
    without = None if held else replace(estimate, regret=None)
    return Reading(
        truth=truth,
        learned_truth=learned_truth,
        estimate=point,
        std_error=std_error if held else max(std_error, shared.COPIED_SE),
        withheld=held,
        low=low,
        high=high,
        covered=not held
        and bool(low - shared.COPIED_TOLERANCE <= truth <= high + shared.COPIED_TOLERANCE),
        covered_without=not held and _holds(without, truth),
        learned_covered=not held and _holds(without, learned_truth),
        covered_wrong_side=not held and _holds(replace(estimate, regret=swapped), truth),
        allowance=regret.total,
        unsettled=regret.unsettled,
        curve_std_error=max(float(np.sqrt(estimate.folds.influence_variance)), shared.COPIED_SE),
    )


@dataclass(frozen=True)
class Measured:
    """The readings of one sample.

    Parameters
    ----------
    readings : dict of str to Reading
        One per name of :func:`reading_tags`.
    rows_checked : int
        The validation rows whose refit rule is the fit's.
    solver_warnings : int
        The solver warnings of the fit and its refits.
    untargeted : float
        The learned value before targeting, of the first level.
    """

    readings: dict[str, Reading]
    rows_checked: int
    solver_warnings: int
    untargeted: float


def measured(cell: Cell, frame: pd.DataFrame, fold_seed: int) -> Measured:
    """Fit one sample of ``cell``, check its rules and return its readings."""
    found: dict[str, Reading] = {}
    checked = 0
    with base.solver_warning_count() as count:
        results = fit(cell, frame, fold_seed)
        for z, result in results.items():
            values, rows = learned_values(cell, result, z)
            checked += rows
            optimal = targets(cell, optimal_values(cell, z), z)
            learned = targets(cell, values, z)
            suffix = f"_z{int(z)}" if cell.sample.composition == "levels" else ""
            for tag, name in tags(cell).items():
                found[f"{tag}{suffix}"] = reading(
                    result.estimates[name], optimal[tag], learned[tag]
                )
    return Measured(found, checked, count[0], base.untargeted_estimate(results[shared.LEVELS[0]]))
