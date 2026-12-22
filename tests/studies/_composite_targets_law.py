"""Laws, targets and fits of ``composite-tmle-targets`` (X239 plan section 5).

The study asks whether the interval of each arm functional of the ordinary composite TMLE is
calibrated.  Its laws are the two missing-treatment laws of ``composite-missing-drtmle``,
unchanged (:data:`tests.studies.canonical_composite_drtmle.LAWS`).  The functionals are the mean
under every arm, and the difference, the risk ratio and the odds ratio of every pair of arms.  A
three-arm fit compares each arm with one reference, so two fits cover the three pairs.

A fit runs under one of four settings:

``tables``
    ``TMLE`` with the law's own nuisance tables.
``drift``
    ``TMLE`` with an outcome regression of 0.5 everywhere and the true mechanisms, so targeting
    has a large bias to remove.
``saturated``
    ``TMLE`` with saturated logistic regressions fitted on the sample.
``guarded``
    ``DRTMLE(guard=("Q", "g"))`` with the law's tables, scored for the pair ``low`` and ``mid``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures

from cleverly.estimators import DRTMLE, TMLE
from tests.studies import canonical_composite_drtmle as parent
from tests.studies import mar_arm_indexed_laws as laws

BINARY = parent.BINARY
THREE_ARM = parent.THREE_ARM
SCENARIOS = (BINARY, THREE_ARM)
LAWS = {scenario: parent.LAWS[scenario] for scenario in SCENARIOS}

#: The outcome regression of the ``drift`` setting, at every arm and covariate level.
DRIFT_MU = 0.5

SETTINGS = ("tables", "drift", "saturated", "guarded")
#: The references of the fits of a three-arm draw.  The first gives every mean and the pairs
#: against ``high``, the second the pair ``low`` and ``mid``.
REFERENCES: Mapping[str, tuple[Any, ...]] = {BINARY: (None,), THREE_ARM: ("high", "mid")}

#: Each statistic's reported stem, in publication order.
STATISTICS = ("ate", "rr", "or")
RATIOS = frozenset({"rr", "or"})


@dataclass(frozen=True)
class Functional:
    """One arm functional: its statistic, and the labels it reads, the reference last."""

    statistic: str
    arms: tuple[Any, ...]

    @property
    def is_ratio(self) -> bool:
        return self.statistic in RATIOS


def _functionals(scenario: str) -> dict[str, Functional]:
    if scenario == BINARY:
        levels = {f"ey{arm}": Functional("ey", (float(arm),)) for arm in (0, 1)}
        return levels | {stem: Functional(stem, (1.0, 0.0)) for stem in STATISTICS}
    levels = {f"ey[{arm}]": Functional("ey", (arm,)) for arm in ("high", "low", "mid")}
    pairs = (("low", "high"), ("mid", "high"), ("low", "mid"))
    return levels | {
        f"{stem}[{first} vs {second}]": Functional(stem, (first, second))
        for stem in STATISTICS
        for first, second in pairs
    }


#: Every functional of each law, by the name a fit reports it under.
FUNCTIONALS: Mapping[str, Mapping[str, Functional]] = {
    scenario: _functionals(scenario) for scenario in SCENARIOS
}
#: The functionals of the guarded fit that no cell of ``composite-missing-drtmle`` scored.
GUARDED_NAMES = tuple(f"{stem}[low vs mid]" for stem in STATISTICS)


def names(scenario: str, setting: str) -> tuple[str, ...]:
    """The functionals a setting scores on a law.

    Parameters
    ----------
    scenario : str
        A member of :data:`SCENARIOS`.
    setting : str
        A member of :data:`SETTINGS`.

    Returns
    -------
    tuple of str
        The reported names, empty for the guarded setting on the two-arm law.
    """
    if setting == "guarded":
        return GUARDED_NAMES if scenario == THREE_ARM else ()
    return tuple(FUNCTIONALS[scenario])


def value(functional: Functional, means: Mapping[Any, float]) -> float:
    """A functional of the arm means, on its natural scale."""
    first = means[functional.arms[0]]
    if functional.statistic == "ey":
        return float(first)
    second = means[functional.arms[1]]
    if functional.statistic == "ate":
        return float(first - second)
    if functional.statistic == "rr":
        return float(first / second)
    return float((first / (1.0 - first)) / (second / (1.0 - second)))


def values(scenario: str, means: Mapping[Any, float]) -> dict[str, float]:
    """Every functional of a law from its arm means, on the natural scale."""
    return {name: value(item, means) for name, item in FUNCTIONALS[scenario].items()}


def truths(scenario: str) -> dict[str, float]:
    """The exact value of every functional under the law."""
    law = LAWS[scenario]
    means = laws.arm_means(law)
    return values(scenario, {label: float(means[j]) for j, label in enumerate(law.labels)})


def efficiency_sd(scenario: str, name: str) -> float:
    """The SD of a functional's efficient influence curve, a ratio's on the log scale."""
    law, item = LAWS[scenario], FUNCTIONALS[scenario][name]
    means = laws.arm_means(law)
    gradient = np.zeros(law.arms)
    for label, sign in zip(item.arms, (1.0, -1.0), strict=False):
        column = law.labels.index(label)
        mean = float(means[column])
        slope = {"rr": 1.0 / mean, "or": 1.0 / (mean * (1.0 - mean))}.get(item.statistic, 1.0)
        gradient[column] = sign * slope
    return float(np.sqrt(gradient @ laws.arm_covariance(law) @ gradient))


def draw(scenario: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``n`` rows."""
    return laws.sample(LAWS[scenario], n, seed)


class Saturated(Pipeline):
    """A logistic regression on the indicators of every cell of its discrete design.

    The basis is fixed and finite, so the fits form a Donsker class.
    """

    cleverly_learner_family = "donsker"


def saturated() -> Saturated:
    """An unfitted :class:`Saturated`, with a penalty too small to matter."""
    return Saturated(
        [
            ("levels", OneHotEncoder(handle_unknown="ignore")),
            ("products", PolynomialFeatures(2, interaction_only=True, include_bias=False)),
            ("model", LogisticRegression(C=1e6, max_iter=2_000)),
        ]
    )


def learners(
    law: laws.Law,
    setting: str,
    *,
    mu: np.ndarray | None = None,
    g: np.ndarray | None = None,
    recorded: np.ndarray | None = None,
) -> dict[str, Any]:
    """The three nuisance learners of a setting.

    ``mu``, ``g`` and ``recorded`` replace the law's outcome table, conditional treatment table
    and treatment observation vector.
    """
    if setting == "saturated":
        return {f"{role}_learner": saturated() for role in ("outcome", "treatment", "missingness")}
    if setting == "drift":
        mu = np.full_like(law.mu, DRIFT_MU)
    return {
        "outcome_learner": laws.LawOutcome(law, mu=mu),
        "treatment_learner": laws.LawTreatment(law, g=g),
        "missingness_learner": laws.LawResponse(law, recorded=recorded),
    }


def fit(
    frame: pd.DataFrame,
    law: laws.Law,
    setting: str,
    *,
    reference: Any = None,
    request: tuple[Any, ...] | None = None,
    tables: Mapping[str, np.ndarray] | None = None,
    **options: Any,
) -> Any:
    """One in-sample fit with the bounds and tolerances of ``composite-missing-drtmle``.

    Parameters
    ----------
    frame : pandas.DataFrame
        The sample.
    law : Law
        The law whose tables the learners read.
    setting : str
        A member of :data:`SETTINGS`.
    reference : Any, default None
        The label of the reference arm, or ``None`` for the first arm code.
    request : tuple or None, default None
        The estimands, or ``None`` for every arm functional.
    tables : mapping or None, default None
        Misspecified nuisance tables (:func:`learners`).
    **options : Any
        Other settings of the estimator.

    Returns
    -------
    TMLEResult
        The fit.
    """
    settings: dict[str, Any] = {
        "cross_fit": False,
        **learners(law, setting, **(tables or {})),
        "estimands": laws.REQUESTS["l1" if law.arms == 2 else "l3"] if request is None else request,
        "reference": reference,
        "simultaneous": False,
        "g_bounds": parent.G_BOUNDS,
        "nuisance_bound": parent.NUISANCE_BOUND,
        "max_iter": 100,
        "tol": 1e-10,
        "random_state": 0,
    } | options
    estimator: Any
    if setting == "guarded":
        estimator = DRTMLE(
            guard=("Q", "g"),
            reduction="univariate",
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=LogisticRegression(C=1e6, max_iter=2_000),
            max_outer=parent.MAX_OUTER,
            **settings,
        )
    else:
        estimator = TMLE(**settings)
    return estimator.fit(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W"],
        delta="Delta",
        treatment_delta="DeltaA",
    ).single()


def plug_in_means(result: Any, law: laws.Law) -> dict[Any, float]:
    """The mean under each arm of the outcome regression before targeting, by label."""
    nuisance = result.nuisance
    return {
        law.codes[int(code)]: float(
            np.mean(np.asarray(nuisance.scaler.unscale_levels(nuisance.outcome.arms[code])))
        )
        for code in result.data.arm_codes
    }


__all__ = [
    "BINARY",
    "DRIFT_MU",
    "FUNCTIONALS",
    "GUARDED_NAMES",
    "LAWS",
    "REFERENCES",
    "SCENARIOS",
    "SETTINGS",
    "THREE_ARM",
    "Functional",
    "Saturated",
    "draw",
    "efficiency_sd",
    "fit",
    "learners",
    "names",
    "plug_in_means",
    "saturated",
    "truths",
    "value",
    "values",
]
