r"""The shared driver of the freeze-1 Riesz studies: arms, fits, readings and rows (R1 plan 5).

``riesz-point``, ``riesz-direct`` and ``riesz-weak-overlap`` fit the same estimator,
``method="riesz_tmle"``, through its engine (:class:`cleverly.riesz.engine.RieszTMLE`, the
class :class:`cleverly.RieszTMLEMethod` constructs), with ten outer folds and the fit seed of
the draw. An :class:`Arm` names the outcome learner, the representer and, for an analytic arm,
the mechanism learner. The learners are study instruments:

- correct and misspecified parametric GLMs (:class:`GLM`, a Newton fit on a named feature map),
  the union-model and control arms of ``riesz-point`` and every arm of
  ``riesz-weak-overlap``;
- ``FLEX`` (:mod:`tests.studies._riesz_flex`), the adaptive outcome arm of ``riesz-direct``.

Three dictionaries: the default sieve (``DirectRiesz()``), the fixed main-terms dictionary
:data:`MAIN_TERMS` and the rev-1 additive dictionary :data:`REV1_ADDITIVE`. The two fixed ones
are :class:`cleverly.bases.UserBasis` objects on the population CDF ``u = (W + 1) / 2`` of the
uniform covariates, so their span is the same in every fold and its exact floor is computable
(the plan's rev-1 dictionary read the fold's ECDF; at the population the two agree, and the
fixed transform makes the per-draw floor exact rather than approximately constant). Either is
kind ``"fixed"``, so its interval is withheld, and the rows read the would-be interval of the
stored curve (``plugin_std_error``, study-only access).

**Readings of a direct fit** (study-only access through ``result.stacks``): each outer fold's
stored dictionary (training ECDF knots, levels), scales and ``rho`` are evaluated on the law's
quadrature grid, so the representer error and the outcome-limit statistic are exact integrals
per fold, averaged over the draw's ten folds:

- the relative error ``||alpha-hat - alpha_0|| / ||alpha_0||`` in the norm
  ``E[cell(X) f(X)^2]`` of the stage's moment rows;
- the outcome-limit statistic ``E[cell (alpha-hat - alpha_0)(Q_0 - Q-bar)]`` against
  ``FLEX``'s population limit ``Q-bar`` (and against each witness's limit), signed per member
  as the estimand combines them, in efficient-SD units at the draw's ``n``;
- the ``c1`` the inner cross-validation selected, per fold and member.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from multiprocessing import Pool
from pathlib import Path
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin

from cleverly.bases import UserBasis
from cleverly.interventions import ModifiedPolicy, Piece, Shift, Support
from cleverly.riesz import AnalyticRepresenter, DirectRiesz
from cleverly.riesz.engine import RieszTMLE
from tests.studies import _riesz_flex as flex
from tests.studies import _riesz_laws as laws
from tests.studies.evidence.schema import reported_inference

#: The outer folds of every fit.
N_FOLDS: Final[int] = 10
#: The nominal level of every interval the rows record.
ALPHA: Final[float] = 0.05


def training_size(n: int) -> int:
    """The outer training fold's size at ``n``: ``n - n / 10`` for the ten-fold split."""
    return n - n // N_FOLDS


# ---------------------------------------------------------------------------- GLM learners


def _na_s(w3: np.ndarray) -> np.ndarray:
    return 2.0 * w3 - 1.0


#: Feature maps of the outcome learners, on ``X = (A, W1, W2, W3)``.
OUTCOME_FEATURES: Final[dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    # NA, correct: (1, A, W1, W2, W1 W2 s, A W1 W2 s).
    "na_correct": lambda X: np.column_stack(
        [
            np.ones(len(X)),
            X[:, 0],
            X[:, 1],
            X[:, 2],
            X[:, 1] * X[:, 2] * _na_s(X[:, 3]),
            X[:, 0] * X[:, 1] * X[:, 2] * _na_s(X[:, 3]),
        ]
    ),
    # Main terms: (1, A, W1, W2, W3).
    "main": lambda X: np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], X[:, 2], X[:, 3]]),
    # PL (WO), correct: (1, A, W1, W2^2, A W2, W3).
    "pl_correct": lambda X: np.column_stack(
        [np.ones(len(X)), X[:, 0], X[:, 1], X[:, 2] ** 2, X[:, 0] * X[:, 2], X[:, 3]]
    ),
}

#: Feature maps of the mechanism learners, on ``X = (W1, W2, W3)``.
TREATMENT_FEATURES: Final[dict[str, Callable[[np.ndarray], np.ndarray]]] = {
    # NA, correct: (1, W1, W2, W1 W2 s).
    "na_correct": lambda X: np.column_stack(
        [np.ones(len(X)), X[:, 0], X[:, 1], X[:, 0] * X[:, 1] * _na_s(X[:, 2])]
    ),
    "main": lambda X: np.column_stack([np.ones(len(X)), X[:, 0], X[:, 1], X[:, 2]]),
    # PL (WO), correct for every overlap scale: (1, W1, W2, W1 W2, W3).
    "pl_correct": lambda X: np.column_stack(
        [np.ones(len(X)), X[:, 0], X[:, 1], X[:, 0] * X[:, 1], X[:, 2]]
    ),
}


class GLM(ClassifierMixin, BaseEstimator):
    """An unpenalized logistic regression on a named feature map, fitted by Newton's method.

    Parameters
    ----------
    features : str
        A key of :data:`OUTCOME_FEATURES` (``role="outcome"``) or :data:`TREATMENT_FEATURES`.
    role : {"outcome", "treatment"}
        Which input layout ``X`` has.
    """

    def __init__(self, features: str = "main", role: str = "outcome") -> None:
        self.features = features
        self.role = role

    def _map(self, X: Any) -> np.ndarray:
        table = OUTCOME_FEATURES if self.role == "outcome" else TREATMENT_FEATURES
        return table[self.features](np.asarray(X, dtype=float))

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> GLM:
        """Maximum likelihood by Newton's method, with a ``1e-8`` ridge for stability only."""
        basis = self._map(X)
        y = np.asarray(y, dtype=float)
        weight = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, float)
        self.coef_ = flex.logistic_newton(basis, y, weight, 1e-8)
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """``[1 - p, p]`` at each row."""
        p = expit(self._map(X) @ self.coef_)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        """The more probable class."""
        return (self.predict_proba(X)[:, 1] > 0.5).astype(float)


# ---------------------------------------------------------------------------- dictionaries


def _u(values: Mapping[str, Any], name: str) -> np.ndarray:
    return (np.asarray(values[name], dtype=float) + 1.0) / 2.0


def _main_terms(values: Mapping[str, Any]) -> np.ndarray:
    return np.column_stack([_u(values, "W1"), _u(values, "W2"), np.asarray(values["W3"], float)])


#: The fixed main-terms dictionary ``(1, u1, u2, W3)`` (the engine prepends the 1).
MAIN_TERMS: Final = UserBasis(
    _main_terms, terms=("u1", "u2", "W3"), columns=("W1", "W2", "W3"), basis_kind="known"
)

#: Interior knots of the rev-1 additive dictionary's splines.
ADDITIVE_KNOTS: Final[int] = 8


def _additive(values: Mapping[str, Any]) -> np.ndarray:
    u1, u2 = _u(values, "W1"), _u(values, "W2")
    w3 = np.asarray(values["W3"], dtype=float)
    return np.column_stack(
        [
            u1,
            u2,
            w3,
            flex.bspline_columns(u1, ADDITIVE_KNOTS)[:, 1:],
            flex.bspline_columns(u2, ADDITIVE_KNOTS)[:, 1:],
            u1 * u2,
            u1 * w3,
            u2 * w3,
        ]
    )


#: The rev-1 additive dictionary: main terms, cubic B-splines of ``u1`` and ``u2`` with eight
#: interior knots (the first dropped), and the three pairwise products of the main terms.
REV1_ADDITIVE: Final = UserBasis(
    _additive,
    terms=(
        "u1",
        "u2",
        "W3",
        *(f"bs(u1)_{j}" for j in range(1, ADDITIVE_KNOTS + 4)),
        *(f"bs(u2)_{j}" for j in range(1, ADDITIVE_KNOTS + 4)),
        "u1:u2",
        "u1:W3",
        "u2:W3",
    ),
    columns=("W1", "W2", "W3"),
    basis_kind="known",
)

DICTIONARIES: Final[dict[str, Any]] = {
    "default": None,
    "main": MAIN_TERMS,
    "additive": REV1_ADDITIVE,
}


def dictionary_on_grid(name: str, grid: laws.ArmGrid) -> np.ndarray:
    """A fixed dictionary at the grid nodes, the column 1 first (its population span)."""
    values = {"W1": grid.w1, "W2": grid.w2, "W3": grid.w3}
    basis = DICTIONARIES[name]
    return np.column_stack([np.ones(len(grid.w1)), basis.function(values)])


def cosine_tensor_on_grid(u: Sequence[np.ndarray], cells: np.ndarray, terms: int) -> np.ndarray:
    """The default sieve's population span: the cosine tensor crossed with the joint cells.

    ``u`` holds each continuous history column's population CDF at the nodes. The engine's
    cell column repeats the tensor's constant times the cell, so it adds nothing to the span.
    """
    blocks = [
        np.column_stack(
            [np.ones_like(column)]
            + [np.sqrt(2.0) * np.cos(np.pi * j * column) for j in range(1, terms)]
        )
        for column in u
    ]
    block = flex.tensor(blocks)
    levels = np.unique(cells)
    return np.column_stack([block * (cells == level)[:, None] for level in levels])


def projection(columns: np.ndarray, target: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """The weighted least-squares projection of ``target`` on the span of ``columns``."""
    root = np.sqrt(weight)
    coef, *_ = np.linalg.lstsq(columns * root[:, None], target * root, rcond=None)
    return np.asarray(columns @ coef)


def relative_error(fitted: np.ndarray, target: np.ndarray, weight: np.ndarray) -> float:
    """``||fitted - target|| / ||target||`` in ``L2(weight)``."""
    return float(np.sqrt(np.sum(weight * (fitted - target) ** 2) / np.sum(weight * target**2)))


# ---------------------------------------------------------------------------- arms and fits


@dataclass(frozen=True)
class Arm:
    """One fitted configuration of the estimator.

    Parameters
    ----------
    name : str
        The cell's name in the plan (``A-both``, ``D-sieve``, ...).
    outcome : str
        ``"flex"`` or a key of :data:`OUTCOME_FEATURES`.
    representer : {"analytic", "direct"}
        The representer strategy.
    treatment : str or None
        The analytic arm's mechanism: a key of :data:`TREATMENT_FEATURES`.
    dictionary : {"default", "main", "additive"}
        The direct arm's dictionary.
    tuning : {"theorem", "appendix"}
        The direct arm's penalty tuning.
    """

    name: str
    outcome: str
    representer: str
    treatment: str | None = None
    dictionary: str = "default"
    tuning: str = "theorem"

    @property
    def direct(self) -> bool:
        """Whether the representer is learned."""
        return self.representer == "direct"


def representer_of(arm: Arm) -> Any:
    """The arm's representer strategy."""
    if not arm.direct:
        return AnalyticRepresenter()
    return DirectRiesz(dictionary=DICTIONARIES[arm.dictionary], tuning=arm.tuning)  # type: ignore[arg-type]


def smooth_policy() -> ModifiedPolicy:
    """P-smooth as the declared ``ModifiedPolicy`` of one covering ``Piece``."""
    piece = Piece(
        -np.inf,
        np.inf,
        lambda a, h: laws.smooth_map(np.asarray(a, dtype=float)),
        lambda b, h: laws.smooth_inverse(b),
        lambda b, h: laws.smooth_derivative(b),
    )
    return ModifiedPolicy("smooth", pieces=(piece,), policy_kind="known")


def cap_policy() -> Shift:
    """P-cap: ``Shift(0.2, cap=1.0)``."""
    return Shift(laws.CAP_SHIFT, cap=laws.CAP, name="cap")


#: The engine's parameter names of the two policy means, in member order.
POLICY_KEYS: Final[dict[str, str]] = {
    "smooth": "ey_policy[smooth]",
    "cap": "ey_policy[cap]",
}


def fit_arm(
    arm: Arm,
    frame: pd.DataFrame,
    seed: int,
    *,
    estimands: Sequence[str] = ("ey1", "ey0", "ate", "rr", "or"),
    mar: bool = False,
) -> Any:
    """Fit ``arm`` on a binary-treatment sample and return the single result.

    ``FLEX``'s knot rule reads the outer training fold's size. Warnings are the fit's own
    record and do not stop a draw.
    """
    n = len(frame)
    outcome: Any = (
        flex.declared(training_size(n))
        if arm.outcome == "flex"
        else GLM(arm.outcome, role="outcome")
    )
    kwargs: dict[str, Any] = {
        "representer": representer_of(arm),
        "outcome_learner": outcome,
        "estimands": tuple(estimands),
        "n_folds": N_FOLDS,
        "random_state": seed,
    }
    if arm.treatment is not None:
        kwargs["treatment_learner"] = GLM(arm.treatment, role="treatment")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            RieszTMLE(**kwargs)
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2", "W3"],
                delta="R" if mar else None,
            )
            .single()
        )


def fit_dose(arm: Arm, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``arm`` on a DL-mtp sample: both policies in one fit, with ``FLEX`` linear."""
    n = len(frame)
    if not arm.direct:
        raise ValueError("DL-mtp fits only direct arms")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            RieszTMLE(
                representer=representer_of(arm),
                outcome_learner=flex.declared(training_size(n), binary=False),
                policies=[smooth_policy(), cap_policy()],
                q_bounds=laws.DOSE_Q_BOUNDS,
                n_folds=N_FOLDS,
                random_state=seed,
            )
            .fit(
                frame,
                outcome="Y",
                treatment="A",
                covariates=["W1", "W3"],
                treatment_kind="continuous",
                treatment_support=Support(0.0, 1.0),
            )
            .single()
        )


def timed(function: Callable[[], Any]) -> tuple[Any, float]:
    """``function()`` and its process CPU seconds."""
    start = time.process_time()
    out = function()
    return out, time.process_time() - start


# ---------------------------------------------------------------------------- the outcome limit


def arm_limit(law: laws.ArmLaw, m: int, learner: flex.Flex | None = None) -> dict[int, np.ndarray]:
    """``FLEX``'s population limit per arm on ``law``'s coarse grid at training size ``m``.

    The fit weight of arm ``a`` is ``g_a pi_a``: the outcome is fitted on the treated (and,
    with missingness, observed) rows of the arm.
    """
    grid = laws.arm_grid(law)
    parts = laws.arm_parts(law, grid)
    learner = flex.declared(m) if learner is None else learner
    return {
        a: flex.population_fit(
            learner,
            [grid.u1, grid.u2],
            grid.w3[:, None],
            parts["q"][a],
            grid.weight * parts["fit"][a],
            m,
        )
        for a in (1, 0)
    }


def dose_limit(m: int, learner: flex.Flex | None = None) -> np.ndarray:
    """``FLEX``'s population limit on the dose law's coarse grid at training size ``m``."""
    grid = laws.dose_grid()
    learner = flex.declared(m, binary=False) if learner is None else learner
    target = laws.dose_mean(grid.a, grid.w1, grid.w3)
    return flex.population_fit(
        learner,
        [laws.dose_cdf(grid.a), (grid.w1 + 1.0) / 2.0],
        grid.w3[:, None],
        target,
        grid.weight,
        m,
    )


def limit_errors(
    law: laws.ArmLaw | None, m: int, learner: flex.Flex | None = None
) -> dict[Any, float]:
    """``||Q-bar - Q_0||`` per arm (or for the dose law) in the fit's own norm.

    Arm ``a``: ``E[1(A = a) C (.)^2]``, which is ``E[1(A = a)(.)^2]`` without missingness.
    The dose law: ``E[(.)^2]`` over ``(A, W)``.
    """
    if law is None:
        dose = laws.dose_grid()
        target = laws.dose_mean(dose.a, dose.w1, dose.w3)
        limit = dose_limit(m, learner)
        return {"dose": float(np.sqrt(np.sum(dose.weight * (limit - target) ** 2)))}
    grid = laws.arm_grid(law)
    parts = laws.arm_parts(law, grid)
    limits = arm_limit(law, m, learner)
    return {
        a: float(np.sqrt(np.sum(grid.weight * parts["fit"][a] * (limits[a] - parts["q"][a]) ** 2)))
        for a in (1, 0)
    }


# ---------------------------------------------------------------------------- direct readings


def _stage(result: Any) -> Any:
    """The direct representer of a one-stage fit (shared by its members)."""
    direct = result.stacks[0][0].direct
    if direct is None:
        raise ValueError("the fit's representer is not direct")
    return direct


def fold_alpha(direct: Any, fold: int, level: float, history: np.ndarray) -> np.ndarray:
    """One fold's fitted representer of member ``level`` at ``history`` (cell 1)."""
    fit = direct.member(level).fits[fold]
    return np.asarray(fit.predict(direct.dictionaries[fold].evaluate(history)))


@dataclass(frozen=True)
class DirectReading:
    """What a direct fit's stored folds give on the law's grid.

    Parameters
    ----------
    errors : dict
        Member -> the relative representer error, averaged over the folds.
    statistic : dict
        Limit name -> the outcome-limit statistic of each estimand, in SD units.
    cap : float
        The Cauchy-Schwarz cap ``sum ||alpha-hat - alpha_0|| ||Q-bar - Q_0||`` of the declared
        limit, in SD units, for the first estimand.
    c1 : dict
        Member -> the ``c1`` of each fold.
    """

    errors: dict[str, float]
    statistic: dict[str, dict[str, float]] = field(default_factory=dict)
    cap: float = float("nan")
    c1: dict[str, list[float]] = field(default_factory=dict)


#: An estimand's signed members: ATE is arm 1 minus arm 0; an arm mean is its own arm.
ARM_SIGNS: Final[dict[str, dict[int, float]]] = {
    "ate": {1: 1.0, 0: -1.0},
    "ey1": {1: 1.0},
    "ey0": {0: 1.0},
}


def read_arm(
    result: Any,
    law: laws.ArmLaw,
    *,
    limits: Mapping[str, Mapping[int, np.ndarray]] | None = None,
    estimands: Sequence[str] = ("ate",),
) -> DirectReading:
    """The representer errors, ``c1`` and outcome-limit statistics of a direct arm fit.

    ``limits`` maps a name (``"declared"`` and each witness) to an outcome limit per arm on
    the coarse grid; the statistic of each estimand is in units of its efficient SD at ``n``.
    """
    direct = _stage(result)
    grid = laws.arm_grid(law)
    parts = laws.arm_parts(law, grid)
    truths = laws.arm_truths(law)
    n = int(result.data.n)
    history = grid.history
    folds = len(direct.dictionaries)
    per_fold: dict[int, list[np.ndarray]] = {1: [], 0: []}
    for fold in range(folds):
        for a in (1, 0):
            per_fold[a].append(fold_alpha(direct, fold, float(a), history))
    errors, c1 = {}, {}
    for a in (1, 0):
        weight = grid.weight * parts["fit"][a]
        errors[str(a)] = float(
            np.mean([relative_error(f, parts["alpha"][a], weight) for f in per_fold[a]])
        )
        c1[str(a)] = [float(fit.c1) for fit in direct.member(float(a)).fits]
    statistic: dict[str, dict[str, float]] = {}
    cap = float("nan")
    for name, limit in (limits or {}).items():
        statistic[name] = {}
        for estimand in estimands:
            sd = float(np.sqrt(truths[f"var_{estimand}"] / n))
            total = 0.0
            for a, sign in ARM_SIGNS[estimand].items():
                weight = grid.weight * parts["fit"][a]
                gap = parts["q"][a] - limit[a]
                total += sign * float(
                    np.mean([np.sum(weight * (f - parts["alpha"][a]) * gap) for f in per_fold[a]])
                )
            statistic[name][estimand] = total / sd
        if name == "declared":
            sd = float(np.sqrt(truths[f"var_{estimands[0]}"] / n))
            total = 0.0
            for a in ARM_SIGNS[estimands[0]]:
                weight = grid.weight * parts["fit"][a]
                q_error = float(np.sqrt(np.sum(weight * (limit[a] - parts["q"][a]) ** 2)))
                a_error = float(
                    np.mean(
                        [
                            np.sqrt(np.sum(weight * (f - parts["alpha"][a]) ** 2))
                            for f in per_fold[a]
                        ]
                    )
                )
                total += a_error * q_error
            cap = total / sd
    return DirectReading(errors=errors, statistic=statistic, cap=cap, c1=c1)


def read_dose(result: Any, *, limits: Mapping[str, np.ndarray] | None = None) -> DirectReading:
    """The representer errors, ``c1`` and outcome-limit statistics of a DL-mtp fit."""
    direct = _stage(result)
    grid = laws.dose_grid()
    truths = laws.dose_truths()
    n = int(result.data.n)
    target = laws.dose_mean(grid.a, grid.w1, grid.w3)
    folds = len(direct.dictionaries)
    errors, c1 = {}, {}
    statistic: dict[str, dict[str, float]] = {name: {} for name in (limits or {})}
    for level, policy in enumerate(laws.POLICIES):
        alpha0 = laws.ratio(policy, grid.a, grid.w1, grid.w3)
        fitted = [fold_alpha(direct, fold, float(level), grid.history) for fold in range(folds)]
        errors[policy] = float(np.mean([relative_error(f, alpha0, grid.weight) for f in fitted]))
        c1[policy] = [float(fit.c1) for fit in direct.member(float(level)).fits]
        sd = float(np.sqrt(truths[f"var_{policy}"] / n))
        for name, limit in (limits or {}).items():
            gap = target - limit
            statistic[name][policy] = (
                float(np.mean([np.sum(grid.weight * (f - alpha0) * gap) for f in fitted])) / sd
            )
    return DirectReading(errors=errors, statistic=statistic, c1=c1)


def arm_floor(law: laws.ArmLaw, dictionary: str) -> dict[int, float]:
    """The exact relative floor of a fixed dictionary's span per arm: its projection error."""
    grid = laws.arm_grid(law)
    parts = laws.arm_parts(law, grid)
    columns = dictionary_on_grid(dictionary, grid)
    return {
        a: relative_error(
            projection(columns, parts["alpha"][a], grid.weight * parts["fit"][a]),
            parts["alpha"][a],
            grid.weight * parts["fit"][a],
        )
        for a in (1, 0)
    }


@cache
def cached_arm_limits(law: laws.ArmLaw, m: int) -> dict[str, dict[int, np.ndarray]]:
    """The declared ``FLEX`` limit and each witness's limit on ``law`` at ``m``."""
    out = {"declared": arm_limit(law, m)}
    for witness in flex.WITNESSES:
        out[witness.name] = arm_limit(law, m, flex.witness_flex(witness, m))
    return out


@cache
def cached_dose_limits(m: int) -> dict[str, np.ndarray]:
    """The declared ``FLEX`` limit and each witness's limit on the dose law at ``m``."""
    out = {"declared": dose_limit(m)}
    for witness in flex.WITNESSES:
        out[witness.name] = dose_limit(m, flex.witness_flex(witness, m, binary=False))
    return out


# ---------------------------------------------------------------------------- the oracle term


#: The mutations of the coded oracle that the condition check must catch (plan rev 8, 5.1).
ORACLE_MUTATIONS: Final[tuple[str, ...]] = ("drop_residual", "flip_control")


def arm_phi(
    law: laws.ArmLaw, frame: pd.DataFrame, truths: Mapping[str, float], mutate: str | None = None
) -> dict[str, np.ndarray]:
    """The exact efficient influence curve of each arm-law estimand at a draw's rows.

    On the scale each estimand's inference is read (log for ``rr`` and ``or``), from the law's
    own ``g``, ``Q`` and ``pi``: no fit. ``mutate`` is a design-test witness:
    ``"drop_residual"`` drops the weighted residual terms, ``"flip_control"`` adds the control
    arm's curve where it is subtracted.
    """
    w1, w2, w3 = (frame[c].to_numpy(float) for c in ("W1", "W2", "W3"))
    a = frame["A"].to_numpy(float)
    y = np.nan_to_num(frame["Y"].to_numpy(float))
    seen = frame["R"].to_numpy(float) if "R" in frame else np.ones(len(a))
    g = law.g(w1, w2, w3)
    q1, q0 = law.q(1.0, w1, w2, w3), law.q(0.0, w1, w2, w3)
    p1, p0 = law.pi(1.0, w1, w2, w3), law.pi(0.0, w1, w2, w3)
    r1 = a * seen / (g * p1) * (y - q1)
    r0 = (1.0 - a) * seen / ((1.0 - g) * p0) * (y - q0)
    if mutate == "drop_residual":
        r1, r0 = 0.0 * r1, 0.0 * r0
    e1, e0 = truths["ey1"], truths["ey0"]
    phi1, phi0 = r1 + q1 - e1, r0 + q0 - e0
    sign = 1.0 if mutate == "flip_control" else -1.0
    return {
        "ey1": phi1,
        "ey0": phi0,
        "ate": phi1 + sign * phi0,
        "rr": phi1 / e1 + sign * phi0 / e0,
        "or": phi1 / (e1 * (1.0 - e1)) + sign * phi0 / (e0 * (1.0 - e0)),
    }


def dose_phi(
    frame: pd.DataFrame, truths: Mapping[str, float], mutate: str | None = None
) -> dict[str, np.ndarray]:
    """The exact efficient influence curve of each DL-mtp policy mean at a draw's rows.

    DL-mtp has no control arm; ``"flip_control"`` flips the shift term instead, which leaves
    the variance unchanged and is the harmless kind of error (plan rev 8, 5.1).
    """
    a, w1, w3, y = (frame[c].to_numpy(float) for c in ("A", "W1", "W3", "Y"))
    out = {}
    for policy in laws.POLICIES:
        residual = laws.ratio(policy, a, w1, w3) * (y - laws.dose_mean(a, w1, w3))
        if mutate == "drop_residual":
            residual = 0.0 * residual
        shift = laws.dose_mean(laws.policy_map(policy)(a), w1, w3) - truths[policy]
        if mutate == "flip_control":
            shift = -shift
        out[policy] = residual + shift
    return out


def arm_oracle(
    law: laws.ArmLaw, frame: pd.DataFrame, truths: Mapping[str, float]
) -> dict[str, float]:
    """``L = psi_0 + P_n phi_0`` per estimand, on its inference scale."""
    return {
        e: laws.inference_truth(truths, e) + float(np.mean(phi))
        for e, phi in arm_phi(law, frame, truths).items()
    }


def dose_oracle(frame: pd.DataFrame, truths: Mapping[str, float]) -> dict[str, float]:
    """``L = psi_0 + P_n phi_0`` of each policy mean."""
    return {p: truths[p] + float(np.mean(phi)) for p, phi in dose_phi(frame, truths).items()}


#: The replicate columns every R1 row carries beside the shared schema (plan rev 8, 5.1): the
#: oracle term ``L`` of the row's estimand and the raw moments of its ``phi_0`` over the draw's
#: rows, from which ``*_properties.py`` re-runs the control variate's condition; and the shares
#: of a direct fit's ``c1`` selections at the grid's edges.
ORACLE_COLUMNS: Final[tuple[str, ...]] = ("oracle", "oracle_m2", "oracle_m4")
EDGE_COLUMNS: Final[tuple[str, ...]] = ("c1_low_edge", "c1_high_edge")


def oracle_columns(phi: np.ndarray, truth: float) -> dict[str, float]:
    """``L = truth + mean(phi)`` and ``mean(phi^2)``, ``mean(phi^4)`` of one draw's rows."""
    phi = np.asarray(phi, dtype=float)
    return {
        "oracle": float(truth + phi.mean()),
        "oracle_m2": float(np.mean(phi**2)),
        "oracle_m4": float(np.mean(phi**4)),
    }


def c1_edges(result: Any) -> dict[str, float]:
    """The shares of a direct fit's ``c1`` selections (every fold and member) at the grid's edges.

    ``NaN`` for an analytic fit.
    """
    from cleverly.riesz.min_distance import GRID

    direct = result.stacks[0][0].direct
    if direct is None:
        return {"c1_low_edge": float("nan"), "c1_high_edge": float("nan")}
    values = np.array([float(f.c1) for m in direct.members for f in m.fits])
    return {
        "c1_low_edge": float(np.mean(np.isclose(values, min(GRID)))),
        "c1_high_edge": float(np.mean(np.isclose(values, max(GRID)))),
    }


# ---------------------------------------------------------------------------- inference rows


def inference_row(estimate: Any, truth: float, ratio: bool) -> dict[str, float]:
    """``truth, estimate, std_error, covered`` on the scale the interval is built on.

    A ratio is read on the log scale. A withheld interval reads its would-be interval
    (``plugin_std_error`` and ``plugin_interval``), as every registered study's rows do.
    """
    std_error, low, high = reported_inference(estimate)
    if ratio:
        return {
            "truth": float(np.log(truth)),
            "estimate": float(estimate.log_psi),
            "std_error": std_error,
            "covered": int(np.log(low) <= np.log(truth) <= np.log(high)),
            "rejected": int(np.log(low) > 0.0 or np.log(high) < 0.0),
        }
    return {
        "truth": float(truth),
        "estimate": float(estimate.psi),
        "std_error": std_error,
        "covered": int(low <= truth <= high),
        "rejected": int(low > 0.0 or high < 0.0),
    }


def plugin_only_row(result: Any, estimand: str, truth: float) -> dict[str, float]:
    """C-invalid's reading: the targeted estimate with the plug-in-only SE.

    The plug-in-only SE is the SD over rows of the targeted plug-in ``P*(1) - P*(0)`` (or
    ``P*(a)``), divided by ``sqrt(n)``: the curve without its residual term. The interval is
    the normal one at the nominal level. Binary outcome only, whose fluctuation scale is the
    outcome's own.
    """
    stages = {stage.member: stage for stage in result.stacks[0]}
    p1, p0 = stages["1"].targeted_plugin, stages["0"].targeted_plugin
    values = {"ate": p1 - p0, "ey1": p1, "ey0": p0}[estimand]
    estimate = float(result.estimates[estimand].psi)
    std_error = float(np.std(values, ddof=1) / np.sqrt(len(values)))
    z = float(norm.ppf(1.0 - ALPHA / 2.0))
    low, high = estimate - z * std_error, estimate + z * std_error
    return {
        "truth": float(truth),
        "estimate": estimate,
        "std_error": std_error,
        "covered": int(low <= truth <= high),
        "rejected": int(low > 0.0 or high < 0.0),
    }


# ---------------------------------------------------------------------------- weak overlap


#: The three statistics of the extreme-representer diagnostic (R1 plan 5.5).
OVERLAP_STATISTICS: Final[tuple[str, ...]] = ("max_over_median", "share_above_20", "kish_share")


def overlap_statistics(result: Any) -> dict[str, float]:
    """The worst member's extreme-representer statistics.

    Per member, on its cell's rows (where its observed representer is not zero): the largest
    ``|alpha|`` over the median ``|alpha|``, the share of ``|alpha| > 20``, and the Kish
    effective-sample share ``(sum alpha)^2 / (m sum alpha^2)`` of ``omega``, which on one
    stage is ``alpha``. The worst member is the largest of the first two and the smallest of
    the third.
    """
    out = {"max_over_median": 0.0, "share_above_20": 0.0, "kish_share": 1.0}
    for stage in result.stacks[0]:
        alpha = np.asarray(stage.omega_observed, dtype=float)
        cell = np.abs(alpha[alpha != 0.0])
        if cell.size == 0:
            continue
        out["max_over_median"] = max(out["max_over_median"], float(cell.max() / np.median(cell)))
        out["share_above_20"] = max(out["share_above_20"], float(np.mean(cell > 20.0)))
        kish = float(cell.sum() ** 2 / (cell.size * np.sum(cell**2)))
        out["kish_share"] = min(out["kish_share"], kish)
    return out


#: The library's shipped tail flag (``riesz/diagnostics.py`` ``Tails``), worst stage per fit.
TAILS_COLUMNS: Final[tuple[str, ...]] = ("tails_extreme", "tails_ess_share", "tails_leverage")


def library_tails(result: Any) -> dict[str, float]:
    """The shipped ``Tails`` reading of a fit: whether any stage's flag is set (``1.0`` or
    ``0.0``), the smallest Kish share and the largest single-row leverage over the stages.

    This is the flag a user reads in ``nuisance_models().representer_frame()``.
    """
    stages = [stage.diagnostics.tails for stage in result.stacks[0]]
    return {
        "tails_extreme": float(any(t.extreme for t in stages)),
        "tails_ess_share": float(min(t.ess_share for t in stages)),
        "tails_leverage": float(max(t.leverage for t in stages)),
    }


def fires(statistics: Mapping[str, float], thresholds: Mapping[str, float]) -> bool:
    """Whether the diagnostic fires: any statistic past its threshold."""
    return bool(
        statistics["max_over_median"] > thresholds["max_over_median"]
        or statistics["share_above_20"] > thresholds["share_above_20"]
        or statistics["kish_share"] < thresholds["kish_share"]
    )


# ---------------------------------------------------------------------------- accounting witnesses


@dataclass(frozen=True)
class SyntheticCell:
    """One cell of a synthetic property run (a design-test witness of the failure accounting).

    ``sd`` is the estimator's SD at the cell's ``n``; the estimate is ``L + noise + shift`` with
    ``L = truth + N(0, sd)`` and a residual of a tenth of ``sd``; the SE is ``se_factor`` times
    the estimate's SD. ``extra`` holds further row columns (a constant or one value per draw).
    """

    family: str
    cell: str
    role: str
    group: str
    n: int
    truth: float
    sd: float
    shift: float = 0.0
    se_factor: float = 1.0
    extra: Mapping[str, Any] = field(default_factory=dict)


def synthetic_rows(cells: Sequence[SyntheticCell], replicates: int, seed: int) -> pd.DataFrame:
    """A synthetic property run: every cell's rows, with exactly 95% coverage on every cell.

    The rows carry the shared schema and the oracle columns, with ``mean(phi^2)`` at the
    efficient variance, so the run's own verdicts read the declared cells' complete cases.
    """
    rng = np.random.default_rng(seed)
    covered = (np.arange(replicates) % 20 != 0).astype(int)
    frames = []
    for spec in cells:
        oracle = spec.truth + rng.normal(0.0, spec.sd, replicates)
        estimate = oracle + rng.normal(0.0, 0.1 * spec.sd, replicates) + spec.shift
        variance = spec.sd**2 * spec.n
        frames.append(
            pd.DataFrame(
                {
                    "property": spec.family,
                    "cell": spec.cell,
                    "role": spec.role,
                    "replicate": np.arange(replicates),
                    "n": spec.n,
                    "requested_replicates": replicates,
                    "failed_replicates": 0,
                    "truth": spec.truth,
                    "estimate": estimate,
                    "std_error": spec.se_factor * spec.sd * np.sqrt(1.01),
                    "covered": covered,
                    "rejected": 0,
                    "oracle": oracle,
                    "oracle_m2": variance,
                    "oracle_m4": 3.0 * variance**2,
                    "c1_low_edge": np.nan,
                    "c1_high_edge": np.nan,
                    **spec.extra,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def lose_draws(
    rows: pd.DataFrame, cells: Sequence[SyntheticCell], groups: Sequence[str], replicate: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``rows`` without draw ``replicate`` of each named draw group, and the failure records
    that cost it: one record per group, naming every cell the draw writes, as
    :func:`~tests.studies.evidence.replication.fit_properties` records a failed key."""
    from tests.studies.evidence.failures import FAILURE_COLUMNS

    records = []
    lost = np.zeros(len(rows), dtype=bool)
    for group in groups:
        members = [spec for spec in cells if spec.group == group]
        names = {spec.cell for spec in members}
        lost |= rows["cell"].isin(names).to_numpy() & (rows["replicate"] == replicate).to_numpy()
        records.append(
            {
                "implementation": "subject",
                "group_id": f"properties/{group}/r{replicate:09d}",
                "scenarios": ";".join(f"{spec.family}/{spec.cell}" for spec in members),
                "replicates": str(replicate),
                "attempt": 1,
                "class": "fitting_failure",
                "stage": "cleverly fit",
                "call": "numpy.linalg:inv",
                "message": "LinAlgError: Singular matrix",
                "seed": "1",
            }
        )
    return rows.loc[~lost].reset_index(drop=True), pd.DataFrame(
        records, columns=list(FAILURE_COLUMNS)
    )


# ---------------------------------------------------------------------------- pilot runs


THREAD_VARIABLES: Final[tuple[str, ...]] = (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
)


def read_raw(raw: Path) -> dict[str, dict[str, Any]]:
    """Every complete line of every ``*.jsonl`` file under ``raw``, by unit key."""
    out: dict[str, dict[str, Any]] = {}
    for path in sorted(raw.glob("*.jsonl")):
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            out[str(record["unit"])] = record
    return out


def run_units(
    units: Sequence[Any],
    one: Callable[[Any], dict[str, Any]],
    unit_key: Callable[[Any], str],
    raw: Path,
    jobs: int,
    tag: str,
) -> None:
    """Fit every unit not yet in ``raw``, appending one JSON line per unit as it finishes.

    A stopped run resumes; a line cut short is skipped and its unit fitted again.
    """
    for variable in THREAD_VARIABLES:
        if os.environ.get(variable) != "1":
            raise SystemExit(f"set {variable}=1 before the pilot")
    raw.mkdir(parents=True, exist_ok=True)
    done = read_raw(raw)
    todo = [unit for unit in units if unit_key(unit) not in done]
    with Pool(jobs) as pool, (raw / f"{tag}.jsonl").open("a") as handle:
        for record in pool.imap_unordered(one, todo):
            handle.write(json.dumps(record) + "\n")
            handle.flush()


def describe(reading: DirectReading) -> dict[str, Any]:
    """A JSON-ready record of a reading."""
    return {
        "errors": reading.errors,
        "statistic": reading.statistic,
        "cap": reading.cap,
        "c1": reading.c1,
    }


__all__ = [
    "ARM_SIGNS",
    "EDGE_COLUMNS",
    "GLM",
    "MAIN_TERMS",
    "N_FOLDS",
    "ORACLE_COLUMNS",
    "ORACLE_MUTATIONS",
    "OVERLAP_STATISTICS",
    "POLICY_KEYS",
    "REV1_ADDITIVE",
    "TAILS_COLUMNS",
    "Arm",
    "DirectReading",
    "SyntheticCell",
    "arm_floor",
    "arm_limit",
    "arm_oracle",
    "arm_phi",
    "c1_edges",
    "cached_arm_limits",
    "cached_dose_limits",
    "cosine_tensor_on_grid",
    "dose_limit",
    "dose_oracle",
    "dose_phi",
    "fires",
    "fit_arm",
    "fit_dose",
    "inference_row",
    "library_tails",
    "limit_errors",
    "lose_draws",
    "oracle_columns",
    "overlap_statistics",
    "plugin_only_row",
    "projection",
    "read_arm",
    "read_dose",
    "relative_error",
    "synthetic_rows",
    "timed",
    "training_size",
]
