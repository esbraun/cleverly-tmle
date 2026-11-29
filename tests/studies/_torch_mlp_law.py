"""The law, the truth and the fits of the ``torch-mlp-learners`` study (X94 part (a), S-a).

The study measures cross-fitted point-treatment ``TMLE`` with the PyTorch perceptrons of
:mod:`cleverly.learners.torch` as every nuisance learner. The X94 plan (``rows/X94/plan.md``
section 5.1 in the plans repository) declares the law and the arms; this module holds them.

**Law.** ``W = (W1, ..., W6)`` i.i.d. uniform on ``[-1, 1]`` and ``f(W) = W4**2 - 1/3``, which
has mean zero. The treatment has ``logit g0(W) = -0.2 + 0.4 W1 - 0.5 W2 + 2.5 f(W)``. The outcome
is ``Y = Q0(A, W) + e`` with ``Q0(a, W) = W1 W2 + cos(pi W3) + a (0.5 + 2.0 f(W) - W5 W6)`` and
``e`` a normal draw of SD 0.5 clipped at ``+-1.5``, which is symmetric, so ``E e = 0``. The
truth is ``psi0 = E[Q0(1, W) - Q0(0, W)] = 0.5`` exactly, because ``E f = 0`` and
``E W5 W6 = 0`` (:data:`TRUTH`). ``Y`` lies in ``[-4.667, 6.333]``, inside the declared
outcome bounds :data:`Q_BOUNDS`. The shared ``f`` puts one direction in both the propensity's
residual and the effect modifier, so a main-terms fit of both nuisances is biased in the limit.

**Missing outcomes.** The ``missing`` law is the same law with the outcome observed at random:
``logit P(Delta = 1 | A, W) = 1.2 - 0.8 W1 W6 + 0.5 A + 1.0 f(W)``. The truth is still 0.5.

**Draw order.** One ``numpy.random.default_rng(seed)`` draws, in this order, ``W`` as an
``(n, 6)`` uniform array, ``A`` as ``binomial(1, g0)``, the noise as ``normal(0, 0.5, n)`` then
clipped, and on the ``missing`` law ``Delta`` as ``binomial(1, P(Delta = 1 | A, W))``. An
unobserved outcome is ``NaN``.

**Arms** (:data:`ARMS`), each a ``TMLE(n_folds=5, q_bounds=(-5, 6.5), estimands=["ate"])``
fit with the fold seed as its ``random_state``:

``mlp``
    ``TorchMLPRegressor()`` for the outcome and ``TorchMLPClassifier()`` for the treatment and,
    on the ``missing`` law, the observation mechanism, all at their defaults, each with its own
    ``random_state`` from a declared stream.
``main_terms``
    The control: ``LinearRegression()`` for the outcome and
    ``LogisticRegression(C=1e6, max_iter=2000)`` for each mechanism, on the main terms.
``oracle``
    The correctly specified parametric learners on the law's own basis terms: a linear outcome
    regression on ``(W1 W2, cos(pi W3), A, A f, A W5 W6)``, a logistic treatment regression on
    ``(W1, W2, f)`` and a logistic observation regression on ``(W1 W6, A, f)``, each with an
    intercept. The outcome learner receives the columns ``(A, W1, ..., W6)`` and each mechanism
    learner ``(W1, ..., W6)`` or ``(A, W1, ..., W6)``; :func:`outcome_basis` and its siblings
    refuse any other width, so a changed column contract stops the fit instead of fitting a
    wrong basis.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from cleverly.estimators import TMLE
from cleverly.learners.torch import TorchMLPClassifier, TorchMLPRegressor

#: The two laws: complete outcomes, and outcomes missing at random.
Law = Literal["complete", "missing"]
LAWS: tuple[Law, ...] = ("complete", "missing")

#: The three nuisance-learner arms.
Arm = Literal["mlp", "main_terms", "oracle"]
ARMS: tuple[Arm, ...] = ("mlp", "main_terms", "oracle")

#: The reported parameter of every fit.
ESTIMAND: Final = "ate"

#: The exact truth of both laws.
TRUTH = 0.5

#: The sample size of every fit.
N = 2_000

#: The cross-fitting folds and the declared outcome bounds of every fit.
N_FOLDS = 5
Q_BOUNDS = (-5.0, 6.5)

#: The covariate columns, in the order the learners receive them.
COVARIATES = tuple(f"W{j}" for j in range(1, 7))

#: The coefficients of the declared law (plan 5.1).
TREATMENT_INTERCEPT, TREATMENT_W1, TREATMENT_W2, TREATMENT_F = -0.2, 0.4, -0.5, 2.5
EFFECT_INTERCEPT, EFFECT_F = 0.5, 2.0
OBSERVATION_INTERCEPT, OBSERVATION_W1W6, OBSERVATION_A, OBSERVATION_F = 1.2, -0.8, 0.5, 1.0
NOISE_SD = 0.5
NOISE_CLIP = 1.5

#: The inverse penalty and iteration cap of every logistic regression the study fits. At
#: ``C = 1e6`` the penalty is negligible at n = 1,600 training rows.
LOGISTIC_C = 1e6
LOGISTIC_MAX_ITER = 2_000

#: The learner slots of a fit, each with its own seed stream label.
LEARNER_SLOTS = ("outcome", "treatment", "missingness")


def effect_modifier(w: np.ndarray) -> np.ndarray:
    """``f(W) = W4**2 - 1/3``, which has mean zero under the uniform law."""
    return w[:, 3] ** 2 - 1.0 / 3.0


def propensity(w: np.ndarray) -> np.ndarray:
    """``g0(W) = P(A = 1 | W)``."""
    return expit(
        TREATMENT_INTERCEPT
        + TREATMENT_W1 * w[:, 0]
        + TREATMENT_W2 * w[:, 1]
        + TREATMENT_F * effect_modifier(w)
    )


def blip(w: np.ndarray) -> np.ndarray:
    """``Q0(1, W) - Q0(0, W) = 0.5 + 2.0 f(W) - W5 W6``."""
    return EFFECT_INTERCEPT + EFFECT_F * effect_modifier(w) - w[:, 4] * w[:, 5]


def outcome_mean(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``Q0(a, W) = W1 W2 + cos(pi W3) + a (0.5 + 2.0 f(W) - W5 W6)``."""
    return w[:, 0] * w[:, 1] + np.cos(np.pi * w[:, 2]) + a * blip(w)


def observation(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``P(Delta = 1 | A = a, W)`` on the ``missing`` law."""
    return expit(
        OBSERVATION_INTERCEPT
        + OBSERVATION_W1W6 * w[:, 0] * w[:, 5]
        + OBSERVATION_A * a
        + OBSERVATION_F * effect_modifier(w)
    )


def noise_variance() -> float:
    """The variance of a normal of SD :data:`NOISE_SD` clipped at ``+-NOISE_CLIP``.

    With ``k = NOISE_CLIP / NOISE_SD``, ``E e**2 = s**2 [1 - 2 Phi(-k) - 2 k phi(k)] +
    2 c**2 Phi(-k)``; the mean is zero by symmetry.
    """
    s, c = NOISE_SD, NOISE_CLIP
    k = c / s
    tail = float(norm.cdf(-k))
    return s**2 * (1.0 - 2.0 * tail - 2.0 * k * float(norm.pdf(k))) + 2.0 * c**2 * tail


def outcome_support() -> tuple[float, float]:
    """The exact support of ``Y``: ``Q0`` over ``[-1, 1]**6`` and ``a in {0, 1}``, plus the clip."""
    # W1 W2 and cos(pi W3) each span [-1, 1]; the blip spans [0.5 - 2/3 - 1, 0.5 + 4/3 + 1].
    low_blip = EFFECT_INTERCEPT - EFFECT_F / 3.0 - 1.0
    high_blip = EFFECT_INTERCEPT + EFFECT_F * 2.0 / 3.0 + 1.0
    return -2.0 + min(0.0, low_blip) - NOISE_CLIP, 2.0 + max(0.0, high_blip) + NOISE_CLIP


def draw(law: Law, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``law`` from an explicit seed, in the declared draw order."""
    if law not in LAWS:
        raise KeyError(f"no law {law!r}; expected one of {LAWS}")
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1.0, 1.0, size=(n, 6))
    a = rng.binomial(1, propensity(w))
    noise = np.clip(rng.normal(0.0, NOISE_SD, size=n), -NOISE_CLIP, NOISE_CLIP)
    frame = pd.DataFrame(w, columns=list(COVARIATES))
    frame["A"] = a
    frame["Y"] = outcome_mean(a, w) + noise
    if law == "missing":
        delta = rng.binomial(1, observation(a, w))
        frame["Delta"] = delta
        frame.loc[delta == 0, "Y"] = np.nan
    return frame


# ----------------------------------------------------------------------------- the oracle bases


def _width(x: Any, width: int, name: str) -> np.ndarray:
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != width:
        raise ValueError(
            f"{name} expects {width} columns, got shape {matrix.shape}; the learner's column "
            "contract has changed"
        )
    return matrix


def outcome_basis(x: Any) -> np.ndarray:
    """``(W1 W2, cos(pi W3), A, A f, A W5 W6)`` from the outcome design ``(A, W1, ..., W6)``."""
    m = _width(x, 7, "outcome_basis")
    a, w = m[:, 0], m[:, 1:]
    if not np.all(np.isin(a, (0.0, 1.0))):
        raise ValueError("outcome_basis expects the binary treatment in column 0")
    return np.column_stack(
        [
            w[:, 0] * w[:, 1],
            np.cos(np.pi * w[:, 2]),
            a,
            a * effect_modifier(w),
            a * w[:, 4] * w[:, 5],
        ]
    )


def treatment_basis(x: Any) -> np.ndarray:
    """``(W1, W2, f)`` from the treatment design ``(W1, ..., W6)``."""
    w = _width(x, 6, "treatment_basis")
    return np.column_stack([w[:, 0], w[:, 1], effect_modifier(w)])


def observation_basis(x: Any) -> np.ndarray:
    """``(W1 W6, A, f)`` from the observation design ``(A, W1, ..., W6)``."""
    m = _width(x, 7, "observation_basis")
    a, w = m[:, 0], m[:, 1:]
    if not np.all(np.isin(a, (0.0, 1.0))):
        raise ValueError("observation_basis expects the binary treatment in column 0")
    return np.column_stack([w[:, 0] * w[:, 5], a, effect_modifier(w)])


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=LOGISTIC_C, max_iter=LOGISTIC_MAX_ITER)


def _on(basis: Callable[[Any], np.ndarray], model: Any) -> Pipeline:
    return Pipeline([("basis", FunctionTransformer(basis)), ("model", model)])


# ----------------------------------------------------------------------------------- the fits


@dataclass(frozen=True)
class LearnerSeeds:
    """The ``random_state`` of each network a fit trains, one per slot."""

    outcome: int
    treatment: int
    missingness: int


def learners(arm: Arm, law: Law, seeds: LearnerSeeds | None = None) -> dict[str, Any]:
    """The nuisance learners of ``arm`` on ``law``, as ``TMLE`` keyword arguments.

    The ``mlp`` arm needs ``seeds``; the parametric arms take none.
    """
    if arm == "mlp":
        if seeds is None:
            raise ValueError("the mlp arm needs its learner seeds")
        chosen: dict[str, Any] = {
            "outcome_learner": TorchMLPRegressor(random_state=seeds.outcome),
            "treatment_learner": TorchMLPClassifier(random_state=seeds.treatment),
        }
        if law == "missing":
            chosen["missingness_learner"] = TorchMLPClassifier(random_state=seeds.missingness)
        return chosen
    if arm == "main_terms":
        chosen = {"outcome_learner": LinearRegression(), "treatment_learner": _logistic()}
        if law == "missing":
            chosen["missingness_learner"] = _logistic()
        return chosen
    if arm == "oracle":
        chosen = {
            "outcome_learner": _on(outcome_basis, LinearRegression()),
            "treatment_learner": _on(treatment_basis, _logistic()),
        }
        if law == "missing":
            chosen["missingness_learner"] = _on(observation_basis, _logistic())
        return chosen
    raise KeyError(f"no arm {arm!r}; expected one of {ARMS}")


def estimator(arm: Arm, law: Law, fold_seed: int, seeds: LearnerSeeds | None = None) -> TMLE:
    """The declared ``TMLE`` of ``arm`` on ``law``."""
    return TMLE(
        n_folds=N_FOLDS,
        q_bounds=Q_BOUNDS,
        estimands=[ESTIMAND],
        random_state=fold_seed,
        **learners(arm, law, seeds),
    )


def fit(
    frame: pd.DataFrame,
    arm: Arm,
    law: Law,
    fold_seed: int,
    seeds: LearnerSeeds | None = None,
) -> Any:
    """The ``TMLEResult`` of one declared fit of ``frame``; its ``[ESTIMAND]`` is the estimate."""
    return (
        estimator(arm, law, fold_seed, seeds)
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(COVARIATES),
            delta="Delta" if law == "missing" else None,
        )
        .single()
    )


def untargeted_ate(result: Any) -> float:
    """The fit's untargeted plug-in: the mean of the out-of-fold ``Qn(1, W) - Qn(0, W)``."""
    nuisance = result.nuisance
    control, treated = nuisance.outcome.levels
    q0 = np.asarray(nuisance.scaler.unscale_levels(nuisance.outcome.arms[control]), dtype=float)
    q1 = np.asarray(nuisance.scaler.unscale_levels(nuisance.outcome.arms[treated]), dtype=float)
    return float(np.mean(q1 - q0))


# ------------------------------------------------------------------------- the efficiency bound

#: Gauss-Legendre points per coordinate of the efficiency-bound quadrature.
QUADRATURE_POINTS = 24


@cache
def efficiency_bound(law: Law, points: int = QUADRATURE_POINTS) -> float:
    """The SD of the efficient influence curve of the ATE on ``law``, by quadrature.

    ``Var D* = E[(blip(W) - psi0)**2] + Var(e) E[1/(g0 pi1) + 1/((1 - g0) pi0)]`` with
    ``pi_a = 1`` on the complete law. The noise is homoscedastic. The first term depends on
    ``(W4, W5, W6)`` and the second on ``(W1, W2, W4, W6)``, so each is a product
    Gauss-Legendre rule over its own coordinates, exact to the rule's order in the polynomial
    first term.
    """
    if law not in LAWS:
        raise KeyError(f"no law {law!r}")
    nodes, weights = np.polynomial.legendre.leggauss(points)
    weights = weights / 2.0  # the uniform density on [-1, 1]
    grid = np.stack(np.meshgrid(nodes, nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 4)
    mass = np.prod(
        np.stack(np.meshgrid(weights, weights, weights, weights, indexing="ij"), -1).reshape(-1, 4),
        axis=1,
    )
    # The blip term over (W4, W5, W6); the weight term over (W1, W2, W4, W6).
    blip_mass = np.prod(
        np.stack(np.meshgrid(weights, weights, weights, indexing="ij"), -1).reshape(-1, 3), axis=1
    )
    triple = np.stack(np.meshgrid(nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 3)
    wb = np.zeros((triple.shape[0], 6))
    wb[:, 3], wb[:, 4], wb[:, 5] = triple[:, 0], triple[:, 1], triple[:, 2]
    blip_variance = float(blip_mass @ (blip(wb) - TRUTH) ** 2)
    w = np.zeros((grid.shape[0], 6))
    w[:, 0], w[:, 1], w[:, 3], w[:, 5] = grid[:, 0], grid[:, 1], grid[:, 2], grid[:, 3]
    g = propensity(w)
    if law == "missing":
        pi1, pi0 = observation(np.ones(len(w)), w), observation(np.zeros(len(w)), w)
    else:
        pi1 = pi0 = np.ones(len(w))
    inverse = float(mass @ (1.0 / (g * pi1) + 1.0 / ((1.0 - g) * pi0)))
    return math.sqrt(blip_variance + noise_variance() * inverse)


#: The exact variance of the blip, ``E[(2 f - W5 W6)**2] = 4 (1/5 - 1/9) + 1/9 = 21/45``.
BLIP_VARIANCE = 21.0 / 45.0
