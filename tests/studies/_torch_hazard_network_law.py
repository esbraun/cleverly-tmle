"""The law, the truths and the fits of the ``torch-hazard-network`` study (X94 part (b), S-b).

The study measures cross-fitted one-step hazard ``LTMLE`` of a two-cause competing-risks law at
four nodes with :class:`~cleverly.learners.torch.HazardNetwork` as the hazard learner. The X94
plan (``rows/X94/plan.md`` section 5.2 in the plans repository) declares the law and the arms;
this module holds them.

**Law.** ``W = (W1, ..., W5)`` i.i.d. uniform on ``[-1, 1]`` and ``f(W) = W4**2 - 1/3``. The
baseline treatment has ``logit g0(W) = -0.2 + 0.5 W1 + 2.5 f(W)``. At each node
``k = 1, ..., 4`` a unit still in the study is first censored with
``logit P(censored at k | A, W) = -3.2 + 0.5 W1 + 0.3 A``, and an uncensored unit then has
cause ``l`` with probability ``lambda_l(k | A, W) = exp(eta_l) / (1 + exp(eta_1) + exp(eta_2))``,

- ``eta_1(k, a, W) = -2.4 + 0.15 k + 1.5 f(W) + a (-0.6 + 2.5 f(W)) + 0.7 sin(pi W1)``,
- ``eta_2(k, a, W) = -3.0 + 0.6 W2**2 + 0.4 a W3``.

``W5`` enters nothing. A unit with an event of either cause leaves the study. The package's
censoring indicator is ``C_k = 1`` for a unit seen uncensored at node ``k``.

**Targets.** The cause-1 cumulative incidence ``F_1(t | a) = P(T <= t, J = 1)`` under the static
regimens ``A = 1`` (``arm1``) and ``A = 0`` (``arm0``), and their difference, at ``t = 2`` and
``t = 4``: six targets of every fit (:data:`TARGETS`). :func:`truths` sums them exactly over the
nodes and integrates ``W`` by Gauss-Legendre quadrature, and :func:`efficiency_sd` integrates
the variance of each target's efficient influence curve the same way.

**Draw order.** One ``numpy.random.default_rng(seed)`` draws, in this order, ``W`` as an
``(n, 5)`` uniform array, ``A`` as ``binomial(1, g0)``, the censoring uniforms as an ``(n, 4)``
array, and the event uniforms as an ``(n, 4)`` array. A unit is censored at node ``k`` when its
censoring uniform is below the censoring probability, and an uncensored unit has cause 1 when
its event uniform is below ``lambda_1`` and cause 2 when it lies in
``[lambda_1, lambda_1 + lambda_2)``. Columns after a unit leaves are ``NaN``.

**Arms** (:data:`ARMS`), each an ``LTMLE({"arm0": 0, "arm1": 1}, reference="arm0",
survival_model="hazard", targeting="one_step", n_folds=5, simultaneous=False)`` fit with the
fold seed as its ``random_state``:

``network``
    ``HazardNetwork()`` for the hazards and ``TorchMLPClassifier()`` for the treatment and the
    censoring, all at their defaults, each with its own ``random_state`` from a declared stream.
``super_learner``
    The shipped hazard fit with the package's default Super Learner in every slot (the plan's
    comparison arm S); reported, not gated.
``main_terms``
    The control: ``LogisticRegression(C=1e6, max_iter=2000)`` on the main terms in every slot.
``oracle``
    The classifier hazard path with logistic regressions on the law's own basis terms: the
    pseudo-hazards on ``(sin(pi W1), W2**2, f, A, A f, A W3)`` (exact for cause 2, which the
    sequential fit regresses among the units free of cause 1, so that its logit is ``eta_2``;
    an approximation for cause 1), the treatment on ``(W1, f)`` and the censoring on
    ``(W1, A)``, each with an intercept. Both mechanisms are correctly specified, so the fit is
    consistent by double robustness. :func:`hazard_basis` and its siblings refuse any other
    design width.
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
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

from cleverly.learners.torch import HazardNetwork, TorchMLPClassifier
from cleverly.longitudinal import LTMLE

#: The four nuisance-learner arms.
Arm = Literal["network", "super_learner", "main_terms", "oracle"]
ARMS: tuple[Arm, ...] = ("network", "super_learner", "main_terms", "oracle")

#: The node count (the node count of ``G32.competing``) and the sample size of every fit.
N_TIMES = 4
N = 2_000

#: The cross-fitting folds of every fit.
N_FOLDS = 5

#: The baseline covariates, in the order the learners receive them.
COVARIATES = tuple(f"W{j}" for j in range(1, 6))

#: The two causes, the cause-1 event columns and the cause-2 event columns, by node.
CAUSES = ("cause1", "cause2")
NODES = tuple(range(1, N_TIMES + 1))
EVENT_COLUMNS = {cause: tuple(f"E{j}_{k}" for k in NODES) for j, cause in enumerate(CAUSES, 1)}
CENSORING_COLUMNS = tuple(f"C{k}" for k in NODES)

#: The regimens and the reference of every fit.
REGIMENS: Final = {"arm0": 0, "arm1": 1}
REFERENCE: Final = "arm0"

#: The horizons the targets read.
HORIZONS = (2, 4)

#: The six targets of every fit, by short label: ``(the reported name, horizon, kind)``, with
#: ``kind`` the treated arm (``1``), the control arm (``0``) or the difference (``"rd"``).
TARGETS: dict[str, tuple[str, int, int | str]] = {}
for _t in HORIZONS:
    TARGETS[f"risk1_t{_t}"] = (f"cif_regimen[arm1, cause1 @ t={_t}]", _t, 1)
    TARGETS[f"risk0_t{_t}"] = (f"cif_regimen[arm0, cause1 @ t={_t}]", _t, 0)
    TARGETS[f"rd_t{_t}"] = (f"ate_regimen[arm1 vs arm0, cause1 @ t={_t}]", _t, "rd")
del _t

#: The coefficients of the declared law (plan 5.2).
TREATMENT_INTERCEPT, TREATMENT_W1, TREATMENT_F = -0.2, 0.5, 2.5
CENSORING_INTERCEPT, CENSORING_W1, CENSORING_A = -3.2, 0.5, 0.3
CAUSE1_INTERCEPT, CAUSE1_NODE, CAUSE1_F = -2.4, 0.15, 1.5
CAUSE1_A, CAUSE1_AF, CAUSE1_SIN = -0.6, 2.5, 0.7
CAUSE2_INTERCEPT, CAUSE2_W2SQ, CAUSE2_AW3 = -3.0, 0.6, 0.4

#: The inverse penalty and iteration cap of every logistic regression the study fits.
LOGISTIC_C = 1e6
LOGISTIC_MAX_ITER = 2_000

#: The learner slots of a network fit, each with its own seed stream label.
LEARNER_SLOTS = ("hazard", "treatment", "censoring")


def effect_modifier(w: np.ndarray) -> np.ndarray:
    """``f(W) = W4**2 - 1/3``, which has mean zero under the uniform law."""
    return w[:, 3] ** 2 - 1.0 / 3.0


def propensity(w: np.ndarray) -> np.ndarray:
    """``g0(W) = P(A = 1 | W)``."""
    return expit(TREATMENT_INTERCEPT + TREATMENT_W1 * w[:, 0] + TREATMENT_F * effect_modifier(w))


def censoring(a: np.ndarray, w: np.ndarray) -> np.ndarray:
    """``P(censored at k | A = a, W)``, the same at every node."""
    return expit(CENSORING_INTERCEPT + CENSORING_W1 * w[:, 0] + CENSORING_A * a)


def logits(k: int, a: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(eta_1, eta_2)`` at node ``k``."""
    f = effect_modifier(w)
    eta1 = (
        CAUSE1_INTERCEPT
        + CAUSE1_NODE * k
        + CAUSE1_F * f
        + a * (CAUSE1_A + CAUSE1_AF * f)
        + CAUSE1_SIN * np.sin(np.pi * w[:, 0])
    )
    eta2 = CAUSE2_INTERCEPT + CAUSE2_W2SQ * w[:, 1] ** 2 + CAUSE2_AW3 * a * w[:, 2]
    return eta1, eta2


def hazards(k: int, a: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(lambda_1, lambda_2)`` at node ``k``: the softmax of ``(0, eta_1, eta_2)``."""
    eta1, eta2 = logits(k, a, w)
    total = 1.0 + np.exp(eta1) + np.exp(eta2)
    return np.exp(eta1) / total, np.exp(eta2) / total


def draw(n: int, seed: int) -> pd.DataFrame:
    """One sample from an explicit seed, in the declared draw order, on the wide layout."""
    rng = np.random.default_rng(seed)
    w = rng.uniform(-1.0, 1.0, size=(n, len(COVARIATES)))
    a = rng.binomial(1, propensity(w)).astype(float)
    censor_u = rng.uniform(size=(n, N_TIMES))
    event_u = rng.uniform(size=(n, N_TIMES))
    frame = pd.DataFrame(w, columns=list(COVARIATES))
    frame["A"] = a
    in_study = np.ones(n, dtype=bool)
    drop = censoring(a, w)
    for k in NODES:
        stays = in_study & (censor_u[:, k - 1] >= drop)
        frame[CENSORING_COLUMNS[k - 1]] = np.where(in_study, stays.astype(float), np.nan)
        first, second = hazards(k, a, w)
        u = event_u[:, k - 1]
        one = stays & (u < first)
        two = stays & (u >= first) & (u < first + second)
        frame[EVENT_COLUMNS["cause1"][k - 1]] = np.where(stays, one.astype(float), np.nan)
        frame[EVENT_COLUMNS["cause2"][k - 1]] = np.where(stays, two.astype(float), np.nan)
        in_study = stays & ~one & ~two
    return frame


#: The columns of every fit, as ``LTMLE.fit`` keyword arguments.
COLUMNS: Final[dict[str, Any]] = {
    "outcome": {cause: list(columns) for cause, columns in EVENT_COLUMNS.items()},
    "treatment": "A",
    "baseline": list(COVARIATES),
    "censoring": list(CENSORING_COLUMNS),
}


# ------------------------------------------------------------------- the truths and the bound

#: Gauss-Legendre points per coordinate of the quadrature over ``(W1, W2, W3, W4)``.
QUADRATURE_POINTS = 24


def _grid(points: int) -> tuple[np.ndarray, np.ndarray]:
    """The product Gauss-Legendre rule over ``(W1, W2, W3, W4)`` for the uniform law."""
    nodes, weights = np.polynomial.legendre.leggauss(points)
    weights = weights / 2.0
    grid = np.stack(np.meshgrid(nodes, nodes, nodes, nodes, indexing="ij"), -1).reshape(-1, 4)
    mass = np.prod(
        np.stack(np.meshgrid(weights, weights, weights, weights, indexing="ij"), -1).reshape(-1, 4),
        axis=1,
    )
    w = np.zeros((grid.shape[0], len(COVARIATES)))
    w[:, :4] = grid
    return w, mass


def incidence(a: float, w: np.ndarray, horizon: int) -> np.ndarray:
    """``F_1(horizon | a, W)``, summed exactly over the nodes."""
    arm = np.full(len(w), float(a))
    survival = np.ones(len(w))
    out = np.zeros(len(w))
    for k in range(1, horizon + 1):
        first, second = hazards(k, arm, w)
        out += survival * first
        survival = survival * (1.0 - first - second)
    return out


def martingale_variance(a: float, w: np.ndarray, horizon: int) -> np.ndarray:
    """The conditional variance term of the efficient influence curve of ``F_1(horizon | a)``.

    The curve is ``sum_k 1{A = a} 1{at risk and uncensored at k} / (g_a prod_{s <= k} c_s)
    (Z_k - Q_k) + F_1(horizon | a, W) - psi``, with ``Q_k`` the cause-1 incidence by the horizon
    among the units at risk at ``k`` and ``Z_k = dN_1k + (1 - dN_1k - dN_2k) Q_{k+1}``. Its terms
    are orthogonal, and a unit is at risk and uncensored at ``k`` with probability
    ``g_a S(k - 1) prod_{s <= k} c_s``, so given ``W`` the martingale part has variance
    ``sum_k S(k - 1) Var(Z_k) / (g_a prod_{s <= k} c_s)``.
    """
    arm = np.full(len(w), float(a))
    g = propensity(w) if a == 1 else 1.0 - propensity(w)
    kept = 1.0 - censoring(arm, w)
    steps = [hazards(k, arm, w) for k in range(1, horizon + 1)]
    later = np.zeros(len(w))
    second_moment: list[np.ndarray] = []
    regression: list[np.ndarray] = []
    for first, second in reversed(steps):
        none = 1.0 - first - second
        second_moment.append(first + none * later**2)
        later = first + none * later
        regression.append(later)
    second_moment.reverse()
    regression.reverse()
    out = np.zeros(len(w))
    survival = np.ones(len(w))
    for k, (first, second) in enumerate(steps, 1):
        out += survival * (second_moment[k - 1] - regression[k - 1] ** 2) / kept**k
        survival = survival * (1.0 - first - second)
    return out / g


@cache
def truths(points: int = QUADRATURE_POINTS) -> dict[str, float]:
    """Every target's exact truth, by quadrature over ``W``."""
    w, mass = _grid(points)
    out: dict[str, float] = {}
    for label, (_, horizon, kind) in TARGETS.items():
        if kind == "rd":
            value = incidence(1, w, horizon) - incidence(0, w, horizon)
        else:
            value = incidence(int(kind), w, horizon)
        out[label] = float(mass @ value)
    return out


@cache
def efficiency_sd(points: int = QUADRATURE_POINTS) -> dict[str, float]:
    """The SD of every target's efficient influence curve, by quadrature over ``W``."""
    w, mass = _grid(points)
    out: dict[str, float] = {}
    for label, (_, horizon, kind) in TARGETS.items():
        if kind == "rd":
            centre = incidence(1, w, horizon) - incidence(0, w, horizon)
            noise = martingale_variance(1, w, horizon) + martingale_variance(0, w, horizon)
        else:
            centre = incidence(int(kind), w, horizon)
            noise = martingale_variance(int(kind), w, horizon)
        mean = float(mass @ centre)
        out[label] = math.sqrt(float(mass @ ((centre - mean) ** 2 + noise)))
    return out


# ----------------------------------------------------------------------------- the oracle bases


def _width(x: Any, width: int, name: str) -> np.ndarray:
    matrix = np.asarray(x, dtype=float)
    if matrix.ndim != 2 or matrix.shape[1] != width:
        raise ValueError(
            f"{name} expects {width} columns, got shape {matrix.shape}; the learner's column "
            "contract has changed"
        )
    return matrix


def _treated(m: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    w, a = m[:, :5], m[:, 5]
    if not np.all(np.isin(a, (0.0, 1.0))):
        raise ValueError(f"{name} expects the binary treatment in column 5")
    return w, a


def hazard_basis(x: Any) -> np.ndarray:
    """``(sin(pi W1), W2**2, f, A, A f, A W3)`` from the hazard design ``(W1, ..., W5, A)``."""
    w, a = _treated(_width(x, 6, "hazard_basis"), "hazard_basis")
    f = effect_modifier(w)
    return np.column_stack([np.sin(np.pi * w[:, 0]), w[:, 1] ** 2, f, a, a * f, a * w[:, 2]])


def treatment_basis(x: Any) -> np.ndarray:
    """``(W1, f)`` from the treatment design ``(W1, ..., W5)``."""
    w = _width(x, 5, "treatment_basis")
    return np.column_stack([w[:, 0], effect_modifier(w)])


def censoring_basis(x: Any) -> np.ndarray:
    """``(W1, A)`` from the censoring design ``(W1, ..., W5, A)``."""
    w, a = _treated(_width(x, 6, "censoring_basis"), "censoring_basis")
    return np.column_stack([w[:, 0], a])


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=LOGISTIC_C, max_iter=LOGISTIC_MAX_ITER)


def _on(basis: Callable[[Any], np.ndarray]) -> Pipeline:
    return Pipeline([("basis", FunctionTransformer(basis)), ("model", _logistic())])


# ----------------------------------------------------------------------------------- the fits


@dataclass(frozen=True)
class LearnerSeeds:
    """The ``random_state`` of each network a fit trains, one per slot."""

    hazard: int
    treatment: int
    censoring: int


def learners(arm: Arm, seeds: LearnerSeeds | None = None) -> dict[str, Any]:
    """The nuisance learners of ``arm``, as ``LTMLE`` keyword arguments.

    The ``network`` arm needs ``seeds``; the other arms take none. The ``super_learner`` arm
    passes no learner, so every slot takes the package default.
    """
    if arm == "network":
        if seeds is None:
            raise ValueError("the network arm needs its learner seeds")
        return {
            "outcome_learner": HazardNetwork(random_state=seeds.hazard),
            "treatment_learner": TorchMLPClassifier(random_state=seeds.treatment),
            "censoring_learner": TorchMLPClassifier(random_state=seeds.censoring),
        }
    if arm == "super_learner":
        return {}
    if arm == "main_terms":
        return {
            "outcome_learner": _logistic(),
            "treatment_learner": _logistic(),
            "censoring_learner": _logistic(),
        }
    if arm == "oracle":
        return {
            "outcome_learner": _on(hazard_basis),
            "treatment_learner": _on(treatment_basis),
            "censoring_learner": _on(censoring_basis),
        }
    raise KeyError(f"no arm {arm!r}; expected one of {ARMS}")


def estimator(arm: Arm, fold_seed: int, seeds: LearnerSeeds | None = None) -> LTMLE:
    """The declared ``LTMLE`` of ``arm``."""
    return LTMLE(
        REGIMENS,
        reference=REFERENCE,
        survival_model="hazard",
        targeting="one_step",
        n_folds=N_FOLDS,
        simultaneous=False,
        random_state=fold_seed,
        **learners(arm, seeds),
    )


def fit(frame: pd.DataFrame, arm: Arm, fold_seed: int, seeds: LearnerSeeds | None = None) -> Any:
    """The ``LTMLEResult`` of one declared fit of ``frame``."""
    return estimator(arm, fold_seed, seeds).fit(frame, **COLUMNS)


def estimates(result: Any) -> dict[str, Any]:
    """Each target's reported estimate of a fit, by short label."""
    return {label: result[name] for label, (name, _, _) in TARGETS.items()}


def initial_estimates(result: Any) -> dict[str, float]:
    """Each target's plug-in at the fit's initial (untargeted) hazards, by short label.

    The fit's targeting record holds the initial plug-in of every target it solved, in
    ``targets`` order; a contrast is the difference of its two levels' plug-ins.
    """
    index = result.parameter_index or {}
    plug_in: dict[tuple[Any, ...], float] = {}
    for fit_record in result.fits.values():
        record = fit_record.hazard
        targets = list(dict.fromkeys(tuple(target[:3]) for target in record.targets))
        for target, value in zip(targets, record.initial_levels, strict=True):
            plug_in[target] = float(value)
    out: dict[str, float] = {}
    for label, (name, _, _) in TARGETS.items():
        level, cause, horizon = index[name]
        if " vs " in level:
            left, right = level.split(" vs ")
            out[label] = plug_in[(left, cause, horizon)] - plug_in[(right, cause, horizon)]
        else:
            out[label] = plug_in[(level, cause, horizon)]
    return out
