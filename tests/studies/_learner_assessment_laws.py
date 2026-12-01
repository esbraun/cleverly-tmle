"""The laws and pipelines of the X130 Part A study (``learner-assessment-point``).

Plan section 5 (X130 rev 12, plans repository). The subject is the learner-assessment tools,
not the learners: on laws where a pipeline is known to fail the tool must say so, and where it
is known to work it must not.

**Law L1.** ``W = (W1, W2, W3, W4, B1, B2)``: four independent standard normals and two
independent fair coins. The propensity is

``g(W) = expit(-0.3 + 1.1 (1.2 W1 - 1.0 W2 + 0.8 B1 + 1.2 W3 B2 - 0.6 W3))``,

with no threshold and no clip (5th and 95th percentiles 0.049 and 0.963), so a
pairwise-interaction logistic model represents it. The outcome mean is

``m(a, W) = 0.5 W1^2 + 0.8 W2 W3 + 0.9 W3 B2 + 1(W4 > 0.3) + 0.5 B1 + a (1 + 0.5 B2 + 0.4 W1)``

and ``Y = m(A, W) + (0.6 + 0.4 |W1|) e`` with ``e ~ N(0, 1)``. The ATE is
``E[1 + 0.5 B2 + 0.4 W1] = 1.25`` exactly.

**Law L2.** The same ``W`` and ``g``, with a binary ``Y``:
``logit P(Y = 1 | A, W) = c0 + c1 m(A, W)``. ``c1`` is chosen by the declaration's screen from
:data:`L2_SLOPES`; ``c0`` is the one value that sets ``P(Y = 1) = 0.4`` (:func:`l2_intercept`).
Its ATE is a three-dimensional Gauss-Hermite sum over ``(W1, W2, W3)``, with ``W4`` entering
through ``P(W4 > 0.3)`` and the coins summed exactly (:func:`truth`).
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import optimize, stats
from scipy.special import expit
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

COVARIATES = ("W1", "W2", "W3", "W4", "B1", "B2")
LAWS = ("L1", "L2")
#: The declared outcome support of L1. A draw outside it stops the run (:func:`draw_law`).
Q_BOUNDS = (-30.0, 30.0)
L1_ATE = 1.25
#: The propensity's overlap scale (plan section 5).
OVERLAP_SCALE = 1.1
#: The slopes the L2 screen tries, in order (plan section 5).
L2_SLOPES = (0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
#: L2's outcome prevalence.
L2_PREVALENCE = 0.4
#: The slope the screen chose. ``None`` until the declaration records it.
L2_SLOPE: float | None = None


def propensity(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``g(W) = P(A = 1 | W)``."""
    index = -0.3 + OVERLAP_SCALE * (
        1.2 * w[:, 0] - 1.0 * w[:, 1] + 0.8 * b[:, 0] + 1.2 * w[:, 2] * b[:, 1] - 0.6 * w[:, 2]
    )
    return np.asarray(expit(index))


def _l1_mean(arm: float, w: np.ndarray, threshold: np.ndarray, b: np.ndarray) -> np.ndarray:
    base = (
        0.5 * w[:, 0] ** 2
        + 0.8 * w[:, 1] * w[:, 2]
        + 0.9 * w[:, 2] * b[:, 1]
        + threshold
        + 0.5 * b[:, 0]
    )
    return np.asarray(base + arm * (1.0 + 0.5 * b[:, 1] + 0.4 * w[:, 0]))


@functools.cache
def _quadrature(nodes: int = 40) -> tuple[np.ndarray, np.ndarray, float]:
    """Gauss-Hermite nodes over ``(W1, W2, W3)``, their masses, and ``P(W4 > 0.3)``."""
    x, weight = np.polynomial.hermite_e.hermegauss(nodes)
    weight = weight / weight.sum()
    grid = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    mass = np.einsum("i,j,k->ijk", weight, weight, weight).ravel()
    return grid, mass, float(stats.norm.sf(0.3))


def _population_mean(function: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]) -> float:
    """``E[function(w, threshold, b)]`` over W, by quadrature with the coins summed exactly."""
    grid, mass, above = _quadrature()
    w = np.column_stack([grid, np.zeros(len(grid))])
    total = 0.0
    for b1 in (0.0, 1.0):
        for b2 in (0.0, 1.0):
            coins = np.tile([b1, b2], (len(grid), 1))
            for level, share in ((1.0, above), (0.0, 1.0 - above)):
                threshold = np.full(len(grid), level)
                total += 0.25 * share * float(np.sum(mass * function(w, threshold, coins)))
    return total


@functools.cache
def l2_intercept(slope: float) -> float:
    """The ``c0`` at which L2's outcome prevalence is :data:`L2_PREVALENCE` for ``slope``."""

    def prevalence(c0: float) -> float:
        def risk(w: np.ndarray, threshold: np.ndarray, b: np.ndarray) -> np.ndarray:
            treated = propensity(w, b)
            return np.asarray(
                treated * expit(c0 + slope * _l1_mean(1.0, w, threshold, b))
                + (1.0 - treated) * expit(c0 + slope * _l1_mean(0.0, w, threshold, b))
            )

        return _population_mean(risk) - L2_PREVALENCE

    return float(optimize.brentq(prevalence, -20.0, 20.0, xtol=1e-12))


def _l2_slope(slope: float | None) -> float:
    chosen = L2_SLOPE if slope is None else slope
    if chosen is None:
        raise RuntimeError("L2's slope is not declared yet: pass slope= from the screen")
    return float(chosen)


def _l2_logit(
    arm: float, w: np.ndarray, threshold: np.ndarray, b: np.ndarray, slope: float
) -> np.ndarray:
    return np.asarray(l2_intercept(slope) + slope * _l1_mean(arm, w, threshold, b))


def outcome_mean(
    law: str, arm: float, w: np.ndarray, b: np.ndarray, *, slope: float | None = None
) -> np.ndarray:
    """``E[Y | A = arm, W]`` under ``law``; ``slope`` is L2's ``c1``."""
    threshold = (w[:, 3] > 0.3).astype(float)
    if law == "L1":
        return _l1_mean(arm, w, threshold, b)
    if law == "L2":
        return np.asarray(expit(_l2_logit(arm, w, threshold, b, _l2_slope(slope))))
    raise ValueError(f"unknown law {law!r}")


def draw_law(law: str, n: int, seed: int, *, slope: float | None = None) -> pd.DataFrame:
    """One sample of ``n`` rows: ``W1..W4, B1, B2, A, Y``; ``slope`` is L2's ``c1``."""
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((n, 4))
    b = rng.integers(0, 2, size=(n, 2)).astype(float)
    a = rng.binomial(1, propensity(w, b)).astype(float)
    mean = np.where(
        a == 1.0,
        outcome_mean(law, 1.0, w, b, slope=slope),
        outcome_mean(law, 0.0, w, b, slope=slope),
    )
    if law == "L1":
        y = mean + (0.6 + 0.4 * np.abs(w[:, 0])) * rng.standard_normal(n)
        if y.min() <= Q_BOUNDS[0] or y.max() >= Q_BOUNDS[1]:
            raise RuntimeError("an L1 draw left the declared q_bounds")
    else:
        y = rng.binomial(1, mean).astype(float)
    frame = pd.DataFrame(np.column_stack([w, b]), columns=list(COVARIATES))
    frame["A"] = a
    frame["Y"] = y
    return frame


def truth(law: str, *, slope: float | None = None) -> float:
    """The exact ATE of ``law``: closed form on L1, a Gauss-Hermite sum on L2."""
    if law == "L1":
        return L1_ATE
    chosen = _l2_slope(slope)
    c0 = l2_intercept(chosen)

    def effect(w: np.ndarray, threshold: np.ndarray, b: np.ndarray) -> np.ndarray:
        return np.asarray(
            expit(c0 + chosen * _l1_mean(1.0, w, threshold, b))
            - expit(c0 + chosen * _l1_mean(0.0, w, threshold, b))
        )

    return _population_mean(effect)


# ---- pipelines ------------------------------------------------------------------------------


def _interactions(final: Any) -> Any:
    return make_pipeline(
        StandardScaler(), PolynomialFeatures(2, interaction_only=True, include_bias=False), final
    )


def _quadratic(final: Any) -> Any:
    return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), final)


@dataclass(frozen=True)
class Pipeline:
    """One analysis pipeline of plan section 5.

    Parameters
    ----------
    name : str
        ``"P-ok"``, ``"P-mis"``, ``"P-ins"``, ``"P-mem"`` or ``"P-slow"``.
    learners : callable
        ``(binary_outcome, n, seed) -> (outcome_learner, treatment_learner)``.
    cross_fit : bool
        Whether the fit is cross-fitted (five folds) or in sample.
    """

    name: str
    learners: Callable[[bool, int, int], tuple[Any, Any]]
    cross_fit: bool


def _p_ok(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    from cleverly import SuperLearner

    if binary:
        library = [
            ("glm2", _quadratic(LogisticRegression(C=100.0, max_iter=5000))),
            ("et", ExtraTreesClassifier(n_estimators=40, min_samples_leaf=10, random_state=seed)),
        ]
    else:
        library = [
            ("glm2", _quadratic(LinearRegression())),
            ("et", ExtraTreesRegressor(n_estimators=40, min_samples_leaf=10, random_state=seed)),
        ]
    outcome = SuperLearner(library=library, n_folds=3, random_state=seed)
    return outcome, _interactions(LogisticRegression(C=100.0, max_iter=5000))


def _l1_basis(x: np.ndarray) -> np.ndarray:
    """L1's outcome basis from the learner's columns ``(A, W1, W2, W3, W4, B1, B2)``."""
    x = np.asarray(x, dtype=float)
    a, w1, w2, w3, w4, b1, b2 = (x[:, j] for j in range(7))
    return np.column_stack(
        [w1**2, w2 * w3, w3 * b2, (w4 > 0.3).astype(float), b1, a, a * b2, a * w1]
    )


def _p_par(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    from sklearn.preprocessing import FunctionTransformer

    final = LogisticRegression(C=100.0, max_iter=5000) if binary else LinearRegression()
    outcome = make_pipeline(FunctionTransformer(_l1_basis), final)
    return outcome, _interactions(LogisticRegression(C=100.0, max_iter=5000))


def _p_mis(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    outcome = LogisticRegression(max_iter=2000) if binary else LinearRegression()
    return outcome, LogisticRegression(max_iter=2000)


def _p_ins(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    if binary:
        from sklearn.ensemble import RandomForestClassifier

        outcome: Any = RandomForestClassifier(n_estimators=100, random_state=seed)
    else:
        outcome = RandomForestRegressor(n_estimators=100, random_state=seed)
    return outcome, LogisticRegression(max_iter=2000)


def _p_mem(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    outcome = make_pipeline(
        StandardScaler(), KNeighborsClassifier(1) if binary else KNeighborsRegressor(1)
    )
    return outcome, LogisticRegression(max_iter=2000)


#: P-slow's outcome ``k = round(n^SLOW_EXPONENT)``, with no floor so that ``k`` grows with ``n``:
#: consistent but slow. Tuned before the declaration (plan section 5); the starting point.
SLOW_EXPONENT = 0.3
#: P-slow's propensity ``k = round(n^PROPENSITY_EXPONENT)``, smooth enough for a usable SE.
PROPENSITY_EXPONENT = 0.5


def slow_k(n: int) -> int:
    """P-slow's outcome neighbour count at ``n`` training rows."""
    return max(1, round(n**SLOW_EXPONENT))


def propensity_k(n: int) -> int:
    """P-slow's propensity neighbour count at ``n`` training rows."""
    return max(1, round(n**PROPENSITY_EXPONENT))


def _p_slow(binary: bool, n: int, seed: int) -> tuple[Any, Any]:
    k = slow_k(n)
    outcome = make_pipeline(
        StandardScaler(), KNeighborsClassifier(k) if binary else KNeighborsRegressor(k)
    )
    return outcome, make_pipeline(StandardScaler(), KNeighborsClassifier(propensity_k(n)))


PIPELINES: Mapping[str, Pipeline] = {
    "P-ok": Pipeline("P-ok", _p_ok, cross_fit=True),
    "P-par": Pipeline("P-par", _p_par, cross_fit=True),
    "P-mis": Pipeline("P-mis", _p_mis, cross_fit=True),
    "P-ins": Pipeline("P-ins", _p_ins, cross_fit=False),
    "P-mem": Pipeline("P-mem", _p_mem, cross_fit=True),
    "P-slow": Pipeline("P-slow", _p_slow, cross_fit=True),
}

N_FOLDS = 5


def fit(
    law: str,
    pipeline: str,
    frame: pd.DataFrame,
    seed: int,
    *,
    wrap: Callable[[Any, Any], tuple[Any, Any]] | None = None,
) -> Any:
    """Fit ``pipeline`` to ``frame`` with every seed fixed at ``seed``.

    ``wrap`` maps the pipeline's (outcome, treatment) learners to the pair actually fitted; the
    study code's own ``Delta(1/2)`` uses it to train both on a share of their rows.
    """
    import warnings

    from cleverly import ATE, CausalStudy, PointTreatment

    spec = PIPELINES[pipeline]
    binary = law == "L2"
    outcome, treatment = spec.learners(binary, len(frame), seed)
    if wrap is not None:
        outcome, treatment = wrap(outcome, treatment)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=COVARIATES)
    options: dict[str, Any] = {"cross_fit": spec.cross_fit, "random_state": seed}
    if spec.cross_fit:
        options["n_folds"] = N_FOLDS
    if not binary:
        options["q_bounds"] = Q_BOUNDS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(outcome_learner=outcome, treatment_learner=treatment, **options)
        )


def direct_row(
    law: str,
    pipeline: str,
    n: int,
    seed: int,
    *,
    slope: float | None = None,
    frame: pd.DataFrame | None = None,
) -> dict[str, float]:
    """One direct-simulation draw: the fit's estimate and reported SE on a fresh sample.

    ``frame`` is the sample ``draw_law(law, n, seed, slope=slope)`` returns, when the caller
    drew it already.
    """
    sample = draw_law(law, n, seed, slope=slope) if frame is None else frame
    result = fit(law, pipeline, sample, seed)
    estimate = result["ate"]
    return {"psi": float(estimate.psi), "se": float(estimate.std_error)}


def status(psi: np.ndarray, se: np.ndarray, reference: float) -> dict[str, float]:
    """Bias in SDs, SE ratio and coverage of a pipeline's direct simulation."""
    sd = float(np.std(psi, ddof=1))
    covered = np.abs(psi - reference) <= 1.959963984540054 * se
    return {
        "bias_sd": float((np.mean(psi) - reference) / sd),
        "se_ratio": float(np.mean(se) / sd),
        "coverage": float(np.mean(covered)),
        "sd": sd,
        "draws": float(len(psi)),
    }


__all__ = [
    "COVARIATES",
    "L2_SLOPES",
    "LAWS",
    "PIPELINES",
    "Q_BOUNDS",
    "direct_row",
    "draw_law",
    "fit",
    "l2_intercept",
    "outcome_mean",
    "propensity",
    "slow_k",
    "status",
    "truth",
]
