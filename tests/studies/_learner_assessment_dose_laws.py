"""The laws and pipelines of the X130 Part B study (``learner-assessment-dose``).

Plan-B section 5 (X130 rev B3, plans repository). The subject is the learner-assessment tools on
a continuous dose, not the learners.

**Law D1** (scalar dose). ``W = (W1, ..., W4, B1)``: four independent standard normals and a fair
coin. ``mu(W) = 0.6 W1 - 0.5 W2 + 0.4 B1 + 0.5 W3 B1``, ``A = mu(W) + e_A`` with
``e_A ~ N(0, 1)``, and

``Y = A (1 + 0.4 W1) - 0.15 A^2 + 0.5 W1^2 + 0.8 W2 W3 + B1 + e_Y``,
``e_Y ~ (0.6 + 0.4 |W1|) N(0, 1)``.

The target is ``Shift(0.5, cap=None)``. ``E[A] = 0.2``, ``Var(A) = 1 + Var(mu) = 1.775`` and
``E[A W1] = 0.6``, so ``psi = 0.94 - 0.15 x 2.265 + 1.0 = 1.60025``. The true log ratio of the
shift is ``0.5 (A - mu(W)) - 0.125``, linear in ``A`` and in ``mu``'s terms, so a logistic
classifier on ``[a, W, W3 B1]`` represents it exactly, and ``E[r^2] = exp(0.25)``.

**Law D1-M** (missing outcome). D1 with ``logit P(Delta = 1 | A, W) = 1.5 + 0.5 W1 - 0.4 A``
(about 80% observed), missing at random; the same ``psi``.

**Law D1-C** (clusters). 200 clusters of 5 rows. D1 plus a cluster covariate ``W5 ~ N(0, 1)``
entering ``mu`` as ``+0.4 W5`` and ``Y`` as ``+0.5 W5``, a cluster dose effect
``u ~ N(0, 0.5^2)`` added to ``A`` (not in ``W``), and a cluster outcome effect
``v ~ N(0, 0.7^2)``. Given ``W``, ``A ~ N(mu(W), 1.25)``; ``Var(A) = 2.185``, so
``psi_C = 0.94 - 0.15 x 2.675 + 1.0 = 1.53875``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

COVARIATES = ("W1", "W2", "W3", "W4", "B1")
#: The covariates a reduced fit declares for its treatment mechanism (``W2`` dropped).
REDUCED = ("W1", "W3", "W4", "B1")
LAWS = ("D1", "D1-M", "D1-C")
#: The shift of the target policy.
DELTA = 0.5
#: The declared outcome support. A draw outside it stops the run (:func:`draw_law`).
Q_BOUNDS = (-40.0, 40.0)
#: Clusters and rows per cluster of D1-C.
CLUSTERS = 200
CLUSTER_SIZE = 5
#: The conditional variance of the dose given ``W``: 1 on D1 and D1-M, 1.25 on D1-C.
DOSE_VARIANCE: Mapping[str, float] = {"D1": 1.0, "D1-M": 1.0, "D1-C": 1.25}
N_FOLDS = 5


def _mu(w: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(0.6 * w[:, 0] - 0.5 * w[:, 1] + 0.4 * b + 0.5 * w[:, 2] * b)


def truth(law: str) -> float:
    """``psi`` of ``law`` in closed form (module docstring)."""
    variance = 1.775 + (0.16 + 0.25 if law == "D1-C" else 0.0)
    second = variance + (0.2 + DELTA) ** 2
    return float((0.2 + DELTA) + 0.4 * 0.6 - 0.15 * second + 0.5 + 0.5)


def draw_law(law: str, n: int, seed: int) -> pd.DataFrame:
    """One sample of ``n`` rows: ``W1..W4, B1, A, Y``, with ``W5`` and ``c`` on D1-C and ``d``
    (the outcome indicator) on D1-M."""
    if law not in LAWS:
        raise ValueError(f"unknown law {law!r}")
    rng = np.random.default_rng(seed)
    if law == "D1-C":
        if n % CLUSTER_SIZE:
            raise ValueError(f"D1-C needs a multiple of {CLUSTER_SIZE} rows")
        cluster = np.repeat(np.arange(n // CLUSTER_SIZE), CLUSTER_SIZE)
        groups = n // CLUSTER_SIZE
        w5 = rng.standard_normal(groups)[cluster]
        u = rng.normal(0.0, 0.5, groups)[cluster]
        v = rng.normal(0.0, 0.7, groups)[cluster]
    else:
        cluster, w5, u, v = None, np.zeros(n), np.zeros(n), np.zeros(n)
    w = rng.standard_normal((n, 4))
    b = rng.integers(0, 2, n).astype(float)
    mu = _mu(w, b) + 0.4 * w5
    a = mu + u + rng.standard_normal(n)
    y = (
        a * (1.0 + 0.4 * w[:, 0])
        - 0.15 * a**2
        + 0.5 * w[:, 0] ** 2
        + 0.8 * w[:, 1] * w[:, 2]
        + b
        + 0.5 * w5
        + v
        + (0.6 + 0.4 * np.abs(w[:, 0])) * rng.standard_normal(n)
    )
    if y.min() <= Q_BOUNDS[0] or y.max() >= Q_BOUNDS[1]:
        raise RuntimeError(f"a {law} draw left the declared q_bounds")
    frame = pd.DataFrame(w, columns=list(COVARIATES[:4]))
    frame["B1"] = b
    frame["A"] = a
    frame["Y"] = y
    if law == "D1-C":
        frame["W5"] = w5
        frame["c"] = cluster
    if law == "D1-M":
        observed = rng.random(n) < expit(1.5 + 0.5 * w[:, 0] - 0.4 * a)
        frame["d"] = observed.astype(int)
        frame.loc[~observed, "Y"] = np.nan
    return frame


def covariates_of(law: str) -> tuple[str, ...]:
    """The adjustment covariates of ``law``'s fit."""
    return COVARIATES + (("W5",) if law == "D1-C" else ())


def dose_mean(frame: pd.DataFrame) -> np.ndarray:
    """``E[A | W]`` of a sample (the cluster dose effect is not in ``W``)."""
    w = frame.loc[:, list(COVARIATES[:4])].to_numpy(dtype=float)
    b = frame["B1"].to_numpy(dtype=float)
    w5 = frame["W5"].to_numpy(dtype=float) if "W5" in frame else 0.0
    return np.asarray(_mu(w, b) + 0.4 * w5)


def oracle_pit(law: str, frame: pd.DataFrame) -> np.ndarray:
    """The true conditional CDF of the dose at each row, ``Phi((A - mu) / sd)``."""
    sd = math.sqrt(DOSE_VARIANCE[law])
    return np.asarray(stats.norm.cdf((frame["A"].to_numpy() - dose_mean(frame)) / sd))


def oracle_ratio(law: str, frame: pd.DataFrame) -> np.ndarray:
    """The true ratio of the shift at each row, ``exp(delta (A - mu) / v - delta^2 / (2 v))``."""
    v = DOSE_VARIANCE[law]
    residual = frame["A"].to_numpy() - dose_mean(frame)
    return np.asarray(np.exp(DELTA * residual / v - DELTA**2 / (2.0 * v)))


# ---- pipelines ------------------------------------------------------------------------------


class Product(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Append the product of two columns of the classifier's design ``[a, W]``.

    Parameters
    ----------
    left, right : int
        The two column positions.
    """

    def __init__(self, left: int = 3, right: int = 5) -> None:
        self.left = left
        self.right = right

    def fit(self, X: Any, y: Any = None) -> Product:
        return self

    def transform(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        return np.column_stack([x, x[:, self.left] * x[:, self.right]])


def _quadratic(final: Any) -> Any:
    return make_pipeline(StandardScaler(), PolynomialFeatures(2, include_bias=False), final)


class PairwiseCovariates(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Append the pairwise products of the first ``covariates`` columns of a hazard design.

    The pooled hazard design is ``[W, bin index, bin indicators]``; the products are the
    pairwise ``W`` terms, and the bin columns stay linear.

    Parameters
    ----------
    covariates : int
        The covariate columns that lead the design.
    """

    def __init__(self, covariates: int = 5) -> None:
        self.covariates = covariates

    def fit(self, X: Any, y: Any = None) -> PairwiseCovariates:
        return self

    def transform(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        p = self.covariates
        pairs = [x[:, i] * x[:, j] for i in range(p) for j in range(i + 1, p)]
        return np.column_stack([x, *pairs]) if pairs else x


def hazard_learner(covariates: int) -> Any:
    """Q-ok's density learner: a logistic hazard on ``[W, bins]`` with pairwise ``W`` terms."""
    return make_pipeline(
        PairwiseCovariates(covariates),
        StandardScaler(),
        LogisticRegression(C=100.0, max_iter=5000),
    )


def super_learner(seed: int) -> Any:
    """Q-ok's outcome: a degree-2 polynomial GLM and extremely randomized trees."""
    from cleverly import SuperLearner

    library = [
        ("glm2", _quadratic(LinearRegression())),
        ("et", ExtraTreesRegressor(n_estimators=40, min_samples_leaf=10, random_state=seed)),
    ]
    return SuperLearner(library=library, n_folds=3, random_state=seed)


def ratio_classifier(*, reduced: bool, interaction: bool = True) -> Any:
    """The classifier route's logistic on ``[a, W, W3 B1]`` (``C = 1e4``).

    The design is ``[a, W_g]``: ``W3`` and ``B1`` sit at 3 and 5 on the full ``W``, and at 2 and
    4 once ``W2`` is dropped.
    """
    final = LogisticRegression(C=1e4, max_iter=5000)
    if not interaction:
        return make_pipeline(StandardScaler(), final)
    left, right = (2, 4) if reduced else (3, 5)
    return make_pipeline(Product(left, right), StandardScaler(), final)


#: Q-slow's outcome ``k = round(n^SLOW_EXPONENT)`` (Part A's P-slow entry (i)).
SLOW_EXPONENT = 0.3


@dataclass(frozen=True)
class Pipeline:
    """One analysis pipeline of plan-B section 5.2.

    Parameters
    ----------
    name : str
        The pipeline's name.
    law : str
        The law it is fitted on.
    outcome : callable
        ``(n, seed) -> outcome_learner``.
    treatment : callable
        ``(covariates) -> treatment_learner``, given the treatment mechanism's covariate count.
    ratio : str
        ``"density"`` or ``"classifier"``.
    cross_fit : bool
        Five folds, or in sample.
    reduced : bool
        Whether the fit declares ``treatment_covariates`` without ``W2``.
    """

    name: str
    law: str
    outcome: Callable[[int, int], Any]
    treatment: Callable[[int], Any]
    ratio: str = "density"
    cross_fit: bool = True
    reduced: bool = False


def _forest(n: int, seed: int) -> Any:
    return RandomForestRegressor(n_estimators=50, random_state=seed)


def _polynomial(n: int, seed: int) -> Any:
    return _quadratic(LinearRegression())


def _slow(n: int, seed: int) -> Any:
    return make_pipeline(StandardScaler(), KNeighborsRegressor(max(1, round(n**SLOW_EXPONENT))))


def _ok(n: int, seed: int) -> Any:
    return super_learner(seed)


PIPELINES: Mapping[str, Pipeline] = {
    "Q-ok": Pipeline("Q-ok", "D1", _ok, hazard_learner),
    "Q-drop": Pipeline("Q-drop", "D1", _ok, hazard_learner, reduced=True),
    "Q-ratio-ok": Pipeline(
        "Q-ratio-ok", "D1", _ok, lambda p: ratio_classifier(reduced=False), ratio="classifier"
    ),
    "Q-ratio-mis": Pipeline(
        "Q-ratio-mis",
        "D1",
        _ok,
        lambda p: ratio_classifier(reduced=True),
        ratio="classifier",
        reduced=True,
    ),
    "Q-ratio-int": Pipeline(
        "Q-ratio-int",
        "D1",
        _ok,
        lambda p: ratio_classifier(reduced=False, interaction=False),
        ratio="classifier",
    ),
    "Q-ins": Pipeline("Q-ins", "D1", _forest, hazard_learner, cross_fit=False),
    "Q-slow": Pipeline("Q-slow", "D1", _slow, hazard_learner),
    "Q-ok-M": Pipeline("Q-ok-M", "D1-M", _polynomial, hazard_learner, cross_fit=False),
    "Q-ins-M": Pipeline("Q-ins-M", "D1-M", _forest, hazard_learner, cross_fit=False),
    "Q-ok-C": Pipeline("Q-ok-C", "D1-C", _ok, hazard_learner),
    "Q-ins-C": Pipeline("Q-ins-C", "D1-C", _forest, hazard_learner, cross_fit=False),
}


def data_of(pipeline: str, frame: pd.DataFrame) -> Any:
    """The ``CausalData`` of ``pipeline`` on ``frame``."""
    from cleverly.data import CausalData

    spec = PIPELINES[pipeline]
    declared: dict[str, Any] = {}
    if spec.reduced:
        declared["treatment_covariates"] = list(REDUCED)
    if spec.law == "D1-M":
        declared["delta"] = "d"
    if spec.law == "D1-C":
        declared["id"] = "c"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalData.from_frame(
            frame,
            outcome="Y",
            treatment="A",
            covariates=list(covariates_of(spec.law)),
            treatment_kind="continuous",
            **declared,
        )


def treatment_covariates(pipeline: str) -> tuple[str, ...]:
    """The covariates ``pipeline``'s treatment mechanism reads."""
    spec = PIPELINES[pipeline]
    return REDUCED if spec.reduced else covariates_of(spec.law)


def fit(pipeline: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``pipeline``'s ``Shift(0.5, cap=None)`` TMLE to ``frame`` with every seed at ``seed``."""
    from cleverly.estimators import TMLE
    from cleverly.interventions import Shift

    spec = PIPELINES[pipeline]
    options: dict[str, Any] = {
        "outcome_learner": spec.outcome(len(frame), seed),
        "treatment_learner": spec.treatment(len(treatment_covariates(pipeline))),
        "policies": [Shift(DELTA, cap=None)],
        "ratio": spec.ratio,
        "cross_fit": spec.cross_fit,
        "random_state": seed,
        "q_bounds": Q_BOUNDS,
    }
    if spec.cross_fit:
        options["n_folds"] = N_FOLDS
    if spec.law == "D1-M":
        options["missingness_learner"] = LogisticRegression(max_iter=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return TMLE(**options).fit(data_of(pipeline, frame)).single()


def estimand(result: Any) -> str:
    """The name of the fit's one estimate."""
    (name,) = tuple(result.estimates)
    return str(name)


def status(psi: Sequence[float], se: Sequence[float], reference: float) -> dict[str, float]:
    """Bias in SDs, SE ratio and coverage of a pipeline's direct simulation."""
    values, errors = np.asarray(psi, dtype=float), np.asarray(se, dtype=float)
    sd = float(np.std(values, ddof=1))
    covered = np.abs(values - reference) <= 1.959963984540054 * errors
    return {
        "bias_sd": float((np.mean(values) - reference) / sd),
        "se_ratio": float(np.mean(errors) / sd),
        "coverage": float(np.mean(covered)),
        "sd": sd,
        "draws": float(values.size),
    }


__all__ = [
    "COVARIATES",
    "LAWS",
    "PIPELINES",
    "Q_BOUNDS",
    "REDUCED",
    "data_of",
    "draw_law",
    "estimand",
    "fit",
    "oracle_pit",
    "oracle_ratio",
    "status",
    "truth",
]
