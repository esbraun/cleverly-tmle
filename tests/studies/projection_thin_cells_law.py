r"""The laws, fits and exact truths of ``projection-thin-cells`` (X319).

``W ~ N(0, 1)`` and ``X ~ U(-1, 1)``. Treatment is Bernoulli(:data:`TREATED`) whatever the
covariates, and a fit declares that mechanism unless its cell estimates it. The thin features ``V``,
``V2`` and ``R`` are set at random, never from the outcome's noise.

* *Point*: ``Y = 0.5 W + A (0.8 + 0.6 V + 1.2 W + 0.3 X) + 0.5 V + e``, with ``0.6 A V2`` added in
  the cells of six terms, which also declare three indicators of a balanced factor with no effect. The
  binary law is ``logit P(Y = 1) = 0.4 W + A (0.3 + 0.3 V + 0.6 W) - 0.2``.
* *Longitudinal*: ``L2 = 0.5 W + 0.4 A1 + N(0, 1)`` and
  ``Y = 0.5 W + 0.5 L2 + A1 (0.7 + 0.5 V + 0.8 W) + A2 (0.6 + 0.5 R + 0.8 L2) + e``. ``V`` is baseline
  and ``R`` is measured before ``A2``. The censored cell loses about 15% of its rows after ``A1``,
  with ``logit P(retained) = 1.85 + 0.5 W``.
* *Survival*: a held treatment, four visits, and for each cause the hazard
  ``expit(-1.6 + 0.1 t + 0.5 W - 0.4 A + 0.5 A W)`` among the units still at risk at its turn.

A clustered law adds a cluster term of SD :data:`SHARED` to a continuous outcome. Every contrast also
varies with ``W`` or ``L2``, which is no feature of the projection, so the projection's own piece of the
influence curve does not vanish at the truth.

The truths are exact. ``W``, ``X`` and the thin features are independent, so a linear truth is read off
the law. The binary truths integrate over ``W``, and the survival truths solve the working model's
equations on the integrated risks.
"""

from __future__ import annotations

import functools
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.bases import Linear, Modifiers
from cleverly.effect_modification import EffectModification
from cleverly.estimators import TMLE
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, SDR, BlipProjection, LongitudinalData
from cleverly.msm import MSM

TREATED: Final[float] = 0.4
SHARED: Final[float] = 0.5
LOG_WEIGHT_SD: Final[float] = 0.5
N_FOLDS: Final[int] = 5
VISITS: Final[int] = 4
#: The value at which the difference projection's curve is read.
CURVE_POINT: Final[Mapping[str, float]] = {"V": 1.0, "X": 0.3}
#: Six modifiers: the thin feature, a second one, X and a balanced factor.
SIX: Final[tuple[str, ...]] = ("V", "V2", "X", "F1", "F2", "F3")
REGIMENS: Final[Mapping[str, list[int]]] = {"n": [0, 0], "a": [1, 0], "b": [1, 1]}
DURATION: Final[Mapping[str, float]] = {"n": 0.0, "a": 1.0, "b": 2.0}
#: Bounds far outside every outcome, which a cross-fitted fit asks for.
POINT_BOUNDS: Final[tuple[float, float]] = (-16.0, 18.0)
LONG_BOUNDS: Final[tuple[float, float]] = (-20.0, 24.0)

TENS: Final[tuple[int, ...]] = (10,) * 200
FAMILIES: Final[tuple[str, ...]] = (
    "difference", "six", "ratio", "msm", "logit_msm", "ltmle", "sdr", "hazard", "blip",
)  # fmt: skip


@dataclass(frozen=True)
class Law:
    """What one fit set draws and fits.

    Parameters
    ----------
    family : str
        One of :data:`FAMILIES`.
    thin : int, tuple of int or None
        The rows where a thin feature is 1: a count scattered over all rows, the counts of whole
        clusters chosen at random, or ``None`` for a Bernoulli(0.5) feature.
    clusters : tuple of int or None
        The rows of each cluster, ``None`` for independent rows.
    n : int
        The rows when there are no clusters.
    binary, weighted, censored : bool
        Whether the outcome is binary, the rows carry lognormal weights and some rows are censored.
    causes : int
        The causes of a survival law.
    cross_fit : bool
        Whether the outcome regression is out of fold.
    estimated : bool
        Whether the propensity is estimated by a ``GLM`` instead of declared.
    by_arm : bool
        Whether the point fit has one outcome regression for each arm.
    """

    family: str
    thin: int | tuple[int, ...] | None = None
    clusters: tuple[int, ...] | None = None
    n: int = 2_000
    binary: bool = False
    weighted: bool = False
    censored: bool = False
    causes: int = 1
    cross_fit: bool = True
    estimated: bool = False
    by_arm: bool = False

    @property
    def rows(self) -> int:
        """The rows of one sample."""
        return self.n if self.clusters is None else sum(self.clusters)

    @property
    def share(self) -> float:
        """The mean of a thin feature."""
        if self.thin is None:
            return 0.5
        return float(np.sum(self.thin)) / self.rows


# ---- the draws -----------------------------------------------------------------------------------


def feature(law: Law, rng: np.random.Generator) -> np.ndarray:
    """One feature that is 1 on the law's thin rows, or on half of the rows of a dense law."""
    n = law.rows
    if law.thin is None:
        return rng.integers(0, 2, n).astype(float)
    out = np.zeros(n)
    if isinstance(law.thin, tuple):
        assert law.clusters is not None
        starts = np.concatenate([[0], np.cumsum(law.clusters)])
        chosen = rng.permutation(len(law.clusters))[: len(law.thin)]
        for cluster, count in zip(chosen, law.thin, strict=True):
            size = law.clusters[cluster]
            out[starts[cluster] + rng.permutation(size)[:count]] = 1.0
    else:
        out[rng.permutation(n)[: law.thin]] = 1.0
    return out


def _codes(law: Law) -> np.ndarray | None:
    if law.clusters is None:
        return None
    return np.repeat(np.arange(len(law.clusters)), law.clusters)


def _noise(law: Law, rng: np.random.Generator, code: np.ndarray | None) -> np.ndarray:
    own = rng.normal(size=law.rows)
    if code is None:
        return own
    assert law.clusters is not None
    return np.asarray(own + SHARED * rng.normal(size=len(law.clusters))[code])


def draw(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """One sample of the law."""
    if law.family == "hazard":
        return _survival(law, rng)
    if law.family in ("ltmle", "sdr", "blip"):
        return _longitudinal(law, rng)
    return _point(law, rng)


def _point(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    n, code = law.rows, _codes(law)
    w, x, v = rng.normal(size=n), rng.uniform(-1.0, 1.0, n), feature(law, rng)
    a = (rng.random(n) < TREATED).astype(int)
    if law.binary:
        y = (rng.random(n) < expit(_binary_logit(w, a, v))).astype(float)
    else:
        y = 0.5 * w + a * (0.8 + 0.6 * v + 1.2 * w + 0.3 * x) + 0.5 * v + _noise(law, rng, code)
    frame = pd.DataFrame({"Y": y, "A": a, "W": w, "X": x, "V": v})
    if law.family == "six":
        frame["V2"] = feature(law, rng)
        frame["Y"] += 0.6 * a * frame["V2"]
        level = rng.integers(0, 4, n)
        for j in (1, 2, 3):
            frame[f"F{j}"] = (level == j).astype(float)
    if law.weighted:
        frame["weight"] = rng.lognormal(0.0, LOG_WEIGHT_SD, n)
    frame["p0"], frame["p1"] = 1.0 - TREATED, TREATED
    if code is not None:
        frame["id"] = code
    return frame


def _binary_logit(w: Any, a: Any, v: Any) -> Any:
    return 0.4 * w + a * (0.3 + 0.3 * v + 0.6 * w) - 0.2


def _longitudinal(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    n, code = law.rows, _codes(law)
    w, v, r = rng.normal(size=n), feature(law, rng), feature(law, rng)
    a1, a2 = (rng.random((2, n)) < TREATED).astype(float)
    l2 = 0.5 * w + 0.4 * a1 + rng.normal(size=n)
    y = 0.5 * w + 0.5 * l2 + a1 * (0.7 + 0.5 * v + 0.8 * w) + a2 * (0.6 + 0.5 * r + 0.8 * l2)
    y = y + _noise(law, rng, code)
    frame = pd.DataFrame({"W": w, "V": v, "A1": a1, "R": r, "L2": l2, "A2": a2, "Y": y})
    if law.censored:
        kept = rng.random(n) < expit(1.85 + 0.5 * w)
        frame.insert(3, "C1", kept.astype(float))
        frame["C2"] = np.where(kept, 1.0, 0.0)
        frame.loc[~kept, ["R", "L2", "A2", "Y"]] = np.nan
    if code is not None:
        frame["id"] = code
    return frame


def _hazard(visit: int, w: Any, a: Any) -> Any:
    return expit(-1.6 + 0.1 * visit + 0.5 * w - 0.4 * a + 0.5 * a * w)


def _survival(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    n = law.rows
    w, v = rng.normal(size=n), feature(law, rng)
    a = (rng.random(n) < TREATED).astype(float)
    time, event, open_ = np.full(n, float(VISITS)), np.zeros(n, int), np.ones(n, bool)
    for visit in range(1, VISITS + 1):
        for cause in range(1, law.causes + 1):
            now = open_ & (rng.random(n) < _hazard(visit, w, a))
            time[now], event[now] = visit, cause
            open_ &= ~now
    return pd.DataFrame(
        {"W": w, "V": v, "A": a, "time": time, "event": event, "p0": 1.0 - TREATED, "p1": TREATED}
    )


# ---- the learners --------------------------------------------------------------------------------


class _Terms(BaseEstimator):
    """The columns of a design and the declared products of two of them, by its width."""

    def __init__(self, products: Any = None, drop: tuple[int, ...] = ()) -> None:
        self.products = products
        self.drop = drop

    def _design(self, X: Any) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        width = values.shape[1]
        kept = values[:, [j for j in range(width) if j not in self.drop]]
        pairs = (self.products or {}).get(width, ())
        return np.column_stack([kept, *(values[:, a] * values[:, b] for a, b in pairs)])


class TermsRegressor(RegressorMixin, _Terms):
    """Least squares on the declared terms."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TermsRegressor:
        self.model_ = LinearRegression().fit(self._design(X), y, sample_weight)
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._design(X)))


class TermsClassifier(ClassifierMixin, _Terms):
    """An unpenalized logistic regression on the declared terms."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TermsClassifier:
        model = LogisticRegression(C=np.inf, max_iter=500, tol=1e-8)
        self.model_ = model.fit(self._design(X), y, sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._design(X)))

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict(self._design(X)))


def _by_treatment(width: int) -> dict[int, tuple[tuple[int, int], ...]]:
    """The products of the first column, the treatment, with every other column."""
    return {width: tuple((0, j) for j in range(1, width))}


# ---- the fits ------------------------------------------------------------------------------------


def modifiers(law: Law) -> tuple[str, ...]:
    """The features of a point projection."""
    if law.family == "six":
        return SIX
    return ("V", "X") if law.family == "difference" and not law.binary else ("V",)


def fit(law: Law, frame: pd.DataFrame) -> Any:
    """The declared fit of one sample, with its warnings raised to the caller."""
    if law.family == "hazard":
        return _fit_hazard(law, frame)
    if law.family in ("ltmle", "sdr", "blip"):
        return _fit_longitudinal(law, frame)
    return _fit_point(law, frame)


def _fit_point(law: Law, frame: pd.DataFrame, n_folds: int = N_FOLDS) -> Any:
    covariates = ["W", "V"] if law.binary else ["W", "X", "V"]
    if law.family == "six":
        covariates += ["V2", "F1", "F2", "F3"]
    products = {} if law.by_arm else _by_treatment(len(covariates) + 1)
    learner = TermsClassifier(products) if law.binary else TermsRegressor(products)
    settings: dict[str, Any] = {}
    if law.family == "msm":
        settings["msm"] = MSM.linear(modifiers=["V"])
    elif law.family == "logit_msm":
        settings["msm"] = MSM.linear(modifiers=["V"], link="logit")
    else:
        names = list(modifiers(law))
        scale = "log_ratio" if law.family == "ratio" else "difference"
        settings["effect_modification"] = EffectModification(Linear(names), Modifiers(names), scale)
    if law.by_arm:
        settings["outcome_by_arm"] = True
    roles: dict[str, Any] = {}
    if not law.estimated:
        roles["treatment_probabilities"] = {0: "p0", 1: "p1"}
    if law.weighted:
        roles |= {"weights": "weight", "mechanism_law": "target"}
    if "id" in frame:
        roles["id"] = "id"
    model = TMLE(
        outcome_learner=learner,
        treatment_learner=GLM(),
        cross_fit=law.cross_fit,
        n_folds=n_folds,
        random_state=1,
        simultaneous=False,
        q_bounds=None if law.binary or not law.cross_fit else POINT_BOUNDS,
        **settings,
    )
    fitted = model.fit(frame, outcome="Y", treatment="A", covariates=covariates, **roles)
    return fitted.single()


def duration_model() -> MSM:
    """The working model on duration, V and their product over the three regimens."""

    def design(label: Any, horizon: Any, history: Any) -> np.ndarray:
        v = np.asarray(history["V"], dtype=float)
        d = DURATION[label]
        return np.column_stack([np.ones(v.size), np.full(v.size, d), v, d * v])

    return MSM(
        design=design,
        terms=("1", "duration", "V", "duration:V"),
        weights=lambda label, horizon, history: np.ones(len(history)),
        design_kind="known",
        weights_kind="known",
    )


def _fit_longitudinal(law: Law, frame: pd.DataFrame) -> Any:
    # Node 2 regresses on (W, V, R, L2, A1) among the followers at node 2.
    settings: dict[str, Any] = {
        "outcome_learner": TermsRegressor({5: ((0, 4), (1, 4))}),
        "pseudo_learner": TermsRegressor(),
        "treatment_learner": GLM(),
        "n_folds": N_FOLDS,
        "random_state": 1,
        "simultaneous": False,
        "q_bounds": LONG_BOUNDS,
    }
    roles: dict[str, Any] = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W", "V"],
        "time_varying": [[], ["R", "L2"]],
        "treatment_probabilities": np.where(frame[["A1", "A2"]].isna(), np.nan, TREATED),
    }
    if law.censored:
        settings["censoring_learner"] = GLM()
        roles["censoring"] = ["C1", "C2"]
    if "id" in frame:
        roles["id"] = "id"
    if law.family == "blip":
        model: Any = BlipProjection([1, 2], features={1: ["V"], 2: ["R"]}, **settings)
    else:
        kind = SDR if law.family == "sdr" else LTMLE
        model = kind(dict(REGIMENS), msm=duration_model(), **settings)
    return model.fit(frame, **roles)


def survival_model() -> MSM:
    """The logit working model in 1, a, t, V and a V over arms and visits."""

    def design(label: Any, horizon: Any, history: Any) -> np.ndarray:
        v = np.asarray(history["V"], dtype=float)
        a, one = float(label == "a1"), np.ones(v.size)
        return np.column_stack([one, a * one, float(horizon) * one, v, a * v])

    return MSM(design=design, terms=("1", "a", "t", "V", "a:V"), link="logit", design_kind="known")


def _fit_hazard(law: Law, frame: pd.DataFrame) -> Any:
    data = LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=["W", "V"],
        grid=tuple(float(visit) for visit in range(1, VISITS + 1)),
        causes={1: "one", 2: "two"} if law.causes == 2 else None,
        treatment_probabilities={0.0: "p0", 1.0: "p1"},
    )
    # Each visit regresses on (W, V, A); the law has no V term.
    learner = TermsClassifier({3: ((0, 2),)}, drop=(1,))
    return LTMLE(
        {"a1": 1, "a0": 0},
        n_folds=1,
        simultaneous=False,
        survival_model="hazard",
        targeting="one_step",
        msm=survival_model(),
        random_state=0,
        outcome_learner=learner,
        treatment_learner=GLM(),
        censoring_learner=GLM(),
    ).fit(data)


# ---- the exact truths ----------------------------------------------------------------------------


@functools.cache
def _normal(nodes: int = 80) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Hermite nodes and weights for a standard normal."""
    points, mass = np.polynomial.hermite_e.hermegauss(nodes)
    return points, mass / mass.sum()


def arm_mean(a: int, v: int) -> float:
    """``E[Y(a) | V = v]`` under the binary law."""
    w, mass = _normal()
    return float(mass @ expit(_binary_logit(w, a, v)))


def risks(causes: int) -> dict[tuple[int, int, int], float]:
    """The cumulative risk of each ``(cause, arm, visit)``."""
    w, mass = _normal()
    out = {}
    for a in (0, 1):
        at_risk = np.ones(w.size)
        total = np.zeros((causes, w.size))
        for visit in range(1, VISITS + 1):
            for cause in range(causes):
                now = at_risk * _hazard(visit, w, a)
                total[cause] += now
                at_risk = at_risk - now
                out[cause + 1, a, visit] = float(mass @ total[cause])
    return out


def _survival_beta(causes: int, cause: int) -> tuple[float, float, float]:
    """The projection's coefficients of 1, a and t: V has no effect, so its two are 0."""
    table = risks(causes)
    cells = [(a, visit) for a in (0, 1) for visit in range(1, VISITS + 1)]
    phi = np.array([[1.0, a, visit] for a, visit in cells])
    level = np.array([table[cause, a, visit] for a, visit in cells])
    beta = np.zeros(3)
    for _ in range(100):
        mean = expit(phi @ beta)
        step = np.linalg.solve(
            phi.T @ (phi * (mean * (1.0 - mean))[:, None]), phi.T @ (level - mean)
        )
        beta = beta + step
        if np.max(np.abs(step)) < 1e-13:
            break
    return float(beta[0]), float(beta[1]), float(beta[2])


def _binary_truths(law: Law) -> dict[str, float]:
    mean = {(a, v): arm_mean(a, v) for a in (0, 1) for v in (0, 1)}
    if law.family in ("msm", "logit_msm"):
        value = {key: float(np.log(m / (1.0 - m))) for key, m in mean.items()}
        if law.family == "msm":
            value = mean
        return {
            "one": value[0, 0],
            "a": value[1, 0] - value[0, 0],
            "V": value[0, 1] - value[0, 0],
            "a_V": value[1, 1] - value[1, 0] - value[0, 1] + value[0, 0],
        }
    read = np.log if law.family == "ratio" else (lambda m: m)
    contrast = [float(read(mean[1, v]) - read(mean[0, v])) for v in (0, 1)]
    return {"one": contrast[0], "V": contrast[1] - contrast[0]}


@functools.cache
def truths(law: Law) -> Mapping[str, float]:
    """The projection coefficients of the law, by the study's short names."""
    if law.family == "hazard":
        out = {}
        for cause in range(1, law.causes + 1):
            one, a, t = _survival_beta(law.causes, cause)
            tail = "" if law.causes == 1 else f"_{cause}"
            values = {"one": one, "a": a, "t": t, "V": 0.0, "a_V": 0.0}
            out |= {f"{name}{tail}": value for name, value in values.items()}
        return out
    if law.binary:
        return _binary_truths(law)
    if law.family in ("difference", "six"):
        own = {"one": 0.8, "V": 0.6, "V2": 0.6, "X": 0.3, "F1": 0.0, "F2": 0.0, "F3": 0.0}
        return {name: own[name] for name in ("one", *modifiers(law))}
    if law.family == "msm":
        return {"one": 0.0, "a": 0.8, "V": 0.5, "a_V": 0.6}
    # Node 2 adds 0.6 + 0.5 E[R] + 0.8 * 0.4 after A1 = 1, and A1 alone adds 0.5 * 0.4 + 0.7.
    later = 0.6 + 0.5 * law.share
    if law.family == "blip":
        # E[L2] at node 2 is 0.4 P(A1 = 1): a node-2 blip averages over the observed histories.
        return {
            "one_1": 0.9, "V_1": 0.5, "one_2": 0.6 + 0.8 * 0.4 * TREATED, "R_2": 0.5
        }  # fmt: skip
    phi = np.array([[1.0, d] for d in DURATION.values()])
    base = np.linalg.lstsq(phi, np.array([0.0, 0.9, 0.9 + later + 0.32]), rcond=None)[0]
    slope = np.linalg.lstsq(phi, np.array([0.0, 0.5, 0.5]), rcond=None)[0]
    return {"one": base[0], "d": base[1], "V": slope[0], "d_V": slope[1]}
