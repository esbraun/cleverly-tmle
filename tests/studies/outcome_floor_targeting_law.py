r"""The laws and fits of ``outcome-floor-targeting`` (X337).

A :class:`Law` draws one sample and fits one estimator to it, once for each floor that a cell reads.
Every law has a covariate ``W`` that drives the outcome and the treatment, and a truth by quadrature
over it. ``W`` is a standard normal clipped to [-3, 3] unless the law says otherwise.

==================  ==============================================================================
law                 what it draws
==================  ==============================================================================
``cost``            a gamma cost of shape 4 with mean ``exp(6.5 + 1.2 W + .4 A)``, declared to lie
                    in [0, 1,000,000]
``rare``            a yes/no outcome of risk .0001 in 70% of the rows and .02 in the rest
``near_fixed``      a yes/no outcome of risk .0002 or .9998 by a balanced yes/no ``W``
``arms``            a yes/no outcome whose risk ``min(p_a exp(.9 W - .4), .9)`` differs by arm
``cost_visits``     ``cost`` with no effect, and a treatment at each of two visits
``near_visits``     ``near_fixed`` with a treatment at each of two visits
``rare_visits``     a yes/no outcome of risk ``min(.02 exp(1.3 W), .9)`` after two visits
``survival``        an event at each visit, whose first visit can have a hazard of its own
``competing``       two causes at each of three visits, both ten times rarer at the first
``pricing``         law P of ``mtp-pricing`` at two or five nodes
==================  ==============================================================================

The nuisances are declared true functions where a cell isolates the floor, correctly specified models
where it reads calibration, and learners that memorize where it reads stability. ``half`` is a
treatment probability of one half, which is wrong in every law that uses it.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Final, Literal

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from cleverly.estimators import TMLE
from cleverly.learners import GLM
from cleverly.longitudinal import LTMLE, Separable
from cleverly.msm import MSM
from cleverly.utils import bounds
from tests.studies import canonical_mtp_policy_variance as policy_variance
from tests.studies import mtp_pricing_common as pricing
from tests.studies.evidence.schema import reported_inference
from tests.studies.fold_floor import few_folds_allowed

#: The declared range of the cost laws.
COST_LIMIT: Final[float] = 1e6
#: The values of ``submodel_alpha`` a cell compares.
AUTO: Final[str] = "auto"
FIXED: Final[float] = 0.9995
TINY: Final[float] = 1.0 - 1e-9

Floor = Literal["auto", "fixed", "tiny", "no_residual"]
#: The ``submodel_alpha`` of each floor. ``no_residual`` is the rule without its residual term.
ALPHA: Final[Mapping[str, float | str]] = {
    "auto": AUTO,
    "fixed": FIXED,
    "tiny": TINY,
    "no_residual": AUTO,
}


def expit(x: Any) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float))))


# ---- truths --------------------------------------------------------------------------------------


@functools.cache
def _nodes() -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of a standard normal clipped to [-3, 3], with its two atoms."""
    from scipy.stats import norm

    x, w = np.polynomial.legendre.leggauss(400)
    inside = 3.0 * w * norm.pdf(3.0 * x)
    tail = float(norm.cdf(-3.0))
    return np.concatenate([3.0 * x, [-3.0, 3.0]]), np.concatenate([inside, [tail, tail]])


def clipped_mean(function: Callable[[np.ndarray], np.ndarray]) -> float:
    """The mean of ``function(W)`` for ``W`` a standard normal clipped to [-3, 3]."""
    x, w = _nodes()
    return float(w @ function(x))


# ---- learners ------------------------------------------------------------------------------------


class Known(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """A nuisance function that is declared and not fitted."""

    def __init__(self, function: Callable[[np.ndarray], np.ndarray]) -> None:
        self.function = function

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Known:
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.asarray(self.function(np.asarray(X, dtype=float)), dtype=float)


class KnownProbability(ClassifierMixin, Known):  # type: ignore[misc]
    """A declared probability of one."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> KnownProbability:
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p = Known.predict(self, X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        return (Known.predict(self, X) > 0.5).astype(int)


class LogLinkGLM(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """An unpenalized regression with a log link and the variance of a gamma, by Fisher scoring."""

    cleverly_learner_family = "parametric"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> LogLinkGLM:
        x = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
        target = np.asarray(y, dtype=float).reshape(-1)
        weight = np.ones(len(x)) if sample_weight is None else np.asarray(sample_weight, float)
        beta = np.zeros(x.shape[1])
        beta[0] = np.log(np.average(target, weights=weight))
        gram = np.linalg.inv((x * weight[:, None]).T @ x)
        for _ in range(200):
            step = gram @ (x.T @ (weight * (target * np.exp(-(x @ beta)) - 1.0)))
            # A gamma with a log link has constant working weights, so only the length is limited.
            step /= max(1.0, float(np.abs(x @ step).max()))
            beta = beta + step
            if float(np.abs(step).max()) < 1e-11:
                self.coef_ = beta
                self.n_features_in_ = x.shape[1] - 1
                return self
        # A study records this error, and stops at any other.
        raise np.linalg.LinAlgError("the log-link regression did not converge")

    def predict(self, X: Any) -> np.ndarray:
        x = np.column_stack([np.ones(len(X)), np.asarray(X, dtype=float)])
        return np.asarray(np.exp(x @ self.coef_), dtype=float)


class FirstVisitLogistic(ClassifierMixin, BaseEstimator):  # type: ignore[misc]
    """A pooled logistic hazard on ``W``, ``A`` and an indicator of the first visit."""

    cleverly_learner_family = "parametric"

    @staticmethod
    def _design(X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        return np.column_stack([x[:, :2], x[:, 2] == 1.0])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> FirstVisitLogistic:
        self.model_ = GLM("binomial").fit(self._design(X), y, sample_weight)
        self.classes_ = np.array([0, 1])
        self.n_features_in_ = np.shape(X)[1]
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return np.asarray(self.model_.predict_proba(self._design(X)), dtype=float)

    def predict(self, X: Any) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] > 0.5).astype(int)


def half() -> KnownProbability:
    """A treatment probability of one half."""
    return KnownProbability(lambda x: np.full(len(x), 0.5))


# ---- one fit -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Reading:
    """What one fit reports.

    Parameters
    ----------
    estimates : Mapping
        ``(estimate, standard error, lower end, upper end, whether the library supplies the
        interval)`` by target.
    converged : bool
        Whether every targeting step of the fit met its tolerance.
    limited : bool
        Whether a walk stopped at its limit of steps.
    steps : int
        The most steps of one walk, 0 for a fit that is no hazard walk.
    lower, upper : float
        The widest pair of the fit.
    few_events : bool
        Whether the floor calls the events or the residuals few.
    start : Mapping
        The untargeted estimate of each target, where the law reports one.
    """

    estimates: Mapping[str, tuple[float, float, float, float, bool]]
    converged: bool
    limited: bool = False
    steps: int = 0
    lower: float = float("nan")
    upper: float = float("nan")
    few_events: bool = False
    start: Mapping[str, float] = field(default_factory=dict)


@contextlib.contextmanager
def without_residuals() -> Iterator[None]:
    """The rule ``m / (sqrt(E) log E)`` alone: the declared mutation of ``near_fixed``."""
    shipped = bounds._floor_rate

    def rate(y: Any, w: Any, counts: Any, mass: float, spread: float) -> tuple[float, float]:
        del spread
        return shipped(y, w, counts, mass, float("inf"))

    bounds._floor_rate = rate
    try:
        yield
    finally:
        bounds._floor_rate = shipped


def _supplied(estimate: Any) -> tuple[float, float, float, float, bool]:
    return (float(estimate.psi), *reported_inference(estimate), bool(estimate.supplies_inference))


def _read(result: Any, names: Mapping[str, str], records: Sequence[Any], **more: Any) -> Reading:
    floors = [record.outcome_floor for record in records]
    return Reading(
        {target: _supplied(result[name]) for target, name in names.items()},
        all(bool(record.converged) for record in records),
        lower=min(floor.lower for floor in floors),
        upper=max(floor.upper for floor in floors),
        few_events=any(floor.few_events for floor in floors),
        **more,
    )


@dataclass(frozen=True)
class Law:
    """One law with its fit: ``draw(n, rng)``, ``fit(frame, floor)`` and ``truths()``."""

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        raise NotImplementedError

    def truths(self) -> dict[str, float]:
        raise NotImplementedError

    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        raise NotImplementedError

    def fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        """Fit the law's estimator under one floor of :data:`ALPHA`, with its warnings silenced."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if floor == "no_residual":
                with without_residuals():
                    return self._fit(frame, floor)
            return self._fit(frame, floor)


ARMS: Final[Mapping[str, str]] = {"ey1": "ey[1]", "ey0": "ey[0]", "ate": "ate"}


def _covariate(n: int, rng: np.random.Generator) -> np.ndarray:
    return np.clip(rng.normal(size=n), -3.0, 3.0)


def cost_mean(a: Any, w: Any, effect: float = 0.4) -> np.ndarray:
    return np.asarray(np.exp(6.5 + 1.2 * np.asarray(w) + effect * np.asarray(a)))


def _contrast(treated: float, control: float) -> dict[str, float]:
    return {"ey1": treated, "ey0": control, "ate": treated - control}


@dataclass(frozen=True)
class PointCost(Law):
    """``cost``, point ``TMLE`` on five folds: true functions, or two fitted models."""

    fitted: bool = False

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        w = _covariate(n, rng)
        a = (rng.random(n) < expit(w)).astype(int)
        y = np.minimum(cost_mean(a, w) * rng.gamma(4.0, 0.25, n), COST_LIMIT)
        return pd.DataFrame({"y": y, "a": a, "w": w})

    def truths(self) -> dict[str, float]:
        return _contrast(*(clipped_mean(lambda w, a=a: cost_mean(a, w)) for a in (1, 0)))

    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        outcome = (
            LogLinkGLM()
            if self.fitted
            else Known(lambda x: cost_mean(x[:, 0], x[:, 1]) / COST_LIMIT)
        )
        treatment = GLM("binomial") if self.fitted else half()
        return _point(frame, outcome, treatment, floor, q_bounds=(0.0, COST_LIMIT))


def _point(
    frame: pd.DataFrame, outcome: Any, treatment: Any, floor: str, **settings: Any
) -> Reading:
    result = (
        TMLE(
            outcome_learner=outcome,
            treatment_learner=treatment,
            estimands=("ey", "ate"),
            alpha=ALPHA[floor],
            simultaneous=False,
            random_state=0,
            **{"n_folds": 5, **settings},
        )
        .fit(frame, outcome="y", treatment="a", covariates=_covariates(frame))
        .single()
    )
    return _read(result, ARMS, list(result.fluctuations.values()))


def _covariates(frame: pd.DataFrame) -> list[str]:
    return [name for name in frame if name not in ("y", "a")]


@dataclass(frozen=True)
class PointBinary(Law):
    """``rare`` or ``near_fixed``, point ``TMLE`` on true outcome risks and a half propensity."""

    low: float
    high: float
    share_low: float
    treated: tuple[float, float]

    def _risk(self, w: Any) -> np.ndarray:
        return np.where(np.asarray(w) > 0.5, self.low, self.high)

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        w = (rng.random(n) < self.share_low).astype(int)
        a = (rng.random(n) < np.where(w == 1, *self.treated)).astype(int)
        y = (rng.random(n) < self._risk(w)).astype(int)
        return pd.DataFrame({"y": y, "a": a, "w": w})

    def truths(self) -> dict[str, float]:
        mean = self.share_low * self.low + (1.0 - self.share_low) * self.high
        return _contrast(mean, mean)

    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        learner = KnownProbability(lambda x: self._risk(x[:, 1]))
        return _point(frame, learner, half(), floor)


RARE: Final[PointBinary] = PointBinary(1e-4, 0.02, 0.7, (float(expit(1.0)), float(expit(-1.0))))
NEAR_FIXED: Final[PointBinary] = PointBinary(2e-4, 1.0 - 2e-4, 0.5, (0.3, 0.7))


@dataclass(frozen=True)
class PointArms(Law):
    """``arms``: a working model with an intercept, or 1-nearest-neighbour outcome risks."""

    treated: float
    control: float
    neighbours: bool

    def _risk(self, a: Any, w: Any) -> np.ndarray:
        base = np.where(np.asarray(a) > 0.5, self.treated, self.control)
        return np.asarray(np.minimum(base * np.exp(0.9 * np.asarray(w) - 0.4), 0.9))

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        w = _covariate(n, rng)
        a = (rng.random(n) < expit(w)).astype(int)
        frame = {"y": (rng.random(n) < self._risk(a, w)).astype(int), "a": a, "w": w}
        if self.neighbours:
            frame |= {"v1": rng.normal(size=n), "v2": rng.normal(size=n)}
        return pd.DataFrame(frame)

    def truths(self) -> dict[str, float]:
        means = _contrast(*(clipped_mean(lambda w, a=a: self._risk(a, w)) for a in (1, 0)))
        if self.neighbours:
            return means
        return {"intercept": means["ey0"], "slope": means["ate"]}

    @few_folds_allowed()
    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        if self.neighbours:
            true = KnownProbability(lambda x: np.clip(expit(x[:, 0]), 0.02, 0.98))
            return _point(frame, KNeighborsClassifier(1), true, floor, n_folds=2)
        result = (
            TMLE(
                msm=MSM(
                    design=lambda a, frame: np.column_stack(
                        [np.ones(len(frame)), np.full(len(frame), a)]
                    ),
                    terms=("intercept", "slope"),
                    design_kind="known",
                ),
                outcome_learner=KnownProbability(lambda x: self._risk(x[:, 0], x[:, 1])),
                treatment_learner=half(),
                alpha=ALPHA[floor],
                simultaneous=False,
                random_state=0,
                n_folds=5,
            )
            .fit(frame, outcome="y", treatment="a", covariates=["w"])
            .single()
        )
        names = {"intercept": "msm[intercept]", "slope": "msm[slope]"}
        return _read(result, names, list(result.fluctuations.values()))


REGIMENS: Final[Mapping[str, str]] = {
    "ey1": "ey_regimen[treated]",
    "ey0": "ey_regimen[control]",
    "ate": "ate_regimen[treated vs control]",
}


@dataclass(frozen=True)
class TwoVisits(Law):
    """A treatment at each of two visits, a covariate ``L`` that does nothing, and one outcome."""

    kind: Literal["cost", "near_fixed", "tree", "neighbour"]

    def _mean(self, w: Any) -> np.ndarray:
        if self.kind == "cost":
            return cost_mean(0, w)
        if self.kind == "near_fixed":
            return NEAR_FIXED._risk(w)
        return np.asarray(np.minimum(0.02 * np.exp(1.3 * np.asarray(w)), 0.9))

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        if self.kind == "near_fixed":
            w = (rng.random(n) < 0.5).astype(float)
            chance = np.where(w > 0.5, *NEAR_FIXED.treated)
        else:
            w = _covariate(n, rng)
            chance = expit(0.7 * w)
        a1, a2 = ((rng.random(n) < chance).astype(int) for _ in range(2))
        mean = self._mean(w)
        if self.kind == "cost":
            y = np.minimum(mean * rng.gamma(4.0, 0.25, n), COST_LIMIT)
        else:
            y = (rng.random(n) < mean).astype(int)
        return pd.DataFrame({"y": y, "w": w, "a1": a1, "l": rng.normal(size=n), "a2": a2})

    def truths(self) -> dict[str, float]:
        mean = 0.5 if self.kind == "near_fixed" else clipped_mean(self._mean)
        return _contrast(mean, mean)

    def _learners(self) -> dict[str, Any]:
        if self.kind == "cost":
            true = Known(lambda x: self._mean(x[:, 0]) / COST_LIMIT)
            known = {"outcome_learner": true, "pseudo_learner": true, "treatment_learner": half()}
            return {**known, "q_bounds": (0.0, COST_LIMIT)}
        if self.kind == "near_fixed":
            return {
                "outcome_learner": KnownProbability(lambda x: self._mean(x[:, 0])),
                "pseudo_learner": Known(lambda x: self._mean(x[:, 0])),
                "treatment_learner": half(),
            }
        treatment = KnownProbability(lambda x: expit(0.7 * x[:, 0]))
        if self.kind == "tree":
            learners = (
                DecisionTreeClassifier(random_state=0),
                DecisionTreeRegressor(random_state=0),
            )
        else:
            learners = (KNeighborsClassifier(1), KNeighborsRegressor(1))
        return {
            "outcome_learner": learners[0],
            "pseudo_learner": learners[1],
            "treatment_learner": treatment,
        }

    @few_folds_allowed()
    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        result = LTMLE(
            {"treated": 1, "control": 0},
            reference="control",
            alpha=ALPHA[floor],
            n_folds=2,
            random_state=0,
            simultaneous=False,
            **self._learners(),
        ).fit(frame, outcome="y", treatment=["a1", "a2"], baseline=["w"], time_varying=[[], ["l"]])
        steps = [step.fluctuation for fit in result.fits.values() for step in fit.steps]
        return _read(result, REGIMENS, steps)


# ---- survival ------------------------------------------------------------------------------------

#: The walk a survival cell runs.
Walk = Literal["iterative", "one_step"]


@dataclass(frozen=True)
class Survival(Law):
    """``survival``: one event at each of ``visits`` visits and one treatment at the start.

    Parameters
    ----------
    visits : int
        The visits.
    horizons : tuple of int
        The reported horizons.
    first, later : float
        The baseline hazard of the first visit and of the others.
    slope, effect : float
        The coefficients of ``W`` and of the treatment.
    cap : float
        The largest hazard. With 1 the hazard is logistic, and otherwise it is
        ``min(base exp(slope W + effect A), cap)``.
    hazards : {"true", "fitted", "tree"}
        The hazard model: declared, a correct pooled logistic model, or unpruned trees on two folds.
    walk : {"iterative", "one_step"}
        One walk per horizon, or one walk for all.
    step_size : float
        The step of the one-step walk.
    """

    visits: int
    horizons: tuple[int, ...]
    first: float
    later: float
    slope: float
    effect: float
    cap: float
    hazards: Literal["true", "fitted", "tree"]
    walk: Walk = "iterative"
    step_size: float = 1e-3

    def hazard(self, visit: Any, a: Any, w: Any) -> np.ndarray:
        """The hazard at ``visit``, counted from one."""
        base = np.where(np.asarray(visit) == 1, self.first, self.later)
        eta = self.slope * np.asarray(w) + self.effect * np.asarray(a)
        if self.cap == 1.0:
            return expit(np.log(base) + eta)
        return np.asarray(np.minimum(base * np.exp(eta), self.cap))

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        w = _covariate(n, rng)
        a = (rng.random(n) < expit(w)).astype(int)
        frame, alive, y = {"w": w, "a": a}, np.ones(n, dtype=bool), np.zeros(n, dtype=int)
        for visit in range(1, self.visits + 1):
            event = alive & (rng.random(n) < self.hazard(visit, a, w))
            y = np.where(event, 1, y)
            alive &= ~event
            frame[f"y{visit}"] = y
        return pd.DataFrame(frame)

    def _risk(self, a: int, w: np.ndarray, horizon: int) -> np.ndarray:
        survive = np.ones_like(w)
        for visit in range(1, horizon + 1):
            survive = survive * (1.0 - self.hazard(visit, a, w))
        return 1.0 - survive

    def truths(self) -> dict[str, float]:
        out = {}
        for t in self.horizons:
            risks = [clipped_mean(lambda w, a=a, t=t: self._risk(a, w, t)) for a in (1, 0)]
            out |= {f"{name}_t{t}": value for name, value in _contrast(*risks).items()}
        return out

    def _learners(self) -> dict[str, Any]:
        treatment = KnownProbability(lambda x: expit(x[:, 0]))
        if self.hazards == "tree":
            learner: Any = DecisionTreeClassifier(random_state=0)
            return {"outcome_learner": learner, "treatment_learner": treatment, "n_folds": 2}
        if self.hazards == "fitted":
            fitted = {"outcome_learner": FirstVisitLogistic(), "treatment_learner": GLM("binomial")}
            return {**fitted, "n_folds": 1, "hazard_pooling": "pooled"}
        # Pooled, so that the design holds the visit.
        true = KnownProbability(lambda x: self.hazard(x[:, 2], x[:, 1], x[:, 0]))
        known = {"outcome_learner": true, "treatment_learner": half()}
        return {**known, "n_folds": 1, "hazard_pooling": "pooled"}

    @few_folds_allowed()
    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        result = LTMLE(
            {"treated": 1, "control": 0},
            reference="control",
            horizons=list(self.horizons),
            survival_model="hazard",
            targeting=self.walk,
            step_size=self.step_size,
            alpha=ALPHA[floor],
            random_state=0,
            simultaneous=False,
            **self._learners(),
        ).fit(
            frame,
            outcome=[f"y{visit}" for visit in range(1, self.visits + 1)],
            treatment="a",
            baseline=["w"],
        )
        names = {}
        for t in self.horizons:
            names[f"ey1_t{t}"] = f"risk_regimen[treated @ t={t}]"
            names[f"ey0_t{t}"] = f"risk_regimen[control @ t={t}]"
            names[f"ate_t{t}"] = f"ate_regimen[treated vs control @ t={t}]"
        arm = {"treated": "ey1", "control": "ey0"}
        return _walked(result, names, lambda label, cause, t: f"{arm[label]}_t{t}")


def _walked(result: Any, names: Mapping[str, str], target: Callable[..., str]) -> Reading:
    """The reading of a hazard fit, with the plug-in of its clipped start."""
    records = list({id(fit.hazard): fit.hazard for fit in result.fits.values()}.values())
    start: dict[str, float] = {}
    for record in records:
        # A separable record has two scores for each risk.
        risks = dict.fromkeys(name[:3] for name in record.targets)
        levels = np.asarray(record.initial_levels, dtype=float).reshape(-1)
        for risk, level in zip(risks, levels, strict=True):
            start[target(*risk)] = float(level)
    limited = any(record.failure == "max_iter_reached" for record in records)
    steps = max(int(record.n_iter) for record in records)
    return _read(result, names, records, limited=limited, steps=steps, start=start)


#: The separable intervention of ``competing``: the treatment acts on the relapse alone.
SEPARABLE: Final[Separable] = Separable(arms={"death": 0, "relapse": 1}, first="death")


@dataclass(frozen=True)
class Competing(Law):
    """``competing``: two causes at each visit, unpruned tree hazards, and the separable walk."""

    visits: int = 3
    horizons: tuple[int, ...] = (1, 3)
    first: float = 0.1
    step_size: float = 1e-3

    def _hazards(self, visit: int, a: Any, w: Any) -> tuple[np.ndarray, np.ndarray]:
        scale = self.first if visit == 1 else 1.0
        death = scale * 0.004 * np.exp(0.9 * np.asarray(w))
        relapse = np.minimum(scale * 0.02 * np.exp(0.8 * np.asarray(w) + 0.4 * np.asarray(a)), 0.8)
        return death, relapse

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        w = _covariate(n, rng)
        a = (rng.random(n) < expit(w)).astype(int)
        alive = np.ones(n, dtype=bool)
        died, relapsed = np.zeros(n, dtype=int), np.zeros(n, dtype=int)
        frame = {"w": w, "a": a}
        for visit in range(1, self.visits + 1):
            death, relapse = self._hazards(visit, a, w)
            now = alive & (rng.random(n) < death)
            then = alive & ~now & (rng.random(n) < relapse)
            died, relapsed = np.where(now, 1, died), np.where(then, 1, relapsed)
            alive &= ~(now | then)
            frame |= {f"d{visit}": died, f"r{visit}": relapsed}
        return pd.DataFrame(frame)

    def _incidence(self, a: int, w: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
        survive, died, relapsed = np.ones_like(w), np.zeros_like(w), np.zeros_like(w)
        for visit in range(1, horizon + 1):
            death, relapse = self._hazards(visit, a, w)
            died = died + survive * death
            relapsed = relapsed + survive * (1.0 - death) * relapse
            survive = survive * (1.0 - death) * (1.0 - relapse)
        return died, relapsed

    def truths(self) -> dict[str, float]:
        # The hazard of death does not read the treatment, so ``sep`` has the risks of arm 1.
        out = {}
        for t in self.horizons:
            for label, a in (("sep", 1), ("a0", 0)):
                for k, cause in enumerate(("death", "relapse")):
                    own = clipped_mean(lambda w, a=a, t=t, k=k: self._incidence(a, w, t)[k])
                    out[f"{label}_{cause}_t{t}"] = own
        return out

    @few_folds_allowed()
    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        visits = range(1, self.visits + 1)
        result = LTMLE(
            {"a0": 0, "sep": SEPARABLE},
            reference="a0",
            horizons=list(self.horizons),
            survival_model="hazard",
            targeting="one_step",
            step_size=self.step_size,
            alpha=ALPHA[floor],
            n_folds=2,
            random_state=0,
            simultaneous=False,
            outcome_learner=DecisionTreeClassifier(random_state=0),
            treatment_learner=KnownProbability(lambda x: expit(x[:, 0])),
        ).fit(
            frame,
            outcome={"death": [f"d{t}" for t in visits], "relapse": [f"r{t}" for t in visits]},
            treatment="a",
            baseline=["w"],
        )
        names = {
            f"{label}_{cause}_t{t}": f"cif_regimen[{label}, {cause} @ t={t}]"
            for t in self.horizons
            for label in ("sep", "a0")
            for cause in ("death", "relapse")
        }
        return _walked(result, names, lambda label, cause, t: f"{label}_{cause}_t{t}")


# ---- the policy-weighted variance ----------------------------------------------------------------


@dataclass(frozen=True)
class Pricing(Law):
    """``pricing``: the plan ``price_down`` of ``mtp-policy-variance``, at the shipped floor.

    ``estimates`` carries the policy-weighted standard error. ``start`` holds the influence-curve
    standard error of the same fit under the same targets.
    """

    nodes: int

    _LABELS = (pricing.REFERENCE, policy_variance.DOWN)

    def _names(self) -> dict[str, str]:
        return {
            "ey": policy_variance.ey(policy_variance.DOWN),
            "ate": policy_variance.ate(policy_variance.DOWN, pricing.REFERENCE),
        }

    def draw(self, n: int, rng: np.random.Generator) -> pd.DataFrame:
        return pricing.sample(n, int(rng.integers(0, 2**63)), self.nodes)

    def truths(self) -> dict[str, float]:
        own = pricing.truth(self.nodes, f"ey[{policy_variance.DOWN}]")
        return {"ey": own, "ate": own - pricing.truth(self.nodes, f"ey[{pricing.REFERENCE}]")}

    def _fit(self, frame: pd.DataFrame, floor: str) -> Reading:
        result = policy_variance.pricing_fit(
            frame, self.nodes, self._LABELS, "ltmle", variance="policy_weighted", alpha=ALPHA[floor]
        )
        names = self._names()
        values = policy_variance.readings(result, tuple(names.values()))
        steps = [step.fluctuation for fit in result.fits.values() for step in fit.steps]
        read = _read(result, names, steps)
        plain = {target: float(values[name]["se_ic"]) for target, name in names.items()}
        return dataclasses.replace(read, start=plain)
