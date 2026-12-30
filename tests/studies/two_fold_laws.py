r"""The laws, learners and fits of the two-fold single-split study (:mod:`tests.studies.two_fold`).

A **cell** (:data:`CELLS`) is an estimator, a law and a nuisance arm.  Each estimator has a
correctly specified arm (``cs``) and an adaptive arm (``ad``); two more arms are reported only.

===========  ==================================  =============================================
estimator    ``cs``                              ``ad``
===========  ==================================  =============================================
``tmle``     ``make_binary_outcome``, main-      ``make_nonlinear_bounded``, :func:`library`
             terms logistic GLMs
``ltmle``    law S, ``CellMeans``                ``make_longitudinal(censoring=True)``,
``sdr``                                          :func:`library`
``ipsi``     law S, ``CellMeans``                the same law, ``Incremental(2)`` at both
                                                 nodes against the natural course
``blip``     law P, saturated fits               law N, its study Super Learner
===========  ==================================  =============================================

**Law S** (:data:`TABLES`) is the two-node law of :mod:`tests.discrete_law_longitudinal` with its
treatment and ``L2`` tables moved to ``0.5 + 0.4 (p - 0.5)``, its retention tables to
``1 - 0.4 (1 - p)`` and its outcome table kept.  On the untransformed law (``present``) the
sequential fits withhold the standard error of 12% to 58% of samples of 500, by an event that
depends on the fold count, so coverage there is conditional on that event.  ``present`` cells are
reported only.

A correctly specified arm is saturated or the maximum likelihood fit of the true model.  It is not
exact on a random draw: a saturated fit on 250 rows meets empty design cells more often than one on
450, which is part of the effect the study measures (:func:`finite_shares` reports it).

**The oracle curve.**  :func:`oracle` returns :math:`P_n D_0 - \psi` for the influence curve at the
law's exact nuisances.  It has mean zero, so the mean of
:math:`(\hat\psi - \psi) - (P_n D_0 - \psi)` is a low-noise reading of the estimator's whole bias.
The curves of the finite laws are complex-step derivatives of the g-formula; the others are written
here.  None reads the estimators.

No learner here reaches a support key or a label.  Each is a declaration of this study.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from tests import discrete_law_blip as finite_blip
from tests import discrete_law_longitudinal as present
from tests import discrete_law_longitudinal_ipsi as ipsi
from tests.studies import blip_projection as blip_study
from tests.studies import blip_projection_laws as blip_laws
from tests.studies.fold_floor import few_folds_allowed

#: The sample size of every cell.
N = 500
#: The odds tilt at both nodes.
DELTA = 2.0

STATIC_ESTIMANDS = ("ey_regimen[always]", "ate_regimen[always vs never]")
IPSI_ESTIMANDS = ("ey_regimen[double]", "ate_regimen[double vs natural]")

ESTIMATORS = ("tmle", "ltmle", "sdr", "ipsi", "blip")
SEQUENTIAL = ("ltmle", "sdr", "ipsi")


@dataclass(frozen=True)
class Cell:
    """One cell: the estimator, the law it is drawn from and its nuisance arm.

    Parameters
    ----------
    estimator : str
        A member of :data:`ESTIMATORS`.
    arm : str
        ``"cs"``, ``"ad"``, ``"present"`` (the untransformed finite law, reported) or
        ``"known"`` (``cs`` with every mechanism declared, reported).
    law : str
        The law's name in :func:`draw`.
    """

    estimator: str
    arm: str
    law: str

    @property
    def name(self) -> str:
        """``estimator:arm``."""
        return f"{self.estimator}:{self.arm}"


_LAWS = {
    "tmle": {"cs": "point_logistic", "ad": "point_nonlinear"},
    "blip": {"cs": "P", "ad": "N"},
    **{name: {"cs": "S", "ad": "long"} for name in SEQUENTIAL},
}

#: Every cell by name: ten deciding cells, then three stress and four known-mechanism cells.
CELLS: dict[str, Cell] = {
    cell.name: cell
    for cell in (
        *(Cell(e, arm, _LAWS[e][arm]) for arm in ("cs", "ad") for e in ESTIMATORS),
        *(Cell(e, "present", "present") for e in SEQUENTIAL),
        *(Cell(e, "known", _LAWS[e]["cs"]) for e in ("tmle", *SEQUENTIAL)),
    )
}
DECIDING = tuple(name for name, cell in CELLS.items() if cell.arm in ("cs", "ad"))


# ------------------------------------------------------------------------- the finite laws

_LAM, _KAP = 0.4, 0.4

#: The tables of the two finite two-node laws.
TABLES: dict[str, dict[str, np.ndarray]] = {
    "present": {k: getattr(present, k) for k in ("P_W", "G1", "C1", "P_L2", "G2", "C2", "Q")},
}
TABLES["S"] = {
    **TABLES["present"],
    **{k: 0.5 + _LAM * (TABLES["present"][k] - 0.5) for k in ("G1", "P_L2", "G2")},
    **{k: 1.0 - _KAP * (1.0 - TABLES["present"][k]) for k in ("C1", "C2")},
}

_NODE_COLUMNS = ("W", "A1", "C1", "L2", "A2", "C2", "Y")

_PLANS = {
    "always": (ipsi.arm(1), ipsi.arm(1)),
    "never": (ipsi.arm(0), ipsi.arm(0)),
    "double": (ipsi.tilt(DELTA), ipsi.tilt(DELTA)),
    "natural": (ipsi.tilt(1.0), ipsi.tilt(1.0)),
}


@cache
def finite_probabilities(law: str) -> np.ndarray:
    """The mass of every support point of ``present.SUPPORT`` under law ``law``."""
    t = TABLES[law]

    def bern(p: float, x: int) -> float:
        return float(p if x == 1 else 1.0 - p)

    out = []
    for w, a1, c1, l2, a2, c2, y in present.SUPPORT:
        mass = float(t["P_W"][w]) * bern(t["G1"][w], a1) * bern(t["C1"][w, a1], c1)
        if c1 == 1:
            mass *= bern(t["P_L2"][w, a1], l2) * bern(t["G2"][w, a1, l2], a2)
            mass *= bern(t["C2"][w, a1, l2, a2], c2)
            if c2 == 1:
                mass *= bern(t["Q"][w, a1, l2, a2], y)
        out.append(mass)
    return np.array(out)


@cache
def _finite_support() -> pd.DataFrame:
    return pd.DataFrame(
        {
            name: [np.nan if point[i] is None else float(point[i]) for point in present.SUPPORT]
            for i, name in enumerate(_NODE_COLUMNS)
        }
    )


def _finite_functional(law: str, estimand: str) -> Any:
    return ipsi.binary_function(estimand, plans=_PLANS, base=finite_probabilities(law))


@cache
def _finite_curve(law: str, estimand: str) -> np.ndarray:
    """The efficient influence curve at every support point, centred at zero."""
    return ipsi.eif(_finite_functional(law, estimand), finite_probabilities(law))


# ------------------------------------------------------- the continuous longitudinal law
#
# The conditionals of ``cleverly.datasets.make_longitudinal(censoring=True)``, copied because the
# generator keeps them private.  The design test redraws the generator's frames from them.


def long_g1(w1: Any, w2: Any) -> np.ndarray:
    """``P(A1 = 1 | W)``."""
    return np.asarray(expit(0.3 * np.asarray(w1) - 0.4 * np.asarray(w2)))


def long_c1(w1: Any, a1: Any) -> np.ndarray:
    """``P(C1 = 1 | W, A1)``."""
    return np.asarray(expit(2.2 + 0.3 * np.asarray(w1) - 0.3 * np.asarray(a1)))


def long_l2_mean(w1: Any, a1: Any) -> np.ndarray:
    """``E[L2 | W, A1]``; the noise is standard normal."""
    return np.asarray(0.6 * np.asarray(w1) + 0.9 * np.asarray(a1))


def long_g2(w2: Any, a1: Any, l2: Any) -> np.ndarray:
    """``P(A2 = 1 | W, A1, L2)``."""
    return np.asarray(expit(0.5 * np.asarray(l2) + 0.6 * np.asarray(a1) - 0.2 * np.asarray(w2)))


def long_c2(l2: Any) -> np.ndarray:
    """``P(C2 = 1 | L2)``."""
    return np.asarray(expit(2.4 + 0.2 * np.asarray(l2)))


def long_q2(w1: Any, w2: Any, l2: Any, a1: Any, a2: Any) -> np.ndarray:
    """``P(Y = 1 | W, A1, L2, A2)``."""
    index = -0.4 + 0.5 * np.asarray(a1) + 0.8 * np.asarray(a2) + 0.4 * np.asarray(l2)
    index = index + 0.3 * np.asarray(w1) - 0.2 * np.asarray(w2) + 0.5 * np.tanh(l2)
    return np.asarray(expit(index))


def _hermite(nodes: int) -> tuple[np.ndarray, np.ndarray]:
    x, w = np.polynomial.hermite_e.hermegauss(nodes)
    return x, w / w.sum()


def tilted(g: Any, delta: float) -> np.ndarray:
    """The treatment probability after an odds tilt of ``delta``."""
    g = np.asarray(g, dtype=float)
    return np.asarray(delta * g / (delta * g + 1.0 - g))


#: A plan of the continuous law: a static arm ``0`` or ``1``, or the odds tilt at both nodes.
Plan = int | tuple[str, float]


def _node2_mean(w1: Any, w2: Any, a1: Any, l2: Any, plan: Plan) -> np.ndarray:
    """The node-2 regression averaged over the plan's node-2 arm."""
    if isinstance(plan, int):
        return long_q2(w1, w2, l2, a1, float(plan))
    q = tilted(long_g2(w2, a1, l2), plan[1])
    return q * long_q2(w1, w2, l2, a1, 1.0) + (1.0 - q) * long_q2(w1, w2, l2, a1, 0.0)


def long_q1(w1: Any, w2: Any, a1: Any, plan: Plan, nodes: int = 40) -> np.ndarray:
    """``E[node-2 mean | W, A1 = a1]``, by Gauss-Hermite over the noise of ``L2``."""
    x, weight = _hermite(nodes)
    w1, w2 = (np.asarray(v, dtype=float)[:, None] for v in (w1, w2))
    a1 = np.broadcast_to(np.asarray(a1, dtype=float), w1.shape[:1])[:, None]
    l2 = long_l2_mean(w1, a1) + x[None, :]
    return np.asarray((_node2_mean(w1, w2, a1, l2, plan) * weight[None, :]).sum(axis=1))


@cache
def long_truth(plan: Plan) -> float:
    """``E[Y]`` under ``plan`` with censoring removed, by a product Gauss-Hermite rule."""
    x, weight = _hermite(48)
    w1, w2 = (axis.ravel() for axis in np.meshgrid(x, x, indexing="ij"))
    mass = np.outer(weight, weight).ravel()
    ones = np.ones_like(w1)
    if isinstance(plan, int):
        return float(mass @ long_q1(w1, w2, plan * ones, plan, 48))
    q = tilted(long_g1(w1, w2), plan[1])
    mean = q * long_q1(w1, w2, ones, plan, 48) + (1.0 - q) * long_q1(w1, w2, 0 * ones, plan, 48)
    return float(mass @ mean)


# ---------------------------------------------------------------------- draws and truths


def point_law(law: str) -> Any:
    """The data-generating process of a point law, with its exact propensity and outcome mean."""
    from cleverly.datasets import synthetic

    if law == "point_logistic":
        return synthetic.binary_outcome_dgp()
    return synthetic.nonlinear_bounded_dgp()


@dataclass(frozen=True)
class Sample:
    """One draw: its frame and, on a finite law, the support point of every row."""

    frame: pd.DataFrame
    points: np.ndarray | None = None


def draw(law: str, seed: int, n: int = N) -> Sample:
    """``n`` units of law ``law``."""
    from cleverly.datasets import make_longitudinal
    from cleverly.datasets.synthetic import make_binary_outcome, make_nonlinear_bounded

    if law in TABLES:
        probs = finite_probabilities(law)
        points = np.random.default_rng(seed).choice(len(probs), size=n, p=probs / probs.sum())
        return Sample(_finite_support().iloc[points].reset_index(drop=True), points)
    if law == "long":
        frame, _ = make_longitudinal(n, seed=seed, censoring=True, backend="pandas")
        return Sample(frame)
    if law == "P":
        support, probs = blip_laws._support_frame("P")
        points = np.random.default_rng(seed).choice(len(probs), size=n, p=probs)
        return Sample(support.iloc[points].reset_index(drop=True), points)
    if law == "N":
        return Sample(blip_laws.draw("N", n, seed))
    make = make_binary_outcome if law == "point_logistic" else make_nonlinear_bounded
    frame, _ = make(n, seed=seed, backend="pandas")
    return Sample(frame)


@cache
def _truths(estimator: str, law: str) -> tuple[tuple[str, float], ...]:
    if estimator == "tmle":
        from cleverly.datasets.synthetic import make_binary_outcome, make_nonlinear_bounded

        make = make_binary_outcome if law == "point_logistic" else make_nonlinear_bounded
        return (("ate", float(make(10, seed=0)[1]["ate"])),)
    if estimator == "blip":
        return tuple((k, float(v)) for k, v in blip_laws.truths(law).items())
    names = IPSI_ESTIMANDS if estimator == "ipsi" else STATIC_ESTIMANDS
    if law in TABLES:
        probs = finite_probabilities(law)
        return tuple((name, float(_finite_functional(law, name)(probs))) for name in names)
    first, second = _long_plans(estimator)
    mean = long_truth(first)
    return ((names[0], mean), (names[1], mean - long_truth(second)))


def _long_plans(estimator: str) -> tuple[Plan, Plan]:
    if estimator == "ipsi":
        return ("tilt", DELTA), ("tilt", 1.0)
    return 1, 0


def truths(cell: Cell) -> dict[str, float]:
    """The truth of every estimand of ``cell``, in report order."""
    return dict(_truths(cell.estimator, cell.law))


# ------------------------------------------------------------------------ oracle curves


def _values(frame: pd.DataFrame, *names: str) -> list[np.ndarray]:
    return [np.nan_to_num(frame[name].to_numpy(float)) for name in names]


def _point_curve(law: str, frame: pd.DataFrame) -> np.ndarray:
    dgp = point_law(law)
    w = frame[[c for c in frame.columns if c.startswith("W")]].to_numpy(float)
    a, y = _values(frame, "A", "Y")
    g = dgp.propensity(w)
    q1, q0 = (dgp.outcome_mean(w, arm, None) for arm in (1.0, 0.0))
    return np.asarray(q1 - q0 + a / g * (y - q1) - (1.0 - a) / (1.0 - g) * (y - q0))


def _long_curve(frame: pd.DataFrame, plan: Plan) -> np.ndarray:
    """The uncentred efficient influence curve of the plan's mean on the continuous law."""
    w1, w2, a1, l2, a2, y, c1, c2 = _values(frame, "W1", "W2", "A1", "L2", "A2", "Y", "C1", "C2")
    first, second = c1 == 1.0, (c1 == 1.0) & (c2 == 1.0)
    g1, r1, g2, r2 = long_g1(w1, w2), long_c1(w1, a1), long_g2(w2, a1, l2), long_c2(l2)
    if isinstance(plan, int):
        d = float(plan)
        q1 = long_q1(w1, w2, np.full_like(w1, d), plan)
        q2 = long_q2(w1, w2, l2, d, d)
        cum1 = (g1 if d else 1.0 - g1) * r1
        cum2 = cum1 * (g2 if d else 1.0 - g2) * r2
        follow1, follow2 = first & (a1 == d), second & (a1 == d) & (a2 == d)
        curve = q1 + np.where(follow1, (q2 - q1) / cum1, 0.0)
        return np.asarray(curve + np.where(follow2, (y - q2) / cum2, 0.0))
    delta = plan[1]

    def scale(g: np.ndarray) -> np.ndarray:
        return delta * g + 1.0 - g

    arms = (0.0, 1.0)
    m1 = np.column_stack([long_q1(w1, w2, np.full_like(w1, a), plan) for a in arms])
    m2 = np.column_stack([long_q2(w1, w2, l2, a1, a) for a in arms])

    def average(g: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.asarray((delta * g * m[:, 1] + (1.0 - g) * m[:, 0]) / scale(g))

    def mechanism(a: np.ndarray, g: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.asarray(delta * (m[:, 1] - m[:, 0]) * (a - g) / scale(g) ** 2)

    def at(a: np.ndarray, m: np.ndarray) -> np.ndarray:
        return np.where(a == 1.0, m[:, 1], m[:, 0])

    weight1 = np.where(first, (delta * a1 + 1.0 - a1) / scale(g1) / r1, 0.0)
    weight2 = np.where(second, weight1 * (delta * a2 + 1.0 - a2) / scale(g2) / r2, 0.0)
    return np.asarray(
        average(g1, m1)
        + mechanism(a1, g1, m1)
        + weight1 * (average(g2, m2) - at(a1, m1) + mechanism(a2, g2, m2))
        + weight2 * (y - at(a2, m2))
    )


@cache
def _law_n_pieces() -> tuple[dict[int, np.ndarray], dict[int, np.ndarray]]:
    return blip_study._law_n_grams(), blip_laws.LAW_N.projections()


def _law_n_oracle(frame: pd.DataFrame) -> dict[str, float]:
    """``P_n D_0`` of law N's five coefficients, each with mean zero."""
    law = blip_laws.LAW_N
    grams, betas = _law_n_pieces()
    w1, w2, a1, l2, a2, y, c1, c2 = _values(frame, "W1", "W2", "A1", "L2", "A2", "Y", "C1", "C2")
    kept1, kept2 = c1 == 1.0, (c1 == 1.0) & (c2 == 1.0)
    weight = law.weight(w2)
    g1, r1 = law.a1(w1, w2), law.c1(w1, w2, a1)
    g2, r2 = law.a2(w1, w2, a1, l2), law.c2(w1, w2, l2, a2)
    means = []
    for a in (1.0, 0.0):
        p2 = law.l2(w1, w2, a)
        q1 = p2 * law.y(w1, w2, a, 1.0, 0.0) + (1.0 - p2) * law.y(w1, w2, a, 0.0, 0.0)
        q2 = law.y(w1, w2, a, l2, 0.0)
        cum1 = (g1 if a else 1.0 - g1) * r1
        curve = q1 + np.where((a1 == a) & kept1, (q2 - q1) / cum1, 0.0)
        follow = (a1 == a) & kept2 & (a2 == 0.0)
        means.append(curve + np.where(follow, (y - q2) / (cum1 * (1.0 - g2) * r2), 0.0))
    phi1 = np.column_stack([np.ones_like(w1), w2])
    residual = weight * (means[0] - means[1] - phi1 @ betas[1])
    node1 = np.linalg.solve(grams[1], residual @ phi1 / len(w1))

    # Node 2: the moments b and vech(M) of the units retained at node 1, by their own AIPW.
    target = blip_study.stage_b_target(w1, w2, a1)
    observed = blip_study._law_n_f(w1, w2, a1, l2)
    phi2 = np.column_stack([np.ones_like(w1), l2, a1])

    def arm_term(a: float) -> np.ndarray:
        cum = (g2 if a else 1.0 - g2) * r2
        return np.where(kept2 & (a2 == a), (y - law.y(w1, w2, a1, l2, a)) / cum, 0.0)

    moment = target + np.where(kept1[:, None], (observed - target) / r1[:, None], 0.0)
    moment[:, :3] += (
        np.where(kept1, weight * (arm_term(1.0) - arm_term(0.0)) / r1, 0.0)[:, None] * phi2
    )
    mean = moment.mean(axis=0)
    gram = np.zeros((3, 3))
    gram[np.triu_indices(3)] = mean[3:]
    gram = gram + gram.T - np.diag(np.diag(gram))
    node2 = np.linalg.solve(grams[2], mean[:3] - gram @ betas[2])
    return dict(zip(law.names(), [float(v) for v in (*node1, *node2)], strict=True))


@cache
def _law_p_curve() -> np.ndarray:
    law = blip_laws.law("P")
    return np.column_stack([np.real(finite_blip.eif(law, node)) for node in sorted(law.features)])


def oracle(cell: Cell, sample: Sample) -> dict[str, float]:
    r""":math:`P_n D_0 - \psi` of every estimand of ``cell`` on ``sample``."""
    known = truths(cell)
    frame = sample.frame
    if cell.law in TABLES:
        return {k: float(_finite_curve(cell.law, k)[sample.points].mean()) for k in known}
    if cell.law == "P":
        means = _law_p_curve()[sample.points].mean(axis=0)
        return dict(zip(known, (float(v) for v in means), strict=True))
    if cell.law == "N":
        return _law_n_oracle(frame)
    if cell.estimator == "tmle":
        return {"ate": float(_point_curve(cell.law, frame).mean() - known["ate"])}
    first, second = (_long_curve(frame, plan) for plan in _long_plans(cell.estimator))
    values = (first.mean(), (first - second).mean())
    return {k: float(v - known[k]) for k, v in zip(known, values, strict=True)}


# ------------------------------------------------------------------------------ learners


def _booster(kind: str, seed: int) -> Any:
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    options: dict[str, Any] = {
        "max_depth": 2,
        "learning_rate": 0.05,
        "max_iter": 300,
        "l2_regularization": 1.0,
        "min_samples_leaf": 20,
        "early_stopping": True,
        "validation_fraction": 0.2,
        "n_iter_no_change": 20,
        "max_bins": 32,
        "random_state": seed,
    }
    if kind == "classifier":
        return HistGradientBoostingClassifier(**options)
    return HistGradientBoostingRegressor(**options)


def library(kind: str, seed: int) -> Any:
    """The adaptive Super Learner of the point and longitudinal laws.

    Its members are a main-terms GLM, a ridge-penalized degree-2 GLM, a ridge-penalized cubic
    spline in every column (knots at the quartiles) and a shallow early-stopped booster.  The
    penalties keep the members from separating at 250 rows.  The booster bins at 32 quantiles, so
    it is the same learner at 250 and at 450 rows.

    Parameters
    ----------
    kind : {"classifier", "regressor"}
        The task.
    seed : int
        The seed of the booster and of the Super Learner's folds.
    """
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler

    from cleverly.learners import GLM, SuperLearner

    def spline() -> Any:
        return SplineTransformer(degree=3, n_knots=5, knots="quantile")

    if kind == "classifier":
        members = [
            GLM(family="binomial"),
            make_pipeline(
                StandardScaler(), PolynomialFeatures(2), LogisticRegression(C=1.0, max_iter=2000)
            ),
            make_pipeline(spline(), LogisticRegression(C=1.0, max_iter=2000)),
            _booster(kind, seed),
        ]
        return SuperLearner(members, task="classification", random_state=seed)
    members = [
        GLM(family="gaussian"),
        make_pipeline(StandardScaler(), PolynomialFeatures(2), Ridge(alpha=1.0)),
        make_pipeline(spline(), Ridge(alpha=1.0)),
        _booster(kind, seed),
    ]
    return SuperLearner(members, task="regression", random_state=seed)


# ---------------------------------------------------------------------------------- fits


def _fit_point(cell: Cell, frame: pd.DataFrame, folds: int, repeats: int, seed: int) -> Any:
    from cleverly.estimators.tmle import TMLE
    from cleverly.learners import GLM

    covariates = [c for c in frame.columns if c.startswith("W")]
    options: dict[str, Any] = {}
    declared: dict[str, Any] = {}
    if cell.arm == "ad":
        learners = {
            "outcome_learner": library("regressor", seed),
            "treatment_learner": library("classifier", seed),
        }
        options["q_bounds"] = (0.0, 1.0)
    else:
        learners = {"outcome_learner": GLM(family="binomial")}
        if cell.arm == "known":
            g = point_law(cell.law).propensity(frame[covariates].to_numpy(float))
            declared["treatment_probabilities"] = np.column_stack([1.0 - g, g])
        else:
            learners["treatment_learner"] = GLM(family="binomial")
    return TMLE(
        **learners,
        n_folds=folds,
        repeats=repeats,
        random_state=seed,
        estimands=["ate"],
        **options,
    ).fit(frame, outcome="Y", treatment="A", covariates=covariates, **declared)


def _regimens(estimator: str) -> tuple[dict[str, Any], str]:
    if estimator == "ipsi":
        from cleverly.interventions import Incremental

        plans = {"natural": (Incremental(1.0),) * 2, "double": (Incremental(DELTA),) * 2}
        return plans, "natural"
    return {"never": 0, "always": 1}, "never"


def _known_factors(law: str, frame: pd.DataFrame) -> dict[str, Any]:
    """Every treatment and censoring probability of a finite law, declared by node."""
    t = TABLES[law]
    w, a1, l2, a2 = (np.nan_to_num(frame[c].to_numpy(float)).astype(int)
                     for c in ("W", "A1", "L2", "A2"))  # fmt: skip
    g1, g2 = t["G1"][w], t["G2"][w, a1, l2]
    return {
        "treatment_probabilities": {
            "A1": {0: 1.0 - g1, 1: g1},
            "A2": {0: 1.0 - g2, 1: g2},
        },
        "censoring_probabilities": {"C1": t["C1"][w, a1], "C2": t["C2"][w, a1, l2, a2]},
    }


def _fit_sequential(cell: Cell, frame: pd.DataFrame, folds: int, repeats: int, seed: int) -> Any:
    from cleverly.longitudinal import IPSI, LTMLE, SDR

    regimens, reference = _regimens(cell.estimator)
    declared: dict[str, Any] = {}
    if cell.arm == "ad":
        learners = {
            "outcome_learner": library("classifier", seed),
            "pseudo_learner": library("regressor", seed),
            "treatment_learner": library("classifier", seed),
            "censoring_learner": library("classifier", seed),
        }
        baseline = ["W1", "W2"]
    else:
        roles: tuple[str, ...] = ("outcome", "pseudo", "treatment", "censoring")
        if cell.arm == "known":
            roles = roles[:2]
            declared = _known_factors(cell.law, frame)
        learners = {f"{role}_learner": present.CellMeans() for role in roles}
        baseline = ["W"]
    return {"ltmle": LTMLE, "sdr": SDR, "ipsi": IPSI}[cell.estimator](
        regimens,
        reference=reference,
        n_folds=folds,
        repeats=repeats,
        simultaneous=False,
        random_state=seed,
        **learners,
    ).fit(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=baseline,
        time_varying=[[], ["L2"]],
        censoring=["C1", "C2"],
        **declared,
    )


def _fit_blip(cell: Cell, frame: pd.DataFrame, folds: int, seed: int) -> Any:
    from cleverly.longitudinal import BlipProjection

    features = blip_study._features(cell.law)
    learners = blip_study.LEARNERS["saturated" if cell.arm == "cs" else "learned"]()
    return BlipProjection(
        sorted(features),
        features=features,
        weights=blip_study._weights(cell.law),
        weights_kind="known",
        n_folds=folds,
        simultaneous=False,
        random_state=seed,
        **learners,
    ).fit(frame, **blip_study._columns(cell.law))


@few_folds_allowed()
def fit(cell: Cell, frame: pd.DataFrame, folds: int, seed: int, repeats: int = 1) -> Any:
    """One fit of ``cell`` at ``folds`` folds; ``seed`` draws the partition and seeds the learners."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if cell.estimator == "tmle":
            return _fit_point(cell, frame, folds, repeats, seed)
        if cell.estimator == "blip":
            if repeats != 1:
                raise ValueError("BlipProjection has no repeats")
            return _fit_blip(cell, frame, folds, seed)
        return _fit_sequential(cell, frame, folds, repeats, seed)


def realized_folds(result: Any) -> int:
    """The fold count the fit's outer split realized."""
    if hasattr(result, "single"):
        result = result.single()
    plan = getattr(result, "split_plan", None)
    if plan is not None:
        return int(plan.n_folds)
    folds = getattr(result, "folds", None)
    if folds is None:
        folds = result.repeats[0].folds
    return int(folds.n_folds)


def readings(cell: Cell, result: Any) -> list[dict[str, Any]]:
    """The shipped estimate, standard error and interval of every estimand of ``cell``.

    A withheld standard error or interval end reads ``nan``.  A table whose every standard error
    is withheld carries the plug-in columns in place of these three.
    """
    table = result.to_frame().set_index("estimand")
    if "plugin_std_err" in table:
        table = table.reindex(columns=table.columns.union(["std_err", "ci_lower", "ci_upper"]))
    out = []
    for name in truths(cell):
        row = table.loc[name]
        numbers = {
            key: pd.to_numeric(row[column], errors="coerce")
            for key, column in (
                ("psi", "psi"),
                ("se", "std_err"),
                ("lo", "ci_lower"),
                ("hi", "ci_upper"),
            )
        }
        out.append({"estimand": name, **{k: float(v) for k, v in numbers.items()}})
    return out


# --------------------------------------------------------------------- fit descriptives


def finite_shares(cell: Cell, result: Any, frame: pd.DataFrame) -> dict[str, float]:
    """The sparse-cell descriptives of a saturated fit on a finite two-node law.

    ``empty_share`` is the share of read predictions whose design cell holds no row in the
    training folds, where ``CellMeans`` returns the training mean.  ``truncated_share`` is the
    share of scored rows whose cumulative probability ``g_bounds`` moved, over regimens and nodes.
    """
    w, a1, c1, l2, a2, c2 = (
        np.nan_to_num(frame[c].to_numpy(float)).astype(int)
        for c in ("W", "A1", "C1", "L2", "A2", "C2")
    )
    folds = np.asarray(result.folds.assignment)
    every, at2 = np.ones(len(w), dtype=bool), c1 == 1
    history = w + 2 * a1 + 4 * l2
    known = cell.arm == "known"
    reads = [] if known else [
        (every, w, every, w),
        (every, w + 2 * a1, every, w + 2 * a1),
        (at2, history, at2, history),
        (at2, history + 8 * a2, at2, history + 8 * a2),
    ]  # fmt: skip
    for arm in (0, 1):
        scored = at2 if cell.estimator == "ipsi" else at2 & (a1 == arm)
        reads.append((at2 & (c2 == 1), history + 8 * a2, scored, history + 8 * arm))
        reads.append((at2, w + 2 * a1, every, w + 2 * arm))
    empty = total = 0
    for train_rows, train_code, read_rows, read_code in reads:
        for fold in np.unique(folds):
            seen = np.zeros(16, dtype=bool)
            seen[train_code[train_rows & (folds != fold)]] = True
            held = read_code[read_rows & (folds == fold)]
            empty += int((~seen[held]).sum())
            total += held.size
    moved = scored_rows = 0
    for part in result.fits.values():
        bounded = np.asarray(part.cumulative, dtype=float)
        raw = np.asarray(part.cumulative_unbounded, dtype=float)
        for step in part.steps:
            rows = np.asarray(step.at_risk, dtype=bool)
            column = step.time - 1
            same = np.isclose(bounded[rows, column], raw[rows, column], rtol=1e-12, atol=0.0)
            moved += int((~same).sum())
            scored_rows += int(rows.sum())
    return {"empty_share": empty / max(total, 1), "truncated_share": moved / max(scored_rows, 1)}


def _rms(found: Any, truth: Any) -> float:
    gap = np.asarray(found, dtype=float) - truth
    return float(np.sqrt(np.mean(gap[np.isfinite(gap)] ** 2)))


def nuisance_errors(cell: Cell, result: Any, frame: pd.DataFrame) -> dict[str, float]:
    """The root mean square errors of an adaptive fit's nuisances against the exact ones."""
    if cell.estimator == "blip":
        return blip_study.nuisance_errors(result, frame)
    if cell.estimator == "tmle":
        dgp = point_law(cell.law)
        w = frame[[c for c in frame.columns if c.startswith("W")]].to_numpy(float)
        nuisance = result.single().nuisance
        return {
            "rmse_g": _rms(nuisance.propensity.arm(1.0), dgp.propensity(w)),
            **{
                f"rmse_q{int(a)}": _rms(nuisance.outcome.arms[a], dgp.outcome_mean(w, a, None))
                for a in (0.0, 1.0)
            },
        }
    w1, w2, a1, l2, c1 = _values(frame, "W1", "W2", "A1", "L2", "C1")
    kept = c1 == 1.0
    mechanism = result.mechanism
    treated = [np.asarray(part, dtype=float)[:, 1] for part in mechanism.treatment_observed]
    retained = [np.asarray(part, dtype=float) for part in mechanism.censoring_observed]
    out = {
        "rmse_g1": _rms(treated[0], long_g1(w1, w2)),
        "rmse_c1": _rms(retained[0], long_c1(w1, a1)),
        "rmse_g2": _rms(treated[1][kept], long_g2(w2, a1, l2)[kept]),
        "rmse_c2": _rms(retained[1][kept], long_c2(l2)[kept]),
    }
    for label, part in result.fits.items():
        first, second = (next(s for s in part.steps if s.time == t) for t in (1, 2))
        if cell.estimator == "ipsi":
            plan: Plan = ("tilt", DELTA if label == "double" else 1.0)
            arms = (0.0, 1.0)
            q1 = np.column_stack([long_q1(w1, w2, np.full_like(w1, a), plan) for a in arms])
            q2 = np.column_stack([long_q2(w1, w2, l2, a1, a) for a in arms])
            out[f"rmse_q1_{label}"] = _rms(first.initial_by_arm, q1)
            out[f"rmse_q2_{label}"] = _rms(np.asarray(second.initial_by_arm)[kept], q2[kept])
        else:
            arm = int(label == "always")
            rows = np.asarray(second.at_risk, dtype=bool)
            q2 = long_q2(w1, w2, l2, float(arm), float(arm))
            out[f"rmse_q1_{label}"] = _rms(
                first.initial, long_q1(w1, w2, np.full_like(w1, arm), arm)
            )
            out[f"rmse_q2_{label}"] = _rms(np.asarray(second.initial)[rows], q2[rows])
    return out
