r"""The laws, fits, exact truths and deciding rows of ``working-model-few-events`` (X343).

``V`` is a thin feature: a *group* is 1 on :attr:`Law.thin` rows and 0 elsewhere, and a *dose* is uniform
on 0.9 to 1 in those rows and on 0 to :attr:`Law.low` in the others. ``X ~ N(0, 1)`` has no effect. The thin
rows are drawn apart from the outcome's noise. Unless a law below says otherwise, every treatment is a fair coin,
given to equal numbers of the thin rows at each node, and a fit declares that probability. *continuous* draws a uniform
dose. A hazard fit cannot declare a treatment at several nodes, so those fits and *confounded* estimate it.

At node ``t`` the outcome is 1 with probability ``p_t(v) = e_t + (g_t - e_t) v``, with ``(g_t, e_t)`` the
entries of :attr:`Law.risks`. A law with an effect has one such pair for each arm. A cost is that yes/no outcome times a
uniform amount of mean 1. These laws are linear in ``V`` at each node, so an end-of-study truth is read off the law, and a
survival truth is the least-squares slope of the risk under the law of ``V``, by exact quadrature.

* *score*: the high scores have one risk in each arm, and all others the risk of the rest, so the risk is a step in the
  score and the truth is the slope of its projection.
* *confounded*: ``L = 0.5 X + N(0, 1)``, ``logit P(A1) = 2 X``, ``logit P(A2) = 2 L + A1 - 0.5``, and the risk is
  ``0.02 exp(0.5 L)``. Nothing has an effect.
* *terms* and *average*: independent binary modifiers beside the regimen, one risk for every row. The modifiers of
  *average* enter centred, so the regimen's coefficient is the average effect.
* *nodes*: a hazard fit on many nodes whose treatment is kept with probability 0.98.
* *visits*: the survival law of :mod:`tests.studies.projection_thin_cells_law` with a log odds of
  :attr:`Law.shift` for ``V`` at every visit.

:func:`deciding_rows` names the sets of thin rows behind the estimate, from the sample alone. The rule under test is not read.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Final

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import CausalStudy, ConditionalContrast, PointTreatment
from cleverly.bases import Linear, Modifiers
from cleverly.effect_modification import EffectModification
from cleverly.estimators import TMLE
from cleverly.interventions import Incremental
from cleverly.learners import GLM
from cleverly.longitudinal import IPSI, LTMLE, SDR, BlipProjection, LongitudinalData
from cleverly.msm import MSM
from tests.studies import projection_thin_cells_law as thin_laws

N_FOLDS: Final[int] = 5
#: The doses that the continuous working model reads.
DOSE_RANGE: Final[tuple[float, float]] = (0.1, 0.9)
#: The prevalence of the modifiers of the average, and the chance that a held treatment is kept.
AVERAGED: Final[tuple[float, ...]] = (0.5, 0.3, 0.1)
KEPT_TREATMENT: Final[float] = 0.98
ODDS: Final[Mapping[str, float]] = {"low": 0.5, "high": 2.0}
REGIMENS: Final[Mapping[str, int]] = {"never": 0, "always": 1}

FAMILIES: Final[tuple[str, ...]] = (
    "ltmle", "sdr", "ipsi", "survival", "hazard", "causes", "blip", "point", "projection",
    "continuous", "score", "confounded", "terms", "average", "nodes", "visits",
)  # fmt: skip


@dataclass(frozen=True)
class Law:
    """What one fit set draws and fits.

    Parameters
    ----------
    family : str
        One of :data:`FAMILIES`.
    n : int
        The rows of a sample.
    thin : int
        The rows of the group, or with a high dose.
    risks : tuple of (float, float)
        The risk in the group, or at dose 1, and elsewhere, or at dose 0: one pair for each node, for each
        cause, or for each arm of a law with an effect.
    low : float or None
        The top of the other doses, ``None`` for a group.
    cost : float or None
        The half-width of the amount of a cost, ``None`` for a yes/no outcome.
    clustered, weighted : bool
        Whether pairs of rows share half of the variance behind their outcomes, and whether the rows carry
        lognormal weights of log SD 0.5.
    prevalence : float
        The prevalence of the binary modifiers.
    terms : int
        The number of those modifiers.
    nodes : int
        The nodes of a long hazard fit.
    shift : float
        The log odds of ``V`` at every visit of the four-visit law.
    """

    family: str
    n: int = 1_000
    thin: int = 0
    risks: tuple[tuple[float, float], ...] = ()
    low: float | None = None
    cost: float | None = None
    clustered: bool = False
    weighted: bool = False
    prevalence: float = 0.0
    terms: int = 0
    nodes: int = 2
    shift: float = 0.0


# ---- the draws -----------------------------------------------------------------------------------


def _feature(law: Law, rng: np.random.Generator) -> np.ndarray:
    if law.low is None:
        return (np.arange(law.n) < law.thin).astype(float)
    high = rng.uniform(0.9, 1.0, law.thin)
    return np.concatenate([high, rng.uniform(0.0, law.low, law.n - law.thin)])


def _treatment(law: Law, rng: np.random.Generator) -> np.ndarray:
    """A fair coin, in equal numbers within the thin rows, which come first."""
    a = (rng.random(law.n) < 0.5).astype(float)
    a[: law.thin] = rng.permutation(np.arange(law.thin) % 2)
    return a


def _risk(pair: tuple[float, float], v: Any) -> Any:
    inside, elsewhere = pair
    return elsewhere + (inside - elsewhere) * v


def _event(law: Law, rng: np.random.Generator, risk: np.ndarray) -> np.ndarray:
    if not law.clustered:
        return (rng.random(law.n) < risk).astype(float)
    shared = np.repeat(rng.normal(size=law.n // 2), 2)
    own = rng.normal(size=law.n)
    return (np.sqrt(0.5) * (shared + own) < norm.ppf(risk)).astype(float)


def draw(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """One sample of the law. The thin rows come first."""
    return _DRAWS[law.family](law, rng)


def _end_of_study(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    v, x = _feature(law, rng), rng.normal(size=law.n)
    a1, a2 = _treatment(law, rng), _treatment(law, rng)
    risk = _risk(law.risks[0], v)
    if len(law.risks) == 2:
        risk = np.where(a2 == 1.0, _risk(law.risks[1], v), risk)
    y = _event(law, rng, risk)
    if law.cost is not None:
        y = y * rng.uniform(1.0 - law.cost, 1.0 + law.cost, law.n)
    return pd.DataFrame({"V": v, "X": x, "A1": a1, "A2": a2, "Y": y})


def _two_nodes(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    v, x = _feature(law, rng), rng.normal(size=law.n)
    a1, a2 = _treatment(law, rng), _treatment(law, rng)
    y1 = _event(law, rng, _risk(law.risks[0], v))
    y2 = _event(law, rng, _risk(law.risks[1], v))
    gone = y1 == 1.0
    a2[gone] = y2[gone] = np.nan
    return pd.DataFrame({"V": v, "X": x, "A1": a1, "A2": a2, "Y1": y1, "Y2": y2})


def _two_causes(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    v, x = _feature(law, rng), rng.normal(size=law.n)
    frame = pd.DataFrame({"V": v, "X": x})
    first, second = (_risk(pair, v) for pair in law.risks)
    at_risk = np.ones(law.n, dtype=bool)
    for node in (1, 2):
        u = rng.random(law.n)
        own, other = u < first, (u >= first) & (u < first + second)
        frame[f"A{node}"] = np.where(at_risk, _treatment(law, rng), np.nan)
        frame[f"R{node}"] = np.where(at_risk, own, np.nan)
        frame[f"D{node}"] = np.where(at_risk, other, np.nan)
        at_risk &= ~(own | other)
    return frame


def _point_treatment(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    v, x, a = _feature(law, rng), rng.normal(size=law.n), _treatment(law, rng)
    risk = np.where(a == 1.0, _risk(law.risks[-1], v), _risk(law.risks[0], v))
    frame = pd.DataFrame({"V": v, "X": x, "A": a, "Y": _event(law, rng, risk), "half": 0.5})
    if law.clustered:
        frame["id"] = np.arange(law.n) // 2
    if law.weighted:
        frame["weight"] = rng.lognormal(0.0, 0.5, law.n)
    return frame


def _score(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    """The high scores have the two risks of the law, by arm, and all others the third."""
    v, a = _feature(law, rng), _treatment(law, rng)
    inside = np.where(a == 1.0, law.risks[1][0], law.risks[0][0])
    risk = np.where(np.arange(law.n) < law.thin, inside, law.risks[0][1])
    return pd.DataFrame({"V": v, "A": a, "Y": _event(law, rng, risk), "S": v, "half": 0.5})


def _continuous(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    v, x = _feature(law, rng), rng.normal(size=law.n)
    y = _event(law, rng, _risk(law.risks[0], v))
    return pd.DataFrame({"V": v, "X": x, "A": rng.random(law.n), "Y": y})


def _confounded(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    x, noise = rng.normal(size=(2, law.n))
    history = 0.5 * x + noise
    a1 = (rng.random(law.n) < expit(2.0 * x)).astype(float)
    a2 = (rng.random(law.n) < expit(2.0 * history + a1 - 0.5)).astype(float)
    v = (rng.random(law.n) < law.prevalence).astype(float)
    y = (rng.random(law.n) < np.minimum(0.02 * np.exp(0.5 * history), 1.0)).astype(float)
    return pd.DataFrame({"V": v, "X": x, "A1": a1, "L": history, "A2": a2, "Y": y})


def modifiers(law: Law) -> dict[str, float]:
    """The binary modifiers of a law with many terms, with their prevalence."""
    chance = AVERAGED if law.family == "average" else (law.prevalence,) * law.terms
    return {f"B{j}": share for j, share in enumerate(chance, start=1)}


def _many_terms(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    frame = {
        name: (rng.random(law.n) < share).astype(float) for name, share in modifiers(law).items()
    }
    a1, a2 = (rng.random((2, law.n)) < 0.5).astype(float)
    y = (rng.random(law.n) < law.risks[0][1]).astype(float)
    return pd.DataFrame(frame | {"A1": a1, "A2": a2, "Y": y})


def _many_nodes(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    frame: dict[str, Any] = {
        "V": (rng.random(law.n) < law.prevalence).astype(float),
        "X": rng.normal(size=law.n),
    }
    a = (rng.random(law.n) < 0.5).astype(float)
    at_risk = np.ones(law.n, dtype=bool)
    for node in range(1, law.nodes + 1):
        if node > 1:
            a = np.where(rng.random(law.n) < KEPT_TREATMENT, a, 1.0 - a)
        y = rng.random(law.n) < law.risks[0][1]
        frame[f"A{node}"] = np.where(at_risk, a, np.nan)
        frame[f"Y{node}"] = np.where(at_risk, y, np.nan)
        at_risk = at_risk & ~y
    return pd.DataFrame(frame)


def _visit_hazard(law: Law, visit: int, w: Any, a: Any, v: Any) -> Any:
    return expit(-1.6 + 0.1 * visit + 0.5 * w - 0.4 * a + 0.5 * a * w + law.shift * v)


def _visits(law: Law, rng: np.random.Generator) -> pd.DataFrame:
    n, visits, treated = law.n, thin_laws.VISITS, thin_laws.TREATED
    w, v = rng.normal(size=n), np.zeros(n)
    v[rng.permutation(n)[: law.thin]] = 1.0
    a = (rng.random(n) < treated).astype(float)
    time, event, at_risk = np.full(n, float(visits)), np.zeros(n, int), np.ones(n, bool)
    for visit in range(1, visits + 1):
        now = at_risk & (rng.random(n) < _visit_hazard(law, visit, w, a, v))
        time[now], event[now] = visit, 1
        at_risk &= ~now
    return pd.DataFrame(
        {"W": w, "V": v, "A": a, "time": time, "event": event, "p0": 1 - treated, "p1": treated}
    )


_DRAWS: Final[Mapping[str, Callable[[Law, np.random.Generator], pd.DataFrame]]] = {
    "ltmle": _end_of_study,
    "sdr": _end_of_study,
    "ipsi": _end_of_study,
    "blip": _end_of_study,
    "survival": _two_nodes,
    "hazard": _two_nodes,
    "causes": _two_causes,
    "point": _point_treatment,
    "projection": _point_treatment,
    "score": _score,
    "continuous": _continuous,
    "confounded": _confounded,
    "terms": _many_terms,
    "average": _many_terms,
    "nodes": _many_nodes,
    "visits": _visits,
}


# ---- the fits ------------------------------------------------------------------------------------


def _logistic() -> LogisticRegression:
    return LogisticRegression(C=1e6, max_iter=500)


def _on(label: Any) -> float:
    return float(str(label) in ("always", "high"))


def _regimen_model(columns: Mapping[str, float], products: bool = False) -> MSM:
    """1, the regimen and the modifiers, each less its centre, and their products with the regimen."""

    def design(label: Any, horizon: Any, history: Any) -> np.ndarray:
        values = [np.asarray(history[name], dtype=float) - at for name, at in columns.items()]
        on, one = _on(label), np.ones(values[0].size)
        extra = [on * value for value in values] if products else []
        return np.column_stack([one, on * one, *values, *extra])

    terms = ("1", "d", *columns, *(f"d:{name}" for name in columns if products))
    return MSM(design=design, terms=terms, design_kind="known", link="identity")


def _sequential(law: Law, frame: pd.DataFrame) -> Any:
    """The longitudinal fits that are no hazard fit."""
    family = law.family
    many = family in ("terms", "average")
    columns = modifiers(law) if many else {"V": 0.0, "X": 0.0}
    settings: dict[str, Any] = {
        "outcome_learner": _logistic() if family in ("survival", "blip") else LinearRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": GLM(),
        "n_folds": N_FOLDS,
        "random_state": 1,
        "simultaneous": False,
    }
    if law.cost is not None:
        settings |= {"outcome_learner": LinearRegression(), "q_bounds": (0.0, 2.0)}
    roles: dict[str, Any] = {
        "outcome": ["Y1", "Y2"] if family == "survival" else "Y",
        "treatment": ["A1", "A2"],
        "baseline": list(columns),
    }
    if family == "confounded":
        roles["time_varying"] = [[], ["L"]]
    else:
        roles["treatment_probabilities"] = np.where(frame[["A1", "A2"]].isna(), np.nan, 0.5)
    if family == "survival":
        settings["horizons"] = [2]
    if family == "blip":
        return BlipProjection([2], features={2: ["V", "X"]}, **settings).fit(frame, **roles)
    centres = columns if family == "average" else dict.fromkeys(columns, 0.0)
    if not many:
        centres = {"V": 0.0}
    settings["msm"] = _regimen_model(centres, products=family == "average")
    if family == "ipsi":
        tilts = {name: Incremental(odds) for name, odds in ODDS.items()}
        return IPSI(tilts, **settings).fit(frame, **roles)
    engine = SDR if family == "sdr" else LTMLE
    return engine(dict(REGIMENS), **settings).fit(frame, **roles)


def _hazard_walk(law: Law, frame: pd.DataFrame) -> Any:
    nodes = range(1, law.nodes + 1)
    outcome: Any = [f"Y{node}" for node in nodes]
    if law.family == "causes":
        outcome = {cause: [f"{cause}{node}" for node in nodes] for cause in ("R", "D")}
    return LTMLE(
        dict(REGIMENS),
        outcome_learner=_logistic(),
        treatment_learner=_logistic(),
        n_folds=1,
        random_state=1,
        simultaneous=False,
        survival_model="hazard",
        targeting="one_step",
        tol=1e-3,
        horizons=[law.nodes],
        msm=_regimen_model({"V": 0.0}),
    ).fit(
        frame,
        outcome=outcome,
        treatment=[f"A{node}" for node in nodes],
        baseline=["V", "X"],
    )


_HALF: Final[Mapping[int, str]] = {0: "half", 1: "half"}


def _point_fit(law: Law, frame: pd.DataFrame) -> Any:
    settings: dict[str, Any] = {
        "outcome_learner": _logistic(),
        "treatment_learner": GLM(),
        "n_folds": N_FOLDS,
        "random_state": 1,
        "simultaneous": False,
    }
    roles: dict[str, Any] = {}
    if law.family == "projection":
        names = ["V", "X"]
        settings["effect_modification"] = EffectModification(
            Linear(names), Modifiers(names), "difference"
        )
        settings["outcome_by_arm"] = True
    elif law.family == "point":
        settings["msm"] = MSM.linear(modifiers=("V", "X"), interaction=False)
    else:
        settings["msm"] = MSM.linear(doses=DOSE_RANGE, modifiers=("V",), interaction=False)
        roles["treatment_kind"] = "continuous"
    if law.family != "continuous":
        roles["treatment_probabilities"] = _HALF
    if law.clustered:
        roles["id"] = "id"
    if law.weighted:
        roles |= {"weights": "weight", "mechanism_law": "target"}
    fitted = TMLE(**settings).fit(frame, outcome="Y", treatment="A", covariates=["V", "X"], **roles)
    return fitted.single()


def _assessment(law: Law, frame: pd.DataFrame) -> Any:
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("V",), treatment_probabilities=_HALF
        ),
    )
    effect = study.identify(
        ConditionalContrast(Modifiers(["V"]), scale="difference", model=Linear(["V"]))
    )
    return effect.assess_score(
        "S",
        computed_from=["V"],
        score_kind="external",
        scale="difference",
        outcome_learner=_logistic(),
        treatment_learner=GLM(),
        n_folds=N_FOLDS,
        random_state=1,
    )


def _four_visits(law: Law, frame: pd.DataFrame) -> Any:
    data = LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=["W", "V"],
        grid=tuple(float(visit) for visit in range(1, thin_laws.VISITS + 1)),
        treatment_probabilities={0.0: "p0", 1.0: "p1"},
    )
    # Each visit regresses on (W, V, A) and the product of W and A, the terms of the law.
    return LTMLE(
        {"a1": 1, "a0": 0},
        n_folds=1,
        simultaneous=False,
        survival_model="hazard",
        targeting="one_step",
        msm=thin_laws.survival_model(),
        random_state=0,
        outcome_learner=thin_laws.TermsClassifier({3: ((0, 2),)}),
        treatment_learner=GLM(),
        censoring_learner=GLM(),
    ).fit(data)


def fit(law: Law, frame: pd.DataFrame) -> Any:
    """The declared fit of one sample, with its warnings raised to the caller."""
    if law.family in ("hazard", "causes", "nodes"):
        return _hazard_walk(law, frame)
    if law.family == "visits":
        return _four_visits(law, frame)
    if law.family == "score":
        return _assessment(law, frame)
    if law.family in ("point", "projection", "continuous"):
        return _point_fit(law, frame)
    return _sequential(law, frame)


#: The study's short names of a fit's estimates, in the library's order.
_NAMES: Final[Mapping[str, tuple[str, ...]]] = {
    "blip": ("one", "V", "X"),
    "projection": ("one", "V", "X"),
    "point": ("one", "d", "V", "X"),
    "visits": ("one", "a", "t", "V", "a_V"),
}


def estimates(law: Law, result: Any) -> dict[str, Any]:
    """The estimates that the study reads, by its short names."""
    own = dict(result.estimates)
    if law.family == "score":
        return {"one": own["calibration[(intercept)]"], "V": own["calibration[S]"]}
    if law.family == "causes":
        group = ["msm_regimen[V, R]", "msm_regimen[V, D]"]
        apart = result.contrast(
            lambda value: float(value[0] - value[1]),
            group,
            gradient=lambda value: np.array([1.0, -1.0]),
        )
        return {"one": own["msm_regimen[1, R]"], "V_R": own[group[0]], "V_apart": apart}
    if law.family in ("terms", "average"):
        short: tuple[str, ...] = ("one", "d", *modifiers(law))
        return dict(zip(short, own.values(), strict=False))
    return dict(zip(_NAMES.get(law.family, ("one", "d", "V")), own.values(), strict=True))


# ---- the exact truths ----------------------------------------------------------------------------


def _law_of_v(law: Law) -> tuple[np.ndarray, np.ndarray]:
    """Points and masses that integrate a polynomial in ``V`` exactly under its law."""
    share = law.thin / law.n
    if law.low is None:
        return np.array([1.0, 0.0]), np.array([share, 1.0 - share])
    points, mass = np.polynomial.legendre.leggauss(8)
    high = 0.95 + 0.05 * points
    other = 0.5 * law.low * (1.0 + points)
    half = mass / 2.0
    return np.concatenate([high, other]), np.concatenate([share * half, (1.0 - share) * half])


def _line(law: Law, value: Callable[[np.ndarray], np.ndarray]) -> tuple[float, float]:
    """The least-squares intercept and slope of a function of ``V``."""
    v, mass = _law_of_v(law)
    phi = np.column_stack([np.ones(v.size), v])
    beta = np.linalg.solve(phi.T @ (phi * mass[:, None]), phi.T @ (mass * value(v)))
    return float(beta[0]), float(beta[1])


def _cumulative(law: Law) -> Callable[[np.ndarray], np.ndarray]:
    first, second = law.risks
    return lambda v: 1.0 - (1.0 - _risk(first, v)) * (1.0 - _risk(second, v))


def _cause_risk(law: Law, cause: int) -> Callable[[np.ndarray], np.ndarray]:
    def value(v: np.ndarray) -> np.ndarray:
        own = _risk(law.risks[cause], v)
        stays = 1.0 - _risk(law.risks[0], v) - _risk(law.risks[1], v)
        return np.asarray(own * (1.0 + stays))

    return value


def _visit_truths(law: Law) -> dict[str, float]:
    """The logit projection of the risks by arm, visit and group: five coefficients."""
    w, mass = thin_laws._normal()
    share = law.thin / law.n
    rows, level, weight = [], [], []
    for a in (0, 1):
        for v, own in ((0, 1.0 - share), (1, share)):
            at_risk = np.ones(w.size)
            for visit in range(1, thin_laws.VISITS + 1):
                at_risk = at_risk * (1.0 - _visit_hazard(law, visit, w, a, v))
                rows.append([1.0, a, visit, v, a * v])
                level.append(1.0 - float(mass @ at_risk))
                weight.append(own)
    phi, target, h = np.array(rows), np.array(level), np.array(weight)
    beta = np.zeros(5)
    for _ in range(100):
        mean = expit(phi @ beta)
        slope = phi.T @ (phi * (h * mean * (1.0 - mean))[:, None])
        step = np.linalg.solve(slope, phi.T @ (h * (target - mean)))
        beta = beta + step
        if np.max(np.abs(step)) < 1e-13:
            break
    return dict(zip(_NAMES["visits"], map(float, beta), strict=True))


@functools.cache
def truths(law: Law) -> Mapping[str, float]:
    """The truth of each estimate that the study reads."""
    family = law.family
    if family == "visits":
        return _visit_truths(law)
    if family in ("survival", "hazard"):
        one, slope = _line(law, _cumulative(law))
        return {"one": one, "d": 0.0, "V": slope}
    if family == "causes":
        (one, first), (_, second) = (_line(law, _cause_risk(law, j)) for j in (0, 1))
        return {"one": one, "V_R": first, "V_apart": first - second}
    if family == "nodes":
        risk = 1.0 - (1.0 - law.risks[0][1]) ** law.nodes
        return {"one": risk, "d": 0.0, "V": 0.0}
    if family == "confounded":
        # E[exp(0.5 L)] with L ~ N(0, 1.25). The cap at 1 is 7.8 / 1.118 standard deviations away.
        return {"one": 0.02 * float(np.exp(0.125 * 1.25)), "d": 0.0, "V": 0.0}
    if family in ("terms", "average"):
        return {"one": law.risks[0][1], "d": 0.0} | dict.fromkeys(modifiers(law), 0.0)
    if family == "score":
        rise = law.risks[1][0] - law.risks[0][0]
        one, slope = _line(law, lambda value: rise * (value > 0.5))
        return {"one": one, "V": slope}
    inside, elsewhere = law.risks[0]
    if family in ("blip", "projection"):
        inside1, elsewhere1 = law.risks[1]
        return {
            "one": elsewhere1 - elsewhere,
            "V": (inside1 - elsewhere1) - (inside - elsewhere),
            "X": 0.0,
        }
    own = {"one": elsewhere, "d": 0.0, "V": inside - elsewhere}
    return own | {"X": 0.0} if family == "point" else own


# ---- the deciding rows ---------------------------------------------------------------------------


def _one_value(frame: pd.DataFrame, rows: np.ndarray, column: str) -> bool:
    values = frame[column].to_numpy()[rows]
    return bool(values.size) and bool(np.ptp(values) == 0.0)


def deciding_rows(law: Law, frame: pd.DataFrame) -> list[tuple[np.ndarray, str]]:
    """The sets of thin rows that decide the estimate, each with the column of its outcome.

    One set for each node, or cause, or arm, as the plan of the study declares them, and none for a law
    whose estimate no thin row decides or whose node sets the plan does not declare.
    """
    if law.thin == 0 or law.family == "visits":
        return []
    high = np.arange(law.n) < law.thin
    if law.family == "ipsi":
        return [(high, "Y")]
    if law.family in ("projection", "score"):
        a = frame["A"].to_numpy()
        return [(high & (a == arm), "Y") for arm in (0.0, 1.0)]
    if law.family == "blip":
        a = frame["A2"].to_numpy()
        return [(high & (a == arm), "Y") for arm in (0.0, 1.0)]
    if law.family == "continuous":
        a = frame["A"].to_numpy()
        return [(high & (a >= DOSE_RANGE[0]) & (a <= DOSE_RANGE[1]), "Y")]
    if law.family == "point":
        return [(high, "Y")]
    follows = high & (frame["A1"].to_numpy() == frame["A2"].to_numpy())
    if law.family in ("ltmle", "sdr"):
        return [(follows, "Y")]
    causes = ("Y",) if law.family in ("survival", "hazard") else ("R", "D")
    # Every row follows a regimen at node 1. A row whose event came first has no treatment at node 2.
    return [(rows, f"{c}{node}") for node, rows in ((1, high), (2, follows)) for c in causes]


SILENT, EITHER, VARIES = "silent", "either", "varies"


def classify(law: Law, frame: pd.DataFrame) -> str:
    """Whether the deciding rows of a sample show no variation in one of their sets.

    ``either`` is an ``IPSI`` sample whose thin rows vary while those on mixed treatment paths, which have
    the larger loading, do not.
    """
    if any(_one_value(frame, *item) for item in deciding_rows(law, frame)):
        return SILENT
    if law.family == "ipsi":
        mixed = (np.arange(law.n) < law.thin) & (frame["A1"] != frame["A2"]).to_numpy()
        if _one_value(frame, mixed, "Y"):
            return EITHER
    return VARIES
