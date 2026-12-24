r"""The laws, learners and fits of the ``in-sample-design-width-longitudinal`` study (X237).

Each node regression of a longitudinal fit sees only the rows that followed the plan and stayed
observed. With ``d`` columns on ``m`` effective rows its training residuals shrink, and the losses
add over the nodes to at most ``d / m`` of the last one
(``docs/technical-reference/inference.md``). Support stops at .02 column per row, per person or
per cluster, at one column per 12.5 effective events of a target that is an event, and at .20
column per cluster when the followers' shares do not differ between clusters.

A :class:`Design` is one law, size, width and method. :data:`AT_LIMIT` holds the designs at the
widest width that keeps its label, :data:`PAST_LIMIT` the designs beyond it, and
:data:`TWINS` the same laws at one to four columns.

The covariates at the first visit are ``W ~ N(0, I_p)`` and those of a later visit are
``L_t ~ N(0, I_q)``, all independent. With ``S = sum(W) / sqrt(p)`` and
``V_t = sum(L_t) / sqrt(q)``, the outcome index ``Z`` is the scaled sum of ``S`` and every
``V_t``, so it is standard normal at any width and a law's truth does not move with the width.

================  ================================================================================
outcome           one draw, with ``k`` the number of treated visits
================  ================================================================================
``binary``        ``Y ~ B(expit(b + s Z + .4 k))`` after the last visit
``bounded``       ``Y ~ Beta`` with mean ``expit(-2.5 + Z + .4 k)`` and precision 4, in [0, 1]
``survival``      an event at each visit with probability ``expit(b + .7 S + .5 V_t - .4 A_t)``
``competing``     the event of cause ``one`` first, then of cause ``two`` with probability
                  ``expit(b + .3 + .5 S)`` among the rest
``persistent``    10% of people hold a state with risk .93, 2% one with risk .5, others risk .004
``stratum``       5% of people have risk near .6 and weight 5, others risk near .01
``marker``        a rare binary covariate at visit 2 that adds 1.5 to the index
================  ================================================================================

``A_t ~ B(expit(c (S + V_t)))``, with ``c = 0`` in a randomized law.
"""

from __future__ import annotations

import functools
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.interventions import Incremental, Shift, Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import (
    IPSI,
    LTMLE,
    SDR,
    DynamicRegimen,
    ParametricGFormula,
    SequentialGComputation,
)
from cleverly.msm import MSM

#: The coefficient of each treated visit in the index of an outcome after the last visit.
EFFECT = 0.4
#: The coefficients of ``S``, ``V_t`` and ``A_t`` in the hazard index.
HAZARD_S, HAZARD_V, HAZARD_A = 0.7, 0.5, -0.4
#: The precision of the ``bounded`` outcome, and the intercept of its mean.
PRECISION, BOUNDED_INTERCEPT = 4.0, -2.5
#: The SD of the log weight that gives a Kish size of ``.8 n`` in the limit.
LOG_WEIGHT_SD = float(np.sqrt(np.log(1.25)))
#: The ``persistent`` law: the share and the risk of each state.
STATES = ((0.10, 0.93), (0.02, 0.50), (0.88, 0.004))
#: The ``stratum`` law: the share, the weight and the risks at no treated visit.
STRATUM_SHARE, STRATUM_WEIGHT, STRATUM_RISK, OTHER_RISK = 0.05, 5.0, 0.6, 0.01
#: The ``marker`` law: the prevalence of the covariate and its coefficient.
MARKER_SHARE, MARKER_EFFECT = 0.02, 1.5
#: The treatment probabilities of the two stochastic plans.
POLICY_SHARES = {"often": 0.7, "seldom": 0.3}
#: The odds ratio of the incremental plan.
ODDS = 3.0
#: The shift of a dose that is uniform on [0, 1], which leaves a dose above ``1 - SHIFT``.
SHIFT = 0.2


@dataclass(frozen=True)
class Design:
    """One law, size, width and method.

    Parameters
    ----------
    method : str
        ``"ltmle"``, ``"sdr"``, ``"ipsi"``, ``"gcomp"`` or ``"gformula"``.
    units : int
        The people, or the clusters of a clustered law.
    baseline : int
        The columns of ``W``.
    columns : int
        The columns that the governing ratio reads.
    unit : str
        The unit of the governing ratio.
    visits : int
        The visits.
    varying : int
        The columns of ``L_t`` at each visit after the first.
    outcome : str
        An outcome of the module's table.
    plans : str
        ``"static"``, ``"policy"``, ``"tilt"``, ``"shift"`` or ``"msm"``.
    model : str
        How a survival outcome is modelled: ``"means"``, ``"iterative"``, ``"one_step"`` or
        ``"pooled"``.
    held : bool
        Whether the treatment is assigned once.
    confounding : float
        The coefficient ``c`` of the treatment model.
    keep : float
        The probability of staying observed at each visit.
    intercept, spread : float
        The outcome index's intercept and SD.
    weighted : bool
        Whether the rows carry lognormal weights.
    clusters : str or None
        ``"by_row"``, ``"whole"`` or ``"closing"``, where half of the sites close at the last
        visit.
    size : int
        The rows of a cluster.
    early : bool
        Whether the fit reports the first visit's horizon too, and the design reads that one.
    learner, pseudo : str
        ``"main"`` terms, or ``"products"`` of two columns, or their ``"quadratic"``.
    """

    method: str
    units: int
    baseline: int
    columns: int
    unit: str
    visits: int = 2
    varying: int = 0
    outcome: str = "binary"
    plans: str = "static"
    model: str = "means"
    held: bool = False
    confounding: float = 0.0
    keep: float = 1.0
    intercept: float = -0.5
    spread: float = 1.0
    weighted: bool = False
    clusters: str | None = None
    size: int = 1
    early: bool = False
    learner: str = "main"
    pseudo: str = "main"

    @property
    def rows(self) -> int:
        """The people of one draw."""
        return self.units * self.size

    @property
    def timed(self) -> bool:
        """Whether the outcome is an event at some visit."""
        return self.outcome in ("survival", "competing")


# --------------------------------------------------------------------------------- the truths

_NODES, _WEIGHTS = np.polynomial.hermite_e.hermegauss(80)
_WEIGHTS = _WEIGHTS / _WEIGHTS.sum()


def gaussian_mean(values: Any) -> Any:
    """``E f(Z)`` for a standard normal ``Z``, from ``f`` on the last axis at the nodes."""
    return np.asarray(values) @ _WEIGHTS


def _risk(design: Design, treated: float) -> float:
    """The risk after the last visit with a total exposure of ``treated`` visits."""
    lift = EFFECT * treated
    if design.outcome == "persistent":
        return float(sum(share * expit(logit(risk) + lift) for share, risk in STATES))
    if design.outcome == "stratum":
        mass = np.array([STRATUM_SHARE * STRATUM_WEIGHT, 1.0 - STRATUM_SHARE])
        risks = expit(logit(np.array([STRATUM_RISK, OTHER_RISK])) + lift)
        return float(mass @ risks / mass.sum())
    if design.outcome == "bounded":
        return float(gaussian_mean(expit(BOUNDED_INTERCEPT + _NODES + lift)))
    index = design.intercept + design.spread * _NODES + lift
    if design.outcome == "marker":
        return float(
            MARKER_SHARE * gaussian_mean(expit(index + MARKER_EFFECT))
            + (1.0 - MARKER_SHARE) * gaussian_mean(expit(index))
        )
    return float(gaussian_mean(expit(index)))


def _cumulative(design: Design, arm: int) -> float:
    """The risk of the first cause by the last visit with every treatment set to ``arm``."""
    index = design.intercept + HAZARD_S * _NODES + HAZARD_A * arm
    first = expit(index)
    if design.varying:
        # The covariates of a later visit are independent of the past, so the chance of an
        # event there is a mean over them given S.
        first_later = gaussian_mean(expit(index[:, None] + HAZARD_V * _NODES[None, :]))
    else:
        first_later = first
    second = np.zeros_like(first)
    if design.outcome == "competing":
        second = expit(design.intercept + 0.3 + 0.5 * _NODES)
    free, risk = np.ones_like(first), np.zeros_like(first)
    for visit in range(1 if design.early else design.visits):
        now = first if visit == 0 else first_later
        risk = risk + free * now
        free = free * (1.0 - now) * (1.0 - second)
    return float(gaussian_mean(risk))


def _binomial(design: Design, share: float) -> float:
    """The mean with each visit treated independently with probability ``share``."""
    total = design.visits
    return float(
        sum(
            _choose(total, k) * share**k * (1.0 - share) ** (total - k) * _risk(design, k)
            for k in range(total + 1)
        )
    )


def _choose(total: int, count: int) -> float:
    from math import comb

    return float(comb(total, count))


def _shifted(design: Design, moved: bool) -> float:
    """The mean under two doses uniform on [0, 1], each shifted where the cap allows."""
    nodes, weights = np.polynomial.legendre.leggauss(20)
    dose = (nodes + 1.0) / 2.0
    pieces = [
        (width * dose + start, width * weights / 2.0)
        for start, width in ((0.0, 1.0 - SHIFT), (1.0 - SHIFT, SHIFT))
    ]
    doses = np.concatenate([part for part, _ in pieces])
    mass = np.concatenate([part for _, part in pieces])
    if moved:
        doses = np.where(doses <= 1.0 - SHIFT, doses + SHIFT, doses)
    return float(
        sum(
            a * b * _risk(design, first + second)
            for first, a in zip(doses, mass, strict=True)
            for second, b in zip(doses, mass, strict=True)
        )
    )


@functools.cache
def levels(design: Design) -> tuple[float, float]:
    """The means under the plan of interest and under its reference."""
    if design.plans == "policy":
        return _binomial(design, POLICY_SHARES["often"]), _binomial(design, POLICY_SHARES["seldom"])
    if design.plans == "tilt":
        return _binomial(design, ODDS / (1.0 + ODDS)), _binomial(design, 0.5)
    if design.plans == "shift":
        return _shifted(design, True), _shifted(design, False)
    if design.plans == "msm":
        means = np.array([_risk(design, k) for k in (0, 1, 1, 2)])
        slope = np.array([-1.0, 0.0, 0.0, 1.0]) @ means / 2.0
        return float(means.mean() - slope), float(slope)
    if design.timed:
        return _cumulative(design, 1), _cumulative(design, 0)
    return _risk(design, design.visits), _risk(design, 0)


def truth(design: Design) -> float:
    """The contrast that a design reads, or the slope of its working model."""
    one, two = levels(design)
    return two if design.plans == "msm" else one - two


# ---------------------------------------------------------------------------------- the draws


def _names(stem: str, count: int) -> list[str]:
    return [f"{stem}{j}" for j in range(count)]


def draw(design: Design, seed: int) -> pd.DataFrame:
    """One sample of a design."""
    rng = np.random.default_rng(seed)
    n, p, q = design.rows, design.baseline, design.varying
    codes = np.repeat(np.arange(design.units), design.size)
    w = rng.normal(size=(design.units if design.clusters else n, p))
    w = w[codes] if design.clusters else w
    columns: dict[str, np.ndarray] = {}
    risk_of_state: np.ndarray | None = None
    if design.outcome in ("persistent", "stratum"):
        # The states are the first columns of W, as indicators.
        state = rng.random(n)
        if design.outcome == "persistent":
            shares = np.cumsum([share for share, _ in STATES])
            which = np.searchsorted(shares, state, side="right").clip(max=2)
            w[:, 0], w[:, 1] = which == 0, which == 1
            risk_of_state = np.array([risk for _, risk in STATES])[which]
        else:
            w[:, 0] = state < STRATUM_SHARE
            risk_of_state = np.where(w[:, 0] == 1.0, STRATUM_RISK, OTHER_RISK)
    columns |= {name: w[:, j] for j, name in enumerate(_names("W", p))}
    s = w.sum(axis=1) / np.sqrt(p)
    blocks = design.visits - 1 if q else 0
    share = 1.0 / np.sqrt(1.0 + blocks)
    index = share * s
    here = np.ones(n, dtype=bool)
    exposure = np.zeros(n)
    treatment = np.zeros(n)
    for t in range(1, design.visits + 1):
        v = np.zeros(n)
        if t > 1 and q:
            latest = rng.normal(size=(n, q))
            v = latest.sum(axis=1) / np.sqrt(q)
            columns |= {f"L{t}_{j}": np.where(here, latest[:, j], np.nan) for j in range(q)}
            index = index + share * v
        if t > 1 and design.outcome == "marker":
            marker = (rng.random(n) < MARKER_SHARE).astype(float)
            columns["M2"] = marker
            index = index + MARKER_EFFECT * marker / design.spread
        if t == 1 or not design.held:
            treatment = _assign(design, rng, s + v, codes)
            columns[f"A{t}"] = np.where(here, treatment, np.nan)
        exposure = exposure + treatment
        if design.keep < 1.0 or design.clusters == "closing" or design.timed:
            stays = rng.random(n) < design.keep
            if design.clusters == "closing" and t == design.visits:
                stays = stays & (codes % 2 == 0)
            columns[f"C{t}"] = np.where(here, stays.astype(float), np.nan)
            here = here & stays
        if design.timed:
            hazard = expit(design.intercept + HAZARD_S * s + HAZARD_V * v + HAZARD_A * treatment)
            first = here & (rng.random(n) < hazard)
            columns[f"Y{t}"] = np.where(here, first.astype(float), np.nan)
            other = np.zeros(n, dtype=bool)
            if design.outcome == "competing":
                chance = expit(design.intercept + 0.3 + 0.5 * s)
                other = here & ~first & (rng.random(n) < chance)
                columns[f"D{t}"] = np.where(here, other.astype(float), np.nan)
            here = here & ~first & ~other
    if not design.timed:
        columns["Y"] = np.where(
            here, _outcome(design, rng, index, exposure, risk_of_state, codes), np.nan
        )
    if design.weighted:
        weight = np.exp(LOG_WEIGHT_SD * rng.normal(size=n))
        columns["weight"] = weight / weight.mean()
    if design.outcome == "stratum":
        columns["weight"] = np.where(w[:, 0] == 1.0, STRATUM_WEIGHT, 1.0)
    if design.clusters:
        columns["cluster"] = codes
    return pd.DataFrame(columns)


def _assign(
    design: Design, rng: np.random.Generator, index: np.ndarray, codes: np.ndarray
) -> np.ndarray:
    if design.plans == "shift":
        return np.asarray(rng.random(design.rows))
    chance = expit(design.confounding * index)
    if design.clusters == "whole":
        return np.asarray((rng.random(design.units) < 0.5)[codes], dtype=float)
    return np.asarray(rng.random(design.rows) < chance, dtype=float)


def _outcome(
    design: Design,
    rng: np.random.Generator,
    index: np.ndarray,
    exposure: np.ndarray,
    states: np.ndarray | None,
    codes: np.ndarray,
) -> np.ndarray:
    n = design.rows
    if states is not None:
        return np.asarray(rng.random(n) < expit(logit(states) + EFFECT * exposure), dtype=float)
    if design.outcome == "bounded":
        mean = expit(BOUNDED_INTERCEPT + index + EFFECT * exposure)
        return np.asarray(rng.beta(PRECISION * mean, PRECISION * (1.0 - mean)))
    mean = expit(design.intercept + design.spread * index + EFFECT * exposure)
    uniform = rng.random(n)
    if design.clusters:
        # One in five people share the uniform of their cluster, which leaves each mean alone.
        shared = rng.random(design.units)[codes]
        uniform = np.where(rng.random(n) < 0.2, shared, uniform)
    return np.asarray(uniform < mean, dtype=float)


# ----------------------------------------------------------------------------------- the fits

#: The bins of a dose's density, equal in mass.
DENSITY_BINS = 20


class MarginalDose(BaseEstimator):
    """The share of doses that stop in each bin among those that reach it, by bin alone.

    The dose of the law is independent of the past, so a density that ignores the history is
    correct.
    """

    #: One share for each bin of a fixed grid.
    cleverly_learner_family = "parametric"
    #: The density layer hands the design followed by the bin index, with no indicators.
    bin_design = "index"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> MarginalDose:
        index = np.rint(np.asarray(X, dtype=float)[:, -1]).astype(int)
        weights = np.ones(len(index)) if sample_weight is None else np.asarray(sample_weight)
        reached = np.bincount(index, weights)
        stopped = np.bincount(index, weights * np.asarray(y, dtype=float))
        self.hazards_ = np.divide(stopped, reached, out=np.ones_like(reached), where=reached > 0)
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        index = np.rint(np.asarray(X, dtype=float)[:, -1]).astype(int)
        hazard = np.clip(self.hazards_[index], 1e-12, 1.0 - 1e-12)
        return np.column_stack([1.0 - hazard, hazard])


LEARNERS: Mapping[str, Any] = {
    "main": GLM,
    "products": lambda: make_pipeline(
        PolynomialFeatures(degree=2, interaction_only=True, include_bias=False), GLM()
    ),
    "quadratic": lambda: make_pipeline(PolynomialFeatures(degree=2, include_bias=False), GLM()),
}
TREATED, UNTREATED = "treated", "untreated"


def _policy(share: float, name: str) -> Stochastic:
    return Stochastic(
        lambda history: np.tile([1.0 - share, share], (len(history), 1)),
        name,
        density_kind="known",
    )


def regimens(design: Design) -> tuple[Any, str]:
    """The plans of a design and the label of its reference."""
    visits = design.visits
    if design.plans == "policy":
        plans = [
            DynamicRegimen(name, (_policy(share, name),) * visits)
            for name, share in POLICY_SHARES.items()
        ]
        return plans, "seldom"
    if design.plans == "tilt":
        return {TREATED: Incremental(ODDS), UNTREATED: Incremental(1.0)}, UNTREATED
    if design.plans == "shift":
        moved, natural = Shift(SHIFT, cap=1.0), Shift(0.0, cap=1.0)
        plans = [
            DynamicRegimen(TREATED, (moved,) * visits),
            DynamicRegimen(UNTREATED, (natural,) * visits),
        ]
        return plans, UNTREATED
    if design.plans == "msm":
        return {f"{a}{b}": (a, b) for a in (0, 1) for b in (0, 1)}, "00"
    if design.held:
        return {TREATED: 1, UNTREATED: 0}, UNTREATED
    return {TREATED: (1,) * visits, UNTREATED: (0,) * visits}, UNTREATED


def working_model() -> MSM:
    """The mean under a plan as a line in its number of treated visits."""

    def design(label: Any, horizon: int, frame: Any) -> np.ndarray:
        del horizon
        count = float(sum(int(mark) for mark in str(label)))
        return np.column_stack([np.ones(len(frame)), np.full(len(frame), count)])

    return MSM(design=design, terms=("(intercept)", "visits"), design_kind="known")


def roles(design: Design) -> dict[str, Any]:
    """The column keywords of the fit."""
    visits = range(1, design.visits + 1)
    varying = [[f"L{t}_{j}" for j in range(design.varying)] if t > 1 else [] for t in visits]
    if design.outcome == "marker":
        varying[1] = [*varying[1], "M2"]
    out: dict[str, Any] = {
        "baseline": _names("W", design.baseline),
        "treatment": "A1" if design.held else [f"A{t}" for t in visits],
        "time_varying": varying,
        "outcome": "Y",
    }
    if design.timed:
        out["outcome"] = [f"Y{t}" for t in visits]
        if design.outcome == "competing":
            out["outcome"] = {
                "one": [f"Y{t}" for t in visits],
                "two": [f"D{t}" for t in visits],
            }
    if design.keep < 1.0 or design.clusters == "closing" or design.timed:
        out["censoring"] = [f"C{t}" for t in visits]
    if design.weighted or design.outcome == "stratum":
        out["weights"] = "weight"
    if design.clusters:
        out["id"] = "cluster"
    if design.plans == "shift":
        out["continuous_treatment"] = out["treatment"]
    return out


def fit(design: Design, frame: pd.DataFrame) -> Any:
    """The in-sample fit of one draw; every option a user would not set keeps its default."""
    plans, reference = regimens(design)
    prior = DummyClassifier(strategy="prior")
    settings: dict[str, Any] = {
        "reference": reference,
        "simultaneous": False,
        "random_state": 0,
        "outcome_learner": LEARNERS[design.learner](),
    }
    hazard = design.timed and design.model != "means"
    if design.method != "gformula" and (not hazard or design.varying):
        settings["pseudo_learner"] = LEARNERS[design.pseudo]()
    if design.method not in ("gcomp", "gformula"):
        settings |= {"n_folds": 1, "treatment_learner": GLM() if design.confounding else prior}
        if design.plans == "shift":
            settings |= {"treatment_learner": MarginalDose(), "density_bins": DENSITY_BINS}
        if "censoring" in roles(design):
            settings["censoring_learner"] = prior
    if design.timed:
        settings["horizons"] = [1, design.visits] if design.early else [design.visits]
    if hazard:
        settings["survival_model"] = "hazard"
        settings["targeting"] = "one_step" if design.model == "one_step" else "iterative"
        if design.model == "pooled":
            settings["hazard_pooling"] = "pooled"
    if design.outcome == "bounded":
        settings["q_bounds"] = (0.0, 1.0)
    if design.plans == "msm":
        settings["msm"] = working_model()
        settings.pop("reference")
    if design.method == "gformula":
        settings["n_draws"] = 5
        settings["covariate_types"] = {f"L2_{j}": "normal" for j in range(design.varying)}
    engine = {
        "ltmle": LTMLE,
        "sdr": SDR,
        "ipsi": IPSI,
        "gcomp": SequentialGComputation,
        "gformula": ParametricGFormula,
    }[design.method]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return engine(plans, **settings).fit(frame, **roles(design))


def target(design: Design, result: Any) -> Any:
    """The estimate that a design reads: its contrast, or its working model's slope."""
    names = list(result.estimates)
    if design.plans == "msm":
        (name,) = [name for name in names if "visits" in name]
        return result.estimates[name]
    contrasts = [name for name in names if " vs " in name]
    if design.outcome == "competing":
        contrasts = [name for name in contrasts if "one" in name]
    if design.early:
        contrasts = [name for name in contrasts if name.endswith("t=1]")]
    (name,) = contrasts
    return result.estimates[name]


def level(design: Design, result: Any) -> Any:
    """The mean under the plan of interest, or the working model's intercept."""
    names = [name for name in result.estimates if " vs " not in name]
    if design.plans == "msm":
        names = [name for name in names if "intercept" in name]
    if design.outcome == "competing":
        names = [name for name in names if "one" in name]
    return result.estimates[names[0]]


def last(design: Design, result: Any) -> Any:
    """The contrast at the last horizon of a design that reads its first."""
    (name,) = [
        name
        for name in result.estimates
        if name.endswith(f" @ t={design.visits}]") and " vs " in name
    ]
    return result.estimates[name]


def narrower(design: Design) -> Design:
    """The twin of a design: the same law at the fewest columns it can have."""
    varying = 1 if design.varying else 0
    states = {"persistent": 2, "stratum": 1}.get(design.outcome, 1)
    baseline = max(states, 1)
    fixed = design.columns - design.baseline - design.varying * (design.visits - 1)
    columns = baseline + varying * (design.visits - 1) + fixed
    return replace(design, baseline=baseline, varying=varying, columns=columns)


# --------------------------------------------------------------------------------- the designs

_CONFOUNDED: dict[str, Any] = {"confounding": 0.4}
#: Three visits compound the weights, so their treatment depends less on the past.
_CONFOUNDED_LONG: dict[str, Any] = {"confounding": 0.25}
_HAZARD: dict[str, Any] = {"outcome": "survival", "keep": 0.95, "intercept": -1.0}
_RARE: dict[str, Any] = {"outcome": "survival", "keep": 0.95, "intercept": -4.5}

#: The designs at the limit. The width is the largest at which at least 99.5% of draws stay
#: inside it; the design test recomputes each one.
AT_LIMIT: Mapping[str, Design] = {
    "ltmle_4k": Design("ltmle", 4_000, 18, 18, "plan_rows"),
    "ltmle_16k": Design("ltmle", 16_000, 76, 76, "plan_rows"),
    "confounded_4k": Design("ltmle", 4_000, 10, 19, "plan_rows", varying=9, **_CONFOUNDED),
    "confounded_16k": Design(
        "ltmle", 16_000, 17, 39, "plan_rows", visits=3, varying=11, **_CONFOUNDED_LONG
    ),
    "censored_4k": Design("ltmle", 4_000, 8, 15, "plan_rows", varying=7, keep=0.9, **_CONFOUNDED),
    "bounded_4k": Design(
        "ltmle", 4_000, 10, 19, "plan_rows", varying=9, outcome="bounded", **_CONFOUNDED
    ),
    "sdr_4k": Design("sdr", 4_000, 10, 19, "plan_rows", varying=9, **_CONFOUNDED),
    "sdr_16k": Design("sdr", 16_000, 17, 39, "plan_rows", visits=3, varying=11, **_CONFOUNDED_LONG),
    "ipsi_2k": Design("ipsi", 2_000, 20, 40, "plan_rows", varying=18, plans="tilt"),
    "policies_2k": Design("ltmle", 2_000, 20, 40, "plan_rows", varying=18, plans="policy"),
    "means_held_4k": Design("ltmle", 4_000, 9, 9, "events", visits=4, held=True, **_HAZARD),
    "means_each_8k": Design("ltmle", 8_000, 5, 5, "events", visits=3, **_HAZARD),
    "hazard_held_2k": Design(
        "ltmle", 2_000, 8, 9, "events", visits=4, held=True, model="iterative", **_HAZARD
    ),
    "one_step_held_2k": Design(
        "ltmle", 2_000, 8, 9, "events", visits=4, held=True, model="one_step", **_HAZARD
    ),
    "hazard_each_4k": Design(
        "ltmle", 4_000, 27, 30, "events", visits=3, model="iterative", **_HAZARD
    ),
    "continuation_8k": Design(
        "ltmle", 8_000, 7, 13, "events", visits=3, varying=6, model="one_step", **_HAZARD
    ),
    "pooled_2k": Design(
        "ltmle", 2_000, 28, 30, "persons", visits=4, held=True, model="pooled", **_HAZARD
    ),
    "weighted_5k": Design("ltmle", 5_000, 18, 18, "plan_rows", weighted=True),
    "by_row_100": Design("ltmle", 100, 18, 18, "plan_equal_clusters", clusters="by_row", size=40),
    "whole_1900": Design("ltmle", 1_900, 8, 8, "plan_clusters", clusters="whole", size=5),
    "msm_4k": Design("ltmle", 4_000, 18, 18, "plan_rows", plans="msm"),
    "gcomp_2k": Design("gcomp", 2_000, 8, 8, "plan_rows"),
    "gformula_2k": Design("gformula", 2_000, 36, 40, "risk_rows", varying=2),
    "narrow_2k": Design("ltmle", 2_000, 3, 3, "plan_rows"),
    "rare_hazard_10k": Design(
        "ltmle", 10_000, 4, 5, "events", visits=4, held=True, model="iterative", **_RARE
    ),
    "uneven_8k": Design("ltmle", 8_000, 6, 6, "events", intercept=-5.0, spread=2.5),
    "products_8k": Design(
        "ltmle",
        8_000,
        8,
        36,
        "level_rows",
        plans="policy",
        learner="products",
        pseudo="products",
    ),
    "shift_2k": Design("ltmle", 2_000, 38, 40, "plan_rows", plans="shift"),
    "competing_4k": Design(
        "ltmle",
        4_000,
        12,
        13,
        "events",
        visits=3,
        held=True,
        model="iterative",
        outcome="competing",
        keep=0.95,
        intercept=-1.5,
    ),
    "closing_240": Design("ltmle", 240, 2, 2, "plan_clusters", clusters="closing", size=40),
    "steep_2k": Design("ltmle", 2_000, 8, 8, "plan_rows", spread=4.0),
    "stratum_16k": Design("ltmle", 16_000, 8, 8, "events", outcome="stratum"),
    "early_node_9k": Design("ltmle", 9_000, 4, 14, "events", intercept=-3.3, pseudo="quadratic"),
    "gformula_marker_8k": Design("gformula", 8_000, 9, 10, "events", outcome="marker"),
}

#: A state that persists: reported beside its twin, because the count does not bound its loss.
REPORTED: Mapping[str, Design] = {
    "persistent_8k": Design("ltmle", 8_000, 14, 14, "events", outcome="persistent"),
}

#: The designs past the limit.
PAST_LIMIT: Mapping[str, Design] = {
    "ltmle_fifth": Design("ltmle", 2_000, 100, 100, "plan_rows"),
    "ltmle_three_fifth": Design("ltmle", 4_000, 100, 100, "plan_rows", visits=3),
    "ltmle_audit": Design("ltmle", 2_000, 200, 200, "plan_rows", outcome="bounded"),
    "sdr_fifth": Design("sdr", 2_000, 100, 100, "plan_rows"),
    "hazard_each_quarter": Design(
        "ltmle", 1_000, 100, 103, "events", visits=3, model="iterative", **_HAZARD
    ),
    "hazard_held_quarter": Design(
        "ltmle", 1_000, 85, 86, "events", visits=4, held=True, model="iterative", **_HAZARD
    ),
    "whole_200": Design("ltmle", 200, 8, 8, "plan_clusters", clusters="whole", size=20),
    "closing_200": Design("ltmle", 200, 20, 20, "plan_clusters", clusters="closing", size=40),
    "rare_hazard_wide": Design(
        "ltmle", 3_500, 64, 65, "events", visits=4, held=True, model="iterative", **_RARE
    ),
    "uneven_wide": Design("ltmle", 8_000, 80, 80, "events", intercept=-5.0, spread=2.5),
}

#: A fit past the limit at its last horizon, whose first horizon keeps its label.
EARLY: Mapping[str, Design] = {
    "early_horizon_4k": Design(
        "ltmle", 4_000, 20, 20, "plan_rows", visits=4, held=True, early=True, **_HAZARD
    ),
}

#: The designs at the limit whose ratio is read beside a twin of one to four columns.
PAIRED: tuple[str, ...] = (
    "confounded_4k",
    "sdr_16k",
    "policies_2k",
    "hazard_held_2k",
    "weighted_5k",
    "whole_1900",
    "rare_hazard_10k",
    "uneven_8k",
    "steep_2k",
    "stratum_16k",
)
TWINS: Mapping[str, Design] = {
    f"{name}_twin": narrower({**AT_LIMIT, **REPORTED}[name]) for name in (*PAIRED, *REPORTED)
}
DESIGNS: Mapping[str, Design] = {
    **AT_LIMIT,
    **REPORTED,
    **EARLY,
    **PAST_LIMIT,
    **TWINS,
}


# ----------------------------------------------------------------------------------- the units


def kish(weights: np.ndarray) -> float:
    """``(sum w)^2 / sum w^2``, zero for an empty group."""
    total = float(weights.sum())
    return total**2 / float(np.sum(weights**2)) if total > 0.0 else 0.0


def fewest_units(design: Design, frame: pd.DataFrame) -> dict[str, float]:
    """The units of the last regression that a design's contrast reads, from the draw alone.

    One entry for each unit that the library compares: rows, people or clusters, and
    ``"events"`` as four times the effective events or non-events, the fewer. Each is the smallest
    over the plans. The continuation and an earlier node read fitted values and are left out.
    """
    visits = design.visits
    n = len(frame)
    weight = frame["weight"].to_numpy() if "weight" in frame else np.ones(n)
    here = np.ones(n, dtype=bool)
    observed = np.zeros(n)
    for t in range(1, visits + 1):
        if t > 1 and design.timed:
            here = here & (frame[f"Y{t - 1}"] == 0.0).to_numpy()
            if design.outcome == "competing":
                here = here & (frame[f"D{t - 1}"] == 0.0).to_numpy()
        if f"C{t}" in frame:
            here = here & (frame[f"C{t}"] == 1.0).to_numpy()
        observed += here
    outcome = frame[f"Y{visits}" if design.timed else "Y"].to_numpy()
    arms = frame[["A1"] if design.held else [f"A{t}" for t in range(1, visits + 1)]].to_numpy()
    risk_rows = design.timed and design.model != "means"
    if design.model == "pooled":
        events = sum((frame[f"Y{t}"] == 1.0).to_numpy(dtype=float) for t in range(1, visits + 1))
        return {"persons": kish(observed), "events": 4.0 * float(np.sum(events))}
    if risk_rows or design.plans in ("policy", "tilt", "shift") or design.method == "gformula":
        groups = [here]
    elif design.plans == "msm":
        groups = [here & (arms == plan).all(axis=1) for plan in ((0, 0), (0, 1), (1, 0), (1, 1))]
    else:
        groups = [here & (arms == arm).all(axis=1) for arm in (0.0, 1.0)]
    causes = [outcome]
    if design.outcome == "competing":
        # The second cause is regressed among the people without the first.
        causes.append(np.where(outcome == 0.0, frame[f"D{visits}"].to_numpy(), np.nan))
    found: dict[str, float] = {}

    def add(unit: str, value: float) -> None:
        found[unit] = min(found.get(unit, np.inf), value)

    for group in groups:
        for values in causes:
            rows = group & np.isfinite(values)
            mass = weight[rows]
            if design.clusters:
                add("clusters", kish(np.bincount(frame["cluster"].to_numpy()[rows], mass)))
            add("rows", kish(mass))
            if design.outcome == "bounded":
                continue
            for share in (values[rows], 1.0 - values[rows]):
                square = float(np.sum(mass**2 * share))
                add("events", 4.0 * float(np.sum(mass * share)) ** 2 / square if square else 0.0)
    if design.learner == "products":
        cells = np.unique(arms[here], axis=0, return_counts=True)[1]
        found["level_rows"] = float(cells.min())
    return found
