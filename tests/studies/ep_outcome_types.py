r"""Declaration and driver of the ``ep-outcome-types`` study (X159, plan rev 4).

X159-F1 labelled three EP compositions ``experimental`` because no registered study drew their
outcome type (``EP_MEASURED_OUTCOME`` in :mod:`cleverly.estimators.ep`).  This study draws
each of them and carries the gates and controls of the study that measured the composition on
the other outcome type, so a composition that passes here reads ``supported`` on the same claim:

- **(A) binary outcome, difference scale, the curve at the schedule** (``ep-cate``'s
  ``oracle_comparison`` family): the paired mean of
  :math:`\log \mathrm{ISE}(\text{EP}) - \log \mathrm{ISE}(\theta_{n0})` against the oracle
  DR-learner of EPL Theorem 5, least squares of
  :math:`\chi_0 = \tau_0(W) + \{A/\pi_0 - (1 - A)/(1 - \pi_0)\}\{Y - \mu_0(A, W)\}` on the same
  sieve basis;
- **(B) continuous outcome, a fixed size with** ``model=`` (``ep-cate``'s ``ep_fixed_obs_4k``
  ``bias`` family): each EP coefficient's 99% standardized-bias interval inside ``+-0.25``;
- **(C) nonnegative continuous outcome, log ratio, the curve at the schedule** (``ep-crr``'s
  family): the paired log ISE ratio of the log CRR against the one-step log-CRR risk minimiser
  at the true nuisances (:func:`tests.studies.ep_crr.oracle_fit`), with its Hessian check.

**What runs.**  (A) and (B).  (C) is declared and piloted, and not run: its pilot predicts
its complex laws' Thm 5 and growth gates red on the mean (:data:`NOT_RUN_READING`), so the run
could not return it to supported; its label stays experimental and its diagnosis is the row's
fix item (X159 thread, 2026-12-07).  Its laws, learners and pilot rows stay declared here, as
the record of that reading and the base of the diagnosis.

**Signal floor** (plan section 2, review B1).  A difference-scale law whose CATE variance is
below the oracle's ISE cannot tell a debiased fit from a constant.  The design test pins
``Var(CATE) / mean oracle ISE`` at n = 4,000 of at least :data:`SIGNAL_FLOOR` on every d = 3
law of (A) and (C) (on the log CRR in (C)), and at least :data:`SIGNAL_FLOOR_D20` on (A)'s
d = 20 law, the level ``ep-cate``'s own d = 20 laws read.

**Laws.**

- (A), d = 3: ``W ~ U(-1, 1)^3``, ``ep-crr``'s propensities (``logit pi = sum W / 3``,
  moderate, or ``sum W``, limited), ``logit mu(a, w) = -0.3 + 0.3 (sum w + sum sin 4w) +
  a tau(w)`` with ``tau = s (0.5 + 0.8 sum w)`` (simple) or ``s (0.5 + 0.8 (sum w +
  sum sin 4w))`` (complex), ``s`` = :data:`TAU_SCALE`.  (A), d = 20, two laws mirroring
  ``ep-cate``'s gated ``d20_simple`` and ``d20_complex``: their covariates and propensity,
  ``logit mu(a, w) = -0.3 + 0.3 sum w / sqrt(20) + a m (tau(w) - 1)`` with ``tau`` that law's
  effect (hte3's ``CATEHighDim``) and ``m`` = :data:`D20_MULTIPLIER`.  The CATE is ``expit(logit mu(1, w)) - expit(logit mu(0, w))``.
- (B): ``conditional-projection``'s observational law with its binary outcome replaced by
  ``Y = mu(A, W) + e``, ``e`` a standard normal truncated at ``+-4`` (as ``ep-cate``), the same
  conditional means, so the projection truth is that study's quadrature truth;
  ``q_bounds=(-4, 5)``, ``model=Linear(["W1", "W3"])``, n = 4,000.
- (C): ``W`` and ``pi`` as (A) d = 3; ``logit mu0(w) = -2.5 + 0.3 (sum w + sum sin 4w)``,
  ``log CRR = r (-1 + sum w)`` (simple) or ``r (-1 + sum w + sum sin 4w)`` (complex), ``r`` =
  :data:`CRR_SCALE`, ``mu1 = mu0 e^{log CRR}``; ``Y = 10 B V`` with ``B ~ Bernoulli(0.95)``
  and ``V ~ Beta`` of mean ``mu(A, W) / 0.95`` and precision 20, so ``E[Y | A, W] = 10 mu``
  and the point mass at 0 is the realistic nonnegative case.  ``q_bounds=(0, 10)``.

**Learners.**  (A): ``ep-crr``'s classification ensemble per arm for ``mu`` and for ``pi``.
(B): ``conditional-projection``'s spline GLM moved to the identity link (cubic splines, then
least squares) per arm, and the logistic GLM for ``pi``.  (C): ``ep-cate``'s regression
ensemble per arm on the scaled outcome, its predictions clipped at :data:`MU_FLOOR` (the log
ratio cannot take 0; the clipped share is reported), and the classification ensemble for
``pi``.  5 outer folds on (A) and (C).

**Rescue pairs and the 1/pi witness.**  Each group carries a positive cell that a debiasing
must rescue and a control that must fail on the same wrong learner, so a gate that passes is
not vacuous; and a deliberate mutation, the debiasing weight ``1 / (g Pi)`` replaced by the row
weight (:func:`unit_weight_pieces`), which the rescue gate must detect.  The mutation is read
by the pilot (:mod:`tests.studies.ep_outcome_types_pilot`), and :func:`design_numbers` gives
its detection probability at the declared ``R``, as ``ep-crr``'s ``mutation_detected``.

- (A) ``binary_d3_complex_limited``: :class:`OffsetClassifier`, the truth with the treated
  arm's logit off by ``2 {(sum w)^2 - 1}``, whose cross terms lie outside the additive sieve:
  EP below ``log 1.5`` against the oracle at 4,000, the T-learner on it above (control).
- (B): :class:`DeclaredRegressor`, the truth plus ``b declared_error("missing", W, a)``
  (``b`` = :data:`RESCUE_ERROR_SCALE`), which moves only the ``W3`` slope of the plug-in
  projection: EP inside ``+-0.25`` on every coefficient, the plug-in's ``W3`` outside.
- (C) ``nonnegative_d3_complex_limited``: :class:`OffsetRegressor`, the truth with the treated
  arm's mean ``0.95 expit(logit(mu1 / 0.95) + c {(sum w)^2 - 1})``, ``c`` =
  :data:`OFFSET_C`; and ``ep-crr``'s intercept-only learner (``DummyRegressor``) as a second
  rescue.  As ``ep-crr``, the offset learner's growth row is reported, not gated.

**Sizes.**  EP at :func:`tests.studies.ep_cate.schedule`, n = 1,000 and 4,000 gated, and a
2,000-row group of :data:`DESCRIPTIVE_REPLICATES` per d = 3 law for the ungated rate report.
``R`` per law is the smallest of :data:`R_CANDIDATES` at which the product of every gated
cell's assurance and every control's in the law is at least :data:`LAW_TARGET`
(:func:`sized_replicates`); (B)'s from :data:`FIXED_CANDIDATES`.  All from the committed pilot.

**Primary phase.**  The projection TMLE of (B)'s continuous law at n = 4,000 on this study's
own seed, as both siblings carry ``obs_4k``: the EP curve has no interval for the harness's
primary rows.

The run is ``python -m tests.canonical.ep_outcome_types.regenerate``; its docstring holds the
red-cell reading.  No comparator is registered (``reference=None``).
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from cleverly import CausalStudy, ConditionalContrast, PointTreatment, SuperLearner
from cleverly.bases import Modifiers, Sieve
from cleverly.effect_curves import _pseudo_outcomes
from cleverly.estimators import ep as ep_module
from cleverly.learners.library import default_library
from tests.parallel import STUDY_JOBS
from tests.studies import conditional_projection as projection
from tests.studies import ep_cate, ep_crr
from tests.studies.ep_cate import (
    CONFIDENCE,
    DIAGNOSTIC,
    GROWTH_MARGIN,
    NUISANCE,
    ORACLE,
    OUTER_FOLDS,
    SIEVE_MAX,
    THM5_MARGIN,
    ise,
    schedule,
)
from tests.studies.ep_crr import oracle_fit
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS, reported_inference
from tests.studies.evidence.seeds import draw_replicate, replicate_seed, stream_seed

SLUG = "ep-outcome-types"

#: The primary seed and the resampling seed (distinct from every other study's).
SEED = 20261209
RESAMPLING_SEED = 20261210

ISE_POINTS = 20_000
DESCRIPTIVE_REPLICATES = 100

#: The rescue margin of every rescue gate and control on the log ISE ratio (``ep-crr``'s).
RESCUE_MARGIN = math.log(1.5)

#: The sizing candidates of the curve laws and of (B), and the per-law target of the product
#: of every gated cell's and control's assurance (plan section 4).
R_CANDIDATES = (300, 450, 600)
FIXED_CANDIDATES = (1_200, 2_400, 3_600)
LAW_TARGET = 0.95

#: The share of a cell's requested replications the run may lose, oracle Hessians included.
FAILURE_BOUND = 0.01

#: The signal floors of plan section 2: ``Var(target) / mean oracle ISE`` at n = 4,000.
SIGNAL_FLOOR = 4.0
SIGNAL_FLOOR_D20 = 0.5

BIAS = "bias"
HESSIAN = "oracle_hessian"

#: The four quantities the pilot may set before any gated run (plan section 5), and nothing
#: else: (A)'s d = 3 tau multiplier, (C)'s log-CRR scale, (C)'s offset and (B)'s error scale.
TAU_SCALE = 1.2
CRR_SCALE = 0.35
OFFSET_C = 0.3
RESCUE_ERROR_SCALE = 0.25

#: (A)'s d = 20 effect multipliers, by effect (set by the pilot's floor, as :data:`TAU_SCALE`),
#: and (A)'s offset on the treated logit.
D20_MULTIPLIER: Mapping[str, float] = {"simple": 4.0, "complex": 4.0}
OFFSET_SCALE = 2.0

#: (C)'s outcome: ``Y = OUTCOME_SCALE * B * V``, ``P(B = 1) = POSITIVE_SHARE``, ``V`` Beta with
#: precision ``PRECISION``.
OUTCOME_SCALE = 10.0
POSITIVE_SHARE = 0.95
PRECISION = 20.0
#: The floor (on the scaled outcome) at which (C)'s outcome regressions are clipped.
MU_FLOOR = 1e-3

#: (B)'s outcome noise and declared range.
NOISE_TRUNCATION = 4.0
FIXED_Q_BOUNDS = (-4.0, 5.0)

BINARY, NONNEGATIVE, CONTINUOUS = "binary", "nonnegative", "continuous"


# ---------------------------------------------------------------- the curve laws (A) and (C)


@dataclass(frozen=True)
class Law:
    """One curve law: (A) binary on the difference scale, or (C) nonnegative on the log ratio.

    Parameters
    ----------
    label : str
        The law's name in every cell.
    outcome : {"binary", "nonnegative"}
        The group: (A) or (C).
    shape : {"simple", "complex"}
        The effect.
    overlap : {"moderate", "limited"}
        The propensity (d = 3).
    dimension : int
        3, or 20 for (A)'s high-dimensional law.
    rescue : bool
        Whether the law carries the rescue pair.
    """

    label: str
    outcome: str
    shape: str
    overlap: str
    dimension: int = 3
    rescue: bool = False

    @property
    def sizes(self) -> tuple[int, ...]:
        """The sample sizes; d = 3 laws add the ungated 2,000-row group."""
        return (1_000, 2_000, 4_000) if self.dimension == 3 else (1_000, 4_000)

    @property
    def gated_n(self) -> tuple[int, int]:
        return (1_000, 4_000)

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(f"W{j + 1}" for j in range(self.dimension))

    @property
    def scale(self) -> str:
        return "difference" if self.outcome == BINARY else "log_ratio"

    @property
    def rescue_learners(self) -> tuple[str, ...]:
        if not self.rescue:
            return ()
        return ("offset",) if self.outcome == BINARY else ("offset", "misspecified")


LAWS: tuple[Law, ...] = (
    *(
        Law(f"{outcome}_d3_{shape}_{overlap}", outcome, shape, overlap, rescue=rescue)
        for outcome in (BINARY, NONNEGATIVE)
        for shape, overlap, rescue in (
            ("simple", "moderate", False),
            ("simple", "limited", False),
            ("complex", "moderate", False),
            ("complex", "limited", True),
        )
    ),
    *(
        Law(f"binary_d20_{shape}", BINARY, shape, "limited", dimension=20)
        for shape in ("simple", "complex")
    ),
)
LAW_BY_LABEL: Mapping[str, Law] = {law.label: law for law in LAWS}

#: The laws this run fits: (A)'s.  (C) is declared, piloted and not run (X159 thread,
#: 2026-12-07, option 2): its pilot predicts its complex laws red on the mean, so the run could
#: not return (C) to supported, and (C)'s diagnosis is the row's fix item.  The reading is
#: :data:`NOT_RUN_READING`.
RUN_LAWS: tuple[Law, ...] = tuple(law for law in LAWS if law.outcome == BINARY)

#: Why (C) is not run, from the committed pilot (30 draws per end; ``design_numbers`` gives
#: ``not_run``).  EP against the oracle at 4,000 reads 0.45 (SD 0.30) on
#: ``nonnegative_d3_complex_moderate`` and 0.27 (SD 0.43) on ``nonnegative_d3_complex_limited``,
#: growing from 0.13 and 0.14 at 1,000, so the Thm 5 and growth gates' assurance product at
#: ``R`` = 600 is about 0.004 and 0.54, and no ``R`` up to 1,200 lifts it: the gate fails on
#: the mean, not on the replicate count.  The T-learner on the same ensemble reads 0.03 and
#: -0.13, and EP with the true regression (``c = 0``) -0.21, so EP is worse than the plug-in on
#: these laws with this ensemble.  A paired probe on 8 draws moved EP from 0.57 to 0.43 when the
#: ensemble's clip floor rose from 1e-3 to 1e-2 (the true scaled mean reaches 0.0035): the
#: floor explains part of the excess, not all.  The simple (C) laws and both rescue pairs read
#: green; the Hessian check saw no non-PD oracle in the pilot.
NOT_RUN_READING = (
    "(C) nonnegative outcome on the log ratio is not run: its pilot predicts the complex laws' "
    "Thm 5 and growth gates red on the mean (EP 0.45 and 0.27 above the oracle at 4,000), so "
    "the label stays experimental and the excess is diagnosed as the row's fix item."
)

#: The learners whose growth row is reported, not gated (``ep-crr``'s amendment rev 2.5): with
#: ``mu`` wrong outside the sieve, the remainder is first order in the error of ``pi``.
REPORTED_GROWTH = ("offset",)

#: ``ep-cate``'s d = 20 laws, whose covariates, propensity and effect (A)'s d = 20 laws read.
D20_SOURCE: Mapping[str, Any] = {
    shape: ep_cate.LAW_BY_LABEL[f"d20_{shape}"] for shape in ("simple", "complex")
}


def covariates(law: Law, n: int, rng: np.random.Generator) -> np.ndarray:
    if law.dimension == 20:
        return ep_cate.covariates(D20_SOURCE[law.shape], n, rng)
    return rng.uniform(-1.0, 1.0, (n, 3))


def propensity(law: Law, w: np.ndarray) -> np.ndarray:
    if law.dimension == 20:
        return ep_cate.propensity(D20_SOURCE[law.shape], w)
    total = w.sum(axis=1)
    return expit(total if law.overlap == "limited" else total / 3.0)


def _waves(w: np.ndarray) -> np.ndarray:
    return w.sum(axis=1) + np.sin(4 * w).sum(axis=1)


def binary_logits(law: Law, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(logit mu(1, W), logit mu(0, W))`` of an (A) law."""
    if law.dimension == 20:
        base = -0.3 + 0.3 * w.sum(axis=1) / math.sqrt(20.0)
        effect = ep_cate.cate(D20_SOURCE[law.shape], w) - 1.0
        return base + D20_MULTIPLIER[law.shape] * effect, base
    base = -0.3 + 0.3 * _waves(w)
    slope = w.sum(axis=1) if law.shape == "simple" else _waves(w)
    return base + TAU_SCALE * (0.5 + 0.8 * slope), base


def log_crr(law: Law, w: np.ndarray) -> np.ndarray:
    """The log CRR of a (C) law."""
    slope = w.sum(axis=1) if law.shape == "simple" else _waves(w)
    return CRR_SCALE * (-1.0 + slope)


def arm_means(law: Law, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(E[Y | A = 1, W], E[Y | A = 0, W])``."""
    if law.outcome == BINARY:
        one, zero = binary_logits(law, w)
        return expit(one), expit(zero)
    mu0 = expit(-2.5 + 0.3 * _waves(w))
    return OUTCOME_SCALE * mu0 * np.exp(log_crr(law, w)), OUTCOME_SCALE * mu0


def target(law: Law, w: np.ndarray) -> np.ndarray:
    """The curve the study measures: the CATE in (A), the log CRR in (C)."""
    if law.outcome == BINARY:
        one, zero = arm_means(law, w)
        return one - zero
    return log_crr(law, w)


def max_beta_mean(law: Law, grid: int = 41) -> float:
    """(C)'s largest Beta mean ``mu / 0.95`` over a grid of ``[-1, 1]^3`` (no cap binds)."""
    axis = np.linspace(-1.0, 1.0, grid)
    w = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    return float(np.max(arm_means(law, w)[0]) / OUTCOME_SCALE / POSITIVE_SHARE)


def sample(law: Law, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """One replication of a curve law at ``n`` rows."""
    w = covariates(law, n, rng)
    a = rng.binomial(1, propensity(law, w))
    one, zero = arm_means(law, w)
    mean = np.where(a == 1, one, zero)
    if law.outcome == BINARY:
        y = rng.binomial(1, mean).astype(float)
    else:
        m = mean / OUTCOME_SCALE / POSITIVE_SHARE
        v = rng.beta(PRECISION * m, PRECISION * (1.0 - m))
        y = OUTCOME_SCALE * rng.binomial(1, POSITIVE_SHARE, n) * v
    frame = pd.DataFrame(w, columns=list(law.columns))
    frame["A"] = a
    frame["Y"] = y
    return frame


def ise_points(law: Law) -> np.ndarray:
    seed = stream_seed(STUDY, "ise_points", law.label)
    return covariates(law, ISE_POINTS, np.random.default_rng(seed))


def signal(law: Law, points: int = 200_000) -> float:
    """``Var(target(W))`` by Monte Carlo on its own stream (the numerator of the floor)."""
    rng = np.random.default_rng(stream_seed(STUDY, "signal_points", law.label))
    return float(np.var(target(law, covariates(law, points, rng))))


# ---------------------------------------------------------------- the curve learners


def offset_error(w: np.ndarray, scale: float) -> np.ndarray:
    """``scale {(sum_k w_k)^2 - 1}``: centred under ``U(-1, 1)^3``, mostly outside the sieve."""
    return scale * (w.sum(axis=1) ** 2 - 1.0)


def _arm_design(X: Any, columns: int) -> tuple[np.ndarray, np.ndarray]:
    design = np.asarray(X, dtype=float)
    if design.shape[1] != columns + 1 or not np.isin(design[:, 0], (0.0, 1.0)).all():
        raise ValueError(f"the declared learner reads [A, W1..W{columns}] with a binary A")
    return design[:, 0], design[:, 1:]


class OffsetClassifier(BaseEstimator, ClassifierMixin):
    """(A)'s declared wrong outcome regression: the truth, the treated logit off by the offset.

    It predicts ``expit(logit mu(a, W) + 2 a {(sum W)^2 - 1})`` and learns nothing; the pooled
    fit hands it ``[A, W1, W2, W3]``.

    Parameters
    ----------
    law : str
        The law's label.
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, law: str = "binary_d3_complex_limited") -> None:
        self.law = law

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OffsetClassifier:
        _arm_design(X, 3)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        a, w = _arm_design(X, 3)
        one, zero = binary_logits(LAW_BY_LABEL[self.law], w)
        p = expit(np.where(a == 1.0, one + offset_error(w, OFFSET_SCALE), zero))
        return np.column_stack([1.0 - p, p])


class OffsetRegressor(BaseEstimator, RegressorMixin):
    """(C)'s declared wrong outcome regression, on the scaled outcome ``Y / 10``.

    The treated arm's mean is ``0.95 expit(logit(mu1 / 0.95) + c {(sum W)^2 - 1})`` and the
    control arm's is the truth, so the error stays inside the outcome's bound.  It learns
    nothing; the pooled fit hands it ``[A, W1, W2, W3]``.

    Parameters
    ----------
    law : str
        The law's label.
    c : float
        The offset's scale; 0 gives the true regression (the design test's sanity cell).
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def __init__(self, law: str = "nonnegative_d3_complex_limited", c: float = OFFSET_C) -> None:
        self.law = law
        self.c = c

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OffsetRegressor:
        _arm_design(X, 3)
        return self

    def predict(self, X: Any) -> np.ndarray:
        a, w = _arm_design(X, 3)
        one, zero = arm_means(LAW_BY_LABEL[self.law], w)
        one, zero = one / OUTCOME_SCALE, zero / OUTCOME_SCALE
        shifted = POSITIVE_SHARE * expit(logit(one / POSITIVE_SHARE) + offset_error(w, self.c))
        return np.where(a == 1.0, shifted, zero)


def regression_ensemble(clip: tuple[float, float]) -> SuperLearner:
    """``ep-cate``'s regression ensemble (:func:`tests.studies.ep_cate.regression_ensemble`)
    with its clip given: spline GLM, shallow regularized HGB and the lasso, ``nnls``."""
    lasso = dict(default_library("regression", random_state=0))["lasso"]
    hgb = HistGradientBoostingRegressor(
        max_depth=3,
        learning_rate=0.05,
        l2_regularization=1.0,
        early_stopping=False,
        max_iter=200,
        random_state=0,
    )
    spline = make_pipeline(SplineTransformer(n_knots=5, degree=3), LinearRegression())
    return SuperLearner(
        [("spline", spline), ("hgb", hgb), ("lasso", lasso)],
        task="regression",
        meta_learner="nnls",
        n_folds=5,
        clip=clip,
        random_state=0,
    )


def learner_settings(law: Law, learner: str, random_state: int) -> dict[str, Any]:
    """The nuisance learners and fit settings of one EP fit of a curve law."""
    by_arm = True
    if law.outcome == BINARY:
        if learner == "ensemble":
            outcome: Any = projection.ensemble((0.005, 0.995))
        elif learner == "offset":
            outcome, by_arm = OffsetClassifier(law.label), False
        else:
            raise KeyError(learner)
    elif learner == "ensemble":
        outcome = regression_ensemble((MU_FLOOR, 1.0))
    elif learner == "offset":
        outcome, by_arm = OffsetRegressor(law.label), False
    elif learner == "offset_c0":
        outcome, by_arm = OffsetRegressor(law.label, 0.0), False
    elif learner == "misspecified":
        outcome = DummyRegressor(strategy="mean")
    else:
        raise KeyError(learner)
    settings = {
        "outcome_learner": outcome,
        "treatment_learner": projection.ensemble((0.01, 0.99)),
        "outcome_by_arm": by_arm,
        "n_folds": OUTER_FOLDS,
        "random_state": random_state,
    }
    if law.outcome == NONNEGATIVE:
        settings["q_bounds"] = (0.0, OUTCOME_SCALE)
    return settings


def modifiers(law: Law) -> Modifiers:
    return Modifiers(list(law.columns), domains=dict.fromkeys(law.columns, (-1.0, 1.0)))


def fit_ep(law: Law, frame: pd.DataFrame, learner: str, random_state: int, *, size: Any) -> Any:
    """One EP fit of a curve law through the study layer."""
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=law.columns)
    )
    effect = study.identify(ConditionalContrast(modifiers(law), scale=law.scale))
    sieve = Sieve.default(modifiers(law), max_size=SIEVE_MAX, size=size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return effect.estimate("ep", sieve=sieve, **learner_settings(law, learner, random_state))


#: The EP fit's own reader of the debiasing inputs, which :func:`unit_weight_pieces` wraps.
PIECES = ep_module._pieces


def unit_weight_pieces(fit: Any) -> Any:
    """The 1/pi witness: the debiasing weight without ``1 / (g Pi)`` (``ep-crr``'s mutation)."""
    pieces = PIECES(fit)
    return replace(pieces, weight=pieces.rows.copy())


def mutated(call: Any) -> Any:
    """Run ``call()`` with the EP debiasing weight replaced by the row weight."""
    ep_module._pieces = unit_weight_pieces  # type: ignore[assignment]
    try:
        return call()
    finally:
        ep_module._pieces = PIECES  # type: ignore[assignment]


def oracle_target(law: Law, frame: pd.DataFrame) -> np.ndarray:
    """(A)'s ``chi_0``, the DR pseudo-outcome at the true nuisances."""
    w = frame.loc[:, list(law.columns)].to_numpy()
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)
    pi = propensity(law, w)
    one, zero = arm_means(law, w)
    mu = np.where(a == 1.0, one, zero)
    return one - zero + (a / pi - (1.0 - a) / (1.0 - pi)) * (y - mu)


def oracle_pseudo(law: Law, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(C)'s ``(D_{1,0}, D_{0,0})`` at the true nuisances."""
    w = frame.loc[:, list(law.columns)].to_numpy()
    a = frame["A"].to_numpy(dtype=float)
    y = frame["Y"].to_numpy(dtype=float)
    pi = propensity(law, w)
    one, zero = arm_means(law, w)
    return one + a / pi * (y - one), zero + (1.0 - a) / (1.0 - pi) * (y - zero)


def _least_squares(design: np.ndarray, values: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(design, values, rcond=None)[0]


def curves(law: Law, frame: pd.DataFrame, fit: Any) -> dict[str, Any]:
    """Every estimator's ISE at one EP fit's nuisances and basis, and the nuisance errors."""
    points = ise_points(law)
    truth = target(law, points)
    point_frame = pd.DataFrame(points, columns=list(law.columns))
    rows = frame.loc[:, list(law.columns)]
    design = fit.model.design(rows)
    at_points = fit.model.design(point_frame)
    nuisance_fit = fit.fit.nuisance_fit
    nuisance = nuisance_fit.nuisance
    q_t, q_r, d_t, d_r = _pseudo_outcomes(
        nuisance,
        fit.fit.data,
        tuple(nuisance.effect_modification.pair),
        g_bounds=tuple(nuisance_fit.config.g_bounds),
        missingness_bound=float(nuisance_fit.config.missingness_bound),
    )
    w = rows.to_numpy()
    one, zero = arm_means(law, w)
    out: dict[str, Any] = {}
    out["ep"], out["ep_mc_se"] = ise(fit.predict(point_frame), truth)
    if law.outcome == BINARY:
        out["t_learner"], _ = ise(at_points @ _least_squares(design, q_t - q_r), truth)
        out["dr_learner"], _ = ise(at_points @ _least_squares(design, d_t - d_r), truth)
        beta = _least_squares(design, oracle_target(law, frame))
        out["oracle"], out["oracle_mc_se"] = ise(at_points @ beta, truth)
    else:
        t_beta, _ = oracle_fit(design, q_t, q_r, np.zeros(design.shape[1]))
        out["t_learner"], _ = ise(at_points @ t_beta, truth)
        plug_in, _ = oracle_fit(design, one, zero, np.zeros(design.shape[1]))
        o_t, o_r = oracle_pseudo(law, frame)
        beta, positive = oracle_fit(design, o_t, o_r, plug_in)
        out["oracle"], out["oracle_mc_se"] = ise(at_points @ beta, truth)
        out["oracle_pd"] = float(positive)
        floor = MU_FLOOR * OUTCOME_SCALE * (1.0 + 1e-9)
        out["clipped"] = float(np.mean(np.concatenate([q_t, q_r]) <= floor))
    errors = np.concatenate([q_t - one, q_r - zero])
    out["mu_l2"] = float(np.sqrt(np.mean(errors**2)))
    g = np.asarray(nuisance.propensity.values, dtype=float)[:, nuisance.propensity.column_for(1.0)]
    out["pi_l2"] = float(np.sqrt(np.mean((g - propensity(law, w)) ** 2)))
    out["size"] = int(fit.sieve.chosen)
    return out


def fit_replicate(law: Law, n: int, frame: pd.DataFrame, replicate: int) -> dict[str, Any]:
    """Every ISE of one replicate: the ensemble, and on a rescue law each rescue learner."""
    out = {"ensemble": curves(law, frame, fit_ep(law, frame, "ensemble", replicate, size=schedule))}
    if law.rescue and n in law.gated_n:
        for learner in law.rescue_learners:
            out[learner] = curves(law, frame, fit_ep(law, frame, learner, replicate, size=schedule))
    return out


# ---------------------------------------------------------------- the fixed-size group (B)

FIXED_LABEL = "continuous_fixed_4k"
FIXED_N = 4_000
FIXED_LAW = "observational"


def fixed_sample(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """(B): conditional-projection's observational law with a continuous outcome."""
    w = rng.uniform(-1.0, 1.0, (n, 3))
    a = rng.binomial(1, projection.propensity(w))
    noise = stats.truncnorm.rvs(-NOISE_TRUNCATION, NOISE_TRUNCATION, size=n, random_state=rng)
    y = expit(projection.outcome_logit(w, a)) + noise
    return projection._frame(w, a.astype(float), y)


def fixed_truth() -> dict[str, float]:
    """The projection truth, conditional-projection's quadrature (the means are unchanged)."""
    truths = projection.truth(FIXED_LAW, "difference")
    return {term: float(truths[f"cate_projection[{term}]"]) for term in projection.TERMS}


def rescue_error(w: np.ndarray, a: Any) -> np.ndarray:
    """(B)'s identity-scale error, ``b declared_error("missing", W, a)``."""
    return RESCUE_ERROR_SCALE * projection.declared_error("missing", w, a)


class DeclaredRegressor(BaseEstimator, RegressorMixin):
    """(B)'s declared wrong outcome regression, on the scaled outcome.

    It predicts ``(mu(a, W) + e(a, W) - lower) / (upper - lower)`` with ``e`` =
    :func:`rescue_error` and learns nothing; the pooled fit hands it ``[A, W1, W2, W3]``.
    The error moves the plug-in projection's ``W3`` slope only (``W3`` is independent of
    ``W1``, and the error has mean 0).
    """

    #: The law's exact function, not a fit (X129).
    cleverly_learner_family = "known"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> DeclaredRegressor:
        _arm_design(X, 3)
        return self

    def predict(self, X: Any) -> np.ndarray:
        a, w = _arm_design(X, 3)
        mean = expit(projection.outcome_logit(w, a)) + rescue_error(w, a)
        lower, upper = FIXED_Q_BOUNDS
        return (mean - lower) / (upper - lower)


def fixed_spline() -> Any:
    """conditional-projection's spline GLM on the identity link: cubic splines, least squares."""
    return make_pipeline(SplineTransformer(n_knots=5, degree=3), LinearRegression())


def fixed_settings(learner: str, random_state: int) -> dict[str, Any]:
    if learner == "spline":
        outcome: Any = fixed_spline()
        by_arm = True
    elif learner == "rescue":
        outcome, by_arm = DeclaredRegressor(), False
    else:
        raise KeyError(learner)
    return {
        "outcome_learner": outcome,
        "treatment_learner": LogisticRegression(max_iter=2_000),
        "outcome_by_arm": by_arm,
        "q_bounds": FIXED_Q_BOUNDS,
        "random_state": random_state,
    }


def _fixed_effect(frame: pd.DataFrame) -> Any:
    group = projection.GROUP_BY_LABEL["obs_4k"]
    study = CausalStudy(frame, design=projection.design(group))
    return study.identify(projection.estimand(group))


def _ep_coefficients(fit: Any) -> dict[str, float]:
    beta = np.asarray(fit.model.beta) * fit.model.width
    return dict(zip(projection.TERMS, (float(b) for b in beta), strict=True))


def plug_in(fit: Any) -> dict[str, float]:
    """The plug-in projection of ``Q_1 - Q_0`` on the basis, at an EP fit's nuisances."""
    nuisance_fit = fit.fit.nuisance_fit
    nuisance = nuisance_fit.nuisance
    q_t, q_r, _, _ = _pseudo_outcomes(
        nuisance,
        fit.fit.data,
        tuple(nuisance.effect_modification.pair),
        g_bounds=tuple(nuisance_fit.config.g_bounds),
        missingness_bound=float(nuisance_fit.config.missingness_bound),
    )
    w = np.asarray(fit.fit.data.covariates, dtype=float)
    beta = _least_squares(projection.design_matrix(w), q_t - q_r)
    return dict(zip(projection.TERMS, (float(b) for b in beta), strict=True))


def fit_fixed_ep(frame: pd.DataFrame, learner: str, random_state: int) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _fixed_effect(frame).estimate("ep", **fixed_settings(learner, random_state))


def fit_tmle(frame: pd.DataFrame, replicate: int) -> dict[str, Any]:
    """The projection TMLE of one (B) draw, by coefficient."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tmle = _fixed_effect(frame).estimate(**fixed_settings("spline", replicate))
    return {term: tmle.estimates[f"cate_projection[{term}]"] for term in projection.TERMS}


def fit_fixed(frame: pd.DataFrame, replicate: int) -> dict[str, Any]:
    """EP on the spline GLM, the TMLE, and EP and the plug-in on the rescue learner."""
    rescue = fit_fixed_ep(frame, "rescue", replicate)
    return {
        "ep": _ep_coefficients(fit_fixed_ep(frame, "spline", replicate)),
        "tmle": {term: float(e.psi) for term, e in fit_tmle(frame, replicate).items()},
        "ep_rescue": _ep_coefficients(rescue),
        "plug_in_rescue": plug_in(rescue),
    }


# ---------------------------------------------------------------- groups and cells


@dataclass(frozen=True)
class Group:
    label: str
    law: str
    n: int
    replicates: int
    kind: str = "gated"  # "gated", "descriptive" or "fixed"


#: ``R`` per curve law and for (B), from :func:`design_numbers` (pinned by the design test).
REPLICATES: Mapping[str, int] = {
    "binary_d3_simple_moderate": 300,
    "binary_d3_simple_limited": 300,
    "binary_d3_complex_moderate": 300,
    "binary_d3_complex_limited": 300,
    "binary_d20_simple": 300,
    "binary_d20_complex": 300,
}
FIXED_REPLICATES = 2_400

group_label = ep_cate.group_label


def replicates_at(law: Law, n: int) -> int:
    return REPLICATES[law.label] if n in law.gated_n else DESCRIPTIVE_REPLICATES


GROUPS: tuple[Group, ...] = (
    *(
        Group(
            group_label(law.label, n),
            law.label,
            n,
            replicates_at(law, n),
            "gated" if n in law.gated_n else "descriptive",
        )
        for law in RUN_LAWS
        for n in law.sizes
    ),
    Group(FIXED_LABEL, FIXED_LAW, FIXED_N, FIXED_REPLICATES, "fixed"),
)
GROUP_BY_LABEL: Mapping[str, Group] = {group.label: group for group in GROUPS}


def learners_of(group: Group) -> tuple[str, ...]:
    law = LAW_BY_LABEL[group.law]
    rescue = law.rescue_learners if group.n in law.gated_n else ()
    return ("ensemble", *rescue)


def oracle_cells(group: Group) -> dict[str, str]:
    """The ``oracle_comparison`` cells of a curve group, each with its role."""
    law = LAW_BY_LABEL[group.law]
    largest = group.n == law.gated_n[-1]
    cells = {
        f"{group.label}__ep": "positive" if largest else DIAGNOSTIC,
        f"{group.label}__t_learner": DIAGNOSTIC,
    }
    if law.outcome == BINARY:
        cells[f"{group.label}__dr_learner"] = DIAGNOSTIC
    for learner in learners_of(group)[1:]:
        cells[f"{group.label}__ep_{learner}"] = "positive" if largest else DIAGNOSTIC
        cells[f"{group.label}__t_{learner}"] = "control" if largest else DIAGNOSTIC
    return cells


def hessian_cells(group: Group) -> tuple[str, ...]:
    """(C) only: one check per replicate, every learner's oracle being the same fit."""
    if group.kind == "fixed" or LAW_BY_LABEL[group.law].outcome != NONNEGATIVE:
        return ()
    return (f"{group.label}__oracle_pd",)


def nuisance_cells(group: Group) -> tuple[str, ...]:
    law = LAW_BY_LABEL[group.law]
    names = ("mu_l2", "pi_l2", "product") + (("clipped",) if law.outcome == NONNEGATIVE else ())
    return tuple(
        f"{group.label}__{learner}_{name}" for learner in learners_of(group) for name in names
    )


def fixed_cells(prefix: str = FIXED_LABEL) -> tuple[str, ...]:
    return tuple(f"{prefix}_{projection.TERM_LABELS[term]}" for term in projection.TERMS)


#: The plug-in's rescue rows: ``W3`` is the control the error moves; the intercept and ``W1``
#: are unmoved and published as diagnostics.
PLUG_IN_CONTROL = ("W3",)


def fixed_roles() -> dict[str, tuple[str, str]]:
    """Each (B) cell: ``(family, role)``."""
    out: dict[str, tuple[str, str]] = {}
    for cell in fixed_cells():
        out[cell] = (BIAS, "positive")
    for cell in fixed_cells(f"{FIXED_LABEL}_rescue"):
        out[cell] = (BIAS, "positive")
    for term, cell in zip(projection.TERMS, fixed_cells(f"{FIXED_LABEL}_plug_in"), strict=True):
        out[cell] = (BIAS, "control") if term in PLUG_IN_CONTROL else (DIAGNOSTIC, DIAGNOSTIC)
    for cell in fixed_cells():
        out[f"{cell}__ep_minus_tmle"] = (DIAGNOSTIC, DIAGNOSTIC)
    return out


def group_cells(group: Group) -> dict[str, tuple[str, ...]]:
    """The property cells one group's fits fill, by family."""
    if group.kind == "fixed":
        out: dict[str, list[str]] = {}
        for cell, (family, _) in fixed_roles().items():
            out.setdefault(family, []).append(cell)
        return {family: tuple(cells) for family, cells in out.items()}
    cells = {ORACLE: tuple(oracle_cells(group)), NUISANCE: nuisance_cells(group)}
    if hessian_cells(group):
        cells[HESSIAN] = hessian_cells(group)
    return cells


def property_cells() -> dict[str, tuple[str, ...]]:
    out: dict[str, list[str]] = {}
    for group in GROUPS:
        for family, cells in group_cells(group).items():
            out.setdefault(family, []).extend(cells)
    return {family: tuple(cells) for family, cells in out.items()}


PROPERTY_CELLS = property_cells()


def growth_rows() -> list[tuple[str, tuple[int, int], str]]:
    """``(law, (1k, 4k), estimator)`` of every growth row, gated or reported."""
    return [
        (law.label, law.gated_n, estimator)
        for law in RUN_LAWS
        for estimator in ("ep", *(f"ep_{learner}" for learner in law.rescue_learners))
    ]


REPORTED_GROWTH_CELLS = frozenset(
    f"{law}__{estimator}_growth"
    for law, _, estimator in growth_rows()
    if estimator.removeprefix("ep_") in REPORTED_GROWTH
)


# ---------------------------------------------------------------- the study record

PRIMARY_GROUP = "continuous_obs_4k"
PRIMARY_SCENARIO = PRIMARY_GROUP
PRIMARY_REPLICATES = 2_400
PRIMARY_N = FIXED_N
SCENARIOS = {PRIMARY_GROUP: tuple(f"cate_projection[{term}]" for term in projection.TERMS)}
IMPLEMENTATION = "cleverly-ep-outcome-types"

STUDY = StudyRecord(
    name="EP learner on the outcome types its studies did not draw",
    slug=SLUG,
    artifacts=ROOT / "tests" / "canonical" / "ep_outcome_types",
    document="docs/technical-reference/method-evidence/ep-outcome-types.md",
    anchor="ep-learner-on-the-outcome-types-its-studies-did-not-draw",
    scenarios=SCENARIOS,
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=Margins(),
    implementation=IMPLEMENTATION,
    reference=None,
    failure_bound={IMPLEMENTATION: FAILURE_BOUND},
    modules=(
        "tests/studies/ep_outcome_types.py",
        "tests/studies/ep_outcome_types_properties.py",
        "tests/studies/ep_cate.py",
        "tests/studies/ep_cate_properties.py",
        "tests/studies/ep_crr.py",
        "tests/studies/conditional_projection.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
    ),
    runner_module="tests.studies.ep_outcome_types",
    properties_module="tests.studies.ep_outcome_types_properties",
    property_cells=PROPERTY_CELLS,
    bias_row_families=frozenset({BIAS}),
    calibration_efficiency_ratio=False,
    publication_policy="gated",
)

CONFIGURATION = {
    group.label: (
        f"{group.law} law, n={group.n}, R={group.replicates}, {group.kind}"
        + ("" if group.kind == "fixed" else f", {OUTER_FOLDS} outer folds, schedule k(n)")
    )
    for group in GROUPS
}


def draw_from_seed(label: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    """Draw one sample of a group (or of the primary scenario) from an explicit seed."""
    rng = np.random.default_rng(seed)
    if label in (PRIMARY_GROUP, FIXED_LABEL):
        return fixed_sample(n, rng), projection.truth(FIXED_LAW, "difference")
    return sample(LAW_BY_LABEL[GROUP_BY_LABEL[label].law], n, rng), {}


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


def primary_rows(
    frame: pd.DataFrame, truths: Mapping[str, float], scenario: str, replicate: int
) -> list[dict[str, Any]]:
    """One primary row per coefficient of the projection TMLE on (B)'s continuous law."""
    rows = []
    for term, estimate in fit_tmle(frame, replicate).items():
        name = f"cate_projection[{term}]"
        reference = float(truths[name])
        std_error, low, high = reported_inference(estimate)
        rows.append(
            {
                "implementation": IMPLEMENTATION,
                "scenario": scenario,
                "replicate": replicate,
                "n": len(frame),
                "estimand": name,
                "truth": reference,
                "estimate": float(estimate.psi),
                "inference_estimate": float(estimate.psi),
                "std_error": std_error,
                "ci_lower": low,
                "ci_upper": high,
                "inference_scale": "identity",
                "covered": int(low <= reference <= high),
                "initial_estimate": math.nan,
            }
        )
    return rows


def _primary_draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, index, n = key
    return draw_replicate(STUDY, draw_from_seed, scenario, n, index)


def _primary_replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    frame, truths = drawn
    return primary_rows(frame, truths, key[0], key[1])


def draw_and_fit(*, replicates: int, n: int, n_jobs: int = STUDY_JOBS) -> replication.PhaseResult:
    """Draw and fit every declared primary replication."""
    outcomes = replication.fit_primary(
        [(scenario, index, n) for scenario in STUDY.scenarios for index in range(replicates)],
        _primary_replicate,
        draw=_primary_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=IMPLEMENTATION,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    built = pd.DataFrame([row for records in outcomes.kept for row in records])
    return replication.result(outcomes, built.loc[:, list(REPLICATE_COLUMNS)])


# ---------------------------------------------------------------- the design numbers

#: The committed pilot summary (:mod:`tests.studies.ep_outcome_types_pilot`).
PILOT_CSV = ROOT / "tests" / "studies" / "ep_outcome_types_pilot.csv"


def pilot_rows() -> dict[tuple[str, str], dict[str, float]]:
    """``(group, statistic) -> {mean, sd, replicates}`` from the committed pilot."""
    return ep_crr._rows(PILOT_CSV)


def _seed(*parts: Any) -> int:
    return stream_seed(STUDY, "assurance", *parts)


def law_assurance(
    law: Law, pilot: Mapping[tuple[str, str], Mapping[str, float]], replicates: int
) -> dict[str, float]:
    """Every gate's and control's assurance on a curve law at ``R`` (``ep-cate``'s rule)."""
    small, large = (group_label(law.label, n) for n in law.gated_n)
    out: dict[str, float] = {}
    estimators = [("ep", THM5_MARGIN, "thm5", "growth")]
    for learner in law.rescue_learners:
        estimators.append(
            (f"ep_{learner}", RESCUE_MARGIN, f"rescue_{learner}", f"rescue_{learner}_growth")
        )
    for statistic, margin, gate, growth in estimators:
        out[gate] = ep_cate.gate_assurance(
            pilot[(large, statistic)], replicates, margin, below=True, seed=_seed(law.label, gate)
        )
        if statistic.removeprefix("ep_") in REPORTED_GROWTH:
            continue
        reading = ep_cate.growth_assurance(
            pilot[(small, statistic)],
            pilot[(large, statistic)],
            replicates,
            GROWTH_MARGIN,
            large_margin=margin,
            seed=_seed(law.label, growth),
        )
        out[growth] = reading["pass"]
        out[f"{growth}_reading_a"] = reading["reading_a"]
        out[f"{growth}_suspect"] = reading["suspect"]
    for learner in law.rescue_learners:
        control = f"control_{learner}"
        out[control] = ep_cate.gate_assurance(
            pilot[(large, f"t_{learner}")],
            replicates,
            RESCUE_MARGIN,
            below=False,
            seed=_seed(law.label, control),
        )
    return out


def law_product(gates: Mapping[str, float]) -> float:
    """The product of every gate's and control's assurance (growth readings left out)."""
    return float(np.prod([gates[name] for name in ep_cate.gate_names(gates)]))


def sized_replicates(
    law: Law, pilot: Mapping[tuple[str, str], Mapping[str, float]]
) -> tuple[int, bool]:
    """The smallest candidate ``R`` whose product reaches :data:`LAW_TARGET` (plan section 4)."""
    for replicates in R_CANDIDATES:
        if law_product(law_assurance(law, pilot, replicates)) >= LAW_TARGET:
            return replicates, True
    return R_CANDIDATES[-1], False


def mutation_detected(
    law: Law, pilot: Mapping[tuple[str, str], Mapping[str, float]], replicates: int
) -> float:
    """P(the offset rescue gate goes red under the unit-weight mutation) at ``R``."""
    row = pilot[(group_label(law.label, 4_000), "ep_offset_unit_weight")]
    return 1.0 - ep_cate.gate_assurance(
        row, replicates, RESCUE_MARGIN, below=True, seed=_seed(law.label, "unit_weight")
    )


def fixed_standardized(
    pilot: Mapping[tuple[str, str], Mapping[str, float]], estimator: str, term: str
) -> float:
    """A (B) estimator's standardized bias at the pilot: its mean error over its own SD."""
    row = pilot[(FIXED_LABEL, f"{estimator}_{projection.TERM_LABELS[term]}")]
    return row["mean"] / row["sd"]


def fixed_gates(
    pilot: Mapping[tuple[str, str], Mapping[str, float]], replicates: int
) -> dict[str, float]:
    """(B)'s pass probabilities at ``R``: every EP row, the rescue rows, the ``W3`` control.

    Each is a pass probability at the pilot point (the pilot's standardized bias taken as the
    truth), not an assurance over the pilot's uncertainty as the curve laws' numbers are: the
    bias rows' endpoint has no pilot-SD term to integrate.  The pilot's EP intercept at
    ``-0.128`` SD sits furthest from zero; an independent 1,200-draw probe read it at
    ``-0.0001`` SD (X159 design re-review rev 4.1, item 2), so the pilot's reading is noise
    and the point probability is conservative there.
    """
    out = {}
    for term in projection.TERMS:
        label = projection.TERM_LABELS[term]
        for estimator in ("ep", "ep_rescue"):
            bias = fixed_standardized(pilot, estimator, term)
            out[f"{estimator}_{label}"] = projection.bias_pass_probability(
                bias, replicates, control=False
            )
    for term in PLUG_IN_CONTROL:
        bias = fixed_standardized(pilot, "plug_in_rescue", term)
        out[f"control_{term}"] = projection.bias_pass_probability(bias, replicates, control=True)
    return out


def fixed_replicates(
    pilot: Mapping[tuple[str, str], Mapping[str, float]],
) -> tuple[int, bool]:
    for replicates in FIXED_CANDIDATES:
        if float(np.prod(list(fixed_gates(pilot, replicates).values()))) >= LAW_TARGET:
            return replicates, True
    return FIXED_CANDIDATES[-1], False


#: The coefficient (B)'s 1/pi witness reads, declared before the run (X159 plan rev 4,
#: section 3 (B)).
WITNESS_TERM = "(intercept)"


def fixed_mutation_detected(
    pilot: Mapping[tuple[str, str], Mapping[str, float]], replicates: int
) -> float:
    """A lower bound on (B)'s 1/pi witness at ``R``: P(the mutated EP's intercept row fails).

    The witness is the family event: some gated EP rescue coefficient's 99% interval of the
    standardized bias falls outside ``+-0.25`` under the mutation, which turns the rescue
    family red.  Its probability is at least that of the declared coefficient's row, which is
    what this returns, so it needs no assumption on how the coefficients' errors depend.

    The error is almost linear in ``W3``, which the basis spans, so the arm-wise debiasing
    without ``1 / pi`` still removes most of it from the ``W3`` slope; the displacement lands
    on the intercept, where the ``1 / pi`` tilt of each arm's covariate law moves the arm
    means.  The witness is that row (:data:`WITNESS_TERM`).
    """
    bias = fixed_standardized(pilot, "ep_rescue_unit_weight", WITNESS_TERM)
    return 1.0 - projection.bias_pass_probability(bias, replicates, control=False)


def primary_gates(pilot: Mapping[tuple[str, str], Mapping[str, float]]) -> dict[str, float]:
    """The primary TMLE rows' bias pass probabilities at :data:`PRIMARY_REPLICATES`.

    The primary is the projection TMLE on (B)'s law, so the pilot's ``tmle_*`` errors read its
    standardized bias, at the pilot point as :func:`fixed_gates`.  These enter the whole-study
    product.  The primary's coverage floor and SE-ratio screen are not in it: the pilot did not
    record the TMLE's intervals.  A red primary coverage or SE row is a finding against the
    projection TMLE on this law, read as such, and moves no EP verdict.
    """
    out = {}
    for term in projection.TERMS:
        bias = fixed_standardized(pilot, "tmle", term)
        out[f"tmle_{projection.TERM_LABELS[term]}"] = projection.bias_pass_probability(
            bias, PRIMARY_REPLICATES, control=False
        )
    return out


#: The committed oracle-only pilot of the signal floor (:func:`oracle_ise_draws`).
FLOOR_CSV = ROOT / "tests" / "studies" / "ep_outcome_types_floor.csv"
#: Draws per law of the floor pilot: the oracle needs no nuisance fit, so the denominator is
#: read to about 1% instead of the curve pilot's 30 draws.
FLOOR_DRAWS = 200


def oracle_ise_draws(law: Law, n: int, draws: int) -> np.ndarray:
    """The oracle's ISE on ``draws`` fresh samples of ``law`` at ``n`` (stream ``floor_pilot``).

    The oracle is fitted on the declared schedule's sieve member at ``n``, exactly as
    :func:`curves` fits it, at the true nuisances; no EP fit is needed.
    """
    mods = modifiers(law)
    basis = Sieve.default(mods, max_size=SIEVE_MAX, size=schedule).at(n)
    points = ise_points(law)
    at_points = np.asarray(
        basis.evaluate(pd.DataFrame(points, columns=list(law.columns)), mods), dtype=float
    )
    truth = target(law, points)
    out = np.empty(draws)
    for r in range(draws):
        seed = stream_seed(STUDY, "floor_pilot", law.label, n, r)
        frame = sample(law, n, np.random.default_rng(seed))
        design = np.asarray(basis.evaluate(frame.loc[:, list(law.columns)], mods), dtype=float)
        if law.outcome == BINARY:
            beta = _least_squares(design, oracle_target(law, frame))
        else:
            w = frame.loc[:, list(law.columns)].to_numpy()
            one, zero = arm_means(law, w)
            start, _ = oracle_fit(design, one, zero, np.zeros(design.shape[1]))
            beta, _ = oracle_fit(design, *oracle_pseudo(law, frame), start)
        out[r] = np.mean((at_points @ beta - truth) ** 2)
    return out


def floor_rows() -> dict[str, dict[str, float]]:
    """Law -> ``{mean, se, draws}`` of the oracle's ISE at n = 4,000, from :data:`FLOOR_CSV`."""
    frame = pd.read_csv(FLOOR_CSV)
    return {
        str(row["law"]): {
            "mean": float(row["mean"]),
            "se": float(row["se"]),
            "draws": int(row["draws"]),
        }
        for _, row in frame.iterrows()
    }


def signal_ratios() -> dict[str, dict[str, float]]:
    """``Var(target) / mean oracle ISE`` at n = 4,000 per curve law (plan section 2).

    ``lower`` divides by the floor pilot's one-sided 95% upper limit of the oracle's mean ISE,
    so a law clears its floor only when the pilot's own error cannot account for it.
    """
    out = {}
    for law in LAWS:
        row = floor_rows()[law.label]
        variance = signal(law)
        out[law.label] = {
            "ratio": variance / row["mean"],
            "lower": variance / (row["mean"] + 1.645 * row["se"]),
        }
    return out


def cost_hours(pilot: Mapping[tuple[str, str], Mapping[str, float]]) -> dict[str, float]:
    """CPU-hours of the declared run, from the pilot's per-replicate seconds.

    A descriptive 2,000-row group is costed at the mean of its law's two gated ends.
    """
    total = 0.0
    for group in GROUPS:
        if group.kind == "fixed":
            total += pilot[(FIXED_LABEL, "seconds")]["mean"] * group.replicates
            continue
        if group.kind == "descriptive":
            law = LAW_BY_LABEL[group.law]
            ends = [pilot[(group_label(law.label, n), "seconds")]["mean"] for n in law.gated_n]
            total += float(np.mean(ends)) * group.replicates
            continue
        total += pilot[(group.label, "seconds")]["mean"] * group.replicates
    total += PRIMARY_REPLICATES * pilot[(FIXED_LABEL, "tmle_seconds")]["mean"]
    hours = total / 3600.0
    return {"cpu_hours": hours, "wall_hours_4": hours / 4.0, "wall_hours_16": hours / 16.0}


def design_numbers() -> dict[str, Any]:
    """Every computed number the declaration fixes before the run."""
    pilot = pilot_rows()
    laws = {}
    for law in RUN_LAWS:
        replicates, powered = sized_replicates(law, pilot)
        gates = law_assurance(law, pilot, replicates)
        laws[law.label] = {
            "replicates": replicates,
            "powered": powered,
            "assurance": gates,
            "product": law_product(gates),
        }
        if law.rescue:
            laws[law.label]["mutation_detected"] = mutation_detected(law, pilot, replicates)
    primary = primary_gates(pilot)
    replicates, powered = fixed_replicates(pilot)
    gates = fixed_gates(pilot, replicates)
    fixed = {
        "replicates": replicates,
        "powered": powered,
        "gates": gates,
        "product": float(np.prod(list(gates.values()))),
        "mutation_detected": fixed_mutation_detected(pilot, replicates),
    }
    whole = float(
        np.prod([row["product"] for row in laws.values()])
        * fixed["product"]
        * float(np.prod(list(primary.values())))
    )
    return {
        "laws": laws,
        "fixed": fixed,
        "primary": primary,
        "whole_study": whole,
        "signal": signal_ratios(),
        "not_run": {
            law.label: law_product(law_assurance(law, pilot, R_CANDIDATES[-1]))
            for law in LAWS
            if law not in RUN_LAWS
        },
        "cost": cost_hours(pilot),
        "confidence": CONFIDENCE,
    }
