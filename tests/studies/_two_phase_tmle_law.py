r"""The laws, the fits and the exact-law constants of ``two-phase-tmle`` (X7 study S1).

Two families of two-phase cohorts, each with its own seed stream (plan Section 5, S1).

**Shift family** (Hejazi et al. 2021, Section 4.1, with a stronger sampling law):

.. math::

    W_1 \sim N(3, 1),\ W_2 \sim \mathrm{Bern}(0.6),\ W_3 \sim \mathrm{Bern}(0.3),\
    A \mid W \sim N(2(W_2 + W_3), 1),\
    Y \mid A, W \sim \mathrm{Bern}(\operatorname{expit}(s(W) - A)),\ s(W) = (W_1 + W_2 + W_3)/3,

    C \mid Y, W \sim \mathrm{Bern}(\operatorname{expit}(\alpha + s(W) + Y)).

:data:`SHIFT_ALPHA` sets the phase-two share to 0.30. ``V = (W, Y)``, and ``A`` is recorded on
phase two only. The target is the additive shift by :data:`DELTA`, ``E[Q(A + 0.5, W)]``.

**Case-cohort family**:

.. math::

    W_1 \sim N(0, 1),\ W_2 \sim \mathrm{Bern}(0.5),\
    A \mid W \sim \mathrm{Bern}(\operatorname{expit}(-0.2 + 0.5 W_1 + 0.6 W_2)),\
    Y \mid A, W \sim \mathrm{Bern}(\operatorname{expit}(\gamma + 0.8 A + 0.7 W_1 + 0.8 W_2)).

:data:`CASE_GAMMA` sets the prevalence to 0.15. Every case is sampled with certainty and a
control with :math:`\operatorname{expit}(\alpha + \beta W_1)`, :data:`CASE_BETA` = 0.8, and
:data:`CASE_ALPHA` sets the controls' mean rate to 0.25, so the phase-two share is
:math:`0.15 + 0.85 \times 0.25 = 0.3625`. ``V = (W_1, Y)``, and ``W_2`` and ``A`` are recorded on
phase two only. The target is the ATE.

Every constant is exact: the integrals over :math:`W_1` and the Gaussian dose are Gauss-Hermite
quadrature at :data:`NODES` nodes (the integrands are smooth, so the error is far below 1e-12),
and the binary coordinates are summed. ``test_two_phase_tmle_design`` recomputes each constant
and checks it against a Monte Carlo at :math:`10^6`.

**Arms.** Each draw fits seven arms (:data:`ARMS`):

``augmented_declared``, ``augmented_parametric``, ``augmented_booster``
    The augmented two-phase TMLE with the sampling probability declared (the true
    :math:`\pi`), fitted by the correct parametric model (a logistic on ``V`` on the shift
    family; on the case-cohort family the declared mixture, every case certain and a logistic
    on :math:`W_1` among controls), or fitted by a shallow regularized booster.
``reweighted_declared``, ``reweighted_parametric``, ``reweighted_booster``
    The library's TMLE on the phase-two rows at fixed weights :math:`1/\pi` or
    :math:`1/\pi_n`, with no tilt and no augmentation (pass 1 alone, by the deletion
    equivalence of T-A7b).
``complete_case``
    The unweighted TMLE on the phase-two rows, with an outcome model that is correct for the
    phase-two law, so that its limit is the phase-two functional exactly.

The outcome and treatment learners are correct for the full-data law in every other arm: a
logistic regression on ``[A, W]`` for the outcome, the law's binned normal dose density on the
shift family (:class:`OracleDoseDensity`, the known density on the fit's grid) and a logistic
regression on ``W`` on the case-cohort family. The phase-one regression of ``G`` is a degree-2
least-squares fit on ``V``, which need not be correct: it moves efficiency, not consistency.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from scipy import optimize
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly.estimators import TMLE
from cleverly.exceptions import PositivityWarning
from cleverly.interventions import Shift
from cleverly.learners.density import bin_edges

#: The families, each a primary scenario with its own seed stream.
FAMILIES = ("shift", "case_cohort")
#: The gating cohort size and the reporting-only one.
N = 4_000
N_SMALL = 1_000
#: The shift.
DELTA = 0.5
#: The share of phase two on the shift family, and the controls' mean rate on the case-cohort.
SHIFT_SHARE = 0.30
CASE_PREVALENCE = 0.15
CASE_CONTROL_RATE = 0.25
CASE_BETA = 0.8
#: Gauss-Hermite nodes of every exact integral.
NODES = 80
_Z, _ZW = hermegauss(NODES)
_ZW = _ZW / _ZW.sum()

#: The arms, in the order every draw fits them.
ROUTES = ("declared", "parametric", "booster")
ARMS = (
    *(f"augmented_{route}" for route in ROUTES),
    *(f"reweighted_{route}" for route in ROUTES),
    "complete_case",
)
#: The target of each family, as the fit reports it.
ESTIMAND = {"shift": "ey_policy[+0.5]", "case_cohort": "ate"}
#: The density grid of the shift family's known density.
DENSITY_BINS = 320
#: The shallow regularized booster of the flexible route (``guide/studies.md``, design rules).
BOOSTER = {"max_depth": 2, "learning_rate": 0.05, "max_iter": 200, "l2_regularization": 1.0}


# ----------------------------------------------------------------- the shift family


def shift_score(w1: Any, w2: Any, w3: Any) -> Any:
    """``s(W) = (W_1 + W_2 + W_3) / 3``."""
    return (np.asarray(w1, dtype=float) + np.asarray(w2, dtype=float) + w3) / 3.0


def shift_dose_mean(w2: Any, w3: Any) -> Any:
    """``E[A | W] = 2 (W_2 + W_3)``."""
    return 2.0 * (np.asarray(w2, dtype=float) + np.asarray(w3, dtype=float))


def shift_outcome(a: Any, s: Any) -> Any:
    """``P(Y = 1 | A, W) = expit(s(W) - A)``."""
    return expit(np.asarray(s, dtype=float) - np.asarray(a, dtype=float))


def _shift_cells() -> list[tuple[float, float, float]]:
    """``(w2, w3, probability)`` of the binary covariates."""
    return [(w2, w3, (0.6 if w2 else 0.4) * (0.3 if w3 else 0.7)) for w2 in (0, 1) for w3 in (0, 1)]


def _shift_expect(function: Any) -> float:
    """``E[f(W_1, W_2, W_3, A)]`` under the full-data law, by quadrature."""
    w1 = 3.0 + _Z[:, None]
    total = 0.0
    for w2, w3, mass in _shift_cells():
        a = shift_dose_mean(w2, w3) + _Z[None, :]
        values = function(w1, w2, w3, a)
        total += mass * float(np.sum(_ZW[:, None] * _ZW[None, :] * values))
    return total


def shift_sampling(alpha: float, s: Any, y: Any) -> Any:
    """``P(C = 1 | W, Y)`` of the shift family."""
    return expit(alpha + np.asarray(s, dtype=float) + np.asarray(y, dtype=float))


def _shift_share(alpha: float) -> float:
    def sampled(w1: Any, w2: Any, w3: Any, a: Any) -> Any:
        s = shift_score(w1, w2, w3)
        q = shift_outcome(a, s)
        return q * shift_sampling(alpha, s, 1.0) + (1.0 - q) * shift_sampling(alpha, s, 0.0)

    return _shift_expect(sampled)


def solve_shift_alpha() -> float:
    """The intercept that sets the shift family's phase-two share to :data:`SHIFT_SHARE`."""
    return float(optimize.brentq(lambda a: _shift_share(a) - SHIFT_SHARE, -10.0, 5.0, xtol=1e-14))


def shift_truth() -> float:
    """``E[Q(A + delta, W)]``, by quadrature."""
    return _shift_expect(lambda w1, w2, w3, a: shift_outcome(a + DELTA, shift_score(w1, w2, w3)))


# ----------------------------------------------------------------- the case-cohort family


def case_treatment(w1: Any, w2: Any) -> Any:
    """``P(A = 1 | W)``."""
    return expit(-0.2 + 0.5 * np.asarray(w1, dtype=float) + 0.6 * np.asarray(w2, dtype=float))


def case_outcome(gamma: float, a: Any, w1: Any, w2: Any) -> Any:
    """``P(Y = 1 | A, W)``."""
    return expit(
        gamma
        + 0.8 * np.asarray(a, dtype=float)
        + 0.7 * np.asarray(w1, dtype=float)
        + 0.8 * np.asarray(w2, dtype=float)
    )


def _case_expect(function: Any) -> float:
    """``E[f(W_1, W_2, A)]`` under the full-data law, by quadrature over ``W_1``."""
    total = 0.0
    for w2 in (0.0, 1.0):
        g = case_treatment(_Z, w2)
        for a, share in ((1.0, g), (0.0, 1.0 - g)):
            total += 0.5 * float(np.sum(_ZW * share * function(_Z, w2, a)))
    return total


def solve_case_gamma() -> float:
    """The intercept that sets the prevalence to :data:`CASE_PREVALENCE`."""

    def prevalence(gamma: float) -> float:
        return _case_expect(lambda w1, w2, a: case_outcome(gamma, a, w1, w2))

    return float(optimize.brentq(lambda g: prevalence(g) - CASE_PREVALENCE, -10.0, 5.0, xtol=1e-14))


def case_control_sampling(alpha: float, w1: Any) -> Any:
    """``P(C = 1 | W_1, Y = 0)``: a control's sampling probability."""
    return expit(alpha + CASE_BETA * np.asarray(w1, dtype=float))


def solve_case_alpha(gamma: float) -> float:
    """The intercept that sets the controls' mean sampling rate to :data:`CASE_CONTROL_RATE`."""

    def rate(alpha: float) -> float:
        def sampled(w1: Any, w2: Any, a: Any) -> Any:
            controls = 1.0 - case_outcome(gamma, a, w1, w2)
            return controls * case_control_sampling(alpha, w1)

        return _case_expect(sampled) / (1.0 - CASE_PREVALENCE)

    return float(optimize.brentq(lambda a: rate(a) - CASE_CONTROL_RATE, -10.0, 5.0, xtol=1e-14))


def case_truth(gamma: float) -> float:
    """The ATE, by quadrature."""
    return _case_expect(
        lambda w1, w2, a: case_outcome(gamma, 1.0, w1, w2) - case_outcome(gamma, 0.0, w1, w2)
    )


#: The constants, fixed here and recomputed by ``test_two_phase_tmle_design``.
SHIFT_ALPHA = -2.6289035754
SHIFT_TRUTH = 0.3328438749
CASE_GAMMA = -2.8654690049
CASE_ALPHA = -1.1518330349
CASE_TRUTH = 0.0877072842
TRUTH = {"shift": SHIFT_TRUTH, "case_cohort": CASE_TRUTH}


# ----------------------------------------------------------------- draws


def draw(family: str, n: int, seed: int) -> pd.DataFrame:
    """One cohort of ``n`` rows, the phase-two columns missing off phase two.

    The frame carries the true sampling probability ``pi`` (declared on the declared route)
    and, on the case-cohort family, the certainty column ``case``, a copy of ``Y``.
    """
    rng = np.random.default_rng(seed)
    if family == "shift":
        w1 = rng.normal(3.0, 1.0, n)
        w2 = rng.binomial(1, 0.6, n).astype(float)
        w3 = rng.binomial(1, 0.3, n).astype(float)
        a = shift_dose_mean(w2, w3) + rng.normal(size=n)
        s = shift_score(w1, w2, w3)
        y = rng.binomial(1, shift_outcome(a, s)).astype(float)
        pi = shift_sampling(SHIFT_ALPHA, s, y)
        c = rng.binomial(1, pi).astype(float)
        return pd.DataFrame(
            {
                "W1": w1,
                "W2": w2,
                "W3": w3,
                "A": np.where(c == 1.0, a, np.nan),
                "Y": y,
                "C": c,
                "pi": pi,
            }
        )
    if family == "case_cohort":
        w1 = rng.normal(size=n)
        w2 = rng.binomial(1, 0.5, n).astype(float)
        a = rng.binomial(1, case_treatment(w1, w2)).astype(float)
        y = rng.binomial(1, case_outcome(CASE_GAMMA, a, w1, w2)).astype(float)
        pi = np.where(y == 1.0, 1.0, case_control_sampling(CASE_ALPHA, w1))
        c = np.where(y == 1.0, 1.0, rng.binomial(1, pi).astype(float))
        return pd.DataFrame(
            {
                "W1": w1,
                "W2": np.where(c == 1.0, w2, np.nan),
                "A": np.where(c == 1.0, a, np.nan),
                "Y": y,
                "C": c,
                "pi": pi,
                "case": y.copy(),
            }
        )
    raise KeyError(f"two-phase-tmle has no family {family!r}")


# ----------------------------------------------------------------- learners and fits


class OracleDoseDensity(ClassifierMixin, BaseEstimator):
    """The shift family's normal dose density as pooled-hazard probabilities on ``edges``.

    The design is ``[W1, W2, W3, bin]``; ``A | W ~ N(2 (W2 + W3), 1)`` is the full-data
    density, which the augmented and reweighted arms target. The complete-case arm reads it
    too: it is wrong for phase two there, and the arm leans on its correct outcome model.
    """

    #: The exact density of the law, read by the support key.
    cleverly_density = "known"

    def __init__(self, edges: tuple[float, ...] = ()) -> None:
        self.edges = edges

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleDoseDensity:
        del X, y, sample_weight
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        mean = shift_dose_mean(design[:, 1], design[:, 2])
        index = np.rint(design[:, 3]).astype(int)
        edges = np.asarray(self.edges, dtype=float)
        last = len(edges) - 2
        lower = np.where(index == 0, -np.inf, edges[index])
        upper = np.where(index == last, np.inf, edges[index + 1])
        stopped = norm.cdf(upper - mean) - norm.cdf(lower - mean)
        survived = 1.0 - norm.cdf(lower - mean)
        hazard = np.divide(stopped, survived, out=np.zeros_like(stopped), where=survived > 0)
        hazard = np.clip(hazard, 1e-12, 1.0 - 1e-12)
        return np.column_stack([1.0 - hazard, hazard])


class OffsetLogistic(ClassifierMixin, BaseEstimator):
    """An unpenalised logistic regression on the design plus one known column.

    The complete-case arm's outcome model: on phase two, :math:`\\operatorname{logit} P(Y = 1
    \\mid A, W, C = 1)` is the full-data logit plus a known function of ``V``
    (:func:`phase_two_logit_shift`), so this model is correct there and the arm's limit is the
    phase-two functional exactly.
    """

    def __init__(self, family: str = "shift") -> None:
        self.family = family

    def _design(self, X: Any) -> np.ndarray:
        design = np.asarray(X, dtype=float)
        return np.column_stack([design, phase_two_logit_shift(self.family, design)])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OffsetLogistic:
        self.model_ = LogisticRegression(C=np.inf, max_iter=5000).fit(
            self._design(X), np.asarray(y, dtype=float), sample_weight=sample_weight
        )
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(self._design(X))


def phase_two_logit_shift(family: str, design: np.ndarray) -> np.ndarray:
    """``logit P(Y=1 | A, W, C=1) - logit P(Y=1 | A, W)`` at the outcome design ``[A, W]``.

    Shift: ``log(pi(W, 1) / pi(W, 0))``. Case-cohort: ``-log pi(W_1, 0)``, since cases are
    certain.
    """
    if family == "shift":
        s = shift_score(design[:, 1], design[:, 2], design[:, 3])
        return np.log(shift_sampling(SHIFT_ALPHA, s, 1.0) / shift_sampling(SHIFT_ALPHA, s, 0.0))
    return -np.log(case_control_sampling(CASE_ALPHA, design[:, 1]))


def _flat() -> LogisticRegression:
    return LogisticRegression(C=np.inf, max_iter=5000)


def _booster(seed: int) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**BOOSTER, random_state=seed)


def _covariates(family: str) -> list[str]:
    return ["W1", "W2", "W3"] if family == "shift" else ["W1", "W2"]


def _phase_one(family: str) -> list[str]:
    return ["W1", "W2", "W3", "Y"] if family == "shift" else ["W1", "Y", "case"]


def _base(family: str, frame: pd.DataFrame, seed: int, **options: Any) -> TMLE:
    settings: dict[str, Any] = {
        "outcome_learner": _flat(),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": seed,
    }
    if family == "shift":
        edges = tuple(float(v) for v in bin_edges(frame["A"].dropna().to_numpy(), DENSITY_BINS))
        settings.update(
            treatment_learner=OracleDoseDensity(edges),
            policies=[Shift(DELTA, cap=None)],
            density_bins=DENSITY_BINS,
        )
    else:
        settings.update(treatment_learner=_flat(), estimands=("ate", "ey1", "ey0"))
    settings.update(options)
    return TMLE(**settings)


def sampling_fit(family: str, route: str, frame: pd.DataFrame, seed: int) -> np.ndarray:
    """``pi`` on the phase-two rows: declared, or fitted on the rows a route's model reads.

    The reweighted arms divide by this; the augmented arms fit their own inside the design.
    """
    selected = frame["C"].to_numpy() == 1.0
    if route == "declared":
        return frame["pi"].to_numpy()[selected]
    columns = ["W1", "W2", "W3", "Y"] if family == "shift" else ["W1"]
    free = np.ones(len(frame), dtype=bool) if family == "shift" else frame["Y"].to_numpy() == 0.0
    learner = _flat() if route == "parametric" else _booster(seed)
    learner.fit(frame.loc[free, columns].to_numpy(), frame["C"].to_numpy()[free])
    fitted = learner.predict_proba(frame.loc[selected, columns].to_numpy())[:, 1]
    if family == "case_cohort":
        fitted = np.where(frame["Y"].to_numpy()[selected] == 1.0, 1.0, fitted)
    return fitted


@dataclass(frozen=True)
class Planned:
    """One arm's fit, before it runs: the estimator, the rows it reads and its fit arguments."""

    estimator: TMLE
    frame: pd.DataFrame
    arguments: dict[str, Any]
    #: The smallest sampling probability a reweighted arm divides by (``nan`` elsewhere).
    pi_min: float


def estimator(arm: str, family: str, frame: pd.DataFrame, seed: int) -> Planned:
    """The estimator of one arm on one cohort, unfitted."""
    common: dict[str, Any] = {"outcome": "Y", "treatment": "A", "covariates": _covariates(family)}
    if arm.startswith("augmented_"):
        route = arm.removeprefix("augmented_")
        options: dict[str, Any] = {
            "phase_one_learner": make_pipeline(PolynomialFeatures(2), LinearRegression())
        }
        arguments: dict[str, Any] = {**common, "phase_two": "C", "phase_one": _phase_one(family)}
        if family == "case_cohort":
            arguments["certain"] = "case"
        if route == "declared":
            arguments["sampling_probability"] = "pi"
        else:
            options["sampling_learner"] = _flat() if route == "parametric" else _booster(seed)
        return Planned(_base(family, frame, seed, **options), frame, arguments, float("nan"))
    kept = frame[frame["C"].to_numpy() == 1.0].copy()
    if arm == "complete_case":
        planned = _base(family, kept, seed, outcome_learner=OffsetLogistic(family))
        return Planned(planned, kept, common, float("nan"))
    if not arm.startswith("reweighted_"):
        raise KeyError(f"two-phase-tmle has no arm {arm!r}")
    pi = sampling_fit(family, arm.removeprefix("reweighted_"), frame, seed)
    kept["w"] = 1.0 / pi
    return Planned(_base(family, kept, seed), kept, {**common, "weights": "w"}, float(pi.min()))


#: The per-fit readings :func:`fit` returns beside the result, in order.
HARNESS = ("pi_min", "bound_share", "sampled_at_bound", "tilt_steps", "tilt_score")


def fit(arm: str, family: str, frame: pd.DataFrame, seed: int) -> tuple[Any, dict[str, float]]:
    """Fit one arm on one cohort: its single result and its :data:`HARNESS` readings.

    ``pi_min`` is the smallest sampling probability the fit read: on the augmented arms the
    fitted or declared probability on the free rows (``extra["two_phase"]["sampling_range"]``),
    on a reweighted arm the smallest ``pi`` it divides by, and ``nan`` on the complete-case arm.
    The tilt's readings come from ``extra["two_phase"]`` on the augmented arms and are ``nan``
    elsewhere: ``bound_share``, the share of free rows the tilt left at the lower sampling bound;
    ``sampled_at_bound``, how many of those rows are sampled (``C = 1``), read from the fit's
    weights :math:`C / \\pi^*` at or above one over the bound (an unsampled row at the bound
    enters neither pass, so only these move the estimate);
    ``tilt_steps``, its Newton steps (at most ``MAX_TILT_STEPS``); and ``tilt_score``, its
    largest score over that score's tolerance, at most 1 on a fit that returns.

    A failure is re-raised unchanged, with a note naming the arm: the replication loop judges it
    by its class and innermost frame (``tests/studies/evidence/replication.py``), so a
    recordable failure costs the draw one replicate of its family under the study's failure
    bound, and the pilot counts it against the arm.
    """
    planned = estimator(arm, family, frame, seed)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PositivityWarning)
            result = planned.estimator.fit(planned.frame, **planned.arguments).single()
    except Exception as error:
        error.add_note(f"two-phase-tmle: arm {arm!r} on {family!r}")
        raise
    readings = dict.fromkeys(HARNESS, float("nan"))
    readings["pi_min"] = planned.pi_min
    if arm.startswith("augmented_"):
        tilt = result.extra["two_phase"]
        scores = np.abs(np.asarray(tilt["tilt_scores"], dtype=float))
        tolerances = np.asarray(tilt["tilt_tolerances"], dtype=float)
        readings["pi_min"] = float(tilt["sampling_range"][0])
        readings["bound_share"] = float(tilt["bound_share"])
        weights = np.asarray(result.data.weights, dtype=float)
        ceiling = (1.0 - 1e-9) / float(tilt["sampling_bounds"][0])
        readings["sampled_at_bound"] = float(np.sum(weights >= ceiling))
        readings["tilt_steps"] = float(tilt["tilt_steps"])
        readings["tilt_score"] = float(np.max(scores / tolerances)) if scores.size else 0.0
    return result, readings


#: The reported nuisance error of a fitted sampling probability (``guide/studies.md``,
#: "Nuisances in estimator studies"): its RMS error against the law's ``pi`` and the range of the
#: ratio ``pi_n / pi``, on the rows the sampling model fits. Read on the fitted-route arms only.
NUISANCE = ("pi_rmse", "pi_ratio_min", "pi_ratio_max")


def nuisance_error(
    arm: str, family: str, result: Any, frame: pd.DataFrame, seed: int
) -> dict[str, float]:
    """The :data:`NUISANCE` readings of one arm's sampling fit against the frame's true ``pi``.

    On an augmented fitted arm, :math:`\\pi_n` is the fit's own bounded probability before the
    tilt (``result.nuisance.design.initial``) on every row not certain. On a reweighted fitted
    arm it is :func:`sampling_fit` at the same learner and seed, on the phase-two rows not
    certain. Every reading is ``nan`` on a declared, complete-case or other arm. The readings
    are reported and gate nothing: they tell a learner miss apart from an estimator defect.
    """
    out = dict.fromkeys(NUISANCE, float("nan"))
    route = arm.split("_", 1)[1] if "_" in arm else ""
    if route not in ("parametric", "booster"):
        return out
    truth = frame["pi"].to_numpy(dtype=float)
    certain = (
        frame["Y"].to_numpy() == 1.0 if family == "case_cohort" else np.zeros(len(frame), bool)
    )
    if arm.startswith("augmented_"):
        fitted = np.asarray(result.nuisance.design.initial, dtype=float)
        rows = ~certain
    else:
        selected = frame["C"].to_numpy() == 1.0
        fitted = np.full(len(frame), np.nan)
        fitted[selected] = sampling_fit(family, route, frame, seed)
        rows = selected & ~certain
    ratio = fitted[rows] / truth[rows]
    out["pi_rmse"] = float(np.sqrt(np.mean((fitted[rows] - truth[rows]) ** 2)))
    out["pi_ratio_min"] = float(ratio.min())
    out["pi_ratio_max"] = float(ratio.max())
    return out


# ----------------------------------------------------------------- exact readings


def _shift_conditionals() -> list[dict[str, Any]]:
    """Per covariate cell and ``W_1`` node: ``P(W)``, ``P(Y | W)``, ``E[D^F | W, Y]``,
    ``E[(D^F)^2 | W, Y]`` and ``pi(W, Y)``, by quadrature over the dose."""
    w1 = 3.0 + _Z
    out = []
    for w2, w3, mass in _shift_cells():
        mu = float(shift_dose_mean(w2, w3))
        s = shift_score(w1, w2, w3)[:, None]
        a = mu + _Z[None, :]
        q = shift_outcome(a, s)
        ratio = norm.pdf(a - DELTA - mu) / norm.pdf(a - mu)
        for y in (0.0, 1.0):
            like = (q if y else 1.0 - q) * _ZW[None, :]
            curve = ratio * (y - q) + shift_outcome(a + DELTA, s) - SHIFT_TRUTH
            p_y = like.sum(axis=1)
            out.append(
                {
                    "weight": mass * _ZW * p_y,
                    "h": (like * curve).sum(axis=1) / p_y,
                    "m2": (like * curve**2).sum(axis=1) / p_y,
                    "pi": shift_sampling(SHIFT_ALPHA, s[:, 0], y),
                    "design": np.column_stack(
                        [
                            np.ones(NODES),
                            w1,
                            np.full(NODES, w2),
                            np.full(NODES, w3),
                            np.full(NODES, y),
                        ]
                    ),
                    "free": np.ones(NODES, dtype=bool),
                }
            )
    return out


def _case_conditionals() -> list[dict[str, Any]]:
    """The case-cohort analogue of :func:`_shift_conditionals`, summing over ``(W_2, A)``."""
    out = []
    for y in (0.0, 1.0):
        p_y = np.zeros(NODES)
        first = np.zeros(NODES)
        second = np.zeros(NODES)
        for w2 in (0.0, 1.0):
            g = case_treatment(_Z, w2)
            q1, q0 = case_outcome(CASE_GAMMA, 1.0, _Z, w2), case_outcome(CASE_GAMMA, 0.0, _Z, w2)
            for a, share in ((1.0, g), (0.0, 1.0 - g)):
                qa = q1 if a else q0
                like = 0.5 * share * (qa if y else 1.0 - qa)
                clever = a / g - (1.0 - a) / (1.0 - g)
                curve = clever * (y - qa) + q1 - q0 - CASE_TRUTH
                p_y += like
                first += like * curve
                second += like * curve**2
        out.append(
            {
                "weight": _ZW * p_y,
                "h": first / p_y,
                "m2": second / p_y,
                "pi": np.ones(NODES) if y else case_control_sampling(CASE_ALPHA, _Z),
                "design": np.column_stack([np.ones(NODES), _Z]),
                "free": np.full(NODES, not y),
            }
        )
    return out


def exact_readings(family: str) -> dict[str, float]:
    """The exact-law SDs and ratios of the arms, by quadrature (per cohort row).

    ``efficient_sd``: the SD of the observed-data EIF
    :math:`D = (C/\\pi) D^F - (C/\\pi - 1) h(V)`, :math:`h = E[D^F \\mid V]`, whose variance is
    :math:`E[\\operatorname{Var}(D^F \\mid V)/\\pi] + E[h^2]`; the augmented arms attain it when
    their phase-one regression is :math:`h`. ``reweighted_sd``: the SD of
    :math:`(C/\\pi) D^F`, the reweighted arm's curve at the declared :math:`\\pi`, which is also
    the SE it reports under a fitted :math:`\\pi`. ``parametric_sd``: the SD of that curve less
    its projection on the parametric sampling model's scores :math:`(C - \\pi) X(V)` (free rows
    only), the reweighted arm's actual spread under the parametric fit:
    :math:`\\operatorname{Var} - b^\\top S^{-1} b` with :math:`b = E[(1 - \\pi) h X]` and
    :math:`S = E[\\pi (1 - \\pi) X X^\\top]`.
    """
    cells = _shift_conditionals() if family == "shift" else _case_conditionals()
    efficient = reweighted = 0.0
    k = cells[0]["design"].shape[1]
    b = np.zeros(k)
    s = np.zeros((k, k))
    for cell in cells:
        weight, h, m2, pi = cell["weight"], cell["h"], cell["m2"], cell["pi"]
        efficient += float(np.sum(weight * ((m2 - h**2) / pi + h**2)))
        reweighted += float(np.sum(weight * m2 / pi))
        free = weight * cell["free"]
        design = cell["design"]
        b += design.T @ (free * (1.0 - pi) * h)
        s += (design * (free * pi * (1.0 - pi))[:, None]).T @ design
    parametric = reweighted - float(b @ np.linalg.solve(s, b))
    out = {
        "efficient_sd": float(np.sqrt(efficient)),
        "reweighted_sd": float(np.sqrt(reweighted)),
        "parametric_sd": float(np.sqrt(parametric)),
    }
    out["efficiency_ratio"] = out["reweighted_sd"] / out["efficient_sd"]
    out["parametric_se_ratio"] = out["reweighted_sd"] / out["parametric_sd"]
    return out


# ----------------------------------------------------------------- Monte Carlo checks


@dataclass(frozen=True)
class Curves:
    """Per-row curves of a Monte Carlo cohort, for the predicted readings."""

    full: np.ndarray  # D^F on every row (the full data is known in the simulation)
    selected: np.ndarray  # C
    pi: np.ndarray  # the true pi
    projection: np.ndarray  # E[D^F | V]
    scores: np.ndarray  # the parametric sampling model's score directions, (n, k)


def shift_curves(n: int, seed: int) -> Curves:
    """The shift family's curves on a simulated cohort of ``n`` rows."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(3.0, 1.0, n)
    w2 = rng.binomial(1, 0.6, n).astype(float)
    w3 = rng.binomial(1, 0.3, n).astype(float)
    mu = shift_dose_mean(w2, w3)
    a = mu + rng.normal(size=n)
    s = shift_score(w1, w2, w3)
    q = shift_outcome(a, s)
    y = rng.binomial(1, q).astype(float)
    pi = shift_sampling(SHIFT_ALPHA, s, y)
    c = rng.binomial(1, pi).astype(float)
    ratio = norm.pdf(a - DELTA - mu) / norm.pdf(a - mu)
    full = ratio * (y - q) + shift_outcome(a + DELTA, s) - SHIFT_TRUTH
    # E[D^F | W, Y]: the dose given (W, Y) has density proportional to phi(a - mu) Q^y (1-Q)^(1-y).
    nodes = mu[:, None] + _Z[None, :]
    qn = shift_outcome(nodes, s[:, None])
    like = np.where(y[:, None] == 1.0, qn, 1.0 - qn) * _ZW[None, :]
    rn = norm.pdf(nodes - DELTA - mu[:, None]) / norm.pdf(nodes - mu[:, None])
    dn = rn * (y[:, None] - qn) + shift_outcome(nodes + DELTA, s[:, None]) - SHIFT_TRUTH
    projection = np.sum(like * dn, axis=1) / np.sum(like, axis=1)
    design = np.column_stack([np.ones(n), w1, w2, w3, y])
    return Curves(full, c, pi, projection, (c - pi)[:, None] * design)


def case_curves(n: int, seed: int) -> Curves:
    """The case-cohort family's curves on a simulated cohort of ``n`` rows."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    g = case_treatment(w1, w2)
    a = rng.binomial(1, g).astype(float)
    q1, q0 = case_outcome(CASE_GAMMA, 1.0, w1, w2), case_outcome(CASE_GAMMA, 0.0, w1, w2)
    qa = np.where(a == 1.0, q1, q0)
    y = rng.binomial(1, qa).astype(float)
    control = case_control_sampling(CASE_ALPHA, w1)
    pi = np.where(y == 1.0, 1.0, control)
    c = np.where(y == 1.0, 1.0, rng.binomial(1, pi).astype(float))
    clever = a / g - (1.0 - a) / (1.0 - g)
    full = clever * (y - qa) + q1 - q0 - CASE_TRUTH
    # E[D^F | W_1, Y]: sum over (W_2, A) of the curve at Y, weighted by P(W_2, A, Y | W_1).
    top = np.zeros(n)
    bottom = np.zeros(n)
    for v2 in (0.0, 1.0):
        gv = case_treatment(w1, v2)
        for av, share in ((1.0, gv), (0.0, 1.0 - gv)):
            qv = case_outcome(CASE_GAMMA, av, w1, v2)
            like = 0.5 * share * np.where(y == 1.0, qv, 1.0 - qv)
            cv = av / gv - (1.0 - av) / (1.0 - gv)
            dv = (
                cv * (y - qv)
                + case_outcome(CASE_GAMMA, 1.0, w1, v2)
                - case_outcome(CASE_GAMMA, 0.0, w1, v2)
                - CASE_TRUTH
            )
            top += like * dv
            bottom += like
    design = np.column_stack([np.ones(n), w1])
    scores = ((1.0 - y) * (c - control))[:, None] * design
    return Curves(full, c, pi, top / bottom, scores)


def monte_carlo_readings(curves: Curves) -> dict[str, float]:
    """The readings of :func:`exact_readings`, from a Monte Carlo cohort of curves."""
    weight = curves.selected / curves.pi
    plain = weight * curves.full
    efficient = plain - (weight - 1.0) * curves.projection
    scores = curves.scores
    beta = np.linalg.lstsq(scores, plain, rcond=None)[0]
    residual = plain - scores @ beta
    out = {
        "efficient_sd": float(np.std(efficient)),
        "reweighted_sd": float(np.std(plain)),
        "parametric_sd": float(np.std(residual)),
    }
    out["efficiency_ratio"] = out["reweighted_sd"] / out["efficient_sd"]
    out["parametric_se_ratio"] = out["reweighted_sd"] / out["parametric_sd"]
    return out


def complete_case_limit(family: str) -> float:
    """The limit of the complete-case arm: the phase-two functional, by quadrature.

    With an outcome model correct for the phase-two law the TMLE converges to
    :math:`E[Q_2(d(A, W), W) \\mid C = 1]`, where :math:`Q_2 = P(Y = 1 \\mid A, W, C = 1)` and
    :math:`d` is the shift (shift family), or to :math:`E[Q_2(1, W) - Q_2(0, W) \\mid C = 1]`
    (case-cohort).
    """
    if family == "shift":

        def phase_two(a: Any, s: Any) -> Any:
            q = shift_outcome(a, s)
            up = q * shift_sampling(SHIFT_ALPHA, s, 1.0)
            return up / (up + (1.0 - q) * shift_sampling(SHIFT_ALPHA, s, 0.0))

        def selected(w1: Any, w2: Any, w3: Any, a: Any) -> Any:
            s = shift_score(w1, w2, w3)
            q = shift_outcome(a, s)
            return q * shift_sampling(SHIFT_ALPHA, s, 1.0) + (1 - q) * shift_sampling(
                SHIFT_ALPHA, s, 0.0
            )

        top = _shift_expect(
            lambda w1, w2, w3, a: (
                selected(w1, w2, w3, a) * phase_two(a + DELTA, shift_score(w1, w2, w3))
            )
        )
        return top / _shift_expect(selected)

    def phase_two_case(a: Any, w1: Any, w2: Any) -> Any:
        q = case_outcome(CASE_GAMMA, a, w1, w2)
        return q / (q + (1.0 - q) * case_control_sampling(CASE_ALPHA, w1))

    def kept(w1: Any, w2: Any) -> Any:
        g = case_treatment(w1, w2)
        total = 0.0
        for a, share in ((1.0, g), (0.0, 1.0 - g)):
            q = case_outcome(CASE_GAMMA, a, w1, w2)
            total = total + share * (q + (1.0 - q) * case_control_sampling(CASE_ALPHA, w1))
        return total

    top = _case_expect(
        lambda w1, w2, a: (
            (a == 1.0)
            * kept(w1, w2)
            * (phase_two_case(1.0, w1, w2) - phase_two_case(0.0, w1, w2))
            / case_treatment(w1, w2)
        )
    )
    return top / _case_expect(lambda w1, w2, a: (a == 1.0) * kept(w1, w2) / case_treatment(w1, w2))


def complete_case_sd(family: str) -> tuple[float, float]:
    """The complete-case arm's approximate influence-curve SD per phase-two row, and the share.

    It is approximate: it is the SD of :math:`D^*(Q_2, g)` at the treatment model's limit
    :math:`g`, and with :math:`g` wrong for the phase-two law the TMLE's influence function adds
    a term from the estimation of :math:`Q_2`, which this leaves out. It feeds only the power of
    the complete-case control (9.8 and 3.5 SDs at n = 4,000). With its outcome model correct for the phase-two law, the arm's curve is
    :math:`H(A, W)(Y - Q_2(A, W)) + m(Q_2)(W, A) - \\psi_2` under the phase-two law, with ``H``
    built from the limit of its treatment model, whatever that limit is: the full-data dose
    density on the shift family (the known density, wrong for phase two), and on the
    case-cohort family the limit of the logistic regression on ``W`` fitted to phase two, by
    weighted maximum likelihood on the quadrature grid. Its variance is
    :math:`E_2[H^2 Q_2 (1 - Q_2)] + \\operatorname{Var}_2(m)`, and the estimate's SD at ``n`` is
    this SD over :math:`\\sqrt{n \\times \\text{share}}`.
    """
    if family == "shift":
        weights, h_terms, m_terms = [], [], []
        w1 = 3.0 + _Z[:, None]
        for w2, w3, mass in _shift_cells():
            mu = float(shift_dose_mean(w2, w3))
            s = shift_score(w1, w2, w3)
            a = mu + _Z[None, :]
            up, down = shift_sampling(SHIFT_ALPHA, s, 1.0), shift_sampling(SHIFT_ALPHA, s, 0.0)
            q = shift_outcome(a, s)
            selected = q * up + (1.0 - q) * down
            q2 = q * up / selected
            qs = shift_outcome(a + DELTA, s)
            q2_shifted = qs * up / (qs * up + (1.0 - qs) * down)
            ratio = norm.pdf(a - DELTA - mu) / norm.pdf(a - mu)
            weights.append(mass * _ZW[:, None] * _ZW[None, :] * selected)
            h_terms.append(ratio**2 * q2 * (1.0 - q2))
            m_terms.append(q2_shifted)
        weight = np.concatenate([w.ravel() for w in weights])
        h_term = np.concatenate([t.ravel() for t in h_terms])
        m_term = np.concatenate([t.ravel() for t in m_terms])
    else:
        rows, labels, masses, parts = [], [], [], []
        for w2 in (0.0, 1.0):
            g = case_treatment(_Z, w2)
            down = case_control_sampling(CASE_ALPHA, _Z)
            q1, q0 = case_outcome(CASE_GAMMA, 1.0, _Z, w2), case_outcome(CASE_GAMMA, 0.0, _Z, w2)
            q21, q20 = q1 / (q1 + (1.0 - q1) * down), q0 / (q0 + (1.0 - q0) * down)
            arms: list[tuple[float, Any, Any, Any]] = [(1.0, g, q1, q21), (0.0, 1.0 - g, q0, q20)]
            for treated, share, qa, q2a in arms:
                rows.append(np.column_stack([_Z, np.full(NODES, w2)]))
                labels.append(np.full(NODES, treated))
                masses.append(0.5 * _ZW * share * (qa + (1.0 - qa) * down))
                parts.append((treated, q2a, q21 - q20))
        design, label, weight = np.vstack(rows), np.concatenate(labels), np.concatenate(masses)
        limit = LogisticRegression(C=np.inf, max_iter=5000, tol=1e-12).fit(
            design, label, sample_weight=weight / weight.sum()
        )
        g_limit = limit.predict_proba(design)[:, 1]
        clever = np.where(label == 1.0, 1.0 / g_limit, -1.0 / (1.0 - g_limit))
        q2 = np.concatenate([part[1] for part in parts])
        h_term = clever**2 * q2 * (1.0 - q2)
        m_term = np.concatenate([part[2] for part in parts])
    share = float(weight.sum())
    weight = weight / share
    mean = float(np.sum(weight * m_term))
    variance = float(np.sum(weight * h_term)) + float(np.sum(weight * (m_term - mean) ** 2))
    return float(np.sqrt(variance)), share
