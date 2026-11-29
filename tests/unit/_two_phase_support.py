"""Laws, frames and oracle learners shared by the two-phase and case-control tests (X7).

The law is discrete and small enough to enumerate: ``W1``, ``W2``, ``A`` and ``Y`` binary, with
the phase-one record ``V = (W1, Y)`` and the phase-two record ``(W2, A)``.  The sampling
probability reads ``Y`` and ``W1``, so the design is outcome-dependent.
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LogisticRegression

#: The cells of the full-data law, as ``(w1, w2, a, y)``.
CELLS: tuple[tuple[int, int, int, int], ...] = tuple(itertools.product((0, 1), repeat=4))


def p_w2(w1: Any) -> Any:
    """``P(W2 = 1 | W1)``."""
    return 0.3 + 0.4 * np.asarray(w1, dtype=float)


def propensity(w1: Any, w2: Any) -> Any:
    """``P(A = 1 | W)``."""
    return expit(-0.4 + 0.8 * np.asarray(w1, dtype=float) + 0.6 * np.asarray(w2, dtype=float))


def outcome_mean(a: Any, w1: Any, w2: Any) -> Any:
    """``P(Y = 1 | A, W)``."""
    return expit(
        -1.0
        + np.asarray(a, dtype=float)
        + 0.7 * np.asarray(w1, dtype=float)
        + 0.8 * np.asarray(w2, dtype=float)
    )


def sampling(w1: Any, y: Any) -> Any:
    """``P(C = 1 | V)``, which reads the outcome."""
    return expit(-1.2 + 1.5 * np.asarray(y, dtype=float) + 0.6 * np.asarray(w1, dtype=float))


def full_law() -> dict[tuple[int, int, int, int], float]:
    """The probability of each full-data cell."""
    law = {}
    for w1, w2, a, y in CELLS:
        pw2 = p_w2(w1) if w2 else 1.0 - p_w2(w1)
        pa = propensity(w1, w2) if a else 1.0 - propensity(w1, w2)
        py = outcome_mean(a, w1, w2) if y else 1.0 - outcome_mean(a, w1, w2)
        law[(w1, w2, a, y)] = float(0.5 * pw2 * pa * py)
    return law


def cohort(n: int, seed: int, *, fill: float = np.nan) -> pd.DataFrame:
    """A cohort of ``n`` rows, with ``W2`` and ``A`` recorded on phase two only."""
    rng = np.random.default_rng(seed)
    w1 = rng.binomial(1, 0.5, n)
    w2 = rng.binomial(1, p_w2(w1))
    a = rng.binomial(1, propensity(w1, w2))
    y = rng.binomial(1, outcome_mean(a, w1, w2))
    c = rng.binomial(1, sampling(w1, y))
    return pd.DataFrame(
        {
            "W1": w1.astype(float),
            "W2": np.where(c == 1, w2, fill).astype(float),
            "A": np.where(c == 1, a, fill).astype(float),
            "Y": y.astype(float),
            "C": c.astype(float),
        }
    )


def case_cohort(n: int, seed: int, rate: float = 0.3) -> pd.DataFrame:
    """A case-cohort design: every case sampled with certainty, controls at ``rate``."""
    full = population(n, seed)
    rng = np.random.default_rng(seed + 1)
    case = full["Y"].to_numpy() == 1.0
    c = np.where(case, 1.0, rng.binomial(1, rate, n).astype(float))
    return full.assign(
        W2=np.where(c == 1.0, full["W2"], np.nan),
        A=np.where(c == 1.0, full["A"], np.nan),
        C=c,
        case=case.astype(float),
    )


def population(n: int, seed: int) -> pd.DataFrame:
    """A full-data sample of the law, every column recorded."""
    rng = np.random.default_rng(seed)
    w1 = rng.binomial(1, 0.5, n)
    w2 = rng.binomial(1, p_w2(w1))
    a = rng.binomial(1, propensity(w1, w2))
    y = rng.binomial(1, outcome_mean(a, w1, w2))
    return pd.DataFrame(
        {"W1": w1.astype(float), "W2": w2.astype(float), "A": a.astype(float), "Y": y.astype(float)}
    )


def case_control_sample(n_cases: int, n_controls: int, seed: int) -> pd.DataFrame:
    """Design I: ``n_cases`` cases and ``n_controls`` controls drawn from a large population."""
    pool = population(40 * (n_cases + n_controls), seed)
    rng = np.random.default_rng(seed + 7)
    cases = pool.index[pool["Y"] == 1.0].to_numpy()
    controls = pool.index[pool["Y"] == 0.0].to_numpy()
    chosen = np.concatenate(
        [
            rng.choice(cases, n_cases, replace=False),
            rng.choice(controls, n_controls, replace=False),
        ]
    )
    return pool.loc[chosen].reset_index(drop=True)


def prevalence() -> float:
    """``P(Y = 1)`` of the law."""
    return float(sum(p for (_, _, _, y), p in full_law().items() if y == 1))


def matched_sample(n_sets: int, controls: int, seed: int) -> pd.DataFrame:
    """Design II: each case with ``controls`` controls matched on ``W1``."""
    pool = population(60 * n_sets * (controls + 1), seed)
    rng = np.random.default_rng(seed + 11)
    rows = []
    cases = pool.index[pool["Y"] == 1.0].to_numpy()
    for index, case in enumerate(rng.choice(cases, n_sets, replace=False)):
        level = pool.at[case, "W1"]
        candidates = pool.index[(pool["Y"] == 0.0) & (pool["W1"] == level)].to_numpy()
        picked = rng.choice(candidates, controls, replace=False)
        for row in (case, *picked):
            record = pool.loc[row].to_dict()
            record["set"] = float(index)
            rows.append(record)
    return pd.DataFrame(rows)


def prevalence_given_w1() -> dict[float, float]:
    """``P(Y = 1 | W1 = m)`` of the law."""
    law = full_law()
    out = {}
    for m in (0, 1):
        total = sum(p for (w1, _, _, _), p in law.items() if w1 == m)
        cases = sum(p for (w1, _, _, y), p in law.items() if w1 == m and y == 1)
        out[float(m)] = cases / total
    return out


class NoLearner(LogisticRegression):
    """A learner that fails the test if any fit reaches it."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        raise AssertionError("a learner ran before the refusal")


class NoWeights:
    """A classifier whose fit takes no sample_weight."""

    def fit(self, X: Any, y: Any) -> Any:
        raise AssertionError("a learner ran before the refusal")

    def predict_proba(self, X: Any) -> Any:  # pragma: no cover - never reached
        raise AssertionError


class OracleOutcomeLearner(ClassifierMixin, BaseEstimator):
    """``P(Y = 1 | A, W)`` of the law, read off the design ``[A, W1, W2]``."""

    cleverly_learner_family = "parametric"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleOutcomeLearner:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        p = outcome_mean(design[:, 0], design[:, 1], design[:, 2])
        return np.column_stack([1.0 - p, p])


class OracleTreatmentLearner(ClassifierMixin, BaseEstimator):
    """``P(A = 1 | W)`` of the law, read off the design ``[W1, W2]``."""

    cleverly_learner_family = "parametric"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleTreatmentLearner:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        p = propensity(design[:, 0], design[:, 1])
        return np.column_stack([1.0 - p, p])


class OracleSamplingLearner(ClassifierMixin, BaseEstimator):
    """``P(C = 1 | V)`` of the law, read off the design ``[W1, Y]``."""

    cleverly_learner_family = "parametric"

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> OracleSamplingLearner:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        p = sampling(design[:, 0], design[:, 1])
        return np.column_stack([1.0 - p, p])


class CellMean(RegressorMixin, BaseEstimator):
    """The unweighted mean of the target in each cell of a discrete design.

    On a discrete ``V`` it is the saturated regression, so it converges to ``E[D | V]``.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> CellMean:
        design = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        self.means_ = {}
        for key in {tuple(row) for row in design}:
            rows = np.all(design == np.asarray(key), axis=1)
            self.means_[key] = float(target[rows].mean())
        self.overall_ = float(target.mean()) if target.size else 0.0
        return self

    def predict(self, X: Any) -> Any:
        design = np.asarray(X, dtype=float)
        return np.array([self.means_.get(tuple(row), self.overall_) for row in design])


def user_weight(w1: Any, w2: Any) -> Any:
    """A user weight ``u(W)`` that reads the phase-two covariate, for the weighted T-A1 cell."""
    return 1.0 + 0.4 * np.asarray(w1, dtype=float) + 2.0 * np.asarray(w2, dtype=float)


def observed_functional(law: dict[Any, float], estimand: str, *, weighted: bool = False) -> float:
    """The identified functional of an observed two-phase law, by enumeration.

    ``law`` maps ``(w1, y, 1, w2, a)`` and ``(w1, y, 0)`` to probabilities (a signed measure
    near a law is allowed).  The full-data law is ``p(v) p(w2, a | v, C = 1)``.  With
    ``weighted``, the functional is that of the full-data law tilted by :func:`user_weight`
    and normalised by its mean, which is what a fit with ``weights=`` estimates.
    """
    joint: dict[tuple[int, int, int, int], float] = {}
    for w1, y in itertools.product((0, 1), repeat=2):
        observed = {
            (w2, a): law[(w1, y, 1, w2, a)] for w2, a in itertools.product((0, 1), repeat=2)
        }
        selected = sum(observed.values())
        pv = selected + law[(w1, y, 0)]
        for (w2, a), mass in observed.items():
            joint[(w1, w2, a, y)] = pv * mass / selected
    if weighted:
        joint = {cell: mass * float(user_weight(cell[0], cell[1])) for cell, mass in joint.items()}
    total = sum(joint.values())
    numerator = denominator = 0.0
    for w1, w2 in itertools.product((0, 1), repeat=2):
        pw = sum(joint[(w1, w2, a, y)] for a in (0, 1) for y in (0, 1)) / total
        arm, share = {}, {}
        for a in (0, 1):
            cell = joint[(w1, w2, a, 1)] + joint[(w1, w2, a, 0)]
            arm[a] = joint[(w1, w2, a, 1)] / cell
            share[a] = cell / total / pw
        # The population each estimand averages over: everyone, the treated or the controls.
        mass = {"att": pw * share[1], "atc": pw * share[0]}.get(estimand, pw)
        effect = {"ey1": arm[1], "ey0": arm[0]}.get(estimand, arm[1] - arm[0])
        numerator += mass * effect
        denominator += mass
    return numerator / denominator


def observed_law() -> dict[Any, float]:
    """The observed two-phase law of the cohort."""
    out: dict[Any, float] = {}
    for (w1, w2, a, y), p in full_law().items():
        pi = float(sampling(w1, y))
        out[(w1, y, 1, w2, a)] = out.get((w1, y, 1, w2, a), 0.0) + p * pi
        out[(w1, y, 0)] = out.get((w1, y, 0), 0.0) + p * (1.0 - pi)
    return out


def gateaux(estimand: str, point: Any, step: float = 1e-6, *, weighted: bool = False) -> float:
    """The Gateaux derivative of :func:`observed_functional` toward the point mass at ``point``."""
    base = observed_law()

    def at(epsilon: float) -> float:
        moved = {key: (1.0 - epsilon) * value for key, value in base.items()}
        moved[point] = moved[point] + epsilon
        return observed_functional(moved, estimand, weighted=weighted)

    return (at(step) - at(-step)) / (2.0 * step)


def row_points(frame: pd.DataFrame) -> list[Any]:
    """Each row's observed point, as a key of :func:`observed_law`."""
    points = []
    for w1, w2, a, y, c in frame[["W1", "W2", "A", "Y", "C"]].itertuples(index=False):
        if c == 1.0:
            points.append((int(w1), int(y), 1, int(w2), int(a)))
        else:
            points.append((int(w1), int(y), 0))
    return points


def dose_cohort(n: int, seed: int) -> pd.DataFrame:
    """A cohort with a continuous dose ``A``, recorded with ``W2`` on phase two only.

    The S1 shift family's shape: the outcome reads the dose, and the sampling reads the
    outcome and ``W1``.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.binomial(1, 0.5, n).astype(float)
    w2 = rng.normal(size=n)
    a = 0.5 * w1 + 0.4 * w2 + rng.normal(size=n)
    y = rng.binomial(1, expit(-0.8 + 0.6 * a + 0.5 * w1 + 0.4 * w2)).astype(float)
    c = rng.binomial(1, sampling(w1, y)).astype(float)
    return pd.DataFrame(
        {
            "W1": w1,
            "W2": np.where(c == 1.0, w2, np.nan),
            "A": np.where(c == 1.0, a, np.nan),
            "Y": y,
            "C": c,
        }
    )


def mixed_cohort(n: int, seed: int) -> pd.DataFrame:
    """A cohort whose phase-two covariate ``W2`` is continuous, with a binary ``A``.

    A learner that scales, bins or splits on ``W2`` reads every row it is given, so a fill
    value outside ``W2``'s range moves any fit that sees the ``C = 0`` rows (T-A7).
    """
    rng = np.random.default_rng(seed)
    w1 = rng.binomial(1, 0.5, n).astype(float)
    w2 = rng.normal(size=n)
    a = rng.binomial(1, expit(-0.3 + 0.8 * w1 + 0.6 * w2)).astype(float)
    y = rng.binomial(1, expit(-1.0 + a + 0.7 * w1 + 0.8 * w2)).astype(float)
    c = rng.binomial(1, sampling(w1, y)).astype(float)
    return pd.DataFrame(
        {
            "W1": w1,
            "W2": np.where(c == 1.0, w2, np.nan),
            "A": np.where(c == 1.0, a, np.nan),
            "Y": y,
            "C": c,
        }
    )
