r"""Hand laws, known learners and hand constructions of the hazard ratio trim (X80).

``LTMLE(survival_model="hazard", ratio_trim=q)`` caps every per-node factor
:math:`e_{r,s} = q_{r,s} / (g_s c_s)` of the hazard clever covariate's weight at the regimen's
threshold :math:`Q`, at every arm or treatment path, and composes the capped product with
``g_bounds`` as the iterated-mean trim does (:mod:`cleverly.longitudinal.ratio_trim`).  This
module writes that rule out by hand, from the laws' declared mechanisms, without calling the
implementation's helper.

Two laws, both with ``W ~ Uniform(0, 1)`` (or a discrete ``W`` for the no-op checks) and a
binary treatment:

* the held law, three nodes and one baseline treatment ``A ~ Bernoulli(expit(-2.5 + 5 W))``,
  retention :math:`c(a, W) = \operatorname{expit}(2 + W + a/2)` at every node and the hazard
  :math:`\operatorname{expit}(-2 + W/2 + a/2)`;
* the path law, two nodes with a treatment at each, ``A_2 ~ Bernoulli(expit(-1 + 2 W + A_1))``,
  retention :math:`c(a_k, W)` at node ``k`` from the node's own treatment.

:class:`KnownTreatment` and :class:`KnownRetention` return the laws' mechanisms from the design
(``[W]``, ``[W, A_1]`` for the treatment, ``[W, ..., A_k]`` for the retention), so every factor
is known by hand.  The retention depends on the arm, so a counterfactual arm's factor differs
from the observed arm's.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression

from cleverly.interventions import Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen
from cleverly.longitudinal import hazard as hazard_module

#: The held law's nodes.
TIMES = 3
#: A quantile that binds on both regimens of the held law.  The policy's threshold lies below
#: one, so every later node's factor ``1 / c`` is capped and a touched cell's implied
#: cumulative exceeds 0.9: the upper bound of ``(0.01, 0.9)`` separates the lower-only bound.
QUANTILE = 0.45
#: The bound pairs of the hand construction.
BOUND_PAIRS = ((1e-8, 1.0), (0.01, 0.9))
#: The discrete ``W`` of the no-op law.
LEVELS = (0.0, 0.25, 0.5, 0.75, 1.0)


def p_treatment(w: Any, a1: Any = None) -> Any:
    """``P(A = 1 | W)`` at node 1, and ``P(A_2 = 1 | W, A_1)`` given ``a1``."""
    w = np.asarray(w, dtype=float)
    if a1 is None:
        return expit(-2.5 + 5.0 * w)
    return expit(-1.0 + 2.0 * w + np.asarray(a1, dtype=float))


def p_retention(w: Any, a: Any) -> Any:
    """``P(C_k = 1 | W, A_k = a)``, the same at every node."""
    return expit(2.0 + np.asarray(w, dtype=float) + 0.5 * np.asarray(a, dtype=float))


def p_hazard(w: Any, a: Any) -> Any:
    """``P(Y_k = 1 | at risk, W, A_k = a)``."""
    return expit(-2.0 + 0.5 * np.asarray(w, dtype=float) + 0.5 * np.asarray(a, dtype=float))


class KnownTreatment(BaseEstimator, ClassifierMixin):
    """The laws' treatment mechanism: ``[W]`` at node 1, ``[W, A_1]`` at node 2."""

    def fit(self, design: Any, target: Any, sample_weight: Any = None) -> KnownTreatment:
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict_proba(self, design: Any) -> np.ndarray:
        x = np.asarray(design, dtype=float)
        p = p_treatment(x[:, 0]) if x.shape[1] == 1 else p_treatment(x[:, 0], x[:, 1])
        return np.column_stack([1.0 - p, p])


class KnownRetention(KnownTreatment):
    """The laws' retention: the first column is ``W`` and the last the node's treatment."""

    def predict_proba(self, design: Any) -> np.ndarray:
        x = np.asarray(design, dtype=float)
        p = p_retention(x[:, 0], x[:, -1])
        return np.column_stack([1.0 - p, p])


def _half(frame: pd.DataFrame) -> np.ndarray:
    return np.full((len(frame), 2), 0.5)


#: The known policy at the held law's treatment node.
HALF = Stochastic(_half, "half", density_kind="known")
#: The held law's regimens: a static arm and a known policy.
HELD_REGIMENS: dict[str, Any] = {"always": 1, "half": HALF}
#: ``q_r(a | W)`` of each held regimen, indexed by arm.
HELD_MASS = {"always": (0.0, 1.0), "half": (0.5, 0.5)}


def _second(history: pd.DataFrame) -> np.ndarray:
    p = 0.3 + 0.4 * np.asarray(history["A1"], dtype=float)
    return np.column_stack([1.0 - p, p])


#: The stochastic policy at the path law's second node.
SECOND = Stochastic(_second, "second", density_kind="known")
#: The path law's regimen: always treat at node 1, the policy at node 2.
MIX = DynamicRegimen("mix", (1, SECOND))


def p_second(a1: Any) -> Any:
    """``q_2(1 | A_1)`` of :data:`SECOND`."""
    return 0.3 + 0.4 * np.asarray(a1, dtype=float)


def _w(n: int, rng: np.random.Generator, levels: tuple[float, ...] | None) -> np.ndarray:
    if levels is None:
        return rng.uniform(size=n)
    return np.asarray(levels, dtype=float)[rng.integers(len(levels), size=n)]


def held_frame(
    n: int = 400, seed: int = 1, levels: tuple[float, ...] | None = None
) -> pd.DataFrame:
    """One sample of the held law: a censored or failed unit's later columns are missing."""
    rng = np.random.default_rng(seed)
    w = _w(n, rng, levels)
    a = rng.binomial(1, p_treatment(w)).astype(float)
    frame = pd.DataFrame({"W": w, "A": a})
    alive = np.ones(n, dtype=bool)
    for k in range(1, TIMES + 1):
        c = rng.binomial(1, p_retention(w, a)).astype(float)
        y = rng.binomial(1, p_hazard(w, a)).astype(float)
        frame[f"C{k}"] = np.where(alive, c, np.nan)
        stay = alive & (c == 1.0)
        frame[f"Y{k}"] = np.where(stay, y, np.nan)
        alive = stay & (y == 0.0)
    return frame


HELD_COLUMNS: dict[str, Any] = {
    "treatment": "A",
    "baseline": ["W"],
    "censoring": [f"C{k}" for k in range(1, TIMES + 1)],
    "outcome": [f"Y{k}" for k in range(1, TIMES + 1)],
}


def path_frame(
    n: int = 400, seed: int = 2, levels: tuple[float, ...] | None = None
) -> pd.DataFrame:
    """One sample of the path law, two nodes with a treatment at each."""
    rng = np.random.default_rng(seed)
    w = _w(n, rng, levels)
    a1 = rng.binomial(1, p_treatment(w)).astype(float)
    frame = pd.DataFrame({"W": w, "A1": a1})
    c1 = rng.binomial(1, p_retention(w, a1)).astype(float)
    y1 = rng.binomial(1, p_hazard(w, a1)).astype(float)
    frame["C1"] = c1
    frame["Y1"] = np.where(c1 == 1.0, y1, np.nan)
    alive = (c1 == 1.0) & (y1 == 0.0)
    a2 = rng.binomial(1, p_treatment(w, a1)).astype(float)
    c2 = rng.binomial(1, p_retention(w, a2)).astype(float)
    y2 = rng.binomial(1, p_hazard(w, a2)).astype(float)
    frame["A2"] = np.where(alive, a2, np.nan)
    frame["C2"] = np.where(alive, c2, np.nan)
    frame["Y2"] = np.where(alive & (c2 == 1.0), y2, np.nan)
    return frame


PATH_COLUMNS: dict[str, Any] = {
    "treatment": ["A1", "A2"],
    "baseline": ["W"],
    "censoring": ["C1", "C2"],
    "outcome": ["Y1", "Y2"],
}


def estimator(regimens: dict[str, Any], **settings: Any) -> LTMLE:
    """The hazard ``LTMLE`` of the hand laws, with the known mechanism."""
    base: dict[str, Any] = {
        "n_folds": 1,
        "random_state": 0,
        "survival_model": "hazard",
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": KnownTreatment(),
        "censoring_learner": KnownRetention(),
        "ratio_trim": QUANTILE,
        "g_bounds": (0.01, 0.9),
        "simultaneous": False,
    }
    base.update(settings)
    return LTMLE(regimens, **base)


def fit_held(frame: pd.DataFrame, regimens: dict[str, Any] | None = None, **settings: Any) -> Any:
    """The held law's hazard fit."""
    return estimator(HELD_REGIMENS if regimens is None else regimens, **settings).fit(
        frame, **HELD_COLUMNS
    )


def fit_path(frame: pd.DataFrame, **settings: Any) -> Any:
    """The path law's hazard fit of :data:`MIX`."""
    settings.setdefault("ratio_trim", 0.8)
    return estimator({"mix": MIX}, **settings).fit(frame, **PATH_COLUMNS)


# ------------------------------------------------------------------- hand constructions
def at_risk(frame: pd.DataFrame, times: int) -> np.ndarray:
    """``(n, T)`` :math:`R_k`: uncensored through ``k`` and event-free before ``k``."""
    columns = []
    alive = np.ones(len(frame), dtype=bool)
    for k in range(1, times + 1):
        uncensored = np.nan_to_num(frame[f"C{k}"].to_numpy(dtype=float), nan=0.0) == 1.0
        columns.append(alive & uncensored)
        alive = alive & uncensored & (np.nan_to_num(frame[f"Y{k}"].to_numpy(dtype=float)) == 0.0)
    return np.column_stack(columns)


def type7(values: np.ndarray, q: float) -> float:
    """R's default ``quantile(x, q)`` written out: ``x[j] + h (x[j+1] - x[j])``."""
    ordered = np.sort(values.ravel())
    position = (ordered.size - 1) * q
    low = int(np.floor(position))
    high = min(low + 1, ordered.size - 1)
    return float(ordered[low] + (position - low) * (ordered[high] - ordered[low]))


@dataclass(frozen=True)
class HandWeights:
    """The hand construction of one held regimen's trimmed weight, ``(n, T, 2)`` by arm.

    Parameters
    ----------
    factor : np.ndarray
        :math:`e_{r,s}(a)`.
    touched : np.ndarray
        Some factor through the node lies above the threshold.
    implied : np.ndarray
        :math:`\\tilde c_{r,k}(a)` on a touched cell of positive mass, the raw ``g G_k``
        elsewhere.
    bounded : np.ndarray
        The bound of :attr:`implied`: lower only on a touched cell of the policy regimen.
    weight : np.ndarray
        :math:`\\tilde w_{r,k}(a)`.
    """

    factor: np.ndarray
    touched: np.ndarray
    implied: np.ndarray
    bounded: np.ndarray
    weight: np.ndarray

    def at(self, arms: np.ndarray, array: np.ndarray) -> np.ndarray:
        """``(n, T)`` an ``(n, T, 2)`` array at each unit's arm."""
        return np.asarray(array[np.arange(arms.size), :, arms.astype(int)])


def held_entries(frame: pd.DataFrame, label: str) -> np.ndarray:
    """``(n, T)`` ``lmtp``'s per-node ratios of a held regimen, from the columns.

    Entry ``(i, k)`` is ``q_r(A)/(g(A) c(A))`` at node 1 and ``1 / c(A)`` after it, on the
    units at risk at the node, and zero elsewhere.
    """
    w = frame["W"].to_numpy(dtype=float)
    a = frame["A"].to_numpy(dtype=float)
    q = np.where(a == 1.0, HELD_MASS[label][1], HELD_MASS[label][0])
    g = np.where(a == 1.0, p_treatment(w), 1.0 - p_treatment(w))
    c = p_retention(w, a)
    risk = at_risk(frame, TIMES)
    first = np.where(risk[:, 0], q / (g * c), 0.0)
    later = [np.where(risk[:, k], 1.0 / c, 0.0) for k in range(1, TIMES)]
    return np.column_stack([first, *later])


def held_weights(
    frame: pd.DataFrame, label: str, threshold: float, bounds: tuple[float, float]
) -> HandWeights:
    """The trimmed weight of a held regimen at both arms, written out from the law."""
    lower, upper = bounds
    w = frame["W"].to_numpy(dtype=float)
    factor = np.zeros((len(frame), TIMES, 2))
    implied = np.zeros_like(factor)
    bounded = np.zeros_like(factor)
    weight = np.zeros_like(factor)
    touched = np.zeros(factor.shape, dtype=bool)
    policy = label == "half"
    for arm in (0, 1):
        q = HELD_MASS[label][arm]
        g = p_treatment(w) if arm else 1.0 - p_treatment(w)
        c = p_retention(w, float(arm))
        raw = np.column_stack([g * c ** (k + 1) for k in range(TIMES)])
        e = np.column_stack([np.full(len(w), q) / (g * c)] + [1.0 / c] * (TIMES - 1))
        capped = np.cumprod(np.minimum(e, threshold), axis=1)
        hit = np.logical_or.accumulate(e > threshold, axis=1) & (capped > 0.0)
        cumulative = np.where(hit, q / np.where(hit, capped, 1.0), raw)
        limited = np.clip(cumulative, lower, upper)
        kept = np.where(hit, np.maximum(cumulative, lower), limited) if policy else limited
        factor[:, :, arm] = e
        touched[:, :, arm] = hit
        implied[:, :, arm] = cumulative
        bounded[:, :, arm] = kept
        weight[:, :, arm] = q / kept
    return HandWeights(factor, touched, implied, bounded, weight)


def path_entries(frame: pd.DataFrame) -> np.ndarray:
    """``(n, 2)`` ``lmtp``'s per-node ratios of :data:`MIX` on the path law."""
    w = frame["W"].to_numpy(dtype=float)
    a1 = frame["A1"].to_numpy(dtype=float)
    a2 = np.nan_to_num(frame["A2"].to_numpy(dtype=float))
    risk = at_risk(frame, 2)
    g1 = p_treatment(w)
    first = np.where(risk[:, 0] & (a1 == 1.0), 1.0 / (g1 * p_retention(w, 1.0)), 0.0)
    g2 = np.where(a2 == 1.0, p_treatment(w, a1), 1.0 - p_treatment(w, a1))
    q2 = np.where(a2 == 1.0, p_second(a1), 1.0 - p_second(a1))
    second = np.where(risk[:, 1], q2 / (g2 * p_retention(w, a2)), 0.0)
    return np.column_stack([first, second])


def path_weights(frame: pd.DataFrame, threshold: float, bounds: tuple[float, float]) -> np.ndarray:
    """``(n, 2, 2)`` the trimmed weight of :data:`MIX` at the slot ``(1, u_2)``, ``u_2 = 0, 1``.

    The node-1 weight carries the slot's policy mass ``q_2(u_2 | 1)`` of the later node.
    """
    lower, upper = bounds
    w = frame["W"].to_numpy(dtype=float)
    out = np.zeros((len(frame), 2, 2))
    for u2 in (0, 1):
        q2 = p_second(1.0) if u2 else 1.0 - p_second(1.0)
        g2 = p_treatment(w, 1.0) if u2 else 1.0 - p_treatment(w, 1.0)
        e = np.column_stack(
            [1.0 / (p_treatment(w) * p_retention(w, 1.0)), q2 / (g2 * p_retention(w, float(u2)))]
        )
        raw = np.column_stack(
            [
                p_treatment(w) * p_retention(w, 1.0),
                p_treatment(w) * p_retention(w, 1.0) * g2 * p_retention(w, float(u2)),
            ]
        )
        mass = np.column_stack([np.ones(len(w)), np.full(len(w), q2)])
        after = np.column_stack([np.full(len(w), q2), np.ones(len(w))])
        capped = np.cumprod(np.minimum(e, threshold), axis=1)
        hit = np.logical_or.accumulate(e > threshold, axis=1)
        cumulative = np.where(hit, mass / capped, raw)
        kept = np.where(hit, np.maximum(cumulative, lower), np.clip(cumulative, lower, upper))
        out[:, :, u2] = mass / kept * after
    return out


# ----------------------------------------------------------------------------- capture
@contextlib.contextmanager
def captured(name: str) -> Iterator[list[tuple[Any, ...]]]:
    """Record the arguments of every call of ``hazard_module.<name>``."""
    original = getattr(hazard_module, name)
    calls: list[tuple[Any, ...]] = []

    def recording(*args: Any, **kwargs: Any) -> Any:
        calls.append(args)
        return original(*args, **kwargs)

    setattr(hazard_module, name, recording)
    try:
        yield calls
    finally:
        setattr(hazard_module, name, original)
