"""Laws, policies and a second implementation of the share for the unseen-history tests.

``share_by_hand`` walks the units and nodes of a frame with plain dictionaries.  It shares no
code with :mod:`cleverly.longitudinal.unseen_history`.  ``moved`` refits with the outcome model
moved in one treatment history, which is what the share predicts.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.interventions import Stochastic
from cleverly.longitudinal import DynamicRegimen
from cleverly.msm import MSM

UNSEEN = "unseen_history_plugin"
Draw = Callable[[Any], np.ndarray]


def logistic() -> LogisticRegression:
    return LogisticRegression(C=np.inf, max_iter=1000)


class Constant(ClassifierMixin, BaseEstimator):
    """Predicts ``p`` for level 1, whatever it is trained on."""

    def __init__(self, p: float = 0.5) -> None:
        self.p = p

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Constant:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        return np.tile([1.0 - self.p, self.p], (len(x), 1))


class Saturated(LinearRegression):
    """Least squares with every product of two columns, so an error is passed on in full."""

    @staticmethod
    def _wide(x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        products = [x[:, i] * x[:, j] for i in range(x.shape[1]) for j in range(i)]
        return np.column_stack([x, *products])

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Saturated:
        return super().fit(self._wide(x), y, sample_weight)

    def predict(self, x: Any) -> np.ndarray:
        return super().predict(self._wide(x))


class Moved(ClassifierMixin, BaseEstimator):
    """A logistic model whose prediction is ``eps`` higher where ``where(x)`` holds."""

    def __init__(self, where: Callable[[np.ndarray], np.ndarray], eps: float = 0.0) -> None:
        self.where = where
        self.eps = eps

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> Moved:
        self.model_ = LogisticRegression(C=1e6, max_iter=2000).fit(x, y, sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        p = self.model_.predict_proba(x)[:, 1] + self.eps * self.where(x)
        return np.column_stack([1.0 - p, p])


def drawn(density: Draw, name: str) -> Stochastic:
    return Stochastic(density, name, density_kind="known")


def share_of(p: Any, history: Any) -> np.ndarray:
    """The two-level density with probability ``p`` of level 1."""
    p = np.broadcast_to(np.asarray(p, dtype=float), (len(history),))
    return np.column_stack([1.0 - p, p])


def quiet(fit: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit()


def record(result: Any, label: str, horizon: int | None = None) -> Any:
    """The record of one regimen at one horizon, the longest by default."""
    fits = [fit for fit in result.fits.values() if fit.regimen.label == label]
    if horizon is None:
        return max(fits, key=lambda fit: fit.horizon).unseen_history
    return next(fit for fit in fits if fit.horizon == horizon).unseen_history


# --------------------------------------------------------------------------- the laws


def late_start(n: int = 2000, seed: int = 1, start: float = 0.0) -> pd.DataFrame:
    """Three visits.  A unit untreated at visit 1 starts later with probability ``start``.

    A late start has less effect than treatment from the first visit, which no sample with
    ``start=0`` shows.
    """
    rng = np.random.default_rng(seed)
    w = rng.integers(0, 2, n).astype(float)
    frame = {"W": w}
    open_, before = np.ones(n, bool), np.zeros(n)
    first = before
    for k in (1, 2, 3):
        p = 1 / (1 + np.exp(0.2 - 0.4 * w)) if k == 1 else np.where(before == 1, 0.8, start)
        a = (rng.random(n) < p).astype(float)
        first = a if k == 1 else first
        c = (rng.random(n) >= 0.05).astype(float)
        effect = np.where(first == 0, 0.6, -1.2) * a
        y = (rng.random(n) < 1 / (1 + np.exp(2.2 - 0.5 * w - effect))).astype(float)
        frame[f"A{k}"] = np.where(open_, a, np.nan)
        frame[f"C{k}"] = np.where(open_, c, np.nan)
        frame[f"Y{k}"] = np.where(open_ & (c == 1), y, np.nan)
        open_, before = open_ & (c == 1) & (y == 0), a
    return pd.DataFrame(frame)


LATE_COLUMNS = {
    "outcome": ["Y1", "Y2", "Y3"],
    "treatment": ["A1", "A2", "A3"],
    "censoring": ["C1", "C2", "C3"],
    "baseline": ["W"],
}


def late_plan(late: float = 0.3, label: str = "late", first: float = 0.5) -> DynamicRegimen:
    """Treat ``first`` at visit 1, start ``late`` of the untreated later, and keep .8 on."""

    def later(k: int) -> Stochastic:
        return drawn(
            lambda h: share_of(np.where(np.asarray(h[f"A{k - 1}"]) == 1, 0.8, late), h), f"at {k}"
        )

    return DynamicRegimen(label, (drawn(lambda h: share_of(first, h), "at 1"), later(2), later(3)))


def late_draws(late: float = 0.3, first: float = 0.5) -> list[Draw]:
    return [
        lambda d: share_of(first, d),
        lambda d: share_of(np.where(d["A1"] == 1, 0.8, late), d),
        lambda d: share_of(np.where(d["A2"] == 1, 0.8, late), d),
    ]


def group_law(
    n: int = 2000, seed: int = 91, events: tuple[float, float] = (0.05, 0.05), later: float = 0.0
) -> pd.DataFrame:
    """Two visits.  Units with ``W = 1`` are nearly always treated first.

    A unit untreated at visit 1 is treated at visit 2 with probability ``later``.  ``events`` are
    the event rates of visit 1 where ``W = 0`` and where ``W = 1``.
    """
    rng = np.random.default_rng(seed)
    w = np.arange(n) % 2
    a1 = (rng.random(n) < np.where(w == 1, 0.98, 0.3)).astype(int)
    a2 = np.where(a1 == 1, rng.random(n) < 0.5, rng.random(n) < later).astype(float)
    y1 = (rng.random(n) < np.where(w == 1, events[1], events[0])).astype(int)
    y2 = np.maximum(y1, (rng.random(n) < 0.18).astype(int))
    return pd.DataFrame({"W": w, "A1": a1, "Y1": y1, "A2": np.where(y1 == 1, np.nan, a2), "Y2": y2})


GROUP_COLUMNS = {"outcome": ["Y1", "Y2"], "treatment": ["A1", "A2"], "baseline": ["W"]}

GROUP_DRAWS: list[Draw] = [
    lambda d: share_of(0.5, d),
    lambda d: share_of(np.where(d["A1"] == 0, 0.8 * d["W"], 0.5), d),
]


def group_plan(label: str = "q") -> DynamicRegimen:
    """Treat half first, and start the untreated later only where ``W = 1``."""

    def second(h: Any) -> np.ndarray:
        return share_of(np.where(np.asarray(h["A1"]) == 0, 0.8 * np.asarray(h["W"]), 0.5), h)

    return DynamicRegimen(
        label, (drawn(lambda h: share_of(0.5, h), "first"), drawn(second, "second"))
    )


def table(cells: dict[tuple[int, int], int], seed: int = 0) -> pd.DataFrame:
    """Two visits with the given number of units per treatment path, and one yes/no outcome."""
    rows = [path for path, count in cells.items() for _ in range(count)]
    frame = pd.DataFrame(rows, columns=["A1", "A2"])
    frame["W"] = np.arange(len(frame)) % 2
    frame["Y"] = (np.random.default_rng(seed).random(len(frame)) < 0.3).astype(int)
    return frame


# ------------------------------------------------------------- a second implementation


def share_by_hand(
    result: Any,
    frame: pd.DataFrame,
    draws: Sequence[Draw],
    *,
    treatment: Sequence[str],
    outcome: Sequence[str] = (),
    censoring: Sequence[str] = (),
    weights: str | None = None,
    mechanism: Any = None,
) -> list[tuple[float, dict[tuple[int, ...], float]]]:
    """Per node, the running share and each unseen history's own part of it."""
    mechanism = result.mechanism if mechanism is None else mechanism
    n = len(frame)
    w = np.ones(n) if weights is None else frame[weights].to_numpy(float)
    w = w / w.mean()
    weight = np.ones(n)
    history: list[tuple[int, ...]] = [()] * n
    follows = w > 0
    running, out = 0.0, []
    for k, name in enumerate(treatment):
        if k and outcome:
            follows = follows & (frame[outcome[k - 1]].to_numpy(float) == 0)
        q = np.asarray(draws[k](frame), dtype=float)
        level = np.nan_to_num(frame[name].to_numpy(float)).astype(int)
        stays = (
            np.nan_to_num(frame[censoring[k]].to_numpy(float)) == 1
            if censoring
            else np.ones(n, bool)
        )
        own = q[np.arange(n), level]
        next_ = follows & (own > 0) & stays
        held = {(*history[i], level[i]) for i in np.flatnonzero(next_)}
        parts: dict[tuple[int, ...], float] = {}
        for i in np.flatnonzero(follows):
            for a in range(q.shape[1]):
                path = (*history[i], a)
                if q[i, a] > 0 and path not in held:
                    parts[path] = parts.get(path, 0.0) + w[i] * weight[i] * q[i, a] / n
        running += sum(parts.values())
        out.append((running, parts))
        g = np.asarray(mechanism.treatment_observed[k])[np.arange(n), level]
        if censoring:
            g = g * np.asarray(mechanism.censoring_observed[k])
        weight = np.where(next_, weight * own / np.where(next_, g, 1.0), 0.0)
        history = [(*path, a) for path, a in zip(history, level, strict=True)]
        follows = next_
    return out


def interaction_model(codes: dict[str, float], link: str = "identity") -> MSM:
    def design(label: str, time: Any, w: Any) -> np.ndarray:
        x = np.asarray(w["W"], dtype=float)
        z = np.full(len(x), codes[label])
        return np.column_stack([np.ones(len(x)), z, x, z * x])

    return MSM(
        design=design,
        terms=("one", "z", "W", "z:W"),
        design_kind="known",
        weights=lambda label, h, w: np.ones(len(w)),
        weights_kind="known",
        link=link,
    )
