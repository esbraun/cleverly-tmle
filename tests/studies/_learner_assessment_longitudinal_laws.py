"""The laws and pipelines of the X130 Part C study (``learner-assessment-longitudinal``).

Plan ``plan-C.md`` rev C4, sections 5.1 and 5.2 (plans repository).

**LC** (end of study, ``T = 3``, binary treatment, monotone censoring), linear-Gaussian so the
static-regime truths are exact. ``W1 ~ N(0, 1)``, ``W2 ~ Bernoulli(0.5)``; for ``t = 1, 2, 3``
with ``L_0 = A_0 = 0``:

- ``L_t = 0.4 L_{t-1} + 0.5 A_{t-1} + 0.3 W1 + N(0, 1)``;
- ``logit P(A_t = 1 | H_t) = -0.3 + 0.6 L_t + 0.4 L_{t-1} + 0.8 A_{t-1} - 0.3 W2``;
- retention after node ``t``: ``logit P(C_t = 1 | H_t, A_t) = 2.5 - 0.4 L_t + 0.3 A_t``;

and ``Y = 0.5 W1 + 0.4 W2 + sum_t (0.4 L_t + 0.5 A_t) + N(0, 1)``, read with
``q_bounds = LC_Q_BOUNDS``.

**LM** (continuous nodes, ``T = 2``): ``A1 = 0.5 W1 + 0.4 W2 + N(0, 1)``,
``L2 = 0.4 A1 + 0.3 W1 + N(0, 1)``, ``A2 = 0.5 L2 + 0.3 A1 - 0.3 W2 + N(0, 1)``,
``Y = A1 + A2 + 0.5 L2 + 0.5 W1 + N(0, 1)``, with ``Shift(0.5, cap=None)`` at both nodes and
``q_bounds = LM_Q_BOUNDS``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import norm
from sklearn.base import BaseEstimator, TransformerMixin

__all__ = [
    "LC_Q_BOUNDS",
    "LM_PSI",
    "LM_Q_BOUNDS",
    "PIPELINES",
    "draw_lc",
    "draw_lm",
    "fit",
    "ipsi_truth",
    "lc_static_truth",
]

#: The declared outcome support of LC and LM.  Each bound sits far enough out that no draw of
#: the study reaches it: LM's ``Y`` is Gaussian with mean 0.19 and SD 2.94, so ``|Y| > 25`` has
#: probability about 1e-16 per row; LC's ``Y`` has mean 1.13 and SD 2.03, and 4e7 Monte Carlo
#: rows put ``|Y| > 11`` at 5e-8 with the tail falling about twentyfold per unit, so ``|Y| > 20``
#: is far below 1e-15.  The first declared run used 12 and 15, about 5 SD out, and LM's guard
#: stopped it (a data set of 4,000 rows reached 15 with probability about 1 in 700).
LC_Q_BOUNDS = (-20.0, 20.0)
LM_Q_BOUNDS = (-25.0, 25.0)

#: LC's static truths ``E[Y^always]`` and ``E[Y^never]`` (plan 5.1; review C1's Monte Carlo
#: gave 2.1815 and 0.2008, and :func:`lc_static_truth` computes them exactly).
LC_ALWAYS, LC_NEVER = 2.18, 0.20

#: LM's ``psi`` under ``Shift(0.5)`` at both nodes (plan 5.1; :func:`lm_truth` is exact).
LM_PSI = 1.54
#: LM's shift at both nodes.
LM_SHIFT = 0.5

LC_NODES = 3
LM_NODES = 2


# ------------------------------------------------------------------ LC


def lc_propensity(l_t: np.ndarray, l_prev: np.ndarray, a_prev: np.ndarray, w2: np.ndarray) -> Any:
    """``P(A_t = 1 | H_t)`` of LC."""
    return expit(-0.3 + 0.6 * l_t + 0.4 * l_prev + 0.8 * a_prev - 0.3 * w2)


def lc_retention(l_t: np.ndarray, a_t: np.ndarray) -> Any:
    """``P(C_t = 1 | H_t, A_t)`` of LC."""
    return expit(2.5 - 0.4 * l_t + 0.3 * a_t)


def _lc_paths(
    n: int, rng: np.random.Generator, policy: Callable[[np.ndarray], np.ndarray] | None = None
) -> dict[str, np.ndarray]:
    """Uncensored LC trajectories; ``policy`` maps ``pi_t`` to the drawing probability."""
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.5, size=n).astype(float)
    l_prev, a_prev = np.zeros(n), np.zeros(n)
    out: dict[str, np.ndarray] = {"W1": w1, "W2": w2}
    y = 0.5 * w1 + 0.4 * w2
    for t in range(1, LC_NODES + 1):
        l_t = 0.4 * l_prev + 0.5 * a_prev + 0.3 * w1 + rng.normal(size=n)
        pi = lc_propensity(l_t, l_prev, a_prev, w2)
        q = pi if policy is None else policy(pi)
        a_t = (rng.random(n) < q).astype(float)
        out[f"L{t}"], out[f"A{t}"], out[f"pi{t}"] = l_t, a_t, pi
        y = y + 0.4 * l_t + 0.5 * a_t
        l_prev, a_prev = l_t, a_t
    out["Y"] = y + rng.normal(size=n)
    return out


def draw_lc(n: int, seed: int) -> pd.DataFrame:
    """``n`` rows of LC with monotone censoring; columns ``W1 W2 L1 A1 C1 ... L3 A3 C3 Y``.

    A unit censored after node ``t`` has every later column and ``Y`` missing.
    """
    rng = np.random.default_rng(seed)
    paths = _lc_paths(n, rng)
    columns: dict[str, np.ndarray] = {"W1": paths["W1"], "W2": paths["W2"]}
    alive = np.ones(n, dtype=bool)
    for t in range(1, LC_NODES + 1):
        l_t, a_t = paths[f"L{t}"], paths[f"A{t}"]
        stay = rng.random(n) < lc_retention(l_t, a_t)
        columns[f"L{t}"] = np.where(alive, l_t, np.nan)
        columns[f"A{t}"] = np.where(alive, a_t, np.nan)
        columns[f"C{t}"] = np.where(alive, stay.astype(float), np.nan)
        alive = alive & stay
    columns["Y"] = np.where(alive, paths["Y"], np.nan)
    frame = pd.DataFrame(columns)
    observed = frame["Y"].dropna()
    if (observed.abs() > LC_Q_BOUNDS[1]).any():
        raise ValueError(f"LC seed {seed} drew an outcome outside q_bounds {LC_Q_BOUNDS}")
    return frame


def lc_columns() -> dict[str, Any]:
    """LC's ``LongitudinalTreatment`` columns."""
    return {
        "outcome": "Y",
        "treatment": ["A1", "A2", "A3"],
        "baseline": ["W1", "W2"],
        "time_varying": [["L1"], ["L2"], ["L3"]],
        "censoring": ["C1", "C2", "C3"],
    }


def lc_static_truth(regimen: int) -> float:
    """``E[Y^a]`` of LC under ``A_t = a`` at every node, exactly (the law is linear).

    ``E[L_t] = 0.4 E[L_{t-1}] + 0.5 a`` (``E[W1] = 0``), so ``E[Y^a] = 0.2 + sum_t (0.4 E[L_t] +
    0.5 a)`` with ``E[0.4 W2] = 0.2``.
    """
    mean_l, total = 0.0, 0.2
    for t in range(1, LC_NODES + 1):
        mean_l = 0.4 * mean_l + 0.5 * (regimen if t > 1 else 0.0)
        total += 0.4 * mean_l + 0.5 * regimen
    return total


#: The IPSI tilt of the study: odds ×2 against the natural course.
IPSI_DELTA = 2.0
#: Monte Carlo trajectories of the IPSI truth, and the chunk they are drawn in.
IPSI_TRUTH_DRAWS = 10_000_000
IPSI_TRUTH_CHUNK = 500_000


def _tilt(p: np.ndarray) -> np.ndarray:
    return np.asarray(IPSI_DELTA * p / (IPSI_DELTA * p + 1.0 - p))


def ipsi_truth(seed: int, draws: int = IPSI_TRUTH_DRAWS) -> dict[str, float]:
    """The declared Monte Carlo IPSI truth of LC: ``E[Y^q]`` at odds ×2, ``E[Y]``, the
    contrast, and each one's Monte Carlo SE, from ``draws`` uncensored trajectories.

    ``A_t ~ Bernoulli(q_t)`` with ``q_t = delta pi_t / (delta pi_t + 1 - pi_t)``. The law's
    censoring is not part of the truth: the target intervenes on it.
    """
    rng = np.random.default_rng(seed)
    tilted_sum = tilted_sq = natural_sum = natural_sq = diff_sum = diff_sq = 0.0
    done = 0
    while done < draws:
        size = min(IPSI_TRUTH_CHUNK, draws - done)
        # Common random numbers: both paths read one stream, so each uniform decides A_t under
        # both policies and the contrast's Monte Carlo SE is the coupled difference's.
        state = int(rng.integers(0, 2**63 - 1))
        tilted = _lc_paths(size, np.random.default_rng(state), _tilt)["Y"]
        natural = _lc_paths(size, np.random.default_rng(state))["Y"]
        tilted_sum += float(tilted.sum())
        tilted_sq += float((tilted**2).sum())
        natural_sum += float(natural.sum())
        natural_sq += float((natural**2).sum())
        diff = tilted - natural
        diff_sum += float(diff.sum())
        diff_sq += float((diff**2).sum())
        done += size

    def mean_se(total: float, square: float) -> tuple[float, float]:
        mean = total / draws
        return mean, math.sqrt(max(square / draws - mean**2, 0.0) / draws)

    tilted_mean, tilted_se = mean_se(tilted_sum, tilted_sq)
    natural_mean, natural_se = mean_se(natural_sum, natural_sq)
    diff_mean, diff_se = mean_se(diff_sum, diff_sq)
    return {
        "tilted": tilted_mean,
        "tilted_se": tilted_se,
        "natural": natural_mean,
        "natural_se": natural_se,
        "contrast": diff_mean,
        "contrast_se": diff_se,
    }


def lc_oracle_node(frame: pd.DataFrame, node: int, role: str = "treatment") -> dict[str, Any]:
    """The true node mechanism of LC on the rows at risk, for the oracle history test.

    Returns the at-risk rows, the observed labels, the ``(n_t, 2)`` true probabilities and the
    full history window ``[W1, W2, L_1..L_t, A_1..A_{t-1}]`` (``A_t`` too for retention).
    """
    at_risk = np.ones(len(frame), dtype=bool)
    for t in range(1, node):
        at_risk &= frame[f"C{t}"].to_numpy() == 1.0
    sub = frame.loc[at_risk]
    l_t = sub[f"L{node}"].to_numpy()
    l_prev = sub[f"L{node - 1}"].to_numpy() if node > 1 else np.zeros(len(sub))
    a_prev = sub[f"A{node - 1}"].to_numpy() if node > 1 else np.zeros(len(sub))
    columns = [sub["W1"], sub["W2"], *(sub[f"L{t}"] for t in range(1, node + 1))]
    columns += [sub[f"A{t}"] for t in range(1, node)]
    if role == "treatment":
        p = lc_propensity(l_t, l_prev, a_prev, sub["W2"].to_numpy())
        labels = sub[f"A{node}"].to_numpy()
    else:
        p = lc_retention(l_t, sub[f"A{node}"].to_numpy())
        labels = sub[f"C{node}"].to_numpy()
        columns.append(sub[f"A{node}"])
    return {
        "rows": np.flatnonzero(at_risk),
        "labels": labels.astype(np.int64),
        "probabilities": np.column_stack([1.0 - p, p]),
        "x": np.column_stack([np.asarray(c, dtype=float) for c in columns]),
    }


# ------------------------------------------------------------------ LM


def lm_means(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """The conditional means of ``A1`` and ``A2`` given their histories."""
    w1, w2 = frame["W1"].to_numpy(), frame["W2"].to_numpy()
    m1 = 0.5 * w1 + 0.4 * w2
    m2 = 0.5 * frame["L2"].to_numpy() + 0.3 * frame["A1"].to_numpy() - 0.3 * w2
    return m1, m2


def draw_lm(n: int, seed: int) -> pd.DataFrame:
    """``n`` rows of LM: ``W1 W2 A1 L2 A2 Y``."""
    rng = np.random.default_rng(seed)
    w1 = rng.normal(size=n)
    w2 = rng.binomial(1, 0.5, size=n).astype(float)
    a1 = 0.5 * w1 + 0.4 * w2 + rng.normal(size=n)
    l2 = 0.4 * a1 + 0.3 * w1 + rng.normal(size=n)
    a2 = 0.5 * l2 + 0.3 * a1 - 0.3 * w2 + rng.normal(size=n)
    y = a1 + a2 + 0.5 * l2 + 0.5 * w1 + rng.normal(size=n)
    if (np.abs(y) > LM_Q_BOUNDS[1]).any():
        raise ValueError(f"LM seed {seed} drew an outcome outside q_bounds {LM_Q_BOUNDS}")
    return pd.DataFrame({"W1": w1, "W2": w2, "A1": a1, "L2": l2, "A2": a2, "Y": y})


def lm_columns() -> dict[str, Any]:
    """LM's ``LongitudinalTreatment`` columns."""
    return {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], ["L2"]],
        "continuous_treatment": ["A1", "A2"],
    }


def lm_truth(shift: float = 0.5) -> float:
    """``psi`` of LM under ``Shift(shift)`` at both nodes, exactly (linear-Gaussian).

    With ``A_t -> A_t + s``: ``E[A1^s] = 0.2 + s``, ``E[L2^s] = 0.4 E[A1^s]``,
    ``E[A2^s] = 0.5 E[L2^s] + 0.3 E[A1^s] - 0.15 + s``, ``E[Y^s] = E[A1^s] + E[A2^s] +
    0.5 E[L2^s]``.
    """
    a1 = 0.2 + shift
    l2 = 0.4 * a1
    a2 = 0.5 * l2 + 0.3 * a1 - 0.15 + shift
    return a1 + a2 + 0.5 * l2


def lm_oracle_pit(frame: pd.DataFrame, node: int) -> np.ndarray:
    """The true PIT ``Phi(A_t - m_t)`` of LM at ``node``."""
    m1, m2 = lm_means(frame)
    a = frame[f"A{node}"].to_numpy()
    return np.asarray(norm.cdf(a - (m1 if node == 1 else m2)))


def lm_oracle_ratio(frame: pd.DataFrame, node: int, shift: float = 0.5) -> np.ndarray:
    """The true ratio ``g(a - s | h) / g(a | h)`` of ``Shift(s)`` at ``node``."""
    m1, m2 = lm_means(frame)
    a = frame[f"A{node}"].to_numpy()
    m = m1 if node == 1 else m2
    return np.asarray(np.exp(0.5 * ((a - m) ** 2 - (a - shift - m) ** 2)))


def lm_history(frame: pd.DataFrame, node: int) -> np.ndarray:
    """LM's history window at ``node``: ``[W1, W2]``, then ``[W1, W2, L2, A1]``."""
    if node == 1:
        return frame[["W1", "W2"]].to_numpy(dtype=float)
    return frame[["W1", "W2", "L2", "A1"]].to_numpy(dtype=float)


# ------------------------------------------------------------------ pipelines


class DropCurrentCovariate(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Drop ``L_t`` from an LC treatment design at nodes 2 and 3 (P-gdrop).

    The node is read from the design's column count: LC's treatment design at node ``t`` is
    ``[W1, W2, L_1..L_t, A_1..A_{t-1}]``, ``2t + 1`` columns, so ``L_t`` sits at ``t + 1``. The
    node-1 design (3 columns) passes untouched.
    """

    def fit(self, X: Any, y: Any = None) -> DropCurrentCovariate:
        return self

    def transform(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        index = dropped_index(x.shape[1])
        return x if index is None else np.delete(x, index, axis=1)


def dropped_index(width: int) -> int | None:
    """The column :class:`DropCurrentCovariate` drops from a design of ``width`` columns."""
    if width in (5, 7):
        node = (width - 1) // 2
        return node + 1
    return None


class DropL2(BaseEstimator, TransformerMixin):  # type: ignore[misc]
    """Drop ``L2`` from an LM node-2 design (P-ddrop, P-rdrop).

    ``route="hazard"``: the pooled hazard design is ``[W1, W2, bin index, bins]`` at node 1
    and ``[W1, W2, L2, A1, bin index, bins]`` at node 2, and the bin count is refined per node,
    so the width does not name the node. Column 3 does: a 0/1 bin indicator at node 1, the
    continuous ``A1`` at node 2. ``L2`` sits at 2.

    ``route="ratio"``: the classifier design is ``[a, label, W1, W2]`` at node 1 and
    ``[a, label, W1, W2, L2, A1]`` at node 2; ``L2`` sits at 4 of the six columns.

    Parameters
    ----------
    route : {"hazard", "ratio"}
        The design the transformer receives.
    """

    def __init__(self, route: str = "hazard") -> None:
        self.route = route

    def fit(self, X: Any, y: Any = None) -> DropL2:
        return self

    def transform(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        index = l2_index(x, self.route)
        return x if index is None else np.delete(x, index, axis=1)


def l2_index(x: np.ndarray, route: str) -> int | None:
    """The column of ``L2`` in an LM design read by :class:`DropL2`, or ``None`` at node 1."""
    if route == "ratio":
        return 4 if x.shape[1] == 6 else None
    third = x[:, 3]
    return 2 if np.any((third != 0.0) & (third != 1.0)) else None


def glm_logistic() -> Any:
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(C=1e6, max_iter=5000)


def glm_gaussian() -> Any:
    from sklearn.linear_model import LinearRegression

    return LinearRegression()


def small_super_learner(seed: int) -> Any:
    """Part B's small Super Learner: a degree-2 GLM and 40 extra trees, 3 inner folds."""
    from tests.studies._learner_assessment_dose_laws import super_learner

    return super_learner(seed)


def mechanism_super_learner(seed: int) -> Any:
    """P-gSL's mechanism: a degree-2 logistic and a shallow regularized booster, 3 inner folds."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, StandardScaler

    from cleverly import SuperLearner

    library = [
        (
            "logit2",
            make_pipeline(
                StandardScaler(),
                PolynomialFeatures(2, include_bias=False),
                LogisticRegression(C=1.0, max_iter=5000),
            ),
        ),
        (
            "hgb",
            HistGradientBoostingClassifier(
                max_depth=2,
                learning_rate=0.05,
                max_iter=200,
                l2_regularization=1.0,
                random_state=seed,
            ),
        ),
    ]
    return SuperLearner(library=library, task="classification", n_folds=3, random_state=seed)


def nearest_neighbour(k: int) -> Any:
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=k))


def random_forest(seed: int) -> Any:
    from sklearn.ensemble import RandomForestRegressor

    return RandomForestRegressor(n_estimators=50, random_state=seed)


def lm_hazard_learner(drop: bool) -> Any:
    """P-dok's density learner on ``[H_t, bins]`` (Part B's logistic hazard); P-ddrop drops
    ``L2`` from the node-2 history."""
    from sklearn.pipeline import Pipeline as SkPipeline

    from tests.studies._learner_assessment_dose_laws import hazard_learner

    final = hazard_learner(2)
    if not drop:
        return final
    return SkPipeline([("dropl2", DropL2("hazard")), *final.steps])


def lm_ratio_classifier(drop: bool) -> Any:
    """P-rok's ratio classifier: a logistic on ``[a, H_t]`` (``C = 1e4``); P-rdrop drops
    ``L2`` at node 2 (:class:`DropL2`)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline as SkPipeline
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    final = make_pipeline(StandardScaler(), LogisticRegression(C=1e4, max_iter=5000))
    if not drop:
        return final
    return SkPipeline([("dropl2", DropL2("ratio")), *final.steps])


@dataclass(frozen=True)
class Pipeline:
    """One pipeline of plan 5.2.

    Parameters
    ----------
    name : str
        The pipeline's name.
    law : {"LC", "LM"}
        Its law.
    method : str
        ``"tmle"``, ``"sdr"`` or ``"ipsi"``.
    learners : callable
        ``(n, seed) -> keyword arguments`` of its learners.
    cross_fit : bool
        Five folds, or in sample.
    ratio : str or None
        The continuous-node route.
    """

    name: str
    law: str
    method: str
    learners: Callable[[int, int], Mapping[str, Any]]
    cross_fit: bool = True
    ratio: str | None = None


def _glm(n: int, seed: int) -> dict[str, Any]:
    return {
        "outcome_learner": glm_gaussian(),
        "pseudo_learner": glm_gaussian(),
        "treatment_learner": glm_logistic(),
        "censoring_learner": glm_logistic(),
    }


def _with(**changes: Callable[[int, int], Any]) -> Callable[[int, int], dict[str, Any]]:
    def build(n: int, seed: int) -> dict[str, Any]:
        found = _glm(n, seed)
        for key, make in changes.items():
            found[key] = make(n, seed)
        return found

    return build


def _gdrop(n: int, seed: int) -> Any:
    from sklearn.pipeline import make_pipeline

    return make_pipeline(DropCurrentCovariate(), glm_logistic())


PIPELINES: Mapping[str, Pipeline] = {
    "P-ok": Pipeline("P-ok", "LC", "tmle", _glm),
    "P-ok-SDR": Pipeline("P-ok-SDR", "LC", "sdr", _glm),
    "P-ok-SDR-SL": Pipeline(
        "P-ok-SDR-SL",
        "LC",
        "sdr",
        _with(
            outcome_learner=lambda n, s: small_super_learner(s),
            pseudo_learner=lambda n, s: small_super_learner(s),
        ),
    ),
    # Propensity correct, regressions misspecified (impl review C1, I-m2): under the odds x2
    # tilt the regressions m_t are nonlinear, because the tilted propensity is logistic in the
    # tilt, so the GLM regressions are wrong; the estimate stays consistent through the correct
    # propensity (Kennedy 2019, Theorem 3).
    "P-ok-IPSI": Pipeline("P-ok-IPSI", "LC", "ipsi", _glm),
    "P-ok-SL": Pipeline(
        "P-ok-SL",
        "LC",
        "tmle",
        _with(
            outcome_learner=lambda n, s: small_super_learner(s),
            pseudo_learner=lambda n, s: small_super_learner(s),
        ),
    ),
    "P-gSL": Pipeline(
        "P-gSL",
        "LC",
        "tmle",
        _with(
            treatment_learner=lambda n, s: mechanism_super_learner(s),
            censoring_learner=lambda n, s: mechanism_super_learner(s),
        ),
    ),
    "P-gdrop": Pipeline("P-gdrop", "LC", "tmle", _with(treatment_learner=_gdrop)),
    "P-gdrop-IPSI": Pipeline("P-gdrop-IPSI", "LC", "ipsi", _with(treatment_learner=_gdrop)),
    "P-overfit": Pipeline(
        "P-overfit",
        "LC",
        "tmle",
        _with(
            outcome_learner=lambda n, s: nearest_neighbour(1),
            pseudo_learner=lambda n, s: nearest_neighbour(1),
        ),
    ),
    "P-overfit-last": Pipeline(
        "P-overfit-last", "LC", "tmle", _with(outcome_learner=lambda n, s: nearest_neighbour(1))
    ),
    "P-ins": Pipeline(
        "P-ins",
        "LC",
        "tmle",
        _with(
            outcome_learner=lambda n, s: random_forest(s),
            pseudo_learner=lambda n, s: random_forest(s),
        ),
        cross_fit=False,
    ),
    "P-slow": Pipeline(
        "P-slow",
        "LC",
        "tmle",
        _with(
            outcome_learner=lambda n, s: nearest_neighbour(max(1, round(n**0.3))),
            pseudo_learner=lambda n, s: nearest_neighbour(max(1, round(n**0.3))),
        ),
    ),
    "P-dok": Pipeline(
        "P-dok",
        "LM",
        "tmle",
        lambda n, s: {
            "outcome_learner": glm_gaussian(),
            "pseudo_learner": glm_gaussian(),
            "treatment_learner": lm_hazard_learner(False),
        },
        ratio="density",
    ),
    "P-ddrop": Pipeline(
        "P-ddrop",
        "LM",
        "tmle",
        lambda n, s: {
            "outcome_learner": glm_gaussian(),
            "pseudo_learner": glm_gaussian(),
            "treatment_learner": lm_hazard_learner(True),
        },
        ratio="density",
    ),
    "P-rok": Pipeline(
        "P-rok",
        "LM",
        "tmle",
        lambda n, s: {
            "outcome_learner": glm_gaussian(),
            "pseudo_learner": glm_gaussian(),
            "treatment_learner": lm_ratio_classifier(False),
        },
        ratio="classifier",
    ),
    "P-rdrop": Pipeline(
        "P-rdrop",
        "LM",
        "tmle",
        lambda n, s: {
            "outcome_learner": glm_gaussian(),
            "pseudo_learner": glm_gaussian(),
            "treatment_learner": lm_ratio_classifier(True),
        },
        ratio="classifier",
    ),
}


#: How the docs describe each pipeline. P-dok follows Part B's Q-ok, and P-ok-SL follows the
#: pilot's reading (pilot review C, P1 and P3): a coverage flag on P-dok is a correct detection of
#: the binned hazard density's inexactness, and a ladder reading on P-ok-SL reads its short SE.
LABELS: Mapping[str, str] = {
    "P-ok": "correct GLM nuisances",
    "P-ok-SDR": "SDR with correct GLM nuisances",
    "P-ok-SDR-SL": "SDR with a Super Learner outcome and pseudo-outcome regression",
    "P-ok-IPSI": "propensity correct, regressions misspecified",
    "P-ok-SL": (
        "an adaptive outcome regression whose reported SE falls short on most fits (its coverage "
        "is read on the direct simulation)"
    ),
    "P-gSL": "Super Learner treatment and censoring mechanisms",
    "P-gdrop": "a treatment mechanism without the current covariate",
    "P-gdrop-IPSI": "IPSI with a treatment mechanism without the current covariate",
    "P-overfit": "1-nearest-neighbour outcome and pseudo-outcome regressions",
    "P-overfit-last": "a 1-nearest-neighbour outcome regression at the last node",
    "P-ins": "in-sample random-forest regressions",
    "P-slow": "nearest-neighbour regressions, consistent but slow",
    "P-dok": "a valid estimate and an inexact hazard density",
    "P-ddrop": "a hazard density without L2",
    "P-rok": "a correct ratio classifier",
    "P-rdrop": "a ratio classifier without L2",
}


def draw(law: str, n: int, seed: int) -> pd.DataFrame:
    """One data set of ``law``."""
    return draw_lc(n, seed) if law == "LC" else draw_lm(n, seed)


def fit(pipeline: str, frame: pd.DataFrame, seed: int) -> Any:
    """Fit ``pipeline`` on ``frame`` through the library, five folds unless in sample."""
    from cleverly import CausalStudy, IncrementalEffect, LongitudinalTreatment, RegimeMean
    from cleverly.interventions import Incremental, Shift

    spec = PIPELINES[pipeline]
    n = len(frame)
    options: dict[str, Any] = {
        **spec.learners(n, seed),
        "random_state": seed,
        "simultaneous": False,
    }
    if spec.cross_fit:
        options["n_folds"] = 5
    else:
        options["cross_fit"] = False
    if spec.law == "LC":
        study = CausalStudy(frame, design=LongitudinalTreatment(**lc_columns()))
        options["q_bounds"] = LC_Q_BOUNDS
        if spec.method == "ipsi":
            effect = study.identify(IncrementalEffect([Incremental(1.0), Incremental(IPSI_DELTA)]))
            options.pop("censoring_learner", None)
            return effect.estimate("ipsi", censoring_learner=glm_logistic(), **options)
        effect = study.identify(RegimeMean({"always": 1, "never": 0}))
        return effect.estimate(None if spec.method == "tmle" else spec.method, **options)
    study = CausalStudy(frame, design=LongitudinalTreatment(**lm_columns()))
    options["q_bounds"] = LM_Q_BOUNDS
    options["ratio"] = spec.ratio
    effect = study.identify(RegimeMean({"shift": Shift(LM_SHIFT, cap=None)}))
    return effect.estimate(None, **options)


def estimand(pipeline: str, result: Any) -> str:
    """The alias a cell reads: ``always`` on LC, the tilt contrast on IPSI, the shift on LM."""
    names = list(result.estimates)
    if PIPELINES[pipeline].method == "ipsi":
        return names[0]
    for name in names:
        if "always" in name and "vs" not in name:
            return name
    return names[0]


def lc_truth(pipeline: str, ipsi: Mapping[str, float] | None = None) -> float:
    """The truth a pipeline's estimate is read against."""
    spec = PIPELINES[pipeline]
    if spec.law == "LM":
        return lm_truth()
    if spec.method == "ipsi":
        if ipsi is None:
            raise ValueError("an IPSI pipeline reads the declared Monte Carlo truth")
        return float(ipsi["contrast"])
    return lc_static_truth(1)


def own_input_basis(width_drop: Callable[[int], int | None]) -> Callable[[np.ndarray], np.ndarray]:
    """K1's mutation basis: the history window less the column the reduced learner drops."""

    def basis(x: np.ndarray) -> np.ndarray:
        index = width_drop(x.shape[1])
        kept = x if index is None else np.delete(x, index, axis=1)
        return np.column_stack([np.ones(x.shape[0]), kept])

    return basis


def intercept_basis(x: np.ndarray) -> np.ndarray:
    """K2's mutation basis: the intercept only."""
    return np.ones((np.asarray(x).shape[0], 1))


def names(values: Sequence[str]) -> tuple[str, ...]:
    """A tuple of names (a declaration helper)."""
    return tuple(values)
