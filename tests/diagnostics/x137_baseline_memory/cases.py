"""The calibration cells of the longitudinal baselines' memory guard (X137 part D2).

Each cell is one fit in a fresh process (:mod:`.run`), named ``<estimator>-<setting>``. The panel
has five nodes with a binary treatment and a retention indicator each, ``width`` Gaussian baseline
columns, one Gaussian and one binary covariate at every later node, and a binary end-of-study
outcome. Two static regimens are fitted with GLM learners.

:data:`FIT` cells set the constants, one setting of them with scikit-learn's logistic and linear
learners, whose copies the trace does not see. :data:`CHECK` cells set none: they test the
prediction between and beside the fitted settings, with both kinds of learner.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

ESTIMATORS = ("gcomp", "ipw", "parametric_gformula")


@dataclass(frozen=True)
class Cell:
    """One calibration fit.

    Parameters
    ----------
    name : str
        The cell's name.
    estimator : str
        ``"gcomp"``, ``"ipw"`` or ``"parametric_gformula"``.
    n : int
        Units.
    width : int
        Baseline columns.
    nodes : int
        Treatment nodes.
    regimens : int
        Static regimens; a policy cell's regimens hold a policy at every node.
    horizons : tuple of int
        The reported horizons of a survival outcome; empty for an end-of-study outcome.
    causes : int
        Absorbing causes of a survival outcome.
    levels : int
        Treatment levels at every node.
    policy : bool
        Whether every regimen is a stochastic policy.
    policy_nodes : int
        The first nodes that hold the policy, with level 1 after them; 0 for every node.
    rule : bool
        Whether every regimen is a deterministic rule of the first baseline column at every node.
    interactions : int
        The interaction order of every GLM but the retention models, whose few drop-outs would
        separate on that many columns.
    clusters : int
        Clusters; 0 for an unclustered fit.
    bootstrap : int
        Bootstrap replicates.
    jobs : int
        ``n_jobs``.
    n_multiplier : int
        The band's multiplier draws; 0 fits with ``simultaneous=False``.
    draws : int
        The g-formula's ``n_draws``.
    derivative_draws : int
        Its ``n_derivative_draws``; 0 leaves the default.
    categories : tuple of int
        The classes of one categorical covariate at each node from the second on; empty for none.
        Only the g-formula models it.
    learner : str
        ``"glm"``, or ``"sklearn"`` for scikit-learn's logistic and linear learners.
    """

    name: str
    estimator: str
    n: int = 20_000
    width: int = 100
    nodes: int = 5
    regimens: int = 2
    horizons: tuple[int, ...] = ()
    causes: int = 1
    levels: int = 2
    policy: bool = False
    policy_nodes: int = 0
    rule: bool = False
    interactions: int = 1
    clusters: int = 0
    bootstrap: int = 0
    jobs: int = 1
    n_multiplier: int = 10_000
    draws: int = 10
    derivative_draws: int = 0
    categories: tuple[int, ...] = ()
    learner: str = "glm"


ALL = (1, 2, 3, 4, 5)

#: The settings that set the constants.
_FIT: dict[str, dict[str, Any]] = {
    "n5w20": {"n": 5_000, "width": 20},
    "n20w20": {"width": 20},
    "n20w100": {},
    "n60w100": {"n": 60_000},
    "T2": {"nodes": 2},
    "r6": {"regimens": 6},
    "h5": {"width": 50, "horizons": ALL},
    "c2": {"width": 50, "horizons": ALL, "causes": 2},
    "l4": {"width": 50, "levels": 4},
    "p4": {"width": 50, "levels": 4, "policy": True},
    "i2w20": {"width": 20, "interactions": 2},
    "g200": {"width": 50, "clusters": 200},
    "b20": {"width": 20, "bootstrap": 20},
    "b20j4": {"width": 20, "bootstrap": 20, "jobs": 4},
    "m0": {"width": 20, "n_multiplier": 0},
    "m20k": {"width": 20, "n_multiplier": 20_000},
    "p6h5c2": {"width": 20, "levels": 6, "policy": True, "horizons": ALL, "causes": 2},
    "n8p6h5c2g200": {
        "n": 8_000,
        "width": 20,
        "levels": 6,
        "policy": True,
        "horizons": ALL,
        "causes": 2,
        "clusters": 200,
    },
    "n12i2w20": {"n": 12_000, "width": 20, "interactions": 2},
    "n25p2i2T3m0": {
        "n": 25_000,
        "width": 26,
        "nodes": 3,
        "policy": True,
        "interactions": 2,
        "n_multiplier": 0,
    },
    "n12p2i2": {"n": 12_000, "width": 20, "policy": True, "interactions": 2},
    "n5p2": {"n": 5_000, "width": 20, "policy": True},
    "n5p4m0": {"n": 5_000, "width": 20, "levels": 4, "policy": True, "n_multiplier": 0},
    "n10p4": {"n": 10_000, "width": 20, "levels": 4, "policy": True},
    "n60p2T2": {"n": 60_000, "nodes": 2, "policy": True},
    "n60p2T2m0": {"n": 60_000, "nodes": 2, "policy": True, "n_multiplier": 0},
    "n60p2T2one": {"n": 60_000, "nodes": 2, "policy": True, "policy_nodes": 1},
    "n60p2T2onem0": {
        "n": 60_000,
        "nodes": 2,
        "policy": True,
        "policy_nodes": 1,
        "n_multiplier": 0,
    },
    "sk-n60p2T3one": {
        "n": 60_000,
        "nodes": 3,
        "policy": True,
        "policy_nodes": 1,
        "learner": "sklearn",
    },
    "n5ruleb8j4": {"n": 5_000, "width": 20, "rule": True, "bootstrap": 8, "jobs": 4},
    "n5p2b4j2": {"n": 5_000, "width": 20, "policy": True, "bootstrap": 4, "jobs": 2},
    "p4h3b4j2": {
        "width": 20,
        "levels": 4,
        "policy": True,
        "horizons": (1, 3, 5),
        "bootstrap": 4,
        "jobs": 2,
    },
}

#: The settings that test the constants.
_CHECK: dict[str, dict[str, Any]] = {
    "n10w50": {"n": 10_000, "width": 50},
    "n60w20": {"n": 60_000, "width": 20},
    "T3": {"nodes": 3},
    "r4": {"regimens": 4},
    "h3": {"width": 50, "horizons": (1, 3, 5)},
    "c3": {"width": 50, "horizons": ALL, "causes": 3},
    "l3": {"width": 50, "levels": 3},
    "p2": {"width": 50, "levels": 2, "policy": True},
    "i2w10": {"width": 10, "interactions": 2},
    "g2000": {"width": 50, "clusters": 2_000},
    "b10": {"width": 20, "bootstrap": 10},
    "b20j2": {"width": 20, "bootstrap": 20, "jobs": 2},
    "p4h5c2b6j2": {
        "width": 20,
        "levels": 4,
        "policy": True,
        "horizons": ALL,
        "causes": 2,
        "bootstrap": 6,
        "jobs": 2,
    },
    "n15i2w20": {"n": 15_000, "width": 20, "interactions": 2},
    "n12p2r4i2g100": {
        "n": 12_000,
        "width": 20,
        "regimens": 4,
        "policy": True,
        "interactions": 2,
        "clusters": 100,
    },
    "n7p5": {"n": 7_000, "width": 20, "levels": 5, "policy": True},
    "n5p3r4": {"n": 5_000, "width": 20, "levels": 3, "policy": True, "regimens": 4},
    "n10p2m0": {"n": 10_000, "width": 20, "policy": True, "n_multiplier": 0},
    "n30p4T3": {"n": 30_000, "nodes": 3, "levels": 4, "policy": True},
    "n20p2i2T3m0": {
        "n": 20_000,
        "width": 26,
        "nodes": 3,
        "policy": True,
        "interactions": 2,
        "n_multiplier": 0,
    },
    "n30p2i2T4m0": {
        "n": 30_000,
        "width": 20,
        "nodes": 4,
        "policy": True,
        "interactions": 2,
        "n_multiplier": 0,
    },
    "n30p2i2T2one": {
        "n": 30_000,
        "width": 20,
        "nodes": 2,
        "policy": True,
        "policy_nodes": 1,
        "interactions": 2,
    },
    "sk-n60p2T2one": {
        "n": 60_000,
        "nodes": 2,
        "policy": True,
        "policy_nodes": 1,
        "learner": "sklearn",
    },
    "sk-n40p2T3one": {
        "n": 40_000,
        "nodes": 3,
        "policy": True,
        "policy_nodes": 1,
        "learner": "sklearn",
    },
    "sk-n60p3T4one": {
        "n": 60_000,
        "width": 50,
        "nodes": 4,
        "levels": 3,
        "policy": True,
        "policy_nodes": 1,
        "learner": "sklearn",
    },
    "n5ruleb2j2": {"n": 5_000, "width": 20, "rule": True, "bootstrap": 2, "jobs": 2},
    "n5p2b8j4": {"n": 5_000, "width": 20, "policy": True, "bootstrap": 8, "jobs": 4},
    "n30p2T2oneb4j2": {
        "n": 30_000,
        "nodes": 2,
        "policy": True,
        "policy_nodes": 1,
        "bootstrap": 4,
        "jobs": 2,
    },
    "n30p2T2oneb8j4": {
        "n": 30_000,
        "nodes": 2,
        "policy": True,
        "policy_nodes": 1,
        "bootstrap": 8,
        "jobs": 4,
    },
    "n60w40r6T2b4j2": {
        "n": 60_000,
        "width": 40,
        "nodes": 2,
        "regimens": 6,
        "bootstrap": 4,
        "jobs": 2,
    },
    "sk-n60T3": {"n": 60_000, "nodes": 3, "learner": "sklearn"},
    "sk-n30p2T2": {"n": 30_000, "nodes": 2, "policy": True, "learner": "sklearn"},
    "sk-n60p2T2": {"n": 60_000, "nodes": 2, "policy": True, "learner": "sklearn"},
    "m5k": {"width": 20, "n_multiplier": 5_000},
    "sk-n20w100": {"learner": "sklearn"},
    "sk-n60w100": {"n": 60_000, "learner": "sklearn"},
    "sk-n20w20": {"width": 20, "learner": "sklearn"},
    "n40p4r3h5c2": {
        "n": 40_000,
        "width": 20,
        "levels": 4,
        "policy": True,
        "regimens": 3,
        "horizons": ALL,
        "causes": 2,
    },
    "T8p4h8": {
        "width": 20,
        "nodes": 8,
        "levels": 4,
        "policy": True,
        "horizons": (1, 2, 3, 4, 5, 6, 7, 8),
    },
}

#: Settings too small for IPW, whose treatment models of six levels or with interactions separate.
_FIT_SMALL: dict[str, dict[str, Any]] = {
    "n5p6h5c2g200": {
        "n": 5_000,
        "width": 20,
        "levels": 6,
        "policy": True,
        "horizons": ALL,
        "causes": 2,
        "clusters": 200,
    },
    "n10i2w20": {"n": 10_000, "width": 20, "interactions": 2},
}
_CHECK_SMALL: dict[str, dict[str, Any]] = {
    "n9i2w20": {"n": 9_000, "width": 20, "interactions": 2},
    "n5p6": {"n": 5_000, "width": 20, "levels": 6, "policy": True},
}

#: The g-formula's own settings; the other two have neither.
_FIT_DRAWS: dict[str, dict[str, Any]] = {
    "d5": {"width": 20, "draws": 5},
    "d40": {"width": 20, "draws": 40, "derivative_draws": 10},
    "dd5": {"width": 20, "derivative_draws": 5},
    "dd20": {"width": 20, "derivative_draws": 20},
    "n60h5c2dd20": {
        "n": 60_000,
        "width": 20,
        "horizons": ALL,
        "causes": 2,
        "derivative_draws": 20,
    },
    "n60r6h5c2dd5": {
        "n": 60_000,
        "width": 20,
        "regimens": 6,
        "horizons": ALL,
        "causes": 2,
        "derivative_draws": 5,
    },
    "k17h5c2": {"width": 20, "horizons": ALL, "causes": 2, "categories": (17,)},
    "n5k17": {"n": 5_000, "width": 20, "categories": (17,)},
    "n60k6": {"n": 60_000, "width": 20, "categories": (6, 6, 6, 6)},
}
_CHECK_DRAWS: dict[str, dict[str, Any]] = {
    "d20": {"width": 20, "draws": 20, "derivative_draws": 10},
    "dd10": {"width": 20, "derivative_draws": 10},
    "n60l3r3h5c2dd20": {
        "n": 60_000,
        "width": 20,
        "levels": 3,
        "regimens": 3,
        "horizons": ALL,
        "causes": 2,
        "derivative_draws": 20,
    },
    "n100w10h5c2dd20": {
        "n": 100_000,
        "width": 10,
        "horizons": ALL,
        "causes": 2,
        "derivative_draws": 20,
    },
    "l4h5g200dd5": {
        "width": 50,
        "levels": 4,
        "horizons": ALL,
        "clusters": 200,
        "derivative_draws": 5,
    },
    "n60r6h5": {
        "n": 60_000,
        "width": 20,
        "regimens": 6,
        "horizons": ALL,
        "draws": 5,
        "derivative_draws": 5,
    },
    "n8k17h5c2": {
        "n": 8_000,
        "width": 20,
        "horizons": ALL,
        "causes": 2,
        "categories": (17,),
    },
    "k17h5dd20": {
        "width": 20,
        "horizons": ALL,
        "categories": (17,),
        "derivative_draws": 20,
    },
    "k8h3": {"width": 20, "horizons": (1, 3, 5), "categories": (8, 8, 8, 8)},
    "n60k17h5c2": {
        "n": 60_000,
        "width": 20,
        "horizons": ALL,
        "causes": 2,
        "categories": (17,),
    },
    "n10k17h5c2b4j2": {
        "n": 10_000,
        "width": 20,
        "horizons": ALL,
        "causes": 2,
        "categories": (17,),
        "bootstrap": 4,
        "jobs": 2,
    },
}


def _cells(
    common: dict[str, dict[str, Any]],
    small: dict[str, dict[str, Any]],
    draws: dict[str, dict[str, Any]],
) -> dict[str, Cell]:
    out = {}
    for estimator in ESTIMATORS:
        settings = {**common, **({} if estimator == "ipw" else small)}
        settings.update(draws if estimator == "parametric_gformula" else {})
        for setting, changes in settings.items():
            name = f"{estimator}-{setting}"
            out[name] = replace(Cell(name, estimator), **changes)
    return out


FIT = _cells(_FIT, _FIT_SMALL, _FIT_DRAWS)
CHECK = _cells(_CHECK, _CHECK_SMALL, _CHECK_DRAWS)
CELLS = {**FIT, **CHECK}


def frame(cell: Cell, seed: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The cell's wide frame and the keywords of its ``fit``.

    Parameters
    ----------
    cell : Cell
        The cell.
    seed : int
        The frame's seed.

    Returns
    -------
    tuple
        The frame, and the ``fit`` keywords.
    """
    rng = np.random.default_rng(seed)
    n, nodes = cell.n, range(1, cell.nodes + 1)
    w = rng.normal(size=(n, cell.width))
    columns: dict[str, Any] = {f"w{c}": w[:, c] for c in range(cell.width)}
    alive = np.ones(n, dtype=bool)  # uncensored and event-free so far
    kept = np.ones(n, dtype=bool)  # uncensored so far
    before = np.zeros(n)
    keywords: dict[str, Any] = {
        "treatment": [f"a{t}" for t in nodes],
        "baseline": [f"w{c}" for c in range(cell.width)],
        "time_varying": [
            [],
            *(
                [f"x{t}", f"b{t}", *([f"k{t}"] if t - 1 <= len(cell.categories) else [])]
                for t in nodes
                if t > 1
            ),
        ],
        "censoring": [f"c{t}" for t in nodes],
    }
    events = {j: np.zeros(n, dtype=bool) for j in range(cell.causes)}
    signal = np.zeros(n)
    for t in nodes:
        if t > 1:
            x = 0.4 * before + 0.3 * w[:, 0] + rng.normal(size=n)
            b = (rng.random(n) < expit(0.3 * before - 0.2 * w[:, 1])).astype(float)
            columns[f"x{t}"] = np.where(alive, x, np.nan)
            columns[f"b{t}"] = np.where(alive, b, np.nan)
            signal = 0.3 * x + 0.2 * b
            if t - 1 <= len(cell.categories):  # its own stream, so the other cells keep theirs
                classes = cell.categories[t - 2]
                own = np.random.default_rng([seed, t])
                tilt = np.outer(0.3 * w[:, 1], np.linspace(0.0, 1.0, classes))
                code = np.argmax(tilt + own.gumbel(size=tilt.shape), axis=1).astype(float)
                columns[f"k{t}"] = np.where(alive, code, np.nan)
        odds = np.outer(signal + 0.2 * w[:, 2], np.linspace(0.0, 1.0, cell.levels))
        odds += rng.gumbel(size=odds.shape)
        arm = np.argmax(odds, axis=1).astype(float)
        if t > 1:  # nine units in ten keep their arm, so a static regimen keeps its followers
            arm = np.where(rng.random(n) < 0.9, before, arm)
        columns[f"a{t}"] = np.where(alive, arm, np.nan)
        stays = rng.random(n) < expit(3.5 + 0.2 * w[:, 3])
        columns[f"c{t}"] = np.where(alive, stays.astype(float), np.nan)
        kept = kept & (stays | ~alive)
        alive = alive & stays
        before = arm
        if cell.horizons:
            draw = rng.random(n)
            chance = 0.14 * expit(0.4 * w[:, 4] - 0.3 * arm)
            for j in range(cell.causes):
                new = alive & (draw >= j * chance) & (draw < (j + 1) * chance)
                events[j] = events[j] | new
            happened = np.logical_or.reduce(list(events.values()))
            alive = alive & ~happened
            for j in range(cell.causes):
                columns[f"y{j}_{t}"] = np.where(kept, events[j].astype(float), np.nan)
    if cell.horizons:
        paths = {f"cause{j}": [f"y{j}_{t}" for t in nodes] for j in range(cell.causes)}
        keywords["outcome"] = paths if cell.causes > 1 else paths["cause0"]
    else:
        y = (rng.random(n) < expit(0.4 * signal + 0.3 * before - 0.3 * w[:, 0])).astype(float)
        columns["y"] = np.where(alive, y, np.nan)
        keywords["outcome"] = "y"
    if cell.clusters:
        columns["id"] = np.arange(n) % cell.clusters
        keywords["id"] = "id"
    return pd.DataFrame(columns), keywords


def _policy(shift: float, levels: int) -> Any:
    """A stochastic policy that prefers higher levels where the first baseline column is high."""
    from cleverly.interventions import Stochastic

    def density(history: pd.DataFrame) -> np.ndarray:
        odds = np.outer(shift + 0.3 * history["w0"].to_numpy(), np.linspace(0.0, 1.0, levels))
        weights = np.exp(odds)
        return np.asarray(weights / weights.sum(axis=1, keepdims=True))

    return Stochastic(density, name=f"shift {shift:g}", density_kind="known")


def _rule(cut: float) -> Any:
    """A rule that treats where the first baseline column is above ``cut``."""

    def assign(history: pd.DataFrame) -> np.ndarray:
        return np.asarray(history["w0"].to_numpy() > cut, dtype=float)

    return assign


def _regimens(cell: Cell) -> Any:
    if cell.policy:
        held = cell.policy_nodes or cell.nodes
        return {
            f"policy{k}": [_policy(0.5 * k, cell.levels)] * held + [1.0] * (cell.nodes - held)
            for k in range(cell.regimens)
        }
    if cell.rule:
        from cleverly.longitudinal import DynamicRegimen

        return [
            DynamicRegimen(f"rule{k}", [_rule(0.2 * k)] * cell.nodes, rule_kind="known")
            for k in range(cell.regimens)
        ]
    # Never, always, then one switch after node 1, 2, ... from each of them.
    return {
        f"path{k}": [float((k + (k > 1 and t >= k // 2)) % 2) for t in range(cell.nodes)]
        for k in range(cell.regimens)
    }


def estimator(cell: Cell) -> Any:
    """The unfitted estimator of a cell.

    Parameters
    ----------
    cell : Cell
        The cell.

    Returns
    -------
    object
        The estimator.
    """
    from cleverly.learners import GLM
    from cleverly.longitudinal import ParametricGFormula, SequentialGComputation, SequentialIPW

    if cell.learner == "sklearn":
        from sklearn.linear_model import LinearRegression, LogisticRegression

        outcome: Any = LogisticRegression(max_iter=200)
        pseudo: Any = LinearRegression()
        other: Any = LogisticRegression(max_iter=200)
    else:
        outcome, pseudo, other = (GLM(interactions=cell.interactions) for _ in range(3))
    settings: dict[str, Any] = {
        "horizons": cell.horizons or None,
        "treatment_learner": other,
        "censoring_learner": GLM() if cell.learner == "glm" else other,
        "random_state": 0,
        "n_jobs": cell.jobs,
        "n_bootstrap": cell.bootstrap,
        "simultaneous": cell.n_multiplier > 0,
        "n_multiplier": cell.n_multiplier or 10_000,
    }
    regimens = _regimens(cell)
    if cell.estimator == "ipw":
        return SequentialIPW(regimens, **settings)
    if cell.estimator == "gcomp":
        return SequentialGComputation(
            regimens, outcome_learner=outcome, pseudo_learner=pseudo, **settings
        )
    declared = {
        f"{name}{t}": kind
        for t in range(2, cell.nodes + 1)
        for name, kind in (("x", "normal"), ("b", "binary"))
    }
    declared.update({f"k{t}": "categorical" for t in range(2, 2 + len(cell.categories))})
    law = {"hazard_learner" if cell.horizons else "outcome_learner": outcome}
    return ParametricGFormula(
        regimens,
        # The Gaussian covariates take a GLM only.
        covariate_learner=GLM(interactions=cell.interactions),
        covariate_types=declared,
        n_draws=cell.draws,
        n_derivative_draws=cell.derivative_draws or None,
        **law,
        **settings,
    )
