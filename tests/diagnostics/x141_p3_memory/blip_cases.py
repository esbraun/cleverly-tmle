"""The calibration cells of the ``BlipProjection`` memory guard (X141 part 3).

Each cell is one fit in a fresh process (:mod:`.blip_run`). The centre is three nodes, all
declared, a binary treatment, a baseline of ten columns, four blip features per node (the
intercept and three baseline columns), an end-of-study outcome (one slot, one contrast), ten
folds, censoring after each treatment and one worker, fitted with GLM learners (logistic for a
binary target, linear otherwise). A cell changes one setting from the centre, and reads
``<setting>-n<units>``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit


@dataclass(frozen=True)
class Cell:
    """One calibration fit.

    Parameters
    ----------
    name : str
        The cell's name.
    n : int
        Units.
    nodes : int
        Treatment nodes, all declared.
    width : int
        Baseline columns.
    features : int
        Blip features per node, the intercept included.
    levels : int
        Treatment levels at every node.
    folds : int
        Outer folds.
    censored : bool
        Whether a unit can be censored after each treatment.
    outcome : str
        ``"end"`` (end of study), ``"survival"`` (every horizon from each node on), ``"competing"`` (two
        causes) or ``"eliminate"`` (two causes, the second eliminated, no censoring column).
    jobs : int
        ``n_jobs``.
    declared : tuple of int
        The declared nodes; empty declares every node.
    learner : str
        ``"glm"``, or ``"sklearn"`` for scikit-learn's logistic and linear learners.
    """

    name: str
    n: int
    nodes: int = 3
    width: int = 10
    features: int = 4
    levels: int = 2
    folds: int = 10
    censored: bool = True
    outcome: str = "end"
    jobs: int = 1
    declared: tuple[int, ...] = ()
    learner: str = "glm"


CENTRE = Cell(name="centre", n=20_000)
SIZES = (5_000, 20_000, 100_000)

#: The fitted grid: each size by the features by censoring.
GRID = {
    f"k{k}{'c' if c else 'u'}": {"features": k, "censored": c}
    for k in (2, 4, 8)
    for c in (False, True)
}

#: One setting at a time from the centre, at each size.
SETTINGS: dict[str, dict[str, Any]] = {
    "T2": {"nodes": 2},
    "T4": {"nodes": 4},
    "w100": {"width": 100},
    "K2": {"folds": 2},
    "K5": {"folds": 5},
    "l3": {"levels": 3},
    "surv": {"outcome": "survival"},
    "comp": {"outcome": "competing"},
    "elim": {"outcome": "eliminate", "censored": False},
    "J2": {"jobs": 2},
    "J4": {"jobs": 4},
}

CELLS: dict[str, Cell] = {}
for _setting, _changes in {**GRID, **SETTINGS}.items():
    for _n in SIZES:
        _name = f"{_setting}-n{_n}"
        CELLS[_name] = replace(CENTRE, name=_name, n=_n, **_changes)
for _name, _cell in [
    ("T5-n20000", replace(CENTRE, n=20_000, nodes=5)),
    ("k8w100-n100000", replace(CENTRE, n=100_000, features=8, width=100)),
    ("k8-n300000", replace(CENTRE, n=300_000, features=8)),
    # Implementation review 2 (F3): a late node declared alone, or with one before it, on a
    # longer panel, which moves the earlier-node count apart from the declared nodes.
    *(
        (f"{name}-n{n}", replace(CENTRE, n=n, nodes=8, declared=declared))
        for name, declared in (("late8", (8,)), ("late78", (7, 8)), ("T8", ()))
        for n in SIZES
    ),
]:
    CELLS[_name] = replace(_cell, name=_name)

#: The cells no fit reads, declared before the refit of X137: four between the fitted sizes and
#: one above them. ``blip_fit.py`` prints their readings beside the fitted ones.
HELD: dict[str, Cell] = {}
for _name, _changes, _n in (
    ("k6c", {"features": 6}, 50_000),
    ("w50", {"width": 50}, 50_000),
    ("T4K5", {"nodes": 4, "folds": 5, "features": 3}, 60_000),
    ("survl3", {"outcome": "survival", "levels": 3}, 10_000),
    ("k4c", {}, 400_000),
):
    HELD[f"{_name}-n{_n}"] = replace(CENTRE, name=f"{_name}-n{_n}", n=_n, **_changes)
#: The widest design of the grid with scikit-learn's learners, which the constants must cover.
HELD["k8w100sk-n100000"] = replace(
    CENTRE, name="k8w100sk-n100000", n=100_000, features=8, width=100, learner="sklearn"
)
CELLS.update(HELD)

#: The pilot: the centre at 20k.
PILOT = ("k4c-n20000",)


def frame(cell: Cell, seed: int = 0) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The cell's wide frame and the keywords of its ``fit``.

    A censored unit's later columns are missing, and so are an event's later covariates,
    treatments and censoring; an event column stays 1 after its event.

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
    n, nodes = cell.n, cell.nodes
    x = rng.normal(size=(n, cell.width))
    columns: dict[str, Any] = {f"x{c}": x[:, c] for c in range(cell.width)}
    survival = cell.outcome != "end"
    causes = 2 if cell.outcome in ("competing", "eliminate") else 1
    alive = np.ones(n, dtype=bool)  # uncensored and event-free
    previous = np.zeros(n)
    events = {cause: np.zeros(n) for cause in range(causes)}
    treatments, censoring, outcomes = [], [], {cause: [] for cause in range(causes)}
    for t in range(1, nodes + 1):
        signal = 0.4 * x[:, 0] - 0.3 * x[:, 1 % cell.width] + 0.3 * previous
        if cell.levels == 2:
            value = (rng.random(n) < expit(signal)).astype(float)
        else:
            scores = np.column_stack(
                [np.zeros(n)] + [signal * (k + 1) / cell.levels for k in range(cell.levels - 1)]
            )
            p = np.exp(scores - scores.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            value = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1).astype(float)
        columns[f"a{t}"] = np.where(alive, value, np.nan)
        treatments.append(f"a{t}")
        if cell.censored:
            kept = rng.random(n) < expit(2.5 + 0.3 * x[:, 0])
            columns[f"c{t}"] = np.where(alive, kept.astype(float), np.nan)
            censoring.append(f"c{t}")
            dropped = alive & ~kept
        else:
            dropped = np.zeros(n, dtype=bool)
        if survival:
            at_risk = alive & ~dropped
            happened = np.zeros(n, dtype=bool)
            for cause in range(causes):
                hazard = expit(-2.5 + 0.3 * x[:, cause] + 0.3 * value)
                new = at_risk & ~happened & (rng.random(n) < hazard)
                happened |= new
                events[cause] = np.where(new, 1.0, events[cause])
                column = np.where(at_risk | (events[cause] == 1), events[cause], np.nan)
                columns[f"{'yd'[cause]}{t}"] = column
                outcomes[cause].append(f"{'yd'[cause]}{t}")
            alive &= ~happened
        alive &= ~dropped
        previous = np.where(np.isnan(value), 0.0, value)
    if not survival:
        total = sum(np.nan_to_num(columns[a]) for a in treatments)
        y = (rng.random(n) < expit(-0.5 + 0.3 * x[:, 0] + 0.2 * total)).astype(float)
        columns["y"] = np.where(alive, y, np.nan)
    keywords: dict[str, Any] = {
        "treatment": treatments,
        "baseline": [f"x{c}" for c in range(cell.width)],
        "censoring": censoring or None,
    }
    if not survival:
        keywords["outcome"] = "y"
    elif causes == 1:
        keywords["outcome"] = outcomes[0]
    else:
        keywords["outcome"] = {"Y": outcomes[0], "D": outcomes[1]}
    if cell.outcome == "eliminate":
        keywords["eliminate"] = ["D"]
    return pd.DataFrame(columns), keywords


def estimator(cell: Cell) -> Any:
    """The cell's ``BlipProjection``, with its logistic and linear learners."""
    from cleverly.longitudinal import BlipProjection

    from .structural_cases import learners

    terms = [f"x{c}" for c in range(cell.features - 1)]
    logistic, linear = learners(cell.learner)
    nodes = list(cell.declared or range(1, cell.nodes + 1))
    return BlipProjection(
        nodes,
        features=dict.fromkeys(nodes, terms) if terms else None,
        outcome_learner=logistic,
        pseudo_learner=linear,
        # The default family reads the levels of a treatment node from its labels.
        treatment_learner=logistic if cell.learner == "sklearn" else linear,
        censoring_learner=logistic,
        competing_learner=logistic,
        n_folds=cell.folds,
        n_jobs=cell.jobs,
        random_state=1,
    )
