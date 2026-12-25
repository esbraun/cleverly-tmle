"""The calibration cells of the ``StructuralNestedMean`` memory guard (X141 part 3).

Each cell is one fit in a fresh process (:mod:`.structural_run`). The centre is three nodes, a
baseline of ten columns, the intercept as each node's one blip feature, a binary treatment,
``repeats=1``, ten folds and no regimens, fitted with GLM learners (logistic for a binary
target, linear otherwise). A cell changes one setting from the centre. A cell's name reads
``<setting>-n<units>``.
"""

from __future__ import annotations

import itertools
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
        Treatment nodes.
    width : int
        Baseline columns.
    features : int
        Blip features per node, the intercept included.
    levels : int
        Treatment levels at every node.
    repeats : int
        Cross-fitting draws.
    folds : int
        Outer folds.
    regimens : int
        Declared static regimens.
    keep_learners : bool
        Whether the fit keeps its fold learners.
    dose : bool
        Whether node 1 holds a dose.
    jobs : int
        ``n_jobs``.
    cluster : int
        Rows per cluster; 0 for an unclustered fit.
    giant : bool
        Whether one cluster holds half of the rows.
    traced : bool
        Whether the run traces allocations.
    learner : str
        ``"glm"``, or ``"sklearn"`` for scikit-learn's logistic and linear learners.
    """

    name: str
    n: int
    nodes: int = 3
    width: int = 10
    features: int = 1
    levels: int = 2
    repeats: int = 1
    folds: int = 10
    regimens: int = 0
    keep_learners: bool = False
    dose: bool = False
    jobs: int = 1
    cluster: int = 0
    giant: bool = False
    traced: bool = True
    learner: str = "glm"


CENTRE = Cell(name="centre", n=20_000)

#: The settings each fitted cell changes from the centre.
SETTINGS: dict[str, dict[str, Any]] = {
    "centre": {},
    "T5": {"nodes": 5},
    "w100": {"width": 100},
    "f4": {"features": 4},
    "l3": {"levels": 3},
    "r3": {"repeats": 3},
    "k1": {"folds": 1},
    "k5": {"folds": 5},
    "g4": {"regimens": 4},
    "keep": {"keep_learners": True},
    "dose": {"dose": True},
}

SIZES = (5_000, 20_000, 100_000)

CELLS: dict[str, Cell] = {}
for _setting, _changes in SETTINGS.items():
    for _n in SIZES:
        _name = f"{_setting}-n{_n}"
        CELLS[_name] = replace(CENTRE, name=_name, n=_n, **_changes)
for _name, _cell in [
    ("centre-n300000", replace(CENTRE, n=300_000)),
    ("T8-n20000", replace(CENTRE, n=20_000, nodes=8)),
    ("g8-n20000", replace(CENTRE, n=20_000, regimens=8)),
    # Implementation review 2: many blip coefficients over a narrow history (F1), and every
    # static regimen of six nodes (F2), each beside the centre's other settings.
    *(
        (f"{name}-n{n}", replace(CENTRE, n=n, **changes))
        for name, changes in (
            ("f30w40", {"features": 30, "width": 40}),
            ("T6g64", {"nodes": 6, "regimens": 64}),
        )
        for n in (5_000, 20_000, 50_000)
    ),
]:
    CELLS[_name] = replace(_cell, name=_name)

#: The clustered cells (X231): the leverage correction holds a matrix over all the blip
#: coefficients for each cluster, so the cells vary the number of clusters, the coefficients and
#: the size of the largest cluster.
for _name, _changes, _sizes in (
    ("c2", {"cluster": 2}, (20_000, 100_000, 300_000)),
    ("c50", {"cluster": 50}, (20_000, 100_000)),
    ("c2f30w40", {"cluster": 2, "features": 30, "width": 40}, (5_000, 20_000, 50_000)),
    ("giant", {"cluster": 2, "giant": True}, (20_000, 100_000)),
    ("giantf30w40", {"cluster": 2, "giant": True, "features": 30, "width": 40}, (20_000, 50_000)),
):
    for _n in _sizes:
        CELLS[f"{_name}-n{_n}"] = replace(CENTRE, name=f"{_name}-n{_n}", n=_n, **_changes)

#: Clustered cells whose draws keep what sizes their Student t references (X318), a term that
#: grows with the draws and the regimens.
for _name, _changes, _sizes in (
    ("c2r3", {"cluster": 2, "repeats": 3}, (20_000, 100_000)),
    ("c2g4", {"cluster": 2, "regimens": 4}, (20_000, 100_000)),
    ("c2f30w40r3", {"cluster": 2, "features": 30, "width": 40, "repeats": 3}, (20_000,)),
):
    for _n in _sizes:
        CELLS[f"{_name}-n{_n}"] = replace(CENTRE, name=f"{_name}-n{_n}", n=_n, **_changes)

#: The worker cells (``--tree``): ``n_jobs`` 2 and 4 fold workers beside the centre, and four
#: beside the widest history, run after X165 made the nuisance regressions honour ``n_jobs``.
TREE: dict[str, Cell] = {}
for _name, _changes, _n in (
    ("J2", {"jobs": 2}, 20_000),
    ("J4", {"jobs": 4}, 20_000),
    ("J2", {"jobs": 2}, 100_000),
    ("J4", {"jobs": 4}, 100_000),
    ("J4w100", {"jobs": 4, "width": 100}, 100_000),
    ("J4k5", {"jobs": 4, "folds": 5}, 100_000),
    ("J4", {"jobs": 4}, 300_000),
    # Review of the worker term: more processes than folds, and regimens, repeats and nodes,
    # which the parent holds and no worker does.
    ("J6k5", {"jobs": 6, "folds": 5}, 100_000),
    ("J4g8r3", {"jobs": 4, "regimens": 8, "repeats": 3}, 100_000),
    ("J4T8", {"jobs": 4, "nodes": 8}, 100_000),
    ("J4T8", {"jobs": 4, "nodes": 8}, 300_000),
):
    TREE[f"{_name}-n{_n}"] = replace(CENTRE, name=f"{_name}-n{_n}", n=_n, traced=False, **_changes)
CELLS.update(TREE)

#: The cells no fit reads, declared before the refit of X137: four between the fitted sizes and
#: one above them. ``structural_fit.py`` prints their readings beside the fitted ones.
HELD: dict[str, Cell] = {}
for _name, _changes, _n in (
    ("w50", {"width": 50}, 50_000),
    ("T4f10", {"nodes": 4, "features": 10}, 10_000),
    ("r2g6k5", {"repeats": 2, "regimens": 6, "folds": 5}, 50_000),
    ("c10l3w30", {"cluster": 10, "levels": 3, "width": 30}, 60_000),
    ("centre", {}, 400_000),
):
    HELD[f"{_name}-n{_n}"] = replace(CENTRE, name=f"{_name}-n{_n}", n=_n, **_changes)
#: The largest design of the grid with scikit-learn's learners, which the constants must cover.
HELD["w100sk-n100000"] = replace(
    CENTRE, name="w100sk-n100000", n=100_000, width=100, learner="sklearn"
)
CELLS.update(HELD)

#: The pilot: the centre at 20k.
PILOT = ("centre-n20000",)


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
    n = cell.n
    x = rng.normal(size=(n, cell.width))
    columns: dict[str, Any] = {f"x{c}": x[:, c] for c in range(cell.width)}
    previous = np.zeros(n)
    treatments = []
    for t in range(1, cell.nodes + 1):
        name = f"a{t}"
        signal = 0.4 * x[:, 0] - 0.3 * x[:, 1 % cell.width] + 0.3 * previous
        if cell.dose and t == 1:
            value = signal + rng.normal(size=n)
        elif cell.levels == 2:
            value = (rng.random(n) < expit(signal)).astype(float)
        else:
            scores = np.column_stack(
                [np.zeros(n)] + [signal * (k + 1) / cell.levels for k in range(cell.levels - 1)]
            )
            p = np.exp(scores - scores.max(axis=1, keepdims=True))
            p /= p.sum(axis=1, keepdims=True)
            value = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1).astype(float)
        columns[name] = value
        treatments.append(name)
        previous = value
    total = sum(columns[a] for a in treatments)
    y = (rng.random(n) < expit(-0.5 + 0.3 * x[:, 0] + 0.2 * total)).astype(float)
    columns["y"] = y
    keywords: dict[str, Any] = {
        "outcome": "y",
        "treatment": treatments,
        "baseline": [f"x{c}" for c in range(cell.width)],
    }
    if cell.dose:
        keywords["continuous_treatment"] = ["a1"]
    if cell.cluster:
        labels = np.arange(n) // cell.cluster
        if cell.giant:
            labels[n // 2 :] = labels[-1]
        columns["id"] = labels
        keywords["id"] = "id"
    return pd.DataFrame(columns), keywords


def blip_features(cell: Cell) -> dict[int, list[str]] | None:
    """Each node's features: the intercept and the first ``features - 1`` baseline columns."""
    if cell.features == 1:
        return None
    terms = [f"x{c}" for c in range(cell.features - 1)]
    return dict.fromkeys(range(1, cell.nodes + 1), terms)


def regimens(cell: Cell) -> dict[str, list[float]] | None:
    """``cell.regimens`` static regimens over the binary levels, or ``None``."""
    if not cell.regimens:
        return None
    paths = list(itertools.product([0.0, 1.0], repeat=cell.nodes))[: cell.regimens]
    return {"r" + "".join(str(int(v)) for v in path): list(path) for path in paths}


def learners(kind: str) -> tuple[Any, Any]:
    """A logistic and a linear learner: the library's own ``GLM``, or scikit-learn's."""
    if kind == "sklearn":
        from sklearn.linear_model import LinearRegression, LogisticRegression

        return LogisticRegression(), LinearRegression()
    from cleverly.learners import GLM

    return GLM(family="binomial"), GLM()


def estimator(cell: Cell) -> Any:
    """The cell's ``StructuralNestedMean``, with its logistic and linear learners."""
    from cleverly.longitudinal import StructuralNestedMean

    logistic, linear = learners(cell.learner)
    declared = regimens(cell)
    return StructuralNestedMean(
        declared,
        reference=None if declared is None else next(iter(declared)),
        blip_features=blip_features(cell),
        outcome_learner=logistic,
        treatment_learner=logistic,
        regression_learner=linear,
        n_folds=cell.folds,
        repeats=cell.repeats,
        keep_learners=cell.keep_learners,
        n_jobs=cell.jobs,
        random_state=1,
    )
