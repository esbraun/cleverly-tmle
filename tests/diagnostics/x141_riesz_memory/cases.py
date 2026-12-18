"""The calibration cells of the direct Riesz phase (X141 part 2, step 2b).

Each cell is one fit in a fresh process (:mod:`.run`). The grid follows the plan's step 2b:
the default dictionary on a point arm at four sizes, a four-covariate history at 2,402
columns, a declared ``UserBasis`` of 1,729 and 3,376 columns, each under both tunings and with
two and three members (the treatment's levels); and ``RieszLTMLE`` with two and three nodes.
The three-node fits' last node has empty cells (a binary time-varying covariate by
treatment), so its Gram is singular and ``min_distance.Boundedness`` reaches its linear
program there; a rank-deficient declared basis reaches it too, but one such fit takes 20
minutes at 2,000 rows. A cell's name reads ``<family>-<size>-<tuning>-m<members>``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

#: The pilot cells: small, quick, one of every route, run before the brief's grid.
PILOT = (
    "arm-2000-theorem-m2",
    "arm-2000-appendix-m3",
    "ltmle-2-n2000",
    "ltmle-3-n2000",
)


@dataclass(frozen=True)
class Cell:
    """One calibration fit.

    Parameters
    ----------
    name : str
        The cell's name.
    family : str
        ``arm`` (the default dictionary), ``user`` (a declared basis), ``policy`` (two shift
        policies on a dose, the default dictionary) or ``ltmle``.
    n : int
        Rows.
    d : int
        Continuous covariates.
    tuning : str
        ``theorem`` or ``appendix``.
    members : int
        Members of the stage: the treatment's levels (2, 3, 6 or 10), or the policies. The
        point route fits every level's representer whatever the estimand reads.
    columns : int
        A declared basis's columns; 0 for the default dictionary.
    nodes : int
        Treatment nodes of a longitudinal cell; 0 for a point cell.
    folds : int
        Outer folds. The wide cells use two: the stage fits one fold at a time, so the peak
        does not depend on the fold count, while the time is proportional to it.
    options : dict
        Further ``DirectRiesz`` settings.
    cache : bool
        Whether the appendix tuning may keep its block cache; ``False`` drops it, as a budget
        under four times the cache, or a cache over 2 GiB, does.
    """

    name: str
    family: str
    n: int
    d: int = 3
    tuning: str = "theorem"
    members: int = 2
    columns: int = 0
    nodes: int = 0
    folds: int = 10
    options: dict[str, Any] = field(default_factory=dict)
    cache: bool = True

    @property
    def traced(self) -> bool:
        """Whether :mod:`.run` traces the fit: the longitudinal cells, whose later stages
        reuse freed pages, and the point cells up to 8,000 rows, whose peaks are a few MiB."""
        return self.family == "ltmle" or self.n <= 8_000


def _grid() -> dict[str, Cell]:
    cells: list[Cell] = []
    for tuning in ("theorem", "appendix"):
        for m in (2, 3):
            for n in (2_000, 8_000, 30_000, 100_000):
                cells.append(Cell(f"arm-{n}-{tuning}-m{m}", "arm", n, 3, tuning, m))
            # n_train = 16,807 under two outer folds: p = 2,402 on four continuous covariates.
            cells.append(Cell(f"arm4-33614-{tuning}-m{m}", "arm", 33_614, 4, tuning, m, folds=2))
            for p in (1_729, 3_376):
                cells.append(
                    Cell(f"user-{p}-{tuning}-m{m}", "user", 20_000, 3, tuning, m, p, folds=2)
                )
    for nodes in (2, 3):
        for n in (2_000, 8_000, 30_000):
            cells.append(Cell(f"ltmle-{nodes}-n{n}", "ltmle", n, 3, "theorem", 2, nodes=nodes))
    cells.extend(MEMBER_CELLS.values())
    cells.extend(REVIEW4_CELLS.values())
    return {cell.name: cell for cell in cells}


#: The member cells (implementation review 3, B1): a 1,500-column declared basis on a
#: treatment of 6 and 10 levels, whose accumulators and triangles grow with the members, and
#: two shift policies on a dose, which share one accumulator and one set of triangles.
MEMBER_CELLS: dict[str, Cell] = {
    cell.name: cell
    for cell in (
        Cell("user-1500-theorem-m6", "user", 20_000, 3, "theorem", 6, 1_500, folds=2),
        Cell("user-1500-theorem-m10", "user", 20_000, 3, "theorem", 10, 1_500, folds=2),
        Cell("user-1500-appendix-m6", "user", 20_000, 3, "appendix", 6, 1_500, folds=2),
        Cell("policy-33614-theorem-m2", "policy", 33_614, 3, "theorem", 2, folds=2),
    )
}


#: The cells of implementation review 4 (B1, M1): the appendix tuning without its block cache,
#: whose live problems the cache's term had stood in for; more inner folds, whose problems and
#: triangles grow with them; and a declared basis wider than its training rows, whose singular
#: Gram reaches the boundedness test's linear program at width.
REVIEW4_CELLS: dict[str, Cell] = {
    cell.name: cell
    for cell in (
        Cell(
            "user-1729-appendix-m2-nocache",
            "user",
            20_000,
            3,
            "appendix",
            2,
            1_729,
            folds=2,
            cache=False,
        ),
        Cell(
            "user-3376-appendix-m2-nocache",
            "user",
            20_000,
            3,
            "appendix",
            2,
            3_376,
            folds=2,
            cache=False,
        ),
        Cell(
            "user-1729-appendix-m2-k10",
            "user",
            20_000,
            3,
            "appendix",
            2,
            1_729,
            folds=2,
            options={"inner_folds": 10},
        ),
        Cell(
            "user-1729-appendix-m2-k20",
            "user",
            20_000,
            3,
            "appendix",
            2,
            1_729,
            folds=2,
            options={"inner_folds": 20},
        ),
        Cell(
            "user-1729-theorem-m2-k20",
            "user",
            20_000,
            3,
            "theorem",
            2,
            1_729,
            folds=2,
            options={"inner_folds": 20},
        ),
        Cell("user-3376-n6000-theorem-m2", "user", 6_000, 3, "theorem", 2, 3_376, folds=2),
    )
}

CELLS = _grid()


def _features(columns: int, d: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    return rng.normal(size=(d, columns)), rng.uniform(0, 2 * np.pi, columns)


def user_basis(cell: Cell) -> Any:
    """Random cosine features of the covariates."""
    from cleverly.bases import UserBasis

    weights, shifts = _features(cell.columns, cell.d, 11)
    names = tuple(f"x{j}" for j in range(cell.d))

    def features(values: Any) -> np.ndarray:
        x = np.column_stack([np.asarray(values[name], dtype=float) for name in names])
        return np.cos(x @ weights + shifts)

    terms = tuple(f"f{j}" for j in range(cell.columns))
    return UserBasis(features, terms=terms, columns=names, basis_kind="known")


def point_effect(cell: Cell) -> Any:
    """The point study and its estimand."""
    import cleverly

    rng = np.random.default_rng(0)
    x = rng.normal(size=(cell.n, cell.d))
    names = [f"x{j}" for j in range(cell.d)]
    if cell.family == "policy":
        a = 2 + 0.4 * np.tanh(x[:, 0]) + rng.uniform(-1.4, 1.4, size=cell.n)
    elif cell.members == 2:
        a = rng.binomial(1, expit(0.4 * x[:, 0]))
    elif cell.members > 3:
        scores = 0.2 * np.outer(x[:, 0], np.arange(cell.members))
        p = np.exp(scores - scores.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        a = (rng.uniform(size=cell.n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    else:
        a = (rng.uniform(size=cell.n) < expit(0.4 * x[:, 0])).astype(int) + rng.binomial(
            1, 0.4, cell.n
        )
    y = rng.binomial(1, expit(0.5 * a + 0.3 * x[:, 1]))
    frame = pd.DataFrame(x, columns=names).assign(a=a, y=y)
    if cell.family == "policy":
        from cleverly.interventions import Shift, Support

        design = cleverly.PointTreatment(
            outcome="y",
            treatment="a",
            adjustment=names,
            treatment_kind="continuous",
            treatment_support=Support(-1.0, 7.0),
        )
        study = cleverly.CausalStudy(frame, design=design)
        return study.identify(
            cleverly.ModifiedTreatmentPolicy([Shift(0.5, cap=None), Shift(1.0, cap=None)])
        )
    study = cleverly.CausalStudy(
        frame, design=cleverly.PointTreatment(outcome="y", treatment="a", adjustment=names)
    )
    return study.identify(cleverly.CounterfactualMean(1))


def longitudinal_effect(cell: Cell) -> Any:
    """Three continuous baseline covariates and one binary time-varying covariate a node."""
    import cleverly

    rng = np.random.default_rng(0)
    n = cell.n
    frame = pd.DataFrame(rng.normal(size=(n, cell.d)), columns=[f"W{j}" for j in range(cell.d)])
    state = 0.3 * frame["W0"].to_numpy()
    treatments, varying = [], []
    for t in range(1, cell.nodes + 1):
        if t > 1:
            frame[f"L{t}"] = rng.binomial(1, expit(state))
            varying.append([f"L{t}"])
            state = state + 0.4 * frame[f"L{t}"].to_numpy()
        else:
            varying.append([])
        frame[f"A{t}"] = rng.binomial(1, expit(0.5 * state))
        treatments.append(f"A{t}")
        state = state + 0.5 * frame[f"A{t}"].to_numpy()
    frame["Y"] = rng.binomial(1, expit(state - 0.5))
    study = cleverly.CausalStudy(
        frame,
        design=cleverly.LongitudinalTreatment(
            outcome="Y",
            treatment=treatments,
            baseline=list(frame.columns[: cell.d]),
            time_varying=varying,
        ),
    )
    return study.identify(cleverly.RegimeContrast({"always": 1, "never": 0}, reference="never"))


def method(cell: Cell) -> Any:
    """The ``riesz_tmle`` method of the cell."""
    from cleverly import RieszTMLEMethod
    from cleverly.riesz import DirectRiesz

    dictionary = user_basis(cell) if cell.family == "user" else None
    representer = DirectRiesz(dictionary=dictionary, tuning=cell.tuning, **cell.options)
    learners: dict[str, Any] = {"outcome_learner": LogisticRegression(max_iter=1000)}
    if cell.family == "ltmle":
        learners = {"outcome_learner": LinearRegression(), "pseudo_learner": LinearRegression()}
    return RieszTMLEMethod(representer=representer).with_overrides(
        random_state=0, n_folds=cell.folds, **learners
    )


def effect(cell: Cell) -> Any:
    """The identified effect of the cell."""
    return longitudinal_effect(cell) if cell.family == "ltmle" else point_effect(cell)
