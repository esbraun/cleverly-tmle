"""The groups that set the outcome floor: a rare mean inside a common arm keeps its own floor.

Each law gives one group a mean far below the rest of its arm.  The mean and the true propensity
both follow a covariate inside the group, and the fit uses a true outcome model and a wrong,
constant propensity.  One targeting coefficient then cannot repair a clip of the start.  The fit
at ``submodel_alpha="auto"`` must agree with a fit whose floor is ``1e-9``.  The control removes
the group from the rule, still at ``"auto"``, and must miss.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, RegressorMixin

from cleverly.estimators import TMLE, _outcome_floor
from cleverly.interventions import Rule, Static, Stochastic
from cleverly.longitudinal import LTMLE, DynamicRegimen, hazard, sequential
from cleverly.longitudinal import msm as longitudinal_msm
from cleverly.msm import MSM
from cleverly.utils.bounds import OUTCOME_FLOOR_CAP
from tests.unit.test_outcome_floor_fits import Known, KnownClass, half

pytestmark = pytest.mark.filterwarnings("ignore")

UPPER, LOW, HIGH = 1e4, 0.02, 40.0


def assert_group_kept(
    run: Callable[[float | str], Any], name: str, without: Callable[[], None]
) -> None:
    rule, tiny = run("auto")[name], run(1.0 - 1e-9)[name]
    without()
    pooled = run("auto")[name]
    error = tiny.plugin_std_error
    assert abs(rule.psi - tiny.psi) < 0.1 * error
    assert abs(pooled.psi - tiny.psi) > error


def tilt(w: Any) -> np.ndarray:
    """The covariate's effect on a low mean, with mean one."""
    w = np.asarray(w, dtype=float)
    return np.asarray(np.exp(1.5 * w - 1.125))


def point_law(table: Mapping[tuple[int, int], float]) -> tuple[pd.DataFrame, Any]:
    rng = np.random.default_rng(11)
    n = 6000
    s = rng.binomial(1, 0.1, n)
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(np.where(s == 1, -0.8, 0.4) + w))
    means = np.array([[table[arm, level] for level in (0, 1)] for arm in (0, 1)])

    def mean(x: np.ndarray) -> np.ndarray:
        level = means[x[:, 0].astype(int), x[:, 1].astype(int)]
        return np.asarray(np.where(level == LOW, level * tilt(x[:, 2]), level))

    y = rng.gamma(4.0, mean(np.column_stack([a, s, w])) / 4.0)
    return pd.DataFrame({"y": y, "a": a, "s": s, "w": w}), Known(mean, UPPER)


def cells(arm: Any, frame: Any) -> np.ndarray:
    s = np.asarray(frame["s"], dtype=float)
    a = np.broadcast_to(np.asarray(arm, dtype=float), s.shape)
    return np.column_stack([(1 - a) * (1 - s), (1 - a) * s, a * (1 - s), a * s])


POINT: dict[str, tuple[dict[tuple[int, int], float], dict[str, Any], str]] = {
    "rule": (
        {(0, 0): LOW, (1, 1): LOW, (1, 0): HIGH, (0, 1): HIGH},
        {
            "interventions": (
                Static(0.0, name="never"),
                Rule(lambda frame: np.asarray(frame["s"]), name="rule", rule_kind="known"),
            )
        },
        "ey_regime[rule]",
    ),
    "policy": (
        {(0, 0): LOW, (1, 1): LOW, (1, 0): HIGH, (0, 1): HIGH},
        {
            "interventions": (
                Static(0.0, name="never"),
                Stochastic(
                    lambda frame: np.where(
                        np.asarray(frame["s"])[:, None] == np.array([0, 1]), 1 - 1e-5, 1e-5
                    ),
                    name="policy",
                    density_kind="known",
                ),
            )
        },
        "ey_regime[policy]",
    ),
    "modifier level": (
        {(0, 0): HIGH, (1, 0): HIGH, (0, 1): LOW, (1, 1): LOW},
        {
            "msm": MSM(
                design=cells,
                terms=("c00", "c01", "c10", "c11"),
                design_kind="known",
            )
        },
        "msm[c01]",
    ),
}


def arms_only(data: Any, nuisance: Any, group: Any) -> list[np.ndarray]:
    treatment = np.asarray(data.treatment, dtype=float)
    return [treatment == level for level in nuisance.arms]


@pytest.mark.parametrize("case", POINT)
def test_a_point_fit(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    table, settings, name = POINT[case]
    frame, learner = point_law(table)

    def run(alpha: float | str) -> Any:
        return (
            TMLE(
                outcome_learner=learner,
                treatment_learner=half(),
                q_bounds=(0.0, UPPER),
                cross_fit=False,
                alpha=alpha,
                random_state=0,
                **settings,
            )
            .fit(frame, outcome="y", treatment="a", covariates=["s", "w"])
            .single()
        )

    assert_group_kept(run, name, lambda: monkeypatch.setattr(_outcome_floor, "_groups", arms_only))


@pytest.mark.parametrize("left_out", [0, 1])
def test_the_level_that_the_indicators_leave_out_is_a_group(left_out: int) -> None:
    """A factor is coded by indicators of all levels but one, and any level can be that one."""
    level = np.random.default_rng(5).integers(0, 3, 400)
    kept = [k for k in range(3) if k != left_out]
    design = np.column_stack([np.ones(400), *(level == k for k in kept)]).astype(float)
    found = {mask.tobytes() for mask in _outcome_floor.design_levels(design)}
    assert {(level == k).tobytes() for k in range(3)} <= found


def crossed(k: int, m: int) -> tuple[np.ndarray, np.ndarray]:
    """Every pair of a level of one factor and a level of another, four rows each."""
    first, second = np.divmod(np.repeat(np.arange(k * m), 4), m)
    return first, second


def indicators(level: np.ndarray, left_out: int) -> np.ndarray:
    kept = [k for k in range(level.max() + 1) if k != left_out]
    return np.column_stack([level == k for k in kept]).astype(float)


@pytest.mark.parametrize("left_out", [0, 3])
@pytest.mark.parametrize("model", ["one factor", "additive", "every product"])
def test_many_cells_are_groups_where_the_model_fits_each(model: str, left_out: int) -> None:
    """Past 20 cells, a cell is a group only where the columns fit its mean by itself."""
    first, second = crossed(*{"one factor": (24, 1), "additive": (12, 3)}.get(model, (6, 4)))
    columns = [np.ones((first.size, 1)), indicators(first, left_out)]
    if model != "one factor":
        columns.append(indicators(second, 0))
    if model == "every product":
        columns.append(np.column_stack([a * b for a in columns[1].T for b in columns[2].T]))
    design = np.column_stack(columns)
    found = {mask.tobytes() for mask in _outcome_floor.design_levels(design)}
    cells = {((first == a) & (second == b)).tobytes() for a in set(first) for b in set(second)}
    assert cells.isdisjoint(found) if model == "additive" else cells <= found


@pytest.mark.parametrize("count", [3, 21])
def test_the_left_out_level_does_not_move_a_fit(count: int) -> None:
    """The mean of a low level is the intercept or a sum, and must not be the worse for it."""
    rng = np.random.default_rng(6)
    n = 700 * count
    s, w = rng.integers(0, count, n).astype(float), rng.normal(size=n)
    a = rng.binomial(1, expit(0.9 * w)).astype(float)

    def mean(x: np.ndarray) -> np.ndarray:
        return np.asarray(np.where(x[:, 1] == 0, 1.0 / 2000, 1.0) * np.exp(0.5 * x[:, 2]))

    y = mean(np.column_stack([a, s, w])) * rng.gamma(4.0, 0.25, n)
    frame = pd.DataFrame({"y": y, "a": a, "s": s, "w": w})
    low, error = [], 0.0
    rest = tuple(float(k) for k in range(2, count))
    for levels in ((0.0, 1.0, *rest), (1.0, 0.0, *rest)):

        def design(arm: Any, rows: Any, order: Any = levels) -> np.ndarray:
            code = np.asarray(rows["s"], dtype=float)
            x = np.column_stack([np.ones(len(code)), *(code == k for k in order[1:])])
            return np.column_stack([x, float(arm) * x])

        result = (
            TMLE(
                outcome_learner=Known(mean, 5000.0),
                treatment_learner=half(),
                q_bounds=(0.0, 5000.0),
                cross_fit=False,
                random_state=0,
                msm=MSM(
                    design=design,
                    terms=tuple(f"b{k}" for k in range(2 * count)),
                    design_kind="known",
                ),
            )
            .fit(frame, outcome="y", treatment="a", covariates=["s", "w"])
            .single()
        )
        psi = [e.psi for e in result.estimates.values()]
        low.append(psi[0] if levels[0] == 0 else psi[0] + psi[1])
        # The intercept is the mean of the low level only where that level is left out.
        error = error or result["msm[b0]"].plugin_std_error
    assert abs(low[0] - low[1]) < 1e-3 * error


def panel_law(low: Callable[..., np.ndarray]) -> pd.DataFrame:
    rng = np.random.default_rng(12)
    n = 6000
    s = rng.binomial(1, 0.1, n)
    w = rng.normal(size=n)
    a1, a2 = rng.binomial(1, expit(-0.6 + 1.2 * s + 0.7 * w), (2, n))

    y = rng.gamma(4.0, np.where(low(s, a1, a2), LOW * tilt(w), HIGH) / 4.0)
    return pd.DataFrame({"y": y, "s": s, "w": w, "a1": a1, "a2": a2})


class CellForms(RegressorMixin, BaseEstimator):  # type: ignore[misc]
    """The true forms, fitted: one mean per cell of the discrete columns, times ``tilt`` if low."""

    @staticmethod
    def split(x: Any) -> tuple[np.ndarray, np.ndarray]:
        x = np.asarray(x, dtype=float)
        discrete = np.array([np.unique(column).size <= 2 for column in x.T])
        (w,) = x.T[~discrete]
        return x[:, discrete] @ 4.0 ** np.arange(discrete.sum()), tilt(w)

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> CellForms:
        cell, shape = self.split(x)
        self.cells_ = {}
        for value in np.unique(cell):
            at = cell == value
            low = np.mean(y[at]) < 1.0 / UPPER
            self.cells_[value] = (np.mean(y[at]) / (np.mean(shape[at]) if low else 1.0), low)
        return self

    def predict(self, x: Any) -> np.ndarray:
        cell, shape = self.split(x)
        size, low = np.array([self.cells_.get(value, (0.0, 0.0)) for value in cell]).T
        return np.asarray(size * np.where(low == 1.0, shape, 1.0))


def label_cells(label: Any, horizon: Any, frame: Any) -> np.ndarray:
    s = np.asarray(frame["s"], dtype=float)
    a = float(label == "always")
    return np.column_stack([(1 - a) * (1 - s), (1 - a) * s, a * (1 - s), a * s])


ALMOST_NEVER = Stochastic(
    lambda history: np.tile([1 - 1e-5, 1e-5], (len(history), 1)),
    "almost never",
    density_kind="known",
)

#: The law's low cells and the fit.
PANEL: dict[str, tuple[Any, dict[str, Any], str]] = {
    "rare draw of the common arm": (
        lambda s, a1, a2: a1 + a2 == 0,
        {
            "regimens": {
                "always": 1,
                "policy": DynamicRegimen("policy", (ALMOST_NEVER, ALMOST_NEVER)),
            }
        },
        "ey_regimen[policy]",
    ),
    "modifier level": (
        lambda s, a1, a2: s == 1,
        {
            "regimens": {"always": 1, "never": 0},
            "msm": MSM(design=label_cells, terms=("c00", "c01", "c10", "c11"), design_kind="known"),
        },
        "msm_regimen[c01]",
    ),
}


@pytest.mark.parametrize("case", PANEL)
def test_an_iterated_mean_fit(case: str, monkeypatch: pytest.MonkeyPatch) -> None:
    low, settings, name = PANEL[case]
    frame = panel_law(low)

    def run(alpha: float | str) -> Any:
        return LTMLE(
            **settings,
            outcome_learner=CellForms(),
            pseudo_learner=CellForms(),
            treatment_learner=half(),
            q_bounds=(0.0, UPPER),
            n_folds=1,
            alpha=alpha,
        ).fit(
            frame, outcome="y", treatment=["a1", "a2"], baseline=["s", "w"], time_varying=[[], []]
        )

    def without() -> None:
        original = sequential.node_floor

        def pooled(
            alpha: Any, node: Any, weights: Any, drawn: Any, *, levels: Any = (), **rest: Any
        ) -> Any:
            return original(alpha, node, weights, None, **rest)

        monkeypatch.setattr(sequential, "node_floor", pooled)
        monkeypatch.setattr(longitudinal_msm, "node_floor", pooled)

    assert_group_kept(run, name, without)


def hazard_frame(rare: Any, n: int = 20000) -> pd.DataFrame:
    rng = np.random.default_rng(13)
    s, a = rng.binomial(1, 0.5, (2, n))
    first, second = (
        rng.uniform(size=n) < np.where(rare(visit, s, a), 3e-3, 0.3) for visit in (1, 2)
    )
    return pd.DataFrame(
        {"s": s, "w": rng.normal(size=n), "a": a, "y1": first * 1, "y2": (first | second) * 1}
    )


#: The rare person-visits of the law, the regimens, and the group those visits make.
HAZARD: dict[str, tuple[Any, dict[str, Any]]] = {
    "early horizon": (
        lambda visit, s, a: (visit == 1) & (a == 0),
        {"regimens": {"treated": 1, "control": 0}},
    ),
    "followers of a rule": (
        lambda visit, s, a: a == s,
        {
            "regimens": {
                "treated": 1,
                "rule": DynamicRegimen("rule", (lambda h: np.asarray(h["s"]),), rule_kind="known"),
            }
        },
    ),
    "level a policy draws": (
        lambda visit, s, a: a == 0,
        {
            "regimens": {
                "treated": 1,
                "policy": DynamicRegimen(
                    "policy",
                    (
                        Stochastic(
                            lambda h: np.tile([0.5, 0.5], (len(h), 1)), "p", density_kind="known"
                        ),
                    ),
                ),
            }
        },
    ),
    "modifier level": (
        lambda visit, s, a: (s == 1) & (a == 0),
        {
            "regimens": {"always": 1, "never": 0},
            "msm": MSM(design=label_cells, terms=("c00", "c01", "c10", "c11"), design_kind="known"),
            "targeting": "one_step",
        },
    ),
}


@pytest.fixture
def short_walk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stop a one-step walk after 20 steps: these tests read its clip and not its estimate."""
    walk = hazard.walk_curve

    def short(*args: Any, **kwargs: Any) -> Any:
        return walk(*args, **{**kwargs, "max_steps": 20})

    monkeypatch.setattr(hazard, "walk_curve", short)


@pytest.mark.usefixtures("short_walk")
@pytest.mark.parametrize("case", HAZARD)
def test_the_floor_of_a_hazard_walk_is_the_rate_of_its_rarest_group(case: str) -> None:
    """A hazard walk clips every step, so its resolved pair is read, not its estimate.

    The initial hazard is one half everywhere, so the event term of the rule binds and the
    floor of a group is ``sqrt(E) / (N log E)``, for ``E`` events in ``N`` person-visits.
    """
    rare, settings = HAZARD[case]
    frame = hazard_frame(rare)
    result = LTMLE(
        **settings,
        horizons=[2] if case == "modifier level" else [1, 2],
        survival_model="hazard",
        outcome_learner=half(),
        treatment_learner=half(),
        n_folds=1,
        max_iter=2,
    ).fit(frame, outcome=["y1", "y2"], treatment="a", baseline=["s", "w"])
    s, a = frame["s"].to_numpy(), frame["a"].to_numpy()
    first = frame["y1"].to_numpy()
    group = rare(1, s, a)
    visits, events = np.sum(group), np.sum(first[group])
    if case != "early horizon":
        visits += np.sum(group & (first == 0))
        events = np.sum(frame["y2"].to_numpy()[group])
    expected = np.sqrt(events) / (visits * np.log(events))
    floors = [
        row.outcome_floor.lower
        for row in result.diagnostics.score_equations().rows
        if row.outcome_floor is not None
    ]
    assert expected < 0.9 * OUTCOME_FLOOR_CAP
    assert min(floors) == pytest.approx(expected, rel=1e-9)


@pytest.mark.usefixtures("short_walk")
@pytest.mark.parametrize("targeting", ["iterative", "one_step"])
def test_the_hazard_walk_clips_at_the_floor_it_records(
    targeting: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A hazard under every floor starts and stays at the recorded one."""
    starts: list[np.ndarray] = []
    original = hazard.HazardState.from_hazards.__func__  # type: ignore[attr-defined]

    def spy(cls: Any, *args: Any, **kwargs: Any) -> Any:
        state = original(cls, *args, **kwargs)
        starts.append(state.hazards)
        return state

    monkeypatch.setattr(hazard.HazardState, "from_hazards", classmethod(spy))
    rare, settings = HAZARD["early horizon"]
    result = LTMLE(
        **settings,
        horizons=[2],
        survival_model="hazard",
        targeting=targeting,
        outcome_learner=KnownClass(lambda x: np.full(len(x), 1e-9)),
        treatment_learner=half(),
        n_folds=1,
        max_iter=1,
    ).fit(hazard_frame(rare), outcome=["y1", "y2"], treatment="a", baseline=["s", "w"])
    (floor,) = {
        row.outcome_floor.lower
        for row in result.diagnostics.score_equations().rows
        if row.outcome_floor is not None
    }
    assert floor < 0.9 * OUTCOME_FLOOR_CAP
    assert min(float(start.min()) for start in starts) == pytest.approx(floor, rel=1e-9)


def test_a_shared_interval_reports_the_share_it_moves_itself(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One solve over the cells of a working model counts against the common pair."""
    seen: list[tuple[Any, Any, Any]] = []
    original = longitudinal_msm.combined_floor

    def spy(floors: Any, sizes: Any, scored: Any = None) -> Any:
        out = original(floors, sizes, scored)
        seen.append((out, floors, scored))
        return out

    monkeypatch.setattr(longitudinal_msm, "combined_floor", spy)
    rng = np.random.default_rng(2)
    n = 40_000
    s, w, a = rng.binomial(1, 0.5, n), rng.uniform(size=n), rng.binomial(1, 0.5, n)
    risk = np.where(a == 1, 0.3, 0.0008)
    frame = pd.DataFrame({"s": s, "w": w, "a": a, "y": (rng.random(n) < risk).astype(int)})
    LTMLE(
        {"always": 1, "never": 0},
        msm=MSM(design=label_cells, terms=("c00", "c01", "c10", "c11"), design_kind="known"),
        outcome_learner=KnownClass(lambda x: np.where(x[:, 1] < 0.5, 2e-4, 0.3)),
        treatment_learner=half(),
        n_folds=1,
    ).fit(frame, outcome="y", treatment=["a"], baseline=["s", "w"])
    (pair, floors, scored) = seen[0]
    q = np.concatenate(scored)
    assert pair.moved == pytest.approx(np.mean((q < pair.lower) | (q > pair.upper)))
    assert pair.moved < np.mean([floor.moved for floor in floors]) - 0.1
