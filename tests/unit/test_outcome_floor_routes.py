"""The floor a route resolves once is the floor of every later call and of every other reader."""

from __future__ import annotations

import inspect
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.estimators._oat_stack import fitted_stack
from cleverly.fluctuation import InitialFit
from cleverly.learners import ParametricMechanism, ParametricOutcome
from cleverly.longitudinal import LTMLE, SurvivalCTMLE
from cleverly.riesz import AnalyticRepresenter
from cleverly.riesz import engine as riesz_engine
from cleverly.riesz.engine import RieszTMLE
from cleverly.utils.bounds import OUTCOME_FLOOR_CAP, OutcomeFloor
from tests.unit.test_outcome_floor_fits import costs, fit

pytestmark = pytest.mark.filterwarnings("ignore")

RANGE = (0.0, 1e5)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[OutcomeFloor]]:
    """Every floor a start was read through, in order."""
    seen: list[OutcomeFloor] = []
    original = InitialFit.started

    def started(self: InitialFit, floor: OutcomeFloor) -> InitialFit:
        seen.append(floor)
        moved = original(self, floor)
        if not floor.clip_start:
            np.testing.assert_array_equal(moved.observed, self.observed)
        return moved

    monkeypatch.setattr(InitialFit, "started", started)
    yield seen


def missing(frame: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    observed = rng.random(len(frame)) < 0.8
    return frame.assign(d=observed.astype(int), y=frame["y"].where(observed))


@pytest.mark.parametrize(
    ("cls", "settings", "with_missing"),
    [
        (DRTMLE, {"reduced_outcome_learner": LinearRegression(), "n_folds": 3}, False),
        (DRTMLE, {"reduced_outcome_learner": LinearRegression(), "cross_fit": False}, True),
        (
            DRTMLE,
            {
                "reduced_outcome_learner": LinearRegression(),
                "reduced_mechanism_residual_learner": LinearRegression(),
                "reduced_treatment_learner": LogisticRegression(),
                "cross_fit": False,
                "randomized": True,
            },
            True,
        ),
        (CTMLE, {"strategy": "greedy", "selection_folds": 2}, False),
        (CTMLE, {"strategy": "derivative"}, False),
    ],
    ids=["drtmle", "drtmle, missing", "drtmle, trial with missing", "greedy", "derivative"],
)
def test_a_continued_call_keeps_the_pair_and_does_not_clip(
    started: list[OutcomeFloor], cls: Any, settings: dict[str, Any], with_missing: bool
) -> None:
    frame = missing(costs(800)) if with_missing else costs(800)
    result = fit(
        frame,
        cls,
        q_bounds=RANGE,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        fit_with={"covariates": ["w", "s"], **({"delta": "d"} if with_missing else {})},
        missingness_learner=LogisticRegression(),
        **settings,
    )
    reported = result.fluctuations["mean"].outcome_floor
    later = [floor for floor in started if not floor.clip_start]
    assert later, "no call continued from a targeted fit"
    assert all(0.0 < floor.lower < OUTCOME_FLOOR_CAP for floor in started)
    # Each continued call holds the pair, the counts and the share moved of the first call of
    # its own branch, which is the last call before it that clipped a start.
    first: OutcomeFloor | None = None
    for floor in started:
        if floor.clip_start:
            first = floor
        else:
            assert first is not None and floor == first.continued()
    assert reported.continued() == started[-1].continued()
    assert reported.events > 0


def test_the_variance_stack_reads_the_pair_of_the_solver() -> None:
    result = fit(
        costs(800),
        CTMLE,
        q_bounds=RANGE,
        outcome_learner=ParametricOutcome("arm_interactions"),
        treatment_learner=ParametricMechanism(degree=1),
        strategy="oat",
        simultaneous=False,
    )
    pair = result.fluctuations["mean"].outcome_floor
    assert pair.lower < OUTCOME_FLOOR_CAP
    assert fitted_stack(result).problem.floor == pair


def test_the_riesz_check_and_solve_share_one_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    checked: list[OutcomeFloor] = []
    original = riesz_engine.check_direction

    def check(*args: Any, **kwargs: Any) -> Any:
        checked.extend(v for v in (*args, *kwargs.values()) if isinstance(v, OutcomeFloor))
        return original(*args, **kwargs)

    monkeypatch.setattr(riesz_engine, "check_direction", check)
    result = fit(
        costs(800),
        RieszTMLE,
        q_bounds=RANGE,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        representer=AnalyticRepresenter(),
        estimands=["ate"],
    )
    (floor,) = {id(f): f for f in checked}.values()
    assert floor.lower < OUTCOME_FLOOR_CAP
    assert all(f.outcome_floor == floor for f in result.fluctuations.values())


def test_an_arm_without_events_ends_a_riesz_fit() -> None:
    from cleverly.exceptions import CleverlyError

    frame = costs(600)
    frame.loc[frame["a"] == 0, "y"] = 0.0
    with pytest.raises(CleverlyError):
        fit(
            frame,
            RieszTMLE,
            q_bounds=(0.0, 1e3),
            outcome_learner=LinearRegression(),
            representer=AnalyticRepresenter(),
            estimands=["ate"],
        )


def test_the_default_of_every_estimator_is_auto() -> None:
    for estimator in (TMLE(), CTMLE(), DRTMLE(), RieszTMLE(representer=AnalyticRepresenter())):
        assert estimator.alpha == "auto"
    for cls in (LTMLE, SurvivalCTMLE):
        assert inspect.signature(cls).parameters["alpha"].default == "auto", cls.__name__
