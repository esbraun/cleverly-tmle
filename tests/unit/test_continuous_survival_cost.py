"""The continuous-time point walk's cost, stated before any learner runs (X170-F3).

``planned_fits`` prices the walk as serial work from the units, the walk grid it can know
before the hazards are fitted and the causes, and the fit raises a ``CostWarning`` before its
first learner when the price passes the line.  The witnesses check that the priced grid is the
grid a default fit walks, and that the warning comes from the decorated entry points.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import _cost_check
from cleverly.exceptions import CostWarning
from cleverly.survival import ContinuousSurvivalTMLE, _walk_cost, engine

COLUMNS: dict[str, Any] = {
    "time": "time",
    "event": "event",
    "treatment": "A",
    "baseline": ["x0", "x1"],
}


def _frame(n: int = 400, causes: int = 2, seed: int = 3) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = (rng.random(n) < 0.5).astype(float)
    rates = [np.exp(-1.5 + 0.4 * w[:, 0] - 0.5 * a), np.exp(-2.0 - 0.3 * w[:, 1])][:causes]
    total = sum(rates)
    t = rng.exponential(1.0 / total)
    cause = 1 if causes == 1 else np.where(rng.random(n) < rates[0] / total, 1, 2)
    c = rng.exponential(1.0 / np.exp(-1.9 + 0.2 * w[:, 0]))
    frame = pd.DataFrame(w, columns=["x0", "x1"])
    frame["A"] = a
    frame["time"] = np.minimum(t, c)
    frame["event"] = np.where(t <= c, cause, 0)
    return frame


def _estimator(**extra: Any) -> ContinuousSurvivalTMLE:
    return ContinuousSurvivalTMLE((0.5, 1.0), random_state=0, cross_fit=False, **extra)


class _Stop(Exception):
    """Raised in place of the first nuisance fit."""


def _first_fit_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    def stop(*args: Any, **kwargs: Any) -> Any:
        raise _Stop

    monkeypatch.setattr(engine.ContinuousSurvivalTMLE, "_initial", stop)


@pytest.mark.parametrize("causes", [1, 2])
def test_the_priced_grid_is_the_grid_a_default_fit_walks(
    causes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    frame = _frame(causes=causes)
    record = _estimator()._planned_fits(frame, **COLUMNS)
    (work,) = record.serial_work
    assert work.name == "the targeting walk"
    walked: dict[str, int] = {}
    plan = engine._FitPlan.__init__

    def capture(self: Any, initial: Any, floor: float) -> None:
        plan(self, initial, floor)
        walked.update(kept=int(initial.kept.size), full=int(initial.grid.size))

    monkeypatch.setattr(engine._FitPlan, "__init__", capture)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _estimator().fit(frame, **COLUMNS)
    # The default Cox library jumps at the observed event times only, so it walks the
    # event-support grid the price reads.
    cells = frame.shape[0] * walked["kept"] * causes
    point, low, _ = _walk_cost.point_walk_seconds(cells)
    high = _walk_cost.point_walk_seconds(frame.shape[0] * walked["full"] * causes)[2]
    assert walked["kept"] < walked["full"]
    assert work.core_seconds == pytest.approx((point, low, high), rel=1e-12)
    assert f"about {walked['kept']:,} grid times" in work.why
    assert "TimeToEvent(grid=...)" in work.options


@pytest.mark.parametrize("n_jobs", [1, 2, 8])
def test_a_bootstrap_prices_one_walk_per_replicate_on_its_workers(n_jobs: int) -> None:
    frame = _frame()
    one = _estimator()._planned_fits(frame, **COLUMNS).serial_work[0].core_seconds
    record = _estimator(n_bootstrap=3, n_jobs=n_jobs)._planned_fits(frame, **COLUMNS)
    fit, replicates = record.serial_work
    assert fit.core_seconds == pytest.approx(one, rel=1e-12)
    assert fit.speedup == 1.0
    assert replicates.core_seconds == pytest.approx(tuple(3 * value for value in one), rel=1e-12)
    # The replicates run on min(n_jobs, B) workers, and their wall time shrinks with them.
    workers = min(n_jobs, 3)
    assert replicates.speedup == workers
    assert record.serial_wall_hours[0] == pytest.approx(
        (one[0] + 3 * one[0] / workers) / 3600.0, rel=1e-12
    )
    assert "Each of the 3 replicates" in replicates.why


@pytest.mark.parametrize("route", ["fit", "fit_data"])
def test_a_walk_over_the_line_warns_before_any_learner(
    route: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_cost_check, "LINE_HOURS", 0.0)
    _first_fit_stops(monkeypatch)
    frame = _frame()
    est = _estimator()
    run = (
        (lambda: est.fit(frame, **COLUMNS))
        if route == "fit"
        else (lambda: est.fit_data(est._container(frame, **COLUMNS)))
    )
    with pytest.warns(CostWarning, match="The targeting walk") as caught, pytest.raises(_Stop):
        run()
    (warning,) = [w for w in caught if w.category is CostWarning]
    assert "grows about as the square of the units" in str(warning.message)


def test_a_walk_under_the_line_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    _first_fit_stops(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error", CostWarning)
        with pytest.raises(_Stop):
            _estimator().fit(_frame(), **COLUMNS)


def test_the_price_reaches_r0_hours() -> None:
    """At 100,000 units the default walk is priced in hours, past the calibrated cells."""
    record = _estimator()._planned_fits(_frame(n=100_000, seed=5), **COLUMNS)
    (work,) = record.serial_work
    assert work.core_seconds[0] > 3600.0
    assert "extrapolated past the calibrated cells" in work.why
