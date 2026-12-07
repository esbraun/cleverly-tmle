"""The memory guard's pooled phases (``hazard_pooling="pooled"``, X168-F6).

A pooled fit stacks one design per plan (and per treatment level on the hazard route) plus the
observed one over the pooled nodes, so its peak is the largest pooled phase, not the node-wise
draw the guard predicted before (audit finding X168-F6: 2.6 to 4.8 times the prediction).
These tests hold:

- the installed pooled literals against the pooled calibration records;
- the count of each pooled phase, with a nonzero witness for each part of it;
- the max form of the whole call, so a node-wise fit predicts what it did before;
- a traced bound on a pooled fit that the node-wise prediction misses, and the mutation that
  drops the pooled term and breaks it;
- the in-range predicate and the refusal's description of a pooled fit.
"""

from __future__ import annotations

import gc
import tracemalloc
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.datasets import make_point_survival
from cleverly.longitudinal import LTMLE, SDR, LongitudinalData, _memory_guard
from cleverly.longitudinal._memory_guard import FitCounts
from tests.diagnostics.x106_j2d_memory import generate


def _counts(**changes: Any) -> FitCounts:
    base = FitCounts(
        estimator="LTMLE",
        family="hazard_one_node",
        n=20_000,
        n_times=8,
        plans=2,
        horizons=(8,),
        causes=1,
        folds=10,
        width=21,
        bins=0,
        msm=False,
        repeats=1,
        bootstrap=0,
        jobs=1,
        panel_bytes=0,
        censored=True,
        pooled=((5, 8), (3, 8)),
    )
    return replace(base, **changes)


def _panel(
    n: int, n_times: int, extra: int, *, causes: int = 1, eliminate: bool = False
) -> LongitudinalData:
    frame, _ = make_point_survival(n=n, seed=7, n_times=n_times, causes=causes)
    rng = np.random.default_rng(3)
    extras = pd.DataFrame({f"X{k}": rng.normal(size=n) for k in range(extra)}, index=frame.index)
    frame = pd.concat([frame, extras], axis=1)
    return LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="event",
        treatment="A",
        baseline=["W1", "W2"] + [f"X{k}" for k in range(extra)],
        grid=list(range(1, n_times + 1)),
        **({"causes": {1: "relapse", 2: "death"}} if causes == 2 else {}),
        **({"eliminate": ["death"]} if eliminate else {}),
    )


def _engine(
    model: str,
    *,
    pooling: str = "pooled",
    folds: int = 2,
    regimens: dict[str, Any] | None = None,
    causes: int = 1,
) -> LTMLE | SDR:
    kw: dict[str, Any] = {
        "treatment_learner": LogisticRegression(max_iter=1000),
        "censoring_learner": LogisticRegression(max_iter=1000),
        "n_folds": folds,
        "random_state": 1,
        "hazard_pooling": pooling,
        "horizons": [8],
        "simultaneous": False,
    }
    if causes > 1:
        kw["competing_learner"] = LogisticRegression(max_iter=1000)
    if model == "hazard":
        kw.update(outcome_learner=LogisticRegression(max_iter=1000), survival_model="hazard")
    else:
        kw.update(outcome_learner=LinearRegression(), pseudo_learner=LinearRegression())
    if regimens is not None:
        kw["targeting"] = "one_step"
    if model == "sdr":
        return SDR({"a1": 1, "a0": 0}, **kw)
    return LTMLE({"a1": 1, "a0": 0} if regimens is None else regimens, **kw)


# ------------------------------------------------------------------ calibration literals


def test_the_installed_pooled_literals_are_the_pooled_records() -> None:
    families, bounds = generate.pooled_range()
    assert generate.pooled_constants() == _memory_guard.POOLED
    assert families == _memory_guard.POOLED_FAMILIES
    assert bounds == _memory_guard.POOLED_RANGE
    assert min(min(group.values()) for group in _memory_guard.POOLED.values()) >= 0.0


def test_the_reference_carries_the_pooled_table() -> None:
    reference = Path(__file__).parents[2] / "docs" / "technical-reference" / "longitudinal-tmle.md"
    assert generate.pooled_table() in reference.read_text()


def test_the_reference_quotes_the_pooled_readings() -> None:
    reference = Path(__file__).parents[2] / "docs" / "technical-reference" / "longitudinal-tmle.md"
    text = " ".join(reference.read_text().split())
    missing = [phrase for phrase in generate.pooled_phrases() if phrase not in text]
    assert not missing, missing


def test_every_pooled_cell_reads_between_its_peak_and_the_factor() -> None:
    # The records hold each cell's traced peak and the guard's counts at the calibration; the
    # installed prediction with the counts' pooled phases must cover every one within 3.5.
    for row in generate.pooled_cells():
        counts = generate.pooled_counts(row)
        ratio = _memory_guard.predicted_bytes(counts) / row["peak"]
        assert 1.0 <= ratio <= _memory_guard.FACTOR, (row["case"], ratio)


# ------------------------------------------------------------------ the pooled phases


def _data(n_times: int = 8, **changes: Any) -> SimpleNamespace:
    base = {
        "n_times": n_times,
        "censoring_names": ("C",),
        "known_mechanisms": None,
        "eliminated": (),
    }
    base.update(changes)
    return SimpleNamespace(**base)


def _estimator(model: str, pooling: str = "pooled") -> SimpleNamespace:
    return SimpleNamespace(hazard_pooling=pooling, survival_model=model)


def test_the_hazard_route_stacks_plans_and_levels_for_censoring() -> None:
    phases = _memory_guard.pooled_phases(_estimator("hazard"), _data(), plans=2, levels=2)
    # Censoring over (*plans, *levels) plus the observed design; the cause hazards over the
    # levels plus the observed design.
    assert phases == ((5, 8), (3, 8))


def test_the_iterated_mean_stacks_plans_only() -> None:
    phases = _memory_guard.pooled_phases(_estimator("iterated_mean"), _data(), plans=3, levels=2)
    assert phases == ((4, 8),)


def test_a_node_wise_fit_has_no_pooled_phase() -> None:
    assert (
        _memory_guard.pooled_phases(_estimator("hazard", "node"), _data(), plans=2, levels=2) == ()
    )


def test_declared_censoring_nodes_leave_the_censoring_stack() -> None:
    known = SimpleNamespace(censoring_at=lambda time: 0.9 if time <= 3 else None)
    phases = _memory_guard.pooled_phases(
        _estimator("iterated_mean"), _data(known_mechanisms=known), plans=2, levels=2
    )
    assert phases == ((3, 5),)
    every = SimpleNamespace(censoring_at=lambda time: 0.9)
    assert (
        _memory_guard.pooled_phases(
            _estimator("iterated_mean"), _data(known_mechanisms=every), plans=2, levels=2
        )
        == ()
    )


def test_an_uncensored_fit_pools_no_censoring() -> None:
    phases = _memory_guard.pooled_phases(
        _estimator("hazard"), _data(censoring_names=()), plans=2, levels=2
    )
    assert phases == ((3, 8),)


def test_eliminated_causes_add_the_competing_phase() -> None:
    phases = _memory_guard.pooled_phases(
        _estimator("hazard"), _data(eliminated=("death",)), plans=2, levels=2
    )
    assert phases == ((5, 8), (5, 8), (3, 8))


def _separable() -> dict[str, Any]:
    from cleverly.longitudinal import Separable

    return {"a0": 0, "sep": Separable(arms={"death": 0, "relapse": 1}, first="death")}


@pytest.mark.parametrize(
    ("model", "causes", "eliminate", "separable"),
    [
        ("hazard", 1, False, False),
        ("iterated_mean", 1, False, False),
        ("hazard", 2, True, False),
        ("iterated_mean", 2, True, False),
        ("hazard", 2, False, True),
    ],
)
def test_the_guard_counts_the_stacks_the_fit_builds(
    model: str, causes: int, eliminate: bool, separable: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Independent of pooled_phases: count every stacked design the fit actually builds.
    from cleverly.longitudinal import hazard as hazard_module
    from cleverly.longitudinal import pooled_hazards

    built: list[int] = []
    real = pooled_hazards.stacked_design

    def counting(*args: Any, **kwargs: Any) -> Any:
        built.append(1)
        return real(*args, **kwargs)

    monkeypatch.setattr(pooled_hazards, "stacked_design", counting)
    monkeypatch.setattr(hazard_module, "stacked_design", counting)
    seen: list[FitCounts] = []
    check = _memory_guard.check_fit

    def spy(estimator: Any, data: Any, **counts: Any) -> _memory_guard.Prediction:
        prediction = check(estimator, data, **counts)
        seen.append(prediction.counts)
        return prediction

    monkeypatch.setattr(_memory_guard, "check_fit", spy)
    engine = _engine(model, causes=causes, regimens=_separable() if separable else None, folds=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine.fit(_panel(400, 8, 0, causes=causes, eliminate=eliminate))
    assert seen and seen[0].pooled
    assert sum(stacks for stacks, _ in seen[0].pooled) == len(built)


# ------------------------------------------------------------------ the prediction


def test_a_pooled_phase_counts_its_stacks_and_rows() -> None:
    counts = _counts(pooled=((4, 8),))
    # A phase of 4 stacked designs over 8 nodes holds about one stack of 8 node blocks of
    # width + 1 columns, 4 + 6 row vectors per stacked row and its 4 + 1 node designs.
    constants = _memory_guard.POOLED["default"]
    expected = constants["c0"] + 8.0 * counts.n * (
        8 * (counts.width + 1) * constants["stack"]
        + 8 * 10 * constants["rows"]
        + (counts.width + 1) * 5 * constants["design"]
    )
    assert _memory_guard.pooled_bytes(counts) == pytest.approx(expected)
    # The largest phase counts, not the sum.
    two = _counts(pooled=((4, 8), (2, 8)))
    assert _memory_guard.pooled_bytes(two) == pytest.approx(expected)


def test_sdr_counts_its_pooled_phases_with_its_own_constants() -> None:
    # SDR fits its pooled censoring inside its recursion, so its phases peak beside the
    # recursion's arrays and take the larger SDR constants.
    default = _counts(pooled=((4, 8),))
    sdr = replace(default, family="sdr")
    assert _memory_guard.POOLED["sdr"] != _memory_guard.POOLED["default"]
    assert _memory_guard.pooled_bytes(sdr) > _memory_guard.pooled_bytes(default)


def test_an_in_sample_pooled_fit_still_counts_its_stacks() -> None:
    assert _memory_guard.pooled_bytes(_counts(folds=1)) > 0.0


def test_a_node_wise_prediction_is_unchanged_by_the_pooled_term() -> None:
    pooled = _counts()
    node = replace(pooled, pooled=())
    prediction = _memory_guard.predict(node)
    assert prediction.pooled == 0.0
    assert prediction.predicted == int(
        np.ceil(_memory_guard.MARGIN * (prediction.draw + prediction.band))
    )
    assert _memory_guard.predicted_bytes(pooled) > _memory_guard.predicted_bytes(node)


def test_repeats_keep_their_draws_but_not_their_stacks() -> None:
    # Wide and short, so the pooled phase outweighs the node-wise draw.
    counts = _counts(repeats=3, n=100_000, width=101, n_times=8, pooled=((5, 8), (3, 8)))
    prediction = _memory_guard.predict(counts)
    assert prediction.pooled > prediction.draw
    kept = max(3 * prediction.draw, 2 * prediction.draw + prediction.pooled)
    assert prediction.predicted == int(np.ceil(_memory_guard.MARGIN * kept))


def test_workers_and_replicates_rebuild_the_stacks() -> None:
    counts = _counts(n=100_000, width=101, n_times=8, pooled=((5, 8), (3, 8)))
    assert _memory_guard.pooled_bytes(counts) > _memory_guard.draw_bytes(counts)
    pooled = _memory_guard.predict(replace(counts, bootstrap=2))
    node = _memory_guard.predict(replace(counts, bootstrap=2, pooled=()))
    assert pooled.bootstrap == pytest.approx(pooled.pooled)
    assert node.bootstrap == pytest.approx(node.draw)
    workers = _memory_guard.predict(replace(counts, jobs=2))
    assert workers.workers > _memory_guard.predict(replace(counts, jobs=2, pooled=())).workers


# ------------------------------------------------------------------ traced bound and mutation


def _traced(engine: LTMLE | SDR, data: LongitudinalData) -> tuple[int, FitCounts]:
    seen: list[_memory_guard.Prediction] = []
    real = _memory_guard.check_fit

    def spy(estimator: Any, panel: Any, **counts: Any) -> _memory_guard.Prediction:
        prediction = real(estimator, panel, **counts)
        seen.append(prediction)
        return prediction

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine.fit(data)  # warm-up
        setattr(_memory_guard, "check_fit", spy)  # noqa: B010
        try:
            gc.collect()
            tracemalloc.start()
            try:
                start = tracemalloc.get_traced_memory()[0]
                engine.fit(data)
                peak = tracemalloc.get_traced_memory()[1] - start
            finally:
                tracemalloc.stop()
        finally:
            setattr(_memory_guard, "check_fit", real)  # noqa: B010
    return peak, seen[0].counts


@pytest.mark.parametrize(
    ("model", "n", "columns", "group"),
    [
        ("hazard", 2000, 48, None),
        ("iterated_mean", 4000, 198, "default"),
        ("sdr", 4000, 198, "sdr"),
    ],
)
def test_the_pooled_prediction_bounds_the_traced_peak_and_a_dropped_term_breaks_it(
    model: str, n: int, columns: int, group: str | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 8 nodes, two folds. Before X168-F6 the node-wise prediction read 0.50 (hazard) and 0.36
    # (iterated mean) of the traced peak at 2,000 units and 51 design columns.  Since the stacks
    # are built by index (X137) the hazard fit's recursion sets its own peak, and the pooled
    # phase sets the peak of the other two only on a wide design: at 4,000 units and 201
    # columns the node-wise prediction reads about 0.80 (iterated mean) and 0.87 (``SDR``,
    # whose pooled censoring runs inside its recursion).  At 2,000 units the default group's
    # ``c0`` alone covers the peak, so the cells are larger.
    peak, counts = _traced(_engine(model), _panel(n, 8, columns))
    assert counts.pooled
    predicted = _memory_guard.predicted_bytes(counts)
    assert peak <= predicted <= _memory_guard.FACTOR * peak, predicted / peak
    node = _memory_guard.predicted_bytes(replace(counts, pooled=()))
    if group is None:
        assert node >= peak, node / peak
        return
    assert _memory_guard.pooled_bytes(counts) > _memory_guard.draw_bytes(counts)
    # Mutation control: without the group's pooled term the prediction misses the peak.
    for name in ("stack", "rows", "design"):
        monkeypatch.setitem(_memory_guard.POOLED[group], name, 0.0)
    mutated = _memory_guard.predicted_bytes(counts)
    assert mutated < peak, mutated / peak
    assert node < peak, node / peak


# ------------------------------------------------------------------ range and refusal


def test_a_calibrated_pooled_fit_carries_no_pooled_clause() -> None:
    clause = _memory_guard.outside_range(_counts())
    assert clause is None or "pooled" not in clause


def test_a_pooled_fit_past_the_pooled_box_is_named() -> None:
    clause = _memory_guard.outside_range(_counts(width=301))
    assert clause is not None and "301 design columns with hazard_pooling='pooled'" in clause


def test_parallel_and_uncalibrated_pooled_fits_are_extrapolations() -> None:
    parallel = _memory_guard.outside_range(_counts(jobs=2))
    assert parallel is not None and "hazard_pooling='pooled' with n_jobs 2" in parallel
    other = _memory_guard.outside_range(_counts(family="ltmle_continuous"))
    assert other is not None and "hazard_pooling='pooled' on the ltmle_continuous" in other


def test_the_preview_carries_the_pooled_prediction() -> None:
    notes = _engine("hazard")._planned_fits(_panel(300, 8, 0)).notes
    note = next(note for note in notes if "predicted to need" in note)
    assert "hazard_pooling='pooled'" in note
    assert "the pooled stacks" in note
    node = _engine("hazard", pooling="node")._planned_fits(_panel(300, 8, 0)).notes
    assert not any("pooled" in note for note in node)


def test_the_stacks_are_named_only_when_they_set_the_peak() -> None:
    small = _memory_guard.predict(_counts(n=20_000, width=5, n_times=4, pooled=((2, 1),)))
    assert small.pooled < small.draw
    assert "the pooled stacks" not in _memory_guard.preview_note(small)


def test_the_refusal_names_the_pooling_and_the_stacks() -> None:
    prediction = _memory_guard.predict(_counts())
    text = str(_memory_guard.refusal(prediction, 1, explicit=True))
    assert "hazard_pooling='pooled'" in text
    assert "the pooled stacks" in text
