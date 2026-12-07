"""A regimen's history design built by row (X137 part 2a, audit finding X163-F9).

The treatment, censoring and hazard nodes of a longitudinal fit used to build one full history
design per regimen plus the observed design twice. They now share one read-only observed
design and build each regimen's rows on demand (:class:`PlanRows`), which must hand a learner
exactly the matrix the full design gave it.

The oracle here is a frozen copy of the per-block loop :meth:`history_design` ran before it
was split into window covariates and :meth:`arm_blocks`, so a wrong split fails it rather
than agreeing with itself.  The fits at the end compare a whole estimate, influence curves
included, against the same fit with every regimen's design materialised by that oracle.
"""

from __future__ import annotations

import gc
import tracemalloc
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.data.validate import arm_indicators
from cleverly.datasets import make_longitudinal, make_longitudinal_survival
from cleverly.longitudinal import LTMLE, SDR, LongitudinalData
from cleverly.longitudinal import data as data_module
from cleverly.longitudinal.data import PlanRows, assignment_matrix
from tests.unit.test_longitudinal_memory_guard import _markov_panel, _width_panels


def _frozen_history_design(
    data: LongitudinalData, time: int, treatment: Any = None, include_current: bool = False
) -> np.ndarray:
    """``history_design`` as written before X137 part 2a, block by block."""
    columns = [data.window_covariates(time)]
    last = time if include_current else time - 1
    plan = None if treatment is None else assignment_matrix(treatment, data.n, data.n_times)
    for t in range(data.window_arm_start(time), last + 1):
        if data.is_held_node(t):
            continue
        if data.node_kind(t) == "mixed":
            columns.append(data.component_design(t))
            continue
        source = data.treatment[:, t - 1] if plan is None else plan[:, t - 1]
        codes = np.nan_to_num(source, nan=0.0)
        if data.is_continuous_node(t):
            columns.append(data.dose_block(t, codes))
            continue
        columns.append(arm_indicators(codes, len(data.treatment_levels[t - 1])))
    return np.hstack(columns)


def _panels() -> dict[str, LongitudinalData]:
    panels = _width_panels()
    panels["markov-levels"] = _markov_panel()
    return panels


def _plan(data: LongitudinalData, seed: int) -> np.ndarray:
    """An assignment that differs from the observed path at every node it can."""
    rng = np.random.default_rng(seed)
    values = np.array(data.treatment, dtype=float, copy=True)
    for t in range(1, data.n_times + 1):
        if data.node_kind(t) == "mixed" or data.is_held_node(t):
            continue
        if data.is_continuous_node(t):
            dose = rng.normal(size=data.n)
            dose[rng.random(data.n) < 0.3] = 0.0
            values[:, t - 1] = dose
        else:
            levels = len(data.treatment_levels[t - 1])
            values[:, t - 1] = (
                np.nan_to_num(values[:, t - 1]) + 1 + rng.integers(0, levels - 1, data.n)
            ) % levels
    return values


def _indices(n: int) -> list[Any]:
    rng = np.random.default_rng(11)
    return [
        None,
        rng.permutation(n)[: n // 3],
        np.sort(rng.choice(n, size=n // 2, replace=False)),
        rng.random(n) < 0.4,
    ]


def _cases() -> list[tuple[str, LongitudinalData, int, bool]]:
    return [
        (name, data, t, current)
        for name, data in _panels().items()
        for t in range(1, data.n_times + 1)
        for current in (False, True)
    ]


@pytest.fixture(scope="module")
def cases() -> list[tuple[str, LongitudinalData, int, bool]]:
    return _cases()


def _same(a: np.ndarray, b: np.ndarray) -> bool:
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and bool(a.flags.c_contiguous) == bool(b.flags.c_contiguous)
        and a.tobytes() == b.tobytes()
    )


def test_the_history_design_is_the_frozen_loop(cases: list[Any]) -> None:
    kinds = {name for name, *_ in cases}
    assert {"binary", "categorical", "continuous", "mixed", "markov", "held"} <= kinds
    for name, data, t, current in cases:
        plan = _plan(data, t)
        for treatment in (None, plan):
            built = data.history_design(t, treatment=treatment, include_current=current)
            frozen = _frozen_history_design(data, t, treatment, current)
            assert _same(built, frozen), (name, t, current, treatment is None)


def test_the_arm_blocks_are_the_trailing_columns(cases: list[Any]) -> None:
    empty = 0
    for name, data, t, current in cases:
        design = data.history_design(t, include_current=current)
        arms = data.arm_blocks(t, include_current=current)
        assert arms.shape[0] == data.n, name
        if arms.shape[1] == 0:
            empty += 1
            assert design.shape[1] == data.window_covariates(t).shape[1], (name, t, current)
            continue
        assert _same(np.ascontiguousarray(design[:, -arms.shape[1] :]), arms), (name, t)
    # t = 1 without the current decision has no arm range on every panel.
    assert empty >= len(_panels())


def _plan_rows_cases(cases: list[Any]) -> list[tuple[str, LongitudinalData, int, bool, np.ndarray]]:
    out = []
    for name, data, t, current in cases:
        plan = _plan(data, 31 + t)
        observed = data.history_design(t, include_current=current)
        observed.flags.writeable = False
        designs = data.plan_designs(t, {"plan": plan}, observed, include_current=current)
        out.append((name, data, t, current, plan, designs["plan"]))
    return out


def test_a_regimens_rows_are_its_full_design_at_those_rows(cases: list[Any]) -> None:
    moved = 0
    for name, data, t, current, plan, rows_source in _plan_rows_cases(cases):
        full = _frozen_history_design(data, t, plan, current)
        observed = _frozen_history_design(data, t, None, current)
        if not isinstance(rows_source, PlanRows):
            assert rows_source.shape == full.shape and _same(rows_source, full), (name, t)
            continue
        assert rows_source.shape == full.shape
        moved += int(not np.array_equal(full, observed))
        for index in _indices(data.n):
            expected = full if index is None else full[index]
            assert _same(rows_source.rows(index), expected), (name, t, current)
    # The plans move the design wherever an arm block can move, so the overwrite is seen.
    assert moved >= 10


def _mutants() -> dict[str, Callable[[PlanRows, Any], np.ndarray]]:
    def no_overwrite(source: PlanRows, index: Any) -> np.ndarray:
        rows = source.observed if index is None else source.observed[np.asarray(index)]
        return np.ascontiguousarray(rows, dtype=float)

    def offset(source: PlanRows, index: Any) -> np.ndarray:
        out = no_overwrite(source, index)
        k = source.arms.shape[1]
        arms = source.arms if index is None else source.arms[np.asarray(index)]
        out[:, -k - 1 : -1] = arms
        return out

    return {"no overwrite": no_overwrite, "column offset": offset}


@pytest.mark.parametrize("mutant", list(_mutants()))
def test_a_wrong_overwrite_fails_the_oracle(cases: list[Any], mutant: str) -> None:
    build = _mutants()[mutant]
    caught = 0
    for _name, data, t, current, plan, source in _plan_rows_cases(cases):
        if not isinstance(source, PlanRows):
            continue
        full = _frozen_history_design(data, t, plan, current)
        index = _indices(data.n)[1]
        caught += int(not _same(build(source, index), full[index]))
    assert caught >= 10


def test_the_observed_treatment_as_the_plan_is_caught_only_where_the_plan_moves(
    cases: list[Any],
) -> None:
    # A PlanRows handed the observed arms (the third mutation: writing what each unit
    # received) equals the oracle only where the plan agrees with the observed path.
    caught = 0
    for _name, data, t, current, plan, source in _plan_rows_cases(cases):
        if not isinstance(source, PlanRows):
            continue
        observed_arms = data.arm_blocks(t, include_current=current)
        wrong = PlanRows(source.observed, observed_arms)
        full = _frozen_history_design(data, t, plan, current)
        caught += int(not _same(wrong.rows(None), full))
    assert caught >= 10


def test_building_rows_never_writes_the_shared_design() -> None:
    data = _width_panels()["categorical"]
    observed = data.history_design(3, include_current=True)
    saved = observed.copy()
    a = PlanRows(observed, data.arm_blocks(3, treatment=_plan(data, 1), include_current=True))
    b = PlanRows(observed, data.arm_blocks(3, treatment=_plan(data, 2), include_current=True))
    whole = a.rows(None)
    some = b.rows(np.arange(0, data.n, 3))
    assert observed.flags.writeable and observed.tobytes() == saved.tobytes()
    assert not np.shares_memory(whole, observed) and not np.shares_memory(some, observed)


def test_plan_rows_refuses_a_shape_it_cannot_stand_for() -> None:
    observed = np.zeros((4, 3))
    with pytest.raises(ValueError, match="arm columns"):
        PlanRows(observed, np.zeros((4, 0)))
    with pytest.raises(ValueError, match="arm columns"):
        PlanRows(observed, np.zeros((4, 4)))
    with pytest.raises(ValueError, match="arm blocks"):
        PlanRows(observed, np.zeros((5, 1)))


# ------------------------------------------------------------------ whole fits


REGIMENS = {"always": 1, "never": 0, "first": (1, 0)}


def _logit() -> LogisticRegression:
    return LogisticRegression(max_iter=1000)


def _fit(kind: str, n_jobs: int = 1, folds: int = 3, outcome_learner: Any = None) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if kind in ("iterated_mean", "sdr"):
            frame, _ = make_longitudinal(n=400, seed=12)
            engine = (SDR if kind == "sdr" else LTMLE)(
                REGIMENS,
                reference="never",
                outcome_learner=outcome_learner or LinearRegression(),
                pseudo_learner=LinearRegression(),
                treatment_learner=_logit(),
                censoring_learner=_logit(),
                n_folds=folds,
                random_state=5,
                n_jobs=n_jobs,
            )
            return engine.fit(
                frame,
                outcome="Y",
                treatment=["A1", "A2"],
                baseline=["W1", "W2"],
                time_varying=[[], ["L2"]],
                censoring=["C1", "C2"],
            )
        frame, _ = make_longitudinal_survival(n=400, seed=12)
        engine = LTMLE(
            REGIMENS,
            reference="never",
            outcome_learner=_logit(),
            pseudo_learner=LinearRegression(),
            treatment_learner=_logit(),
            censoring_learner=_logit(),
            survival_model="hazard",
            targeting="one_step",
            n_folds=folds,
            random_state=5,
            n_jobs=n_jobs,
        )
        return engine.fit(
            frame,
            outcome=["Y1", "Y2"],
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def _materialised(
    self: LongitudinalData,
    time: int,
    assignments: Any,
    observed: np.ndarray,
    *,
    include_current: bool = False,
) -> dict[str, np.ndarray]:
    """The old path: every regimen's whole design, from the frozen loop."""
    return {
        label: _frozen_history_design(self, time, values, include_current)
        for label, values in assignments.items()
    }


def _same_result(a: Any, b: Any) -> None:
    assert list(a.estimates) == list(b.estimates)
    for key in a.estimates:
        assert a.estimates[key].psi == b.estimates[key].psi, key
        assert a.estimates[key].variance == b.estimates[key].variance, key
    for key in a.influence_curves:
        assert a.influence_curves[key].tobytes() == b.influence_curves[key].tobytes(), key


@pytest.mark.parametrize("kind", ["iterated_mean", "sdr", "hazard"])
def test_a_fit_is_unchanged_when_every_design_is_whole(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    by_row = _fit(kind)
    monkeypatch.setattr(data_module.LongitudinalData, "plan_designs", _materialised)
    whole = _fit(kind)
    _same_result(by_row, whole)


def test_worker_processes_get_the_same_fit() -> None:
    _same_result(_fit("iterated_mean", n_jobs=2), _fit("iterated_mean"))


class _CentringLogit(LogisticRegression):
    """A classifier that writes to its input in place, which a read-only design refuses."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        X -= 0.0
        return super().fit(X, y, sample_weight=sample_weight)

    def predict_proba(self, X: Any) -> Any:
        X -= 0.0
        return super().predict_proba(X)


def test_a_learner_that_writes_its_input_on_one_fold_leaves_the_fit_unchanged() -> None:
    # One fold hands the mechanism learner the shared observed design whole, so only a copy
    # of a read-only input keeps the in-place write from failing or leaking.
    def fit(writer: bool) -> Any:
        frame, _ = make_longitudinal(n=400, seed=12)
        learner = _CentringLogit(max_iter=1000) if writer else _logit()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return LTMLE(
                REGIMENS,
                reference="never",
                outcome_learner=LinearRegression(),
                pseudo_learner=LinearRegression(),
                treatment_learner=learner,
                censoring_learner=_logit(),
                n_folds=1,
                random_state=5,
            ).fit(
                frame,
                outcome="Y",
                treatment=["A1", "A2"],
                baseline=["W1", "W2"],
                time_varying=[[], ["L2"]],
                censoring=["C1", "C2"],
            )

    _same_result(fit(True), fit(False))


def test_a_treatment_node_holds_one_design_not_one_per_regimen(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from cleverly.longitudinal import sequential

    frame, _ = make_longitudinal(n=20_000, seed=3)
    rng = np.random.default_rng(0)
    extra = {f"X{k}": rng.normal(size=len(frame)) for k in range(48)}
    frame = frame.assign(**extra)
    roles = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2", *extra],
        "time_varying": [[], ["L2"]],
        "censoring": ["C1", "C2"],
    }
    data = LongitudinalData.from_frame(frame, **roles)
    width = data.history_design(2).nbytes
    peaks: dict[str, float] = {}
    real = sequential.cross_fit_predictions

    def traced(*args: Any, **kwargs: Any) -> Any:
        if "observed_treatment" in "".join(map(str, kwargs.get("predict_designs", {}))):
            peaks.setdefault("node", tracemalloc.get_traced_memory()[0] - peaks["start"])
        return real(*args, **kwargs)

    regimens = {"always": 1, "never": 0, "first": (1, 0), "second": (0, 1)}

    def run() -> float:
        peaks.clear()
        gc.collect()
        tracemalloc.start()
        peaks["start"] = tracemalloc.get_traced_memory()[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                LTMLE(
                    regimens,
                    reference="never",
                    outcome_learner=LinearRegression(),
                    pseudo_learner=LinearRegression(),
                    treatment_learner=_logit(),
                    censoring_learner=_logit(),
                    n_folds=2,
                    random_state=1,
                ).fit(frame, **roles)
        finally:
            tracemalloc.stop()
        return peaks["node"] / width

    monkeypatch.setattr(sequential, "cross_fit_predictions", traced)
    by_row = run()
    monkeypatch.setattr(data_module.LongitudinalData, "plan_designs", _materialised)
    whole = run()
    # Live when the first node's cross-fit starts, in designs at the widest node: the fit's
    # own data (about one design, as the frame is mostly baseline columns) and the observed
    # design; materialised, one design per regimen besides.
    assert by_row < 3.0, (by_row, whole)
    assert whole - by_row > len(regimens) - 1, (by_row, whole)
