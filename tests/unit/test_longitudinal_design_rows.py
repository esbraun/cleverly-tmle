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
from cleverly.longitudinal import LTMLE, SDR, LongitudinalData, sequential
from cleverly.longitudinal import data as data_module
from cleverly.longitudinal.data import HistoryRows, PlanRows, assignment_matrix
from tests.unit._recorded_floor import recorded_limit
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


def test_the_oracle_matches_a_design_written_by_hand() -> None:
    # [W, L2, 1{A1 = 1}, 1{A1 = 2}, 1{A2 = 1}]: the frozen loop, the new design and a plan's
    # rows must all agree with a matrix written out from the frame, not from either loop.
    import pandas as pd

    a1 = np.array([0, 1, 2, 1, 0, 2, 1, 0, 2, 0])
    a2 = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1, 0])
    w = np.arange(10) / 2
    l2 = np.arange(10) + 3.0
    frame = pd.DataFrame({"W": w, "A1": a1, "L2": l2, "A2": a2, "Y": np.arange(10) % 2 * 1.0})
    data = LongitudinalData.from_frame(
        frame, outcome="Y", treatment=["A1", "A2"], baseline=["W"], time_varying=[[], ["L2"]]
    )

    def by_hand(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        return np.column_stack([w, l2, first == 1, first == 2, second == 1]).astype(float)

    observed = by_hand(a1, a2)
    plan = by_hand(np.full(10, 2), np.ones(10))
    np.testing.assert_array_equal(_frozen_history_design(data, 2, None, True), observed)
    np.testing.assert_array_equal(data.history_design(2, include_current=True), observed)
    np.testing.assert_array_equal(data.history_design(1), w[:, None])
    rows = data.plan_designs(2, {"plan": (2, 1)}, observed, include_current=True)["plan"]
    assert isinstance(rows, PlanRows)
    np.testing.assert_array_equal(rows.rows(None), plan)
    np.testing.assert_array_equal(rows.rows(np.array([3, 0])), plan[[3, 0]])


def test_a_plan_whose_arm_blocks_change_width_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _panels()["markov-levels"]
    time = data.n_times
    observed = data.history_design(time)
    real = data_module.LongitudinalData.arm_blocks

    def wider(self: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        # Only a regimen's blocks widen; the observed blocks set the width a plan replaces.
        arms = real(self, *args, **kwargs)
        if kwargs.get("treatment") is None:
            return arms
        return np.hstack([arms, arms[:, :1]])

    plan = {"observed": np.nan_to_num(data.treatment, nan=0.0)}
    monkeypatch.setattr(data_module.LongitudinalData, "arm_blocks", wider)
    with pytest.raises(ValueError, match="arm columns"):
        data.plan_designs(time, plan, observed)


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
    """The hazard nodes read :meth:`plan_designs`; the iterated-mean and SDR nodes build
    :class:`HistoryRows`.  Both are swapped for the frozen whole design, and each swap must be
    reached, so a route that stops calling one cannot pass by comparing a fit with itself."""
    by_row = _fit(kind)
    hits = {"plan_designs": 0, "HistoryRows": 0}

    def materialised(self: LongitudinalData, *args: Any, **kwargs: Any) -> dict[str, np.ndarray]:
        hits["plan_designs"] += 1
        return _materialised(self, *args, **kwargs)

    def frozen(
        data: LongitudinalData, time: int, treatment: Any = None, *, include_current: bool = False
    ) -> np.ndarray:
        hits["HistoryRows"] += 1
        return _frozen_history_design(data, time, treatment, include_current)

    monkeypatch.setattr(data_module.LongitudinalData, "plan_designs", materialised)
    monkeypatch.setattr(sequential, "HistoryRows", frozen)
    whole = _fit(kind)
    reached = "plan_designs" if kind == "hazard" else "HistoryRows"
    assert hits[reached] > 0, hits
    _same_result(by_row, whole)


@pytest.mark.parametrize("kind", ["iterated_mean", "sdr", "hazard"])
def test_worker_processes_get_the_same_fit(kind: str) -> None:
    _same_result(_fit(kind, n_jobs=2), _fit(kind))


# Estimates, variances and influence-curve sums of squares of the three fits on main 98d183c2,
# before part 2a, from ``rows/X137/f9/pins/pin_fits.py`` in the plans repository. There the
# old and new code agree bit for bit at n_jobs 1 and 2; here a relative tolerance of 1e-9
# absorbs last-digit drift across library versions and still fails on any real change.
PRE_CHANGE = {
    "hazard": {
        "ic_sum_sq": {
            "ate_regimen[always vs never @ t=1]": 312.23714609953373,
            "ate_regimen[always vs never @ t=2]": 598.7767377669632,
            "ate_regimen[first vs never @ t=1]": 312.23925120822145,
            "ate_regimen[first vs never @ t=2]": 1459.9571423993798,
            "risk_regimen[always @ t=1]": 89.92372487544904,
            "risk_regimen[always @ t=2]": 205.00430758153692,
            "risk_regimen[first @ t=1]": 89.89503066281968,
            "risk_regimen[first @ t=2]": 1087.1264084923616,
            "risk_regimen[never @ t=1]": 225.11160012226344,
            "risk_regimen[never @ t=2]": 421.56690246799303,
        },
        "psi": {
            "ate_regimen[always vs never @ t=1]": -0.21399468346277942,
            "ate_regimen[always vs never @ t=2]": -0.23415502182975612,
            "ate_regimen[first vs never @ t=1]": -0.21393356842201475,
            "ate_regimen[first vs never @ t=2]": -0.099142382177144,
            "risk_regimen[always @ t=1]": 0.12347423340010735,
            "risk_regimen[always @ t=2]": 0.2997704945402426,
            "risk_regimen[first @ t=1]": 0.12353534844087202,
            "risk_regimen[first @ t=2]": 0.43478313419285475,
            "risk_regimen[never @ t=1]": 0.33746891686288677,
            "risk_regimen[never @ t=2]": 0.5339255163699987,
        },
        "variance": {
            "ate_regimen[always vs never @ t=1]": 0.00195637309586174,
            "ate_regimen[always vs never @ t=2]": 0.0037517339459082906,
            "ate_regimen[first vs never @ t=1]": 0.0019563862857657987,
            "ate_regimen[first vs never @ t=2]": 0.009147601142853257,
            "risk_regimen[always @ t=1]": 0.0005634318601218612,
            "risk_regimen[always @ t=2]": 0.0012844881427414596,
            "risk_regimen[first @ t=1]": 0.0005632520718221783,
            "risk_regimen[first @ t=2]": 0.00681156897551605,
            "risk_regimen[never @ t=1]": 0.001410473684976588,
            "risk_regimen[never @ t=2]": 0.0026413966320049686,
        },
    },
    "iterated_mean": {
        "ic_sum_sq": {
            "ate_regimen[always vs never]": 1084.3544061970256,
            "ate_regimen[first vs never]": 2710.2464478960183,
            "ey_regimen[always]": 265.982096588897,
            "ey_regimen[first]": 1907.0633507194148,
            "ey_regimen[never]": 828.1554594756952,
        },
        "psi": {
            "ate_regimen[always vs never]": 0.4668474728375939,
            "ate_regimen[first vs never]": 0.2856282839032777,
            "ey_regimen[always]": 0.813796219786665,
            "ey_regimen[first]": 0.6325770308523488,
            "ey_regimen[never]": 0.34694874694907113,
        },
        "variance": {
            "ate_regimen[always vs never]": 0.006794200540081614,
            "ate_regimen[first vs never]": 0.016981494034436204,
            "ey_regimen[always]": 0.0016665544899053695,
            "ey_regimen[first]": 0.011949018488216882,
            "ey_regimen[never]": 0.005188943981677288,
        },
    },
    "sdr": {
        "ic_sum_sq": {
            "ate_regimen[always vs never]": 1093.629493221037,
            "ate_regimen[first vs never]": 3151.2113423579394,
            "ey_regimen[always]": 267.5155400510467,
            "ey_regimen[first]": 2355.3069185247055,
            "ey_regimen[never]": 839.4212460003934,
        },
        "psi": {
            "ate_regimen[always vs never]": 0.4601747282117191,
            "ate_regimen[first vs never]": 0.25574754583530646,
            "ey_regimen[always]": 0.8146566266747657,
            "ey_regimen[first]": 0.610229444298353,
            "ey_regimen[never]": 0.35448189846304656,
        },
        "variance": {
            "ate_regimen[always vs never]": 0.0068523151204325635,
            "ate_regimen[first vs never]": 0.019744431969661275,
            "ey_regimen[always]": 0.001676162531648162,
            "ey_regimen[first]": 0.01475756214614477,
            "ey_regimen[never]": 0.005259531616543819,
        },
    },
}


@pytest.mark.parametrize("kind", ["iterated_mean", "sdr", "hazard"])
def test_a_fit_matches_the_values_recorded_before_the_change(kind: str) -> None:
    with recorded_limit():
        result = _fit(kind)
    pins = PRE_CHANGE[kind]
    assert sorted(result.estimates) == sorted(pins["psi"])
    for key, estimate in result.estimates.items():
        assert estimate.psi == pytest.approx(pins["psi"][key], rel=1e-9, abs=1e-12), key
        assert estimate.variance == pytest.approx(pins["variance"][key], rel=1e-9), key
    for key, curve in result.influence_curves.items():
        assert float(np.dot(curve, curve)) == pytest.approx(pins["ic_sum_sq"][key], rel=1e-9), key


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


def _whole_history(
    data: LongitudinalData, time: int, treatment: Any = None, *, include_current: bool = False
) -> np.ndarray:
    """:class:`HistoryRows`' design built whole, as the mechanisms built it before row sources."""
    return data.history_design(time, treatment=treatment, include_current=include_current)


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
    mode = {"whole": False}
    real = sequential.cross_fit_predictions

    def traced(*args: Any, **kwargs: Any) -> Any:
        designs = kwargs.get("predict_designs", {})
        if "observed_treatment" in "".join(map(str, designs)):
            # The second node's treatment cross-fit is the first with an arm range, so its
            # regimen designs are row sources (whole matrices under the materialising mutation).
            peaks["calls"] = peaks.get("calls", 0) + 1
            if peaks["calls"] == 2:
                sources = (HistoryRows, PlanRows)
                assert any(isinstance(d, sources) for d in designs.values()) or mode["whole"]
                peaks["node"] = tracemalloc.get_traced_memory()[0] - peaks["start"]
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
    # The old path: every regimen's whole design, built before the cross-fit.
    monkeypatch.setattr(sequential, "HistoryRows", _whole_history)
    mode["whole"] = True
    whole = run()
    # Live when the first node's cross-fit starts, in designs at the widest node: the fit's
    # own data (about one design, as the frame is mostly baseline columns) and the observed
    # design; materialised, one design per regimen besides.
    assert by_row < 3.0, (by_row, whole)
    assert whole - by_row > len(regimens) - 1, (by_row, whole)


# --- A policy node's arm designs (X137 part 4, audit finding X157-F6) -------------------------
#
# At a categorical policy node the outcome regression predicts every arm, and each arm's design
# is the node's own design with its trailing block (the current node's indicators) set to the
# arm.  ``_arm_designs`` hands those as PlanRows over the shared design; the oracle below is the
# whole ``outcome_design(..., arm=code)`` the node built before.


def _ipsi_panel(levels: int) -> Any:
    frame, _ = make_longitudinal(n=400, seed=0)
    if levels == 2:
        return frame
    changed = {}
    for column, step in (("A1", 5), ("A2", 7)):
        values = frame[column].to_numpy(dtype=float).copy()
        values[np.flatnonzero(~np.isnan(values))[::step]] = 2.0
        changed[column] = values
    return frame.assign(**changed)


def _ipsi_tilts(levels: int) -> list[Any]:
    from cleverly.interventions import Incremental

    if levels == 2:
        return [Incremental(1.0), Incremental(2.0)]
    return [Incremental({0.0: 2.0, 1.0: 4.0, 2.0: 1.0})]


def _ipsi_fit(levels: int) -> Any:
    from cleverly.longitudinal import IPSI

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return IPSI(
            _ipsi_tilts(levels),
            outcome_learner=LinearRegression(),
            pseudo_learner=LinearRegression(),
            treatment_learner=_logit(),
            censoring_learner=_logit(),
            n_folds=3,
            random_state=2,
        ).fit(
            _ipsi_panel(levels),
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def _whole_arm_designs(
    data: LongitudinalData, plan: Any, time: int, design: np.ndarray, levels: range
) -> dict[str, np.ndarray]:
    """The old path: every arm's whole design."""
    from cleverly.longitudinal.sequential import outcome_design

    return {f"arm_{code}": outcome_design(data, plan, time, arm=code) for code in levels}


@pytest.mark.parametrize("levels", [2, 3])
def test_a_policy_nodes_arm_rows_are_its_whole_arm_design(
    levels: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.longitudinal import sequential

    real = sequential._arm_designs
    checked: list[str] = []

    def oracle(
        data: LongitudinalData, plan: Any, time: int, design: np.ndarray, levels: range
    ) -> dict[str, Any]:
        designs = real(data, plan, time, design, levels)
        whole = _whole_arm_designs(data, plan, time, design, levels)
        rng = np.random.default_rng(time)
        for name, source in designs.items():
            assert isinstance(source, PlanRows), name
            for index in [*_indices(data.n), rng.random(data.n) < 0.5]:
                expected = whole[name] if index is None else whole[name][index]
                got = source.rows(index)
                assert _same(got, expected), (time, name)
                assert got.flags.c_contiguous == expected.flags.c_contiguous, (time, name)
            checked.append(name)
        return designs

    monkeypatch.setattr(sequential, "_arm_designs", oracle)
    _ipsi_fit(levels)
    # Both nodes are tilt nodes, every regimen's regression predicts each arm.
    assert {f"arm_{code}" for code in range(levels)} <= set(checked)


@pytest.mark.parametrize("levels", [2, 3])
def test_an_ipsi_fit_is_unchanged_when_each_arm_design_is_whole(
    levels: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.longitudinal import sequential

    by_row = _ipsi_fit(levels)
    monkeypatch.setattr(sequential, "_arm_designs", _whole_arm_designs)
    _same_result(by_row, _ipsi_fit(levels))


def test_an_arm_design_set_to_the_wrong_arm_moves_the_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """The control of the equivalence above: it sees an arm predicted at another arm's design."""
    from cleverly.longitudinal import sequential

    def swapped(
        data: LongitudinalData, plan: Any, time: int, design: np.ndarray, levels: range
    ) -> dict[str, np.ndarray]:
        whole = _whole_arm_designs(data, plan, time, design, levels)
        return {f"arm_{code}": whole[f"arm_{levels[-1 - code]}"] for code in levels}

    reference = _ipsi_fit(2)
    monkeypatch.setattr(sequential, "_arm_designs", swapped)
    with pytest.raises(AssertionError):
        _same_result(reference, _ipsi_fit(2))


def test_a_policy_node_holds_one_design_not_one_per_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.interventions import Incremental
    from cleverly.longitudinal import IPSI, sequential

    frame = _ipsi_panel(3)
    frame = frame.loc[np.repeat(np.arange(len(frame)), 50)].reset_index(drop=True)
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
    peaks: dict[str, float] = {}
    real = sequential.cross_fit_predictions

    def traced(*args: Any, **kwargs: Any) -> Any:
        designs = kwargs.get("predict_designs", {})
        if "arm_2" in designs and "node" not in peaks:
            # The first policy node's outcome regression, at entry: its arm designs are live.
            peaks["node"] = tracemalloc.get_traced_memory()[0] - peaks["start"]
            peaks["width"] = float(args[1].nbytes)
        return real(*args, **kwargs)

    def run() -> float:
        peaks.clear()
        gc.collect()
        tracemalloc.start()
        peaks["start"] = tracemalloc.get_traced_memory()[0]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                IPSI(
                    [Incremental({0.0: 2.0, 1.0: 4.0, 2.0: 1.0})],
                    outcome_learner=LinearRegression(),
                    pseudo_learner=LinearRegression(),
                    treatment_learner=_logit(),
                    censoring_learner=_logit(),
                    n_folds=2,
                    random_state=1,
                ).fit(frame, **roles)
        finally:
            tracemalloc.stop()
        return peaks["node"] / peaks["width"]

    monkeypatch.setattr(sequential, "cross_fit_predictions", traced)
    by_row = run()
    monkeypatch.setattr(sequential, "_arm_designs", _whole_arm_designs)
    whole = run()
    # Three arms: whole, the node holds three arm designs beside its own; the gap is those three.
    assert whole - by_row > 2.0, (by_row, whole)


def test_a_bootstrap_replicates_policy_nodes_match_whole_arm_designs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The frequency-weighted bootstrap replicate keeps each policy node's arm designs across
    # draws and reads a draw's distinct rows from them: by rows, every draw is the one the
    # whole arm designs give, bit for bit.
    from cleverly.learners import GLM
    from cleverly.longitudinal import estimator as longitudinal_estimator
    from cleverly.longitudinal import frequency
    from tests import discrete_law_longitudinal_horizon as law_
    from tests import longitudinal_horizon_plans as plans_

    horizon, levels = 3, 3
    frame = law_.draw(horizon, levels, 900, 11, law_.L_R)
    built: list[bool] = []
    original = longitudinal_estimator._SequentialEstimator._frequency_replicate

    def spy(self: Any, *args: Any, **kwargs: Any) -> Any:
        replicate = original(self, *args, **kwargs)
        built.append(replicate is not None)
        return replicate

    monkeypatch.setattr(longitudinal_estimator._SequentialEstimator, "_frequency_replicate", spy)

    def fit() -> Any:
        model = LTMLE(
            plans_.regimens(("low", "high", "respond", "mix"), horizon, levels),
            reference="low",
            g_bounds=(1e-8, 1.0),
            random_state=7,
            n_folds=1,
            n_bootstrap=4,
            outcome_learner=GLM(),
            pseudo_learner=GLM(),
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return model.fit(
                frame,
                **law_.roles(horizon, levels),
                **law_.probability_columns(horizon, levels),
            )

    rows = frequency._arm_designs
    nodes: list[int] = []

    def counted(data: LongitudinalData, plan: Any, time: int, *args: Any) -> Any:
        designs = rows(data, plan, time, *args)
        nodes.append(sum(isinstance(source, PlanRows) for source in designs.values()))
        return designs

    monkeypatch.setattr(frequency, "_arm_designs", counted)
    by_row = fit()
    monkeypatch.setattr(frequency, "_arm_designs", _whole_arm_designs)
    whole = fit()
    assert built == [True, True], "the fit took the materialized refit"
    assert nodes and all(count == levels for count in nodes), nodes
    assert set(by_row.bootstrap.draws) == set(whole.bootstrap.draws)
    for name, draws in by_row.bootstrap.draws.items():
        assert np.array_equal(draws, whole.bootstrap.draws[name], equal_nan=True), name


def test_the_stacked_order_is_numpys() -> None:
    """``_hstack_order`` reads the layout ``np.hstack`` gives, on every mix of shapes and orders.

    A whole history design filled block by block takes this order, so a learner fitted on it
    sums in the same order as on the stacked design; a wrong reading changes last digits.
    """
    import itertools

    def block(n: int, k: int, order: str, view: bool) -> np.ndarray:
        base = np.ones((n, k + 2 * view), order=order)  # type: ignore[call-overload]
        return base[:, 1 : 1 + k] if view else base

    kinds = [(k, o, v) for k in (0, 1, 2, 3) for o in "CF" for v in (False, True)]
    for n in (1, 2, 5):
        for size in (1, 2, 3):
            for combo in itertools.product(kinds, repeat=size):
                blocks = [block(n, *kind) for kind in combo]
                stacked = np.hstack(blocks)
                if stacked.flags.c_contiguous and stacked.flags.f_contiguous:
                    continue
                order = data_module._hstack_order([(b.shape, b.strides) for b in blocks])
                assert (order == "F") == bool(stacked.flags.f_contiguous), (n, combo)
