"""The memory model and budget of the continuous-time engine (``survival/_memory.py``).

The engine walks blocks of units and keeps as many blocks between passes as the budget holds.
The model predicts each phase's peak: the nuisance fits, the initial pass, the walk, the final
pass with the off-grid diagnostic, and the estimates with the band.  The prediction must bound
what each phase holds and stay close to it where it binds.  The tests measure the
``tracemalloc`` peak (NumPy reports its data buffers to it) of each phase of a fit whose data
are built outside the window, on fixtures whose walk accepts at least two steps.  The mutation
controls drop one term from a phase's prediction, which must then fall below the measurement.
"""

from __future__ import annotations

import contextlib
import dataclasses
import tracemalloc
import warnings
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import CausalStudy, RegimeContrast, TimeToEvent
from cleverly.exceptions import CleverlyError, MethodConfigurationError
from cleverly.survival import (
    ContinuousSurvivalTMLE,
    CoxHazard,
    _chunked,
    _memory,
    _targeting,
    engine,
)
from cleverly.survival._targeting import predictable_rows
from cleverly.survival.data import ContinuousSurvivalData
from cleverly.survival.diagnostics import continuous_truncation_curve
from cleverly.validation import refute

#: Prediction over measurement may not exceed this where a phase binds (comparison plan, 5).
TIGHTNESS = 1.10
N = 2_000


def _law(n: int, causes: int, seed: int = 1, covariates: int = 1) -> tuple[np.ndarray, ...]:
    """Exponential causes and censoring, as the scaling assessment's fixture, with ``causes``."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, covariates))
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(-0.3 * w[:, 0])))
    times = [rng.exponential(1.0 / np.exp(-1.0 + 0.3 * w[:, 0] - 0.4 * a)) for _ in range(causes)]
    censor = rng.exponential(1.0 / 0.15, n)
    t = np.minimum.reduce([*times, censor])
    d = np.zeros(n, dtype=int)
    for j, tj in enumerate(times):
        d[tj == t] = j + 1
    return t, d, a, w


def _data(n: int, causes: int, seed: int = 1, covariates: int = 1) -> ContinuousSurvivalData:
    t, d, a, w = _law(n, causes, seed, covariates)
    names = ("t", "d", "a", *[f"w{k}" for k in range(covariates)])
    return ContinuousSurvivalData(t, d, a, w, names, None, "pandas")


def _estimator(horizons: tuple[float, ...] = (1.0, 2.0), **extra: Any) -> ContinuousSurvivalTMLE:
    settings: dict[str, Any] = {
        "cross_fit": False,
        "n_folds": 3,
        "learner_folds": 3,
        "random_state": 0,
        # A large first step and a tight cutoff, so every walk accepts two steps and halves.
        "step_size": 0.3,
        "tol": 1e-3,
    }
    settings.update(extra)
    return ContinuousSurvivalTMLE(horizons, **settings)


def _quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


@dataclass
class Measured:
    """The traced peak and the prediction of each phase of one fit, with the walk's sizes."""

    peaks: dict[str, int]
    predicted: dict[str, int]
    shape: dict[str, Any]
    block: int
    blocks: int
    resident: int
    result: Any
    #: Traced bytes, over the fit's start, held when the nuisance fits begin: the data the fit
    #: builds first (its design, times, folds), which the prediction counts among its fixed
    #: arrays rather than its nuisance term.
    inputs: int = 0


#: The prediction's phase that bounds each measured window.
WINDOWS = {
    "nuisance": "nuisance",
    "initial": "initial",
    "walk": "walk",
    "final": "off_grid",
    "estimates": "band",
}


def _windows(measured: Measured) -> list[tuple[str, str]]:
    """The windows a fit opened, with their phases."""
    return [(window, phase) for window, phase in WINDOWS.items() if window in measured.peaks]


def _measure(
    estimator: ContinuousSurvivalTMLE,
    data: Any,
    *,
    resident: float | None = None,
) -> Measured:
    """Fit once and trace each phase's peak; ``resident`` forces the share of blocks kept."""
    peaks: dict[str, int] = {}
    windows: list[str] = []
    base = [0]
    seen: dict[str, Any] = {}

    def fold() -> None:
        value = tracemalloc.get_traced_memory()[1] - base[0]
        for window in windows:
            peaks[window] = max(peaks.get(window, 0), value)
        tracemalloc.reset_peak()

    def switch(close: str | None, open_: str | None) -> None:
        fold()
        if close in windows:
            windows.remove(close)
        if open_ is not None:
            windows.append(open_)

    initial = engine.ContinuousSurvivalTMLE._initial

    def traced_initial(self: Any, data: Any, seed: int, **kwargs: Any) -> Any:
        switch(None, "nuisance")
        try:
            return initial(self, data, seed, **kwargs)
        finally:
            switch("nuisance", None)
            switch("initial", None)

    hazards = engine.InitialHazards

    def traced_hazards(causes: Any, censoring: Any) -> Any:
        switch("nuisance", "initial")
        return hazards(causes, censoring)

    run_walk = _chunked.run_walk

    # The wrappers name each keyword the engine passes rather than unpacking **kwargs: an
    # unpacking call keeps its arguments on the caller's stack for the whole call.
    def traced_walk(
        plan: Any,
        *,
        cutoff: float,
        norm: Any,
        step: float,
        max_steps: int,
        tilt: Any,
        resident: int | None,
        final: Any,
        n_jobs: int,
        own_floor: Any,
    ) -> Any:
        kept = resident if forced is None else round(forced * len(plan.bounds))
        rows = sum(hi - lo for lo, hi in plan.bounds[:kept])
        seen.update(shape=plan.shape, block=plan.bounds[0][1], blocks=len(plan.bounds))
        seen["resident"] = kept
        seen["predicted"] = _memory.peak_bytes(
            **plan.shape, resident_rows=rows, resident_blocks=kept
        ).phases

        def traced_final(k: int, lo: int, hi: int, state: Any) -> Any:
            if "walk" in windows:
                switch("walk", "final")
            return final(k, lo, hi, state)

        switch(None, "walk")
        try:
            return run_walk(
                plan,
                cutoff=cutoff,
                norm=norm,
                step=step,
                max_steps=max_steps,
                tilt=tilt,
                resident=kept,
                final=traced_final if final is not None else None,
                n_jobs=n_jobs,
                own_floor=own_floor,
            )
        finally:
            switch("walk", None)
            switch("final", None)

    build = engine.build_estimates

    def traced_build(*args: Any, **kwargs: Any) -> Any:
        switch(None, "estimates")
        try:
            return build(*args, **kwargs)
        finally:
            switch("estimates", None)

    fits = engine.for_blocks

    def traced_fits(
        count: int, work: Any, commit: Any, n_jobs: int = 1, *, batch: int | None = None
    ) -> Any:
        seen.setdefault("inputs", tracemalloc.get_traced_memory()[0] - base[0])
        return fits(count, work, commit, n_jobs, batch=batch)

    # A fit on every few rows first: the one-time allocations a process makes during its first
    # fit (lazy imports, module caches) persist, and are no phase's working memory.  The slice
    # only warms the code; a refusal on it (a stratum or arm the slice misses) changes nothing.
    rows = slice(None, None, max(1, data.time.shape[0] // 400))
    with contextlib.suppress(CleverlyError):
        _quiet(
            lambda: estimator.fit_data(
                dataclasses.replace(
                    data,
                    time=data.time[rows],
                    event=data.event[rows],
                    treatment=data.treatment[rows],
                    baseline=data.baseline[rows],
                )
            )
        )
    forced = resident
    started = not tracemalloc.is_tracing()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(engine.ContinuousSurvivalTMLE, "_initial", traced_initial)
        patch.setattr(engine, "InitialHazards", traced_hazards)
        patch.setattr(_chunked, "run_walk", traced_walk)
        patch.setattr(engine, "build_estimates", traced_build)
        patch.setattr(engine, "for_blocks", traced_fits)
        if started:
            tracemalloc.start()
        try:
            base[0] = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
            result = _quiet(lambda: estimator.fit_data(data))
            fold()
        finally:
            if started:
                tracemalloc.stop()
    return Measured(
        peaks,
        seen["predicted"],
        seen["shape"],
        seen["block"],
        seen["blocks"],
        seen["resident"],
        result,
        seen.get("inputs", 0),
    )


def _terms(measured: Measured) -> dict[str, int]:
    """One term of each phase's prediction, larger than the prediction's slack there."""
    shape, c = measured.shape, measured.block
    n, J, M, G = shape["n"], shape["causes"], shape["times"], shape["kept"]
    flags = {"factual": shape["factual_tilt"], "restricted": shape["restricted"]}
    resident = _memory.slot_bytes(min(measured.resident * c, n), J, G)
    spread = 8 * n * 2 * J * _memory.OFF_GRID
    if shape["switched"]:
        # The switched variance's predictable variation: its buffer of targeted jumps on the
        # walk's grid, (2, J, b, G), with b sized by the full grid, which outweighs the spread.
        spread = max(spread, 16 * J * min(n, predictable_rows(J, shape["rows"], M)) * G)
    return {
        # The widest Cox fit's (n_train, d) design arrays.
        "nuisance": _memory.COX_FIT * shape["train_size"] * shape["design_width"],
        # One block's working arrays on the full grid: its jumps, combined jump and survival.
        "initial": 16 * J * c * M + 48 * c * M + 2 * J * c * M,
        # The kept blocks, or with none kept one block's state and a trial's arrays.
        "walk": resident
        if measured.resident
        else _memory.slot_bytes(c, J, G) + _memory._trial(c, J, M, G, **flags),
        # The kept blocks, or with none kept the off-grid diagnostic's (n, 2J x 100) spread or
        # the predictable variation's buffer.
        "final": resident if measured.resident else spread,
    }


FIXTURES: dict[str, tuple[int, dict[str, Any], float | None]] = {
    "one cause, every block kept": (1, {}, 1.0),
    "one cause, no block kept": (1, {}, 0.0),
    "three causes, half the blocks kept": (3, {}, 0.5),
    "restricted mean, cross-fitted, no block kept": (
        1,
        {"cross_fit": True, "restricted_horizons": (2.0,)},
        0.0,
    ),
    "factual tilt, half the blocks kept": (2, {"tilt": "factual"}, 0.5),
    "two causes, influence-curve variance, no block kept": (
        2,
        {"variance": "influence_curve"},
        0.0,
    ),
    # Four weight rows of each cause: the predictable moment's covariates grow with J J Q. A
    # tighter cutoff keeps a trial after an acceptance on the window's fits (Fix-21), where
    # the default one stops after one step.
    "two causes, two restricted means, factual, every block kept": (
        2,
        {"restricted_horizons": (1.5, 2.0), "tilt": "factual", "tol": 3e-4},
        1.0,
    ),
    "three causes, restricted mean, cross-fitted, no block kept": (
        3,
        {"cross_fit": True, "restricted_horizons": (2.0,)},
        0.0,
    ),
    # The library's default ten folds: thirty fitted models' baselines stay through every phase.
    "three causes, ten folds, no block kept": (3, {"cross_fit": True, "n_folds": 10}, 0.0),
}


@pytest.fixture(autouse=True)
def _small_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Blocks of a few MB, so a 2,000-unit fit spans many and its walk phase binds."""
    monkeypatch.setattr(_chunked, "CHUNK_CELLS", 2**17)


@pytest.mark.parametrize("name", list(FIXTURES))
def test_each_phase_stays_below_its_prediction_and_the_walk_within_ten_percent(
    name: str,
) -> None:
    causes, extra, resident = FIXTURES[name]
    measured = _measure(_estimator(**extra), _data(N, causes), resident=resident)
    assert measured.result.record.steps >= 2, "the fixture must run a trial after an acceptance"
    assert measured.blocks >= 4
    assert measured.resident == round((resident or 0.0) * measured.blocks)
    for window, phase in _windows(measured):
        assert measured.peaks[window] <= measured.predicted[phase], window
    # The walk and the final pass bind; each prediction stays within ten percent of its peak.
    for window in ("walk", "final"):
        assert measured.predicted[WINDOWS[window]] <= TIGHTNESS * measured.peaks[window], window
    # Mutation controls: without one term that each phase holds, its prediction misses it.
    terms = _terms(measured)
    assert measured.predicted["walk"] - terms["walk"] < measured.peaks["walk"]
    assert measured.predicted["off_grid"] - terms["final"] < measured.peaks["final"]
    assert measured.predicted["initial"] - terms["initial"] < measured.peaks["initial"]


@pytest.mark.parametrize("resident", [0.0, 1.0])
def test_each_phase_stays_below_its_prediction_on_threads(resident: float) -> None:
    """C2c: each thread holds a block's working arrays, and finished off-grid rows wait."""
    data = _data(N, 2)
    measured = _measure(_estimator(n_jobs=4), data, resident=resident)
    assert measured.shape["n_jobs"] == 4
    assert measured.blocks >= 8
    for window, phase in WINDOWS.items():
        assert measured.peaks[window] <= measured.predicted[phase], window
    # The threads' arrays are counted: one thread's prediction is smaller.
    single = _memory.peak_bytes(
        **{**measured.shape, "n_jobs": 1},
        resident_rows=min(measured.resident * measured.block, N),
        resident_blocks=measured.resident,
    ).phases
    for phase in ("walk", "off_grid"):
        assert single[phase] < measured.predicted[phase], phase
    # The initial check runs on one thread.
    assert single["initial"] == measured.predicted["initial"]


@pytest.mark.parametrize(
    ("covariates", "terms", "causes", "extra"),
    [
        (1, "treatment", 1, {"cross_fit": False}),
        (1, "main", 1, {"cross_fit": False}),
        (8, "interaction", 1, {"cross_fit": False}),
        (60, "interaction", 1, {"cross_fit": False}),
        (20, "interaction", 1, {"cross_fit": True}),
        # The library's default folds with several causes: thirty fitted models' baselines.
        (1, "treatment", 3, {"cross_fit": True, "n_folds": 10}),
    ],
)
def test_the_nuisance_phase_bounds_wide_cox_fits(
    covariates: int, terms: str, causes: int, extra: dict[str, Any]
) -> None:
    """DR1, R7, X139: the Cox fits, the treatment selection and the hazards' scales.

    What the nuisance window allocates beyond the data the fit builds first is bounded by the
    nuisance term and the fitted models it keeps, and the term is within half of it once the
    Cox design dominates and the window to the last target time holds most of follow-up (the
    fits read only that window, Fix-21).
    """
    data = _data(N, causes, covariates=covariates)
    library = [CoxHazard(terms)]  # type: ignore[arg-type]
    # The hazards are fitted on the window up to the last target time (Fix-21). Where the Cox
    # design dominates, a last target of 4.0 keeps about 85% of follow-up in every fit, so the
    # design's growth still reads against the term as it did on all follow-up.
    horizons = (1.0, 4.0) if covariates >= 20 else (1.0, 2.0)
    estimator = _estimator(horizons, hazard_library=library, censoring_library=library, **extra)
    measured = _measure(estimator, data, resident=0.0)
    shape = measured.shape
    assert measured.result.record.steps >= 1
    peak, predicted = measured.peaks["nuisance"], measured.predicted["nuisance"]
    assert peak <= predicted
    term = _memory.nuisance_bytes(
        train_size=shape["train_size"],
        covariates=shape["covariates"],
        design_width=shape["design_width"],
        jobs=1,
        units=shape["n"],
        causes=shape["causes"],
    )
    fitted = _memory.fitted_hazards_bytes(
        folds=shape["folds"],
        causes=shape["causes"],
        times=shape["times"],
        train_size=shape["train_size"],
    )
    budget = term + fitted
    grown = peak - measured.inputs
    assert measured.inputs > 0
    assert grown <= budget
    # Mutation control: without the fitted models' baselines the ten-fold, three-cause fit
    # outgrows the term.
    if shape["folds"] * (shape["causes"] + 1) >= 30:
        assert term < grown
    if covariates >= 20:
        # The Cox design dominates; at narrower designs the per-row vectors, counted at their
        # largest, take the slack.  The fitted models' baselines are all held only at the
        # phase's end, after its peak, so the tightness reads the jobs' term.  X171-F8 streams
        # the Cox event-time means (``cox._zbar_blocks``), so the fit no longer holds its
        # (events, d) mean array: the growth fell from 8,225,007 to 7,302,708 bytes at 60
        # covariates and from 2,118,009 to 1,919,088 cross-fitted at 20 (term 10,208,000 and
        # 2,582,560; ratios 1.24 and 1.22 before, 1.40 and 1.35 after).  The shared term is left
        # as it was, a safe bound for every engine that uses it, and the tightness widens to 1.5.
        assert term <= 1.5 * grown
        # Mutation controls: without the Cox fit's (n, d) design arrays the term misses what
        # the window grew by, and the (n, d, d) arrays the guard modelled before X139
        # overshoot it many times.
        assert budget - _terms(measured)["nuisance"] < grown
        quadratic = 3 * 8 * shape["train_size"] * shape["design_width"] ** 2
        assert quadratic > 4 * grown
    else:
        # A narrow design, where the per-row vectors of the Cox fit dominate: the term stays
        # within 2.5 times the growth.  The growth of the one-covariate treatment fit depends on
        # what the process already holds: 303,000 bytes in a fresh 3.13 process, 297,465 after
        # the rest of this module, and 278,967 on a 3.11 CI worker (term 640,000, ratios 2.11,
        # 2.15 and 2.29), so the earlier 2.25 failed on worker state alone.  A control that the
        # budget misses the growth without those vectors held on all follow-up by 4 to 11 kB
        # (306,880 < 317,999 and 370,880 < 374,879 bytes); on the window (Fix-21) the fits grow
        # less (305,051 and 332,369), so the budget without the vectors covers the growth and no
        # fixture here separates them.  The baselines' control above stays; narrow designs have no witness
        # for the vectors term.
        assert term <= 2.5 * grown


@pytest.mark.parametrize(("n", "covariates"), [(20_000, 100), (5_000, 300)])
def test_wide_default_fits_are_not_refused_far_before_their_need(n: int, covariates: int) -> None:
    """X139: the default library at these sizes needs a few GiB and fits a 13 GiB budget.

    The guard modelled three ``(n, d, d)`` arrays per Cox fit, which predicted 16 to 37 GiB here
    and refused the fit (mutation control). The prediction is computed alone, without a fit.
    """
    folds = np.arange(n) % 10
    times = n // 2
    weights = np.zeros((1, times))
    weights[0, -1] = 1.0
    shape = ContinuousSurvivalTMLE([1.0])._memory_shape(n, 1, times, weights, covariates, folds)
    budget = 13 * 2**30
    estimate = _memory.peak_bytes(**shape)
    assert estimate.bytes <= budget
    _memory.check_memory(estimate, budget)
    d = shape["design_width"]
    assert d == 2 * covariates + 1
    old = (
        estimate.phases["nuisance"]
        - _memory.nuisance_bytes(
            train_size=shape["train_size"],
            covariates=covariates,
            design_width=d,
            jobs=min(shape["n_jobs"], shape["folds"] * 3),
            units=n,
            causes=1,
        )
        + 3 * 8 * shape["train_size"] * d**2
    )
    assert old > budget


def test_the_record_s_readers_are_counted_at_many_target_times() -> None:
    """The ``(J, n, K)`` risks and per-unit curves the censored PIT reads, at 24 target times.

    At two target times ``FIXED`` absorbs them.  Here they outweigh the final pass's slack, so
    the prediction without :func:`~cleverly.survival._memory.record_readers` (mutation control)
    falls below the measured peak, while the prediction with it bounds every phase.
    """
    horizons = tuple(float(t) for t in np.round(np.linspace(0.1, 2.0, 24), 3))
    estimator = _estimator(horizons, variance="influence_curve")
    measured = _measure(estimator, _data(4_000, 2), resident=0.0)
    assert measured.result.record.risk_at_targets.shape == (2, 4_000, 24)
    assert measured.result.record.steps >= 2
    for window, phase in _windows(measured):
        assert measured.peaks[window] <= measured.predicted[phase], window
    readers = _memory.record_readers(4_000, 2, measured.shape["rows"])
    assert readers == 8 * 4_000 * (2 * 24 + 3)
    assert measured.predicted["off_grid"] - readers < measured.peaks["final"]


def test_the_exact_overflow_check_stays_within_the_walk_s_prediction(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Heavy censoring drops most times; huge steps send the exact check over many units."""
    monkeypatch.setattr(_chunked, "CHUNK_CELLS", 2**15)
    checked = [0]
    overflow = engine._FitPlan.overflow

    def counted(self: Any, k: int, units: Any, state: Any, v: Any, step: float) -> Any:
        checked[0] += len(units)
        return overflow(self, k, units, state, v, step)

    monkeypatch.setattr(engine._FitPlan, "overflow", counted)
    t, d, a, w = _law(N, 1)
    censor = np.random.default_rng(7).exponential(0.4, N)
    d = np.where(censor < t, 0, d)
    t = np.minimum(t, censor)
    data = ContinuousSurvivalData(t, d, a, w, ("t", "d", "a", "w0"), None, "pandas")
    measured = _measure(_estimator(step_size=3000.0), data, resident=0.0)
    assert measured.shape["kept"] < measured.shape["times"] / 3
    assert checked[0] > 100, "the fixture must run the exact check"
    assert measured.peaks["walk"] <= measured.predicted["walk"]


def test_a_stratified_learner_s_cell_tables_are_counted() -> None:
    """DR16: a stratum column of 40 levels, cross-fitted, at 4,000 units: each fold keeps its tables."""
    from cleverly.survival import StratifiedNelsonAalen

    t, d, a, _ = _law(4_000, 1)
    # Levels drawn uniformly, so every training fold sees every level.
    w = np.random.default_rng(3).integers(0, 40, size=(4_000, 1)).astype(float)
    data = ContinuousSurvivalData(t, d, a, w, ("t", "d", "a", "w0"), None, "pandas")
    library = [StratifiedNelsonAalen((1,))]
    estimator = _estimator(
        cross_fit=True, hazard_library=library, censoring_library=library, step_size=0.1
    )
    measured = _measure(estimator, data, resident=0.0)
    assert len(np.unique(w)) == 40 and measured.block >= 40
    for window, phase in _windows(measured):
        assert measured.peaks[window] <= measured.predicted[phase], window


def test_the_traced_peak_grows_with_n_not_with_n_times_the_grid(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """DR17: with no block kept, doubling n about doubles the peak (the dense walk's is 4x).

    The default switched variance, with its predictable variation's buffer held to a few MB as
    the walk's blocks are, so that at these sizes it holds fewer units than ``n`` (a buffer of
    every unit grows as ``n M``). The record's per-pair censoring steps (X132 plan C 2.2) are
    taken out: they grow as ``n M`` only up to ``PAIR_CAP`` pairs, a fixed 80 MB, and the
    record's own size is pinned by the memory model's ``censoring_steps_bytes``.
    """
    monkeypatch.setattr(_targeting, "_PV_BLOCK_CELLS", 2**17)
    peaks = []
    for n in (1_000, 2_000):
        measured = _measure(_estimator(), _data(n, 1), resident=0.0)
        assert measured.blocks >= 4
        assert measured.shape["switched"]
        J, Q, M = (measured.shape[key] for key in ("causes", "rows", "times"))
        assert predictable_rows(J, Q, M) < measured.block < n
        for window, phase in _windows(measured):
            assert measured.peaks[window] <= measured.predicted[phase], window
        omega = measured.result.record.censoring_steps.omega
        assert omega is not None and omega.size > 0
        peaks.append(max(measured.peaks.values()) - omega.nbytes)
    assert peaks[1] <= 2.5 * peaks[0]


def test_the_guard_reads_the_full_grid_with_no_block_kept() -> None:
    """The check runs before any fit, from M and the walk with nothing resident."""
    shape = {
        "n": 4_000,
        "causes": 2,
        "times": 3_000,
        "rows": 2,
        "covariates": 3,
        "train_size": 4_000,
        "design_width": 4,
        "simultaneous": False,
        "n_multiplier": 1_000,
        "switched": True,
    }
    full = _memory.peak_bytes(**shape)
    reduced = _memory.peak_bytes(**shape, kept=1_000)
    kept = _memory.peak_bytes(**shape, kept=1_000, resident_rows=4_000, resident_blocks=10**6)
    assert reduced.bytes <= full.bytes <= kept.bytes


@pytest.mark.parametrize("margin", [None, 1.0])
def test_kept_blocks_leave_the_allocator_margin_within_an_explicit_budget(
    margin: float | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """R-2.2g: the kept blocks are as many as keep the walk's prediction times the margin
    within the budget; without the margin (mutation control) they overrun it."""
    shape = {
        "n": 4_000,
        "causes": 2,
        "times": 3_000,
        "rows": 2,
        "covariates": 3,
        "train_size": 4_000,
        "design_width": 4,
        "simultaneous": False,
        "n_multiplier": 1_000,
        "kept": 2_000,
        "switched": True,
    }
    from cleverly.survival._chunked import blocks, chunk_size

    bounds = blocks(4_000, chunk_size(4_000, 2, 3_000))

    def need(count: int) -> int:
        rows = sum(hi - lo for lo, hi in bounds[:count])
        phases = _memory.peak_bytes(**shape, resident_rows=rows, resident_blocks=count).phases
        return max(phases["walk"], phases["off_grid"])

    budget = int(_memory.ALLOCATOR_MARGIN * need(len(bounds) // 2))
    if margin is not None:
        monkeypatch.setattr(_memory, "ALLOCATOR_MARGIN", margin)
    count = _memory.resident_count(shape, bounds, budget)
    assert 0 < count < len(bounds)
    within = 1.15 * need(count) <= budget
    assert within is (margin is None)
    if margin is None:
        assert 1.15 * need(count + 1) > budget


def test_a_truncation_curve_holds_about_what_its_fit_holds() -> None:
    data = _data(1_000, 1)
    # The curve's walks keep the blocks the fit's did, under the same default budget.
    measured = _measure(_estimator(), data)
    result = measured.result
    with _traced() as peak:
        frame = _quiet(lambda: continuous_truncation_curve(result, bounds=(0.01, 0.02, 0.05)))
    assert len(set(frame["bound"])) >= 3
    # Its walks are the fit's; beside them it holds only its rows and each floor's estimates.
    assert peak[0] <= 1.01 * max(measured.predicted.values())


@contextmanager
def _traced() -> Iterator[list[int]]:
    """Yield a one-element list that holds the traced peak above the start, on exit."""
    started = not tracemalloc.is_tracing()
    if started:
        tracemalloc.start()
    out: list[int] = []
    start = tracemalloc.get_traced_memory()[0]
    tracemalloc.reset_peak()
    try:
        yield out
    finally:
        out.append(tracemalloc.get_traced_memory()[1] - start)
        if started:
            tracemalloc.stop()


def _small() -> ContinuousSurvivalData:
    return _data(300, 1)


def _refused_prediction(data: ContinuousSurvivalData | None = None, **extra: Any) -> int:
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        _estimator(max_memory_bytes=1, **extra).fit_data(_small() if data is None else data)
    assert caught.value.predicted is not None
    return caught.value.predicted


def test_the_budget_refuses_one_byte_below_the_prediction_and_fits_at_it() -> None:
    predicted = _refused_prediction()
    with pytest.raises(MethodConfigurationError) as caught:
        _estimator(max_memory_bytes=predicted - 1).fit_data(_small())
    text = str(caught.value)
    for part in (
        "300 units",
        "1 cause(s)",
        "M = ",
        "max_memory_bytes=",
        "Nothing was fitted",
        "keeps no block between passes",
        "No budget lowers that with these settings",
    ):
        assert part in text
    for budget in (predicted, predicted + 1):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert _estimator(max_memory_bytes=budget).fit_data(_small())


def test_a_refusal_names_the_phase_and_the_lower_memory_variance() -> None:
    """S4-2: the switched variance's final pass binds; the refusal names it and the way out.

    Two causes, whose predictable moment grows with J J Q, so the variation's buffer binds
    beside one block's working arrays.
    """
    data = _data(300, 2)
    switched = _refused_prediction(data)
    plain = _refused_prediction(data, variance="influence_curve")
    assert plain < switched
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        _estimator(max_memory_bytes=switched - 1).fit_data(data)
    text = str(caught.value)
    assert (
        "in the final pass (the off-grid diagnostic and the switched variance's predictable "
        in (text)
    )
    assert (
        f'With variance="influence_curve" the fit needs less, a predicted {_memory._gib(plain)}'
        in text
    )
    # The influence-curve variance fits within the budget the switched one is refused at, and
    # its own refusal names neither the variation nor itself.
    assert _quiet(
        lambda: _estimator(max_memory_bytes=switched - 1, variance="influence_curve").fit_data(data)
    )
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        _estimator(max_memory_bytes=plain - 1, variance="influence_curve").fit_data(data)
    text = str(caught.value)
    assert "predictable variation" not in text and "influence_curve" not in text


class _Spy(CoxHazard):
    """A Cox learner that fails the test if it is ever fitted."""

    def fit(self, X: Any, time: Any, event: Any) -> Any:
        raise AssertionError("a refused request fitted a nuisance")


def test_a_refusal_fits_no_nuisance() -> None:
    with pytest.raises(_memory.ContinuousSurvivalMemoryError):
        _estimator(
            max_memory_bytes=1, hazard_library=[_Spy()], censoring_library=[_Spy()]
        ).fit_data(_small())


def test_the_default_budget_reads_the_available_memory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_memory, "available_memory", lambda: 1)
    with pytest.raises(_memory.ContinuousSurvivalMemoryError, match="the memory available"):
        _estimator().fit_data(_small())
    # An explicit budget overrides a low reading...
    assert _quiet(lambda: _estimator(max_memory_bytes=2**62).fit_data(_small()))
    # ...and a platform that reports nothing is not checked.
    monkeypatch.setattr(_memory, "available_memory", lambda: None)
    assert _quiet(lambda: _estimator().fit_data(_small()))
    # An explicit budget below the prediction refuses even with plenty available.
    monkeypatch.setattr(_memory, "available_memory", lambda: 2**62)
    with pytest.raises(_memory.ContinuousSurvivalMemoryError, match=r"max_memory_bytes=1\b"):
        _estimator(max_memory_bytes=1).fit_data(_small())


@pytest.mark.parametrize("value", [0, -1, 1.5, True, "1"])
def test_the_budget_is_a_positive_integer(value: Any) -> None:
    with pytest.raises(MethodConfigurationError, match="max_memory_bytes"):
        _estimator(max_memory_bytes=value)


def test_the_budget_changes_no_result(monkeypatch: pytest.MonkeyPatch) -> None:
    """DR17: every block kept or none, the same record, warnings and frame."""
    monkeypatch.setattr(_chunked, "CHUNK_CELLS", 2**17)
    data = _data(N, 1)
    runs = []
    for budget in (None, 2**62):
        with pytest.MonkeyPatch.context() as patch:
            if budget is None:
                # The smallest budget the guard accepts keeps no block.
                patch.setattr(engine, "resident_blocks", lambda plan, budget: 0)
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                result = _estimator(max_memory_bytes=2**62).fit_data(data)
        runs.append((result, [(type(w.message), str(w.message)) for w in caught]))
    (plain, plain_warnings), (budgeted, budgeted_warnings) = runs
    assert plain.record.steps >= 2
    assert plain_warnings == budgeted_warnings
    assert plain.to_frame().equals(budgeted.to_frame())
    for name, estimate in plain.estimates.items():
        other = budgeted.estimates[name]
        assert (estimate.psi, estimate.std_error) == (other.psi, other.std_error)
    for field in (
        "standardized_score",
        "steps",
        "halvings",
        "initial_psi",
        "bounded_share",
        "last_time_floor_share",
        "frozen_share",
        "off_grid_share",
    ):
        assert getattr(plain.record, field) == getattr(budgeted.record, field)


def test_the_copied_constants_match_their_sources() -> None:
    from cleverly.inference import multiplier

    assert engine.OFF_GRID_TIMES == _memory.OFF_GRID
    assert 2 * multiplier._BLOCK_BYTES == _memory.BAND_BUFFER
    # A block's state: jumps, survival, incidences and the problem's arrays, per (unit, time).
    assert _memory.slot_bytes(1, 1, 1) == 66


def test_every_replay_reads_the_fit_s_budget() -> None:
    result = _quiet(lambda: _estimator(max_memory_bytes=2**62).fit_data(_small()))
    assert result.estimator.max_memory_bytes == 2**62
    refit = _quiet(lambda: result.estimator.refit(result.data, random_state=0))
    assert refit.estimator.max_memory_bytes == 2**62
    # A stored budget too small for the data reaches each replay.
    result.estimator.max_memory_bytes = 1
    with pytest.raises(_memory.ContinuousSurvivalMemoryError):
        result.estimator.refit(result.data, random_state=0)
    with pytest.raises(_memory.ContinuousSurvivalMemoryError):
        continuous_truncation_curve(result)
    with pytest.raises(_memory.ContinuousSurvivalMemoryError):
        refute(result, estimand="ate_regimen[1 vs 0 @ t=1]", tests=("placebo",), n_replicates=2)


def _frame(n: int = 300) -> pd.DataFrame:
    t, d, a, w = _law(n, 1)
    return pd.DataFrame({"time": t, "event": d, "Z": a, "W": w[:, 0]})


def _effect() -> Any:
    study = CausalStudy(
        _frame(),
        design=TimeToEvent(
            time="time", event="event", treatment="Z", baseline=["W"], grid="continuous"
        ),
    )
    return study, study.identify(RegimeContrast({"t": 1, "c": 0}, reference="c", horizons=[1, 2]))


def test_a_study_takes_the_budget_and_names_it_in_the_refusal(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A study reaches the budget as ``max_memory_bytes=``; it never changes the result."""
    _, effect = _effect()
    settings = {"random_state": 0, "cross_fit": False, "n_multiplier": 500}
    fitted = _quiet(lambda: effect.estimate(**settings))
    budgeted = _quiet(lambda: effect.estimate(**settings, max_memory_bytes=2**62))
    assert list(budgeted.estimates) == list(fitted.estimates)
    for name, estimate in fitted.estimates.items():
        other = budgeted.estimates[name]
        assert (estimate.psi, estimate.std_error) == (other.psi, other.std_error)
    assert fitted.simultaneous.bands == budgeted.simultaneous.bands
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        effect.estimate(**settings, max_memory_bytes=1)
    text = str(caught.value)
    assert "max_memory_bytes=1" in text
    assert "keyword of estimate() or a field of Runtime on a study" in text
    monkeypatch.setattr(_memory, "available_memory", lambda: 1)
    with pytest.raises(_memory.ContinuousSurvivalMemoryError) as caught:
        effect.estimate(**settings)
    assert "the memory available now" in str(caught.value)


def test_an_unrelated_study_refusal_keeps_its_text() -> None:
    _, effect = _effect()
    with pytest.raises(MethodConfigurationError) as caught:
        effect.estimate(q_bounds=(0.1, 0.9))
    assert not isinstance(caught.value, _memory.ContinuousSurvivalMemoryError)
    assert "max_memory_bytes" not in str(caught.value)
