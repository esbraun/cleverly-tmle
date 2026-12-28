"""What ``rank_exposures`` holds on to, with and without kept fits.

The two settings report the same numbers, the same summary and the same warnings; only what the
result holds on to differs. Without kept fits no candidate's data or fit outlives its turn, so
memory does not grow with the number of candidates. With them, the run keeps each covariate
column once and each fit without its design, and ``fits[name]`` rebuilds that one design on
read, so memory grows linearly in the number of candidates and no composed assessment holds
more than one rebuilt design at a time.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import gc
import importlib
import pickle
import re
import tracemalloc
import types
import warnings
import weakref
from collections.abc import Callable, Iterator, Mapping
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import _exposure_ranking_assessment as composer
from cleverly import assessment, rank_exposures
from cleverly import exposure_ranking as ranking_module
from cleverly.assessment import DiagnosticsFacade
from cleverly.data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.estimators.base import TMLEResult
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.exposure_ranking import (
    ExposureRankingFacts,
    ExposureRankingResult,
    _CovariateStore,
    _KeptFits,
)
from cleverly.utils import memory as memory_module

# The memory fixture is computed once and shared by its controls.
pytestmark = pytest.mark.xdist_group("rank-exposures-retention")


@pytest.fixture(autouse=True)
def _no_cost_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cost check off, so the counted designs below are the ranking's own (X138)."""
    from cleverly.learners import _cost

    monkeypatch.setattr(_cost, "COSTS", {})


def _estimator(**overrides: Any) -> TMLE:
    settings: dict[str, Any] = {
        "outcome_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 1,
    }
    settings.update(overrides)
    return TMLE(**settings)


def _frame(n: int = 160, seed: int = 5, levels: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    x1 = rng.integers(0, levels, n) if levels > 2 else rng.binomial(1, 1 / (1 + np.exp(-w)))
    x2 = rng.binomial(1, 0.5, n)
    x3 = rng.binomial(1, 0.4, n)
    y = 1.2 * x1 + 0.3 * x2 + 0.2 * w + rng.normal(scale=0.5, size=n)
    return pd.DataFrame({"Y": y, "X1": x1, "X2": x2, "X3": x3, "W": w, "V": w * 0.5 + 1.0})


def _warning_frame() -> pd.DataFrame:
    # A constant covariate is dropped with a warning when each candidate's data is built, and
    # integer-valued weights read as counts, which warns too.
    frame = _frame()
    frame["K"] = 1.0
    frame["wt"] = np.random.default_rng(2).integers(1, 4, len(frame)).astype(float)
    return frame


def _one_candidate_warns() -> pd.DataFrame:
    # X2 depends strongly on W, so only X2's fit has its treatment probabilities limited and
    # warns; X1 before it and X3 after it do not. 400 rows keep each outcome model inside the
    # width limit of an in-sample fit, whose warning every candidate would share.
    frame = _frame(n=400, seed=11)
    frame["X2"] = np.random.default_rng(111).binomial(1, 1 / (1 + np.exp(-5.0 * frame["W"])))
    return frame


def _run(frame: Any, *, keep_fits: bool, **extra: Any) -> ExposureRankingResult:
    settings: dict[str, Any] = {
        "outcome": "Y",
        "candidates": ("X1", "X2", "X3"),
        "covariates": ("W",),
        "estimator": _estimator(),
    }
    settings.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return rank_exposures(frame, keep_fits=keep_fits, **settings)


FIXTURES: dict[str, Callable[[], tuple[Any, dict[str, Any]]]] = {
    "plain": lambda: (_frame(), {}),
    "several parameters per candidate": lambda: (
        _frame(levels=3),
        {"candidates": ("X1", "X2")},
    ),
    "a fit that warns": lambda: (_one_candidate_warns(), {}),
    "clustered and weighted": lambda: (
        _frame().assign(cid=np.repeat(np.arange(80), 2), wt=np.linspace(0.5, 1.5, 160)),
        {"id": "cid", "weights": "wt"},
    ),
    "polars": lambda: (pl.from_pandas(_frame()), {}),
    "a DR-TMLE template": lambda: (
        _frame(),
        {
            "estimator": DRTMLE(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(max_iter=1000),
                reduced_outcome_learner=LinearRegression(),
                reduced_mechanism_residual_learner=LinearRegression(),
                cross_fit=False,
                simultaneous=False,
                random_state=1,
            )
        },
    ),
}


def _frame_bytes(result: ExposureRankingResult) -> list[tuple[str, Any]]:
    frame = result.to_frame()
    if isinstance(frame, pl.DataFrame):
        frame = frame.to_pandas()
    columns = [(name, np.asarray(frame[name])) for name in frame.columns]
    return [
        (name, values.tobytes() if values.dtype.kind in "fiub" else values.tolist())
        for name, values in columns
    ]


def _entries(result: ExposureRankingResult) -> list[tuple[Any, ...]]:
    return [
        (
            entry.candidate,
            entry.parameter,
            entry.adjustment_set,
            np.float64(entry.estimate.psi).tobytes(),
            np.float64(entry.estimate.std_error).tobytes(),
            np.float64(entry.estimate.pvalue).tobytes(),
            np.float64(entry.adjusted_pvalue).tobytes(),
            np.asarray(entry.estimate.influence_curve).tobytes(),
        )
        for entry in result
    ]


@pytest.mark.parametrize("fixture", list(FIXTURES))
def test_both_settings_report_the_same_thing(fixture: str) -> None:
    frame, extra = FIXTURES[fixture]()
    kept = _run(frame, keep_fits=True, **extra)
    dropped = _run(frame, keep_fits=False, **extra)
    assert _entries(dropped) == _entries(kept)
    assert _frame_bytes(dropped) == _frame_bytes(kept)
    for detail in ("short", "full"):
        k, d = kept.summary(detail=detail), dropped.summary(detail=detail)
        if kept.facts.cautious:
            # Without kept fits the fits' warnings are written out in place of the pointer to
            # result.fits; everything else in the summary is the same.
            assert k.note_codes.count("fit_cautions") == 1
            assert d.note_codes == tuple(
                "fit_cautions_listed" if code == "fit_cautions" else code for code in k.note_codes
            )
            assert [n for n in d.notes if n.code != "fit_cautions_listed"] == [
                n for n in k.notes if n.code != "fit_cautions"
            ]
            assert d.facts == k.facts
            listed = next(n.text for n in d.notes if n.code == "fit_cautions_listed")
            for texts in kept.facts.cautions.values():
                assert all(text in listed for text in texts)
        else:
            assert str(d) == str(k)
    assert repr(dropped) == repr(kept)
    assert dropped.facts == kept.facts
    assert kept.keep_fits and not dropped.keep_fits


def test_the_fixtures_reach_what_they_are_named_for() -> None:
    frame, extra = FIXTURES["several parameters per candidate"]()
    result = _run(frame, keep_fits=True, **extra)
    assert sum(entry.candidate == "X1" for entry in result) == 2
    frame, extra = FIXTURES["a fit that warns"]()
    # One candidate in the middle warns, so flagging every candidate, or the first or last
    # one, would not pass.
    assert _run(frame, keep_fits=True, **extra).facts.cautious == ("X2",)


def _facts_from_fits(fits: Mapping[str, TMLEResult]) -> ExposureRankingFacts:
    """The summary's reading of the fits before the facts were stored: the first fit's
    header, outcome and rows, and each fit whose summary warns, in candidate order."""
    first = next(iter(fits.values()))
    return ExposureRankingFacts(
        candidates=tuple(fits),
        first_fit=dict(first.summary().facts),
        outcome=first.data.outcome_name,
        n=int(first.data.n),
        cautions={
            candidate: texts
            for candidate, fit in fits.items()
            if (texts := tuple(item.text for item in fit.summary().notes if item.kind == "warning"))
        },
        fitted_method=first.fitted_method,
    )


def _last_fit_facts(fits: Mapping[str, TMLEResult]) -> ExposureRankingFacts:
    """A deliberate mutation: the header read from the last candidate's fit."""
    reversed_fits = dict(reversed(list(fits.items())))
    facts = _facts_from_fits(reversed_fits)
    return ExposureRankingFacts(
        tuple(fits),
        facts.first_fit,
        facts.outcome,
        facts.n,
        _facts_from_fits(fits).cautions,
        facts.fitted_method,
    )


@pytest.mark.parametrize(
    "fixture", ["plain", "several parameters per candidate", "a fit that warns"]
)
def test_the_stored_facts_are_what_the_fits_said(fixture: str) -> None:
    frame, extra = FIXTURES[fixture]()
    result = _run(frame, keep_fits=True, **extra)
    assert result.facts == _facts_from_fits(result.fits)


def test_facts_read_from_the_wrong_fit_are_caught() -> None:
    frame, extra = FIXTURES["a fit that warns"]()
    result = _run(frame, keep_fits=True, **extra)
    assert _last_fit_facts(result.fits) != result.facts


def _shown(
    frame: pd.DataFrame, keep_fits: bool, estimator: TMLE | None = None
) -> tuple[list[tuple[str, str]], list[Any]]:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = rank_exposures(
            frame,
            outcome="Y",
            candidates=("X1", "X2"),
            covariates=("W", "K"),
            weights="wt",
            estimator=_estimator() if estimator is None else estimator,
            keep_fits=keep_fits,
        )
    shown = [(item.category.__name__, str(item.message)) for item in caught]
    return shown, [entry.estimate.psi for entry in result]


def test_the_user_sees_each_warning_as_often_under_both_settings() -> None:
    kept, _ = _shown(_warning_frame(), True)
    dropped, _ = _shown(_warning_frame(), False)
    assert any("constant" in message for _, message in kept)
    assert dropped == kept
    # A warning the fit raises is shown under both settings too.
    tight = _estimator(g_bounds=0.45)
    kept, _ = _shown(_warning_frame(), True, tight)
    dropped, _ = _shown(_warning_frame(), False, tight)
    assert any(category == "PositivityWarning" for category, _ in kept)
    assert dropped == kept


def test_the_fits_recorded_warnings_are_unchanged() -> None:
    def recorded(keep_fits: bool) -> list[tuple[Any, ...]]:
        seen: list[tuple[Any, ...]] = []
        original = TMLE.fit

        def fit(self: TMLE, data: Any, **kwargs: Any) -> Any:
            out = original(self, data, **kwargs)
            seen.append(tuple(out.single().fit_warnings))
            return out

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(TMLE, "fit", fit)
            _shown(_warning_frame(), keep_fits)
        return seen

    assert recorded(False) == recorded(True)
    assert any(recorded(True))


def test_without_kept_fits_every_read_of_fits_refuses() -> None:
    result = _run(_frame(), keep_fits=False)
    reads: list[Callable[[], Any]] = [
        lambda: result.fits["X1"],
        lambda: result.fits.get("X1"),
        lambda: "X1" in result.fits,
        lambda: list(result.fits),
        lambda: len(result.fits),
    ]
    for read in reads:
        with pytest.raises(CapabilityError, match="keep_fits=True") as raised:
            read()
        assert raised.value.refusal.reason is RefusalReason.API_REDIRECTION
    assert set(_run(_frame(), keep_fits=True).fits) == {"X1", "X2", "X3"}


class _Counting(LogisticRegression):
    calls = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).calls += 1
        return super().fit(X, y, sample_weight=sample_weight)


def _fold_policy_estimator() -> TMLE:
    estimator = _estimator(cross_fit=True)
    estimator.stratify_folds = "treatment"
    return estimator


def _bounded(frame: pd.DataFrame) -> tuple[float, float]:
    return float(frame["Y"].min()) - 1.0, float(frame["Y"].max()) + 1.0


# Each case reaches its own refusal: the type and a phrase only that refusal writes.
REFUSALS: dict[str, Callable[[], tuple[pd.DataFrame, dict[str, Any], type[Exception], str]]] = {
    "a modified fold policy": lambda: (
        _frame(),
        {"estimator": _fold_policy_estimator()},
        CapabilityError,
        "stratify_folds='none'",
    ),
    "a candidate with missing values": lambda: (
        _frame().assign(X1=lambda f: f["X1"].where(f.index != 3)),
        {},
        DataError,
        "has missing values",
    ),
    "an empty adjustment set": lambda: (
        _frame(),
        {"candidates": ("X1",), "covariates": ()},
        DataError,
        "empty adjustment set",
    ),
    "a cross-fitted outcome on an undeclared scale": lambda: (
        _frame(),
        {},
        CapabilityError,
        "Declare the known outcome support",
    ),
    "a withheld clustered status": lambda: (
        (frame := _frame()).assign(cid=np.arange(len(frame)) % 2),
        {"id": "cid", "estimator": _estimator(cross_fit=True, q_bounds=_bounded(frame))},
        CapabilityError,
        "fewer than 3 effective clusters",
    ),
}
# The derivative-array refusal (a declared propensity array cannot follow a changed
# treatment) is raised before the pre-pass, independent of keep_fits; its own test is
# tests/unit/test_ctmle_derivative_strategy.py::test_rank_exposures_refuses_arrays.


@pytest.mark.parametrize("case", list(REFUSALS))
def test_every_refusal_still_comes_before_the_first_fit(case: str) -> None:
    frame, extra, kind, phrase = REFUSALS[case]()
    messages = []
    for keep_fits in (True, False):
        _Counting.calls = 0
        settings: dict[str, Any] = {
            "outcome": "Y",
            "candidates": ("X1", "X2"),
            "covariates": ("W",),
            "estimator": _estimator(cross_fit=True),
        }
        settings.update(extra)
        settings["estimator"].treatment_learner = _Counting(max_iter=1000)
        with pytest.raises(kind, match=re.escape(phrase)) as raised:
            rank_exposures(frame, keep_fits=keep_fits, **settings)
        assert _Counting.calls == 0
        messages.append((type(raised.value), str(raised.value)))
    assert messages[0] == messages[1]


def test_muted_records_and_does_not_show() -> None:
    from cleverly import _warnings

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        with _warnings.recording() as recorder:
            with _warnings.muted():
                _warnings.warn("inside", UserWarning)
                with _warnings.muted():
                    pass
                _warnings.warn("still inside", UserWarning)
            _warnings.warn("outside", UserWarning)
            with pytest.raises(RuntimeError), _warnings.muted():
                raise RuntimeError
            _warnings.warn("after an exception", UserWarning)
    assert [str(item.message) for item in caught] == ["outside", "after an exception"]
    assert [record.message for record in recorder] == [
        "inside",
        "still inside",
        "outside",
        "after an exception",
    ]


def _recording_designs(patch: pytest.MonkeyPatch) -> list[weakref.ref[np.ndarray]]:
    """Patch the store to record a weak reference to every design it builds."""
    made: list[weakref.ref[np.ndarray]] = []
    original = _CovariateStore.design

    def design(self: _CovariateStore, *args: Any, **kwargs: Any) -> np.ndarray:
        out = original(self, *args, **kwargs)
        made.append(weakref.ref(out))
        return out

    patch.setattr(_CovariateStore, "design", design)
    return made


def _alive(refs: list[weakref.ref[Any]]) -> int:
    return sum(ref() is not None for ref in refs)


def _assessed(result: ExposureRankingResult) -> list[Any]:
    """The reports of the calls a user makes on a ranking: each composed surface once."""
    return [
        result.validate(),
        result.diagnostics.score_equations(),
        result.sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05),
        result.assess(),
    ]


def _tracked(keep_fits: bool, keep: str | None = None) -> dict[str, list[Any]]:
    """Weak references to every prepared dataset, fit and design, and which were alive when
    each fit started, after the call returned and, with kept fits, while the reports of
    :func:`_assessed` are held. ``keep`` holds one kind alive on purpose."""
    module = importlib.import_module("cleverly.exposure_ranking")

    prepared: list[weakref.ref[Any]] = []
    fitted: list[weakref.ref[Any]] = []
    alive_at_fit: list[int] = []
    held: list[Any] = []
    from_frame: list[int] = []
    original_prepare, original_fit = TMLE._prepare, TMLE.fit
    original_visit = composer._CandidateFacade._visit

    def prepare(self: TMLE, data: Any, **kwargs: Any) -> Any:
        out = original_prepare(self, data, **kwargs)
        prepared.append(weakref.ref(out))
        if not isinstance(data, CausalData):
            # A fit passes its prepared data through ``_prepare`` again; that builds nothing.
            from_frame.append(1)
        if keep == "pre-pass data" and len(prepared) <= 3:
            held.append(out)
        return out

    def fit(self: TMLE, data: Any, **kwargs: Any) -> Any:
        # Everything but the data handed to this fit, and its design, must be gone already.
        alive_at_fit.append(
            sum(ref() is not None for ref in prepared if ref() is not data)
            + sum(ref() is not None for ref in fitted)
            # The data hold their design through a read-only view of it.
            + sum(
                not np.shares_memory(design, data.covariates)
                for design in (ref() for ref in designs)
                if design is not None
            )
        )
        out = original_fit(self, data, **kwargs)
        fitted.append(weakref.ref(out))
        if keep == "previous fit":
            held[:] = [out]
        return out

    def visit(self: Any, name: str, call: Callable[[str, Any], Any]) -> Any:
        # A deliberate mutation: the composer keeps each facade, and so each rebuilt fit.
        def holding(name: str, facade: Any) -> Any:
            held.append(facade)
            return call(name, facade)

        return original_visit(self, name, holding)

    with pytest.MonkeyPatch.context() as patch:
        designs = _recording_designs(patch)
        patch.setattr(TMLE, "_prepare", prepare)
        patch.setattr(TMLE, "fit", fit)
        if keep == "rebuilt facades":
            patch.setattr(composer._CandidateFacade, "_visit", visit)
        result = _run(_frame(), keep_fits=keep_fits, estimator=_estimator())
        gc.collect()
        after = _alive(prepared) + _alive(fitted) + _alive(designs)
        reports_held: list[int] = []
        if keep_fits:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reports = _assessed(result)
            gc.collect()
            reports_held.append(_alive(designs))
            del reports
    del module, result
    return {
        "alive_at_fit": alive_at_fit,
        "after": [after],
        "while_reports_are_held": reports_held,
        "prepared": [len(from_frame)],
    }


def test_without_kept_fits_nothing_outlives_its_turn() -> None:
    tracked = _tracked(keep_fits=False)
    assert tracked["alive_at_fit"] == [0, 0, 0]
    assert tracked["after"] == [0]
    # Each candidate's data is prepared to check it and again to fit it: nothing is held.
    assert tracked["prepared"] == [6]


def test_with_kept_fits_no_design_outlives_its_use() -> None:
    """Test 4: each fit sees only its own design, and no design outlives the call that built
    it, whether the run or a composed assessment built it."""
    tracked = _tracked(keep_fits=True)
    assert tracked["alive_at_fit"] == [0, 0, 0]
    assert tracked["after"] == [0]
    assert tracked["while_reports_are_held"] == [0]
    # Each candidate's data is prepared once, not once to check it and once to fit it.
    assert tracked["prepared"] == [3]


@pytest.mark.parametrize(
    ("keep_fits", "keep"),
    [(False, "pre-pass data"), (False, "previous fit"), (True, "rebuilt facades")],
)
def test_holding_a_dataset_or_a_fit_is_caught(keep_fits: bool, keep: str) -> None:
    tracked = _tracked(keep_fits=keep_fits, keep=keep)
    if keep_fits:
        assert tracked["while_reports_are_held"] != [0]
    else:
        assert tracked["alive_at_fit"] != [0, 0, 0]


def test_without_kept_fits_the_result_holds_little() -> None:
    frame = _frame(n=5_000)
    for index in range(5):
        frame[f"X{index + 4}"] = np.random.default_rng(index).binomial(1, 0.5, len(frame))
    candidates = tuple(f"X{index}" for index in range(1, 9))
    run = {"candidates": candidates, "estimator": _estimator()}
    _run(_frame(n=200), keep_fits=False)  # imports and first-call allocations

    def retained(keep_fits: bool) -> int:
        gc.collect()
        tracemalloc.start()
        try:
            before = tracemalloc.get_traced_memory()[0]
            result = _run(frame, keep_fits=keep_fits, **run)
            gc.collect()
            held = tracemalloc.get_traced_memory()[0] - before
        finally:
            tracemalloc.stop()
        curves = sum(np.asarray(entry.estimate.influence_curve).nbytes for entry in result)
        return held - curves

    dropped, kept = retained(False), retained(True)
    assert dropped < 1_000_000
    assert kept > 5 * dropped


# --- Memory with kept fits (tests 1 and 3) -----------------------------------------------

_MEMORY_ROWS = 5_000


def _memory_frame() -> pd.DataFrame:
    frame = _frame(n=_MEMORY_ROWS)
    rng = np.random.default_rng(17)
    for index in range(4, 33):
        frame[f"X{index}"] = rng.binomial(1, 0.5, len(frame))
    return frame


def _measured(
    frame: pd.DataFrame, m: int, *, keep_fits: bool = True, alone: bool = False
) -> tuple[int, int]:
    """The bytes a ranking of ``m`` candidates retains, and its peak, net of its curves.

    Each candidate's design holds every other candidate and ``W``, so it has ``m`` columns,
    and the store holds ``m + 1``. ``alone`` ranks ``X1`` only, with the other ``m - 1``
    candidates as covariates: one fit of the same width.
    """
    names = tuple(f"X{index}" for index in range(1, m + 1))
    run: dict[str, Any] = {"candidates": names}
    if alone:
        run = {"candidates": names[:1], "covariates": ("W", *names[1:])}
    gc.collect()
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        result = _run(frame, keep_fits=keep_fits, estimator=_estimator(), **run)
        gc.collect()
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    curves = sum(np.asarray(entry.estimate.influence_curve).nbytes for entry in result)
    del result
    return current - before - curves, peak - before - curves


def _bound(retained_without_fits: int) -> int:
    """Test 1's absolute bound at m = 32: the store, and 30 vectors of n per candidate."""
    vector = 8 * _MEMORY_ROWS
    return retained_without_fits + 33 * vector + 32 * 30 * vector


@pytest.fixture(scope="module")
def memory() -> dict[str, Any]:
    frame = _memory_frame()
    _measured(frame, 8)  # imports and first-call allocations
    (r8, p8), (r32, p32) = _measured(frame, 8), _measured(frame, 32)
    without, without_peak = _measured(frame, 32, keep_fits=False)
    _, alone = _measured(frame, 32, keep_fits=False, alone=True)
    return {
        "frame": frame,
        "R": (r8, r32),
        "P": (p8, p32),
        "without": without,
        "without_peak": without_peak,
        "alone": alone,
    }


def _peak_bound(alone: int) -> int:
    """The peak of a run without kept fits at m = 32: one fit of that width, and three
    vectors of n per candidate for the estimates the run collects.

    Holding the checks' data for the fits would add the store's 33 columns and two vectors
    per candidate (about 3.9 MB here); the bound leaves about 1 MB above the run's own peak.
    """
    return alone + 32 * 3 * 8 * _MEMORY_ROWS


def test_kept_fits_grow_at_most_linearly_in_the_candidates(memory: dict[str, Any]) -> None:
    """Test 1: a cost linear in m with a non-negative intercept quadruples from m = 8 to 32.

    A design kept per candidate grows as m squared, about 8 times over the same range.
    """
    (r8, r32), (p8, p32) = memory["R"], memory["P"]
    assert r32 / r8 <= 5
    assert p32 / p8 <= 5
    assert r32 <= _bound(memory["without"])


def test_without_kept_fits_the_peak_is_one_fit_at_a_time(memory: dict[str, Any]) -> None:
    """A run that keeps no fit holds nothing of its checks while it fits: its peak is one
    candidate's fit and the estimates collected so far."""
    assert memory["without_peak"] <= _peak_bound(memory["alone"])


def test_holding_the_checks_data_without_kept_fits_is_caught(memory: dict[str, Any]) -> None:
    """The control of the peak bound: the checks' data held until the fits end."""
    held: list[Any] = []
    original = ranking_module._checked_candidates

    def holding(*args: Any, **kwargs: Any) -> Iterator[Any]:
        for checked in original(*args, **kwargs):
            held.append(checked.data)
            yield checked

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranking_module, "_checked_candidates", holding)
        try:
            _, peak = _measured(memory["frame"], 32, keep_fits=False)
        finally:
            held.clear()
    assert peak > _peak_bound(memory["alone"])


def test_keeping_each_fits_design_is_caught(memory: dict[str, Any]) -> None:
    """Test 3, first control: with the strip undone, every kept fit holds its own design."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranking_module, "_without_design", lambda fit, *_, **__: fit)
        (r8, _), (r32, _) = _measured(memory["frame"], 8), _measured(memory["frame"], 32)
    assert r32 / r8 > 5
    assert r32 > _bound(memory["without"])


def test_keeping_every_prepared_design_is_caught(memory: dict[str, Any]) -> None:
    """Test 3, second control: a store that also keeps each prepared design."""
    kept: list[Any] = []
    original = _CovariateStore.add

    def add(
        self: _CovariateStore, namespace: str, candidate: str, data: Any, slot: int = 0
    ) -> None:
        kept.append(data)
        original(self, namespace, candidate, data, slot)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_CovariateStore, "add", add)
        try:
            (_, p8), (_, p32) = _measured(memory["frame"], 8), _measured(memory["frame"], 32)
            kept.clear()
            tracked = _tracked(keep_fits=True)
        finally:
            kept.clear()
    assert p32 / p8 > 5
    assert tracked["alive_at_fit"][0] > 0


# --- The strip is complete (test 2) ------------------------------------------------------

_SKIPPED = (
    type,
    types.ModuleType,
    types.FunctionType,
    types.BuiltinFunctionType,
    types.MethodType,
    str,
    bytes,
    int,
    float,
    complex,
    type(None),
)

#: The per-row arrays a fit keeps by design, one column per treatment level.
_LEVEL_ARRAYS = frozenset({"absolute_score_weights", "values", "gr1", "gr2", "qr"})


def _walk(root: Any, path: str = "fit") -> Iterator[tuple[str, Any]]:
    """Every object reachable from ``root``, with each path that reaches it.

    It descends dataclass fields, mappings, sequences, ``__dict__`` and ``__slots__``, and
    else the garbage collector's referents, into each object once.
    """
    seen: set[int] = set()
    stack: list[tuple[str, Any]] = [(path, root)]
    while stack:
        here, obj = stack.pop()
        if isinstance(obj, _SKIPPED):
            continue
        yield here, obj
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        children: list[tuple[str, Any]]
        if isinstance(obj, np.ndarray):
            children = [(f"{here}[]", item) for item in obj.ravel()] if obj.dtype == object else []
        elif isinstance(obj, dict):
            children = [(f"{here}[{key!r}]", value) for key, value in obj.items()]
            children += [(f"{here}<key>", key) for key in obj]
        elif isinstance(obj, (tuple, list, set, frozenset)):
            children = [(f"{here}[{index}]", value) for index, value in enumerate(obj)]
        elif hasattr(obj, "__dict__") or any(
            getattr(cls, "__slots__", ()) for cls in type(obj).__mro__
        ):
            children = (
                [(f"{here}.{key}", value) for key, value in vars(obj).items()]
                if hasattr(obj, "__dict__")
                else []
            )
            for cls in type(obj).__mro__:
                slots = getattr(cls, "__slots__", ())
                for slot in (slots,) if isinstance(slots, str) else slots:
                    if hasattr(obj, slot):
                        children.append((f"{here}.{slot}", getattr(obj, slot)))
        else:
            children = [(f"{here}<ref>", ref) for ref in gc.get_referents(obj)]
        stack.extend(children)


def _held_designs(root: Any, store: _CovariateStore, rows: set[int], levels: int) -> list[str]:
    """Where ``root`` reaches a design: what a complete strip leaves nowhere."""
    found: list[str] = []
    columns = list(store.columns.values())
    checked: set[int] = set()
    for here, obj in _walk(root):
        if id(obj) in checked:
            continue
        checked.add(id(obj))
        if isinstance(obj, CausalData) and np.shape(obj.covariates) != (0, 0):
            found.append(f"{here}: data with a {np.shape(obj.covariates)} design")
        elif isinstance(obj, TMLEResult) and np.shape(obj.data.covariates) != (0, 0):
            found.append(f"{here}: a fit with its design")
        elif isinstance(obj, np.ndarray) and obj.dtype != object:
            if any(np.shares_memory(obj, column) for column in columns):
                found.append(f"{here}: shares memory with a stored column")
            if obj.ndim >= 2 and obj.shape[0] in rows:
                name = re.split(r"[.\[]", here)[-1]
                if name in _LEVEL_ARRAYS:
                    if obj.shape[1] != levels:
                        found.append(f"{here}: {obj.shape}, not one column per level")
                elif obj.shape[1] > levels:
                    found.append(f"{here}: a {obj.shape} array")
    return found


def _quadratic() -> tuple[float, float]:
    frame = _frame(n=400)
    return float(frame["Y"].min()) - 1.0, float(frame["Y"].max()) + 1.0


_LINEAR = {
    "outcome_learner": LinearRegression(),
    "treatment_learner": LogisticRegression(max_iter=1000),
}

#: The six templates and the ones whose fits hold their designs on deeper paths.
WALKED: dict[str, Callable[[], tuple[Any, dict[str, Any]]]] = {
    **FIXTURES,
    "a cross-fitted TMLE": lambda: (
        _frame(n=400),
        {"estimator": _estimator(cross_fit=True, n_folds=3, q_bounds=_quadratic())},
    ),
    "CTMLE derivative": lambda: (
        _frame(n=400),
        {
            "estimator": CTMLE(
                **_LINEAR,
                simultaneous=False,
                random_state=1,
                strategy="derivative",
                cross_fit=False,
                q_bounds=_quadratic(),
            )
        },
    ),
    "CTMLE derivative cross-fitted": lambda: (
        _frame(n=400),
        {
            "estimator": CTMLE(
                **_LINEAR,
                simultaneous=False,
                random_state=1,
                strategy="derivative",
                cross_fit=True,
                n_folds=3,
                q_bounds=_quadratic(),
            )
        },
    ),
    "a DR-TMLE companion": lambda: (
        _frame(n=400),
        {
            "estimator": DRTMLE(
                **_LINEAR,
                reduced_outcome_learner=LinearRegression(),
                reduced_mechanism_residual_learner=LinearRegression(),
                cross_fit=False,
                simultaneous=False,
                random_state=1,
                evaluation=_frame(n=90, seed=9),
            )
        },
    ),
}


def _rows(frame: Any, extra: Mapping[str, Any]) -> set[int]:
    companion = getattr(extra.get("estimator"), "evaluation", None)
    return {len(frame)} | ({len(companion)} if companion is not None else set())


def _strip_findings(
    result: ExposureRankingResult, frame: Any, extra: Mapping[str, Any]
) -> list[str]:
    kept = result.kept_fits
    assert isinstance(kept, _KeptFits)
    found = []
    for name, fit in kept._fits.items():
        levels = len(fit.data.treatment_levels)
        found += [
            f"{name} {item}"
            for item in _held_designs(fit, kept._store, _rows(frame, extra), levels)
        ]
    return found


@pytest.mark.parametrize("fixture", list(WALKED))
def test_no_kept_fit_or_assessment_reaches_a_design(fixture: str) -> None:
    """Test 2: the strip covers every path a template's fit holds a design on, and no
    composed assessment files a rebuilt fit or design in a cache."""
    frame, extra = WALKED[fixture]()
    result = _run(frame, keep_fits=True, **extra)
    assert _strip_findings(result, frame, extra) == []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for call in (
            result.validate,
            result.assess,
            lambda: result.sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05),
        ):
            with contextlib.suppress(CapabilityError):
                call()
    kept = result.kept_fits
    assert isinstance(kept, _KeptFits)
    assert all(fit.assessment_cache for fit in kept._fits.values())
    assert _strip_findings(result, frame, extra) == []
    levels = len(next(iter(kept._fits.values())).data.treatment_levels)
    assert result.assessment_cache
    assert _held_designs(result.assessment_cache, kept._store, _rows(frame, extra), levels) == []
    assert _held_designs(kept._records, kept._store, _rows(frame, extra), levels) == []


def _companions(result: ExposureRankingResult) -> dict[int, list[str]]:
    """Each companion's data a stripped fit reaches, with the paths that reach it."""
    kept = result.kept_fits
    assert isinstance(kept, _KeptFits)
    fit = next(iter(kept._fits.values()))
    paths: dict[int, list[str]] = {}
    for here, obj in _walk(fit):
        if isinstance(obj, CausalData) and obj.n == 90:
            paths.setdefault(id(obj), []).append(here)
    return paths


def test_the_walk_reaches_the_companion_and_sees_it_kept() -> None:
    """Test 2's witness and its control: the walk finds the one companion at both of its
    paths, and a strip that leaves the companion alone is caught."""
    frame, extra = WALKED["a DR-TMLE companion"]()
    result = _run(frame, keep_fits=True, **extra)
    paths = _companions(result)
    assert len(paths) == 1
    (reached,) = paths.values()
    assert any(".nuisance.companion.data" in here for here in reached)
    assert any(".reduction.evaluation.data" in here for here in reached)

    def strip_the_fit_only(
        fit: TMLEResult, store: _CovariateStore, candidate: str, **_: Any
    ) -> TMLEResult:
        def strip(data: CausalData, slot: int) -> CausalData:
            if slot or np.shape(data.covariates) == (0, 0):
                return data
            store.add(ranking_module._DESIGN, candidate, data, slot)
            return dataclasses.replace(data, covariates=ranking_module._NO_DESIGN)

        return ranking_module._map_designs(fit, strip)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranking_module, "_without_design", strip_the_fit_only)
        mutated = _run(frame, keep_fits=True, **extra)
    # The companion has 90 rows; the fit's own data has 400.
    assert any("data with a (90, " in item for item in _strip_findings(mutated, frame, extra))


# --- Fits compared field by field (tests 6 to 8) -----------------------------------------


def _same(left: Any, right: Any, *, cache: str = "identity", path: str = "fit") -> None:
    """Assert that two objects hold the same values, arrays to the byte.

    Arrays compare by dtype, shape, contiguity and bytes; dataclasses by their fields, and
    other objects by their attributes. ``assessment_cache`` compares by identity, or not at
    all with ``cache="skip"``, which compares two separate fits and so also skips the second
    at which each fit's provenance was created.
    """
    seen: set[tuple[int, int]] = set()

    def same(a: Any, b: Any, here: str) -> None:
        if a is b:
            return
        if (id(a), id(b)) in seen:
            return
        seen.add((id(a), id(b)))
        assert type(a) is type(b), f"{here}: {type(a).__name__} is not {type(b).__name__}"
        if isinstance(a, np.ndarray):
            assert (a.dtype, a.shape) == (b.dtype, b.shape), here
            assert a.flags.c_contiguous == b.flags.c_contiguous, here
            assert a.flags.f_contiguous == b.flags.f_contiguous, here
            if a.dtype == object:
                for index, (x, y) in enumerate(zip(a.ravel(), b.ravel(), strict=True)):
                    same(x, y, f"{here}[{index}]")
            else:
                assert np.ascontiguousarray(a).tobytes() == np.ascontiguousarray(b).tobytes(), here
        elif isinstance(a, (pd.DataFrame, pd.Series, pl.DataFrame, pl.Series)):
            assert a.equals(b), here
        elif isinstance(a, float):
            assert np.float64(a).tobytes() == np.float64(b).tobytes(), here
        elif dataclasses.is_dataclass(a):
            for item in dataclasses.fields(a):
                if item.name == "assessment_cache":
                    if cache == "identity":
                        assert getattr(a, item.name) is getattr(b, item.name), here
                    continue
                if item.name == "created_utc" and cache == "skip":
                    continue
                same(getattr(a, item.name), getattr(b, item.name), f"{here}.{item.name}")
        elif isinstance(a, Mapping):
            assert list(a) == list(b), here
            for key in a:
                same(a[key], b[key], f"{here}[{key!r}]")
        elif isinstance(a, (tuple, list)):
            assert len(a) == len(b), here
            for index, (x, y) in enumerate(zip(a, b, strict=True)):
                same(x, y, f"{here}[{index}]")
        elif (hasattr(a, "__dict__") and not callable(a)) or type(a).__module__.startswith(
            "sklearn"
        ):
            same(vars(a), vars(b), here)
        else:
            assert a == b, f"{here}: {a!r} != {b!r}"

    same(left, right, path)


def _reference(
    frame: Any, extra: Mapping[str, Any], candidate: str, adjustment: tuple[str, ...]
) -> TMLEResult:
    """Candidate ``candidate``'s fit, prepared and fitted outside ``rank_exposures``."""
    template = extra.get("estimator", _estimator())
    engine = copy.copy(template)
    engine.estimands = "ate"
    engine.conditional_form = "arm_mean"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = template._prepare(
            frame,
            outcome="Y",
            treatment=candidate,
            covariates=adjustment,
            delta=None,
            weights=extra.get("weights"),
            weights_type="probability",
            weights_estimated=False,
            id=extra.get("id"),
            intermediate=None,
            treatment_kind="discrete",
        )
        return engine.fit(data).single()


@pytest.mark.parametrize("fixture", list(FIXTURES))
def test_a_kept_fit_is_the_fit_of_its_prepared_data(fixture: str) -> None:
    """Test 6: each rebuilt fit is the fit of that candidate's own prepared data, design
    and fingerprint included."""
    frame, extra = FIXTURES[fixture]()
    result = _run(frame, keep_fits=True, **extra)
    adjustment = {entry.candidate: entry.adjustment_set for entry in result}
    for candidate in result.facts.candidates:
        fit = result.fits[candidate]
        frame, extra = FIXTURES[fixture]()
        reference = _reference(frame, extra, candidate, adjustment[candidate])
        assert fit.data.covariate_names == reference.data.covariate_names
        assert fit.provenance is not None and reference.provenance is not None
        assert fit.provenance.data_fingerprint == reference.provenance.data_fingerprint
        _same(fit, reference, cache="skip")


def test_a_column_that_differs_only_in_its_sign_bit_is_refused() -> None:
    """Test 6's witness for the byte guard: ``-0.0 == 0.0``, but their bytes differ."""
    original = TMLE._prepare

    def prepare(self: TMLE, data: Any, **kwargs: Any) -> Any:
        out = original(self, data, **kwargs)
        if kwargs.get("treatment") != "X2" or isinstance(data, CausalData):
            return out
        covariates = np.array(out.covariates)
        column = out.covariate_names.index("X3")
        row = int(np.flatnonzero(covariates[:, column] == 0.0)[0])
        covariates[row, column] = -0.0
        return dataclasses.replace(out, covariates=covariates)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_prepare", prepare)
        with pytest.raises(RuntimeError, match="holds another column 'X3'"):
            _run(_frame(), keep_fits=True)
        # Without kept fits nothing is rebuilt: each fit reads its own prepared data.
        assert len(_run(_frame(), keep_fits=False)) == 3


def test_reading_a_fit_rebuilds_it_and_nothing_else_does() -> None:
    """Test 7: each read is a new fit equal to the last, whose design is the caller's; names,
    size, membership and equality rebuild nothing; the assessment cache is shared."""
    result = _run(_frame(), keep_fits=True)
    with pytest.MonkeyPatch.context() as patch:
        made = _recording_designs(patch)
        first, second = result.fits["X2"], result.fits["X2"]
        assert len(made) == 2
        assert first is not second
        _same(first, second)
        with pytest.raises(ValueError, match="read-only"):
            first.data.covariates[:] = 99.0
        _same(result.fits["X2"], second)
        made.clear()
        assert list(result.fits) == ["X1", "X2", "X3"]
        assert list(result.fits.keys()) == ["X1", "X2", "X3"]
        assert len(result.fits) == 3
        assert "X2" in result.fits and "X9" not in result.fits
        assert result.fits == result.fits
        assert result == dataclasses.replace(result)
        assert made == []
    from cleverly.validation import score

    checks: list[int] = []
    original = score.score_check

    def counted(*args: Any, **kwargs: Any) -> Any:
        checks.append(1)
        return original(*args, **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(score, "score_check", counted)
        report = result.fits["X1"].diagnostics.score_equations()
        # A second rebuilt fit answers from the cache the first one filled.
        assert str(result.fits["X1"].diagnostics.score_equations()) == str(report)
    assert checks == [1]
    full = {name: result.fits[name] for name in result.fits}
    replaced = dataclasses.replace(result, kept_fits=full)
    assert isinstance(replaced.kept_fits, _KeptFits)
    for name in full:
        _same(replaced.fits[name], result.fits[name], cache="skip")


def _wide_frame() -> tuple[pd.DataFrame, dict[str, Any]]:
    """Eight candidates over 32 base covariates, so each design has 39 columns of 2,000."""
    frame = _frame(n=2_000)
    rng = np.random.default_rng(23)
    for index in range(4, 9):
        frame[f"X{index}"] = rng.binomial(1, 0.5, len(frame))
    for index in range(30):
        frame[f"Z{index}"] = rng.normal(size=len(frame))
    covariates = ("W", "V", *(f"Z{index}" for index in range(30)))
    return frame, {
        "candidates": tuple(f"X{index}" for index in range(1, 9)),
        "covariates": covariates,
    }


def test_a_ranking_pickles_and_copies_with_one_store() -> None:
    """Test 8: a pickled or deep-copied ranking keeps one read-only store and rebuilds the
    same fits; a pickle that held each candidate's design would exceed the bound."""
    frame, extra = _wide_frame()
    result = _run(frame, keep_fits=True, **extra)
    kept = result.kept_fits
    assert isinstance(kept, _KeptFits)
    store = sum(column.nbytes for column in kept._store.columns.values())
    bound = store + len(kept) * 30 * 8 * len(frame)
    dumped = pickle.dumps(result)
    assert len(dumped) < bound
    for copied in (pickle.loads(dumped), copy.deepcopy(result)):
        assert isinstance(copied.kept_fits, _KeptFits)
        assert not any(
            column.flags.writeable for column in copied.kept_fits._store.columns.values()
        )
        for name in result.fits:
            _same(copied.fits[name], result.fits[name], cache="skip")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(ranking_module, "_without_design", lambda fit, *_, **__: fit)
        unstripped = _run(frame, keep_fits=True, **extra)
    assert len(pickle.dumps(unstripped)) > bound


# Test 5: the rebuild bound.  Each composed call visits each candidate a bounded number of
# times, whatever the number of operations it runs.


def _five_candidates() -> tuple[pd.DataFrame, dict[str, Any]]:
    frame = _frame()
    rng = np.random.default_rng(55)
    frame["X4"] = rng.binomial(1, 0.3, len(frame))
    frame["X5"] = rng.binomial(1, 0.6, len(frame))
    return frame, {"candidates": ("X1", "X2", "X3", "X4", "X5")}


REBUILT = {"plain": FIXTURES["plain"], "five candidates": _five_candidates}


def _counting_designs(patch: pytest.MonkeyPatch) -> list[int]:
    """Patch the store to count the designs it builds."""
    calls: list[int] = []
    original = _CovariateStore.design

    def design(self: _CovariateStore, *args: Any, **kwargs: Any) -> np.ndarray:
        calls.append(1)
        return original(self, *args, **kwargs)

    patch.setattr(_CovariateStore, "design", design)
    return calls


def _rebuilds(calls: list[int], call: Callable[[], Any]) -> int:
    calls.clear()
    call()
    return len(calls)


def _pin_interpreted(operation: str, report: Any, result: Any, arguments: Mapping[str, Any]) -> Any:
    """The base's reading of a composed report: each candidate's against its rebuilt fit."""
    if not isinstance(report, assessment.CandidateReports):
        return assessment.INTERPRETERS[operation](report, result, arguments)
    return assessment._combined_candidate_item(
        operation,
        {
            candidate: assessment.INTERPRETERS[operation](
                each.to_frame() if isinstance(each, assessment.TruncationCurve) else each,
                result.kept_fits[candidate],
                arguments,
            )
            for candidate, each in report.items()
        },
    )


def _pin_effective_arguments(
    self: Any,
    operation: str,
    kwargs: Mapping[str, Any],
    report: Any,
    *,
    args: tuple[Any, ...] = (),
) -> dict[str, Any]:
    """The base's effective arguments of a composed report: its first candidate's."""
    first = next(iter(self._result.kept_fits))
    own = report[first] if isinstance(report, assessment.CandidateReports) else None
    facade = getattr(self._result.kept_fits[first], self._attribute)
    effective: dict[str, Any] = facade._effective_arguments(operation, kwargs, own, args=args)
    return effective


def _operation_major(patch: pytest.MonkeyPatch) -> None:
    """Restore the base's order: each operation over every candidate, one after another."""
    base = assessment._CapabilityFacade._compose_report
    patch.setattr(composer._CandidateFacade, "_compose_report", base)
    patch.setattr(
        composer._CandidateFacade, "_effective_arguments", _pin_effective_arguments, raising=False
    )
    for name in ("_validation_items", "_validated_with"):
        patch.setattr(composer.CandidateDiagnostics, name, getattr(DiagnosticsFacade, name))
    patch.setattr(assessment, "_interpreted", _pin_interpreted)


def _rows_of(report: Any) -> list[tuple[Any, ...]]:
    sections = (report.validation, report.diagnostics, report.sensitivity)
    return [
        (
            item.name,
            item.status,
            item.detail,
            item.next_steps,
            dict(item.arguments),
            item.refusal,
            pickle.dumps(item._report),
        )
        for section in sections
        for item in section.items
    ]


@pytest.mark.parametrize("fixture", list(REBUILT))
def test_each_composed_call_rebuilds_each_candidate_a_bounded_number_of_times(
    fixture: str,
) -> None:
    """Test 5: the bound table, on a fresh ranking and once the records exist."""
    frame, extra = REBUILT[fixture]()
    m = len(extra.get("candidates", ("X1", "X2", "X3")))
    with pytest.MonkeyPatch.context() as patch:
        calls = _counting_designs(patch)
        result = _run(frame, keep_fits=True, **extra)
        diagnostics = result.diagnostics
        # The first call also builds the records: one visit each, then a gate and a run.
        assert _rebuilds(calls, diagnostics.score_equations) <= 3 * m
        assert _rebuilds(calls, diagnostics.score_equations) <= 2 * m
        assert _rebuilds(calls, result.validate) <= 2 * m
        assert _rebuilds(calls, diagnostics.planned_refits) <= m
        assert _rebuilds(calls, lambda: result.replayability) <= m
        # The records of both surfaces exist before this ``assess``.
        assert result.sensitivity.capabilities
        assert _rebuilds(calls, result.assess) <= 6 * m
        # An arguments block is cleared on each candidate in one more visit.
        block = {"omitted_confounding": {"cf_y": 0.05, "cf_d": 0.05}}
        assert _rebuilds(calls, lambda: result.assess(arguments=block)) <= 7 * m
        fresh = _run(frame, keep_fits=True, **extra)
        assert _rebuilds(calls, fresh.assess) <= 8 * m


@pytest.mark.parametrize("fixture", list(REBUILT))
def test_a_repeated_composed_call_is_answered_from_the_runs_cache(fixture: str) -> None:
    """The same request again rebuilds no candidate and returns the same reports, as a point
    fit's cache answers it; a new request still visits each candidate twice."""
    frame, extra = REBUILT[fixture]()
    m = len(extra.get("candidates", ("X1", "X2", "X3")))
    requests: dict[str, Callable[[Any], Any]] = {
        "omitted_confounding": lambda r: r.sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05),
        "evalue": lambda r: r.sensitivity.evalue(),
        "score_equations": lambda r: r.diagnostics.score_equations(),
        "support": lambda r: r.diagnostics.support(),
    }
    with pytest.MonkeyPatch.context() as patch:
        calls = _counting_designs(patch)
        result = _run(frame, keep_fits=True, **extra)
        assert result.diagnostics.capabilities and result.sensitivity.capabilities
        for name, request in requests.items():
            first: list[Any] = []
            again: list[Any] = []
            calls.clear()
            first.append(request(result))
            assert len(calls) <= 2 * m, name
            calls.clear()
            again.append(request(result))
            assert len(calls) == 0, name
            assert pickle.dumps(again[0]) == pickle.dumps(first[0]), name
            # Each answer is the caller's own copy of the filed one.
            assert again[0] is not first[0], name
        other = lambda: result.sensitivity.omitted_confounding(cf_y=0.04, cf_d=0.05)  # noqa: E731
        assert 0 < _rebuilds(calls, other) <= 2 * m


@pytest.mark.parametrize("fixture", list(REBUILT))
def test_the_candidate_major_report_is_the_operation_major_one(fixture: str) -> None:
    """Test 5: visiting candidate by candidate reports what operation by operation did, and
    the count sees the operation-major order (its deliberate-mutation control)."""
    frame, extra = REBUILT[fixture]()
    m = len(extra.get("candidates", ("X1", "X2", "X3")))
    with pytest.MonkeyPatch.context() as patch:
        calls = _counting_designs(patch)
        fixed = _run(frame, keep_fits=True, **extra)
        expected = _rows_of(fixed.assess())
        _operation_major(patch)
        pinned = _run(frame, keep_fits=True, **extra)
        assert pinned.diagnostics.capabilities and pinned.sensitivity.capabilities
        rows: list[Any] = []
        assert _rebuilds(calls, lambda: rows.extend(_rows_of(pinned.assess()))) > 6 * m
        assert rows == expected


def test_a_gate_refusal_comes_first_in_declared_order_and_before_any_run() -> None:
    """Test 5: X2 refuses ``support`` and X3 refuses ``score_equations``, declared first;
    validation raises X3's refusal, as the operation-major order does, and runs nothing."""
    original = DiagnosticsFacade._require_call
    refused = {"X2": "support", "X3": "score_equations"}
    ran: list[str] = []

    def require_call(self: Any, operation: str, args: Any, kwargs: Any) -> None:
        if refused.get(self._result.data.treatment_name) == operation:
            raise CapabilityError(
                f"{operation} refused here", reason=RefusalReason.INVALID_DECLARATION
            )
        original(self, operation, args, kwargs)

    def counted(operation: str) -> Callable[..., Any]:
        run = getattr(DiagnosticsFacade, operation)

        def call(self: Any, *args: Any, **kwargs: Any) -> Any:
            ran.append(operation)
            return run(self, *args, **kwargs)

        return call

    messages = []
    for operation_major in (False, True):
        result = _run(_frame(), keep_fits=True)
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(DiagnosticsFacade, "_require_call", require_call)
            for operation in ("score_equations", "support", "nuisance_models"):
                patch.setattr(DiagnosticsFacade, operation, counted(operation))
            if operation_major:
                _operation_major(patch)
            with pytest.raises(CapabilityError, match="score_equations refused here") as raised:
                result.validate()
        assert "X3" in str(raised.value) and "X2" not in str(raised.value)
        assert ran == []
        messages.append(str(raised.value))
        if not operation_major:
            # The candidate's own error holds no frame, but keeps its traceback as text.
            cause = raised.value.__cause__
            assert cause is not None and cause.__traceback__ is None
            assert any("in require_call" in note for note in getattr(cause, "__notes__", ()))
    assert messages[0] == messages[1]


def _trims_once_designs_are_gone(patch: pytest.MonkeyPatch) -> tuple[list[Any], list[int]]:
    """Patch the store and the heap trim: each trim records the designs built so far.

    The trim asserts that the last design is already unreachable, so a trim made while a
    visit still holds its fit, or before any design, fails.
    """
    designs: list[weakref.ref[np.ndarray]] = []
    original = _CovariateStore.design

    def design(self: _CovariateStore, *args: Any, **kwargs: Any) -> np.ndarray:
        built: np.ndarray = original(self, *args, **kwargs)
        designs.append(weakref.ref(built))
        return built

    trimmed: list[int] = []

    def trim(pad: int) -> int:
        assert pad == 0
        assert designs, "the heap is returned before any design is built"
        assert designs[-1]() is None, "the heap is returned while the design is still held"
        trimmed.append(len(designs))
        return 1

    patch.setattr(_CovariateStore, "design", design)
    patch.setattr(memory_module, "_malloc_trim", lambda: trim)
    return designs, trimmed


@pytest.mark.parametrize("fixture", list(REBUILT))
def test_each_visit_returns_the_freed_heap_once_its_design_is_gone(fixture: str) -> None:
    """A composed pass hands the freed heap back after every rebuild, not before or never.

    On glibc, the reports a pass keeps between candidates pin the heap, and each rebuilt
    design's freed pages stayed resident: ``assess`` over 100 candidates at 100,000 rows rose
    about 1.7 GB above its live bytes (X160-F2 reruns). Each visit and each record therefore
    returns the freed heap once its design is unreachable. With the cycle collector off,
    ``assess`` must also free every fit by reference counting alone: a closure over the fit
    handed to scipy's root finders (which wrap it in a self-referencing closure) needed a
    collection, and this fails if one comes back.
    """
    frame, extra = REBUILT[fixture]()
    result = _run(frame, keep_fits=True, **extra)
    collections: list[str] = []

    def watch(phase: str, info: dict[str, Any]) -> None:
        if phase == "start":
            collections.append(phase)

    with pytest.MonkeyPatch.context() as patch:
        designs, trimmed = _trims_once_designs_are_gone(patch)
        gc.collect()
        gc.disable()
        gc.callbacks.append(watch)
        try:
            result.assess()
        finally:
            gc.callbacks.remove(watch)
            gc.enable()
    assert designs
    assert trimmed == list(range(1, len(designs) + 1))
    assert collections == []


def test_a_fit_held_by_a_cycle_is_collected_before_the_heap_is_returned() -> None:
    """``tipping_gamma``'s crossing search keeps the fit in a recursive closure.

    Only the cycle collector frees such a fit, so the visit collects it before trimming;
    otherwise its design's pages would wait for a later collection and trim.
    """
    frame = _frame(n=300)
    missing = np.random.default_rng(1).random(len(frame)) < 0.2
    frame["D"] = (~missing).astype(int)
    frame.loc[missing, "Y"] = np.nan
    result = _run(frame, keep_fits=True, delta="D")
    with pytest.MonkeyPatch.context() as patch:
        designs, trimmed = _trims_once_designs_are_gone(patch)
        gc.collect()
        gc.disable()
        try:
            result.sensitivity.tipping_gamma()
        finally:
            gc.enable()
    assert designs
    assert trimmed[-1] == len(designs)
