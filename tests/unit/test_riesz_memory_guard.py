"""The memory guards on the Riesz-representer TMLE (X141 part 2).

A direct fit's representer phase (:mod:`cleverly.riesz._memory`) joins the point guard on a
point treatment and the LTMLE guard on a regimen. The checks:

- each route refuses below its prediction before any learner and admits above it, and
  ``planned_fits`` reports the figure the fit checks;
- the phase sets the prediction on a wide direct fit, and the refusal names the representer's
  alternatives;
- an oversized dictionary gets the R-D4 refusal, never a memory one, on both routes, however
  small the budget (the dictionaries are sized before the memory figure);
- the block cache keeps its blocks only within ``min(budget / 4, 2 GiB)``, which the fit applies
  through its context, and the prediction counts the cache where the threshold keeps it;
- the analytic route keeps the point model alone.
"""

from __future__ import annotations

import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import (
    ATE,
    CausalStudy,
    LongitudinalTreatment,
    PointTreatment,
    RegimeContrast,
    RieszTMLEMethod,
)
from cleverly.estimators._memory import PointMemoryError
from cleverly.exceptions import CapabilityError
from cleverly.longitudinal._memory_guard import LongitudinalMemoryError
from cleverly.riesz import AnalyticRepresenter, DirectRiesz, _moments
from cleverly.riesz import _memory as riesz_memory
from cleverly.riesz._refusals import DICTIONARY_LIMIT


class _Counting(LogisticRegression):
    fits = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).fits += 1
        return super().fit(X, y, sample_weight=sample_weight)


class _Linear(LinearRegression):
    fits = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        type(self).fits += 1
        return super().fit(X, y, sample_weight=sample_weight)


def _point(n: int = 2_000, d: int = 3) -> Any:
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, d))
    names = [f"x{j}" for j in range(d)]
    a = rng.binomial(1, expit(0.4 * x[:, 0]))
    y = rng.binomial(1, expit(0.5 * a + 0.3 * x[:, 1]))
    frame = pd.DataFrame(x, columns=names).assign(a=a, y=y)
    design = PointTreatment(outcome="y", treatment="a", adjustment=names)
    return CausalStudy(frame, design=design).identify(ATE())


def _regimen(n: int = 1_000) -> Any:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(rng.normal(size=(n, 3)), columns=["W0", "W1", "W2"])
    state = 0.3 * frame["W0"].to_numpy()
    frame["A1"] = rng.binomial(1, expit(0.5 * state))
    frame["L2"] = rng.binomial(1, expit(state + 0.5 * frame["A1"]))
    frame["A2"] = rng.binomial(1, expit(0.5 * state + 0.4 * frame["L2"]))
    frame["Y"] = rng.binomial(1, expit(state + 0.5 * frame["A2"] - 0.5))
    design = LongitudinalTreatment(
        outcome="Y", treatment=["A1", "A2"], baseline=["W0", "W1", "W2"], time_varying=[[], ["L2"]]
    )
    return CausalStudy(frame, design=design).identify(
        RegimeContrast({"always": 1, "never": 0}, reference="never")
    )


def _quiet(call: Any, *args: Any, **kwargs: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call(*args, **kwargs)


def _memory_note(plan: Any) -> str:
    (note,) = [note for note in plan.notes if "predicted to need" in note]
    return str(note)


def _predicted(note: str) -> int:
    return int(re.search(r"\(([\d,]+) bytes\)", note).group(1).replace(",", ""))  # type: ignore[union-attr]


def _point_method(**overrides: Any) -> RieszTMLEMethod:
    return RieszTMLEMethod().with_overrides(
        outcome_learner=_Counting(), random_state=0, n_folds=5, **overrides
    )


def _regimen_method(**overrides: Any) -> RieszTMLEMethod:
    return RieszTMLEMethod().with_overrides(
        outcome_learner=_Linear(), pseudo_learner=_Linear(), random_state=0, n_folds=5, **overrides
    )


# ------------------------------------------------------------------ refuse and admit


def test_the_point_route_refuses_below_its_prediction_before_any_learner() -> None:
    effect = _point()
    note = _memory_note(_quiet(effect.planned_fits, _point_method()))
    assert "the direct Riesz representer's fits" in note
    predicted = _predicted(note)
    _Counting.fits = 0
    with pytest.raises(PointMemoryError) as refused:
        _quiet(effect.estimate, _point_method(max_memory_bytes=predicted - 1))
    assert _Counting.fits == 0
    assert refused.value.predicted == predicted
    assert "DirectRiesz(dictionary=)" in str(refused.value)
    assert "AnalyticRepresenter()" in str(refused.value)
    _quiet(effect.estimate, _point_method(max_memory_bytes=predicted))
    assert _Counting.fits > 0


def test_the_regimen_route_refuses_below_its_prediction_before_any_learner() -> None:
    effect = _regimen()
    note = _memory_note(_quiet(effect.planned_fits, _regimen_method()))
    assert "the direct Riesz representer's widest node fit" in note
    predicted = _predicted(note)
    _Linear.fits = 0
    with pytest.raises(LongitudinalMemoryError) as refused:
        _quiet(effect.estimate, _regimen_method(max_memory_bytes=predicted - 1))
    assert _Linear.fits == 0
    assert refused.value.predicted == predicted
    assert "AnalyticRepresenter()" in str(refused.value)
    _quiet(effect.estimate, _regimen_method(max_memory_bytes=predicted))
    assert _Linear.fits > 0


def test_the_phase_sets_a_wide_direct_fit_s_prediction() -> None:
    """At 1,729 declared columns the prediction holds at least one unpacked Gram, and the
    analytic route, which learns no representer, predicts less than the direct one."""
    effect = _point(4_000)
    note = _memory_note(_quiet(effect.planned_fits, _point_method()))
    p = 1 + 1_728
    from cleverly.bases import UserBasis

    weights = np.random.default_rng(1).normal(size=(3, p - 1))

    def cosines(values: Any) -> np.ndarray:
        x = np.column_stack([np.asarray(values[f"x{j}"], dtype=float) for j in range(3)])
        return np.cos(x @ weights)

    basis = UserBasis(
        cosines,
        terms=tuple(f"f{j}" for j in range(p - 1)),
        columns=("x0", "x1", "x2"),
        basis_kind="known",
    )
    wide = _point_method(representer=DirectRiesz(dictionary=basis))
    wide_note = _memory_note(_quiet(effect.planned_fits, wide))
    assert _predicted(wide_note) > max(16 * p * p, _predicted(note))
    analytic = _point_method(representer=AnalyticRepresenter())
    plain = _memory_note(_quiet(effect.planned_fits, analytic))
    assert "Riesz" not in plain and _predicted(plain) < _predicted(note)


# ------------------------------------------------------------------ R-D4 first


def _over_limit(n: int = 200) -> Any:
    rng = np.random.default_rng(19)
    columns = {f"W{c}": rng.uniform(-1, 1, n) for c in range(6)}
    columns["A"] = (rng.uniform(size=n) < 0.5).astype(float)
    columns["Y"] = (rng.uniform(size=n) < 0.5).astype(float)
    frame = pd.DataFrame(columns)
    adjustment = [f"W{c}" for c in range(6)]
    return CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=adjustment)
    ).identify(ATE())


def test_an_oversized_dictionary_gets_the_capability_refusal_under_any_budget() -> None:
    effect = _over_limit()
    method = _point_method(max_memory_bytes=1)
    _Counting.fits = 0
    with pytest.raises(CapabilityError) as fitted:
        _quiet(effect.estimate, method)
    with pytest.raises(CapabilityError) as planned:
        _quiet(effect.planned_fits, method)
    assert fitted.value.refusal.roadmap == "R2" and f"{DICTIONARY_LIMIT:,}" in str(fitted.value)
    assert planned.value.refusal == fitted.value.refusal
    assert _Counting.fits == 0


def test_an_oversized_node_dictionary_gets_the_capability_refusal_under_any_budget() -> None:
    rng = np.random.default_rng(1)
    n = 600
    frame = pd.DataFrame(rng.normal(size=(n, 6)), columns=[f"Z{c}" for c in range(6)])
    frame["A1"] = rng.binomial(1, 0.5, n)
    frame["L2"] = rng.normal(size=n)
    frame["A2"] = rng.binomial(1, 0.5, n)
    frame["Y"] = rng.binomial(1, 0.5, n)
    effect = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=[f"Z{c}" for c in range(6)],
            time_varying=[[], ["L2"]],
        ),
    ).identify(RegimeContrast({"always": 1, "never": 0}, reference="never"))
    method = _regimen_method(max_memory_bytes=1)
    _Linear.fits = 0
    with pytest.raises(CapabilityError) as fitted:
        _quiet(effect.estimate, method)
    with pytest.raises(CapabilityError) as planned:
        _quiet(effect.planned_fits, method)
    assert fitted.value.refusal.roadmap == "R2"
    assert planned.value.refusal == fitted.value.refusal
    assert _Linear.fits == 0


# ------------------------------------------------------------------ the block cache


def test_the_cache_threshold_is_a_quarter_of_the_budget_up_to_two_gib() -> None:
    assert _moments.cache_threshold(None) == _moments.CACHE_BYTES == 2 * 2**30
    assert _moments.cache_threshold(4 * 2**30) == 2**30
    assert _moments.cache_threshold(64 * 2**30) == 2 * 2**30
    assert _moments.cached(1_000, 100, 2, 16 * 2 * 1_000 * 100)
    assert not _moments.cached(1_000, 100, 2, 16 * 2 * 1_000 * 100 - 1)


def test_the_blocks_read_the_context_s_threshold() -> None:
    source = _moments.ArraySource(np.ones((50, 4)), np.ones((50, 4)))
    folds = np.zeros(50, dtype=np.int64)
    assert _moments.Blocks(source, folds, 1, cache=True).cached
    with _moments.cache_limit(16 * 50 * 4 - 1):
        assert not _moments.Blocks(source, folds, 1, cache=True).cached
    assert _moments.Blocks(source, folds, 1, cache=True).cached


def test_the_prediction_counts_the_cache_where_the_threshold_keeps_it() -> None:
    counts = riesz_memory.StageCounts(
        n=30_000,
        p=344,
        n_train=27_000,
        members=2,
        inner_folds=5,
        tuning="appendix",
        program=True,
        cache_threshold=_moments.CACHE_BYTES,
    )
    kept = riesz_memory.terms(counts)["block"]
    small = riesz_memory.terms(
        riesz_memory.StageCounts(**{**counts.__dict__, "cache_threshold": 1})
    )["block"]
    assert counts.cached and kept - small == 16 * 2 * 27_000 * 344


def test_a_fit_applies_the_threshold_its_budget_sets(monkeypatch: pytest.MonkeyPatch) -> None:
    """The outer fit's check sets the threshold from the budget, and the appendix route's
    blocks read it: twice the prediction keeps every cache at this size."""
    seen: list[bool] = []
    init = _moments.Blocks.__init__

    def record(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        seen.append(self.cached)

    monkeypatch.setattr(_moments.Blocks, "__init__", record)
    effect = _point(2_000)
    appendix = DirectRiesz(tuning="appendix")
    note = _memory_note(_quiet(effect.planned_fits, _point_method(representer=appendix)))
    budget = _predicted(note) * 2
    _quiet(effect.estimate, _point_method(representer=appendix, max_memory_bytes=budget))
    assert seen and all(seen)
