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
- the analytic route keeps the point model alone;
- the shipped constants are the fit script's on the committed records
  (``tests/diagnostics/x141_riesz_memory/records.jsonl``): every reading lies under its
  unmargined prediction, no prediction over a 64 MiB reading exceeds it by more than
  :data:`~cleverly.riesz._memory.FACTOR`, and dropping any fitted term leaves a reading above its
  unmargined prediction.
"""

from __future__ import annotations

import dataclasses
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
from tests.diagnostics.x141_riesz_memory import fit as riesz_fit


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


def test_the_point_route_refuses_below_its_prediction_before_any_learner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    effect = _point()
    note = _memory_note(_quiet(effect.planned_fits, _point_method()))
    assert "the direct Riesz representer's fits" in note
    predicted = _predicted(note)
    # The five equally sized folds use three continuous columns each. Deliberately omit
    # sorted support from the preview to expose the exact change in the binding budget.
    with monkeypatch.context() as patch:
        patch.setattr(riesz_memory, "fold_size", lambda d, tuning: (d.n_columns, d.n_train, 0))
        omitted = _predicted(_memory_note(_quiet(effect.planned_fits, _point_method())))
    assert predicted - omitted == 51_840  # 1.35 * 8 * 1,600 * 3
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
    # The fixture's nodes reach the linear program, within the 8 MiB the figure reserves.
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


def _wide_basis(p: int, d: int = 3) -> Any:
    from cleverly.bases import UserBasis

    weights = np.random.default_rng(1).normal(size=(d, p - 1))

    def cosines(values: Any) -> np.ndarray:
        x = np.column_stack([np.asarray(values[f"x{j}"], dtype=float) for j in range(d)])
        return np.cos(x @ weights)

    return UserBasis(
        cosines,
        terms=tuple(f"f{j}" for j in range(p - 1)),
        columns=tuple(f"x{j}" for j in range(d)),
        basis_kind="known",
    )


def test_a_budget_that_drops_the_cache_is_the_figure_the_preview_and_the_fit_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Implementation review 3, M1 and M3. A budget whose quarter is below the appendix
    tuning's cache (``16 m n_train p`` bytes) admits the fit without it: the preview and the
    fit read the one threshold, every block the fit builds (each outer fold, each inner set)
    drops its cache, and the phase runs once, in the outer fit."""
    counts: list[riesz_memory.StageCounts] = []
    phase = riesz_memory.largest_phase

    def spy(stage: riesz_memory.StageCounts, dictionaries: Any) -> float:
        counts.append(stage)
        return phase(stage, dictionaries)

    monkeypatch.setattr(riesz_memory, "largest_phase", spy)
    effect = _point(20_000)
    method = _point_method(representer=DirectRiesz(dictionary=_wide_basis(150), tuning="appendix"))
    # With a one-byte budget nothing is cached: the figure without the cache.
    _quiet(effect.planned_fits, method.with_overrides(max_memory_bytes=1))
    uncached = counts[-1]
    assert not uncached.cached
    cache = 16 * uncached.members * uncached.n_train * uncached.p
    figure = _predicted(
        _memory_note(_quiet(effect.planned_fits, method.with_overrides(max_memory_bytes=1)))
    )
    assert figure < 4 * cache, "the fixture must drop the cache at its own figure"
    note = _memory_note(_quiet(effect.planned_fits, method.with_overrides(max_memory_bytes=figure)))
    assert _predicted(note) == figure
    with pytest.raises(PointMemoryError) as refused:
        _quiet(effect.estimate, method.with_overrides(max_memory_bytes=figure - 1))
    assert refused.value.predicted == figure
    seen: list[bool] = []
    init = _moments.Blocks.__init__

    def record(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        seen.append(self.cached)

    monkeypatch.setattr(_moments.Blocks, "__init__", record)
    counts.clear()
    _quiet(effect.estimate, method.with_overrides(max_memory_bytes=figure))
    assert seen and not any(seen)
    assert len(counts) == 1


def test_the_regimen_route_applies_its_threshold_to_every_node_fit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The regimen route's check sets the threshold and every node fit's blocks read it: a
    threshold of 0 drops every cache, where the context's default would keep them all."""
    from cleverly.riesz import longitudinal as riesz_longitudinal

    monkeypatch.setattr(riesz_longitudinal, "cache_threshold", lambda budget: 0)
    seen: list[bool] = []
    init = _moments.Blocks.__init__

    def record(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        seen.append(self.cached)

    monkeypatch.setattr(_moments.Blocks, "__init__", record)
    effect = _regimen()
    _quiet(effect.estimate, _regimen_method(representer=DirectRiesz(tuning="appendix")))
    assert seen and not any(seen)


# ------------------------------------------------------------------ the phase's terms


def _stage(**changes: Any) -> riesz_memory.StageCounts:
    base = {
        "n": 20_000,
        "p": 1_500,
        "n_train": 10_000,
        "members": 2,
        "inner_folds": 5,
        "tuning": "theorem",
        "program": True,
        "cache_threshold": 0,
    }
    return riesz_memory.StageCounts(**{**base, **changes})


def test_the_accumulators_and_triangles_grow_with_the_arms_and_not_with_the_policies() -> None:
    """Implementation review 3, B1: each arm sums its own Gram (an unpacked accumulator, its
    packed copy, one packed triangle per inner fold); policies share one of each."""
    p2 = 1_500.0**2
    for members in (2, 6, 10):
        arms = riesz_memory.terms(_stage(members=members))
        assert arms["accumulators"] == 12 * p2 * members
        assert arms["triangles"] == 4 * p2 * 5 * members
        policies = riesz_memory.terms(_stage(members=members, shared=True))
        assert policies["accumulators"] == 12 * p2
        assert policies["triangles"] == 4 * p2 * 5
    fixed = riesz_memory.terms(_stage(inner_folds=0))
    assert fixed["triangles"] == 4 * p2 * 2


def test_the_exact_terms_carry_a_coefficient_of_at_least_one() -> None:
    assert set(riesz_memory.EXACT) <= set(riesz_memory.COEFFICIENTS)
    assert all(riesz_memory.COEFFICIENTS[key] >= 1.0 for key in riesz_memory.EXACT)


def test_the_history_is_counted_exactly_outside_the_fitted_terms() -> None:
    plain = _stage()
    held = _stage(history=123_456.0)
    assert riesz_memory.terms(held) == riesz_memory.terms(plain)
    assert riesz_memory.phase_bytes(held) - riesz_memory.phase_bytes(plain) == 123_456.0


def test_the_point_history_counts_each_policy_state(monkeypatch: pytest.MonkeyPatch) -> None:
    """Implementation review 3, M4 (and review 4, m1): two shift policies hold the observed
    history with the dose twice and one state each, every one ``n x (d + 1)``, and one cell vector each; an arm fit holds
    its cells only (its states are the covariates)."""
    from cleverly import ModifiedTreatmentPolicy
    from cleverly.interventions import Shift, Support

    seen: list[riesz_memory.StageCounts] = []
    phases: list[float] = []
    phase = riesz_memory.largest_phase

    def spy(stage: riesz_memory.StageCounts, dictionaries: Any) -> float:
        seen.append(stage)
        phases.append(phase(stage, dictionaries))
        return phases[-1]

    monkeypatch.setattr(riesz_memory, "largest_phase", spy)
    n = 1_000
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    dose = 2 + 0.4 * np.tanh(x[:, 0]) + rng.uniform(-1.4, 1.4, size=n)
    y = rng.binomial(1, expit(0.3 * dose))
    frame = pd.DataFrame(x, columns=["x0", "x1", "x2"]).assign(a=dose, y=y)
    design = PointTreatment(
        outcome="y",
        treatment="a",
        adjustment=["x0", "x1", "x2"],
        treatment_kind="continuous",
        treatment_support=Support(-1.0, 7.0),
    )
    effect = CausalStudy(frame, design=design).identify(
        ModifiedTreatmentPolicy([Shift(0.5, cap=None), Shift(1.0, cap=None)])
    )
    _quiet(effect.planned_fits, _point_method())
    (stage,) = seen
    assert stage.shared and stage.members == 2
    assert stage.digests == 32 * (4 + 5)
    assert stage.history == 8 * n * 4 * (2 + 2) + 8 * n * 2
    seen.clear()
    _quiet(_point(n).planned_fits, _point_method())
    (stage,) = seen
    assert not stage.shared and stage.history == 8 * n * stage.members

    # Each policy reads four continuous columns. At p=3 the one-column start shares
    # one backing matrix. At p=9 two distinct matrices supply the three-column starts.
    # The full five columns fit at p=17 and need no padding.
    for p, copies, k, tuning in (
        (3, 1, 0, "appendix"),
        (9, 2, 2, "appendix"),
        (17, 0, 4, "appendix"),
        (3, 0, 0, "theorem"),
    ):
        for block in (137, 600):
            monkeypatch.setattr(_moments, "_BLOCK_ROWS", block)
            strategy = DirectRiesz(dictionary=_wide_basis(p), tuning=tuning)
            _quiet(effect.planned_fits, _point_method(representer=strategy))
            stage = seen[-1]
            assert stage.p == p and stage.n_train == 800
            support = 8 * 800 * k
            backing = 8 * min(800, 2 * block) * 5 * copies
            assert phases[-1] == (
                riesz_memory.phase_bytes(stage) + support + backing + 8 * n + 32 * (4 + 5)
            )


def test_policy_phase_combines_independent_maxima() -> None:
    stage = _stage(p=100, n_train=2000, shared=True, tuning="appendix", digests=384)
    folds = [(100, 1000, 16_000, 80_000), (80, 2000, 32_000, 64_000)]
    assert riesz_memory.largest_phase(stage, folds) == (
        riesz_memory.phase_bytes(stage) + 32_000 + 80_000 + 8 * 4096 + 384
    )


def test_support_competes_by_fold_and_digests_accumulate() -> None:
    template = _stage(p=370, n_train=27_000, tuning="appendix", cache_threshold=300 * 2**20)
    wide = dataclasses.replace(template, n_train=8_106)
    narrow = dataclasses.replace(template, p=344)
    assert narrow.cached and not template.cached
    folds = [(370, 8_106, 8 * 8_106 * 8), (344, 27_000, 8 * 27_000 * 2)]
    peak = max(fold[2] for fold in folds)
    for threshold in (0, template.cache_threshold):

        def price(stage: riesz_memory.StageCounts, threshold: int = threshold) -> float:
            return riesz_memory.phase_bytes(dataclasses.replace(stage, cache_threshold=threshold))

        expected = max(
            price(template) + peak, price(wide) + folds[0][2], price(narrow) + folds[1][2]
        )
        assert expected == (price(narrow) + folds[1][2] if threshold else price(template) + peak)
        counts = dataclasses.replace(template, cache_threshold=threshold, digests=640)
        assert riesz_memory.largest_phase(counts, folds) == expected + 640 + 8 * 4096


def test_digest_bytes_count_each_included_node_and_skip_discrete_stages() -> None:
    from cleverly.riesz.dictionary import fit_dictionary

    history = np.zeros((10, 3))
    horizons = (1, 2, 4)
    for time, c, copies in [(1, 1, 3), (2, 2, 2), (3, 0, 1), (4, 3, 1)]:
        d = fit_dictionary(
            None,
            history,
            np.ones(10, dtype=bool),
            names=("x", "y", "z"),
            declared_continuous=tuple(i < c for i in range(3)),
            n_max=10,
        )
        assert riesz_memory.digest_bytes((d, d), time=time, horizons=horizons) == (
            32 * (c + 2) * copies if c else 0
        )


@pytest.mark.parametrize("route", ["arms", "theorem", "appendix", "regimen"])
def test_repeated_preview_prices_only_active_support(
    monkeypatch: pytest.MonkeyPatch, route: str
) -> None:
    seen: list[tuple[riesz_memory.StageCounts, Any, float]] = []
    phase = riesz_memory.largest_phase

    def spy(stage: riesz_memory.StageCounts, dictionaries: Any) -> float:
        value = phase(stage, dictionaries)
        seen.append((stage, dictionaries, value))
        return value

    monkeypatch.setattr(riesz_memory, "largest_phase", spy)
    n = 1000
    if route == "regimen":
        effect = _regimen(n)
        method = _regimen_method(repeats=3)
        stages, k = 3 * 2 * 2, 3
    else:
        effect = _point(n)
        strategy = DirectRiesz()
        if route in ("theorem", "appendix"):
            strategy = DirectRiesz(dictionary=_wide_basis(9), tuning=route)
        method = _point_method(repeats=3, representer=strategy)
        stages, k = 3, {"arms": 3, "theorem": 0, "appendix": 2}[route]
    _quiet(effect.planned_fits, method)
    ((counts, folds, total),) = seen
    digests = stages * 32 * (3 + 5)
    assert counts.digests == digests
    assert len(folds) == stages * 5
    assert all(
        support == np.empty((rows, k), dtype=np.float64).nbytes for _, rows, support in folds
    )
    plain = dataclasses.replace(counts, digests=0)
    assert total == riesz_memory.phase_bytes(plain) + 8 * counts.n_train * k + 8 * n + digests


def _readings() -> tuple[list[str], np.ndarray, np.ndarray]:
    rows = riesz_fit.readings()
    names = [name for name, _, _ in rows]
    terms = np.array([values for _, values, _ in rows])
    peaks = np.array([max(peak, 1.0) for *_, peak in rows])
    return names, terms, peaks


def test_the_shipped_constants_are_the_linear_program_of_the_records() -> None:
    coefficients, margin, factor = riesz_fit.fit(riesz_fit.readings())
    shipped = [riesz_memory.COEFFICIENTS[key] for key in riesz_fit.TERMS]
    assert np.allclose(coefficients, shipped, rtol=0, atol=1e-9)
    assert margin == riesz_memory.MARGIN
    assert factor == riesz_memory.FACTOR


def test_every_reading_is_covered_and_the_factor_holds() -> None:
    _names, terms, peaks = _readings()
    shipped = np.array([riesz_memory.COEFFICIENTS[key] for key in riesz_fit.TERMS])
    predicted = terms @ shipped
    assert np.all(predicted >= peaks * (1 - 1e-12))
    setting = peaks >= riesz_fit.SETTING
    assert setting.sum() >= 10
    # Confirmation review M1: the factor the refusal states is the guard's own, which counts no
    # program before the first learner.
    upfront = riesz_fit.upfront(terms, shipped)
    assert np.max(riesz_memory.MARGIN * upfront[setting] / peaks[setting]) <= riesz_memory.FACTOR


#: The term no reading exercises: HiGHS's fixed part, which the program's own readings carry.
UNMEASURED = ("solver",)


@pytest.mark.parametrize("term", [key for key in riesz_fit.TERMS if key not in UNMEASURED])
def test_a_dropped_term_breaks_the_bound(term: str) -> None:
    """A witness that each term carries a reading: without it some reading exceeds its
    prediction before the margin, the bound the linear program holds. The ``program`` term's
    readings are the linear program's own (``program.jsonl``) beside the grid's."""
    import json

    _names, terms, peaks = _readings()
    shipped = np.array(
        [0.0 if key == term else riesz_memory.COEFFICIENTS[key] for key in riesz_fit.TERMS]
    )
    broken = bool(np.any(terms @ shipped < peaks * (1 - 1e-9)))
    if term == "program":
        readings = riesz_fit.PROGRAM.read_text().splitlines()
        broken = broken or any(json.loads(line)["above"] > 0 for line in readings if line)
    assert broken


def test_the_program_term_covers_the_linear_program_alone() -> None:
    """Implementation review 5, B1: the boundedness test's linear program needs up to about 27
    times its dense ``16 p^2`` term (scipy's conversion and HiGHS's copies). Its coefficient is the
    largest of its own readings (``program.jsonl``, up to the 4,096-column limit), every reading
    is covered, and halving the coefficient leaves one uncovered."""
    import json

    readings = [
        json.loads(line) for line in riesz_fit.PROGRAM.read_text().splitlines() if line.strip()
    ]
    assert max(r["p"] for r in readings) >= 4_096
    coefficient = riesz_memory.COEFFICIENTS["program"]
    assert coefficient == riesz_fit.program_floor()
    assert "program" in riesz_memory.EXACT
    for r in readings:
        assert r["linprog"] == 1
        assert coefficient * 16.0 * r["p"] ** 2 >= r["above"], (r["p"], r["k"])
    assert any(coefficient / 2 * 16.0 * r["p"] ** 2 < r["above"] for r in readings)


def test_a_narrower_dictionary_that_caches_sets_the_phase() -> None:
    """Implementation review 4, M2: the cache is decided per planned dictionary. With the
    maxima of columns and rows together the cache does not fit, while a narrower node's does:
    the phase is that node's, cache included."""
    template = _stage(p=865, n_train=27_000, tuning="appendix", cache_threshold=300 * 2**20)
    assert not template.cached
    wide = dataclasses.replace(template, p=865, n_train=8_106)
    narrow = dataclasses.replace(template, p=344, n_train=27_000)
    assert narrow.cached
    assert riesz_memory.terms(narrow)["block"] >= 16 * 2 * 27_000 * 344
    largest = riesz_memory.largest_phase(template, [(865, 8_106), (344, 27_000)])
    assert largest == max(riesz_memory.phase_bytes(stage) for stage in (template, wide, narrow))


def test_clustered_rows_count_a_block_of_every_training_row() -> None:
    """Implementation review 4, m2: inner folds deal whole clusters, so one can hold nearly
    every training row; a clustered stage's block is not divided by the inner folds."""
    plain = riesz_memory.terms(_stage(p=50, n_train=20_000))
    clustered = riesz_memory.terms(_stage(p=50, n_train=20_000, clustered=True))
    assert clustered["block"] > plain["block"]


# ------------------------------------------------------------------ the linear program's check


def _program_readings() -> list[dict[str, Any]]:
    import json

    lines = riesz_fit.PROGRAM.read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def test_the_program_s_size_covers_its_readings_at_their_rank() -> None:
    """Confirmation review M1: the program is priced from its exact columns and rank when it
    runs. :data:`PROGRAM` is the largest reading over ``16 p (k + 1)``, rounded up to a
    hundredth, so every reading is covered and a hundredth less leaves one uncovered."""
    readings = _program_readings()
    ratio = max(r["above"] / (16.0 * r["p"] * (r["k"] + 1)) for r in readings)
    assert np.ceil(ratio * 100 - 1e-9) / 100 == riesz_memory.PROGRAM
    for r in readings:
        assert riesz_memory.program_bytes(r["p"], r["k"]) >= r["above"], (r["p"], r["k"])
    assert any(
        (riesz_memory.PROGRAM - 0.01) * 16.0 * r["p"] * (r["k"] + 1) < r["above"] for r in readings
    )


def _singular(p: int = 300, k: int = 120) -> tuple[Any, np.ndarray]:
    """A Boundedness test that reaches its linear program (``program.py``'s construction)."""
    from cleverly.riesz import min_distance

    rng = np.random.default_rng(0)
    q, _ = np.linalg.qr(rng.normal(size=(p, k)))
    gram = (q * rng.uniform(0.5, 2.0, k)) @ q.T
    test = min_distance.Boundedness(gram, rng.normal(size=p))
    outside = np.abs(test._outside)
    low, high = float(outside @ outside) / float(outside.sum()), float(outside.max())
    return test, np.full(p, (low * high) ** 0.5)


def test_the_program_is_checked_before_it_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Under ``max_memory_bytes`` the need is the admitted phase with the program in place of
    its ``eigh`` term; a budget one byte short refuses before ``linprog``, the need itself
    admits it, and outside a fit nothing is checked."""
    from cleverly.riesz import min_distance

    p, k = 300, 120
    calls: list[int] = []
    solve = min_distance.linprog

    def counted(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return solve(*args, **kwargs)

    monkeypatch.setattr(min_distance, "linprog", counted)
    phase = 64.0 * 2**20
    held = 32.0 * p * p + riesz_memory.program_allowance(p)
    assert riesz_memory.program_bytes(p, k) > held
    need = int(np.ceil(riesz_memory.MARGIN * (phase + riesz_memory.program_bytes(p, k) - held)))
    for error in (PointMemoryError, LongitudinalMemoryError):
        test, penalties = _singular(p, k)
        short = riesz_memory.ProgramLimit(budget=need - 1, phase=phase, error=error)
        with riesz_memory.program_limit(short), pytest.raises(error) as refused:
            test(penalties)
        assert calls == []
        assert refused.value.predicted == need
        assert refused.value.budget == need - 1
        message = str(refused.value)
        assert f"over {p:,} columns and a Gram of rank {k:,}" in message
        assert "during the fit" in message
        assert "AnalyticRepresenter()" in message
    test, penalties = _singular(p, k)
    with riesz_memory.program_limit(riesz_memory.ProgramLimit(need, phase, PointMemoryError)):
        test(penalties)
    assert calls == [1]
    _singular(p, k)[0](penalties)
    assert calls == [1, 1]


def test_without_a_budget_the_program_reads_the_memory_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without ``max_memory_bytes`` the program alone, with the margin, meets the memory
    available when it runs; a platform that reports none checks nothing."""
    from cleverly.utils import memory

    p, k = 300, 120
    need = int(np.ceil(riesz_memory.MARGIN * riesz_memory.program_bytes(p, k)))
    limit = riesz_memory.ProgramLimit(budget=None, phase=1e12, error=PointMemoryError)
    monkeypatch.setattr(memory, "available_memory", lambda: need - 1)
    with riesz_memory.program_limit(limit), pytest.raises(PointMemoryError) as refused:
        riesz_memory.check_program(p, k)
    assert refused.value.predicted == need
    assert "the memory available now" in str(refused.value)
    monkeypatch.setattr(memory, "available_memory", lambda: need)
    with riesz_memory.program_limit(limit):
        riesz_memory.check_program(p, k)
    monkeypatch.setattr(memory, "available_memory", lambda: None)
    with riesz_memory.program_limit(limit):
        riesz_memory.check_program(p, k)


def test_the_guards_leave_the_program_out_and_arm_its_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Confirmation review M1: the check before the first learner prices no program, so its
    factor is the one the records measure; every boundedness test of the fit then runs under
    the program's check, with the budget and the phase the fit was admitted with."""
    from cleverly.riesz import min_distance

    stages: list[riesz_memory.StageCounts] = []
    phase = riesz_memory.largest_phase

    def spied(counts: riesz_memory.StageCounts, dictionaries: Any) -> float:
        stages.append(counts)
        return phase(counts, dictionaries)

    limits: list[riesz_memory.ProgramLimit | None] = []
    build = min_distance.Boundedness.__init__

    def built(self: Any, *args: Any, **kwargs: Any) -> None:
        limits.append(riesz_memory._PROGRAM_LIMIT.get())
        build(self, *args, **kwargs)

    monkeypatch.setattr(riesz_memory, "largest_phase", spied)
    monkeypatch.setattr(min_distance.Boundedness, "__init__", built)
    budget = 64 * 2**30
    for effect, method, error in (
        (_point(), _point_method, PointMemoryError),
        (_regimen(), _regimen_method, LongitudinalMemoryError),
    ):
        stages.clear()
        limits.clear()
        _quiet(effect.estimate, method(max_memory_bytes=budget))
        assert stages and not any(stage.program for stage in stages)
        assert limits and all(limit is not None for limit in limits)
        assert {limit.error for limit in limits} == {error}  # type: ignore[union-attr]
        assert {limit.budget for limit in limits} == {budget}  # type: ignore[union-attr]
        assert all(limit.phase >= riesz_memory.phase_bytes(stages[0]) for limit in limits)  # type: ignore[union-attr]
    assert riesz_memory._PROGRAM_LIMIT.get() is None
