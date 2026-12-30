"""The memory preflight of a point-treatment fit (X136 B3, ``cleverly.estimators._memory``).

The guard predicts the peak of the arrays a fit holds and refuses, before any learner, a fit
predicted above ``max_memory_bytes`` or the memory available.  These tests hold it to:

- its calibration: the literals are what the generator reads off the records, and every traced
  cell's ``tracemalloc`` peak lies between ``peak`` and ``FACTOR * peak`` of the prediction;
- its terms: hand-computed golden predictions, and deliberate mutants of each term (the held
  design, the training rows, the concurrent folds, the band, the shared copies), each of which
  breaks a golden value or a bound;
- its place: exactly one check per outer fit, none from a refit, a replicate, a jackknife refit
  or the replay slot, and a fit whose nested refits would be refused by a check returns the
  same intervals;
- its scope: the engines and compositions it does not model refuse an explicit budget by name.
"""

from __future__ import annotations

import dataclasses
import json
import math
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.utils.memory as memory_module
from cleverly import CausalStudy, ConditionalContrast, PointTreatment, ReplicateDesign
from cleverly.bases import Additive, Linear, Modifiers, interactions
from cleverly.data import CausalData
from cleverly.effect_modification import EffectModification
from cleverly.estimators import TMLE, _memory
from cleverly.estimators._memory import PointCounts, PointMemoryError
from cleverly.exceptions import DataError, MethodConfigurationError, RefusalReason
from cleverly.interventions import LearnedRule
from cleverly.longitudinal import _memory_guard
from cleverly.methods import CollaborativeTMLEMethod, TMLEMethod
from tests.diagnostics.x136_point_memory import generate

MIB = 2**20


def _quiet(call: Callable[[], Any]) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


@pytest.fixture
def recorded(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The predictions the guard makes, in order."""
    seen: list[Any] = []
    original = _memory.predict

    def recording(counts: PointCounts) -> Any:
        prediction = original(counts)
        seen.append(prediction)
        return prediction

    monkeypatch.setattr(_memory, "predict", recording)
    return seen


# ------------------------------------------------------------------ calibration


def test_the_installed_constants_are_the_calibration_records() -> None:
    assert generate.constants() == (_memory.MARGIN, _memory.FACTOR)
    assert (_memory.MARGIN, _memory.FACTOR) == (1.35, 2.0)
    # The worker constants are the longitudinal guard's, moved here and shared, not copied.
    assert _memory_guard.WORKER_BYTES is _memory.WORKER_BYTES == 240 * MIB
    assert _memory_guard.HELPER_BYTES is _memory.HELPER_BYTES == 64 * MIB
    worker, helper, _ = __import__(
        "tests.diagnostics.x106_j2d_memory.generate", fromlist=["workers"]
    ).workers()
    assert (worker, helper) == (_memory.WORKER_BYTES, _memory.HELPER_BYTES)


def test_only_the_named_small_records_bound_from_below_only() -> None:
    names = {name for name, _, _, checked in generate.readings() if checked}
    assert set(generate.LOWER_ONLY) <= names
    assert generate.LOWER_ONLY == ("C-c30-p5", "C-c30-p20")


def test_every_checked_record_lies_in_the_stated_bound() -> None:
    for name, raw, peak, checked in generate.readings():
        predicted = _memory.MARGIN * raw
        if checked:
            assert peak <= predicted, name
            if generate.sets_factor(name):
                assert predicted <= _memory.FACTOR * peak, name
    # The default learner library's cell (CatBoost at 100,000 x 356) reads 0.70 of the
    # prediction: below the factor of 2 at which the plan adds an allowance (review 7, 6b).
    catboost = next(r for r in generate.readings() if r[0] == "point_tmle-R1")
    assert 0.5 < _memory.MARGIN * catboost[1] / catboost[2] < 1.0


@pytest.mark.parametrize(("name", "n", "p"), generate.SHAPES)
def test_the_traced_peak_lies_in_the_bound(name: str, n: int, p: int) -> None:
    peak, counts = generate.trace_cell(name, n, p)
    # trace_cell uses dataclasses.asdict, which also unpacks the nested record.
    if counts.get("projection") is not None:
        counts["projection"] = _memory._Projection(**counts["projection"])
    predicted = _memory.predict(PointCounts(**counts)).predicted
    assert peak <= predicted <= _memory.FACTOR * peak


# ------------------------------------------------------------------ golden predictions

GiB = 2**30
D100K = 8 * 100_000 * 356  # one 100,000 x 356 design
G100K = 9 * D100K // 10  # its training gather at ten folds
STARTED4 = 4 * 251_658_240 + 67_108_864
READING = 30 * 8 * 500_000  # the knot reading's blocks at their cap
KEPT = 3 * 8 * 100_000 * 25  # a density of 25 bins kept: probabilities, knots and links
KEPT200 = 3 * 8 * 100_000 * 200
RATIOS3 = 8 * 100_000 * 3 * 3
KEPT_SMALL = 20_000_000
BAND100K = _memory.band_bytes(
    100_000, 10_000
)  # read once, before any mutant patches it  # three branches' ratios at every branch

#: Counts and their predictions, computed by hand: ``1.35 * (max(phases) - msm) + msm``.
GOLDEN: dict[str, tuple[PointCounts, float]] = {
    "one worker": (
        PointCounts(n=100_000, width=356, folds=10, keys=5, estimates=1),
        1.35 * (G100K + 29 * 800_000),
    ),
    "four workers": (
        PointCounts(n=100_000, width=356, folds=10, keys=5, estimates=1, jobs=4),
        1.35 * (4 * G100K + D100K + STARTED4 + 29 * 800_000),
    ),
    "delta, four workers": (
        PointCounts(n=100_000, width=356, folds=10, keys=8, estimates=1, jobs=4, held=True),
        1.35 * (D100K + 4 * G100K + 3 * D100K + STARTED4 + 35 * 800_000),
    ),
    "four threads": (
        PointCounts(n=100_000, width=356, folds=10, keys=5, estimates=1, jobs=4, processes=False),
        1.35 * (4 * G100K + 29 * 800_000),
    ),
    "bootstrap, four workers": (
        PointCounts(n=100_000, width=356, folds=10, keys=5, estimates=1, jobs=4, bootstrap=4),
        1.35 * (4 * (D100K + 4 * G100K) + STARTED4 + 29 * 800_000),
    ),
    "band": (
        # The band's block at 20,000 rows: 32 MiB / 160,000 bytes, 209, down to 208.
        PointCounts(n=20_000, width=11, folds=10, keys=5, estimates=7, band=True),
        1.35 * (2 * 208 * 8 * 20_000 + 47 * 160_000),
    ),
    "jackknife": (
        # Clustered folds count every row as a training row.
        PointCounts(
            n=20_000, width=401, folds=10, keys=5, estimates=7, clustered=True, jackknife=40
        ),
        1.35 * (2 * 8 * 20_000 * 401 + 47 * 160_000),
    ),
    "continuous MSM": (
        PointCounts(n=1_000, width=4, folds=1, keys=5, estimates=2, msm=1_000_000, msm_copies=3),
        # The MSM term is its own bound, so the margin leaves it out.
        1.35 * (8 * 1_000 * 4 + 32 * 8_000) + 3_000_000,
    ),
    "four warm workers": (
        # A warm executor's workers are already outside the available memory.
        PointCounts(n=100_000, width=356, folds=10, keys=5, estimates=1, jobs=4, warm=4),
        1.35 * (4 * G100K + D100K + 29 * 800_000),
    ),
    "two of four workers warm": (
        PointCounts(n=100_000, width=356, folds=10, keys=5, estimates=1, jobs=4, warm=2),
        1.35 * (4 * G100K + D100K + 2 * 251_658_240 + 29 * 800_000),
    ),
    # X142 part 3: a continuous dose's mechanism.  Its phase is the fold fits at once, or the
    # knot reading beside two densities, plus the earlier draws' kept terms, the shared design,
    # the workers and the vectors; every draw's kept terms join the later phases.
    "density, four workers": (
        PointCounts(
            n=100_000,
            width=356,
            folds=10,
            keys=5,
            estimates=1,
            jobs=4,
            mechanism=GiB,
            reading=READING,
            kept_density=KEPT,
        ),
        1.35 * (4 * GiB + D100K + STARTED4 + 29 * 800_000),
    ),
    "density, two draws": (
        PointCounts(
            n=100_000,
            width=356,
            folds=10,
            keys=5,
            estimates=1,
            repeats=2,
            mechanism=GiB,
            reading=READING,
            kept_density=KEPT,
        ),
        1.35 * (GiB + KEPT + 42 * 800_000),
    ),
    "density, the knot reading": (
        PointCounts(
            n=100_000,
            width=356,
            folds=10,
            keys=5,
            estimates=1,
            mechanism=1,
            reading=READING,
            kept_density=KEPT200,
        ),
        1.35 * (READING + 2 * KEPT200 + 29 * 800_000),
    ),
    "classifier, four workers": (
        PointCounts(
            n=100_000,
            width=356,
            folds=10,
            keys=5,
            estimates=1,
            jobs=4,
            mechanism=GiB,
            kept_ratio=RATIOS3,
        ),
        1.35 * (4 * GiB + D100K + STARTED4 + 29 * 800_000),
    ),
    "classifier, the kept ratios": (
        PointCounts(
            n=100_000,
            width=356,
            folds=10,
            keys=5,
            estimates=1,
            jobs=4,
            mechanism=1,
            kept_ratio=RATIOS3,
        ),
        1.35 * (4 * G100K + D100K + STARTED4 + 29 * 800_000 + RATIOS3),
    ),
    "density, bootstrap": (
        PointCounts(
            n=100_000,
            width=356,
            folds=10,
            keys=5,
            estimates=1,
            jobs=4,
            bootstrap=4,
            mechanism=GiB,
            reading=READING,
            kept_density=KEPT,
        ),
        1.35 * (4 * (D100K + 4 * GiB) + KEPT + STARTED4 + 29 * 800_000),
    ),
    "density, jackknife": (
        # Each running refit fits its mechanism, then its outcome, beside the outer kept terms.
        PointCounts(
            n=100_000,
            width=356,
            folds=10,
            keys=5,
            estimates=1,
            clustered=True,
            jackknife=40,
            jobs=2,
            processes=False,
            mechanism=GiB,
            reading=READING,
            kept_density=KEPT,
        ),
        1.35 * (2 * (D100K + GiB) + KEPT + 29 * 800_000),
    ),
    "density, band": (
        # Every draw's kept terms are live while the band is built (one column, so the band
        # and not a gather sets the peak).
        PointCounts(
            n=100_000,
            width=1,
            folds=10,
            keys=5,
            estimates=7,
            band=True,
            mechanism=1,
            reading=1,
            kept_density=KEPT_SMALL,
        ),
        1.35 * (BAND100K + 47 * 800_000 + KEPT_SMALL),
    ),
    "continuous MSM, two draws": (
        # The first draw's MSM arrays are live while the second fits its density.
        PointCounts(
            n=1_000,
            width=4,
            folds=2,
            keys=5,
            estimates=2,
            repeats=2,
            jobs=2,
            processes=False,
            msm=1_000_000,
            msm_copies=2,
            mechanism=10_000_000,
            reading=30 * 8 * 12_000,
            kept_density=3 * 8 * 12_000,
        ),
        1.35 * (2 * 10_000_000 + 288_000 + 48 * 8_000) + 1_000_000,
    ),
    "continuous MSM, its density": (
        # The mechanism phase holds no MSM array, so the whole phase is margined.
        PointCounts(
            n=1_000,
            width=4,
            folds=1,
            keys=5,
            estimates=2,
            msm=1_000_000,
            msm_copies=3,
            mechanism=10_000_000,
            reading=30 * 8 * 12_000,
            kept_density=3 * 8 * 12_000,
        ),
        1.35 * (10_000_000 + 32 * 8_000),
    ),
}


def _golden_holds() -> bool:
    return all(
        abs(_memory.predict(counts).predicted - expected) <= 1
        for counts, expected in GOLDEN.values()
    )


def _bounds_hold() -> bool:
    """Every checked committed reading lies at or below its prediction."""
    return all(
        peak <= _memory.MARGIN * raw for _, raw, peak, checked in generate.readings() if checked
    )


def _projection_case(
    modifiers: int = 2,
    *,
    pairs: bool = False,
    levels: bool = False,
    singular: bool = False,
    **settings: Any,
) -> tuple[TMLE, CausalData]:
    n, width = (10_000, 100) if modifiers == 30 else (1000, max(3, modifiers))
    rng = np.random.default_rng(0)
    columns = [f"x{i}" for i in range(width)]
    frame = pd.DataFrame(rng.uniform(-1, 1, (n, width)), columns=columns)
    if singular:
        frame["x1"] = 0.5 * frame["x0"]
    frame["A"] = rng.binomial(1, 0.5, n)
    frame["Y"] = rng.binomial(1, 0.4 + 0.1 * frame.A + 0.1 * frame.x0)
    if levels:
        frame["Z"] = rng.binomial(1, 0.5, n)
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=columns, intermediate="Z" if levels else None
    )
    names = columns[:modifiers]
    basis = (
        interactions(Additive(*(Linear([name]) for name in names)), order=2)
        if pairs
        else Linear(names)
    )
    spec = EffectModification(basis, Modifiers(names, domains=dict.fromkeys(names, (-1.0, 1.0))))
    engine = TMLE(
        effect_modification=spec,
        outcome_learner=_Counting(),
        treatment_learner=_Counting(),
        intermediate_learner=_Counting() if levels else None,
        outcome_by_arm=True,
        n_folds=10 if modifiers == 30 else 2,
        n_jobs=1,
        random_state=0,
        **settings,
    )
    return engine, data


@pytest.mark.parametrize(
    ("modifiers", "repeats", "budget"), [(2, 1, 496801), (2, 2, 799200), (9, 1, 1285200)]
)
def test_projection_rejects_old_limits_before_learning(
    modifiers: int, repeats: int, budget: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    engine, data = _projection_case(
        modifiers,
        repeats=repeats,
        simultaneous=False if modifiers == 9 else None,
        max_memory_bytes=budget,
    )
    _Counting.fits = 0
    with pytest.raises(PointMemoryError) as raised:
        engine.fit(data)
    assert _Counting.fits == 0
    # Either the multiplier buffer or own and spread alone exceed the old budget.
    assert raised.value.predicted >= (2 * 1000 * 10**2 * 8 if modifiers == 9 else 256 * 1000 * 8)
    if modifiers == 9:
        from cleverly.inference import _projection_leverage as leverage

        block = leverage._piece_block
        sizes = []

        def measure(*args: Any) -> Any:
            result = block(*args)
            _, root, own, _ = result
            # _totals forms this product while own is still live.
            spread = np.swapaxes(root, 1, 2) @ root
            assert not np.shares_memory(own, spread)
            sizes.append(own.nbytes + spread.nbytes)
            return result

        monkeypatch.setattr(leverage, "_piece_block", measure)
        engine.max_memory_bytes = raised.value.predicted
        assert engine.fit(data).single().simultaneous is None
        assert max(sizes) == 1_600_000


@pytest.mark.parametrize(
    ("pairs", "repeats", "levels"),
    [(False, 1, False), (False, 2, False), (True, 1, False), (True, 2, False), (False, 1, True)],
)
def test_projection_boundary(recorded: list[Any], pairs: bool, repeats: int, levels: bool) -> None:
    engine, data = _projection_case(pairs=pairs, repeats=repeats, levels=levels)
    plan = engine._planned_fits(data)
    preview = recorded[-1]
    budget = preview.predicted
    _Counting.fits = 0
    engine.max_memory_bytes = budget - 1
    with pytest.raises(PointMemoryError) as raised:
        engine.fit(data)
    assert raised.value.predicted == budget and not _Counting.fits
    p = 4 if pairs else 3
    # Just one Mammen workspace even when the fit keeps two draws or levels.
    assert 3_328_000 < preview.band < 2 * 3_328_000
    for text in (str(raised.value), " ".join(plan.notes)):
        assert f"{budget:,} bytes" in text and f"{p} projection terms" in text
        assert "simultaneous band" in text
        if levels:
            assert "2 intermediate levels" in text
    engine.max_memory_bytes = budget
    result = engine.fit(data)
    assert _Counting.fits == plan.total_fits
    engine.max_memory_bytes = 10**9
    ample = engine.fit(data)
    assert len(result) == (2 if levels else 1)
    for level, fit in result.items():
        other = ample[level]
        assert fit.simultaneous is not None
        assert fit.simultaneous.critical_value == other.simultaneous.critical_value
        assert fit.simultaneous.bands == other.simultaneous.bands
        assert len(fit.estimates) == p
        for key, estimate in fit.estimates.items():
            control = other.estimates[key]
            assert (estimate.psi, estimate.ci, estimate.inference, estimate.support) == (
                control.psi,
                control.ci,
                control.inference,
                control.support,
            )


def test_projection_wide_interactions(recorded: list[Any]) -> None:
    engine, data = _projection_case(30, pairs=True)
    plan = engine._planned_fits(data)
    assert plan.total_fits == 30
    _Counting.fits = 0
    for budget in (37735199, 37735200):
        engine.max_memory_bytes = budget
        with pytest.raises(PointMemoryError):
            engine.fit(data)
    assert not _Counting.fits
    # The two rank-one pieces use factors, not a triangle per row.
    assert 74_560_000 < recorded[-1].predicted < 8_704_880_000
    counts = recorded[-1].counts
    assert counts.projection.retained(10_000, 466) == (
        # Two curves and two rank-one factors, then the rows that show the outcome.
        2 * 74_560_000 + 8 * 466**2 + 8 * 10_000 * (2 * 466 + 5) + 8 * 466**2
    )


def test_projection_validation_precedes_budget() -> None:
    engine, data = _projection_case(singular=True, max_memory_bytes=1)
    with pytest.raises(DataError):
        engine.fit(data)
    spec = engine.effect_modification
    frame = pd.DataFrame(data.covariates, columns=["x0", "x1", "x2"]).assign(
        A=data.treatment, Y=data.outcome
    )
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("x0", "x1", "x2"))
    )
    with pytest.raises(DataError):
        study.identify(ConditionalContrast(spec.modifiers, model=spec.basis)).estimate(
            max_memory_bytes=1
        )
    valid, prepared = _projection_case(max_memory_bytes=1)
    with pytest.raises(PointMemoryError, match="3 projection terms"):
        valid.fit(prepared)


def test_projection_band_workspace(recorded: list[Any], monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.inference import multiplier

    seen = []
    fill = multiplier._fill_multipliers

    def observe(rng: Any, out: np.ndarray, kind: str) -> None:
        seen.append(out.nbytes)
        fill(rng, out, kind)

    monkeypatch.setattr(multiplier, "_fill_multipliers", observe)
    engine, data = _projection_case()
    fit = engine.fit(data).single()
    arrays = [
        fit.nuisance.effect_modification.design,
        *(e.influence_curve for e in fit.estimates.values()),
    ]
    assert all(not np.shares_memory(a, b) for i, a in enumerate(arrays) for b in arrays[:i])
    assert sum(a.nbytes for a in arrays) == 48000
    assert max(seen) == 2048000
    prediction = recorded[-1]
    assert prediction.band >= max(seen) + 1280000 + 48000
    for kind in ("normal", "rademacher"):
        engine.multiplier_kind = kind
        engine._planned_fits(data)
    normal, rademacher = recorded[-2:]
    assert normal.band >= 720000 + 48000 and normal.band < 2048000
    assert prediction.band - rademacher.band == 1280000 - 256 * (1000 + 125)
    engine.simultaneous = False
    engine._planned_fits(data)
    assert recorded[-1].band == 0
    single = dataclasses.replace(engine.effect_modification, basis=Linear(["x0"], intercept=False))
    engine.effect_modification = single
    engine.simultaneous = None
    engine._planned_fits(data)
    assert recorded[-1].band == 0


def _projection_design(
    kind: str,
    n: int,
    p: int,
    size: int,
    arms: int = 2,
    repeats: int = 1,
    width: int | None = None,
    bootstrap: int = 0,
) -> tuple[TMLE, CausalData]:
    """Prepare the data outside the trace, including the survey design."""
    rng = np.random.default_rng(0)
    columns = [f"x{i}" for i in range(width or p - 1)]
    frame = pd.DataFrame(rng.uniform(-1, 1, (n, len(columns))), columns=columns)
    frame["A"] = rng.integers(arms, size=n)
    frame["Y"] = rng.binomial(1, 0.4 + 0.1 * (frame.A == 1) + 0.1 * frame.x0)
    options: dict[str, Any] = {}
    if kind.startswith("JK1"):
        frame["w"] = 1.0
        names = tuple(f"jk{i}" for i in range(80))
        frame[list(names)] = (np.arange(n)[:, None] % 80 != np.arange(80)) * 80 / 79
        options.update(weights="w", replicates=ReplicateDesign(columns=names, type="JK1"))
    elif kind in ("strata", "ratio"):
        frame["S"] = np.arange(n) % size
        columns.append("S")
        options.update(strata=["S"])
    else:
        frame["g"] = (
            np.repeat(np.arange(50), [size] + [10] * 49) if bootstrap else np.arange(n) // size
        )
        options.update(id="g")
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=columns, **options)
    modifiers = columns[: p - 1]
    spec = EffectModification(
        Linear(modifiers),
        Modifiers(modifiers, domains=dict.fromkeys(modifiers, (-1.0, 1.0))),
        "log_ratio" if kind.endswith("ratio") else "difference",
        treatment=1,
        reference=0,
    )
    engine = TMLE(
        effect_modification=spec,
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=2,
        n_jobs=1,
        random_state=0,
        repeats=repeats,
        simultaneous=None if kind in ("JK1", "six") else False,
        n_bootstrap=bootstrap,
    )
    return engine, data


@pytest.mark.parametrize(
    ("kind", "n", "p", "size", "arms", "repeats"),
    [
        ("JK1", 1000, 3, 0, 2, 1),
        ("JK1", 1000, 3, 0, 2, 2),
        ("JK1 ratio", 20_000, 26, 0, 2, 1),
        ("six", 6000, 18, 6, 2, 1),
        ("singleton", 1000, 12, 1, 2, 1),
        ("singleton", 1600, 20, 1, 2, 1),
        ("strata", 4000, 5, 10, 4, 1),
        ("strata", 4000, 5, 20, 2, 1),
        ("ratio", 4000, 5, 10, 2, 1),
        ("bootstrap", 510, 3, 20, 2, 1),
    ],
)
def test_projection_design_peak(
    recorded: list[Any],
    kind: str,
    n: int,
    p: int,
    size: int,
    arms: int,
    repeats: int,
) -> None:
    """Check the margin against a warm fit above the prepared data."""
    from threadpoolctl import threadpool_limits

    boot = kind == "bootstrap"
    engine, data = _projection_design(
        kind, n, p, size, arms, repeats, 20 if boot else None, 6 if boot else 0
    )
    with threadpool_limits(limits=1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        engine.fit(data)  # Exclude first-use imports even when run in isolation.
        engine._planned_fits(data)
        preview = recorded[-1]
        if kind == "JK1":
            # The forecast is the smallest budget at which the fit runs.
            engine.max_memory_bytes = int(preview.predicted) - 1
            with pytest.raises(PointMemoryError):
                engine.fit(data)
            engine.max_memory_bytes = int(preview.predicted)
        elif kind == "six":
            engine.max_memory_bytes = 45_000_000
        results = []
        peak = generate.traced(lambda: results.append(engine.fit(data).single()))
    assert recorded[-1].predicted == preview.predicted
    assert peak <= preview.predicted <= 2 * peak
    if kind == "JK1":
        assert preview.band == 0 and results[0].simultaneous is None
    if kind == "six":
        assert results[0].simultaneous is not None


def test_a_cluster_bootstrap_counts_the_rows_its_samples_can_hold(recorded: list[Any]) -> None:
    """The bound covers the draws here and stays far below the worst case."""
    sizes = np.array([510] + [10] * 49)
    bound = _memory._resampled_rows(sizes, 1000)
    rng = np.random.default_rng(0)
    drawn = max(int(sizes[rng.integers(50, size=50)].sum()) for _ in range(1000))
    assert drawn <= bound < 50 * 510 / 3
    # The minimum over the 61 scales, rounded up.
    assert bound == 6639
    # Equal clusters always give n rows, and two clusters can both be the larger one.
    assert _memory._resampled_rows(np.array([13]), 500) == 13
    assert _memory._resampled_rows(np.full(50, 10), 1000) == 500
    assert _memory._resampled_rows(np.array([5, 50]), 1000) == 100
    # Two hundred sites with lognormal sizes: the row bound is well below the worst case.
    sites = np.ceil(1000 * rng.lognormal(size=200)).astype(np.int64)
    assert _memory._resampled_rows(sites, 500) < 2.5 * sites.sum()

    engine, data = _projection_design("bootstrap", 1000, 3, 510, width=400, bootstrap=1000)
    engine._planned_fits(data)
    # In two folds the larger training gather holds at least half the rows beside the sample.
    matrix = 8 * bound * 400
    assert matrix + matrix // 2 <= recorded[-1].bootstrap < 3 * matrix
    engine.bootstrap_resampling = "iid"
    engine._planned_fits(data)
    assert recorded[-1].bootstrap < recorded[-2].bootstrap


@pytest.mark.parametrize("levels", [1, 2])
def test_cluster_samples_count_levels_but_share_repeats_and_strata(
    recorded: list[Any], levels: int
) -> None:
    engine, data = _projection_case(levels=levels == 2, repeats=3, n_bootstrap=500)
    sizes = np.array([510] + [10] * 49)
    data = dataclasses.replace(data, cluster=np.repeat(np.arange(50), sizes))
    if levels == 1:
        data = dataclasses.replace(
            data, strata=np.arange(1000) % 2, strata_names=("V1",), strata_levels=((0,), (1,))
        )
    engine._planned_fits(data)
    counts = recorded[-1].counts
    assert counts.jobs == 1 and counts.projection.levels == levels
    assert counts.projection.resampled_rows == _memory._resampled_rows(sizes, 500 * levels)


def test_cluster_row_bound_rounds_before_the_integer_cap() -> None:
    # Synthetic sizes beyond the range where floats distinguish adjacent rows.
    with np.errstate(all="raise"):
        assert _memory._resampled_rows(np.array([1, 2**53 + 3]), 500) == 2 * (2**53 + 3)
        sizes = np.array([1] * 199 + [2**52])
        assert _memory._resampled_rows(sizes, 1000) == 56_840_983_438_475_592


def test_projection_records_and_concurrent_work(recorded: list[Any]) -> None:
    engine, data = _projection_case(4, simultaneous=False)
    engine._planned_fits(data)
    c = recorded[-1].counts
    assert _memory.coefficient_vectors(c) == 5 * 5 + 2 * 5 + 5 + 1
    clustered = dataclasses.replace(
        c, clustered=True, projection=dataclasses.replace(c.projection, clusters=100)
    )
    assert _memory.coefficient_vectors(clustered) == 42
    # A row record per stratum beside the pooled record, with padded curves.
    stratified = dataclasses.replace(c.projection, strata=((400, 0), (600, 0)))
    assert stratified.retained(1000, 5) == 8 * (3 * (10_000 + 2 * 25) + 2 * 10_000 + 2 * 15_000)
    narrow = dataclasses.replace(c, terms=2, coefficients=2)
    assert _memory.coefficient_vectors(narrow) == 19
    base = dataclasses.replace(c, processes=False, jobs=2)
    one, two, three = (_memory.predict(dataclasses.replace(base, bootstrap=b)) for b in (1, 2, 3))
    assert two.bootstrap - one.bootstrap > 2 * 8 * 1000 * 5**2
    assert three.bootstrap - two.bootstrap == 2 * 8 * 5


_STRATA = tuple((500, 0) for _ in range(8))

#: Conditional contrasts in which different storage terms are the largest: changes to the counts,
#: changes to the projection record, and the golden validation, targeting and bootstrap phases.
PROJECTION_GOLDEN: dict[str, tuple[dict[str, Any], dict[str, Any], tuple[int, int, int]]] = {
    "repeats and levels": ({"repeats": 3}, {"levels": 2}, (3_297_152, 37_331_520, 75_402_880)),
    "no correction": ({}, {"leverage": False}, (1_697_152, 4_001_152, 10_726_144)),
    "ratio, no correction": (
        {},
        {"leverage": False, "log_ratio": True},
        (1_697_152, 4_384_000, 11_491_840),
    ),
    "strata, no correction": (
        {},
        {"leverage": False, "strata": _STRATA},
        (1_697_152, 30_112_000, 67_650_560),
    ),
    "strata": ({}, {"strata": _STRATA}, (1_697_152, 40_090_432, 94_476_160)),
    "strata, ratio": (
        {},
        {"leverage": False, "strata": _STRATA, "log_ratio": True},
        (1_697_152, 39_712_000, 86_850_560),
    ),
    "folds": ({}, {"folds": 10}, (1_697_152, 23_036_736, 50_879_616)),
    "one large cluster": (
        {"clustered": True},
        {"clusters": 101, "largest_cluster": 3_000, "root_matrices": 40},
        (1_697_152, 32_228_784, 86_670_736),
    ),
    "many clusters": (
        {"clustered": True},
        {"clusters": 1_000, "largest_cluster": 4, "root_matrices": 20_000},
        (1_697_152, 32_891_136, 88_353_664),
    ),
    "interactions": (
        {},
        {"components": 40, "modifier_copies": 2},
        (3_040_000, 23_016_000, 50_838_144),
    ),
}


def _projection_prediction(
    counts: dict[str, Any], record: dict[str, Any]
) -> _memory.PointPrediction:
    """The validation, targeting and bootstrap phases of a design with 12 terms."""
    spec: dict[str, Any] = {
        "levels": 1,
        "arms": 2,
        "clusters": 0,
        "largest_cluster": 0,
        "strata": (),
        "folds": 1,
        "leverage": True,
        "multiplier": "mammen",
        "root_matrices": 0,
        "log_ratio": False,
        "cluster_bootstrap": False,
        "smallest_cluster": 1,
        "resampled_rows": 4_000,
        "weighted": False,
        "components": 0,
        "modifier_copies": 0,
        **record,
    }
    fields: dict[str, Any] = {
        "n": 4_000,
        "width": 13,
        "folds": 2,
        "keys": 5,
        "estimates": 1,
        "terms": 12,
        "bootstrap": 20,
        "jobs": 2,
        "processes": False,
        **counts,
    }
    return _memory.predict(PointCounts(projection=_memory._Projection(**spec), **fields))


@pytest.mark.parametrize("name", PROJECTION_GOLDEN)
def test_the_golden_projection_phases(name: str) -> None:
    """Each storage term moves a phase, so a dropped term changes a pinned value.

    The traced designs of :func:`test_projection_design_peak` show that the phases cover real
    fits. The margin and the largest-phase rule hide a missing term there.
    """
    counts, record, expected = PROJECTION_GOLDEN[name]
    out = _projection_prediction(counts, record)
    assert (out.validation, out.projection, out.bootstrap) == expected


@pytest.mark.parametrize(
    ("n", "p", "units", "columns", "sizes", "ratio", "expected"),
    [
        (1000, 3, 80, 80, (), False, (10987, 103240, 1542016)),
        (1000, 3, 200, 200, (), False, (51427, 240000, 2965376)),
        (300, 3, 150, 200, (), False, (31077, 138000, 1547376)),
        (1000, 10, 500, 20, (), False, (311800, 506500, 13190400)),
        (3000, 8, 50, 50, (1000,) * 3, True, (88168, 447650, 15648576)),
        (3000, 8, 50, 5, (1000,) * 3, False, (98468, 323250, 15730976)),
        (1000, 3, 10, 200, (800, 200), True, (2091, 338980, 3730656)),
    ],
    ids=["gather", "moments", "wide", "maps", "ratio", "difference", "subset"],
)
def test_replicate_projection_storage(
    n: int,
    p: int,
    units: int,
    columns: int,
    sizes: tuple[int, ...],
    ratio: bool,
    expected: tuple[int, int, int],
) -> None:
    """Pin the retained and temporary doubles and the full projection phase in bytes.

    Every sampling unit occurs in every stratum. Only a marginal difference
    splits the fluctuation by stratum. Each design has one targeting fold.
    """
    out = _projection_prediction(
        {"bootstrap": 0, "clustered": True, "n": n, "terms": p},
        {
            "clusters": units,
            "replicate_columns": columns,
            "strata": tuple((size, units) for size in sizes),
            "log_ratio": ratio,
            "largest_cluster": math.ceil(n / units),
            "root_matrices": 20 * units,
        },
    )
    spec = out.counts.projection
    assert spec is not None
    assert (spec.replicate_record(p), spec.replicate_workspace(n, p), out.projection) == expected


def test_replicate_projection_with_few_units(recorded: list[Any]) -> None:
    """Two sampling units still need the record and all 80 replicate columns."""
    engine, data = _projection_design("JK1", 1600, 3, 0)
    assert data.cluster is not None
    domain = data.subset(np.flatnonzero(data.cluster < 2))
    assert engine._inference_status(domain) == "no_cluster_variance_plugin"
    engine._planned_fits(domain)
    assert recorded[-1].projection == 60_592


def test_basis_validation_sets_the_peak() -> None:
    """A large component matrix makes validation the most expensive phase."""
    out = _projection_prediction({"bootstrap": 0}, {"leverage": False, "components": 100})
    assert out.validation > max(out.nuisance, out.projection, out.bootstrap, out.band)
    assert out.predicted == math.ceil(_memory.MARGIN * out.validation)


def test_a_working_model_counts_its_curves_and_its_record() -> None:
    """Three terms add nine vectors, a six-entry triangle per row, doubled for clusters, and the
    eleven numbers of a row that shows the outcome."""
    counts = PointCounts(n=1_000, width=4, folds=1, keys=5, estimates=1)
    model = dataclasses.replace(counts, coefficients=3, terms=3)
    repeated = dataclasses.replace(model, repeats=2)
    assert (
        _memory.vector_count(repeated)
        - _memory.vector_count(dataclasses.replace(counts, repeats=2))
        == 52
    )
    clustered = dataclasses.replace(model, clustered=True)
    assert _memory.vector_count(clustered) - _memory.vector_count(counts) == 32


def test_the_golden_predictions() -> None:
    for name, (counts, expected) in GOLDEN.items():
        assert abs(_memory.predict(counts).predicted - expected) <= 1, name
    assert _bounds_hold()


@pytest.mark.parametrize(
    ("mutant", "target", "replacement"),
    [
        ("no held design", "held_bytes", lambda counts: 0.0),
        ("n / F training rows", "training_rows", lambda n, folds: n / max(folds, 1)),
        ("no concurrent folds", "fold_jobs", lambda counts: 1),
        ("no band", "band_bytes", lambda n, replicates=0: 0.0),
        ("no shared copy", "shared_bytes", lambda counts: 0.0),
        (
            "no concurrent mechanism fits",
            "mechanism_bytes",
            lambda counts, jobs: max(
                counts.mechanism,
                counts.reading + 2 * counts.kept_density + counts.kept_ratio,
            ),
        ),
        (
            "no knot reading",
            "mechanism_bytes",
            lambda counts, jobs: max(
                jobs * counts.mechanism, 2 * counts.kept_density + counts.kept_ratio
            ),
        ),
        ("no kept density", "kept_bytes", lambda counts: float(counts.kept_ratio)),
        ("no kept ratios", "kept_bytes", lambda counts: float(counts.kept_density)),
    ],
)
def test_each_mutant_breaks_a_golden_value_or_a_bound(
    mutant: str, target: str, replacement: Callable[..., Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _golden_holds() and _bounds_hold()
    monkeypatch.setattr(_memory, target, replacement)
    assert not (_golden_holds() and _bounds_hold()), mutant


# ------------------------------------------------------------------ the witness


class _Counting(ClassifierMixin, BaseEstimator):  # numpydoc ignore=PR01
    """Logistic regression that counts its fits on the class, which no clone copies."""

    fits = 0

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Counting:
        type(self).fits += 1
        self.model_ = LogisticRegression().fit(X, y, sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X: Any) -> np.ndarray:
        return self.model_.predict(X)


def _small(n: int = 400, **roles: Any) -> CausalData:
    data = generate.frame(n, 4)
    if "delta" in roles:
        data.loc[data["D"] == 0, "Y"] = np.nan
    covariates = [f"W{k}" for k in range(4)] + (["S"] if "strata" in roles else [])
    return CausalData.from_frame(data, outcome="Y", treatment="A", covariates=covariates, **roles)


def _counting(**settings: Any) -> TMLE:
    learner = _Counting()
    return TMLE(
        outcome_learner=learner,
        treatment_learner=learner,
        missingness_learner=learner,
        n_folds=3,
        random_state=0,
        **settings,
    )


def test_the_guard_runs_before_any_learner_and_compares_the_prediction(
    recorded: list[Any],
) -> None:
    data = _small(delta="D")
    _Counting.fits = 0
    _quiet(lambda: _counting(max_memory_bytes=2**40).fit(data))
    # The outcome, the treatment and the missingness learner, on every fold.
    assert _Counting.fits >= 9
    predicted = recorded[-1].predicted
    _Counting.fits = 0
    with pytest.raises(PointMemoryError) as caught:
        _counting(max_memory_bytes=predicted - 1).fit(data)
    assert _Counting.fits == 0
    error = caught.value
    assert (error.predicted, error.budget) == (predicted, predicted - 1)
    assert error.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "which max_memory_bytes sets" in str(error)
    assert _memory.LEARNERS in str(error)
    assert isinstance(error, MethodConfigurationError)
    _quiet(lambda: _counting(max_memory_bytes=predicted).fit(data))
    assert _Counting.fits >= 9


# ------------------------------------------------------------------ once, at the outer fit


@pytest.fixture
def checks(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every call of the check, by the estimator's class."""
    calls: list[str] = []
    original = TMLE._check_point_memory

    def counted(self: TMLE, *args: Any, **kwargs: Any) -> None:
        calls.append(type(self).__name__)
        original(self, *args, **kwargs)

    monkeypatch.setattr(TMLE, "_check_point_memory", counted)
    return calls


def _glm(**settings: Any) -> TMLE:
    return TMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=3,
        random_state=0,
        **settings,
    )


def test_one_check_per_outer_fit_and_none_from_a_nested_one(checks: list[str]) -> None:
    data = _small()
    result = _quiet(lambda: _glm(n_bootstrap=3).fit(data)).single()
    assert checks == ["TMLE"]
    _quiet(lambda: result.estimator.refit(data))
    assert checks == ["TMLE"]
    assert result.estimator._refit_configuration_refusal(data) is None
    assert checks == ["TMLE"]
    planned = _quiet(lambda: _glm()._planned_fits(data))
    assert checks == ["TMLE"]
    assert any("predicted to need about" in note for note in planned.notes)
    # An intermediate shares its nuisances across levels: one check for both levels.
    _quiet(lambda: _glm().fit(_small(intermediate="Z")))
    assert checks == ["TMLE", "TMLE"]
    _quiet(lambda: _glm()._fit_levels(_small(intermediate="Z"), (1.0,)))
    assert checks == ["TMLE"] * 3


def _patch_low_after_the_check(monkeypatch: pytest.MonkeyPatch) -> None:
    original = TMLE._check_point_memory

    def then_low(self: TMLE, *args: Any, **kwargs: Any) -> None:
        original(self, *args, **kwargs)
        monkeypatch.setattr(memory_module, "available_memory", lambda: 1)

    monkeypatch.setattr(TMLE, "_check_point_memory", then_low)


@pytest.mark.parametrize(
    ("roles", "settings"),
    [
        ({"id": "G"}, {"cluster_variance": "jackknife"}),
        ({}, {"n_bootstrap": 3}),
    ],
    ids=["jackknife", "bootstrap"],
)
def test_a_check_would_refuse_no_nested_refit(
    roles: dict[str, Any], settings: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """With the memory read as one byte once the outer check passed, a nested check would
    refuse every refit and replicate; the intervals show that none runs."""
    data = _small(600, **roles)
    plain = _quiet(lambda: _glm(**settings).fit(data)).single()
    _patch_low_after_the_check(monkeypatch)
    low = _quiet(lambda: _glm(**settings).fit(data)).single()
    assert memory_module.available_memory() == 1
    for name, estimate in plain.estimates.items():
        assert low.estimates[name].psi == estimate.psi
        assert low.estimates[name].ci == estimate.ci
    if "cluster_variance" in settings:
        assert any(e.jackknife is not None for e in low.estimates.values())
        assert not any(
            e.jackknife.failed_refits for e in low.estimates.values() if e.jackknife is not None
        )
    else:
        assert all(e.bootstrap is not None for e in low.estimates.values())


# ------------------------------------------------------------------ the budget


def test_an_unreadable_available_memory_checks_nothing(
    monkeypatch: pytest.MonkeyPatch, checks: list[str]
) -> None:
    data = _small()
    monkeypatch.setattr(memory_module, "available_memory", lambda: None)
    _quiet(lambda: _glm().fit(data))
    assert checks == ["TMLE"]
    monkeypatch.setattr(memory_module, "available_memory", lambda: 1024)
    with pytest.raises(PointMemoryError, match="the memory available now") as caught:
        _glm().fit(data)
    assert caught.value.budget == 1024


def test_the_threading_backend_counts_no_worker(
    recorded: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from joblib import parallel_config

    # A cold session: an earlier test on this worker may have left loky's executor alive.
    monkeypatch.setattr(_memory, "warm_workers", lambda: 0)
    data = _small()
    _quiet(lambda: _glm(n_jobs=2)._planned_fits(data))
    with parallel_config(backend="threading"):
        _quiet(lambda: _glm(n_jobs=2)._planned_fits(data))
    processes, threads = recorded[-2:]
    assert processes.counts.processes and not threads.counts.processes
    assert processes.workers == 2 * _memory.WORKER_BYTES + _memory.HELPER_BYTES
    assert threads.workers == 0.0
    assert threads.predicted < processes.predicted


def _shift_fit(ratio: Any, **settings: Any) -> Any:
    from cleverly.interventions import Shift

    rng = np.random.default_rng(1)
    w = rng.normal(size=(300, 2))
    a = rng.normal(0.3 * w[:, 0], 1.0)
    y = a + w.sum(axis=1) + rng.normal(size=300)
    frame = pd.DataFrame({"W0": w[:, 0], "W1": w[:, 1], "A": a, "Y": y})
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        policies=[Shift(0.2, cap=None)],
        ratio=ratio,
        q_bounds=(-20.0, 20.0),
        random_state=0,
        **settings,
    )
    return _quiet(
        lambda: estimator.fit(
            frame, outcome="Y", treatment="A", covariates=["W0", "W1"], treatment_kind="continuous"
        )
    )


def test_the_density_table_check_reads_the_available_memory_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The binned density keeps its own check, which no max_memory_bytes reaches; its
    refusal says so (review 7, finding 5)."""
    from cleverly.learners import density

    monkeypatch.setattr(density, "available_memory", lambda: 1024)
    with pytest.raises(MethodConfigurationError, match="max_memory_bytes= does not change it"):
        _shift_fit("density")


# ------------------------------------------------------------------ a continuous dose (X142 part 3)


def _dose_frame(n: int = 300, p: int = 2) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    w = rng.normal(size=(n, p))
    a = rng.normal(0.3 * w[:, 0], 1.0)
    out = pd.DataFrame(w, columns=[f"W{k}" for k in range(p)])
    out["A"], out["Y"] = a, a + w.sum(axis=1) + rng.normal(size=n)
    return out


def _dose_fit(
    learner: Any = None, *, frame: pd.DataFrame | None = None, atoms: Any = (), **settings: Any
) -> Any:
    from cleverly.interventions import Shift

    frame = _dose_frame() if frame is None else frame
    # With an atom at 0, the capped shift holds it and the natural course keeps it.
    second = Shift(0.0, cap=None) if atoms else Shift(0.2, cap=None)
    settings = {
        "policies": [Shift(0.5, cap=0.0), second],
        "q_bounds": (-20.0, 20.0),
        "n_folds": 3,
        "random_state": 0,
        "simultaneous": False,
        **settings,
    }
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression() if learner is None else learner,
        **settings,
    )
    covariates = [c for c in frame.columns if c.startswith("W")]
    return _quiet(
        lambda: estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=covariates,
            treatment_kind="continuous",
            dose_atoms=atoms,
        )
    )


@pytest.fixture
def tables(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    """Every hazard table a density builds: its bytes, its records and its training rows."""
    from cleverly.learners import density

    built: list[tuple[int, int, int]] = []
    original = density._long_expansion

    def recording(covariates: Any, bins: Any, *args: Any, **kwargs: Any) -> Any:
        out = original(covariates, bins, *args, **kwargs)
        table = out[0]
        size = (
            table.nbytes
            if isinstance(table, np.ndarray)
            else table.data.nbytes + table.indices.nbytes + table.indptr.nbytes
        )
        built.append((int(size), int(out[2].size), int(bins.size)))
        return out

    monkeypatch.setattr(density, "_long_expansion", recording)
    return built


@pytest.fixture
def stacks(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, int, int]]:
    """Every stacked classifier design: its bytes, its stacked records and its columns."""
    from cleverly.learners import density_ratio

    built: list[tuple[int, int, int]] = []
    original = density_ratio._stacked_design

    def recording(parts: Any, h: Any, keep: Any) -> Any:
        out = original(parts, h, keep)
        built.append((int(out.nbytes), int(out.shape[0]), int(out.shape[1])))
        return out

    monkeypatch.setattr(density_ratio, "_stacked_design", recording)
    return built


def _density_extras(
    records: int, rows: int, p: int, width: int, sparse: bool, probabilities: int
) -> int:
    """The bytes a fold fit holds beside its table: record vectors, gather and fill block,
    and the fit's ``(n, n_total)`` output probabilities, allocated before the fold loop
    (``probabilities`` cells; X142 9z D2)."""
    from cleverly.learners.density import _fill_records

    block = 0 if sparse else p * min(records, _fill_records(p, width))
    return 8 * (4 * records + rows * p + block + probabilities)


@pytest.mark.parametrize("repeats", [1, 2])
def test_the_density_term_is_the_largest_table_built(
    repeats: int, recorded: list[Any], tables: list[tuple[int, int, int]]
) -> None:
    """The mechanism counts the table the largest fold builds, over every draw, on the grid
    the fit reads (10 core bins refine), with the vectors and gathers beside it."""
    _dose_fit(density_bins=10, repeats=repeats, max_memory_bytes=2**40)
    counts = recorded[-1].counts
    assert len(tables) == 3 * repeats
    n_hazards = (counts.kept_density // (3 * 8 * 300)) - 1
    expected = max(
        size + _density_extras(records, rows, 2, n_hazards, False, 300 * (n_hazards + 1))
        for size, records, rows in tables
    )
    assert counts.mechanism == expected
    assert counts.kept_ratio == 8 * 300 * 2 * 2  # the policy set's ratios at both branches
    assert counts.reading == 30 * 8 * 300 * (n_hazards + 1)
    assert recorded[-1].mechanism > 0


@pytest.mark.parametrize("learner", ["sparse", "index_only"])
def test_the_density_term_on_the_sparse_and_index_routes(
    learner: str, tables: list[tuple[int, int, int]]
) -> None:
    """A liblinear learner's CSR build, counted per record as the density's own check counts
    it, bounds the CSR arrays; an index-only learner's table is counted exactly.  A fit mask
    drops rows from every fold."""
    from cleverly.learners import density
    from cleverly.learners.crossfit import Folds

    rng = np.random.default_rng(2)
    n, p = 400, 3
    w = rng.normal(size=(n, p))
    a = w[:, 0] + rng.normal(size=n)
    mask = rng.random(n) < 0.8
    folds = Folds(assignment=np.arange(n) % 4, n_folds=4)
    if learner == "sparse":
        model: Any = LogisticRegression(solver="liblinear")
    else:
        model = generate.L0()
        model.bin_design = density.INDEX_ONLY
    mechanism, reading, kept = density.density_fit_memory(
        model, a, [folds], p, n_bins=40, mask=mask
    )
    _quiet(
        lambda: density.fit_conditional_density(
            model, w, a, np.ones(n), folds, n_bins=40, fit_mask=mask
        )
    )
    assert len(tables) == 4
    assert all(rows < n * 3 // 4 for _, _, rows in tables)  # the mask drops rows
    grid = density._grid(a, mask, 40, None, None)
    sparse = learner == "sparse"
    width = 1 if not sparse else grid.n_hazards
    counted = [
        8 * records * density._record_columns(p, grid.n_hazards, not sparse, sparse)
        + _density_extras(records, rows, p, width, sparse, n * grid.n_total)
        for _, records, rows in tables
    ]
    assert mechanism == max(counted)
    built = max(
        size + _density_extras(r, rows, p, width, sparse, n * grid.n_total)
        for size, r, rows in tables
    )
    if sparse:
        assert built <= mechanism
    else:
        assert built == mechanism
    assert (reading, kept) == (30 * 8 * n * grid.n_total, 3 * 8 * n * grid.n_total)


def test_the_classifier_term_is_the_largest_stack_built(
    recorded: list[Any], stacks: list[tuple[int, int, int]]
) -> None:
    """Each branch stacks its own fit: the capped shift's two step columns are both retained,
    so its stack is the largest, and the term adds the vectors, the gather block and the step
    arrays.  The declared atom adds a dose column."""
    frame = _dose_frame()
    frame.loc[frame.index[:40], "A"] = 0.0
    _dose_fit(frame=frame, atoms=(0.0,), ratio="classifier", max_memory_bytes=2**40)
    counts = recorded[-1].counts
    assert len(stacks) == 2 * 3
    size, records, columns = max(stacks)
    assert columns == 2 + 2 + 2  # the dose and its atom, two steps, two covariates
    r = records // 2
    expected = size + 8 * (3 * records + r * 2 + 2 * records * (columns - 2))
    assert counts.mechanism == expected
    assert (counts.reading, counts.kept_density) == (0, 0)
    assert counts.kept_ratio == 8 * 300 * 2 * 2


@pytest.mark.parametrize("ratio", ["density", "classifier"])
def test_a_continuous_fit_is_checked_before_any_learner(
    ratio: str, recorded: list[Any], checks: list[str]
) -> None:
    """The check now covers a continuous dose: under the prediction it refuses before any
    learner fits, and at the prediction it runs."""
    settings: dict[str, Any] = {"ratio": ratio} if ratio == "classifier" else {"density_bins": 10}
    _dose_fit(**settings, max_memory_bytes=2**40)
    predicted = recorded[-1].predicted
    assert recorded[-1].mechanism > 0
    _Counting.fits = 0
    with pytest.raises(PointMemoryError, match="the treatment mechanism's fits"):
        _dose_fit(_Counting(), **settings, max_memory_bytes=predicted - 1)
    assert _Counting.fits == 0
    _dose_fit(_Counting(), **settings, max_memory_bytes=predicted)
    assert _Counting.fits > 0
    assert checks == ["TMLE"] * 3


def _never_fitted(frame: Any) -> Any:  # pragma: no cover - the check must not call it
    raise AssertionError("the memory check called a policy's fit")


@pytest.mark.parametrize(
    ("case", "subject"),
    [
        ("tuned", "with a tuned or fitted policy"),
        ("fitted", "with a tuned or fitted policy"),
        ("atoms, density", "with declared atoms on the density route"),
        ("atoms, default route", "with declared atoms on the density route"),
    ],
)
def test_the_unmodelled_continuous_fits_refuse_the_budget(
    case: str, subject: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tuned and fitted policies, and declared atoms on the density route, stay out of scope;
    the scope reads the declaration alone, so no tuner fits and no policy's fit is called."""
    from cleverly.interventions import DoseQuantile, FittedPolicy, Shift

    def no_tuner(*args: Any, **kwargs: Any) -> Any:  # pragma: no cover - must not run
        raise AssertionError("the memory check fitted a tuner")

    import sys

    tmle_module = sys.modules[TMLE.__module__]  # the package re-exports a function named tmle
    monkeypatch.setattr(TMLE, "_tuned_policies", no_tuner)
    monkeypatch.setattr(tmle_module, "resolve_point_policies", no_tuner)
    frame = _dose_frame()
    settings: dict[str, Any] = {"max_memory_bytes": 2**40}
    atoms: Any = ()
    if case == "tuned":
        settings["policies"] = [Shift(1.0, cap=DoseQuantile(0.5), target="fold_average")]
    elif case == "fitted":
        settings["policies"] = [FittedPolicy("f", fit=_never_fitted, target="fold_average")]
    else:
        frame.loc[frame.index[:40], "A"] = 0.0
        atoms = (0.0,)
        # density_bins= resolves the default route to the density.
        settings["ratio" if case == "atoms, density" else "density_bins"] = (
            "density" if case == "atoms, density" else 10
        )
    with pytest.raises(MethodConfigurationError, match=f"continuous treatment {subject}"):
        _dose_fit(frame=frame, atoms=atoms, **settings)


def test_atoms_on_the_classifier_route_are_checked(recorded: list[Any]) -> None:
    """The default route of a policy on a dose is the classifier, which counts the atoms."""
    frame = _dose_frame()
    frame.loc[frame.index[:40], "A"] = 0.0
    _dose_fit(frame=frame, atoms=(0.0,), max_memory_bytes=2**40)
    assert recorded and recorded[-1].counts.kept_ratio > 0


def test_the_preview_names_the_mechanism_phase() -> None:
    """The planned-fit preview reports the phase that sets the prediction, the fold fit's
    size, and that a learner's copies of the table are not counted."""
    frame = _dose_frame()
    estimator = TMLE(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        policies=[__import__("cleverly.interventions", fromlist=["Shift"]).Shift(0.5, cap=0.0)],
        density_bins=10,
        simultaneous=False,
        q_bounds=(-20.0, 20.0),
        n_folds=3,
        random_state=0,
    )
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W0", "W1"], treatment_kind="continuous"
    )
    planned = _quiet(lambda: estimator._resolved(data)._planned_fits(data))
    note = next(note for note in planned.notes if "predicted to need about" in note)
    assert "its largest phase is the treatment mechanism's fits" in note
    assert "per treatment-mechanism fold fit" in note
    assert "a Super Learner's inner folds can add about one more" in note


def test_the_study_route_forwards_the_budget_to_the_point_guard() -> None:
    frame = generate.frame(300, 3).drop(columns=["D", "Z", "S", "G"])
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=["W0", "W1", "W2"])
    )
    effect = study.identify(__import__("cleverly").ATE())
    _Counting.fits = 0
    method = TMLEMethod().with_overrides(
        outcome_learner=_Counting(), treatment_learner=_Counting(), max_memory_bytes=1
    )
    with pytest.raises(PointMemoryError, match="which max_memory_bytes sets"):
        effect.estimate(method)
    assert _Counting.fits == 0


# ------------------------------------------------------------------ scope


def test_the_collaborative_method_refuses_the_budget_through_the_study() -> None:
    frame = generate.frame(300, 3).drop(columns=["D", "Z", "S", "G"])
    study = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=["W0", "W1", "W2"])
    )
    effect = study.identify(__import__("cleverly").ATE())
    method = CollaborativeTMLEMethod().with_overrides(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        max_memory_bytes=2**30,
    )
    with pytest.raises(MethodConfigurationError, match="runs no memory guard"):
        _quiet(lambda: effect.estimate(method))


def test_a_vector_treatment_refuses_the_budget_and_skips_the_check(checks: list[str]) -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "W": rng.normal(size=300),
            "A": rng.integers(0, 2, 300),
            "B": np.arange(300) % 2,
            "Y": rng.binomial(1, 0.5, 300).astype(float),
        }
    )
    arguments = {"outcome": "Y", "treatment": ["A", "B"], "covariates": ["W"]}
    with pytest.raises(MethodConfigurationError, match="A TMLE fit of a vector treatment runs"):
        _quiet(lambda: _glm(max_memory_bytes=2**40).fit(frame, **arguments))
    _quiet(lambda: _glm().fit(frame, **arguments))
    assert checks == ["TMLE"]  # called, and it predicted nothing


def test_a_warm_executor_starts_no_worker_twice(
    recorded: list[Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 6, finding 2: workers alive in loky's reusable executor are already outside the
    available memory, so a second parallel fit does not count them again."""
    from types import SimpleNamespace

    from joblib.externals.loky import reusable_executor

    data = _small()

    def executor(alive: int, **flags: bool) -> SimpleNamespace:
        return SimpleNamespace(
            _processes=dict.fromkeys(range(alive)),
            _flags=SimpleNamespace(broken=flags.get("broken"), shutdown=False),
        )

    readings = {}
    for name, fake in {
        "cold": None,
        "warm": executor(2),
        "one warm": executor(1),
        "broken": executor(2, broken=True),
    }.items():
        monkeypatch.setattr(reusable_executor, "_executor", fake, raising=False)
        _quiet(lambda: _glm(n_jobs=2)._planned_fits(data))
        readings[name] = recorded[-1]
    assert readings["cold"].workers == 2 * _memory.WORKER_BYTES + _memory.HELPER_BYTES
    assert readings["warm"].counts.warm == 2 and readings["warm"].workers == 0.0
    assert readings["one warm"].workers == _memory.WORKER_BYTES
    assert readings["broken"].workers == readings["cold"].workers
    assert readings["warm"].predicted < readings["cold"].predicted


def test_the_warm_reading_finds_a_real_executor(monkeypatch: pytest.MonkeyPatch) -> None:
    """The attributes :func:`warm_workers` reads exist on joblib's vendored loky: after a
    parallel call its executor holds the workers it started."""
    from joblib import Parallel, delayed
    from joblib.externals.loky import reusable_executor

    monkeypatch.setattr(reusable_executor, "_executor", None, raising=False)
    Parallel(n_jobs=2, backend="loky")(delayed(abs)(k) for k in range(4))
    try:
        assert _memory.warm_workers() == 2
    finally:
        executor = reusable_executor._executor
        if executor is not None:
            executor.shutdown(wait=True)


def test_shared_levels_count_both_levels_estimates(recorded: list[Any]) -> None:
    """Review 6, finding 8: the shared-nuisance path keeps every level's results."""
    data = _small(intermediate="Z")
    _quiet(lambda: _glm(simultaneous=False).fit(data))
    shared = recorded[-1].counts
    _quiet(lambda: _glm(simultaneous=False)._fit_levels(data, (1.0,)))
    single = recorded[-1].counts
    assert shared.estimates == 2 * single.estimates


def test_the_targeting_curve_fit_runs_no_point_check(
    checks: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 6, finding 5: the diagnostic's own budget governs its ATE fit, so the point
    check, which would read the memory available now, does not run on it."""
    from tests.unit.test_targeting_curves import LEARNERS, _effect, _split_curve_fit

    fitted = _split_curve_fit()  # its own outer fit, checked, before the memory reads low
    checks.clear()
    monkeypatch.setattr(memory_module, "available_memory", lambda: 1)
    curve = _quiet(
        lambda: _effect().targeting_curve(
            "S",
            computed_from=["W1"],
            score_kind="external",
            n_half_samples=5,
            random_state=0,
            max_memory_bytes=2**30,
            **LEARNERS,
        )
    )
    assert curve.route == "external"
    assert checks == []
    # The split route's ATE fit, on the evaluation half of a fitted curve.
    split = _quiet(
        lambda: fitted.diagnostics.targeting_curve(
            n_half_samples=5, random_state=0, max_memory_bytes=2**30
        )
    )
    assert split.route == "split"
    assert checks == []


def test_a_learned_rule_refuses_the_budget() -> None:
    with pytest.raises(MethodConfigurationError, match="A TMLE fit with learned_rule= runs"):
        _quiet(lambda: _glm(learned_rule=LearnedRule(), max_memory_bytes=2**40).fit(_small()))


def test_an_out_of_scope_fit_predicts_nothing(recorded: list[Any]) -> None:
    _quiet(lambda: _glm(learned_rule=LearnedRule(), simultaneous=False).fit(_small()))
    assert recorded == []


def test_the_refusal_and_the_preview_share_the_learner_sentence() -> None:
    counts = PointCounts(n=100_000, width=356, folds=10, keys=5, estimates=1, jobs=4)
    prediction = _memory.predict(counts)
    error = _memory.refusal(prediction, 1024, explicit=False)
    assert _memory.LEARNERS in str(error) and _memory.LEARNERS in _memory.preview_note(prediction)
    assert "n_jobs=1" in str(error.refusal.alternative)
    assert dataclasses.asdict(counts)["jobs"] == 4
    assert json.dumps(dataclasses.asdict(counts))


def test_point_working_model_records(recorded: list[Any]) -> None:
    from cleverly.msm import MSM

    data = _small(120)
    model = MSM.linear()
    long = dataclasses.replace(model, terms=(model.terms[0], model.terms[1] + "x" * 4096))

    def make(msm: MSM, budget: int) -> TMLE:
        return _counting(
            msm=msm, n_bootstrap=5, n_jobs=1, simultaneous=False, max_memory_bytes=budget
        )

    make(model, 2**40)._planned_fits(data)
    prediction = recorded[-1]
    counts = prediction.counts
    for jobs in (1, 2):
        for width in (2, 8):
            base = dataclasses.replace(
                counts,
                jobs=jobs,
                coefficients=width,
                terms=width,
                coefficient_name_bytes=counts.coefficient_name_bytes * width // 2,
            )
            more = dataclasses.replace(base, bootstrap=15)
            assert _memory.predict(more).bootstrap - _memory.predict(base).bootstrap >= 10 * (
                1024 + 320 * width
            )
    clustered = dataclasses.replace(data, cluster=np.arange(data.n))
    make(model, 2**40)._planned_fits(clustered)
    by_cluster = recorded[-1]
    assert by_cluster.counts.bootstrap_clusters == data.n
    iid = make(model, 2**40)
    iid.bootstrap_resampling = "iid"
    iid._planned_fits(clustered)
    assert recorded[-1].counts.bootstrap_clusters == 0
    assert by_cluster.bootstrap - recorded[-1].bootstrap > clustered.cluster.nbytes
    make(long, 2**40)._planned_fits(data)
    assert recorded[-1].bootstrap - prediction.bootstrap >= 5 * 4096
    budget = prediction.predicted
    _Counting.fits = 0
    short = make(model, budget - 1)
    plan = short._planned_fits(data)
    assert _memory.preview_note(prediction) in plan.notes
    with pytest.raises(PointMemoryError):
        short.fit(data)
    assert _Counting.fits == 0
    exact = make(model, budget)
    exact._planned_fits(data)
    _quiet(lambda: exact.fit(data))
    assert _Counting.fits > 0


@pytest.mark.parametrize(
    "width, suffix", [(2, ""), (16, ""), (2, "λ" * 2048)], ids=["pair", "wide", "unicode"]
)
def test_retained_bootstrap_records(
    monkeypatch: pytest.MonkeyPatch, width: int, suffix: str
) -> None:
    import gc
    import sys
    import tracemalloc
    from types import SimpleNamespace

    from cleverly.inference import bootstrap as boot

    data = SimpleNamespace(cluster=None)
    result = boot.BootstrapResult
    kept = 0

    def measure(**kwargs: Any) -> Any:
        # Both dictionary lists, design and final arrays are still live here.
        nonlocal kept
        kept = tracemalloc.get_traced_memory()[0]
        return result(**kwargs)

    def record(draw: Any) -> dict[str, tuple[float, float]]:
        return {f"term{i}{suffix}": (float(draw.seed), float(i)) for i in range(width)}

    def collect(n: int) -> None:
        design = boot._bootstrap_design(data, n_replicates=n, resampling="iid", random_state=0)
        boot._run_draws(design, record, n, 1, None)

    monkeypatch.setattr(boot, "BootstrapResult", measure)
    collect(5)
    names = sum(sys.getsizeof(f"term{i}{suffix}") for i in range(width))
    gc.collect()
    tracemalloc.start()
    try:
        collect(2)
        small = kept
        collect(300)
    finally:
        tracemalloc.stop()
    assert small <= boot._working_model_records(2, width, names, 120, 0)
    allowance = boot._working_model_records(300, width, names, 120, 0)
    assert kept <= allowance <= 2 * kept


def test_cluster_member_storage() -> None:
    import sys
    from types import SimpleNamespace

    from cleverly.inference import bootstrap as boot

    for rows, groups in ((10_000, 10_000), (100_000, 10)):
        data = SimpleNamespace(cluster=np.arange(rows) % groups)
        design = boot._bootstrap_design(
            data, n_replicates=500, resampling="cluster", random_state=0
        )
        assert design.members is not None
        retained = sys.getsizeof(design.members) + sum(map(sys.getsizeof, design.members))
        for n in (500, 2000):
            extra = boot._working_model_records(
                n, 2, 104, rows, groups
            ) - boot._working_model_records(n, 2, 104, rows, 0)
            assert retained - sys.getsizeof(()) == extra
