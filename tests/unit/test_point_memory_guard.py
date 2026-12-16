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
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly.utils.memory as memory_module
from cleverly import CausalStudy, PointTreatment
from cleverly.data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE, AdaptiveIPTW, _memory
from cleverly.estimators._memory import PointCounts, PointMemoryError
from cleverly.exceptions import MethodConfigurationError, RefusalReason
from cleverly.interventions import LearnedRule
from cleverly.longitudinal import _memory_guard
from cleverly.methods import CollaborativeTMLEMethod, TMLEMethod
from cleverly.riesz.engine import RieszTMLE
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


def test_every_checked_record_lies_in_the_stated_bound() -> None:
    for name, raw, peak, checked in generate.readings():
        predicted = _memory.MARGIN * raw
        if checked:
            assert peak <= predicted <= _memory.FACTOR * peak, name
    # The default learner library's cell (CatBoost at 100,000 x 356) reads 0.70 of the
    # prediction: below the factor of 2 at which the plan adds an allowance (review 7, 6b).
    catboost = next(r for r in generate.readings() if r[0] == "point_tmle-R1")
    assert 0.5 < _memory.MARGIN * catboost[1] / catboost[2] < 1.0


@pytest.mark.parametrize(("name", "n", "p"), generate.SHAPES)
def test_the_traced_peak_lies_in_the_bound(name: str, n: int, p: int) -> None:
    peak, counts = generate.trace_cell(name, n, p)
    predicted = _memory.predict(PointCounts(**counts)).predicted
    assert peak <= predicted <= _memory.FACTOR * peak


# ------------------------------------------------------------------ golden predictions

GiB = 2**30
D100K = 8 * 100_000 * 356  # one 100,000 x 356 design
G100K = 9 * D100K // 10  # its training gather at ten folds
STARTED4 = 4 * 251_658_240 + 67_108_864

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


@pytest.mark.parametrize("ratio", ["density", "classifier"])
def test_a_continuous_treatment_refuses_the_budget_and_skips_the_check(
    ratio: str, recorded: list[Any], checks: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Review 6, finding 1: the density table and the classifier ratio's stacked copies are
    not modelled, so a continuous-treatment fit is out of scope.  With the memory read as one
    byte, a fit that ran the check would refuse."""
    with pytest.raises(
        MethodConfigurationError, match=r"A TMLE fit of a continuous treatment .* runs no memory"
    ):
        _shift_fit(ratio, max_memory_bytes=2**40)
    monkeypatch.setattr(memory_module, "available_memory", lambda: 1)
    _shift_fit(ratio)
    assert checks == ["TMLE"]  # called, and it predicted nothing
    assert recorded == []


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


@pytest.mark.parametrize(
    ("engine", "name"),
    [
        (CTMLE, "CTMLE runs no memory guard"),
        (DRTMLE, "DRTMLE runs no memory guard"),
        (RieszTMLE, "RieszTMLE runs no memory guard"),
        (AdaptiveIPTW, "AdaptiveIPTW runs no memory guard"),
    ],
)
def test_an_unguarded_engine_refuses_the_budget_by_name(engine: type[TMLE], name: str) -> None:
    assert engine._point_memory_guard is False
    # The scope reads the class flag before any setting, so an unconstructed instance answers.
    estimator = object.__new__(engine)
    assert estimator._point_memory_scope(_small()) == engine.__name__
    from cleverly.methods import memory_budget_refusal

    assert name in memory_budget_refusal(engine.__name__).condition


def test_ctmle_refuses_the_budget_at_its_fit() -> None:
    estimator = CTMLE(
        outcome_learner=LogisticRegression(),
        treatment_learner=LogisticRegression(),
        estimands=["ate"],
    )
    estimator.max_memory_bytes = 2**30
    with pytest.raises(MethodConfigurationError, match="CTMLE runs no memory guard"):
        _quiet(lambda: estimator.fit(_small()))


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
