"""The local calibration test of a continuous-time survival fit's curves (X131 Part B).

The exact-law witnesses enumerate a finite law and check that each covariate stratum's bin means
are uniform under the true curves, and that a curve equal to the law given fewer covariates keeps
the pooled means uniform while a stratum's are not. The statistic is checked against a hand
computation, and the split and the treatment column each have a control that fails when they are
lost. The test's size and power are the registered study's.
"""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Iterator
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression

from cleverly import plotting
from cleverly._refusal import RefusalReason
from cleverly.exceptions import CapabilityError
from cleverly.learners._fitting import seed_unset
from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard, LocalCalibration, _pit
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.diagnostics import (
    IN_SAMPLE_TEXT,
    LOCAL_CAVEATS,
    NO_DATA_TEXT,
    NO_ESTIMATOR_TEXT,
    OTHER_REGRESSOR_TEXT,
    default_regressor,
    local_calibration,
)
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import censored_pit_configuration

B = 10


@pytest.fixture(autouse=True)
def _one_openmp_thread() -> Iterator[None]:
    """Fit this module's boosters on one OpenMP thread.

    The tests fit hundreds of small ``HistGradientBoostingRegressor`` models. Under xdist every
    worker's booster otherwise starts a thread per core, and the oversubscribed spin-waits took
    one test past 1,500 s on a CI shard that runs it in 26 s alone. Thread count changes no
    statistic these tests check.
    """
    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=1, user_api="openmp"):
        yield


# --------------------------------------------------------------------------- the finite law

SUPPORT = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
CUT = 4.0
#: P(T = t | x) for x in {0, 1}, in multiples of 0.05 (one cause), and P(C = c | x).
EVENT = {0: np.array([0.15, 0.30, 0.15, 0.20, 0.20]), 1: np.array([0.20, 0.15, 0.25, 0.20, 0.20])}
CENSOR = {0: np.array([0.15, 0.10, 0.20, 0.25, 0.30]), 1: np.array([0.10, 0.25, 0.10, 0.15, 0.40])}


def _steps(mass: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    through = 1.0 - np.cumsum(mass)
    return through + mass, through


def _law(censor: dict[int, np.ndarray], pooled: bool) -> dict[str, np.ndarray]:
    """Every outcome, repeated by its probability in units of 1/1600 (exact row means).

    Rows read the true curves of their stratum, or with ``pooled`` the event curve of the two
    strata mixed (the law given no covariates), a reduction of the covariates.
    """
    mixed = (EVENT[0] + EVENT[1]) / 2.0
    columns: dict[str, list[float]] = {
        key: [] for key in ("x", "time", "status", "S-", "S", "G-", "G")
    }
    for x in (0, 1):
        event_before, event_through = _steps(mixed if pooled else EVENT[x])
        censor_before, censor_through = _steps(censor[x])
        for ti, t in enumerate(SUPPORT):
            for ci, c in enumerate(SUPPORT):
                count = round(EVENT[x][ti] * censor[x][ci] / 0.0025)
                observed = min(t, c)
                k = int(np.searchsorted(SUPPORT, min(observed, CUT)))
                row = {
                    "x": x,
                    "time": observed,
                    "status": 1 if t <= c else 0,
                    "S-": event_before[k],
                    "S": event_through[k],
                    "G-": censor_before[k],
                    "G": censor_through[k],
                }
                for key, value in row.items():
                    columns[key].extend([value] * count)
    return {key: np.asarray(value) for key, value in columns.items()}


def _masses(law: dict[str, np.ndarray], curve: str) -> np.ndarray:
    before, through = (law["S-"], law["S"]) if curve == "survival" else (law["G-"], law["G"])
    return _pit.contributions(before, through, law["time"], law["status"], CUT, curve, B)


@pytest.mark.parametrize("curve", ["survival", "censoring"])
def test_each_stratum_s_bin_means_are_uniform_under_the_true_curves(curve: str) -> None:
    # The censoring law differs between the strata, so only the pointwise claim makes each
    # stratum's means exact; Part A's test checked the pooled means only.
    law = _law(CENSOR, pooled=False)
    masses = _masses(law, curve)
    for x in (0, 1):
        np.testing.assert_allclose(masses[law["x"] == x].mean(axis=0), 1.0 / B, atol=1e-12)


def test_a_curve_given_fewer_covariates_is_uniform_pooled_but_not_by_stratum() -> None:
    # Zhao et al. (2021), Theorem 1, made exact for the censored form: with censoring the same in
    # both strata, the pooled curve's global bin means are uniform, and a stratum's are not.
    law = _law({0: CENSOR[0], 1: CENSOR[0]}, pooled=True)
    masses = _masses(law, "survival")
    np.testing.assert_allclose(masses.mean(axis=0), 1.0 / B, atol=1e-12)
    worst = np.abs(masses[law["x"] == 0].mean(axis=0) - 1.0 / B).max()
    assert worst > 1e-2


# --------------------------------------------------------------------------- the statistic


class _Stub:
    """A regressor that predicts the training mean plus the first column times a weight."""

    def __init__(self, weight: float = 0.05) -> None:
        self.weight = weight

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        return {"weight": self.weight}

    def set_params(self, **params: Any) -> _Stub:
        self.weight = params.get("weight", self.weight)
        return self

    def fit(self, X: np.ndarray, y: np.ndarray) -> _Stub:
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.mean_ + self.weight * np.asarray(X)[:, 0]


def _fixed(n: int = 300, seed: int = 4) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    c = rng.dirichlet(np.ones(B), size=n)
    return c, X


def test_the_split_is_the_documented_one() -> None:
    train, test = _pit.split_rows(10, 7)
    order = np.random.default_rng(7).permutation(10)
    np.testing.assert_array_equal(test, order[:5])
    np.testing.assert_array_equal(train, order[5:])
    assert sorted(np.concatenate([train, test]).tolist()) == list(range(10))
    train, test = _pit.split_rows(11, 7)
    assert (train.size, test.size) == (6, 5)


def test_the_statistic_matches_a_hand_computation() -> None:
    c, X = _fixed()
    reading = _pit.split_test(c, X, _Stub(), 11, "survival")
    train, test = _pit.split_rows(len(c), 11)
    predicted = c[train].mean(axis=0)[None, :] + 0.05 * X[test, :1]
    terms = ((c[test] - 1.0 / B) * (predicted - 1.0 / B)).sum(axis=1)
    t = np.sqrt(test.size) * terms.mean() / terms.std(ddof=1)
    assert reading.statistic == pytest.approx(t, rel=1e-12)
    assert reading.p_value == pytest.approx(stats.norm.sf(t), rel=1e-12)
    assert (reading.n_train, reading.n_test) == (train.size, test.size)
    np.testing.assert_array_equal(reading.test_rows, test)
    same = _pit.split_test(c, X, _Stub(), 11, "survival", _mutation="same_half")
    assert same.statistic != pytest.approx(reading.statistic, rel=1e-6)


def test_an_unknown_mutation_is_refused() -> None:
    c, X = _fixed()
    with pytest.raises(ValueError, match="unknown mutation"):
        _pit.split_test(c, X, _Stub(), 1, "survival", _mutation="flip")  # type: ignore[arg-type]


def test_a_constant_regression_withholds_the_test() -> None:
    c, X = _fixed()
    reading = _pit.split_test(
        c, X, DummyRegressor(constant=0.1, strategy="constant"), 1, "survival"
    )
    assert reading.p_value is None and reading.reason == _pit.NO_DIRECTION_TEXT


def test_too_few_rows_withhold_the_test() -> None:
    c, X = _fixed(n=150)
    reading = _pit.split_test(c, X, _Stub(), 1, "survival")
    assert reading.p_value is None and reading.reason == _pit.TOO_FEW_ROWS_TEXT
    assert reading.n_test == 0


# --------------------------------------------------------------------------- exact-null draws


def _null_draw(n: int, seed: int) -> dict[str, np.ndarray]:
    """Two covariates, exponential event and censoring hazards that both depend on them."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 2))
    rate = 0.6 * np.exp(0.5 * X[:, 0] - 0.4 * X[:, 1])
    censor = 0.4 * np.exp(0.4 * X[:, 1])
    t = rng.exponential(1 / rate)
    c = rng.exponential(1 / censor)
    time = np.minimum(t, c)
    end = float(np.quantile(time, 0.9))
    end = float(time[time <= end].max())
    read = np.minimum(time, end)
    return {
        "X": X,
        "time": time,
        "status": (t <= c).astype(int),
        "S": np.exp(-rate * read),
        "G": np.exp(-censor * read),
        "end": np.asarray(end),
    }


def _small() -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(
        max_iter=20, learning_rate=0.1, max_leaf_nodes=7, min_samples_leaf=20, early_stopping=False
    )


def test_the_split_control_rejects_and_the_shipped_path_centres() -> None:
    # Fitting the regression on the rows it tests makes the mean term positive by overfit, so
    # this control fails if the split is lost. The shipped path's statistics centre at zero (a
    # code-path guard; the study's oracle cells hold the size claim).
    shipped, mutated = [], []
    regressor = default_regressor().set_params(max_iter=20)
    for seed in range(60):
        draw = _null_draw(400, seed)
        args = (draw["S"], draw["S"], draw["time"], draw["status"], float(draw["end"]))
        shipped.append(_pit.local_reading(*args, "survival", draw["X"], regressor, seed).statistic)
        mutated.append(
            _pit.local_reading(
                *args, "survival", draw["X"], regressor, seed, _mutation="same_half"
            ).p_value
        )
    assert abs(float(np.mean(shipped))) < 0.5
    assert np.mean(np.asarray(mutated) < 0.05) > 0.5


def _treatment_draw(n: int, seed: int) -> dict[str, np.ndarray]:
    """An arm-by-L1 event effect with a randomized arm and censoring that ignores the arm.

    The rows read the curve of the reduction ``S(t | L)``, the two arms' curves mixed. Its bin
    means given ``L`` are exactly uniform (Zhao et al. 2021, Theorem 1, with ``g(a, l) = l``),
    so only the arm column can show the miss.
    """
    rng = np.random.default_rng(seed)
    L = rng.normal(size=(n, 1))
    A = rng.binomial(1, 0.5, n).astype(float)
    rates = 0.5 * np.exp(np.outer(np.array([0.0, 2.0]), L[:, 0]))
    t = rng.exponential(1 / rates[A.astype(int), np.arange(n)])
    censor = 0.3 * np.exp(0.3 * L[:, 0])
    c = rng.exponential(1 / censor)
    time = np.minimum(t, c)
    end = float(time.max())
    curve = 0.5 * np.exp(-rates[0] * time) + 0.5 * np.exp(-rates[1] * time)
    return {
        "X": np.column_stack([A, L]),
        "time": time,
        "status": (t <= c).astype(int),
        "S": curve,
        "end": np.asarray(end),
    }


def test_only_the_arm_column_shows_a_curve_that_ignores_the_arm() -> None:
    # ``permute_x`` breaks the link between the rows and their covariates, so it loses the
    # detection too: the study's M2 control reads that mutation.
    with_arm, without_arm, permuted, global_ = [], [], [], []
    for seed in range(16):
        draw = _treatment_draw(1000, seed)
        args = (draw["S"], draw["S"], draw["time"], draw["status"], float(draw["end"]))
        regressor = _small()
        with_arm.append(_pit.local_reading(*args, "survival", draw["X"], regressor, seed).p_value)
        without_arm.append(
            _pit.local_reading(*args, "survival", draw["X"][:, 1:], regressor, seed).p_value
        )
        permuted.append(
            _pit.local_reading(
                *args, "survival", draw["X"], regressor, seed, _mutation="permute_x"
            ).p_value
        )
        global_.append(_pit.pit_reading(*args, "survival").p_value)
    assert np.mean(np.asarray(with_arm) < 0.05) > 0.8
    assert np.mean(np.asarray(without_arm) < 0.05) <= 0.25
    assert np.mean(np.asarray(permuted) < 0.05) <= 0.25
    assert np.mean(np.asarray(global_) < 0.05) <= 0.25


def test_the_where_table_puts_the_miss_where_it_grows() -> None:
    # The mixed curve misses each arm more as |L1| grows, so the most deviating tenth holds the
    # large |L1| rows; a symmetric miss leaves the column's own mean near 0 there.
    draw = _treatment_draw(1000, 3)
    reading = _pit.local_reading(
        draw["S"],
        draw["S"],
        draw["time"],
        draw["status"],
        float(draw["end"]),
        "survival",
        draw["X"],
        _small(),
        5,
    )
    table = survival_diagnostics._where(reading, draw["X"], ("arm", "L1"))
    assert len(table) == 10
    assert sum(row["rows"] for row in table) == reading.n_test
    deviation = [row["deviation"] for row in table]
    assert deviation == sorted(deviation)
    assert table[-1]["abs_mean_L1"] > table[0]["abs_mean_L1"] + 0.5


# --------------------------------------------------------------------------- the report


def _frame(n: int = 600, seed: int = 3, labels: tuple[Any, Any] = (0, 1)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-0.5 * w)))
    t = rng.exponential(1 / np.exp(-0.8 + 0.5 * w - 0.4 * a))
    c = rng.exponential(1 / np.exp(-1.2 + 0.3 * w))
    return pd.DataFrame(
        {
            "time": np.minimum(t, c),
            "event": (t <= c).astype(int),
            "A": np.where(a == 1, labels[1], labels[0]),
            "W": w,
        }
    )


def _fit(frame: pd.DataFrame, cross_fit: bool, random_state: int | None = 0) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousSurvivalTMLE(
            [1.0, 2.0],
            cross_fit=cross_fit,
            n_folds=5,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
            random_state=random_state,
        ).fit(frame, time="time", event="event", treatment="A", baseline=["W"])


@pytest.fixture(scope="module")
def crossfit() -> Any:
    return _fit(_frame(), cross_fit=True)


def test_a_cross_fitted_fit_reports_both_readings(crossfit: Any) -> None:
    survival, censoring = local_calibration(crossfit).values()
    for reading, curve in ((survival, "survival"), (censoring, "censoring")):
        assert isinstance(reading, LocalCalibration) and reading.curve == curve
        assert reading.p_value is not None and 0.0 <= reading.p_value <= 1.0
        assert (reading.n_train, reading.n_test) == (300, 300)
        assert reading.seed == 0 and reading.default_regressor
        assert reading.covariates == ("arm", "W")
        assert reading.caveats == LOCAL_CAVEATS
        assert len(reading.where) == 10
        assert reading.to_frame().shape[0] == 10
    again = local_calibration(crossfit)
    assert [r.statistic for r in again.values()] == [survival.statistic, censoring.statistic]
    other = local_calibration(crossfit, seed=99)
    assert other["survival"].statistic != survival.statistic


def _witness_frame(n: int, seed: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The treatment witness as a frame with string arm labels, and its oracle draw."""
    draw = _treatment_draw(n, seed)
    frame = pd.DataFrame(
        {
            "time": draw["time"],
            "event": draw["status"],
            "A": np.where(draw["X"][:, 0] == 1.0, "treated", "control"),
            "L1": draw["X"][:, 1],
        }
    )
    return frame, draw


def _witness_fit(frame: pd.DataFrame) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousSurvivalTMLE(
            [1.0],
            cross_fit=True,
            n_folds=2,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
            random_state=0,
        ).fit(frame, time="time", event="event", treatment="A", baseline=["L1"])


@pytest.fixture(scope="module")
def witness() -> tuple[Any, Any, dict[str, np.ndarray]]:
    """A fit of the treatment witness with string arm labels; its record arrays swapped for the
    reduction curve ``S(t | L)`` and the true censoring curve, so only the arm column can show
    the survival curve's miss and the censoring curve is calibrated. The curves are read up to
    the fit's own grid end, the last observed time at or before its target time, as a fit's are."""
    frame, draw = _witness_frame(1000, 0)
    fit = _witness_fit(frame)
    time = draw["time"]
    end = float(time[time <= survival_diagnostics._last(fit)].max())
    read = np.minimum(time, end)
    L, rates = draw["X"][:, 1], 0.5 * np.exp(np.outer(np.array([0.0, 2.0]), draw["X"][:, 1]))
    survival = 0.5 * np.exp(-rates[0] * read) + 0.5 * np.exp(-rates[1] * read)
    retention = np.exp(-0.3 * np.exp(0.3 * L) * read)
    record = dataclasses.replace(
        fit.record,
        survival_before_time=survival,
        survival_through_time=survival,
        retention_at_time=retention,
        retention_through_time=retention,
        grid_end=end,
    )
    draw = {**draw, "S": survival, "end": np.asarray(end)}
    return fit, dataclasses.replace(fit, record=record), draw


def test_the_arm_reaches_the_reading_as_the_fit_s_code(
    witness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shipped reading rejects; the same reading with the arm column zeroed (no split can
    # use it) does not. String labels code as the 0/1 fit.
    fit, swapped, draw = witness
    frame, _ = _witness_frame(1000, 0)
    coded = _witness_fit(frame.assign(A=(frame["A"] == "treated").astype(int)))
    labelled_x = survival_diagnostics._covariate_matrix(fit)
    np.testing.assert_array_equal(labelled_x, survival_diagnostics._covariate_matrix(coded))
    np.testing.assert_array_equal(labelled_x, draw["X"])
    shipped = local_calibration(swapped)["survival"]
    assert shipped.statistic is not None and shipped.statistic > 3.0
    monkeypatch.setattr(
        survival_diagnostics,
        "_covariate_matrix",
        lambda result: np.column_stack([np.zeros(len(frame)), draw["X"][:, 1:]]),
    )
    dropped = local_calibration(swapped)["survival"]
    assert dropped.statistic is not None and dropped.statistic < 2.0


def test_each_run_reads_its_own_curve_with_the_derived_seeds(witness: Any) -> None:
    # The censoring run reads the retention arrays, the survival run the survival arrays, each
    # with the split and model seeds spawned from the fit's seed and the run's index.
    _, swapped, draw = witness
    readings = local_calibration(swapped)
    X = survival_diagnostics._covariate_matrix(swapped)
    record = swapped.record
    arrays = {
        "survival": (record.survival_before_time, record.survival_through_time),
        "censoring": (record.retention_at_time, record.retention_through_time),
    }
    for index, (curve, reading) in enumerate(
        zip(("survival", "censoring"), readings.values(), strict=True)
    ):
        split_seed, model_seed = np.random.SeedSequence([0, 131, index]).spawn(2)
        regressor = seed_unset(default_regressor(), int(model_seed.generate_state(1)[0]))
        direct = _pit.local_reading(
            *arrays[curve],
            draw["time"],
            draw["status"],
            float(draw["end"]),
            curve,
            X,
            regressor,
            split_seed,
            last=survival_diagnostics._last(swapped),
        )
        assert reading.statistic == direct.statistic
    assert readings["survival"].statistic != readings["censoring"].statistic


def test_a_licensed_rule_prints_the_verdict(witness: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    # A covered reading fails at 5% and passes otherwise, with the rule's sentence.
    monkeypatch.setattr(
        interpretation,
        "resolve",
        lambda *args, **kwargs: interpretation.Resolution(
            rung="L2", licensed=True, sentence="the rule's sentence"
        ),
    )
    survival, censoring = local_calibration(witness[1]).values()
    assert survival.p_value is not None and survival.p_value < 0.05
    assert survival.passed is False and survival.scope_sentence == "the rule's sentence"
    assert censoring.p_value is not None and censoring.p_value >= 0.05
    assert censoring.passed is None and censoring.scope_sentence == "the rule's sentence"


def test_an_in_sample_fit_withholds_the_test() -> None:
    for reading in local_calibration(_fit(_frame(), cross_fit=False)).values():
        assert reading.p_value is None and reading.where is None and reading.passed is None
        assert reading.reason == IN_SAMPLE_TEXT and reading.in_sample


def test_a_result_built_by_hand_withholds_the_test(crossfit: Any) -> None:
    for reading in local_calibration(dataclasses.replace(crossfit, data=None)).values():
        assert reading.p_value is None and reading.reason == NO_DATA_TEXT


def test_a_fit_without_a_seed_still_reads_reproducibly() -> None:
    # The engine records the seed it resolved, so the split is reproducible from the result.
    fit = _fit(_frame(), cross_fit=True, random_state=None)
    first, again = local_calibration(fit)["survival"], local_calibration(fit)["survival"]
    assert first.p_value is not None and first.statistic == again.statistic
    assert local_calibration(fit, seed=first.seed)["survival"].statistic == first.statistic


def test_a_result_without_an_estimator_withholds_the_test(crossfit: Any) -> None:
    for reading in local_calibration(dataclasses.replace(crossfit, estimator=None)).values():
        assert reading.p_value is None and reading.reason == NO_ESTIMATOR_TEXT


def test_another_regressor_prints_its_p_value_without_a_verdict(
    crossfit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Even when a registry row covers the fit, the verdict is calibrated with the default only.
    monkeypatch.setattr(
        interpretation,
        "resolve",
        lambda *args, **kwargs: pytest.fail("the registry is read for a user regressor"),
    )
    reading = local_calibration(crossfit, regressor=_small())["survival"]
    assert reading.p_value is not None and reading.passed is None
    assert reading.reason == OTHER_REGRESSOR_TEXT and not reading.default_regressor


def test_an_empty_registry_states_no_verdict(
    crossfit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", ())
    assert all(reading.passed is None for reading in local_calibration(crossfit).values())


def test_the_default_regressor_never_stops_early() -> None:
    rng = np.random.default_rng(0)
    model = default_regressor().fit(rng.normal(size=(24_000, 2)), rng.normal(size=24_000))
    assert model.n_iter_ == 100


def test_local_calibration_refuses_every_other_family_and_bad_arguments(crossfit: Any) -> None:
    from tests.unit._capability_sweep_support import (
        fit_binary,
        fit_continuous_longitudinal,
        fit_ltmle,
    )

    # The longitudinal families read their clocks (test_path_calibration.py).
    assert set(local_calibration(fit_ltmle())) == {"survival", "censoring"}
    assert set(local_calibration(fit_continuous_longitudinal())) == {
        "survival",
        "censoring",
        "visit",
    }
    for call in (
        lambda: local_calibration(fit_binary()),
        lambda: local_calibration(crossfit, regressor=object()),
        lambda: local_calibration(crossfit, seed=1.5),
        lambda: local_calibration(crossfit, seed=-1),
        lambda: local_calibration(crossfit, regressor=HistGradientBoostingRegressor),
        lambda: local_calibration(crossfit, regressor=LogisticRegression()),
    ):
        with pytest.raises(CapabilityError) as caught:
            call()
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION


def test_the_configuration_records_the_local_kind(crossfit: Any) -> None:
    fit = censored_pit_configuration(crossfit, "survival", local=True)
    assert fit.estimand_kind == interpretation.CENSORED_PIT_LOCAL_KIND
    assert fit.inference == interpretation.CENSORED_PIT_LOCAL_INSTRUMENT
    assert interpretation._plain_inference(fit.inference) == "a local censored PIT reading"


# --------------------------------------------------------------------------- the picture


def test_the_plot_draws_one_panel_per_reading(crossfit: Any) -> None:
    readings = local_calibration(crossfit)
    fig = plotting.calibration(readings)
    assert len([ax for ax in fig.axes if ax.get_title(loc="left")]) == 2
    bars = [p for ax in fig.axes for p in ax.patches if p.get_gid() == "cleverly-local-bin"]
    assert len(bars) == 2 * 2 * B
    plt.close(fig)
    fig = readings["survival"].plot()
    assert len([ax for ax in fig.axes if ax.get_title(loc="left")]) == 1
    subtitle = " ".join(text.get_text() for text in fig.texts)
    subtitle += " ".join(text.get_text() for ax in fig.axes for text in ax.texts)
    assert f"t = {readings['survival'].statistic:.3g}" in subtitle
    assert f"p = {readings['survival'].p_value:.3g}" in subtitle
    plt.close(fig)


def test_the_report_states_why_a_split_reads_nothing(crossfit: Any) -> None:
    constant = DummyRegressor(constant=0.1, strategy="constant")
    for reading in local_calibration(crossfit, regressor=constant).values():
        assert reading.p_value is None and reading.reason == _pit.NO_DIRECTION_TEXT
    small = _fit(_frame(n=150), cross_fit=True)
    for reading in local_calibration(small).values():
        assert reading.p_value is None and reading.reason == _pit.TOO_FEW_ROWS_TEXT


def test_the_plot_refuses_what_a_reading_does_not_hold(crossfit: Any) -> None:
    readings = local_calibration(crossfit)
    _, ax = plt.subplots()
    for kwargs in ({"regimen": "1"}, {"horizon": 0}, {"cause": "1"}):
        with pytest.raises(CapabilityError) as caught:
            plotting.calibration(readings["survival"], **kwargs)
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    with pytest.raises(CapabilityError):
        plotting.calibration(readings, ax=ax)
    withheld = local_calibration(_fit(_frame(), cross_fit=False))["survival"]
    with pytest.raises(CapabilityError, match="no table to draw"):
        plotting.calibration(withheld)
    plt.close("all")


def test_the_censoring_masses_read_a_censoring_at_the_last_time_as_past_the_cut() -> None:
    # The censoring fit stops short of the last time, so the local test's masses, like the
    # global test's, read a censoring there on [0, G(last-)]; without ``last`` it is an
    # observed censoring, spread over its jump [G(last), G(last-)].
    before = np.array([0.9, 0.6])
    through = np.array([0.9, 0.3])
    time = np.array([0.5, 1.0])
    status = np.array([1, 0])
    plain = _pit.contributions(before, through, time, status, 1.0, "censoring", 10)
    cut = _pit.contributions(before, through, time, status, 1.0, "censoring", 10, last=1.0)
    np.testing.assert_allclose(
        plain[1], np.r_[np.zeros(3), np.full(3, 1 / 3), np.zeros(4)], atol=1e-12
    )
    np.testing.assert_allclose(cut[1], np.r_[np.full(6, 1 / 6), np.zeros(4)])
    np.testing.assert_allclose(cut[0], plain[0])


def test_the_report_path_hands_the_fit_s_last_time_to_the_masses(
    witness: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The shipped reading passes the fit's last time down to the bin masses, so the local test
    # reads the censoring run as the global test does. Continuous draws put no censoring at the
    # last time, so the readings alone cannot see this plumbing; the calls are recorded instead.
    seen: list[Any] = []
    original = _pit.contributions

    def recording(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("last"))
        return original(*args, **kwargs)

    monkeypatch.setattr(_pit, "contributions", recording)
    local_calibration(witness[1])
    assert seen == [survival_diagnostics._last(witness[1])] * 2
