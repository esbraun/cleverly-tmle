"""The path censored PIT and the per-step split test on the longitudinal families (X131 Part C).

The construction against the true hazards of a law whose hazards read a covariate measured after
baseline, the at-risk rules of each clock against the raw data, the history the per-step test
reads, witnesses that the readings read the stored out-of-fold hazards, the continuous-time tie
rules under constant jumps, the observed design on a unit that follows no regime, and the
withholds and refusals of the X131 plan, Part C, section 2.6.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly._refusal import RefusalReason
from cleverly.exceptions import CapabilityError
from cleverly.longitudinal import LTMLE, SequentialGComputation
from cleverly.survival import ContinuousLongitudinalTMLE, CoxHazard, _pit
from cleverly.survival import _longitudinal_nuisance as nuisance
from cleverly.survival import _longitudinal_stream as stream
from cleverly.survival import longitudinal as continuous_module
from cleverly.survival._path_calibration import (
    NO_HAZARD_TEXT,
    WINDOW_TEXT,
    _observed_hazards,
    continuous_longitudinal_clocks,
    longitudinal_clocks,
)
from cleverly.survival.diagnostics import (
    IN_SAMPLE_TEXT,
    CensoredPIT,
    LocalCalibration,
    censored_pit,
    local_calibration,
)
from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct

pytestmark = pytest.mark.xdist_group("path_calibration")

K = 4


def _law_frame(n: int, seed: int) -> pd.DataFrame:
    """Law LD of the plan: a covariate after baseline drives the event and the censoring.

    Wide, one row per unit: ``W``, ``L1``, ``A`` at baseline, then per node ``k`` the
    retention ``C_k`` (``0`` once censored, missing after an event) and the cumulative outcome
    ``Y_k`` (missing once censored), with ``L_k`` measured at node ``k`` while under follow-up.
    """
    rng = np.random.default_rng(seed)
    W = rng.normal(size=n)
    A = rng.binomial(1, expit(0.3 * W)).astype(float)
    L = 0.5 * W + rng.normal(size=n)
    out: dict[str, Any] = {"W": W, "L1": L.copy(), "A": A}
    alive = np.ones(n, dtype=bool)
    observed = np.ones(n, dtype=bool)
    for k in range(1, K + 1):
        if k > 1:
            L = 0.6 * L + 0.4 * A + rng.normal(size=n)
            out[f"L{k}"] = np.where(alive & observed, L, np.nan)
        risk = alive & observed
        C = rng.binomial(1, expit(2.2 - 0.6 * L + 0.3 * A)).astype(bool)
        Y = rng.binomial(1, expit(-2.0 + 0.8 * L - 0.5 * A + 0.2 * W)).astype(bool)
        out[f"C{k}"] = np.where(risk, C.astype(float), np.where(observed, np.nan, 0.0))
        out[f"Y{k}"] = np.where(risk & C, Y.astype(float), np.where(alive, np.nan, 1.0))
        observed &= np.where(risk, C, True)
        alive &= ~(risk & C & Y)
    frame = pd.DataFrame(out)
    for k in range(2, K + 1):
        gone = frame[f"Y{k - 1}"] == 1
        frame.loc[gone, f"C{k}"] = np.nan
        frame.loc[gone, f"Y{k}"] = 1.0
        frame.loc[frame[f"C{k - 1}"] == 0, f"C{k}"] = 0.0
    return frame


COLUMNS: dict[str, Any] = {
    "treatment": "A",
    "baseline": ["W", "L1"],
    "censoring": [f"C{k}" for k in range(1, K + 1)],
    "time_varying": [[]] + [[f"L{k}"] for k in range(2, K + 1)],
    "outcome": [f"Y{k}" for k in range(1, K + 1)],
}


def _ltmle(frame: pd.DataFrame, **kwargs: Any) -> Any:
    settings: dict[str, Any] = {
        "survival_model": "hazard",
        "targeting": "one_step",
        "outcome_learner": LogisticRegression(max_iter=500),
        "treatment_learner": LogisticRegression(max_iter=500),
        "censoring_learner": LogisticRegression(max_iter=500),
        "pseudo_learner": LinearRegression(),
        "n_folds": 3,
        "random_state": 0,
    }
    settings.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return LTMLE({"never": 0, "always": 1}, **settings).fit(frame, **COLUMNS)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return _law_frame(500, 1)


@pytest.fixture(scope="module")
def hazard_fit(frame: pd.DataFrame) -> Any:
    return _ltmle(frame)


COX = {
    "hazard_library": [CoxHazard("main")],
    "visit_library": [CoxHazard("main")],
    "censoring_library": [CoxHazard("main")],
}


def _continuous(frame: pd.DataFrame, **kwargs: Any) -> Any:
    settings: dict[str, Any] = {
        "regimes": {"always": 1, "never": 0},
        "reference": "never",
        "cross_fit": True,
        "random_state": 0,
        **COX,
    }
    settings.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousLongitudinalTMLE([10.0, 20.0], **settings).fit(frame, **CT_COLUMNS)


@pytest.fixture(scope="module")
def ct_frame() -> pd.DataFrame:
    return simulate_ct(300, 1)


# --------------------------------------------------------------------------- construction


def test_path_intervals_match_a_hand_loop() -> None:
    hazards = np.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.2, 0.2, 0.2]])
    at_risk = np.array([[True, True, True], [True, False, True], [True, True, True]])
    last = np.array([1, 2, 2])
    fired = np.array([True, False, False])
    before, through, status = _pit.path_intervals(hazards, at_risk, last, fired)
    # Unit 0 fires at step 1; unit 1 skips step 1 and stops after step 2; unit 2 reaches the end.
    np.testing.assert_allclose(before, [0.9, 0.6 * 0.4, 0.8**3])
    np.testing.assert_allclose(through, [0.9 * 0.8, 0.6 * 0.4, 0.8**3])
    np.testing.assert_array_equal(status, [1, 0, 0])


def _true_clock(n: int, seed: int) -> tuple[np.ndarray, ...]:
    """Law LD's event clock under its true hazards: hazards, at-risk, last, fired, steps."""
    rng = np.random.default_rng(seed)
    W = rng.normal(size=n)
    A = rng.binomial(1, expit(0.3 * W))
    L = 0.5 * W + rng.normal(size=n)
    hazards = np.zeros((n, K))
    at_risk = np.zeros((n, K), dtype=bool)
    fires = np.zeros((n, K), dtype=bool)
    alive = np.ones(n, dtype=bool)
    observed = np.ones(n, dtype=bool)
    for k in range(K):
        if k:
            L = 0.6 * L + 0.4 * A + rng.normal(size=n)
        lam = expit(-2.0 + 0.8 * L - 0.5 * A + 0.2 * W)
        C = rng.random(n) < expit(2.2 - 0.6 * L + 0.3 * A)
        Y = rng.random(n) < lam
        risk = alive & observed & C
        hazards[:, k], at_risk[:, k], fires[:, k] = lam, risk, risk & Y
        observed &= C | ~(alive & observed)
        alive &= ~(risk & Y)
    steps = np.where(at_risk.any(1), K - 1 - np.argmax(at_risk[:, ::-1], 1), -1)
    fired = fires[np.arange(n), np.maximum(steps, 0)] & (steps >= 0)
    return hazards, at_risk, steps, fired, fires


def test_the_true_hazards_give_uniform_bins_and_centred_residuals() -> None:
    hazards, at_risk, last, fired, fires = _true_clock(20_000, 3)
    before, through, status = _pit.path_intervals(hazards, at_risk, last, fired)
    reading = _pit.pit_reading(
        before, through, np.zeros(before.size), status, 1.0, "survival", groups=np.arange(20_000)
    )
    masses = np.asarray(reading.masses)
    width = 1.0 / masses.size
    se = np.sqrt(width * (1 - width) / before.size)
    assert np.all(np.abs(masses - width) < 4 * se), masses
    residual = (fires.astype(float) - hazards)[at_risk]
    assert abs(residual.mean()) < 4 * residual.std() / np.sqrt(residual.size)


# --------------------------------------------------------------------------- longitudinal


def test_the_longitudinal_clocks_follow_the_node_order(
    hazard_fit: Any, frame: pd.DataFrame
) -> None:
    # Within a node, censoring comes first: a unit censored at t leaves the event clock after
    # t - 1, and a unit with an event at t leaves the censoring clock after t.
    clocks = longitudinal_clocks(hazard_fit)
    C = frame[[f"C{k}" for k in range(1, K + 1)]].to_numpy()
    Y = frame[[f"Y{k}" for k in range(1, K + 1)]].to_numpy()
    kept = C == 1
    passed = np.cumprod(np.c_[np.ones(len(frame)), kept], axis=1).astype(bool)
    event = Y == 1
    free = np.c_[np.ones(len(frame), dtype=bool), ~event]
    first = np.c_[event[:, :1], event[:, 1:] & ~event[:, :-1]]
    survival_risk = passed[:, 1:] & free[:, :-1]
    censoring_risk = passed[:, :-1] & free[:, :-1]
    # Witnesses: units censored at a node and units with an event at a node both occur.
    assert (~kept & censoring_risk).any() and (first & survival_risk).any()
    hazards = _observed_hazards(hazard_fit)
    retention = np.column_stack(
        [np.asarray(c, dtype=float) for c in hazard_fit.mechanism.censoring_observed]
    )
    for name, risk, lam, fire in (
        ("survival", survival_risk, hazards, first & survival_risk),
        ("censoring", censoring_risk, 1 - retention, ~kept & censoring_risk),
    ):
        clock = clocks[name]
        last = np.where(risk.any(1), K - 1 - np.argmax(risk[:, ::-1], 1), -1)
        fired = fire[np.arange(len(frame)), np.maximum(last, 0)] & (last >= 0)
        before, through, _ = _pit.path_intervals(lam, risk, last, fired)
        np.testing.assert_array_equal(clock.fired, fired)
        np.testing.assert_allclose(clock.before, before, rtol=1e-12)
        np.testing.assert_allclose(clock.through, through, rtol=1e-12)
        assert clock.residual.size == int(risk.sum())


def test_the_per_step_history_holds_no_later_value(hazard_fit: Any) -> None:
    # A later block is 0, never missing: a value missing exactly when the unit left would leak
    # the event to the regression.
    clock = longitudinal_clocks(hazard_fit)["survival"]
    step = clock.history[:, 0]
    later = clock.history_step[None, :] > step[:, None]
    assert later.any()
    assert np.all(clock.history[later] == 0.0)
    assert np.isfinite(clock.history).all()
    assert clock.history_names[0] == "step"


def test_a_cross_fitted_hazard_fit_reads_both_clocks(hazard_fit: Any) -> None:
    pit = censored_pit(hazard_fit)
    local = local_calibration(hazard_fit)
    assert set(pit) == set(local) == {"survival", "censoring"}
    for name in ("survival", "censoring"):
        assert isinstance(pit[name], CensoredPIT) and pit[name].p_value is not None
        assert isinstance(local[name], LocalCalibration) and local[name].p_value is not None
        assert local[name].form == "per_step"


def _replace_first(result: Any, **changes: Any) -> Any:
    repeat = dataclasses.replace(result.repeats[0], **changes)
    return dataclasses.replace(result, repeats=(repeat, *result.repeats[1:]))


def test_the_readings_read_the_stored_out_of_fold_hazards(hazard_fit: Any) -> None:
    # Witness: change one stored array and only its clock's reading moves.
    initial = hazard_fit.initial_hazards
    stored = "hazards" if initial.observed is None else "observed"
    halved = dataclasses.replace(initial, **{stored: np.asarray(getattr(initial, stored)) * 0.5})
    shifted = _replace_first(hazard_fit, initial_hazards=halved)
    base, moved = censored_pit(hazard_fit), censored_pit(shifted)
    assert moved["survival"].masses != base["survival"].masses
    assert moved["censoring"].masses == base["censoring"].masses
    mechanism = hazard_fit.mechanism
    retained = tuple(np.clip(np.asarray(c) * 0.97, 0, 1) for c in mechanism.censoring_observed)
    other = _replace_first(
        hazard_fit, mechanism=dataclasses.replace(mechanism, censoring_observed=retained)
    )
    again = censored_pit(other)
    assert again["censoring"].masses != base["censoring"].masses
    assert again["survival"].masses == base["survival"].masses


def test_an_in_sample_fit_withholds_both_readings(frame: pd.DataFrame) -> None:
    fit = _ltmle(frame, n_folds=1)
    for reading in (*censored_pit(fit).values(), *local_calibration(fit).values()):
        assert reading.p_value is None and reading.reason == IN_SAMPLE_TEXT


def test_an_iterated_mean_fit_withholds_the_survival_clock(frame: pd.DataFrame) -> None:
    fit = _ltmle(frame, survival_model="iterated_mean", targeting="iterative")
    pit = censored_pit(fit)
    assert pit["survival"].p_value is None and pit["survival"].reason == NO_HAZARD_TEXT
    assert pit["censoring"].p_value is not None


def test_a_non_tmle_fit_is_redirected(frame: pd.DataFrame) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = SequentialGComputation(
            {"never": 0, "always": 1},
            outcome_learner=LinearRegression(),
            censoring_learner=LogisticRegression(max_iter=500),
            n_folds=1,
            random_state=0,
        ).fit(frame, **COLUMNS)
    for call in (censored_pit, local_calibration):
        with pytest.raises(CapabilityError) as caught:
            call(fit)
        assert caught.value.refusal.reason is RefusalReason.API_REDIRECTION


# --------------------------------------------------------------------------- continuous time

EPSILON = 0.01


def _constant_jumps(cumulative: Any, grid: Any, entry: Any, closed: bool) -> Any:
    out = np.full(np.shape(cumulative), EPSILON)
    if closed:
        out[grid[None, :] < entry[:, None]] = 0.0
    else:
        out[grid[None, :] <= entry[:, None]] = 0.0
    return out


@pytest.fixture(scope="module")
def constant_fit(ct_frame: pd.DataFrame) -> Any:
    # Every jump of every process is EPSILON inside the clock pass only, so each path's product
    # counts its at-risk grid times and the tie rules can be checked against the data.
    original = continuous_module._Fit._clock_rows

    def clock_rows(self: Any, fits: Any) -> Any:
        kept = stream.jumps
        stream.jumps = _constant_jumps
        try:
            return original(self, fits)
        finally:
            stream.jumps = kept

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(continuous_module._Fit, "_clock_rows", clock_rows)
        return _continuous(ct_frame)


def test_the_continuous_tie_rules_count_each_grid_time_once(constant_fit: Any) -> None:
    data, rows = constant_fit.data, constant_fit.record.clocks
    last = 20.0
    kept = nuisance.kept_visits(data, last)
    grid = np.unique(
        np.concatenate(
            [
                data.time[data.time <= last],
                data.visit_time[kept & (data.visit_index > 0)],
                [10.0, 20.0],
            ]
        )
    )
    end = np.minimum(data.time, last)
    death = (data.event > 0) & (data.time <= last)
    censored = (data.event == 0) & (data.time <= last)
    causes = np.unique(data.event[data.event > 0]).size
    # Survival: every grid time in (0, end]; a censoring at u keeps u.
    count = (grid[None, :] <= end[:, None]).sum(1)
    expected = (1 - causes * EPSILON) ** (count - death)
    np.testing.assert_allclose(rows.survival.before, expected, rtol=1e-9)
    np.testing.assert_array_equal(rows.survival.fired, death)
    # Censoring: (0, end], less a death's own time; a visit time counts once, in the
    # segment the visit opens.
    count = (grid[None, :] <= end[:, None]).sum(1) - death
    expected = (1 - EPSILON) ** (count - censored)
    np.testing.assert_allclose(rows.censoring.before, expected, rtol=1e-9)
    np.testing.assert_array_equal(rows.censoring.fired, censored)
    # Witnesses: some unit has a visit before its end and both exits occur.
    assert (data.visit_index > 0).any() and death.any() and censored.any()
    # Visit gaps: (entry, min(stop, last)], less a death at the stop.
    seg = nuisance.segments(data, rows.cap, last)
    gaps = np.flatnonzero(seg.k < rows.cap)
    stop = np.minimum(seg.stop[gaps], last)
    inside = (grid[None, :] > seg.entry[gaps, None]) & (grid[None, :] <= stop[:, None])
    count = inside.sum(1) - ((seg.exit[gaps] > 0) & (seg.stop[gaps] <= last))
    fired = (seg.exit[gaps] == -1) & (seg.stop[gaps] <= last)
    np.testing.assert_allclose(rows.visit.before, (1 - EPSILON) ** (count - fired), rtol=1e-9)
    np.testing.assert_array_equal(rows.visit.fired, fired)
    assert fired.any() and (~fired).any()


def test_the_clock_pass_reads_the_observed_design(ct_frame: pd.DataFrame) -> None:
    # A unit that follows no regime is read at its own treatment, not at a regime's slot.
    seen: list[tuple[Any, Any]] = []
    original = continuous_module._Fit._clock_rows

    def clock_rows(self: Any, fits: Any) -> Any:
        design = nuisance.design

        def spy(data: Any, coded: Any, visits: Any, slot: Any = None) -> Any:
            out = design(data, coded, visits, slot)
            seen.append((slot, out[:, 0] - np.asarray(coded)[visits]))
            return out

        nuisance.design = spy
        try:
            return original(self, fits)
        finally:
            nuisance.design = design

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(continuous_module._Fit, "_clock_rows", clock_rows)
        fit = _continuous(ct_frame)
    assert seen and all(slot is None and not np.any(gap) for slot, gap in seen)
    coded, unit = fit.record.clocks.coded, fit.data.unit
    first = np.zeros(fit.data.n, dtype=int)
    head = fit.data.visit_index == 0
    first[unit[head]] = coded[head]
    switched = np.zeros(fit.data.n, dtype=bool)
    np.logical_or.at(switched, unit, coded != first[unit])
    # Witness: some unit switches treatment, so it follows neither static regime.
    assert switched.any()


def test_a_continuous_fit_reads_three_clocks_with_the_window_note(ct_frame: pd.DataFrame) -> None:
    # 600 units: at 300 too few units are censored by the last target time to read the bins.
    fit = _continuous(simulate_ct(600, 1))
    clocks = continuous_longitudinal_clocks(fit)
    assert set(clocks) == {"survival", "censoring", "visit"}
    pit, local = censored_pit(fit), local_calibration(fit)
    for name in clocks:
        assert pit[name].p_value is not None and local[name].p_value is not None
        assert WINDOW_TEXT in clocks[name].notes
    # The visit clock sums its gaps by unit.
    assert local["visit"].n == fit.data.n
    in_sample = _continuous(ct_frame, cross_fit=False)
    for reading in censored_pit(in_sample).values():
        assert reading.p_value is None and reading.reason.startswith(IN_SAMPLE_TEXT)
