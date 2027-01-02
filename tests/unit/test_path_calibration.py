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
    FIRST_DRAW_TEXT,
    NO_CENSORED_TEXT,
    NO_HAZARD_TEXT,
    WINDOW_TEXT,
    continuous_longitudinal_clocks,
    longitudinal_clocks,
)
from cleverly.survival.diagnostics import (
    IN_SAMPLE_TEXT,
    LONGITUDINAL_IN_SAMPLE_TEXT,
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
        "regimens": {"always": 1, "never": 0},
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
    # The hazards at each unit's own (held) treatment, read here from the stored array, not
    # through the module: the M1 mutation reads a regime's level instead.
    initial = hazard_fit.initial_hazards
    assert initial.observed is None
    stored = np.asarray(initial.hazards, dtype=float)
    arm = frame["A"].to_numpy().astype(int)
    hazards = np.clip(stored[np.arange(len(frame)), :, arm, :].sum(-1), 0, 1)
    never = np.clip(stored[:, :, 0, :].sum(-1), 0, 1)
    # Witness: the law's treatment effect on the hazard makes the two levels differ.
    assert not np.allclose(hazards[arm == 1], never[arm == 1])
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
    repeat = dataclasses.replace(result._repeats[0], **changes)
    return dataclasses.replace(result, _repeats=(repeat, *result._repeats[1:]))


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


def _replace_data(result: Any, **changes: Any) -> Any:
    return dataclasses.replace(result, data=dataclasses.replace(result.data, **changes))


def test_an_eliminated_competing_event_is_refused(hazard_fit: Any) -> None:
    eliminated = _replace_data(hazard_fit, eliminated=("2",))
    for call in (censored_pit, local_calibration):
        with pytest.raises(CapabilityError) as caught:
            call(eliminated)
        assert caught.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP


def test_a_declared_node_is_not_a_censoring_step(hazard_fit: Any) -> None:
    # A declared retention is not modelled: node 2 leaves the censoring clock, and a unit
    # censored there stops before it without firing. Mutation control: reading the node's
    # declared retention as a fitted one keeps it a step and fires the unit.
    mechanism = hazard_fit.mechanism
    declared = _replace_first(
        hazard_fit, mechanism=dataclasses.replace(mechanism, known_censoring_nodes=(2,))
    )
    base = longitudinal_clocks(hazard_fit)["censoring"]
    clock = longitudinal_clocks(declared)["censoring"]
    at_two = int(np.sum(base.history[:, 0] == 2))
    assert at_two > 0
    assert clock.residual.size == base.residual.size - at_two
    assert not np.any(clock.history[:, 0] == 2)
    data = hazard_fit.data
    censored_at_two = data.uncensored[:, 0] & ~data.event[:, 0] & ~data.uncensored[:, 1]
    assert censored_at_two.any()
    assert not clock.fired[censored_at_two].any() and base.fired[censored_at_two].all()


def test_no_censored_unit_withholds_the_censoring_clock(hazard_fit: Any) -> None:
    whole = _replace_data(hazard_fit, uncensored=np.ones_like(hazard_fit.data.uncensored))
    assert longitudinal_clocks(whole)["censoring"] == NO_CENSORED_TEXT


def test_several_draws_read_the_first_with_a_note(hazard_fit: Any) -> None:
    twice = dataclasses.replace(hazard_fit, _repeats=(hazard_fit._repeats[0],) * 2)
    for clock in longitudinal_clocks(twice).values():
        assert FIRST_DRAW_TEXT in clock.notes


def test_clusters_and_weights_enter_both_readings(hazard_fit: Any) -> None:
    n = hazard_fit.data.n
    pairs = _replace_data(hazard_fit, cluster=np.arange(n) // 2)
    clock = longitudinal_clocks(pairs)["survival"]
    np.testing.assert_array_equal(clock.group, np.arange(n) // 2)
    assert set(np.unique(clock.step_group)) <= set(np.arange(n) // 2)
    base = censored_pit(hazard_fit)["survival"]
    assert censored_pit(pairs)["survival"].statistic != base.statistic
    weights = np.where(np.arange(n) % 3 == 0, 2.0, 1.0)
    weighted = _replace_data(hazard_fit, weights=weights)
    clock = longitudinal_clocks(weighted)["survival"]
    np.testing.assert_array_equal(clock.weight, weights)
    assert censored_pit(weighted)["survival"].statistic != base.statistic
    local = local_calibration(hazard_fit)["survival"].statistic
    assert local_calibration(weighted)["survival"].statistic != local


def test_an_in_sample_fit_withholds_both_readings(frame: pd.DataFrame) -> None:
    fit = _ltmle(frame, n_folds=1)
    for reading in (*censored_pit(fit).values(), *local_calibration(fit).values()):
        assert reading.p_value is None and reading.reason == LONGITUDINAL_IN_SAMPLE_TEXT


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
    # EPSILON in the baseline segment's window and twice that in a later visit's, so the
    # products also show which window a jump at a visit time is read in.
    out = np.broadcast_to(EPSILON * (1.0 + (entry > 0))[:, None], np.shape(cumulative)).copy()
    if closed:
        out[grid[None, :] < entry[:, None]] = 0.0
    else:
        out[grid[None, :] <= entry[:, None]] = 0.0
    return out


@pytest.fixture(scope="module")
def constant_fit(ct_frame: pd.DataFrame) -> Any:
    # Every jump of every process is set inside the clock pass only, so each path's product
    # counts its at-risk grid times in each window and the tie rules can be checked against
    # the data.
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
    seg = nuisance.segments(data, rows.cap, last)
    assert rows.cap >= 1
    first_visit = np.full(data.n, np.inf)
    first_visit[seg.unit[seg.k == 1]] = seg.entry[seg.k == 1]
    at_exit = grid[None, :] == data.time[:, None]

    def before(risk: Any, firing: Any, jump: Any) -> Any:
        return np.exp(np.where(risk & ~firing, np.log1p(-jump), 0.0).sum(1))

    # Survival: every grid time in (0, end], a visit time in the window before the visit; a
    # censoring at u keeps u.
    risk = grid[None, :] <= end[:, None]
    jump = np.where(grid[None, :] <= first_visit[:, None], 1.0, 2.0) * causes * EPSILON
    np.testing.assert_allclose(
        rows.survival.before, before(risk, at_exit & death[:, None], jump), rtol=1e-9
    )
    np.testing.assert_array_equal(rows.survival.fired, death)
    # Censoring: (0, end] less a death's own time; a visit time counts once, in the window of
    # the visit it opens.
    risk = (grid[None, :] <= end[:, None]) & ~(at_exit & death[:, None])
    jump = np.where(grid[None, :] < first_visit[:, None], 1.0, 2.0) * EPSILON
    np.testing.assert_allclose(
        rows.censoring.before, before(risk, at_exit & censored[:, None], jump), rtol=1e-9
    )
    np.testing.assert_array_equal(rows.censoring.fired, censored)
    # Witnesses: some unit has a visit time on the grid before its end, and both exits occur.
    assert np.any((grid[None, :] == first_visit[:, None]) & risk) and death.any()
    assert censored.any()
    # Visit gaps: (entry, min(stop, last)], less a death at the stop.
    gaps = np.flatnonzero(seg.k < rows.cap)
    stop = np.minimum(seg.stop[gaps], last)
    inside = (grid[None, :] > seg.entry[gaps, None]) & (grid[None, :] <= stop[:, None])
    count = inside.sum(1) - ((seg.exit[gaps] > 0) & (seg.stop[gaps] <= last))
    fired = (seg.exit[gaps] == -1) & (seg.stop[gaps] <= last)
    factor = 1.0 - EPSILON * (1.0 + (seg.entry[gaps] > 0))
    np.testing.assert_allclose(rows.visit.before, factor ** (count - fired), rtol=1e-9)
    np.testing.assert_array_equal(rows.visit.fired, fired)
    assert fired.any() and (~fired).any()


def test_the_clock_pass_reads_the_observed_design(ct_frame: pd.DataFrame) -> None:
    # A unit that follows no regime is read at its own treatment, not at a regime's slot.
    seen: list[tuple[Any, Any]] = []
    folds: list[tuple[Any, Any]] = []
    original = continuous_module._Fit._clock_rows

    def clock_rows(self: Any, fits: Any) -> Any:
        design = nuisance.design
        grid_hazards = stream.GridHazards

        def record(models: Any, index: Any, X: Any, grid: Any) -> Any:
            if models is fits.censoring:
                folds.append((np.asarray(fits.labels)[index], self.folds[fits.segments.unit]))
            return grid_hazards(models, index, X, grid)

        def spy(data: Any, coded: Any, visits: Any, slot: Any = None) -> Any:
            out = design(data, coded, visits, slot)
            seen.append((slot, out[:, 0] - np.asarray(coded)[visits]))
            return out

        nuisance.design, stream.GridHazards = spy, record
        try:
            return original(self, fits)
        finally:
            nuisance.design, stream.GridHazards = design, grid_hazards

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(continuous_module._Fit, "_clock_rows", clock_rows)
        fit = _continuous(ct_frame)
    assert seen and all(slot is None and not np.any(gap) for slot, gap in seen)
    # Each segment is read by the model of its own unit's held-out fold.
    assert len(folds) == 1
    model_fold, unit_fold = folds[0]
    np.testing.assert_array_equal(model_fold, unit_fold)
    assert np.unique(unit_fold).size > 1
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


# --------------------------------------------------------------------------- unit sums


def test_the_wald_test_sums_the_rows_of_a_unit() -> None:
    rng = np.random.default_rng(5)
    contributions = rng.dirichlet(np.ones(4), size=300)
    widths = np.full(4, 0.25)
    single = _pit.null_wald(contributions, widths)
    # Each unit twice: summed by unit, the statistic is the single-row one; as rows, it doubles.
    doubled = np.repeat(contributions, 2, axis=0)
    units = np.repeat(np.arange(300), 2)
    assert _pit.null_wald(doubled, widths, units)[0] == pytest.approx(single[0], rel=1e-9)
    assert _pit.null_wald(doubled, widths)[0] == pytest.approx(2 * single[0], rel=1e-9)
    # A constant weight changes nothing; one unit's weight does.
    assert _pit.null_wald(contributions, widths, weights=np.full(300, 3.0))[0] == pytest.approx(
        single[0], rel=1e-9
    )
    uneven = np.ones(300)
    uneven[0] = 5.0
    assert _pit.null_wald(contributions, widths, weights=uneven)[0] != pytest.approx(single[0])


def test_the_per_step_test_weights_units_and_its_same_half_control_rejects() -> None:
    from cleverly.survival.diagnostics import default_regressor

    rng = np.random.default_rng(103)
    unit = np.repeat(np.arange(600), 3)
    X = np.column_stack([np.tile([1.0, 2.0, 3.0], 600), rng.normal(size=1800)])
    residual = rng.binomial(1, 0.2, size=1800) - 0.2
    shipped = _pit.step_test(residual, X, unit, default_regressor(), 3, "survival")
    assert shipped.p_value is not None and shipped.p_value > 0.01
    scaled = _pit.step_test(
        residual, X, unit, default_regressor(), 3, "survival", weights=np.full(1800, 2.0)
    )
    assert scaled.statistic == pytest.approx(shipped.statistic, rel=1e-9)
    uneven = np.where(unit % 4 == 0, 3.0, 1.0)
    weighted = _pit.step_test(residual, X, unit, default_regressor(), 3, "survival", weights=uneven)
    assert weighted.statistic != pytest.approx(shipped.statistic)
    # Mutation control: fitting and testing on the same half finds the noise it learned.
    same = _pit.step_test(
        residual, X, unit, default_regressor(), 3, "survival", _mutation="same_half"
    )
    assert same.p_value is not None and same.p_value < 0.01


# --------------------------------------------------------------------------- plots


def test_the_plot_draws_each_familys_readings(hazard_fit: Any, ct_frame: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    from cleverly import plotting

    fit = _continuous(simulate_ct(600, 1))
    for source, panels in (
        (censored_pit(hazard_fit), 2),
        (local_calibration(hazard_fit), 2),
        (censored_pit(fit), 3),
        (local_calibration(fit), 3),
    ):
        fig = plotting.calibration(source)
        titled = [ax for ax in fig.axes if ax.get_title(loc="left")]
        assert len(titled) == panels
        plt.close(fig)
    fig = plotting.calibration(local_calibration(hazard_fit))
    assert any(p.get_gid() == "cleverly-local-step" for ax in fig.axes for p in ax.patches)
    plt.close(fig)


def test_a_treatment_at_several_nodes_reads_the_stored_observed_hazards(
    frame: pd.DataFrame,
) -> None:
    # A treatment column per node stores the hazards at each unit's own path in
    # ``initial_hazards.observed``; the survival clock reads that array.
    # A unit's later treatments are missing once it has left, as its later L are.
    held = {"A1": frame["A"]}
    held.update({f"A{k}": frame["A"].where(frame[f"L{k}"].notna()) for k in range(2, K + 1)})
    nodes = frame.assign(**held).drop(columns="A")
    columns = {**COLUMNS, "treatment": [f"A{k}" for k in range(1, K + 1)]}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = LTMLE(
            {"never": 0, "always": 1},
            survival_model="hazard",
            targeting="one_step",
            outcome_learner=LogisticRegression(max_iter=500),
            treatment_learner=LogisticRegression(max_iter=500),
            censoring_learner=LogisticRegression(max_iter=500),
            pseudo_learner=LinearRegression(),
            n_folds=3,
            random_state=0,
        ).fit(nodes, **columns)
    initial = fit.initial_hazards
    assert initial.observed is not None
    clock = longitudinal_clocks(fit)["survival"]
    hazards = np.clip(np.asarray(initial.observed).sum(axis=2), 0, 1)
    at_risk_first = np.asarray(fit.data.uncensored[:, 0], dtype=bool)
    np.testing.assert_allclose(
        clock.residual[: int(at_risk_first.sum())],
        fit.data.event[at_risk_first, 0] - hazards[at_risk_first, 0],
    )
    halved = dataclasses.replace(initial, observed=np.asarray(initial.observed) * 0.5)
    moved = censored_pit(_replace_first(fit, initial_hazards=halved))["survival"]
    assert moved.masses != censored_pit(fit)["survival"].masses
