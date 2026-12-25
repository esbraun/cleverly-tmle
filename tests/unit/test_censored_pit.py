"""The censored PIT of a continuous-time survival fit's curves and its time-t risk table (X131).

The exact-law witnesses enumerate a finite law with steps, ties, an administrative cut and mass
past it, so every bin mean is exact; each mutation control runs the shipped code path with one
deliberate error and must move a bin mean. The record witnesses recompute the stored arrays from
the fitted hazards and check that a cross-fitted fit's arrays are out of fold. The statistical
behaviour (size and power) is the registered study's.
"""

from __future__ import annotations

import dataclasses
import itertools
import warnings
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import stats

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.text import Text

from cleverly import plotting
from cleverly._refusal import RefusalReason
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError
from cleverly.plotting import _core
from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard, _pit
from cleverly.survival import diagnostics as survival_diagnostics
from cleverly.survival.diagnostics import (
    IN_SAMPLE_TEXT,
    NO_DATA_TEXT,
    OTHER_BINS_TEXT,
    PIT_CAVEATS,
    censored_pit,
)
from cleverly.validation import _interpretation as interpretation
from cleverly.validation._interpretation import (
    CalibrationCell,
    CalibrationScope,
    FitConfiguration,
    StudyCells,
    VerdictEvidence,
    censored_pit_configuration,
    check_scope_containment,
    plain_scope,
)

B = 10

# --------------------------------------------------------------------------- the finite law

#: Event times and the administrative cut: atoms of T and C at the cut and mass past it.
SUPPORT = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
CUT = 4.0
#: P(T = t, cause = j | x) for x in {0, 1}, in multiples of 0.05, and P(C = c | x).
EVENT = {
    0: np.array([[0.10, 0.05], [0.25, 0.05], [0.05, 0.10], [0.10, 0.10], [0.10, 0.10]]),
    1: np.array([[0.05, 0.15], [0.10, 0.05], [0.20, 0.05], [0.05, 0.15], [0.10, 0.10]]),
}
CENSOR = {0: np.array([0.15, 0.10, 0.20, 0.25, 0.30]), 1: np.array([0.10, 0.25, 0.10, 0.15, 0.40])}


def _curves(x: int) -> dict[str, Any]:
    allcause = EVENT[x].sum(axis=1)
    survival = 1.0 - np.cumsum(allcause)
    retention = 1.0 - np.cumsum(CENSOR[x])
    return {
        "S": survival,
        "S-": survival + allcause,
        "G": retention,
        "G-": retention + CENSOR[x],
        "F": np.cumsum(EVENT[x], axis=0),
    }


def _law(tie_censored: bool = False) -> dict[str, np.ndarray]:
    """Every outcome of the law, each repeated by its probability over 1/1600 (exact).

    Strata are equally likely and every probability is a multiple of 0.05, so each outcome's
    probability is a whole number of 1/1600ths and the row means are the law's expectations.
    ``tie_censored`` reads an event tied with a censoring as censored (mutation (b)).
    """
    columns: dict[str, list[float]] = {
        key: [] for key in ("x", "time", "status", "S-", "S", "G-", "G")
    }
    for x in (0, 1):
        curve = _curves(x)
        for (ti, t), (ci, c), j in itertools.product(
            enumerate(SUPPORT), enumerate(SUPPORT), (1, 2)
        ):
            count = round(EVENT[x][ti, j - 1] * CENSOR[x][ci] / 0.0025)
            observed = min(t, c)
            event = t < c if tie_censored else t <= c
            k = int(np.searchsorted(SUPPORT, min(observed, CUT)))
            row = {
                "x": x,
                "time": observed,
                "status": j if event else 0,
                "S-": curve["S-"][k],
                "S": curve["S"][k],
                "G-": curve["G-"][k],
                "G": curve["G"][k],
            }
            for key, value in row.items():
                columns[key].extend([value] * count)
    return {key: np.asarray(value) for key, value in columns.items()}


def _masses(
    law: dict[str, np.ndarray], curve: str, mutation: Any = None, last: float | None = None
) -> np.ndarray:
    before, through = (law["S-"], law["S"]) if curve == "survival" else (law["G-"], law["G"])
    reading = _pit.pit_reading(
        before, through, law["time"], law["status"], CUT, curve, B, last=last, _mutation=mutation
    )
    return reading.masses


def test_the_finite_law_has_every_feature_a_mutation_needs() -> None:
    law = _law()
    assert law["time"].size == 800
    straddles = False
    for x in (0, 1):
        curve = _curves(x)
        # A jump of S that crosses a bin edge (mutation (a)).
        straddles |= bool(
            np.any(np.floor(curve["S"] * B) != np.floor(np.minimum(curve["S-"], 1 - 1e-12) * B))
        )
    assert straddles
    tie = (law["time"] <= CUT) & (law["status"] > 0)
    assert np.any(_law(tie_censored=True)["status"][tie] == 0)  # P(T = C) > 0 at event times
    assert np.any(law["time"] > CUT)  # mass of T and C past the cut
    assert np.any((law["time"] == CUT) & (law["status"] > 0))  # an atom of T at the cut
    assert np.any((law["time"] == CUT) & (law["status"] == 0))  # and of C


@pytest.mark.parametrize("curve", ["survival", "censoring"])
def test_every_bin_mean_is_its_width_on_the_finite_law(curve: str) -> None:
    np.testing.assert_allclose(_masses(_law(), curve), 1.0 / B, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize(
    ("label", "curve", "mutation", "tie_censored"),
    [
        ("(a) the point form of an event", "survival", "point_event", False),
        ("(b) a tie counted as censored", "survival", None, True),
        ("(b) a tie counted as censored", "censoring", None, True),
        ("(c) the censored spreading dropped", "survival", "no_spreading", False),
        ("(c) the censored spreading dropped", "censoring", "no_spreading", False),
        ("(d) an event read at G(T)", "censoring", "censoring_through", False),
        ("(e) a row past the cut read as an event", "survival", "past_as_event", False),
        ("(f) a past-cut row read at G(u_M-)", "censoring", "past_before", False),
        ("(g) a past-cut row read at S(u_M-)", "survival", "past_before", False),
    ],
)
def test_each_mutation_moves_a_bin_mean(
    label: str, curve: str, mutation: Any, tie_censored: bool
) -> None:
    masses = _masses(_law(tie_censored), curve, mutation)
    assert np.abs(masses - 1.0 / B).max() > 1e-3, label


@pytest.mark.parametrize("curve", ["survival", "censoring"])
def test_the_reading_coarsened_at_the_last_time_is_exact_on_the_finite_law(curve: str) -> None:
    """Fix-21: the censoring fit stops short of the last time, so the censoring run reads every
    row at or past it at G(last-), a censoring at it included; the survival run is unchanged.

    The law's atom of C at the cut is the nonzero witness: reading those rows through the cut,
    G(last), as the fit no longer models, moves a bin mean.
    """
    np.testing.assert_allclose(_masses(_law(), curve, last=CUT), 1.0 / B, rtol=0.0, atol=1e-12)
    if curve == "censoring":
        moved = _masses(_law(), curve, "past_before", last=CUT)
        assert np.abs(moved - 1.0 / B).max() > 1e-3


def test_a_curve_flat_at_the_last_time_needs_the_coarsened_reading() -> None:
    """Fix-21: the window's censoring fit has no jump at the last time, G(last) = G(last-).

    On that curve the old reading, which counts a censoring at the cut as an occurrence on a
    zero-width interval, moves a bin mean; the coarsened reading stays exact.
    """
    law = _law()
    flat = np.where(law["time"] >= CUT, law["G-"], law["G"])

    def masses(last: float | None) -> np.ndarray:
        reading = _pit.pit_reading(
            law["G-"], flat, law["time"], law["status"], CUT, "censoring", B, last=last
        )
        return reading.masses

    np.testing.assert_allclose(masses(CUT), 1.0 / B, rtol=0.0, atol=1e-12)
    assert np.abs(masses(None) - 1.0 / B).max() > 1e-3


def test_a_censoring_at_the_last_time_is_no_observed_occurrence() -> None:
    law = _law()
    at_cut = (law["time"] == CUT) & (law["status"] == 0)
    old = _pit.pit_reading(law["G-"], law["G"], law["time"], law["status"], CUT, "censoring", B)
    new = _pit.pit_reading(
        law["G-"], law["G"], law["time"], law["status"], CUT, "censoring", B, last=CUT
    )
    assert old.observed - new.observed == int(at_cut.sum()) > 0
    survival = [
        _pit.pit_reading(
            law["S-"], law["S"], law["time"], law["status"], CUT, "survival", B, last=v
        )
        for v in (None, CUT)
    ]
    assert survival[0].observed == survival[1].observed


def test_an_unknown_mutation_is_refused() -> None:
    law = _law()
    with pytest.raises(ValueError, match="unknown mutation"):
        _masses(law, "survival", "something")


# --------------------------------------------------------------------------- intervals, Wald


def test_interval_bins_spread_each_interval_and_place_a_point_mass() -> None:
    lo = np.array([0.05, 0.0, 0.3, 1.0, 0.0])
    hi = np.array([0.25, 0.0, 0.3, 1.0, 1.0])
    c = _pit.interval_bins(lo, hi, B)
    np.testing.assert_allclose(c.sum(axis=1), 1.0)
    np.testing.assert_allclose(c[0, :3], [0.25, 0.5, 0.25])
    assert c[1, 0] == 1.0  # a censored row with S(T) = 0: the limit, a point mass at 0
    assert c[2, 3] == 1.0  # a point on an edge belongs to the bin above it
    assert c[3, B - 1] == 1.0  # the top bin is closed at 1
    np.testing.assert_allclose(c[4], 1.0 / B)


@pytest.mark.parametrize("curve", ["survival", "censoring"])
def test_an_occurrence_is_counted_at_its_interval_s_lower_end(curve: str) -> None:
    """Plan 2.3: the merge counts each occurrence in the bin of the curve's value after it.

    Every occurrence's jump runs from 0.45 to 0.15 (survival) or 0.85 to 0.55 (censoring),
    across three bin edges, so counting at the upper end would put it three bins higher.
    """
    n = 24
    occurred = np.arange(n) < 12
    # The run's occurrences: events in the survival run, censored rows in the censoring run.
    status = np.where(occurred, 1, 0) if curve == "survival" else np.where(occurred, 0, 1)
    if curve == "survival":
        before = np.where(occurred, 0.45, 0.9)
        through = np.where(occurred, 0.15, 0.6)
    else:
        before = np.where(occurred, 0.85, 0.95)
        through = np.where(occurred, 0.55, 0.7)
    time = np.ones(n)
    reading = _pit.pit_reading(before, through, time, status, 2.0, curve, B, m=4)
    lower = 1 if curve == "survival" else 5
    expected = np.zeros(B, dtype=int)
    expected[lower] = 12
    np.testing.assert_array_equal(reading.events_per_bin, expected)
    assert reading.observed == 12
    # The finite law: every observed occurrence sits in the bin of its lower end.
    law = _law()
    S, S_before = law["S"], law["S-"]
    events = (law["status"] > 0) & (law["time"] <= CUT)
    upper = np.floor(np.minimum(S_before[events], 1 - 1e-12) * B).astype(int)
    lower_bins = np.floor(S[events] * B).astype(int)
    assert np.any(upper != lower_bins)
    law_reading = _pit.pit_reading(S_before, S, law["time"], law["status"], CUT, "survival", B)
    np.testing.assert_array_equal(law_reading.events_per_bin, np.bincount(lower_bins, minlength=B))


def test_the_merge_closes_a_group_at_m_and_joins_a_short_top_group_below() -> None:
    def bins_of(counts: list[int]) -> np.ndarray:
        return np.repeat(np.arange(len(counts)), counts)

    assert _pit.merge_groups(bins_of([0, 0, 4, 6, 3, 12, 10, 2, 1, 0]), B, 10) == (
        (0, 4),
        (4, 6),
        (6, 10),
    )
    assert _pit.merge_groups(bins_of([10, 10, 10, 0, 0, 0, 0, 0, 0, 10]), B, 10) == (
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 10),
    )
    assert _pit.merge_groups(bins_of([0, 3, 0, 0, 0, 0, 0, 0, 0, 5]), B, 10) == ((0, 10),)
    assert _pit.merge_groups(bins_of([20, 0, 0, 0, 0, 0, 0, 0, 0, 0]), B, 10) == ((0, 10),)


def test_the_wald_statistic_matches_a_hand_computation() -> None:
    c = np.array(
        [
            [0.5, 0.2, 0.3],
            [0.1, 0.6, 0.3],
            [0.2, 0.1, 0.7],
            [0.4, 0.4, 0.2],
            [0.3, 0.2, 0.5],
        ]
    )
    widths = np.array([0.3, 0.3, 0.4])
    statistic, df, p = _pit.null_wald(c, widths)
    z = c[:, :2] - widths[:2]
    n = len(c)
    d = z.mean(axis=0)
    s11, s12, s22 = (z[:, 0] ** 2).mean(), (z[:, 0] * z[:, 1]).mean(), (z[:, 1] ** 2).mean()
    det = s11 * s22 - s12**2
    hand = n * (s22 * d[0] ** 2 - 2 * s12 * d[0] * d[1] + s11 * d[1] ** 2) / det
    assert df == 2
    assert statistic == pytest.approx(hand, rel=1e-12)
    assert p == pytest.approx(stats.chi2.sf(hand, 2), rel=1e-12)


def test_two_identical_low_columns_lose_one_degree_of_freedom() -> None:
    rng = np.random.default_rng(1)
    low = rng.uniform(0.0, 0.2, size=50)
    rest = rng.dirichlet([1.0, 1.0], size=50) * (1.0 - 2.0 * low)[:, None]
    c = np.column_stack([low, low, rest])
    _, df, _ = _pit.null_wald(c, np.array([0.1, 0.1, 0.4, 0.4]))
    assert df == c.shape[1] - 2


def test_too_few_events_withhold_the_test() -> None:
    law = _law()
    keep = (law["status"] == 0) | (np.arange(law["time"].size) % 100 == 0)
    reading = _pit.pit_reading(
        law["S-"][keep], law["S"][keep], law["time"][keep], law["status"][keep], CUT, "survival"
    )
    assert reading.observed < _pit.MERGE_EVENTS
    assert reading.p_value is None and reading.reason == _pit.TOO_FEW_TEXT


# --------------------------------------------------------------------------- the time-t table


def _risk_law() -> dict[str, np.ndarray]:
    law = _law()
    k = int(np.searchsorted(SUPPORT, 3.0))
    law["F1"] = np.array([_curves(int(x))["F"][k, 0] for x in law["x"]])
    return law


def test_the_ipcw_bin_mean_equals_the_mean_true_risk_with_the_true_censoring_curve() -> None:
    law = _risk_law()
    table = _pit.risk_table(law["F1"], law["time"], law["status"], law["G-"], 3.0, 1, 0.0)
    assert table.rows.tolist() == [400, 400]
    np.testing.assert_allclose(table.observed, table.predicted, rtol=0.0, atol=1e-12)
    # Mutations: G(T) for G(T-) with ties present, and any-cause events for cause 1.
    through = _pit.risk_table(law["F1"], law["time"], law["status"], law["G"], 3.0, 1, 0.0)
    assert np.abs(through.observed - through.predicted).max() > 1e-3
    any_cause = np.where(law["status"] > 0, 1, 0)
    dropped = _pit.risk_table(law["F1"], law["time"], any_cause, law["G-"], 3.0, 1, 0.0)
    assert np.abs(dropped.observed - dropped.predicted).max() > 1e-3


def test_tied_deciles_collapse_into_one_bin_per_distinct_risk() -> None:
    predicted = np.repeat([0.1, 0.2, 0.3], [30, 40, 30])
    time = np.ones(100)
    table = _pit.risk_table(predicted, time, np.zeros(100, dtype=int), np.ones(100), 2.0, 1, 0.1)
    assert table.rows.tolist() == [30, 40, 30]
    assert table.predicted.tolist() == pytest.approx([0.1, 0.2, 0.3])


def test_the_largest_weight_and_the_share_below_the_floor() -> None:
    predicted = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
    time = np.array([1.0, 2.0, 5.0, 1.0, 1.5, 2.5])
    status = np.array([1, 1, 1, 2, 1, 0])
    retention = np.array([0.8, 0.04, 0.5, 0.2, 0.25, 0.1])
    table = _pit.risk_table(predicted, time, status, retention, 3.0, 1, 0.05)
    # Bin one: events at 1 and 2 (the one at 5 is after the target time); bin two: one event
    # of cause 1 at 1.5 (the cause-2 event and the censoring do not count).
    assert table.events.tolist() == [2, 1]
    assert table.largest_weight.tolist() == pytest.approx([25.0, 4.0])
    assert table.below_floor.tolist() == pytest.approx([0.5, 0.0])
    assert table.observed.tolist() == pytest.approx([(1.25 + 25.0) / 3, 4.0 / 3])


def test_an_event_row_at_zero_retention_makes_its_bin_undefined_without_a_warning() -> None:
    """A clipped censoring curve can reach 0; that row's weight 1 / G(T-) is infinite."""
    predicted = np.array([0.1, 0.1, 0.1, 0.9, 0.9, 0.9])
    time = np.array([1.0, 2.0, 2.5, 1.0, 1.5, 2.5])
    status = np.array([1, 1, 0, 1, 1, 0])
    retention = np.array([0.5, 0.0, 0.3, 0.2, 0.25, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = _pit.risk_table(predicted, time, status, retention, 3.0, 1, 0.05)
    # Bin one holds the event at G(T-) = 0; bin two's zero belongs to a censored row, unread.
    assert np.isnan(table.observed[0]) and table.observed[1] == pytest.approx((5.0 + 4.0) / 3)
    assert table.largest_weight[0] == np.inf and table.largest_weight[1] == pytest.approx(5.0)
    assert table.below_floor.tolist() == pytest.approx([0.5, 0.0])
    assert table.events.tolist() == [2, 2]


def test_the_risk_plot_skips_an_undefined_bin_and_says_why(crossfit: Any) -> None:
    report = crossfit.diagnostics.nuisance_models()
    first = report.risk_calibration[0]
    undefined = dataclasses.replace(first, observed=(np.nan, *first.observed[1:]))
    report = dataclasses.replace(report, risk_calibration=(undefined, *report.risk_calibration[1:]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = plotting.calibration(report, horizon=0, cause=first.cause)
    try:
        assert np.isfinite(fig.axes[0].get_ylim()).all()
        assert any("its observed risk undefined" in line for line in _core.notes(fig))
    finally:
        plt.close(fig)


# --------------------------------------------------------------------------- fits


def _frame(n: int = 600, seed: int = 3) -> pd.DataFrame:
    """Times rounded to a lattice of 0.25, so held-out rows share times with training rows."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, 1 / (1 + np.exp(-0.5 * w)))
    t = rng.exponential(1 / np.exp(-0.8 + 0.5 * w - 0.4 * a))
    c = rng.exponential(1 / np.exp(-1.2 + 0.3 * w))
    time = np.ceil(np.minimum(t, c) / 0.25) * 0.25
    event = (t <= c).astype(int)
    return pd.DataFrame({"time": time, "event": event, "A": a, "W": w})


def _fit(frame: pd.DataFrame, cross_fit: bool) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousSurvivalTMLE(
            [1.0, 2.0],
            cross_fit=cross_fit,
            n_folds=5,
            hazard_library=[CoxHazard("main")],
            censoring_library=[CoxHazard("main")],
            random_state=0,
        ).fit(frame, time="time", event="event", treatment="A", baseline=["W"])


@pytest.fixture(scope="module")
def crossfit() -> Any:
    return _fit(_frame(), cross_fit=True)


@pytest.fixture(scope="module")
def insample() -> Any:
    return _fit(_frame(), cross_fit=False)


def _refit(result: Any, time: np.ndarray, event: np.ndarray) -> Any:
    data = dataclasses.replace(result.data, time=time, event=event)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return result.estimator.refit(
            data,
            random_state=result.estimator.random_state,
            _frozen_plan=result.estimator._fold_plan,
        )


def _recomputed(result: Any) -> dict[str, np.ndarray]:
    """Each stored array, recomputed row by row from the replayed hazards."""
    estimator, data, record = result.estimator, result.data, result.record
    initial = estimator._initial(data, int(estimator.random_state), plan=estimator._fold_plan)
    grid = initial.grid
    jumps = initial.hazards.jumps(0, result.n)  # (2, J, n, M), after the jump bound
    censoring = np.clip(initial.hazards.censoring_jumps(0, result.n), 0.0, 1.0)
    time = np.asarray(data.time, dtype=float)
    arm = np.asarray(record.arm)
    out = {key: np.empty(result.n) for key in ("S-", "S", "G-", "G")}
    risk = np.empty((jumps.shape[1], result.n, len(result.horizons)))
    for i in range(result.n):
        total = jumps[arm[i], :, i].sum(axis=0)
        tau = min(time[i], grid[-1])
        before, through = grid < tau, tau >= grid
        out["S-"][i] = np.prod(1.0 - total[before])
        out["S"][i] = np.prod(1.0 - total[through])
        out["G-"][i] = np.prod(1.0 - censoring[arm[i], i][before])
        out["G"][i] = np.prod(1.0 - censoring[arm[i], i][through])
        survival_before = np.concatenate([[1.0], np.cumprod(1.0 - total)[:-1]])
        for k, horizon in enumerate(result.horizons):
            upto = horizon >= grid
            risk[:, i, k] = (survival_before[upto] * jumps[arm[i], :, i][:, upto]).sum(axis=1)
    out["F"] = risk
    return out


@pytest.mark.parametrize("which", ["crossfit", "insample"])
def test_the_record_arrays_equal_a_recomputation_from_the_hazards(
    which: str, request: pytest.FixtureRequest
) -> None:
    result = request.getfixturevalue(which)
    record, data = result.record, result.data
    direct = _recomputed(result)
    tol = {"rtol": 1e-10, "atol": 1e-14}
    np.testing.assert_allclose(record.survival_before_time, direct["S-"], **tol)
    np.testing.assert_allclose(record.survival_through_time, direct["S"], **tol)
    np.testing.assert_allclose(record.retention_at_time, direct["G-"], **tol)
    np.testing.assert_allclose(record.retention_through_time, direct["G"], **tol)
    np.testing.assert_allclose(record.risk_at_targets, direct["F"], **tol)
    time = np.asarray(data.time, dtype=float)
    event = np.asarray(data.event)
    assert record.grid_end == float(time[time <= 2.0].max())
    inside = time <= record.grid_end
    # On the lattice a row's own time carries jumps, so an index swap between the "before"
    # and "through" arrays fails here.
    jumped = record.survival_before_time > record.survival_through_time
    assert jumped[inside & (event > 0)].mean() > 0.9
    dropped = record.retention_at_time > record.retention_through_time
    assert dropped[inside & (event == 0)].mean() > 0.9
    # A row past the cut holds the values at u_M.
    past = ~inside
    assert past.sum() > 20
    end = np.flatnonzero(time == record.grid_end)[0]
    same_arm = past & (record.arm == record.arm[end])
    assert np.all(record.survival_through_time[past] <= record.survival_before_time[past])
    assert np.any(record.survival_through_time[same_arm] < record.survival_before_time[same_arm])


def _witness_change(result: Any) -> tuple[int, np.ndarray, np.ndarray]:
    """Row i, and outcomes changed for i's fold-mates and i's own status.

    The other rows of i's fold swap their times among themselves (an order-changing change
    that keeps the grid) and flip their statuses; the row holding u_M is left unchanged.
    """
    record = result.record
    time = np.asarray(result.data.time, dtype=float).copy()
    event = np.asarray(result.data.event).copy()
    folds = np.asarray(result.estimator._fold_plan.outer)
    end = record.grid_end
    # Strictly inside the grid, so every array is a product over at least one fitted jump.
    candidates = np.flatnonzero(
        (time > np.min(time) + 0.5) & (time < end - 0.5) & (event > 0) & (folds == folds[0])
    )
    i = int(candidates[0])
    mates = np.flatnonzero((folds == folds[i]) & (np.arange(time.size) != i) & (time != end))
    rng = np.random.default_rng(7)
    time[mates] = time[rng.permutation(mates)]
    event[mates] = 1 - event[mates]
    event[i] = 0
    return i, time, event


_WITNESSED = (
    "survival_before_time",
    "survival_through_time",
    "retention_at_time",
    "retention_through_time",
)


def test_a_cross_fitted_rows_arrays_are_out_of_fold(crossfit: Any) -> None:
    i, time, event = _witness_change(crossfit)
    changed = _refit(crossfit, time, event)
    assert changed.record.grid_end == crossfit.record.grid_end
    for name in _WITNESSED:
        assert getattr(changed.record, name)[i] == getattr(crossfit.record, name)[i], name


def test_an_in_sample_rows_arrays_move_with_the_other_rows(insample: Any) -> None:
    """The control: the same change moves every array of an in-sample fit."""
    i, time, event = _witness_change(insample)
    changed = _refit(insample, time, event)
    assert changed.record.grid_end == insample.record.grid_end
    for name in _WITNESSED:
        moved = abs(getattr(changed.record, name)[i] - getattr(insample.record, name)[i])
        assert moved > 1e-4, name


# --------------------------------------------------------------------------- the report


def test_a_cross_fitted_fit_reports_both_readings(crossfit: Any) -> None:
    report = crossfit.diagnostics.nuisance_models()
    survival, censoring = report.calibration.values()
    assert (survival.curve, censoring.curve) == ("survival", "censoring")
    data = crossfit.data
    time, event = np.asarray(data.time), np.asarray(data.event)
    inside = time <= crossfit.record.grid_end
    assert survival.events == int((inside & (event > 0)).sum())
    # The censoring run observes the censorings before the last time, 2.0 (Fix-21).
    assert censoring.events == int((inside & (time < 2.0) & (event == 0)).sum())
    assert censoring.censored_share == pytest.approx(1 - censoring.events / crossfit.n)
    for reading in report.calibration.values():
        assert reading.bins == B and len(reading.masses) == B
        assert sum(reading.masses) == pytest.approx(1.0)
        assert reading.last == 2.0 and reading.grid_end == crossfit.record.grid_end
        assert reading.p_value is not None and reading.df is not None
        # Five folds at n = 600 lie outside the registered rows, which name what they cover.
        assert reading.passed is None
        assert str(reading.reason).startswith(interpretation.DESCRIPTIVE_SENTENCE)
        assert "cross-fitting 'folds=5'" in str(reading.reason) and "n = 600" in str(reading.reason)
        assert reading.caveats == PIT_CAVEATS
        frame = reading.to_frame()
        assert list(frame["mass"]) == pytest.approx(list(reading.masses))
    assert len(report.risk_calibration) == len(crossfit.horizons) * len(crossfit.causes)


def test_an_in_sample_fit_shows_its_histogram_and_withholds_the_test(insample: Any) -> None:
    for reading in insample.diagnostics.nuisance_models().calibration.values():
        assert len(reading.masses) == B and reading.in_sample
        assert reading.p_value is None and reading.statistic is None and reading.passed is None
        assert reading.reason == IN_SAMPLE_TEXT
        assert reading.caveats == PIT_CAVEATS
    for table in insample.diagnostics.nuisance_models().risk_calibration:
        assert table.in_sample and table.passed is None


def test_another_bin_count_prints_its_p_value_without_a_verdict(crossfit: Any) -> None:
    for reading in censored_pit(crossfit, bins=12).values():
        assert reading.bins == 12 and len(reading.masses) == 12
        assert reading.p_value is not None
        assert reading.passed is None and reading.reason == OTHER_BINS_TEXT


@pytest.mark.parametrize("bins", [1, 51, 2.5, True, "10"])
def test_a_bin_count_outside_two_to_fifty_is_refused(crossfit: Any, bins: Any) -> None:
    with pytest.raises(CapabilityError) as caught:
        censored_pit(crossfit, bins=bins)
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION


def test_a_result_built_by_hand_gives_withheld_readings(crossfit: Any) -> None:
    hand = dataclasses.replace(crossfit, data=None)
    for reading in censored_pit(hand).values():
        assert reading.masses == () and reading.p_value is None and reading.passed is None
        assert reading.reason == NO_DATA_TEXT
        assert reading.caveats == PIT_CAVEATS
    assert hand.diagnostics.nuisance_models().risk_calibration == ()


def test_censored_pit_reads_the_longitudinal_families_and_refuses_the_rest() -> None:
    from tests.unit._capability_sweep_support import (
        fit_binary,
        fit_continuous_longitudinal,
        fit_ltmle,
    )

    # The longitudinal families read their clocks (test_path_calibration.py).
    assert set(censored_pit(fit_ltmle())) == {"survival", "censoring"}
    assert set(censored_pit(fit_continuous_longitudinal())) == {"survival", "censoring", "visit"}
    with pytest.raises(CapabilityError) as caught:
        censored_pit(fit_binary())
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "does not hold" in str(caught.value)


def test_an_empty_registry_states_no_verdict(
    crossfit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", ())
    assert all(reading.passed is None for reading in censored_pit(crossfit).values())


def test_the_assessment_reports_both_p_values(crossfit: Any) -> None:
    item = next(i for i in crossfit.assess().validation.items if i.name == "nuisance_models")
    survival, censoring = crossfit.diagnostics.nuisance_models().calibration.values()
    assert f"survival curve p = {survival.p_value:.3g} (no verdict)" in item.detail
    assert f"censoring curve p = {censoring.p_value:.3g} (no verdict)" in item.detail
    assert item.status.value == "completed"


# --------------------------------------------------------------------------- the registry


def _configuration(family: str, causes: int, share: float | None) -> FitConfiguration:
    return FitConfiguration(
        method="ContinuousSurvivalTMLE",
        estimand_kind=interpretation.CENSORED_PIT_KIND,
        outcome_family=family,
        treatment_kind="discrete",
        learners=("stand-in",),
        cross_fitting="folds=10",
        inference="censored_pit",
        known_mechanism=False,
        n=2000,
        covariates_per_row=3 / 2000,
        min_event_count=None,
        clusters=None,
        arms=2,
        nodes=None,
        causes=causes,
        variance=None,
        observed_share=share,
        weighted=False,
        target=None,
    )


def _cell(kind: Any, family: str, causes: int, low: float, high: float) -> CalibrationCell:
    return CalibrationCell(
        kind,
        True,
        _configuration(family, causes, (low + high) / 2),
        observed_shares=(low, high),
    )


#: Stand-in passing cells for the two rules, as section 5 of the X131 plan names them.
SURVIVAL_CELLS = {
    "F1/survival": _cell("size", "survival", 1, 0.42, 0.48),
    "F2/survival": _cell("size", "competing_risks", 2, 0.40, 0.46),
    "F3/survival": _cell("size", "survival", 1, 0.17, 0.23),
    "D1/survival": _cell("power", "survival", 1, 0.42, 0.48),
    "D4/survival": _cell("power", "competing_risks", 2, 0.40, 0.46),
}
CENSORING_CELLS = {
    "F1/censoring": _cell("size", "survival", 1, 0.32, 0.38),
    "F2/censoring": _cell("size", "competing_risks", 2, 0.30, 0.36),
    "F3/censoring": _cell("size", "survival", 1, 0.57, 0.63),
    "D3/censoring": _cell("power", "survival", 1, 0.32, 0.38),
    "D6/censoring": _cell("power", "competing_risks", 2, 0.30, 0.36),
}


def _scope(**change: Any) -> CalibrationScope:
    literal = {
        "methods": {"ContinuousSurvivalTMLE"},
        "estimand_kinds": {interpretation.CENSORED_PIT_KIND},
        "outcome_families": {"survival", "competing_risks"},
        "treatment_kinds": {"discrete"},
        "in_sample_adaptive": False,
        "coarsened": False,
        "cross_fitting": {"folds=10"},
        "inference": {"censored_pit"},
        "known_mechanism": {False},
        "arms": {2},
        "replicates": {None},
        "nodes": {None},
        "n_min": 2000,
        "n_max": None,
        "covariates_per_row_max": 3 / 2000,
        "min_event_count_min": None,
        "clusters_min": None,
        "causes": {1, 2},
        "event_share_range": None,
        "observed_share_range": (0.17, 0.48),
        "variances": {None},
        "weighted": {False},
        "targets": {None},
    }
    return CalibrationScope(**{**literal, **change})


def _row(rule: str, scope: CalibrationScope, cells: dict[str, Any]) -> VerdictEvidence:
    return VerdictEvidence(
        interpretation.CENSORED_PIT_INSTRUMENT,
        rule,
        "L2",
        "stand-in",
        scope,
        "stand-in",
        studies=(StudyCells("survival-calibration-continuous", tuple(cells)),),
    )


def test_the_planned_rows_lie_inside_their_cells() -> None:
    survival = _row("survival", _scope(), SURVIVAL_CELLS)
    censoring = _row("censoring", _scope(observed_share_range=(0.30, 0.63)), CENSORING_CELLS)
    assert check_scope_containment(survival, SURVIVAL_CELLS) == []
    assert check_scope_containment(censoring, CENSORING_CELLS) == []


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"observed_share_range": (0.16, 0.48)}, "observed-share range outside"),
        ({"observed_share_range": (0.17, 0.49)}, "observed-share range outside"),
        ({"observed_share_range": None}, "axis observed_share_range is unrestricted"),
        ({"causes": {1, 2, 3}}, "axis causes has a value"),
    ],
)
def test_a_wider_scope_fails_containment(change: dict[str, Any], message: str) -> None:
    row = _row("survival", _scope(**change), SURVIVAL_CELLS)
    assert any(message in problem for problem in check_scope_containment(row, SURVIVAL_CELLS))


def test_the_observed_share_is_read_against_the_size_cells_alone() -> None:
    cells = {**SURVIVAL_CELLS, "D1/survival": _cell("power", "survival", 1, 0.05, 0.08)}
    assert check_scope_containment(_row("survival", _scope(), cells), cells) == []
    unrecorded = {
        **SURVIVAL_CELLS,
        "F1/survival": dataclasses.replace(SURVIVAL_CELLS["F1/survival"], observed_shares=None),
    }
    problems = check_scope_containment(_row("survival", _scope(), unrecorded), unrecorded)
    assert any("records no observed shares" in problem for problem in problems)


def test_an_estimator_row_still_needs_its_event_share_range() -> None:
    row = _row(
        "survival",
        _scope(estimand_kinds={"continuous:risk"}, observed_share_range=None),
        SURVIVAL_CELLS,
    )
    problems = check_scope_containment(row, SURVIVAL_CELLS)
    assert any("axis event_share_range is unrestricted" in problem for problem in problems)
    assert not any("observed_share_range" in problem for problem in problems)


def test_a_censored_pit_scope_says_nothing_about_censored_data() -> None:
    scope = _scope()
    assert "censored data" not in scope.describe()
    assert "censored data" not in plain_scope(scope)
    assert "a censored PIT reading" in plain_scope(scope)
    point = CalibrationScope(methods={"TMLE"}, coarsened=False, n_min=10)
    assert "no missing or censored data" in point.describe()


def test_the_configuration_records_the_reading(crossfit: Any) -> None:
    data = crossfit.data
    time, event = np.asarray(data.time), np.asarray(data.event)
    inside = time <= crossfit.record.grid_end
    last = max(crossfit.horizons)
    # The lattice puts censorings at the last time: the censoring run does not observe them,
    # since the censoring fit stops short of it (Fix-21), and its burden axis leaves them out.
    assert np.any((time == last) & (event == 0))
    windows = {"survival": inside, "censoring": inside & (time < last)}
    for curve, occurred in (("survival", event > 0), ("censoring", event == 0)):
        fit = censored_pit_configuration(crossfit, curve)
        assert fit.observed_share == pytest.approx((occurred & windows[curve]).mean())
        assert fit.estimand_kind == "continuous:censored_pit"
        assert (fit.method, fit.outcome_family, fit.treatment_kind) == (
            "ContinuousSurvivalTMLE",
            "survival",
            "discrete",
        )
        assert (fit.cross_fitting, fit.inference, fit.known_mechanism) == (
            "folds=5",
            "censored_pit",
            False,
        )
        assert (fit.n, fit.covariates_per_row, fit.arms, fit.causes) == (600, 1 / 600, 2, 1)
        assert fit.min_event_count is None and fit.event_share is None
        assert fit.variance is None and fit.nodes is None and fit.clusters is None
        assert fit.coarsened is False and fit.in_sample_adaptive is False
    assert censored_pit_configuration(crossfit, "survival").observed_share != pytest.approx(
        censored_pit_configuration(crossfit, "censoring").observed_share
    )


def _covering(result: Any, low: float) -> VerdictEvidence:
    """A row that covers the stand-in fit except, perhaps, its observed share."""
    return _row(
        "survival",
        _scope(
            cross_fitting={"folds=5"},
            outcome_families={"survival"},
            causes={1},
            n_min=result.n,
            covariates_per_row_max=1.0,
            observed_share_range=(low, 1.0),
        ),
        SURVIVAL_CELLS,
    )


def test_a_fit_below_the_observed_share_range_prints_no_verdict(
    crossfit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    share = censored_pit_configuration(crossfit, "survival").observed_share
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", (_covering(crossfit, 0.0),))
    covered = censored_pit(crossfit)["survival"]
    assert covered.scope_sentence is not None  # covered: the rule is licensed
    assert covered.scope_sentence == _covering(crossfit, 0.0).sentence
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", (_covering(crossfit, share + 0.05),))
    reading = censored_pit(crossfit)["survival"]
    assert reading.passed is None and reading.p_value is not None
    assert reading.scope_sentence is None
    assert "observed share" in str(reading.reason)
    # Mutation: a reader that fills the burden from the estimator's event share (events by the
    # last target time over all events) lets this fit through, so the check above would fail.
    original = interpretation.censored_pit_configuration

    def from_event_share(result: Any, curve: str) -> FitConfiguration:
        fit = original(result, curve)
        time, event = np.asarray(result.data.time), np.asarray(result.data.event)
        events = time[event > 0]
        return dataclasses.replace(fit, observed_share=float(np.mean(events <= 2.0)))

    monkeypatch.setattr(interpretation, "censored_pit_configuration", from_event_share)
    assert censored_pit(crossfit)["survival"].scope_sentence is not None


def test_a_licensed_rejection_warns_in_the_assessment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _fit(_frame(), cross_fit=True)
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", (_covering(result, 0.0),))
    # Every p-value is below a level of 1, so the licensed survival rule rejects.
    monkeypatch.setattr(survival_diagnostics, "PIT_LEVEL", 1.0)
    survival, censoring = result.diagnostics.nuisance_models().calibration.values()
    assert survival.passed is False and censoring.passed is None
    item = next(i for i in result.assess().validation.items if i.name == "nuisance_models")
    assert item.status.value == "warning"
    assert (
        "survival curve p = " in item.detail and "(rejected; see its scope_sentence)" in item.detail
    )


def test_a_licensed_non_rejection_points_to_its_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _fit(_frame(), cross_fit=True)
    monkeypatch.setattr(interpretation, "VERDICT_EVIDENCE", (_covering(result, 0.0),))
    # No p-value is below a level of 0, so the licensed survival rule does not reject.
    monkeypatch.setattr(survival_diagnostics, "PIT_LEVEL", 0.0)
    survival, _ = result.diagnostics.nuisance_models().calibration.values()
    # Fail-only: a licensed non-rejection prints no verdict but keeps its scope sentence.
    assert survival.passed is None and survival.scope_sentence is not None
    item = next(i for i in result.assess().validation.items if i.name == "nuisance_models")
    assert item.status.value == "completed"
    assert "(not rejected; see its scope_sentence and caveats)" in item.detail
    # A clean licensed row carries no action item, as a licensed refutation pass does not.
    assert item.next_steps == ()
    from cleverly.plotting import _continuous

    notes = _continuous._pit_notes(tuple(result.diagnostics.nuisance_models().calibration.values()))
    assert f"All-cause survival curve: {survival.scope_sentence}" in notes


# --------------------------------------------------------------------------- the plot


def _subtitle(fig: Any) -> str:
    return next(t.get_text() for t in fig.findobj(Text) if t.get_gid() == _core.GID_SUBTITLE)


def test_the_plot_draws_one_pit_panel_per_curve(crossfit: Any) -> None:
    readings = tuple(crossfit.diagnostics.nuisance_models().calibration.values())
    fig = plotting.calibration(crossfit)
    try:
        assert [axis.get_title(loc="left") for axis in fig.axes] == [
            "All-cause survival curve",
            "Censoring curve",
        ]
        for axis, reading in zip(fig.axes, readings, strict=True):
            assert f"p = {reading.p_value:.3g}" in _subtitle(fig)
            bars = [p for p in axis.patches if p.get_gid() == "cleverly-pit-bin"]
            assert [bar.get_height() for bar in bars] == pytest.approx(list(reading.masses))
            shaded = [p for p in axis.patches if p.get_gid() == "cleverly-merged-group"]
            assert len(shaded) == sum(1 for a, b in reading.groups if b - a > 1) > 0
            uniform = [line for line in axis.get_lines() if line.get_gid() == _core.GID_REFERENCE]
            assert uniform and uniform[0].get_ydata()[0] == pytest.approx(1.0 / B)
    finally:
        plt.close(fig)
    fig = readings[1].plot()
    assert len(fig.axes) == 1
    plt.close(fig)


def test_horizon_draws_the_time_t_table(crossfit: Any) -> None:
    fig = plotting.calibration(crossfit, horizon=0)
    try:
        points = [c for c in fig.axes[0].collections if c.get_gid() == "cleverly-risk-bin"]
        table = crossfit.diagnostics.nuisance_models().risk_calibration[0]
        assert table.horizon == crossfit.horizons[0]
        np.testing.assert_allclose(
            points[0].get_offsets(), np.column_stack([table.predicted, table.observed])
        )
        assert "Risk by time 1" in _subtitle(fig)
    finally:
        plt.close(fig)


@pytest.mark.parametrize(
    "keywords", [{"horizon": 2}, {"horizon": 0.5}, {"horizon": True}, {"regimen": "treated"}]
)
def test_the_plot_refuses_a_bad_selector(crossfit: Any, keywords: dict[str, Any]) -> None:
    with pytest.raises(CapabilityError) as caught:
        plotting.calibration(crossfit, **keywords)
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION


def test_the_plot_of_a_result_built_by_hand_is_refused_with_the_reason(crossfit: Any) -> None:
    hand = dataclasses.replace(crossfit, data=None)
    for source in (hand, censored_pit(hand)["censoring"]):
        with pytest.raises(CapabilityError) as caught:
            plotting.calibration(source)
        assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
        assert NO_DATA_TEXT in str(caught.value) and "has no histogram" in str(caught.value)
    with pytest.raises(CapabilityError, match="no time-t risk table"):
        plotting.calibration(hand, horizon=0)


# --------------------------------------------------------------------------- serialization


def test_a_round_trip_keeps_the_new_arrays(crossfit: Any) -> None:
    restored = loads(dumps(crossfit))
    for name in (*_WITNESSED[:2], "retention_through_time", "risk_at_targets"):
        np.testing.assert_array_equal(
            getattr(restored.record, name), getattr(crossfit.record, name)
        )
    assert restored.record.grid_end == crossfit.record.grid_end


def test_the_readings_return_frames_in_the_fits_backend() -> None:
    """A polars fit's censored PIT and risk tables are polars frames, not pandas."""
    polars = pytest.importorskip("polars")
    result = _fit(polars.from_pandas(_frame(n=300)), cross_fit=False)
    nuisances = result.diagnostics.nuisance_models()
    assert result.backend == "polars"
    for reading in (*nuisances.calibration.values(), *nuisances.risk_calibration):
        assert reading.backend == "polars"
        assert isinstance(reading.to_frame(), polars.DataFrame)
