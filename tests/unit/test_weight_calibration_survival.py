"""The continuous-time survival members of the inverse-weight calibration (X132 plan C 2.2).

The streamed censoring steps against per-step sums, the tie rule, the skip redraw against the
exact law of independent step labels, the endpoint redraw's variance, and the members on a fit.
"""

from __future__ import annotations

import itertools
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.survival._censoring_steps import STEP_BINS, StepRecorder
from cleverly.validation import _weight_survival as ws
from cleverly.validation import inverse_weight_calibration


def _recorder(
    T: Any, D: Any, A: Any, grid: Any, p1: Any, retention: Any, stop: float = np.inf
) -> Any:
    """Both loops of the engine on one block holding every row; ``stop`` the last target
    time (past the grid by default, so every grid time carries a step)."""
    recorder = StepRecorder(
        np.asarray(A), np.asarray(T, float), np.asarray(D), np.asarray(grid, float), p1, 1e-3, stop
    )
    n = len(T)
    recorder.first(0, n, retention)
    recorder.set_edges()
    recorder.second(0, n, retention)
    return recorder.build()


def _law() -> dict[str, Any]:
    """Two grid times; arm 1 with pi = 0.6; at each time an event (first) with probability
    ``e``, then among the event-free a censoring with the crude hazard ``lam``."""
    return {"grid": np.array([1.0, 2.0]), "e": (0.2, 0.3), "lam": (0.25, 0.4), "pi": 0.6}


def _outcomes(law: dict[str, Any]) -> list[tuple[float, int, float]]:
    """``(T, D, probability)`` of every path; ``T = 3`` is followed past the grid."""
    e1, e2 = law["e"]
    l1, l2 = law["lam"]
    return [
        (1.0, 1, e1),
        (1.0, 0, (1 - e1) * l1),
        (2.0, 1, (1 - e1) * (1 - l1) * e2),
        (2.0, 0, (1 - e1) * (1 - l1) * (1 - e2) * l2),
        (3.0, 0, (1 - e1) * (1 - l1) * (1 - e2) * (1 - l2)),
    ]


def _steps_of(law: dict[str, Any]) -> tuple[Any, list[float]]:
    paths = _outcomes(law)
    T = [path[0] for path in paths]
    D = [path[1] for path in paths]
    n = len(paths)
    l1, l2 = law["lam"]
    retention = np.broadcast_to(np.array([1 - l1, (1 - l1) * (1 - l2)]), (2, n, 2)).copy()
    p1 = np.full(n, law["pi"])
    return _recorder(T, D, np.ones(n, int), law["grid"], p1, retention), [p[2] for p in paths]


def test_the_streamed_sums_are_each_rows_per_step_sums() -> None:
    law = _law()
    steps, _ = _steps_of(law)
    pi = law["pi"]
    l1, l2 = law["lam"]
    omega = [1 / pi, 1 / (pi * (1 - l1)), 1 / (pi * (1 - l1) * (1 - l2))]
    # Steps and labels per path under the tie rule: an event row's steps are strictly before
    # its time; a censored row's run through it, where its label is 0.
    paths = [[], [0], [1], [1, 0], [1, 1]]
    for row, labels in enumerate(paths):
        moment = sum(d * omega[k + 1] - omega[k] for k, d in enumerate(labels))
        variance = sum(omega[k] * (omega[k + 1] - omega[k]) for k in range(len(labels)))
        assert steps.moment[row].sum() == pytest.approx(moment, abs=1e-12)
        assert steps.variance[row].sum() == pytest.approx(variance, abs=1e-12)
        assert int(steps.count[row].sum()) == len(labels)
        assert steps.omega is not None and steps.offsets is not None
        stored = steps.omega[steps.offsets[row] : steps.offsets[row + 1]]
        assert np.allclose(stored, omega[1 : len(labels) + 1])
    assert steps.censored.tolist() == [False, True, False, True, False]


def test_no_step_lies_at_or_after_the_last_target_time() -> None:
    """With the last target time at the grid's last time, rows reach only the step at time 1:
    the row censored at 2 has no label-0 step and the rows followed to 2 or past it hold one
    step each (no weight divides by the step at the last target time)."""
    law = _law()
    paths = _outcomes(law)
    T = [path[0] for path in paths]
    D = [path[1] for path in paths]
    n = len(paths)
    l1, l2 = law["lam"]
    retention = np.broadcast_to(np.array([1 - l1, (1 - l1) * (1 - l2)]), (2, n, 2)).copy()
    p1 = np.full(n, law["pi"])
    steps = _recorder(T, D, np.ones(n, int), law["grid"], p1, retention, stop=2.0)
    assert steps.count.sum(axis=1).tolist() == [0, 1, 1, 1, 1]
    assert steps.censored.tolist() == [False, True, False, False, False]
    assert steps.max_hazard == pytest.approx(l1)
    total = sum(p * steps.moment[row].sum() for row, (_, _, p) in enumerate(paths))
    assert abs(total) < 1e-12
    # Past the grid, the step at 2 is there (the mutation that keeps it).
    assert _recorder(T, D, np.ones(n, int), law["grid"], p1, retention).count.sum() == 6


def test_the_censoring_moment_has_mean_zero_and_the_tie_mutation_does_not() -> None:
    """At the truth the expected summed increment is 0. Putting an event row back in the
    censoring risk set at its own time (label 1 there) gives the stated nonzero mean; reading
    the step's law as lambda in place of 1 - lambda gives another (plan C 4.2)."""
    law = _law()
    steps, probabilities = _steps_of(law)
    total = sum(p * steps.moment[row].sum() for row, p in enumerate(probabilities))
    assert abs(total) < 1e-12
    pi = law["pi"]
    e1, e2 = law["e"]
    l1, l2 = law["lam"]
    omega = [1 / pi, 1 / (pi * (1 - l1)), 1 / (pi * (1 - l1) * (1 - l2))]
    tie = e1 * (omega[1] - omega[0]) + (1 - e1) * (1 - l1) * e2 * (omega[2] - omega[1])
    assert abs(tie) > 0.1
    # The shipped recorder leaves those steps out: its event rows hold no step at their time.
    assert int(steps.count[0].sum()) == 0 and int(steps.count[2].sum()) == 1
    # Under the law-swap mutation each at-risk step's ratio has mean (1 - lam)/lam.
    at_risk = [(1 - e1), (1 - e1) * (1 - l1) * (1 - e2)]
    swap = sum(
        p * omega[k] * ((1 - lam) / lam - 1)
        for k, (p, lam) in enumerate(zip(at_risk, (l1, l2), strict=True))
    )
    assert abs(swap) > 0.1


def _one_run(lams: list[float], pi: float = 0.5) -> tuple[Any, list[float]]:
    """One row followed through ``len(lams)`` steps, with no treatment step in the draws."""
    M = len(lams)
    grid = np.arange(1.0, M + 1.0)
    retention = np.broadcast_to(np.cumprod(1 - np.asarray(lams)), (2, 1, M)).copy()
    steps = _recorder([M + 1.0], [0], [1], grid, np.array([pi]), retention)
    omega = [1 / pi, *(1 / (pi * np.cumprod(1 - np.asarray(lams))))]
    return steps, omega


def test_the_skip_redraw_has_the_law_of_independent_step_labels() -> None:
    """A run of five steps: the drawn run sum takes 32 values with the Poisson-binomial
    probabilities of independent labels, and the skip sampler's draws fit them."""
    lams = [0.05, 0.2, 0.1, 0.3, 0.15]
    steps, omega = _one_run(lams)
    view = ws._StepsView(steps, np.ones(1), np.array([0.5]))
    nonempty = np.flatnonzero(steps.count[0] > 0)
    group_of = np.full(STEP_BINS, -1)
    group_of[nonempty] = 0
    draws = 40_000
    drawn = ws._redraws(
        view,
        1,
        np.array([0.5]),
        np.array([False]),
        np.array([-1]),
        group_of,
        np.array([1.0]),
        draws,
        np.random.default_rng(3),
        exact=True,
    )
    exact: dict[float, float] = {}
    for labels in itertools.product((0, 1), repeat=len(lams)):
        moment = sum(d * omega[k + 1] - omega[k] for k, d in enumerate(labels))
        p = float(np.prod([1 - lam if d else lam for d, lam in zip(labels, lams, strict=True)]))
        key = round(moment**2, 9)
        exact[key] = exact.get(key, 0.0) + p
    values = np.round(drawn, 9)
    keys = sorted(exact)
    observed = np.array([np.sum(values == key) for key in keys])
    assert observed.sum() == draws
    expected = np.array([exact[key] for key in keys]) * draws
    big = expected >= 5
    chi_square = float(np.sum((observed[big] - expected[big]) ** 2 / expected[big]))
    assert stats.chi2.sf(chi_square, int(big.sum()) - 1) > 1e-3


def test_the_endpoint_redraw_matches_the_exact_variance_on_small_steps() -> None:
    """With step hazards near 0.01 the Poisson endpoint redraw's run variance is within 5%
    of the exact redraw's."""
    lams = [0.01] * 60
    steps, omega = _one_run(lams)
    view = ws._StepsView(steps, np.ones(1), np.array([0.5]))
    group_of = np.where(steps.count[0] > 0, 0, -1)
    out = {}
    for exact in (True, False):
        out[exact] = ws._redraws(
            view,
            1,
            np.array([0.5]),
            np.array([False]),
            np.array([-1]),
            group_of,
            np.array([1.0]),
            20_000,
            np.random.default_rng(5),
            exact=exact,
        )
    # The statistic is the squared run moment, whose mean is the run's variance.
    assert out[False].mean() == pytest.approx(out[True].mean(), rel=0.05)
    null = sum(omega[k] * (omega[k + 1] - omega[k]) for k in range(len(lams)))
    assert out[True].mean() == pytest.approx(null, rel=0.05)


def test_the_steps_rebuild_the_record_retention_at_the_target_times() -> None:
    from tests.unit._capability_sweep_support import fit_continuous_survival

    result = fit_continuous_survival()
    record = result.record
    steps = record.censoring_steps
    assert steps is not None and steps.omega is not None and steps.offsets is not None
    A = np.asarray(record.arm)
    p1 = np.asarray(record.p1)
    grid = np.unique(np.asarray(result.data.time)[np.asarray(result.data.time) <= record.grid_end])
    before = np.searchsorted(grid, np.asarray(result.horizons), side="left") - 1
    checked = 0
    for row in range(A.size):
        pi = p1[row] if A[row] == 1 else 1 - p1[row]
        stored = steps.omega[steps.offsets[row] : steps.offsets[row + 1]]
        for k, index in enumerate(before):
            if 0 <= index < stored.size:
                assert 1.0 / (pi * stored[index]) == pytest.approx(
                    record.retention_before[A[row], row, k], rel=1e-10
                )
                checked += 1
    assert checked > 100


def test_a_survival_fit_reads_its_treatment_and_cumulative_members() -> None:
    from tests.unit._capability_sweep_support import fit_continuous_survival

    result = fit_continuous_survival()
    reading = inverse_weight_calibration(result)
    names = [test.name for test in reading.tests]
    labels = [str(label) for label in result.arms]
    assert names == [
        f"propensity[{labels[0]}]",
        f"propensity[{labels[1]}]",
        f"cumulative[{labels[0]}]",
        f"cumulative[{labels[1]}]",
    ]
    # The fixture is in sample: every learned member is omitted (R-C2), with its numbers.
    assert reading.evaluation == "in_sample"
    assert not any(test.tested for test in reading.tests)
    cumulative = reading.tests[2]
    assert cumulative.reference == "redraw" and cumulative.df > 0
    assert ws.IW_CENSORING_NULL in reading.cannot_show


#: Each above-cap form, the reference its member reports, and its note.
ABOVE_CAP = [
    ("endpoint", "endpoint_redraw", "IW_ENDPOINT"),
    ("chi_square", "chi_square_large", "IW_ABOVE_CAP_CHI_SQUARE"),
    ("no_p_value", None, "IW_ABOVE_CAP_NUMBERS"),
]


@pytest.mark.parametrize(("form", "reference", "note"), ABOVE_CAP)
def test_above_the_cap_the_member_uses_the_declared_form(
    monkeypatch: Any, form: str, reference: str | None, note: str
) -> None:
    from dataclasses import replace

    from tests.unit._capability_sweep_support import fit_continuous_survival

    monkeypatch.setattr(ws, "ABOVE_CAP_FORM", form)
    result = fit_continuous_survival()
    steps = replace(result.record.censoring_steps, omega=None, offsets=None)
    record = replace(result.record, censoring_steps=steps)
    stand_in = SimpleNamespace(
        record=record, arms=result.arms, backend=None, estimator=SimpleNamespace(random_state=0)
    )
    reading = ws.cs_weight_reading(stand_in, slopes=0)
    cumulative = reading.tests[2]
    assert cumulative.name.startswith("cumulative[")
    assert cumulative.reference == reference
    missing = cumulative.p_value is None or np.isnan(cumulative.p_value)
    assert missing == (reference is None)
    assert any(n.startswith(getattr(ws, note)) for n in reading.cannot_show)


def _administrative(end: float) -> Any:
    """The sweep's survival data with follow-up ended at ``end``: every unit still at risk
    there is censored at ``end``, so the censoring hazard at ``end`` is near one."""
    from tests.unit._capability_sweep_support import _continuous_frame

    frame = _continuous_frame()
    past = frame["time"] > end
    frame.loc[past, "time"] = end
    frame.loc[past, "event"] = 0
    return frame


def _fit(frame: Any, horizons: tuple[float, ...], restricted: tuple[float, ...] = ()) -> Any:
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard

    return ContinuousSurvivalTMLE(
        list(horizons),
        restricted_horizons=restricted,
        cross_fit=False,
        hazard_library=[CoxHazard("main")],
        censoring_library=[CoxHazard("main")],
        random_state=0,
    ).fit(frame, time="time", event="event", treatment="A", baseline=["W"])


def test_the_engine_leaves_out_the_step_at_the_last_target_time() -> None:
    """Follow-up ends at the last target time 1: the step there (hazard near one) carries no
    member step. With a restricted horizon at 1.5 and follow-up ended there, the steps run
    past the last risk target to 1.5 (more steps than the fit without it) and leave out 1.5."""
    steps = _fit(_administrative(1.0), (0.5, 1.0)).record.censoring_steps
    assert steps.max_hazard < 0.5
    frame = _administrative(1.5)
    restricted = _fit(frame, (0.5, 1.0), (1.5,)).record.censoring_steps
    plain = _fit(frame, (0.5, 1.0)).record.censoring_steps
    assert restricted.max_hazard < 0.5
    assert restricted.pairs > plain.pairs


def test_the_steps_bin_within_each_fold() -> None:
    """Eight covariate cells whose two folds' fitted propensity and censoring hazard differ
    slightly, as each fold's out-of-fold models do: with the folds, every cell's rows fall in
    the same bins in both folds; pooled edges (the mutation) split every cell by fold."""
    n = 4000
    grid = np.array([1.0, 2.0, 3.0])
    cell = (np.arange(n) // 2) % 8
    fold = np.arange(n) % 2
    shift = np.where(fold == 0, 1.0, -1.0)
    p1 = 0.3 + 0.05 * cell + 0.004 * shift
    lam = 0.05 + 0.02 * cell - 0.003 * shift
    retention = np.cumprod(np.repeat((1 - lam)[:, None], 3, axis=1), axis=1)
    both = np.stack([retention, retention])

    def record(folds: Any) -> Any:
        recorder = StepRecorder(
            np.ones(n, int), np.full(n, 4.0), np.zeros(n, int), grid, p1, 1e-3, np.inf, fold=folds
        )
        recorder.first(0, n, both)
        recorder.set_edges()
        recorder.second(0, n, both)
        return recorder.build()

    def split(steps: Any) -> list[int]:
        return [c for c in range(8) if len({tuple(r) for r in steps.count[cell == c]}) > 1]

    within, pooled = record(fold), record(None)
    assert within.edges.shape == (2, 2, STEP_BINS - 1)
    np.testing.assert_array_equal(within.fold, fold)
    assert split(within) == []
    assert pooled.edges.shape == (2, 1, STEP_BINS - 1)
    assert split(pooled) == list(range(8))


def test_a_cross_fitted_fit_cuts_its_groups_within_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine hands the recorder the fit's folds, and the propensity members key their
    bins within them: losing the folds anywhere fails one of these."""
    from cleverly.survival import ContinuousSurvivalTMLE, CoxHazard
    from cleverly.validation import _weight_calibration as iw
    from tests.unit._capability_sweep_support import _continuous_frame

    result = ContinuousSurvivalTMLE(
        [0.5, 1.0],
        cross_fit=True,
        n_folds=2,
        hazard_library=[CoxHazard("main")],
        censoring_library=[CoxHazard("main")],
        random_state=0,
    ).fit(_continuous_frame(), time="time", event="event", treatment="A", baseline=["W"])
    steps = result.record.censoring_steps
    assert steps.edges.shape[1] == 2
    assert set(np.unique(steps.fold)) == {0, 1}
    seen: list[bool] = []
    original = iw.fold_key

    def spy(value: Any, fold: Any) -> Any:
        seen.append(fold is not None)
        return original(value, fold)

    monkeypatch.setattr(iw, "fold_key", spy)
    reading = inverse_weight_calibration(result)
    assert reading.evaluation != "in_sample"
    assert seen and all(seen)
    monkeypatch.setattr(iw, "fold_key", original)
    # Alignment: the propensity member is the member on the record's own folds, and the same
    # member on folds shifted by one row is not.
    arm = np.asarray(result.record.arm, dtype=float)
    p1 = np.asarray(result.record.p1, dtype=float)
    test = reading.tests[1]

    def rebuilt(fold: Any) -> Any:
        return iw.member(
            test.name,
            "propensity",
            test.level,
            "estimated",
            (arm == 1).astype(float),
            p1,
            np.ones(arm.size),
            None,
            bound=test.bound,
            clipped=p1 < test.bound[0],
            fold=fold,
            family=reading.family_size,
            seed=reading.seed,
            draws=0,
        )

    assert [g.n for g in rebuilt(steps.fold).groups] == [g.n for g in test.groups]
    assert rebuilt(steps.fold).statistic == pytest.approx(test.statistic, rel=1e-12)
    assert rebuilt(np.roll(steps.fold, 1)).statistic != pytest.approx(test.statistic, rel=1e-9)


def test_each_value_bins_on_its_own_folds_edges() -> None:
    """``fold_bins``, which every recorder pass and both cumulative members read: a value
    takes its own fold's bin, not fold 0's (the mutation)."""
    from cleverly.survival._censoring_steps import fold_bins

    edges = np.array([[0.0, 1.0, np.inf], [0.5, 1.5, np.inf]])
    logs = np.array([0.7, 0.7, 1.2, 1.2])
    fold = np.array([0, 1, 0, 1])
    np.testing.assert_array_equal(fold_bins(edges, fold, logs), [1, 1, 2, 1])
    assert not np.array_equal(fold_bins(edges[[0, 0]], fold, logs), [1, 1, 2, 1])
