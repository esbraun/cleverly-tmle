"""The continuous-time longitudinal members of the inverse-weight calibration (X132 plan C 2.4).

The recorder against per-step sums on every path of an enumerated law, the tie and segment rules,
the redraw against the exact law of independent step labels, and the members on a fit.
"""

from __future__ import annotations

import itertools
import warnings
from typing import Any

import numpy as np
import pytest
from scipy import stats

from cleverly.survival._censoring_steps import STEP_BINS
from cleverly.survival._step_runs import RunRecorder
from cleverly.validation import _weight_cl as wc
from cleverly.validation import inverse_weight_calibration

GRID = np.array([1.0, 2.0, 3.0])
PI = (0.6, 0.7)  # the regime's level at visit 0 and visit 1
LAM = (0.2, 0.3, 0.25)  # the crude censoring hazard at grid times 1, 2, 3


def _paths() -> list[dict[str, Any]]:
    """Every path of a law with a decision at 0, a visit at 2 and a decision there.

    Censoring at 1 ends segment 0; a unit still observed visits at 2, which comes before
    censoring at 2, so the censoring step at 2 belongs to segment 1. Follow-up ends past the grid.
    """
    out = []
    for d0, c1, d1, c2, c3 in itertools.product((0, 1), repeat=5):
        p = PI[0] if d0 else 1 - PI[0]
        path: dict[str, Any] = {"d0": d0}
        if not d0:
            out.append({**path, "p": p, "segments": []})
            continue
        p *= LAM[0] if not c1 else 1 - LAM[0]
        if not c1:
            out.append({**path, "p": p, "segments": [(0.0, 1.0, 0)]})
            continue
        p *= PI[1] if d1 else 1 - PI[1]
        segments = [(0.0, 2.0, -1)]
        path["d1"] = d1
        if not d1:
            out.append({**path, "p": p, "segments": segments})
            continue
        p *= LAM[1] if not c2 else 1 - LAM[1]
        if not c2:
            out.append({**path, "p": p, "segments": [*segments, (2.0, 2.0, 0)]})
            continue
        p *= LAM[2] if not c3 else 1 - LAM[2]
        stop = 3.0 if not c3 else 9.0
        out.append({**path, "p": p, "segments": [*segments, (2.0, stop, 0)]})
    # Each combination of the later draws is listed once per earlier outcome; merge duplicates.
    merged: dict[str, dict[str, Any]] = {}
    for path in out:
        key = repr((path["d0"], path.get("d1"), path["segments"]))
        if key in merged:
            continue
        merged[key] = path
    return list(merged.values())


def _jumps(entry: float) -> np.ndarray:
    jumps = np.array(LAM, dtype=float)
    jumps[entry > GRID] = 0.0
    return jumps


def _record(paths: list[dict[str, Any]], floor: float = 1e-9, end: float = np.inf) -> Any:
    """Both passes of the recorder over the paths as units; ``end`` the last target time
    (past the grid by default, so every grid time carries a step)."""
    n = len(paths)
    recorder = RunRecorder(n, GRID, floor, end)
    masks = []
    for k in (0, 1):
        units = np.array([i for i, p in enumerate(paths) if k == 0 or "d1" in p])
        follow = np.array([bool(paths[i]["d0" if k == 0 else "d1"]) for i in units])
        before = np.ones(units.size) if k == 0 else np.full(units.size, 1 / (PI[0] * (1 - LAM[0])))
        pi = np.full(units.size, PI[k])
        go = recorder.decisions(units, k, before, pi, follow, np.ones(units.size, dtype=bool))
        masks.append((units, go))
        _segments(recorder, paths, k, units, go)
    recorder.set_edges()
    for k, (units, go) in enumerate(masks):
        _segments(recorder, paths, k, units, go)
    return recorder.build()


def _segments(recorder: Any, paths: list[dict[str, Any]], k: int, units: Any, go: Any) -> None:
    rows = [(i, paths[i]["segments"][k]) for i in units if len(paths[i]["segments"]) > k]
    if not rows:
        return
    index = np.array([i for i, _ in rows])
    entry = np.array([s[0] for _, s in rows])
    stop = np.array([s[1] for _, s in rows])
    code = np.array([s[2] for _, s in rows])
    prefix = 1.0 if k == 0 else PI[0] * (1 - LAM[0])
    factor = np.full(index.size, prefix * PI[k])
    keep = np.array([go[list(units).index(i)] for i in index])
    jumps = np.stack([_jumps(e) for e in entry])
    recorder.censoring(index, entry, stop, code, factor, keep, jumps)


def _expected_steps(
    path: dict[str, Any], end: float = np.inf
) -> list[tuple[float, float, int, str]]:
    """``(before, after, label, kind)`` of every step of a path, in time order; censoring
    steps only strictly before the last target time ``end``."""
    steps: list[tuple[float, float, int, str]] = []
    omega = 1.0
    segments: list[Any] = [*path["segments"], (None, None, None)]
    for k, (entry, stop, code) in enumerate(segments):
        if k < 2 and (k == 0 or "d1" in path):
            label = path["d0" if k == 0 else "d1"]
            steps.append((omega, omega / PI[k], label, "decision"))
            if not label:
                return steps
            omega /= PI[k]
        if entry is None:
            return steps
        for j, u in enumerate(GRID):
            if u < entry or (stop <= GRID[-1] and (u > stop or (code != 0 and u == stop))):
                continue
            if u >= end:
                break
            after = omega / (1 - LAM[j])
            steps.append((omega, after, 0 if code == 0 and u == stop else 1, "censoring"))
            omega = after
    return steps


def _decision_moment(runs: Any, unit: int) -> float:
    mine = runs.decision_unit == unit
    after = runs.decision_before[mine] / runs.decision_pi[mine]
    return float(
        np.sum(np.where(runs.decision_follow[mine], after, 0.0) - runs.decision_before[mine])
    )


@pytest.mark.parametrize("end", [np.inf, 3.0])
def test_the_recorder_s_sums_are_each_unit_s_steps(end: float) -> None:
    """``end = 3``: the last target time is the grid's last time, so no unit has a censoring
    step there (an administrative end of follow-up enters no weight)."""
    paths = _paths()
    runs = _record(paths, end=end)
    assert runs.contradictions.sum() == 0
    if end == 3.0:
        assert runs.count.sum() < _record(paths).count.sum()
    for i, path in enumerate(paths):
        steps = _expected_steps(path, end)
        censoring = [s for s in steps if s[3] == "censoring"]
        assert int(np.sum(runs.decision_unit == i)) == len(steps) - len(censoring)
        moment = _decision_moment(runs, i) + float(runs.moment[i].sum())
        assert moment == pytest.approx(sum(d * a - b for b, a, d, _ in steps), abs=1e-12)
        assert int(runs.count[i].sum()) == len(censoring)
        variance = sum(b * (a - b) for b, a, _, _ in censoring)
        assert runs.variance[i].sum() == pytest.approx(variance, abs=1e-12)


def test_the_moment_has_mean_zero_and_the_tie_rule_is_pinned() -> None:
    """At the truth the expected summed increment is 0 over every path. The censoring jump at
    the visit time sits in the segment the visit opens, after the decision there: its weight
    before is one over the new factor (the mutation that keeps it in segment 0 would read it
    before the decision, and segment 0 would also hold a step at its own stop)."""
    paths = _paths()
    runs = _record(paths)
    total = sum(
        path["p"] * (_decision_moment(runs, i) + float(runs.moment[i].sum()))
        for i, path in enumerate(paths)
    )
    assert abs(total) < 1e-12
    assert sum(p["p"] for p in paths) == pytest.approx(1.0)
    # The full path: censoring steps at 1 (segment 0), then 2 and 3 (segment 1).
    full = next(i for i, p in enumerate(paths) if p["segments"] and p["segments"][-1][1] == 9.0)
    assert runs.omega is not None and runs.offsets is not None and runs.heads is not None
    stored = runs.omega[runs.offsets[full] : runs.offsets[full + 1]]
    factor0, factor1 = PI[0], PI[0] * (1 - LAM[0]) * PI[1]
    assert np.allclose(
        stored, [1 / (factor0 * 0.8), 1 / (factor1 * 0.7), 1 / (factor1 * 0.7 * 0.75)]
    )
    heads = runs.heads[(runs.heads >= runs.offsets[full]) & (runs.heads < runs.offsets[full + 1])]
    before = runs.head_before[np.isin(runs.heads, heads)]
    assert heads.tolist() == [runs.offsets[full], runs.offsets[full] + 1]
    assert np.allclose(before, [1 / factor0, 1 / factor1])


def test_the_redraw_has_the_law_of_independent_step_labels() -> None:
    """One unit with two decision steps and three censoring steps in one group: the drawn
    statistic takes the Poisson-binomial law of independent labels."""
    paths = [p for p in _paths() if p["segments"] and p["segments"][-1][1] == 9.0]
    runs = _record(paths)
    steps = _expected_steps(paths[0])
    variance_total = sum(b * (a - b) for b, a, _, _ in steps)
    group_of = np.where(np.arange(STEP_BINS) >= 0, 0, -1)
    decision_group = np.zeros(runs.decision_unit.size, dtype=np.int64)
    draws = 40_000
    drawn = wc._redraws(
        runs,
        group_of,
        decision_group,
        np.array([variance_total]),
        draws,
        np.random.default_rng(3),
        True,
    )
    exact: dict[float, float] = {}
    for labels in itertools.product((0, 1), repeat=len(steps)):
        pairs = list(zip(steps, labels, strict=True))
        moment = sum(d * a - b for (b, a, _, _), d in pairs)
        p = float(np.prod([b / a if d else 1 - b / a for (b, a, _, _), d in pairs]))
        key = round(moment**2 / variance_total, 9)
        exact[key] = exact.get(key, 0.0) + p
    values = np.round(drawn, 9)
    keys = sorted(exact)
    observed = np.array([np.sum(values == key) for key in keys])
    assert observed.sum() == draws
    expected = np.array([exact[key] for key in keys]) * draws
    big = expected >= 5
    chi_square = float(np.sum((observed[big] - expected[big]) ** 2 / expected[big]))
    assert stats.chi2.sf(chi_square, int(big.sum()) - 1) > 1e-3


def test_a_longitudinal_fit_reads_its_visit_and_cumulative_members() -> None:
    from tests.unit._capability_sweep_support import fit_continuous_longitudinal

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_continuous_longitudinal()
        reading = inverse_weight_calibration(result)
    names = [test.name for test in reading.tests]
    for regime in result.record.regimes:
        assert f"treatment[{regime}, visit 0]" in names
        assert f"cumulative[{regime}]" in names
    assert reading.evaluation == "in_sample"
    assert not any(test.tested for test in reading.tests)
    cumulative = next(t for t in reading.tests if t.name.startswith("cumulative["))
    assert cumulative.reference == "redraw" and cumulative.df > 0
    few = [t for t in reading.tests if t.omission and "fewer than" in t.omission]
    assert few, "the late visits have fewer than the visit models' minimum"


@pytest.mark.parametrize(
    ("form", "reference", "note"),
    [
        ("endpoint", "endpoint_redraw", "IW_ENDPOINT"),
        ("chi_square", "chi_square_large", "IW_ABOVE_CAP_CHI_SQUARE"),
        ("no_p_value", None, "IW_ABOVE_CAP_NUMBERS"),
    ],
)
def test_above_the_cap_the_member_uses_the_declared_form(
    monkeypatch: Any, form: str, reference: str | None, note: str
) -> None:
    """One regime's runs without stored step weights read by the module's above-cap form."""
    from dataclasses import replace
    from types import SimpleNamespace

    from cleverly.validation import _weight_survival as ws
    from tests.unit._capability_sweep_support import fit_continuous_longitudinal

    monkeypatch.setattr(wc, "ABOVE_CAP_FORM", form)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = fit_continuous_longitudinal()
    first, *rest = result.record.step_runs
    runs = (replace(first, omega=None, offsets=None), *rest)
    stand_in = SimpleNamespace(
        record=replace(result.record, step_runs=runs),
        n=result.n,
        backend=None,
        estimator=SimpleNamespace(random_state=0),
    )
    reading = wc.cl_weight_reading(stand_in, slopes=0, seed=0)
    label = result.record.regimes[0]
    cumulative = next(t for t in reading.tests if t.name == f"cumulative[{label}]")
    assert cumulative.reference == reference
    missing = cumulative.p_value is None or np.isnan(cumulative.p_value)
    assert missing == (reference is None)
    assert sum(n.startswith(getattr(ws, note)) for n in reading.cannot_show) == 1
    if len(runs) > 1:
        other = next(
            t for t in reading.tests if t.name == f"cumulative[{result.record.regimes[1]}]"
        )
        assert other.reference == "redraw"


def test_the_engine_leaves_out_the_step_at_the_last_target_time() -> None:
    """Follow-up ends at day 16, the last target time: every unit still at risk is censored
    there (hazard near one), and no regime's cumulative member holds that step."""
    from cleverly.survival import ContinuousLongitudinalTMLE, CoxHazard
    from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct

    cox = [CoxHazard("main")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ContinuousLongitudinalTMLE(
            [8.0, 16.0],
            regimens={"always": 1, "never": 0},
            reference="never",
            cross_fit=False,
            hazard_library=cox,
            visit_library=cox,
            censoring_library=cox,
            random_state=0,
        ).fit(simulate_ct(300, 3, end=16.0), **CT_COLUMNS)
    for runs in result.record.step_runs:
        assert runs.max_hazard < 0.5


def test_the_runs_bin_within_each_fold() -> None:
    """Eight covariate cells whose two folds' fitted treatment probability and censoring hazard
    differ slightly: with the folds every cell's units fall in the same bins in both folds;
    pooled edges (the mutation) split every cell by fold."""
    n = 4000
    cell = (np.arange(n) // 2) % 8
    fold = np.arange(n) % 2
    shift = np.where(fold == 0, 1.0, -1.0)
    units = np.arange(n)
    pi = 0.3 + 0.05 * cell + 0.004 * shift
    jumps = np.repeat((0.05 + 0.02 * cell - 0.003 * shift)[:, None], GRID.size, axis=1)

    def record(folds: Any) -> Any:
        recorder = RunRecorder(n, GRID, 1e-9, np.inf, fold=folds)
        go = recorder.decisions(units, 0, np.ones(n), pi, np.ones(n, bool), np.ones(n, bool))
        segment = (units, np.zeros(n), np.full(n, np.inf), np.full(n, -1), pi, go, jumps)
        recorder.censoring(*segment)
        recorder.set_edges()
        recorder.censoring(*segment)
        return recorder.build()

    def split(runs: Any) -> list[int]:
        return [c for c in range(8) if len({tuple(r) for r in runs.count[cell == c]}) > 1]

    within, pooled = record(fold), record(None)
    assert within.edges.shape == (2, STEP_BINS - 1)
    np.testing.assert_array_equal(within.fold, fold)
    assert split(within) == []
    assert pooled.edges.shape == (1, STEP_BINS - 1)
    assert split(pooled) == list(range(8))


def test_a_cross_fitted_fit_cuts_its_groups_within_folds(monkeypatch: pytest.MonkeyPatch) -> None:
    """The engine hands each regime's recorder the units' folds, and the visit members key
    their bins within them."""
    from cleverly.survival import ContinuousLongitudinalTMLE, CoxHazard
    from cleverly.validation import _weight_calibration as iw
    from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct

    cox = [CoxHazard("main")]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = ContinuousLongitudinalTMLE(
            [8.0, 16.0],
            regimens={"always": 1, "never": 0},
            reference="never",
            cross_fit=True,
            n_folds=2,
            hazard_library=cox,
            visit_library=cox,
            censoring_library=cox,
            random_state=0,
        ).fit(simulate_ct(400, 3), **CT_COLUMNS)
    for runs in result.record.step_runs:
        assert runs.edges.shape[0] == 2
        assert set(np.unique(runs.fold)) == {0, 1}
    seen: list[bool] = []
    original = iw.fold_key

    def spy(value: Any, fold: Any) -> Any:
        seen.append(fold is not None)
        return original(value, fold)

    monkeypatch.setattr(iw, "fold_key", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reading = inverse_weight_calibration(result)
    assert reading.evaluation != "in_sample"
    assert seen and all(seen)
