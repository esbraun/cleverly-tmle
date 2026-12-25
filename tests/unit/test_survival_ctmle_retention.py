"""What ``SurvivalCTMLE``'s selection keeps in memory, and that keeping less changes nothing.

The search scores a pass of moves as trials, builds the best one's position, and keeps a
position's row arrays only while the path can read them again: the latest accepted one and the
best of the pass in progress.  A position the rule accepts that its pass did not keep is built
then.  These checks
compare the shipped path, byte for byte, with a reference that keeps every position (the path
as it was before the retention change), bound the live positions of a whole fit, and pin the
work counts the selection record reports.
"""

from __future__ import annotations

import dataclasses
import inspect
import itertools
import textwrap
import warnings
import weakref
from typing import Any

import numpy as np
import pytest

from cleverly.exceptions import ConvergenceWarning
from cleverly.longitudinal import LongitudinalData
from cleverly.longitudinal import collaborative as module
from tests.unit.test_survival_ctmle import Pick, _frame, _instrument, _plan, _selector


def _reference_path(
    selector: module._HazardSelector, plan: Any, horizon: int, branch: str, train: Any
) -> list[module._Position]:
    """The path that caches every scored position, as the selector did before it kept less."""
    weights = selector.data.weights * (1.0 if train is None else train.astype(float))
    cache: dict[Any, module._Position] = {}
    accepted_at: dict[Any, module._Position] = {}
    starts = {0: selector.start}

    def score(accepted: Any, move: Any, n_steps: int) -> float:
        if accepted and accepted not in accepted_at:
            accepted_at[accepted] = cache[(accepted[:-1], accepted[-1], n_steps)]
        if n_steps not in starts:
            current = accepted_at[accepted] if accepted else cache[((), None, 0)]
            starts[n_steps] = current.state
        key = (accepted, move, n_steps)
        if key not in cache:
            chosen: tuple[set[str], set[str]] = (set(), set())
            for mechanism, name in (*accepted, *(() if move is None else (move,))):
                chosen[0 if mechanism == "g1" else 1].add(name)
            terms = (selector._ordered(0, chosen[0]), selector._ordered(1, chosen[1]))
            cache[key] = selector.position(
                plan, branch, train, terms, move, starts[n_steps], horizon, weights, n_steps
            )
        return cache[key].risk

    rule = module.greedy_rule(selector.pools, score)
    moves = [move for move, _ in rule[1:] if move is not None]
    return [cache[((), None, 0)]] + [
        cache[(tuple(moves[:index]), move, n_steps)]
        for index, (move, n_steps) in enumerate(rule[1:])
    ]


def _arrays(position: module._Position) -> list[tuple[str, np.ndarray]]:
    """Every row array a position holds, named."""
    out = []
    for owner, value in (
        ("state", position.state),
        ("inputs", position.inputs),
        ("candidate", position.candidate),
    ):
        for field in dataclasses.fields(value):
            item = getattr(value, field.name)
            items = item if isinstance(item, tuple) else (item,)
            for index, part in enumerate(items):
                if isinstance(part, np.ndarray):
                    out.append((f"{owner}.{field.name}[{index}]", part))
    return out


def _assert_same_path(shipped: list[module._Position], reference: list[module._Position]) -> None:
    assert [(p.move, p.n_steps) for p in shipped] == [(p.move, p.n_steps) for p in reference]
    for left, right in zip(shipped, reference, strict=True):
        assert (left.loss, left.penalty, left.clipped) == (right.loss, right.penalty, right.clipped)
        assert (left.record.converged, left.record.n_iter) == (
            right.record.converged,
            right.record.n_iter,
        )
        named = _arrays(right)
        assert [name for name, _ in _arrays(left)] == [name for name, _ in named]
        for (name, a), (_, b) in zip(_arrays(left), named, strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape, name
            assert a.tobytes() == b.tobytes(), name


@pytest.fixture(scope="module")
def instrument() -> LongitudinalData:
    return _instrument()


def _fold_train(selector: module._HazardSelector, fold: int) -> np.ndarray:
    fit_rows, _ = list(selector.selection)[fold - 1]
    train = np.zeros(selector.data.n, dtype=bool)
    train[fit_rows] = True
    return train


# ------------------------------------------------------------- the path equals the reference


@pytest.mark.parametrize(("horizon", "branch"), [(1, "full"), (2, "full"), (2, "cv2")])
def test_the_path_equals_the_path_that_keeps_every_position(
    instrument: LongitudinalData, horizon: int, branch: str
) -> None:
    selector = _selector(instrument, Pick((4,), 5))
    plan = _plan(selector, "a1")
    train = None if branch == "full" else _fold_train(selector, int(branch[2:]))
    shipped = selector.path(plan, horizon, branch, train)
    reference = _reference_path(selector, plan, horizon, branch, train)
    _assert_same_path(shipped, reference)
    assert selector.counts[("a1", horizon, branch)].rebuilt == 0


def test_the_witness_law_ties_and_restarts(
    instrument: LongitudinalData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Horizon 1 scores several moves of one pass at its minimum risk, and the search restarts:
    the shipped rule takes the first move of a tie, so the retention must keep it."""
    passes: dict[Any, list[float]] = {}
    rule = module.greedy_rule

    def recording(pools: Any, score: Any) -> Any:
        def scored(accepted: Any, move: Any, n_steps: int) -> float:
            risk = score(accepted, move, n_steps)
            if move is not None:
                passes.setdefault((accepted, n_steps), []).append(risk)
            return risk

        return rule(pools, scored)

    monkeypatch.setattr(module, "greedy_rule", recording)
    selector = _selector(instrument, Pick((4,), 5))
    plan = _plan(selector, "a1")
    path = selector.path(plan, 1, "full", None)
    ties = [r for r in passes.values() if r.count(min(r, key=module._finite)) > 1]
    assert ties, "the law needs an exact tie at the minimum of one pass"
    assert any(p.n_steps > 0 for p in path), "the law needs a restart"


_SOURCES = {
    "path": textwrap.dedent(inspect.getsource(module._HazardSelector.path)),
    "greedy_rule": textwrap.dedent(inspect.getsource(module.greedy_rule)),
}


def _mutated(name: str, old: str, new: str) -> Any:
    """The shipped ``name`` with one edit to its source, compiled in the module's namespace."""
    source = _SOURCES[name]
    assert source.count(old) == 1, old
    namespace = dict(vars(module))
    exec(compile(source.replace(old, new), module.__file__, "exec"), namespace)
    return namespace[name]


def test_a_retention_that_keeps_the_last_of_a_tie_rebuilds(
    instrument: LongitudinalData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mutation keeps the last minimum of a pass.  The path still equals the reference,
    because the position the rule accepts is built then, but the rebuild count catches it."""
    old = "winner = keys[int(np.argmin([_finite(risks[key]) for key in keys]))]"
    new = "winner = keys[-1 - int(np.argmin([_finite(risks[key]) for key in keys[::-1]]))]"
    path = _mutated("path", old, new)
    monkeypatch.setattr(module._HazardSelector, "path", path)
    selector = _selector(instrument, Pick((4,), 5))
    plan = _plan(selector, "a1")
    _assert_same_path(
        selector.path(plan, 1, "full", None), _reference_path(selector, plan, 1, "full", None)
    )
    assert selector.counts[("a1", 1, "full")].rebuilt > 0
    # The unmutated source compiled the same way keeps the first, so the edit is what fails.
    monkeypatch.setattr(module._HazardSelector, "path", _mutated("path", old, old))
    selector = _selector(instrument, Pick((4,), 5))
    selector.path(plan, 1, "full", None)
    assert selector.counts[("a1", 1, "full")].rebuilt == 0


def test_a_rule_the_retention_does_not_follow_gets_rebuilt_positions(
    instrument: LongitudinalData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rule that sends ties to the last minimum accepts positions its passes did not keep,
    restarted ones among them; each one built then equals the reference's by bytes."""
    last = _mutated(
        "greedy_rule",
        "best = int(np.argmin(risks))",
        "best = len(risks) - 1 - int(np.argmin(risks[::-1]))",
    )
    monkeypatch.setattr(module, "greedy_rule", last)
    selector = _selector(instrument, Pick((4,), 5))
    plan = _plan(selector, "a1")
    built: list[tuple[Any, int]] = []
    position = selector.position

    def spy(*args: Any) -> Any:
        built.append((args[3], args[8]))
        return position(*args)

    monkeypatch.setattr(selector, "position", spy)
    shipped = selector.path(plan, 1, "full", None)
    monkeypatch.setattr(selector, "position", position)
    reference = _reference_path(selector, plan, 1, "full", None)
    _assert_same_path(shipped, reference)
    run = selector.counts[("a1", 1, "full")]
    assert run.rebuilt > 0 and run.full == len(built)
    # A pass builds its best position alone, so an accepted position built right after a
    # position of the same size that was not accepted is one its pass had not kept.
    accepted = {((p.candidate.g1_terms, p.candidate.g2_terms), p.n_steps) for p in shipped}

    def size(key: Any) -> tuple[int, int]:
        (g1, g2), n_steps = key
        return len(g1) + len(g2), n_steps

    late = [
        (before, key)
        for before, key in itertools.pairwise(built)
        if key in accepted and before not in accepted and size(before) == size(key)
    ]
    assert len(late) == run.rebuilt
    assert any(n_steps > 0 for _, (_, n_steps) in late), "no restarted position was built late"


# ---------------------------------------------------------------- what a whole fit keeps


def _live_positions(selector: module._HazardSelector, monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Record the live position count after every position the selector builds."""
    live: list[weakref.ref[module._Position]] = []
    counts: list[int] = []
    position = selector.position

    def tracked(*args: Any) -> Any:
        out = position(*args)
        live.append(weakref.ref(out))
        counts.append(sum(ref() is not None for ref in live))
        return out

    monkeypatch.setattr(selector, "position", tracked)
    return counts


def test_a_fit_keeps_at_most_the_positions_its_path_can_read(
    instrument: LongitudinalData, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound does not grow with the covariates: the latest accepted position (the first
    one before any move), the pass best, the one being built, the full path's chosen position,
    and one chosen position per finished (arm, horizon).  The reference path, which keeps every
    scored position, exceeds it on the same fit."""
    horizons = [1, 2]
    keys = 2 * len(horizons)
    bound = 1 + 1 + 1 + 1 + (keys - 1)
    selector = _selector(instrument, Pick((4,), 5))
    counts = _live_positions(selector, monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module.run_selection(selector, horizons)
    assert max(counts) <= bound
    assert all(run.rebuilt == 0 for run in selector.counts.values())
    # The reference keeps every position of a path.
    reference = _selector(instrument, Pick((4,), 5))

    def keep_all(plan: Any, horizon: int, branch: str, train: Any, visit: Any = None) -> Any:
        out = _reference_path(reference, plan, horizon, branch, train)
        reference.counts[(plan.label, int(horizon), branch)] = module._PathCounts(0, 0, 0)
        for index, position in enumerate(out):
            if visit is not None:
                visit(index, position)
        return out

    monkeypatch.setattr(reference, "path", keep_all)
    counts = _live_positions(reference, monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        module.run_selection(reference, horizons)
    assert max(counts) > 2 * bound


@pytest.mark.parametrize("branch", ["full", "cv2"])
def test_the_mechanism_cache_holds_fits_not_rows(instrument: LongitudinalData, branch: str) -> None:
    """No prediction is kept, and every term set's fits share their branch's row masks, so the
    caches' row-sized memory does not grow with the term sets tried."""
    selector = _selector(instrument, Pick((4,), 5))
    plan = _plan(selector, "a1")
    train = None if branch == "full" else _fold_train(selector, int(branch[2:]))
    selector.path(plan, 2, branch, train)
    mechanisms = selector.mechanisms
    assert len(mechanisms._g1) > 1 and len(mechanisms._g2) > 1
    caches: list[Any] = [*mechanisms._g1.values(), *mechanisms._g2.values()]
    masks: set[int] = set()
    for cached in caches:
        for part in cached.parts:
            # The predicted-row mask is the only row-sized member.
            rows = [x for x in part if isinstance(x, np.ndarray) and x.size >= instrument.n]
            assert len(rows) == 1 and rows[0].dtype == bool
            assert not rows[0].flags.writeable
            masks.add(id(rows[0]))
    assert len(masks) == len(mechanisms._splits(branch, train))
    assert not hasattr(mechanisms, "_pairs")


# --------------------------------------------------------------------------- the counts


def test_the_record_counts_the_solves_and_candidates_of_each_path(
    instrument: LongitudinalData, monkeypatch: pytest.MonkeyPatch
) -> None:
    selector = _selector(instrument, Pick((4,), 5))
    plan = _plan(selector, "a1")
    built: list[Any] = []
    scored: list[Any] = []
    position, score = selector.position, module._Trials.score

    def spy(*args: Any) -> Any:
        built.append((args[3], args[4], args[8]))
        return position(*args)

    def trial(self: Any, terms: Any) -> Any:
        scored.append(terms)
        return score(self, terms)

    monkeypatch.setattr(selector, "position", spy)
    monkeypatch.setattr(module._Trials, "score", trial)
    path = selector.path(plan, 2, "full", None)
    run = selector.counts[("a1", 2, "full")]
    # The first position is not a trial; every other one built is the best of a pass.
    assert run.solves == 1 + len(scored) > len(path)
    assert run.candidates == len({((), ()), *scored})
    assert run.full == len(built) == len(set(built)) < run.solves
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, records, _ = module.run_selection(selector, [2])
    record = records[("a1", 2)]
    assert (
        len(record.target_solves) == len(record.candidate_pairs) == 1 + selector.selection.n_folds
    )
    assert record.target_solves[0] == run.solves
    solves = f"{sum(record.target_solves)}, {record.target_solves[0]} on full data"
    assert record.summary().facts["Solves"] == solves


def test_a_missing_path_count_is_an_error(instrument: LongitudinalData) -> None:
    selector = _selector(instrument, Pick((4,), 5))
    selector.cross_validate = lambda plan, horizon: (np.zeros(10), ())  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="no path count for a1 at 2"):
        module.run_selection(selector, [2])


def test_regimens_on_one_arm_count_its_unconverged_fits_once_each() -> None:
    """Two regimens on one arm reuse its search, and the warning counts the arm's unconverged
    candidate fits for each regimen, as before the search kept less."""
    frame = _frame(
        1200,
        19,
        3,
        lambda w: 40.0 * w[:, 2],
        lambda w, a, k: -0.6 + 0.5 * w[:, 0] - 0.5 * a,
        lambda w, a, k: -2.0 + 0.4 * w[:, 1],
    )
    from tests.unit.test_survival_ctmle import _data

    data = _data(frame)
    counts = []
    for regimens in ({"a1": 1, "a0": 0}, {"a1": 1, "b1": 1, "a0": 0}):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            module.SurvivalCTMLE(
                regimens,
                reference="a0",
                outcome_learner=Pick((0, 3), 4),
                selection_folds=3,
                random_state=0,
            ).fit(data)
        text = [
            str(w.message)
            for w in caught
            if issubclass(w.category, ConvergenceWarning)
            and "candidate mechanism" in str(w.message)
        ]
        counts.append(int(text[0].split()[0]))
    assert 0 < counts[0] < counts[1]


def test_regimens_on_one_arm_read_the_score_of_the_walk_they_share() -> None:
    """Two regimens on one arm share one targeting record, filed under the regimen that ran it;
    the other regimen's score row reads those targets (X182-F10: the label reads the report
    inside ``fit``, so a missing row would stop the fit)."""
    frame = _frame(
        600,
        19,
        3,
        lambda w: 40.0 * w[:, 2],
        lambda w, a, k: -0.6 + 0.5 * w[:, 0] - 0.5 * a,
        lambda w, a, k: -2.0 + 0.4 * w[:, 1],
    )
    from tests.unit.test_survival_ctmle import _data

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = module.SurvivalCTMLE(
            {"a1": 1, "b1": 1, "a0": 0},
            reference="a0",
            outcome_learner=Pick((0, 3), 4),
            selection_folds=3,
            random_state=0,
        ).fit(_data(frame))
    rows = result.diagnostics.score_equations().rows

    def scores(regimen: str) -> list[tuple[Any, float]]:
        return [(r.horizon, r.relative_score) for r in rows if r.regimen == regimen]

    assert scores("b1") and scores("b1") == scores("a1")


# ------------------------------------------------- the mechanisms equal the cached predictions


def _reference_treatment(m: module._Mechanisms, branch: str, train: Any, terms: Any) -> Any:
    """``_Mechanisms.treatment`` as it was when it cached row predictions."""
    data = m.data
    target = (m.observed == 1).astype(float)
    columns = [m.covariates.index(name) for name in terms]
    design = np.asarray(data.baseline[:, columns], dtype=float).reshape(data.n, len(columns))
    p = np.empty(data.n)
    converged, dropped = True, 0
    for _, fit_rows, predict in m._splits(branch, train):
        w = data.weights[fit_rows]
        if not terms:
            p[predict] = float(np.sum(w * target[fit_rows]) / np.sum(w))
            continue
        fit = module._logistic(design[fit_rows], target[fit_rows], w)
        converged = converged and fit.converged
        dropped = max(dropped, int(np.count_nonzero(~fit.active[1:])))
        p[predict] = module._predict(fit, design[predict])
    return np.column_stack([1.0 - p, p]), converged, dropped


def _reference_retention(m: module._Mechanisms, branch: str, train: Any, terms: Any) -> Any:
    """``_Mechanisms.retention`` as it was when it cached row predictions."""
    data = m.data
    retention = np.ones((data.n, data.n_times, m.n_levels))
    converged, dropped = True, 0
    held: list[tuple[int, int, str]] = []
    for fold, fit_rows, predict in m._splits(branch, train):
        fitted: list[int] = []
        for k in range(data.n_times):
            rows = m.eligible[:, k] & fit_rows
            if not rows.any() or not m.censored[rows, k].any():
                held.append((fold, k + 1, module.NO_CENSORING))
            elif bool(np.all(m.censored[rows, k])):
                held.append((fold, k + 1, module.ALL_CENSORED))
                retention[predict, k, :] = module._HELD_RETENTION
            else:
                fitted.append(k)
        if not fitted:
            continue
        design_rows, target, weights = [], [], []
        for k in fitted:
            members = np.flatnonzero(m.eligible[:, k] & fit_rows)
            design_rows.append(m._g2_design(members, k, fitted, terms, None))
            target.append(m.censored[members, k].astype(float))
            weights.append(data.weights[members])
        fit = module._logistic(
            np.vstack(design_rows), np.concatenate(target), np.concatenate(weights)
        )
        converged = converged and fit.converged
        dropped = max(dropped, int(np.count_nonzero(~fit.active[len(fitted) :])))
        index = np.flatnonzero(predict)
        for k in fitted:
            for level in range(m.n_levels):
                at = None if m.evaluate_at_observed else level
                hazard = module._predict(fit, m._g2_design(index, k, fitted, terms, at))
                retention[index, k, level] = 1.0 - hazard
    return retention, converged, dropped, tuple(held)


def _heavy() -> LongitudinalData:
    from tests.unit.test_survival_ctmle import _heavy_censoring

    return _heavy_censoring()


@pytest.mark.parametrize("at_observed", [False, True])
def test_the_mechanisms_rebuilt_from_cached_fits_equal_the_cached_predictions(
    at_observed: bool,
) -> None:
    """Every branch, including a training mask whose rows at risk at the last node are all
    censored there, so that node is held at the all-censored retention; and the full-set
    check's mutation hook, which evaluates censoring at the observed treatment."""
    data = _heavy()
    selector = _selector(data, Pick((0, 1, 3, 4), 5))
    m = selector.mechanisms
    m.evaluate_at_observed = at_observed
    last = data.n_times - 1
    eligible = m.eligible[:, last]
    all_censored = ~eligible | m.censored[:, last]
    trains: list[tuple[str, Any]] = [("full", None), ("cv1", _fold_train(selector, 1))]
    trains.append(("crafted", all_censored))
    seen_all_censored = False
    worst = 0.0
    for branch, train in trains:
        for g1 in ((), ("W1",), ("W1", "W3")):
            got = m.treatment(branch, train, g1)
            want = _reference_treatment(m, branch, train, g1)
            assert got.probabilities.tobytes() == want[0].tobytes()
            assert (got.converged, got.dropped) == want[1:]
            # A second call rebuilds from the cached fits and is the same.
            assert m.treatment(branch, train, g1).probabilities.tobytes() == want[0].tobytes()
        for g2 in ((), ("A",), ("A", "W3"), ("W1", "W2", "W3")):
            kept = m.retention(branch, train, g2)
            expected = _reference_retention(m, branch, train, g2)
            # The reference solves the stacked design in one piece; the engine streams it in
            # row blocks (X169-F2), so the two Newton solves agree to rounding, not to the bit.
            np.testing.assert_allclose(kept.retention, expected[0], rtol=0, atol=1e-11)
            assert (kept.converged, kept.dropped, kept.held) == expected[1:]
            # A second call rebuilds from the cached fits and is the same to the bit.
            again = m.retention(branch, train, g2).retention
            assert again.tobytes() == kept.retention.tobytes()
            worst = max(worst, float(np.max(np.abs(kept.retention - expected[0]))))
            seen_all_censored |= any(kind == module.ALL_CENSORED for _, _, kind in kept.held)
    assert seen_all_censored, "the crafted mask must hold a node at the all-censored retention"
    assert worst < 1e-11
