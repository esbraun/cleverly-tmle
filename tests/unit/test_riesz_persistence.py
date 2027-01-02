"""Saving and loading a Riesz result, and its post-load validity check (plan 4.3 T-PROV, 4.5 T-PERSIST).

A round trip keeps every stored artifact bit for bit: each stage record, the direct
representer's coefficients and dictionaries, the estimates and curves, and a cached
assessment. The check that :func:`cleverly.load` runs after unpickling refuses an artifact
whose stage tree lost ``alpha_star``, a row set, a component or a product, holds its stages out
of order, records another storage order, carries a score or curve its arrays do not give, or
holds a type outside the checked set. Each refusal is a mutation of a real fit's artifact, so
a check that stopped reading its field would let the mutated file load and fail here.
"""

from __future__ import annotations

import dataclasses
import types
import warnings
from collections.abc import Callable
from functools import cache
from typing import Any

import numpy as np
import pytest

from cleverly import ATE
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CleverlyError
from cleverly.riesz import AnalyticRepresenter, RieszResult, RieszStageFit
from cleverly.riesz.persistence import stage_groups, validate_loaded
from tests.unit import test_riesz_direct as direct
from tests.unit import test_riesz_longitudinal as longitudinal
from tests.unit import test_riesz_mar as mar
from tests.unit import test_riesz_parity as parity

# ------------------------------------------------------------------ the fits


@cache
def _point(kind: str) -> Any:
    frame = direct._arm_law(500, 3)[0]
    if kind == "analytic":
        return direct._fit(
            frame,
            representer=AnalyticRepresenter(),
            treatment_learner=direct.LogisticRegression(max_iter=1000),
        )
    if kind == "direct":
        return direct._fit(frame)
    if kind == "repeats":
        return direct._fit(frame, repeats=2)
    if kind == "mar-analytic":
        return mar._pair(mar._study().identify(ATE()))[0]
    if kind == "mar-direct":
        return mar._direct_ate()
    if kind == "mtp-analytic":
        return parity._pair(parity._dose_effect(), **parity._learners(), n_folds=4)[0]
    if kind == "mtp-direct":
        return direct._dose_fit(direct._pieces(direct._mapped(-10.0, 10.0)), direct.DOSE_SUPPORT)
    raise AssertionError(kind)


@cache
def _regimen(kind: str) -> Any:
    if kind == "direct":
        return longitudinal._direct()
    if kind == "weighted":
        return longitudinal._pair("static")[1]
    return longitudinal._covariate_pair()[1]


POINT = (
    "analytic",
    "direct",
    "repeats",
    "mar-analytic",
    "mar-direct",
    "mtp-analytic",
    "mtp-direct",
)
REGIMEN = ("direct", "weighted", "covariate")


def _round_trip(result: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return loads(dumps(result))


def _assert_same(left: Any, right: Any, path: str = "") -> None:
    """Every field of two stored trees is equal, arrays bit for bit."""
    if isinstance(left, np.ndarray):
        assert isinstance(right, np.ndarray), path
        assert left.dtype == right.dtype and left.shape == right.shape, path
        assert np.array_equal(left, right, equal_nan=left.dtype.kind == "f"), path
        return
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        assert type(left) is type(right), path
        for item in dataclasses.fields(left):
            _assert_same(getattr(left, item.name), getattr(right, item.name), f"{path}.{item.name}")
        return
    if isinstance(left, (tuple, list)):
        assert len(left) == len(right), path
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            _assert_same(a, b, f"{path}[{index}]")
        return
    if isinstance(left, dict):
        assert left.keys() == right.keys(), path
        for key in left:
            _assert_same(left[key], right[key], f"{path}[{key!r}]")
        return
    if isinstance(left, float) and np.isnan(left):
        assert isinstance(right, float) and np.isnan(right), path
        return
    assert left == right, path


def _stages(result: Any) -> tuple[RieszStageFit, ...]:
    return tuple(stage for group in stage_groups(result) for stage in group.stages)


# ------------------------------------------------------------------ T-PERSIST round trip


@pytest.mark.parametrize("kind", POINT)
def test_a_point_round_trip_keeps_every_artifact(kind: str) -> None:
    result = _point(kind)
    result.diagnostics.score_equations()
    loaded = _round_trip(result)
    assert isinstance(loaded, RieszResult)
    _assert_same(result.stacks, loaded.stacks, "stacks")
    for name, estimate in result.estimates.items():
        other = loaded.estimates[name]
        assert estimate.psi == other.psi
        assert np.array_equal(estimate.influence_curve, other.influence_curve)
        assert estimate.std_error == other.std_error or np.isnan(estimate.std_error)
        assert estimate.inference == other.inference
    assert (loaded.strategy, loaded.submodel, loaded.storage) == (
        result.strategy,
        result.submodel,
        result.storage,
    )
    if kind.startswith("mtp"):
        # A policy's maps are functions, which compare by identity across a round trip.
        for name in ("identification", "provider", "protocol"):
            assert getattr(loaded.identified_effect, name) == getattr(
                result.identified_effect, name
            )
        assert type(loaded.identified_effect.estimand) is type(result.identified_effect.estimand)
    else:
        assert loaded.identified_effect == result.identified_effect
    assert loaded.parameter_keys == result.parameter_keys
    assert loaded.config.support_key == result.config.support_key
    assert loaded.fitted_method == "riesz_tmle"
    assert loaded.assessment_cache.keys() == result.assessment_cache.keys()
    assert loaded.assessment_cache.keys()


@pytest.mark.parametrize("kind", REGIMEN)
def test_a_regimen_round_trip_keeps_every_artifact(kind: str) -> None:
    result = _regimen(kind)
    loaded = _round_trip(result)
    for draw, repeat in enumerate(result.repeats):
        for regimen, fit in repeat.fits.items():
            other = loaded.repeats[draw].fits[regimen]
            _assert_same(fit.stages, other.stages, f"{regimen}.stages")
            assert np.array_equal(fit.influence_curve_scaled, other.influence_curve_scaled)
            assert (fit.strategy, fit.submodel) == (other.strategy, other.submodel)
    for name in result:
        assert result[name].psi == loaded[name].psi
        assert np.array_equal(result[name].influence_curve, loaded[name].influence_curve)


# ------------------------------------------------------------------ T-PROV


def test_the_stored_direct_representer_reproduces_its_arrays_after_a_load() -> None:
    loaded = _round_trip(_point("direct"))
    for stage in loaded.stacks[0]:
        representer = stage.direct
        # The stored coefficients, scales, knots and dictionaries, evaluated afresh.
        assert np.array_equal(representer.evaluate(stage.level), stage.alpha)
        assert np.array_equal(representer.evaluate(stage.level, stage.level), stage.alpha_star)
    replay = loaded.replayability
    assert replay.summarize_existing_artifacts
    assert not replay.evaluate_stored_representer


# ------------------------------------------------------------------ T-PERSIST refusals


def _with_stage(result: Any, change: Callable[[RieszStageFit], RieszStageFit]) -> Any:
    """``result`` with ``change`` applied to its first stored stage record."""
    if isinstance(result, RieszResult):
        first, *rest = result.stacks[0]
        return dataclasses.replace(result, stacks=((change(first), *rest), *result.stacks[1:]))
    return _with_fit(result, lambda fit: dataclasses.replace(fit, stages=_first(fit, change)))


def _first(fit: Any, change: Callable[[RieszStageFit], RieszStageFit]) -> tuple[Any, ...]:
    first, *rest = fit.stages
    return (change(first), *rest)


def _with_fit(result: Any, change: Callable[[Any], Any]) -> Any:
    repeat = result._repeats[0]
    regimen, fit = next(iter(repeat.fits.items()))
    fits = {**repeat.fits, regimen: change(fit)}
    repeats = (dataclasses.replace(repeat, fits=fits), *result._repeats[1:])
    return dataclasses.replace(result, _repeats=repeats)


def _refused(result: Any, match: str) -> None:
    blob = dumps(result)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(CleverlyError, match=match):
            loads(blob)


def test_the_unmutated_artifacts_pass() -> None:
    for kind in POINT:
        validate_loaded(_point(kind))
    for kind in REGIMEN:
        validate_loaded(_regimen(kind))


POINT_MUTATIONS: dict[str, tuple[Callable[[RieszStageFit], RieszStageFit], str]] = {
    "alpha_star removed": (lambda s: dataclasses.replace(s, alpha_star=None), "alpha_star"),
    "moment rows removed": (lambda s: dataclasses.replace(s, moment_rows=None), "moment_rows"),
    "residual rows removed": (
        lambda s: dataclasses.replace(s, residual_rows=None),
        "residual_rows",
    ),
    "residual row outside the moment rows": (
        lambda s: dataclasses.replace(s, moment_rows=np.zeros_like(s.moment_rows)),
        "outside the moment rows",
    ),
    "observed product removed": (
        lambda s: dataclasses.replace(s, omega_observed=None),
        "omega_observed",
    ),
    "plug-in product removed": (
        lambda s: dataclasses.replace(s, omega_plugin=None),
        "omega_plugin",
    ),
    "observed product changed": (
        lambda s: dataclasses.replace(s, omega_observed=2.0 * s.omega_observed),
        "omega_observed is not alpha",
    ),
    "plug-in product changed": (
        lambda s: dataclasses.replace(s, omega_plugin=2.0 * s.omega_plugin),
        "omega_plugin is not alpha_star",
    ),
    "components removed": (lambda s: dataclasses.replace(s, components=()), "no component"),
    "component dropped": (
        lambda s: dataclasses.replace(s, components=s.components[1:]),
        "components do not multiply",
    ),
    "stage index changed": (lambda s: dataclasses.replace(s, stage=1), "out of order"),
    "paper index changed": (lambda s: dataclasses.replace(s, paper_index=0), "out of order"),
    "score inconsistent": (
        lambda s: dataclasses.replace(s, residual_source=s.residual_source[::-1].copy()),
        "recomputed score",
    ),
    "foreign type": (
        lambda s: dataclasses.replace(s, level=types.SimpleNamespace()),
        "outside the checked set",
    ),
    "object array": (
        lambda s: dataclasses.replace(s, folds=s.folds.astype(object)),
        "outside the checked set",
    ),
    "diagnostics removed": (lambda s: dataclasses.replace(s, diagnostics=None), "diagnostics"),
}


@pytest.mark.parametrize("mutation", list(POINT_MUTATIONS))
def test_a_mutated_point_artifact_is_refused_at_load(mutation: str) -> None:
    change, match = POINT_MUTATIONS[mutation]
    # The missing-outcome analytic fit has two components per stage, so dropping one changes
    # the product; every other mutation reads any stage.
    _refused(_with_stage(_point("mar-analytic"), change), match)


def _with_estimate(result: Any, name: str, **changes: Any) -> Any:
    estimates = {**result.estimates, name: dataclasses.replace(result.estimates[name], **changes)}
    return dataclasses.replace(result, estimates=estimates)


def _with_draw_psi(result: Any, name: str, shift: float) -> Any:
    repeat = result._repeats[0]
    psi = {**repeat.psi, name: repeat.psi[name] + shift}
    return dataclasses.replace(
        result, _repeats=(dataclasses.replace(repeat, psi=psi), *result._repeats[1:])
    )


@pytest.mark.parametrize("kind", ["direct", "mar-analytic", "mtp-direct", "repeats"])
def test_a_stage_plugin_its_estimate_does_not_give_is_refused(kind: str) -> None:
    """review-5 m1: the stage arrays rebuild the stored estimate, not one derived from them.

    A constant targeted plug-in keeps every stage score and the curve-mean identity, which
    both read the stage arrays alone; only the rebuild against the stored estimate sees it.
    """
    result = _point(kind)
    tampered = _with_stage(
        result,
        lambda s: dataclasses.replace(s, targeted_plugin=np.full_like(s.targeted_plugin, 0.9)),
    )
    _refused(tampered, "rebuilt from the stage arrays")


def test_a_stored_estimate_or_curve_the_stages_do_not_give_is_refused() -> None:
    result = _point("direct")
    name = next(iter(result.estimates))
    estimate = result.estimates[name]
    _refused(_with_draw_psi(result, name, 1.0), "rebuilt from the stage arrays")
    _refused(_with_estimate(result, name, psi=estimate.psi + 1.0), "reported estimate differs")
    _refused(
        _with_estimate(result, name, influence_curve=3.0 * np.asarray(estimate.influence_curve)),
        "curve rebuilt from the stage arrays",
    )


def test_another_storage_order_is_refused() -> None:
    _refused(dataclasses.replace(_point("direct"), storage="outermost_first"), "storage")


def test_members_swapped_between_arms_are_refused() -> None:
    result = _point("analytic")
    zero, one = result.stacks[0]
    swapped = (
        dataclasses.replace(zero, components=one.components),
        dataclasses.replace(one, components=zero.components),
    )
    _refused(dataclasses.replace(result, stacks=(swapped,)), "components do not multiply")


def test_a_regimen_fit_with_its_stages_reordered_is_refused() -> None:
    result = _regimen("direct")
    reordered = _with_fit(result, lambda fit: dataclasses.replace(fit, stages=fit.stages[::-1]))
    _refused(reordered, "out of order")


def test_a_regimen_fit_with_the_products_of_two_stages_swapped_is_refused() -> None:
    def swap(fit: Any) -> Any:
        inner, outer = fit.stages[:2]
        return dataclasses.replace(
            fit,
            stages=(
                dataclasses.replace(inner, omega_observed=outer.omega_observed),
                dataclasses.replace(outer, omega_observed=inner.omega_observed),
                *fit.stages[2:],
            ),
        )

    _refused(_with_fit(_regimen("direct"), swap), "omega_observed")


def test_a_regimen_curve_its_stages_do_not_give_is_refused() -> None:
    def shift(fit: Any) -> Any:
        return dataclasses.replace(fit, influence_curve_scaled=fit.influence_curve_scaled + 1e-3)

    _refused(_with_fit(_regimen("covariate"), shift), "recomputed curve")


def test_a_riesz_result_with_no_stage_record_is_refused() -> None:
    _refused(dataclasses.replace(_point("direct"), stacks=()), "no stage record")


def test_a_shipped_result_is_not_read() -> None:
    shipped = parity._pair(parity._study().identify(ATE()), **parity._learners())[1]
    assert not stage_groups(shipped)
    _assert_same(
        shipped.estimates["ate"].influence_curve, _round_trip(shipped)["ate"].influence_curve
    )


# Change detection is a property of the original training support, including after reload.


@pytest.mark.parametrize("declared", [False, True])
def test_support_round_trip_and_mutation(declared: bool) -> None:
    import pickle

    from cleverly.riesz import DirectRiesz

    basis = direct.Linear(["W2"]) if declared else None
    result = direct._fit(
        direct._arm_law(300, 3)[0],
        n_folds=2,
        representer=DirectRiesz(dictionary=basis, penalty=1.25),
    )
    original = result.stacks[0][0].direct

    def restored() -> Any:
        loaded = _round_trip(result)
        assert all(s.direct is loaded.stacks[0][0].direct for s in loaded.stacks[0])
        return loaded.stacks[0][0].direct

    def copied() -> Any:
        return pickle.loads(pickle.dumps(original))

    def check(rep: Any) -> None:
        direct._check_compact(rep)
        source = rep.dictionaries[0].knots.source
        assert source.observed is rep.history.observed
        assert sum(map(len, source.digests)) == 32 * 2
        for d, rows in zip(rep.dictionaries, rep.train_rows, strict=True):
            assert d.knots.source is source and d.knots.rows is rows
            assert len(d.knots.digest) == 32 and not rows.flags.writeable
            expected = np.sort(rep.history.observed[rows, 0])
            d.knots[0][:] = 99
            np.testing.assert_array_equal(d.knots[-2], expected)
            np.testing.assert_array_equal(d.knots[:1][0], expected)
        for member in original.members:
            np.testing.assert_array_equal(rep.evaluate(member.level), member.alpha)
            for state, target in member.at.items():
                np.testing.assert_array_equal(rep.evaluate(member.level, state), target)
        direct._check_compact(rep)

    query = original.history.observed.copy()

    def columns(d: Any) -> Any:
        return d.low_columns(query) if declared else d.evaluate(query)

    train = original.train_rows[0]
    minimum = train[np.argmin(query[train, 0])]
    baseline = columns(original.dictionaries[0])

    def refused(rep: Any) -> None:
        with pytest.raises(
            ValueError, match=r"^Riesz dictionary training data changed after fitting\.$"
        ):
            columns(rep.dictionaries[0])

    for reload in (copied, restored):
        rep = reload()
        check(rep)
        rows = rep.train_rows[0]
        with pytest.raises(ValueError):
            rows[0] = 0
        first = int(np.argmin(query[rows, 0]))
        test = np.flatnonzero(rep.folds == 0)
        other = test[np.argmax(query[test, 0])]
        replacement = rows.copy()
        replacement[first] = other
        d = rep.dictionaries[0]
        eager = dataclasses.replace(
            d, knots=tuple(np.sort(query[replacement, c]) for c in range(2))
        )
        assert not np.array_equal(columns(eager), baseline)
        try:
            rows.flags.writeable = True
        except ValueError:
            assert not rows.flags.writeable
        else:
            rows[first] = other
            refused(rep)

        rep = reload()
        state = next(iter(rep.history.states.values()))
        assert np.shares_memory(state, rep.history.observed)
        if state.flags.writeable:
            state[minimum, 0] = 99
            refused(rep)
        else:
            with pytest.raises(ValueError):
                state[0, 0] = 99

    check(original)
    rows = original.train_rows[0]
    altered = query.copy()
    altered[minimum, 0] = 99
    eager = dataclasses.replace(
        original.dictionaries[0], knots=tuple(np.sort(altered[rows, c]) for c in range(2))
    )
    assert not np.array_equal(columns(eager), baseline)
    # An ordinary write is refused, so this one forces its way through the base array.
    with pytest.raises(ValueError, match="read-only"):
        original.history.observed[minimum, 0] = 99
    original.history.observed.base[minimum, 0] = 99
    for rep in (original, copied(), restored()):
        refused(rep)


# Replay the full numerical fit against pre-compaction, eager training transforms.


_WEIGHTED_STARTS = {"policy-intercept": 1, "policy-prefix": 2}


def _eager_case(case: str) -> tuple[Any, dict[str, Any]]:
    from cleverly.riesz import DirectRiesz

    options: dict[str, Any] = {
        "n_folds": 2,
        "random_state": 5,
        "outcome_learner": direct.LogisticRegression(max_iter=1000),
    }
    if case == "regimen":
        effect = longitudinal._panel_study(600, 4).identify(longitudinal.CONTRAST)
        options.update(
            longitudinal.PANEL_LEARNERS, simultaneous=False, representer=DirectRiesz(penalty=0.5)
        )
    elif case == "missing":
        effect = mar._study().identify(ATE())
        # Exclude the first continuous variable, even though it starts the appendix fit.
        options["representer"] = DirectRiesz(
            dictionary=direct.Sieve(
                direct.Cosine(["W2"], 6, domains={"W2": (-5.0, 5.0)}), {1: 5, 500: 6}
            ),
            tuning="appendix",
        )
    elif case.startswith("policy"):
        policies = [
            direct.Shift(0.5, cap=None, name="up"),
            direct.Shift(-0.2, cap=None, name="down"),
        ]
        weighted = case in _WEIGHTED_STARTS
        design = direct.PointTreatment(
            outcome="Y",
            treatment="D",
            weights="wt" if weighted else None,
            adjustment=("W1", "W2"),
            treatment_kind="continuous",
            treatment_support=direct.DOSE_SUPPORT,
        )
        frame = direct._dose_law(1024 if weighted else 400, 15)
        basis = None
        if weighted:
            frame["wt"] = 10.0 ** np.random.default_rng(23).uniform(-2, 2, len(frame))
            basis = direct.Linear(["D"] if _WEIGHTED_STARTS[case] == 1 else ["W1", "W2", "D"])
        effect = direct.CausalStudy(frame, design=design).identify(
            direct.ModifiedTreatmentPolicy(policies)
        )
        options["representer"] = DirectRiesz(dictionary=basis, tuning="appendix", penalty=0.5)
    else:
        design = direct.PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
        effect = direct.CausalStudy(direct._arm_law(300, 3)[0], design=design).identify(ATE())
    return effect, options


@pytest.mark.parametrize("case", ["arm", "missing", "policy", "regimen", *_WEIGHTED_STARTS])
def test_eager_training_support_reproduces_the_complete_fit(
    case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from collections import Counter
    from functools import wraps

    from cleverly.riesz import _moments, dictionary, min_distance
    from cleverly.riesz import longitudinal as nodes

    monkeypatch.setattr(_moments, "_NO_CACHE", case == "missing")
    width = _WEIGHTED_STARTS.get(case)
    monkeypatch.setattr(_moments, "_BLOCK_ROWS", 257 if width else 61)
    moments = []
    if width:
        accumulate = _moments.FoldMoments.accumulate_members

        def weighted_moments(cls: Any, blocks: Any, weights: Any, *, low: bool) -> Any:
            assert low and np.max(weights) > 1000 * np.min(weights) > 0
            assert blocks.source.history.policy
            # Record the actual inner sums and their individual block contributions.
            # Multiplication by the cell compacts the observed side. The policy
            # intervention has no such multiplication, so its row stride matters.
            low_columns = blocks.low_columns

            def record(i: int) -> Any:
                _, rows = blocks.parts[i]
                assert len(rows) >= 128
                wb = weights[rows]
                starts = low_columns(i)
                for observed, star in starts:
                    assert star.shape == (len(rows), width)
                    moments.append((wb @ star, (observed * wb[:, None]).T @ observed, star.strides))
                return starts

            with monkeypatch.context() as spy:
                spy.setattr(blocks, "low_columns", record)
                sums = accumulate(blocks, weights, low=low)
            for member in sums:
                moments.append((member.low_moment, member.low_gram))
            return sums

        monkeypatch.setattr(
            _moments.FoldMoments, "accumulate_members", classmethod(weighted_moments)
        )
    stage_history = nodes._stage_history

    def with_extremes(data: Any, masks: Any, time: int, label: str) -> Any:
        history = stage_history(data, masks, time, label)
        h = history.observed.copy()
        h[~masks.at_risk(time), 0] = 1e4
        return dataclasses.replace(history, observed=h, states={1.0: h})

    monkeypatch.setattr(nodes, "_stage_history", with_extremes)

    calls = []
    gathers = Counter()
    original_sort = dictionary._sorted_column

    def sorted_column(h: Any, rows: Any, column: int) -> Any:
        gathers[id(rows), column] += 1
        return original_sort(h, rows, column)

    monkeypatch.setattr(dictionary, "_sorted_column", sorted_column)

    def count(target: Any, name: str) -> None:
        method = getattr(target, name)

        @wraps(method)
        def counted(*args: Any, **kwargs: Any) -> Any:
            calls.append(name)
            return method(*args, **kwargs)

        monkeypatch.setattr(target, name, counted)

    count(longitudinal.LinearRegression if case == "regimen" else direct.LogisticRegression, "fit")
    count(min_distance, "coordinate_descent")

    def run() -> tuple[Any, Any]:
        calls.clear()
        gathers.clear()
        effect, options = _eager_case(case)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            plan = effect.planned_fits("riesz_tmle", **options)
            assert not calls and not gathers
            result = effect.estimate("riesz_tmle", **options)
        assert "fit" in calls and "coordinate_descent" in calls
        return result, (
            plan.total_fits,
            plan.min_fits,
            [(r.role, r.fits, r.candidate_fits) for r in plan.rows],
            tuple(calls),
        )

    def eager(dictionaries: Any, history: Any, trains: Any) -> Any:
        return tuple(
            dataclasses.replace(
                d,
                _metadata_only=False,
                knots=tuple(
                    np.sort(history.observed[rows, c])
                    for c, flag in enumerate(d.continuous)
                    if flag
                ),
            )
            for d, rows in zip(dictionaries, trains, strict=True)
        )

    actual, counts = run()
    actual_moments = moments.copy()
    moments.clear()
    expected = Counter()
    for rep in {id(a.direct): a.direct for a in _stages(actual)}.values():
        for d, train in zip(rep.dictionaries, rep.train_rows, strict=True):
            if width:
                if width == 2:
                    expected[id(train), 0] = 1
            elif case == "missing":
                # Declared appendix CV retains just the first ECDF, across all inner solves.
                expected[id(train), 0] = 1
            else:
                for column, continuous in enumerate(d.continuous):
                    if continuous:
                        expected[id(train), column] = 2 + len(rep.members)
    # No unused column is sorted, and no column more often than its passes need.
    assert gathers <= expected
    with monkeypatch.context() as patch:
        for module in (direct.direct_module, nodes):
            patch.setattr(module, "_bind_dictionaries", eager)
        patch.setattr(dictionary.StageDictionary, "_working", lambda self, tuning=None: self)
        reference, eager_counts = run()
    if width:
        assert actual_moments and moments
        _assert_same(actual_moments, moments, "weighted appendix start")
    assert counts == eager_counts
    excluded = False
    for a, b in zip(_stages(actual), _stages(reference), strict=True):
        rep = a.direct
        h = rep.history.observed
        materialized = []
        for f, d in enumerate(rep.dictionaries):
            rows = np.flatnonzero((a.folds != f) & a.moment_rows)
            np.testing.assert_array_equal(rows, rep.train_rows[f])
            assert d.knots.source.observed is h
            materialized.append(dataclasses.replace(d, knots=tuple(d.knots)))
            np.testing.assert_array_equal(d.evaluate(h), b.direct.dictionaries[f].evaluate(h))
            np.testing.assert_array_equal(d.low_columns(h), b.direct.dictionaries[f].low_columns(h))
            if case.startswith("policy"):
                shifted = next(iter(rep.history.states.values()))
                assert not np.array_equal(np.sort(shifted[rows, -1]), d.knots[-1])
            if case == "regimen" and (~a.moment_rows).any():
                excluded = True
                assert h[:, 0].max() == 1e4 and d.knots[0].max() < 1e4
            assert np.any(
                d.low_columns(h)[:, 1]
                != np.searchsorted(np.sort(h[:, 0]), h[:, 0], side="right") / len(h)
            )
        # This compares the entire stage, including every fit (scales, coefficients,
        # grid, loss path and chosen level), all state predictions and diagnostics.
        expanded = dataclasses.replace(rep, dictionaries=tuple(materialized))
        _assert_same(dataclasses.replace(a, direct=expanded), b)
    assert excluded == (case == "regimen")
    assert actual.estimates.keys() == reference.estimates.keys()
    for name, x in actual.estimates.items():
        y = reference.estimates[name]
        assert (x.psi, x.inference) == (y.psi, y.inference)
        np.testing.assert_array_equal(x.influence_curve, y.influence_curve)
        if x.inference == "influence_curve":
            assert x.ci == y.ci


def test_zero_mass_saved_support() -> None:
    frame = direct._arm_law(400, 17)[0]
    frame["wt"] = (np.arange(len(frame)) % 5 != 0).astype(float)
    result = direct._fit(
        frame, design={"weights": "wt"}, representer=direct.DirectRiesz(penalty=0.75)
    )
    loaded = loads(dumps(result))
    stage = loaded.stacks[0][0]
    rep = stage.direct
    np.testing.assert_array_equal(rep.evaluate(stage.level), stage.alpha)
    train = rep.train_rows[0]
    assert np.all(frame.wt.to_numpy()[train] > 0)
    train = train.copy()
    train[0] = 0
    with pytest.raises(ValueError, match="training data changed"):
        _ = dataclasses.replace(rep.dictionaries[0].knots, rows=train)[0]


def test_split_riesz() -> None:
    from tests.unit.test_few_folds import _check_split

    result = _point("repeats")
    for view, raw in zip(result.repeats, result._repeats, strict=True):
        _check_split(view, raw)
