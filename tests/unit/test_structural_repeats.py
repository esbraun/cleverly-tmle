"""Repeated cross-fitting of the structural nested mean model (``repeats=``).

A repeated fit draws ``R`` independent splits into folds, fits the whole estimator on each, and
combines the splits by the median rule of Chernozhukov et al. (2018, equation 3.14):

* the few-fold refusal lifts at :data:`~cleverly.longitudinal.structural._MIN_REPEATS` splits,
  and ``repeats=1`` is the one-split fit bit for bit;
* the reported variance is ``median_r{s_r^2 + (t_r - t~)^2}`` of the per-split records, and a
  mutation that drops the spread term gives a strictly smaller standard error;
* a regimen contrast is the median of the per-split contrasts, which on the fixture differs
  from the difference of the median regimen means;
* a split whose training rows cannot identify a blip, or on which a nuisance learner raises a
  ``DataError``, is redrawn from one pool, up to three draws per requested split, and each split
  records how many draws of each kind it replaced; a check on the full data is never redrawn;
* ``n_jobs`` fits each nuisance regression's folds in worker processes, and the estimates, the
  redraws a learner failure in a worker causes, and the kept learners match the serial fit;
* every caller that reads the splits supports the repeated fit or refuses it by name;
* the splits a fit combines are distinct partitions (X165-F10b): a drawn split that holds out
  the same groups of rows as a kept one, whatever its fold labels, is redrawn from the same
  pool; frozen copies and repeated frozen seeds are refused; and units too few to supply
  eleven distinct few-fold splits are refused with a message naming their count.
"""

from __future__ import annotations

import copy
import os
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

import cleverly
from cleverly.datasets import make_longitudinal
from cleverly.estimators.serialize import dumps, loads
from cleverly.exceptions import CapabilityError, DataError, MethodConfigurationError, RefusalReason
from cleverly.inference import influence
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, StructuralNestedMeanResult
from cleverly.longitudinal import structural as module
from cleverly.validation import _interpretation, refute

CONTRAST = "ate_regimen[never vs always]"
NEVER = "ey_regimen[never]"
ALWAYS = "ey_regimen[always]"
BLIP = "blip[A1:1.0:intercept]"


def _frame(n: int = 300, seed: int = 0) -> pd.DataFrame:
    frame, _ = make_longitudinal(n=n, seed=seed, censoring=False)
    return frame


FRAME = _frame()


def _estimator(**settings: Any) -> StructuralNestedMean:
    options: dict[str, Any] = {
        "outcome_learner": GLM(family="binomial"),
        "treatment_learner": GLM(family="binomial"),
        "n_folds": 2,
        "repeats": 11,
        "random_state": 0,
        "simultaneous": False,
    }
    options.update(settings)
    return StructuralNestedMean({"always": 1, "never": 0}, **options)


def _fit(frame: pd.DataFrame | None = None, **settings: Any) -> StructuralNestedMeanResult:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _estimator(**settings).fit(
            FRAME if frame is None else frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )


@pytest.fixture(scope="module")
def repeated() -> StructuralNestedMeanResult:
    return _fit()


# ------------------------------------------------------------------- the refusal matrix


@pytest.mark.parametrize("n_folds", [2, 3, 4])
@pytest.mark.parametrize("repeats", range(1, 11))
def test_few_folds_are_refused_below_eleven_splits(n_folds: int, repeats: int) -> None:
    with pytest.raises(MethodConfigurationError) as raised:
        _fit(n_folds=n_folds, repeats=repeats)
    message = str(raised.value)
    assert "n_folds >= 5" in message
    assert "repeats >= 11" in message
    assert "n_folds=1" in message


@pytest.mark.parametrize("n_folds", [2, 3, 4])
def test_few_folds_are_accepted_at_eleven_splits(n_folds: int) -> None:
    result = _fit(n_folds=n_folds, repeats=11)
    assert result.n_repeats == 11
    assert all(repeat.folds.n_folds == n_folds for repeat in result.repeats)


def test_repeats_with_five_folds_are_accepted() -> None:
    result = _fit(n_folds=5, repeats=3)
    assert result.n_repeats == 3
    assert result.config.repeats == 3


@pytest.mark.parametrize("repeats", [0, -1, True, 2.0, "3"])
def test_an_invalid_repeat_count_is_refused(repeats: Any) -> None:
    with pytest.raises(ValueError, match="repeats must be an integer of at least 1"):
        _estimator(repeats=repeats)


def test_an_in_sample_fit_refuses_repeats() -> None:
    with pytest.raises(ValueError, match="repeats=1"):
        _estimator(n_folds=1, repeats=2)


# ------------------------------------------------------------------- one split, unchanged


def test_one_repeat_is_the_default_fit_bit_for_bit() -> None:
    default = _fit(n_folds=5, repeats=1)
    settings = {
        "outcome_learner": GLM(family="binomial"),
        "treatment_learner": GLM(family="binomial"),
        "n_folds": 5,
        "random_state": 0,
        "simultaneous": False,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain = StructuralNestedMean({"always": 1, "never": 0}, **settings).fit(
            FRAME, outcome="Y", treatment=["A1", "A2"], baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
        )  # fmt: skip
    assert default.n_repeats == plain.n_repeats == 1
    assert np.array_equal(default.folds.assignment, plain.folds.assignment)
    assert default.repeats[0].seed == 0
    for name in plain:
        assert default[name].psi == plain[name].psi
        assert default[name].std_error == plain[name].std_error
        assert np.array_equal(default[name].influence_curve, plain[name].influence_curve)
    with pytest.raises(CapabilityError):
        plain.repeat_spread()


# ------------------------------------------------------------------- the splits


def test_an_unseeded_fit_draws_a_distinct_split_per_repeat() -> None:
    result = _fit(random_state=None)
    assignments = {tuple(repeat.folds.assignment) for repeat in result.repeats}
    assert len(assignments) == result.n_repeats
    assert len({repeat.seed for repeat in result.repeats}) == result.n_repeats


def test_a_seeded_fit_is_reproducible(repeated: StructuralNestedMeanResult) -> None:
    again = _fit()
    assert [r.seed for r in again.repeats] == [r.seed for r in repeated.repeats]
    for name in repeated:
        assert again[name].psi == repeated[name].psi
        assert again[name].std_error == repeated[name].std_error


def test_a_seeded_fit_draws_distinct_splits(repeated: StructuralNestedMeanResult) -> None:
    assignments = {tuple(repeat.folds.assignment) for repeat in repeated.repeats}
    assert len(assignments) == repeated.n_repeats


# ------------------------------------------------------------------- the median rule


def test_the_reported_variance_is_the_median_rule_by_hand(
    repeated: StructuralNestedMeanResult,
) -> None:
    for name in repeated:
        points = np.array([repeat.estimates[name].psi for repeat in repeated.repeats])
        errors = np.array([repeat.estimates[name].std_error for repeat in repeated._repeats])
        spread = (points - np.median(points)) ** 2
        expected = float(np.median(errors**2 + spread))
        assert repeated[name].psi == pytest.approx(float(np.median(points)), abs=1e-15)
        assert repeated[name].std_error ** 2 == pytest.approx(expected, rel=1e-12)
    # A nonzero witness: the spread term is not zero on this fixture.
    points = np.array([repeat.estimates[CONTRAST].psi for repeat in repeated.repeats])
    assert np.ptp(points) > 1e-4


def test_dropping_the_spread_term_shrinks_the_error(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Mutation control: the median of the per-split variances alone, with no spread term.
    monkeypatch.setattr(
        influence,
        "_median_adjusted_variance",
        lambda points, variances: float(np.median(np.asarray(variances, dtype=float))),
    )
    broken = _fit()
    for name in (CONTRAST, BLIP):
        assert broken[name].psi == repeated[name].psi
        assert broken[name].std_error < repeated[name].std_error


def test_a_contrast_is_the_median_of_the_split_contrasts(
    repeated: StructuralNestedMeanResult,
) -> None:
    contrasts = [repeat.estimates[CONTRAST].psi for repeat in repeated.repeats]
    never = [repeat.estimates[NEVER].psi for repeat in repeated.repeats]
    always = [repeat.estimates[ALWAYS].psi for repeat in repeated.repeats]
    median_of_contrasts = float(np.median(contrasts))
    difference_of_medians = float(np.median(never) - np.median(always))
    # The fixture tells the two apart.
    assert abs(median_of_contrasts - difference_of_medians) > 1e-4
    assert repeated[CONTRAST].psi == median_of_contrasts
    derived = repeated.contrast(lambda psi: psi[0] - psi[1], [NEVER, ALWAYS], name="d")
    assert derived.psi == pytest.approx(median_of_contrasts, abs=1e-12)
    assert derived.psi != pytest.approx(difference_of_medians, abs=1e-6)


def test_a_one_name_covariance_is_the_reported_variance(
    repeated: StructuralNestedMeanResult,
) -> None:
    covariance = repeated.covariance([CONTRAST])
    assert covariance[0, 0] == pytest.approx(repeated[CONTRAST].std_error ** 2, rel=1e-12)


def test_the_spread_is_a_diagnostic_and_the_label_names_the_splits(
    repeated: StructuralNestedMeanResult,
) -> None:
    spread = repeated.repeat_spread()
    points = [repeat.estimates[CONTRAST].psi for repeat in repeated.repeats]
    assert spread[CONTRAST] == pytest.approx(float(np.std(points, ddof=1)), rel=1e-12)
    summary = repeated.summary()
    assert ("Out-of-fold predictions", "2 folds, median of 11 splits") in summary.header
    assert "of 11 splits" in summary.as_text(width=160)


def test_a_repeated_fit_below_the_rows_units_is_experimental(
    repeated: StructuralNestedMeanResult,
) -> None:
    """The 300-row fit is nearest ``G42.repeated`` and falls below its floor of 500 units."""
    for name, estimate in repeated.estimates.items():
        assert estimate.support.label == "experimental", name
        assert "Nearest row: G42.repeated" in estimate.support.reason, name
        assert "The fit has 300 units" in estimate.support.reason, name


# ------------------------------------------------------------------- the redraw


def _failing_draws(monkeypatch: pytest.MonkeyPatch, failures: int) -> list[int]:
    """Make the first ``failures`` training-fold checks refuse; return the call log."""
    original = module._refuse_unidentified_training_folds
    calls: list[int] = []

    def check(data: Any, nodes: Any, folds: Any) -> None:
        calls.append(len(calls))
        if len(calls) <= failures:
            raise DataError("the training rows of a fold cannot identify a blip")
        original(data, nodes, folds)

    monkeypatch.setattr(module, "_refuse_unidentified_training_folds", check)
    return calls


def test_a_failed_split_is_redrawn_and_recorded(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _failing_draws(monkeypatch, 2)
    result = _fit()
    assert [repeat.redraws for repeat in result.repeats] == [2] + [0] * 10
    assert [repeat.fold_redraws for repeat in result.repeats] == [2] + [0] * 10
    assert not any(repeat.learner_redraws for repeat in result.repeats)
    assert len(calls) == 13
    assert result.repeats[0].seed != repeated.repeats[0].seed
    assert [r.seed for r in result.repeats[1:]] == [r.seed for r in repeated.repeats[1:]]
    summary = " ".join(str(result.summary(detail="full")).split())
    assert "2 drawn split(s) replaced" in summary


def test_the_redraw_stops_at_three_draws_per_split(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _failing_draws(monkeypatch, 10**6)
    with pytest.raises(DataError, match="cannot identify a blip"):
        _fit(repeats=11)
    # The fit holds 2 * 11 replacement draws in one pool, so with every draw refused the
    # first split spends the pool and the fit stops after 1 + 22 checks, within 3 * 11.
    assert len(calls) == 1 + 2 * 11


def _failing_learner(monkeypatch: pytest.MonkeyPatch, seeds: set[int]) -> list[int]:
    """Make every nuisance fit on a split drawn at one of ``seeds`` raise a learner
    ``DataError``, as a GLM at separation does; return the seed of every nuisance fit's split.

    A split fails at its first nuisance fit, so a fit of 11 splits sees at most ``3 * 11``
    failures.  One more raises an ``AssertionError``, which no redraw catches, so a fit that
    loses its cap fails at once rather than looping.
    """
    original = module.cross_fit_predictions
    calls: list[int] = []

    def fit(learner: Any, design: Any, target: Any, weights: Any, folds: Any, **kw: Any) -> Any:
        seed = int(folds.origin.seed)
        calls.append(seed)
        if seed in seeds:
            if sum(call in seeds for call in calls) > 3 * 11:
                raise AssertionError("redraw cap exceeded")
            raise DataError("GLM: a fitted probability is within 1e-13 of 0 or 1")
        return original(learner, design, target, weights, folds, **kw)

    monkeypatch.setattr(module, "cross_fit_predictions", fit)
    return calls


def test_a_split_whose_learner_fails_is_redrawn_and_recorded(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = repeated.repeats[0].seed
    calls = _failing_learner(monkeypatch, {first})
    result = _fit()
    # The first split's learner failed once; a replacement seed took its place.
    assert [repeat.learner_redraws for repeat in result.repeats] == [1] + [0] * 10
    assert [repeat.fold_redraws for repeat in result.repeats] == [0] * 11
    assert result.repeats[0].redraws == 1
    replacement = result.repeats[0].seed
    assert replacement != first
    assert replacement == next(iter(_estimator()._replacement_seeds(11, [r.seed for r in
                                                                         repeated.repeats])))  # fmt: skip
    assert [r.seed for r in result.repeats[1:]] == [r.seed for r in repeated.repeats[1:]]
    assert first in calls
    summary = " ".join(str(result.summary(detail="full")).split())
    assert "1 drawn split(s) replaced, 1 after a learner failed" in summary
    # A refit at the recorded seeds reproduces the fit, and draws nothing again.
    refit = result.estimator.refit(
        result.data, frozen_seeds=[repeat.seed for repeat in result.repeats]
    )
    assert refit.estimates[BLIP].psi == result.estimates[BLIP].psi
    assert not any(repeat.redraws for repeat in refit.repeats)


def test_a_redrawn_split_keeps_the_replacement_learners(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Under ``keep_learners=True`` a split redrawn after a learner failure keeps the
    replacement split's learners, not the failed split's."""
    first = repeated.repeats[0].seed
    _failing_learner(monkeypatch, {first})
    result = _fit(keep_learners=True)
    repeat = result.repeats[0]
    assert repeat.learner_redraws == 1 and repeat.seed != first
    kept = repeat.fitted_learners
    assert kept is not None and len(kept)
    assert {int(kept[key].folds.origin.seed) for key in kept} == {repeat.seed}


def test_without_the_learner_redraw_the_fit_raises(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation control: with no replacement to draw, the learner's error stops the fit."""
    _failing_learner(monkeypatch, {repeated.repeats[0].seed})
    monkeypatch.setattr(StructuralNestedMean, "_replacement_split", lambda self, *args: None)
    with pytest.raises(DataError, match="within 1e-13") as raised:
        _fit()
    assert type(raised.value) is DataError


def test_a_learner_failure_on_one_split_is_never_redrawn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = _failing_learner(monkeypatch, {0})
    with pytest.raises(DataError, match="within 1e-13"):
        _fit(n_folds=5, repeats=1)
    assert set(calls) == {0}


def test_the_learner_redraw_stops_at_three_draws_per_split(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    pool = set(_estimator()._replacement_seeds(11, [r.seed for r in repeated.repeats]))
    calls = _failing_learner(monkeypatch, {repeated.repeats[0].seed, *pool})
    with pytest.raises(DataError, match="within 1e-13"):
        _fit()
    # The first split and every one of its 2 * 11 replacements failed: 23 distinct splits.
    assert len(set(calls)) == 1 + 2 * 11


def test_a_full_data_error_is_never_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """An error computed on the full panel inside the nuisance step raises at once."""
    calls: list[int] = []

    def coding(data: Any, time: int) -> Any:
        calls.append(time)
        raise DataError("a coding of the full panel is invalid")

    monkeypatch.setattr(module, "_coding", coding)
    with pytest.raises(DataError, match="full panel"):
        _fit()
    assert len(calls) == 1


def test_a_positivity_failure_is_never_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """A split whose fitted equations fail the positivity check fails the whole fit."""
    calls: list[int] = []
    original = StructuralNestedMean._check_positivity

    def check(self: StructuralNestedMean, nodes: Any, stage: Any, data: Any) -> list[float]:
        calls.append(1)
        if len(calls) == 1:
            raise DataError("the fitted equations of a blip are singular")
        return original(self, nodes, stage, data)

    monkeypatch.setattr(StructuralNestedMean, "_check_positivity", check)
    with pytest.raises(DataError, match="singular") as raised:
        _fit()
    assert type(raised.value) is DataError
    assert len(calls) == 1


def test_a_replacement_seed_never_repeats_a_planned_seed() -> None:
    """A collision with a planned seed is skipped; every other replacement keeps its place."""
    estimator = _estimator(repeats=4)
    free = list(estimator._replacement_seeds(4, []))
    assert len(free) == len(set(free)) == 2 * 4
    planned = estimator._planned_seeds(4)
    # A planned seed equal to the second replacement must be skipped, not drawn twice.
    clashing = [*planned, free[1]]
    drawn = list(estimator._replacement_seeds(4, clashing))
    assert free[1] not in drawn
    assert not set(drawn) & set(clashing)
    assert len(drawn) == len(set(drawn)) == 2 * 4
    assert drawn[0] == free[0]
    assert drawn[1:7] == free[2:]


def test_an_unseeded_replacement_never_repeats_a_used_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fresh = iter([7, 7, 8, 9, 7, 10, 11, 12, 13, 14])
    monkeypatch.setattr(module, "_fresh_seed", lambda: next(fresh))
    drawn = list(_estimator(random_state=None, repeats=2)._replacement_seeds(2, [9]))
    assert drawn == [7, 8, 10, 11]


def test_one_split_is_never_redrawn(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _failing_draws(monkeypatch, 1)
    with pytest.raises(DataError):
        _fit(n_folds=5, repeats=1)
    assert len(calls) == 1


def test_a_frozen_refit_is_never_redrawn(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = _failing_draws(monkeypatch, 1)
    folds = tuple(repeat.folds for repeat in repeated.repeats)
    with pytest.raises(DataError):
        repeated.estimator.refit(repeated.data, frozen_folds=folds)
    assert len(calls) == 1


# ------------------------------------------------------------------- the workers


class _MarkedRows(GLM):
    """A GLM that logs the process of each fit and refuses training rows without a marked row.

    The marked rows are values of ``W1``, which no other column holds.  A fold whose training
    rows hold none of them raises a learner ``DataError``, so the redraw runs in the worker
    that fitted the fold.
    """

    def __init__(
        self, family: Any = "binomial", log: str = "", marked: tuple[float, ...] = ()
    ) -> None:
        super().__init__(family=family)
        self.log = log
        self.marked = marked

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> _MarkedRows:
        with open(self.log, "a", encoding="utf-8") as handle:
            handle.write(f"{os.getpid()}\n")
        if self.marked and not np.isin(np.asarray(self.marked), np.asarray(x)).any():
            raise DataError("the training rows hold none of the marked rows")
        super().fit(x, y, sample_weight)
        return self


#: The ``W1`` of rows 1 to 4: a split fails when one fold holds out all four, which happens to
#: exactly one of the 11 seed-0 splits.  Each failure in a worker restarts joblib's pool, so one
#: is the cheapest witness.
MARKED = tuple(float(value) for value in FRAME["W1"].to_numpy()[1:5])


def _marked_fit(
    log: Path, n_jobs: int, rows: tuple[float, ...] = MARKED, **settings: Any
) -> tuple[StructuralNestedMeanResult, set[int]]:
    learner = _MarkedRows(log=str(log), marked=rows)
    log.write_text("", encoding="utf-8")
    result = _fit(
        outcome_learner=learner,
        treatment_learner=learner,
        n_jobs=n_jobs,
        keep_learners=True,
        threads_per_fit=1,
        **settings,
    )
    pids = {int(line) for line in log.read_text(encoding="utf-8").split()}
    return result, pids


@pytest.fixture(scope="module")
def by_jobs(
    tmp_path_factory: pytest.TempPathFactory,
) -> dict[int, tuple[StructuralNestedMeanResult, set[int]]]:
    log = tmp_path_factory.mktemp("workers") / "fits.log"
    return {jobs: _marked_fit(log, jobs) for jobs in (1, 2)}


@pytest.mark.xdist_group("structural_workers")
def test_n_jobs_fits_the_folds_in_workers(
    by_jobs: dict[int, tuple[StructuralNestedMeanResult, set[int]]],
) -> None:
    """``n_jobs=2`` fits the nuisance folds in worker processes, and ``n_jobs=1`` in this one.
    Before X165 the fit passed one worker to every cross-fit, whatever ``n_jobs`` said."""
    assert by_jobs[1][1] == {os.getpid()}
    assert by_jobs[2][1] - {os.getpid()}


@pytest.mark.xdist_group("structural_workers")
def test_the_workers_give_the_serial_fit_bit_for_bit(
    by_jobs: dict[int, tuple[StructuralNestedMeanResult, set[int]]],
) -> None:
    """Estimates, standard errors, the redraws a learner failure in a worker causes, and the
    kept learners are those of the serial fit."""
    serial, parallel = by_jobs[1][0], by_jobs[2][0]
    # The witness: exactly one split failed in a worker and was drawn again.
    assert sum(repeat.learner_redraws for repeat in serial.repeats) == 1
    assert [(r.seed, r.learner_redraws) for r in parallel.repeats] == [
        (r.seed, r.learner_redraws) for r in serial.repeats
    ]
    for name in serial:
        assert parallel[name].psi == serial[name].psi
        assert parallel[name].std_error == serial[name].std_error
    for one, two in zip(serial.repeats, parallel.repeats, strict=True):
        kept_one, kept_two = one.fitted_learners, two.fitted_learners
        assert kept_one is not None and kept_two is not None
        assert list(kept_one) == list(kept_two)
        for key in kept_one:
            assert list(kept_one[key]) == list(kept_two[key])
            for label in kept_one[key]:
                first, second = kept_one[key][label], kept_two[key][label]
                assert type(first) is type(second)
                assert np.array_equal(getattr(first, "coef_", 0.0), getattr(second, "coef_", 0.0))


@pytest.mark.xdist_group("structural_workers")
def test_a_refit_in_workers_reproduces_the_fit(
    by_jobs: dict[int, tuple[StructuralNestedMeanResult, set[int]]],
) -> None:
    serial = by_jobs[1][0]
    folds = tuple(repeat.folds for repeat in serial.repeats)
    seeds = tuple(repeat.seed for repeat in serial.repeats)
    estimator = copy.copy(serial.estimator)
    estimator.n_jobs = 2
    log = Path(estimator.outcome_learner.log)
    log.write_text("", encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = estimator.refit(serial.data, frozen_folds=folds, frozen_seeds=seeds)
    # The refit ran in workers too.
    assert {int(pid) for pid in log.read_text(encoding="utf-8").split()} - {os.getpid()}
    for name in serial:
        assert again[name].psi == serial[name].psi
        assert again[name].std_error == serial[name].std_error


def test_a_learner_failure_in_a_worker_reaches_a_one_split_fit(tmp_path: Path) -> None:
    """With no replacement to draw, the worker's ``DataError`` stops the fit as itself."""
    with pytest.raises(DataError, match="none of the marked rows") as raised:
        _marked_fit(tmp_path / "fits.log", 2, rows=(1e300,), n_folds=5, repeats=1)
    assert type(raised.value) is DataError


# ------------------------------------------------------------------- distinct splits


def _clustered(clusters: int, n: int = 300) -> pd.DataFrame:
    frame = FRAME.iloc[:n].copy()
    frame["cluster"] = np.random.default_rng(clusters).integers(0, clusters, size=n)
    return frame


def _clustered_fit(clusters: int, **settings: Any) -> StructuralNestedMeanResult:
    frame = _clustered(clusters)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _estimator(**settings).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            id="cluster",
        )


def _partitions(result: StructuralNestedMeanResult) -> set[bytes]:
    return {module._partition(repeat.folds) for repeat in result.repeats}


def _swapped(folds: Any) -> Any:
    """The same split with its two fold labels exchanged."""
    return replace(folds, assignment=1 - np.asarray(folds.assignment))


def test_a_partition_ignores_the_fold_labels(repeated: StructuralNestedMeanResult) -> None:
    folds = repeated.repeats[0].folds
    assert module._partition(_swapped(folds)) == module._partition(folds)
    assert tuple(_swapped(folds).assignment) != tuple(folds.assignment)
    assert module._partition(repeated.repeats[1].folds) != module._partition(folds)


@pytest.mark.parametrize(
    ("units", "n_folds", "count"),
    [(2, 2, 1), (4, 2, 3), (6, 2, 10), (7, 2, 35), (8, 2, 35), (10, 2, 126), (5, 5, 1)],
)
def test_the_partition_count_of_a_drawn_split(units: int, n_folds: int, count: int) -> None:
    assert module._partition_count(units, n_folds) == count


def test_seven_clusters_redraw_their_repeated_partitions() -> None:
    """Seven clusters admit 35 two-fold partitions, so 11 draws often repeat one."""
    result = _clustered_fit(7, random_state=2)
    assert result.n_repeats == 11
    assert len(_partitions(result)) == 11
    redraws = [repeat.fold_redraws for repeat in result.repeats]
    assert sum(redraws) > 0
    assert not any(repeat.learner_redraws for repeat in result.repeats)
    assert dict(result.config.support_key.options)["repeats"] == 11


def test_without_the_redraw_seven_clusters_keep_a_repeated_partition(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mutation control: skip the duplicate redraw and the fit is refused by the guard after
    the draws; skip the guard too and the same seed keeps a repeat."""
    monkeypatch.setattr(module, "_repeats_partition", lambda *args: False)
    with pytest.raises(
        MethodConfigurationError, match=r"11 splits, of which only \d+ are distinct"
    ):
        _clustered_fit(7, random_state=2)
    monkeypatch.setattr(module, "_refuse_repeated_partitions", lambda splits: None)
    result = _clustered_fit(7, random_state=2)
    assert result.n_repeats == 11
    assert len(_partitions(result)) < 11
    assert not any(repeat.fold_redraws for repeat in result.repeats)


def test_four_clusters_are_refused_naming_their_count() -> None:
    with pytest.raises(MethodConfigurationError) as raised:
        _clustered_fit(4)
    message = str(raised.value)
    assert "The data hold 4 clusters, which admit only 3 distinct 2-fold splits;" in message
    assert "needs at least 11 distinct splits, and this one combines 11" in message
    assert "n_folds >= 5 with at least 5 clusters, or n_folds=1" in message


def test_a_spent_pool_is_refused_naming_the_distinct_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every draw reads one partition, so the pool of 22 replacements is spent."""
    monkeypatch.setattr(module, "_partition", lambda folds: b"one")
    with pytest.raises(MethodConfigurationError) as raised:
        _fit()
    message = str(raised.value)
    # Above 64 units the count of partitions is not printed: it is no number a fit reaches.
    assert message.startswith(
        "The fit split the data's 300 rows and spent its 22 replacement draws with only 1 "
        "distinct 2-fold splits;"
    )
    assert "admit" not in message


def test_frozen_copies_of_one_split_are_refused(repeated: StructuralNestedMeanResult) -> None:
    folds = repeated.repeats[0].folds
    with pytest.raises(MethodConfigurationError, match="only 1 are distinct"):
        repeated.estimator.refit(repeated.data, frozen_folds=[folds] * 11)


def test_a_label_swapped_frozen_copy_counts_once(repeated: StructuralNestedMeanResult) -> None:
    splits = [repeat.folds for repeat in repeated.repeats]
    copied = [*splits[:10], _swapped(splits[0])]
    with pytest.raises(MethodConfigurationError, match="11 splits, of which only 10"):
        repeated.estimator.refit(repeated.data, frozen_folds=copied)


def test_raw_labels_would_count_a_swapped_copy_twice(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Mutation control: compare label vectors, not partitions, and the copy is accepted."""
    monkeypatch.setattr(module, "_partition", lambda folds: np.asarray(folds.assignment).tobytes())
    splits = [repeat.folds for repeat in repeated.repeats]
    copied = [*splits[:10], _swapped(splits[0])]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refit = repeated.estimator.refit(repeated.data, frozen_folds=copied)
    assert refit.n_repeats == 11


def test_repeated_frozen_seeds_are_refused(repeated: StructuralNestedMeanResult) -> None:
    with pytest.raises(MethodConfigurationError, match="only 1 are distinct"):
        repeated.estimator.refit(repeated.data, frozen_seeds=[7] * 11)


def test_repeated_frozen_seeds_are_refused_at_five_folds() -> None:
    """At five folds frozen copies of one split are valid; a repeated seed is still refused."""
    five = _fit(n_folds=5, repeats=3)
    with pytest.raises(MethodConfigurationError, match="frozen_seeds holds 11 seeds, of which"):
        five.estimator.refit(five.data, frozen_seeds=[7] * 11)
    with pytest.raises(MethodConfigurationError, match="frozen_seeds holds 11 seeds, of which"):
        five.estimator._refit_settings(None, None, [7] * 11)


def test_frozen_copies_are_refused_before_any_fit(repeated: StructuralNestedMeanResult) -> None:
    folds = repeated.repeats[0].folds
    with pytest.raises(MethodConfigurationError, match="11 splits, of which only 1"):
        repeated.estimator._refit_settings(None, [folds] * 11, None)


def test_distinct_frozen_seeds_that_draw_one_partition_are_refused() -> None:
    """Two distinct seeds can draw one partition of seven clusters; a refit cannot redraw them,
    so the check after the draws refuses the refit and its preview."""
    drawn = _clustered_fit(7, random_state=2)
    estimator, data = drawn.estimator, drawn.data
    first: dict[bytes, int] = {}
    pair: tuple[int, int] | None = None
    others: list[int] = []
    for seed in range(1000):
        key = module._partition(estimator._folds(data, seed))
        if key in first:
            if pair is None:
                pair = (first[key], seed)
            continue
        first[key] = seed
        if pair is not None and len(others) < 9 and seed != pair[0]:
            others.append(seed)
        if pair is not None and len(others) == 9:
            break
    assert pair is not None and len(others) == 9
    seeds = [*pair, *others]
    assert len(set(seeds)) == 11
    for call in (estimator._planned_refit, estimator.refit):
        with pytest.raises(MethodConfigurationError, match="11 splits, of which only 10"):
            call(data, frozen_seeds=seeds)


def test_a_few_fold_repeat_is_never_kept(repeated: StructuralNestedMeanResult) -> None:
    """With every partition taken, a five-fold repeat is kept and a two-fold one never is, so a
    learner redraw at few folds cannot repeat a kept partition."""
    two = repeated.repeats[0].folds
    taken = {module._partition(two)}
    assert module._repeats_partition(two, taken, available=1)
    five = _fit(n_folds=5, repeats=3).repeats[0].folds
    assert not module._repeats_partition(five, {module._partition(five)}, available=1)
    assert module._repeats_partition(five, {module._partition(five)}, available=2)


def test_the_preview_refuses_what_the_fit_refuses(
    repeated: StructuralNestedMeanResult,
) -> None:
    estimator = repeated.estimator
    folds = repeated.repeats[0].folds
    copied = [*[r.folds for r in repeated.repeats[:10]], _swapped(folds)]
    for options in ({"frozen_folds": [folds] * 11}, {"frozen_folds": copied},
                    {"frozen_seeds": [7] * 11}):  # fmt: skip
        with pytest.raises(MethodConfigurationError, match="distinct"):
            estimator._planned_refit(repeated.data, **options)
        with pytest.raises(MethodConfigurationError, match="distinct"):
            estimator.refit(repeated.data, **options)
    with pytest.raises(MethodConfigurationError, match="The data hold 4 clusters"):
        _estimator()._planned_fits(
            _clustered(4),
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            id="cluster",
        )


def test_the_preview_plans_the_fits_redrawn_splits() -> None:
    """The preview redraws a repeated partition from the fit's pool, so it plans 11 splits, as many
    fits as the same design without clusters."""
    columns = {
        "outcome": "Y",
        "treatment": ["A1", "A2"],
        "baseline": ["W1", "W2"],
        "time_varying": [[], ["L2"]],
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator = _estimator(random_state=2)
        clustered = estimator._planned_fits(_clustered(7), **columns, id="cluster")
        unclustered = estimator._planned_fits(FRAME.iloc[:300], **columns)
        single = _estimator(n_folds=5, repeats=1)._planned_fits(FRAME.iloc[:300], **columns)
    # Each fold of a split fits the same models: five folds once, against two folds 11 times.
    assert clustered.total_fits == unclustered.total_fits == single.total_fits * 22 / 5


def test_a_replacement_never_repeats_a_kept_partition(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first replacement after a learner failure draws a copy of the second split, with
    its labels swapped; the fit skips it and draws the next seed."""
    first = repeated.repeats[0].seed
    pool = list(_estimator()._replacement_seeds(11, [r.seed for r in repeated.repeats]))
    copy = _swapped(repeated.repeats[1].folds)
    original = StructuralNestedMean._folds

    def folds(self: Any, data: Any, seed: int) -> Any:
        return copy if seed == pool[0] else original(self, data, seed)

    monkeypatch.setattr(StructuralNestedMean, "_folds", folds)
    _failing_learner(monkeypatch, {first})
    result = _fit()
    assert len(_partitions(result)) == 11
    assert result.repeats[0].learner_redraws == 1
    assert result.repeats[0].fold_redraws == 1
    assert result.repeats[0].seed == pool[1]
    # Mutation control: without the duplicate test the copy is kept.
    monkeypatch.setattr(module, "_repeats_partition", lambda *args: False)
    monkeypatch.setattr(module, "_refuse_repeated_partitions", lambda splits: None)
    broken = _fit()
    assert broken.repeats[0].seed == pool[0]
    assert len(_partitions(broken)) == 10


# ------------------------------------------------------------------- the callers


def test_the_top_level_split_and_learners_refuse_as_ambiguous(
    repeated: StructuralNestedMeanResult,
) -> None:
    for attribute in ("folds", "fitted_learners"):
        with pytest.raises(CapabilityError, match=r"result\.repeats\[r\]") as raised:
            getattr(repeated, attribute)
        assert raised.value.refusal.reason is RefusalReason.INVALID_DECLARATION


def test_kept_learners_live_on_each_split() -> None:
    result = _fit(keep_learners=True)
    assert all(repeat.fitted_learners is not None for repeat in result.repeats)


def test_a_refit_on_the_recorded_splits_reproduces_the_fit(
    repeated: StructuralNestedMeanResult,
) -> None:
    folds = tuple(repeat.folds for repeat in repeated.repeats)
    seeds = tuple(repeat.seed for repeat in repeated.repeats)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        again = repeated.estimator.refit(repeated.data, frozen_folds=folds, frozen_seeds=seeds)
    assert again.n_repeats == repeated.n_repeats
    for name in repeated:
        assert again[name].psi == repeated[name].psi
        assert again[name].std_error == repeated[name].std_error


def test_a_refit_on_one_few_fold_split_is_refused(repeated: StructuralNestedMeanResult) -> None:
    with pytest.raises(MethodConfigurationError, match="repeats >= 11"):
        repeated.estimator.refit(repeated.data, frozen_folds=(repeated.repeats[0].folds,))


def test_the_model_check_of_a_repeated_fit_refuses_another_split_count(
    repeated: StructuralNestedMeanResult,
) -> None:
    with pytest.raises(ValueError, match="uses the fit's 11 splits"):
        repeated.check_model(n_splits=5)


def test_the_model_check_reads_the_recorded_splits(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_refit(self: Any, folds: Any) -> Any:
        raise AssertionError("a repeated fit's model check refits no structural estimator")

    monkeypatch.setattr(StructuralNestedMeanResult, "_refit", no_refit)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        check = repeated.check_model()
        same = repeated.check_model(n_splits=11)
    assert np.isfinite(check.statistic) or check.reason is not None
    assert check.n_splits == same.n_splits == 11


def test_the_refuters_reuse_every_split(
    repeated: StructuralNestedMeanResult, monkeypatch: pytest.MonkeyPatch
) -> None:
    folds = [tuple(repeat.folds.assignment) for repeat in repeated.repeats]
    seeds = [repeat.seed for repeat in repeated.repeats]
    seen: list[tuple[Any, Any]] = []
    original = StructuralNestedMean.refit

    def spy(self: Any, data: Any, **options: Any) -> Any:
        seen.append((options.get("frozen_folds"), options.get("frozen_seeds")))
        return original(self, data, **options)

    monkeypatch.setattr(StructuralNestedMean, "refit", spy)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = refute(
            repeated, estimand=BLIP, tests=("random_common_cause",), n_replicates=2,
            noise_nodes=True,
        )  # fmt: skip
    assert len(report.tests) == 1
    assert len(seen) == 2
    for frozen_folds, frozen_seeds in seen:
        assert [tuple(f.assignment) for f in frozen_folds] == folds
        assert list(frozen_seeds) == seeds
    assert _interpretation.fit_configuration(repeated, BLIP).cross_fitting == "folds=2,repeats=11"


def test_the_planned_fits_multiply_by_the_repeats() -> None:
    def plan(repeats: int) -> Any:
        return _estimator(n_folds=5, repeats=repeats)._planned_fits(
            FRAME,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            nominal=True,
        )

    one, three = plan(1), plan(3)
    assert three.total_fits == 3 * one.total_fits


def test_the_split_spread_plot_draws_a_repeated_fit(
    repeated: StructuralNestedMeanResult,
) -> None:
    import matplotlib.pyplot as plt

    from cleverly.plotting import repeats

    wanted = [float(draw.estimates[CONTRAST].psi) for draw in repeated.repeats]
    assert len(set(wanted)) == 11
    figure = repeats(repeated, name=CONTRAST)
    lines = [
        (line.get_marker(), np.asarray(line.get_xdata(), dtype=float))
        for line in figure.axes[0].get_lines()
    ]
    plt.close(figure)
    (drawn,) = [x for marker, x in lines if marker == "o"]
    assert drawn.tolist() == pytest.approx(wanted)
    # The median of the splits is the reported estimate, drawn as a vertical line.
    reported = float(repeated.estimates[CONTRAST].psi)
    assert reported == pytest.approx(float(np.median(wanted)))
    assert any(np.ptp(x) == 0 and x[0] == pytest.approx(reported) for _, x in lines)


# ------------------------------------------------------------------- saved results


def test_a_repeated_fit_survives_serialization(
    repeated: StructuralNestedMeanResult, tmp_path: Any
) -> None:
    for loaded in (loads(dumps(repeated)), _saved(repeated, tmp_path)):
        assert isinstance(loaded, StructuralNestedMeanResult)
        assert loaded.n_repeats == repeated.n_repeats
        assert [r.seed for r in loaded.repeats] == [r.seed for r in repeated.repeats]
        for name in repeated:
            assert loaded[name].psi == repeated[name].psi
            assert loaded[name].std_error == repeated[name].std_error
        assert str(loaded.summary()) == str(repeated.summary())


def _saved(result: StructuralNestedMeanResult, tmp_path: Any) -> Any:
    path = tmp_path / "repeated.joblib"
    result.save(path)
    return cleverly.load(path)
