"""The memory guard of the three longitudinal baselines (X137 part D2).

``SequentialGComputation``, ``SequentialIPW`` and ``ParametricGFormula`` predict their peak before
any learner from the counts they fix (:mod:`cleverly.longitudinal._baseline_memory`). The checks:

- each fit refuses below its prediction before any learner and admits at it, the planned-fit
  preview reports the figure the fit checks, and a study passes the budget on;
- a bootstrap replicate runs no check of its own;
- the counts read the panel, the regimens and the learners, for a policy, a survival outcome,
  competing causes, a dose and an interaction GLM;
- the shipped constants are the program's fit of the committed records
  (``tests/diagnostics/x137_baseline_memory/records.jsonl``), every record lies between its peak
  and the stated factor, and every traced phase of a check cell lies under its margined
  prediction;
- dropping a term breaks the bound (a witness that each kept term carries a reading).
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly.datasets import make_longitudinal
from cleverly.estimators._memory import HELPER_BYTES, WORKER_BYTES
from cleverly.exceptions import MethodConfigurationError
from cleverly.interventions import Shift, Stochastic
from cleverly.learners import GLM
from cleverly.longitudinal import ParametricGFormula, SequentialGComputation, SequentialIPW
from cleverly.longitudinal import _baseline_memory as guard
from cleverly.longitudinal._memory_guard import MARGIN, LongitudinalMemoryError
from tests.diagnostics.x137_baseline_memory import cases, fit

RECORDS = Path(fit.__file__).parent / "records.jsonl"

COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}

ENGINES: dict[str, Any] = {
    "gcomp": SequentialGComputation,
    "ipw": SequentialIPW,
    "parametric_gformula": ParametricGFormula,
}


def _frame() -> Any:
    frame, _ = make_longitudinal(n=400, seed=0)
    return frame


def _estimator(kind: str, **settings: Any) -> Any:
    if kind == "parametric_gformula":
        settings = {"covariate_types": {"L2": "normal"}, "n_draws": 2, **settings}
    return ENGINES[kind]({"always": 1, "never": 0}, random_state=0, **settings)


def _figure(plan: Any) -> int:
    (note,) = [text for text in plan.notes if "predicted to need" in text]
    return int(note.split("(")[1].split(" bytes")[0].replace(",", ""))


def _counts(model: Any, data: Any, **keywords: Any) -> guard.BaselineCounts:
    """The counts a fit's preflight reads."""
    seen: list[guard.BaselineCounts] = []
    check = guard.check_baseline

    def spy(budget: int | None, counts: guard.BaselineCounts) -> guard.BaselinePrediction:
        seen.append(counts)
        return check(budget, counts)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(guard, "check_baseline", spy)
        model._planned_fits(data, **keywords)
    (counts,) = seen
    return counts


# ------------------------------------------------------------------ the check


@pytest.mark.parametrize("kind", ENGINES)
def test_the_fit_refuses_below_its_prediction_and_admits_at_it(
    kind: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    figure = _figure(_estimator(kind)._planned_fits(_frame(), **COLUMNS))
    result = _estimator(kind, max_memory_bytes=figure).fit(_frame(), **COLUMNS)
    assert result.estimator.max_memory_bytes == figure
    free = _estimator(kind).fit(_frame(), **COLUMNS)
    assert {k: v.psi for k, v in result.items()} == {k: v.psi for k, v in free.items()}

    def no_draw(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted")

    monkeypatch.setattr(ENGINES[kind], "_fit_draw", no_draw)
    with pytest.raises(LongitudinalMemoryError, match="No learner was fitted") as caught:
        _estimator(kind, max_memory_bytes=figure - 1).fit(_frame(), **COLUMNS)
    error = caught.value
    assert ENGINES[kind].__name__ in str(error)
    assert (error.predicted, error.budget) == (figure, figure - 1)
    # The kept estimator reads its budget again.
    result.estimator.max_memory_bytes = 1
    with pytest.raises(LongitudinalMemoryError):
        result.estimator.fit(_frame(), **COLUMNS)


@pytest.mark.parametrize("kind", ENGINES)
def test_a_study_passes_the_budget_on(kind: str) -> None:
    study = cleverly.CausalStudy(_frame(), design=cleverly.LongitudinalTreatment(**COLUMNS))
    estimand = cleverly.RegimeContrast({"always": 1, "never": 0}, reference="never")
    method: Any = kind
    if kind == "parametric_gformula":
        method = cleverly.ParametricGFormulaMethod(covariate_types={"L2": "normal"}, n_draws=2)
    with pytest.raises(LongitudinalMemoryError, match="which max_memory_bytes sets"):
        study.estimate(estimand, method=method, max_memory_bytes=1)
    with pytest.raises(LongitudinalMemoryError):
        study.planned_fits(estimand, method=method, max_memory_bytes=1)


@pytest.mark.parametrize("value", [0, -5, True, 1.5, "1"])
def test_a_budget_that_is_not_a_positive_integer_is_refused(value: Any) -> None:
    with pytest.raises(MethodConfigurationError, match="max_memory_bytes"):
        _estimator("gcomp", max_memory_bytes=value)


def test_a_bootstrap_replicate_runs_no_check(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    check = guard.check_baseline

    def spy(budget: int | None, counts: guard.BaselineCounts) -> guard.BaselinePrediction:
        calls.append(counts.bootstrap)
        return check(budget, counts)

    monkeypatch.setattr(guard, "check_baseline", spy)
    result = _estimator("gcomp", n_bootstrap=3).fit(_frame(), **COLUMNS)
    assert result.bootstrap.n_failed == 0
    assert set(calls) == {3}


# ------------------------------------------------------------------ the counts


def test_the_counts_read_the_panel_and_the_regimens() -> None:
    counts = _counts(_estimator("gcomp"), _frame(), **COLUMNS)
    assert (counts.n, counts.n_times, counts.regimens) == (400, 2, 2)
    # W1, W2, L2, A1 and A2.
    assert counts.width == 5
    assert (counts.columns, counts.parameters) == (6, 6)
    assert counts.horizons == (2,)
    # Two treatment and two retention models.
    assert counts.models == 4
    assert (counts.policies, counts.arms, counts.density) == (0, 0, 0)
    gformula = _counts(_estimator("parametric_gformula"), _frame(), **COLUMNS)
    # And the models of L2 and of the outcome.
    assert gformula.models == 6
    assert (gformula.n_draws, gformula.n_derivative_draws) == (2, 10)


def test_the_counts_read_an_interaction_learner_and_a_policy() -> None:
    learned = _counts(_estimator("gcomp", outcome_learner=GLM(interactions=2)), _frame(), **COLUMNS)
    assert learned.columns == 1 + 5 + 10
    policy = Stochastic(
        lambda h: np.tile([0.3, 0.7], (len(h), 1)), name="most", density_kind="known"
    )
    model = SequentialGComputation({"most": [policy, policy], "never": 0})
    counts = _counts(model, _frame(), **COLUMNS)
    # Two levels at each of the policy's two nodes; the static regimen has none.
    assert counts.policies == 4


def test_the_counts_read_the_causes_and_the_horizons() -> None:
    cell = dataclasses.replace(cases.CELLS["gcomp-c3"], n=600, width=5, horizons=(1, 3, 5))
    data, keywords = cases.frame(cell)
    for kind in ENGINES:
        counts = _counts(
            cases.estimator(dataclasses.replace(cell, estimator=kind)), data, **keywords
        )
        assert (counts.causes, counts.horizons, counts.cells) == (3, (1, 3, 5), 9)
        # The g-formula's hazard models are multinomial in the event and the three causes.
        assert counts.parameters == counts.columns * (3 if kind == "parametric_gformula" else 1)


@pytest.mark.parametrize("setting", ["n5w20", "p6h5c2", "c3", "g200", "l4", "i2w20", "b20j4"])
@pytest.mark.parametrize("kind", ENGINES)
def test_the_preflight_reads_the_counts_the_records_hold(kind: str, setting: str) -> None:
    """The calibration reads recorded counts, so a count the fit reads wrongly shows only here."""
    name = f"{kind}-{setting}"
    record = next(row for row in _records() if row["cell"] == name)
    data, keywords = cases.frame(cases.CELLS[name])
    assert _counts(cases.estimator(cases.CELLS[name]), data, **keywords) == fit.counts(record)


def test_the_band_counts_only_where_the_fit_can_build_one() -> None:
    """One estimate has no band, and a learner that licenses no interval gives none."""
    tree = LogisticRegression()
    cell = dataclasses.replace(cases.CELLS["gcomp-n5w20"], n=600, width=5)
    data, keywords = cases.frame(cell)
    regimens = {"always": 1, "never": 0}

    def builds(engine: Any, **settings: Any) -> bool:
        return _counts(
            engine(settings.pop("regimens", regimens), **settings), data, **keywords
        ).simultaneous

    assert builds(SequentialGComputation) and builds(SequentialIPW)
    assert not builds(SequentialGComputation, regimens={"always": 1})
    assert not builds(SequentialGComputation, simultaneous=False)
    line = LinearRegression()
    assert not builds(SequentialGComputation, outcome_learner=tree, pseudo_learner=line)
    assert not builds(SequentialGComputation, pseudo_learner=line)
    # The mechanism of g-computation is a diagnostic, and the estimate of IPW.
    assert builds(SequentialGComputation, treatment_learner=tree)
    assert not builds(SequentialIPW, treatment_learner=tree)
    assert not builds(SequentialIPW, censoring_learner=tree)


@pytest.mark.parametrize("kind", ENGINES)
def test_a_model_with_one_class_keeps_the_band(kind: str) -> None:
    """A target of one class fits no learner, so a learner that is not a GLM is never read: the
    fit builds a band, and the count must hold it."""
    tree = LogisticRegression()
    frame = _frame()
    if kind == "ipw":  # nobody leaves
        frame = frame[frame["C1"].eq(1) & frame["C2"].eq(1)].reset_index(drop=True)
        settings: dict[str, Any] = {"censoring_learner": tree}
    elif kind == "gcomp":
        frame["Y"] = np.where(frame["Y"].isna(), np.nan, 1.0)
        settings = {"outcome_learner": tree, "pseudo_learner": GLM()}
    else:
        frame["Y"] = np.where(frame["Y"].isna(), np.nan, 1.0)
        settings = {"outcome_learner": tree}
    model = _estimator(kind, **settings)
    assert _counts(model, frame, **COLUMNS).simultaneous
    assert not _counts(model, _frame(), **COLUMNS).simultaneous
    if kind == "ipw":
        assert model.fit(frame, **COLUMNS).simultaneous is not None
        assert model.fit(_frame(), **COLUMNS).simultaneous is None


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("kind", ENGINES)
def test_the_band_count_matches_the_fit_on_random_settings(kind: str, seed: int) -> None:
    """Random learners, regimens and one-class targets: every band the fit builds is counted, and
    only a constant outcome, whose estimates have no standard error, counts one that it skips."""
    rng = np.random.default_rng([seed, list(ENGINES).index(kind)])
    frame = _frame()
    if rng.random() < 0.3:  # nobody leaves
        frame = frame[frame["C1"].eq(1) & frame["C2"].eq(1)].reset_index(drop=True)
    one_class = kind != "ipw" and rng.random() < 0.3
    if one_class:
        frame["Y"] = np.where(frame["Y"].isna(), np.nan, 1.0)
    names = ["treatment_learner", "censoring_learner"]
    names += [] if kind == "ipw" else ["outcome_learner"]
    settings: dict[str, Any] = {name: LogisticRegression() for name in names if rng.random() < 0.35}
    if kind == "gcomp" and "outcome_learner" in settings:
        settings["pseudo_learner"] = GLM() if rng.random() < 0.5 else LinearRegression()
    model = _estimator(kind, simultaneous=bool(rng.random() < 0.8), **settings)
    if rng.random() < 0.2:
        model.regimens = {"always": 1}
    counted = _counts(model, frame, **COLUMNS).simultaneous
    built = model.fit(frame, **COLUMNS).simultaneous is not None
    assert counted == built or (one_class and counted)


def test_a_declared_factor_leaves_the_other_ones_learner_read() -> None:
    frame = _frame()
    frame["half"] = 0.5
    known: dict[str, Any] = {
        "treatment_probabilities": {name: {0: "half", 1: "half"} for name in ("A1", "A2")},
        "mechanism_law": "target",
    }
    model = _estimator("ipw", censoring_learner=LogisticRegression())
    assert not _counts(model, frame, **COLUMNS, **known).simultaneous
    model = _estimator("ipw", treatment_learner=LogisticRegression(), censoring_learner=GLM())
    assert _counts(model, frame, **COLUMNS, **known).simultaneous
    assert not _counts(model, frame, **COLUMNS).simultaneous


def test_a_categorical_covariate_counts_a_column_and_a_score_per_class() -> None:
    cell = dataclasses.replace(cases.CELLS["parametric_gformula-n5k17"], n=600, width=5)
    data, keywords = cases.frame(cell)
    counts = _counts(cases.estimator(cell), data, **keywords)
    without = dataclasses.replace(cell, categories=())
    data, keywords = cases.frame(without)
    plain = _counts(cases.estimator(without), data, **keywords)
    # Sixteen indicator columns, and a model with sixteen non-reference classes.
    assert counts.width == plain.width + 16
    assert (counts.labels, plain.labels) == (16, 1)
    assert counts.parameters == counts.columns * 16
    terms, before = (guard.phase_terms(c, "simulation") for c in (counts, plain))
    # 600 units fit in one chunk at either width.
    assert terms["chunk_cells"] == 16 * before["chunk_cells"]


def test_a_dose_counts_its_density_fit_and_leaves_the_range() -> None:
    rng = np.random.default_rng(0)
    frame = _frame()
    for name in ("A1", "A2"):
        frame[name] = np.where(frame[name].isna(), np.nan, rng.normal(size=len(frame)))
    model = SequentialGComputation(
        {"up": [Shift(0.2, cap=2.0), Shift(0.2, cap=2.0)]}, ratio="density"
    )
    keywords = {**COLUMNS, "continuous_treatment": ["A1", "A2"]}
    counts = _counts(model, frame, **keywords)
    # At least the bin probabilities of both nodes, which the later phases hold too.
    assert counts.density > counts.density_kept > 2 * 8 * len(frame)
    assert guard.phase_terms(counts, "cells")["density"] == counts.density_kept
    assert "continuous treatment node" in str(guard.outside_range(counts))
    binary = _counts(_estimator("gcomp"), _frame(), **COLUMNS)
    without = guard.baseline_prediction(dataclasses.replace(counts, density=0)).predicted
    assert guard.baseline_prediction(counts).predicted > without
    assert "continuous treatment node" not in str(guard.outside_range(binary))


# ------------------------------------------------------------------ the calibration


def _records() -> list[dict[str, Any]]:
    return fit.records(RECORDS)


def test_every_declared_cell_has_its_records() -> None:
    names = {(record["cell"], record["mode"]) for record in _records()}
    traced = {name for name, cell in cases.CELLS.items() if cell.jobs == 1}
    assert names == {(name, "traced") for name in traced} | {
        (name, "resident") for name in cases.CELLS
    }
    assert not set(cases.FIT) & set(cases.CHECK)


def test_the_shipped_constants_are_the_program_of_the_fit_cells() -> None:
    rows = fit.fitted(_records())
    for estimator, phases in guard.CONSTANTS.items():
        assert tuple(phases) == guard.PHASES[estimator]
        for phase, shipped in phases.items():
            expected = fit.fit_constants(fit.readings(rows, estimator, phase))
            assert set(expected) == set(shipped), (estimator, phase)
            for name, value in shipped.items():
                assert value == pytest.approx(expected[name], rel=1e-6), (estimator, phase, name)
        assert fit.measured_range(rows, estimator) == guard.BASELINE_RANGE[estimator]
    assert fit.bootstrap_share(rows) == guard.BOOTSTRAP_SHARE
    assert fit.worker_share(rows) == guard.WORKER_SHARE
    assert guard.BASELINE_MARGIN == MARGIN


def test_every_cell_lies_between_its_peak_and_the_factor() -> None:
    rows = _records()
    for record in rows:
        name = (record["cell"], record["mode"])
        prediction = guard.baseline_prediction(fit.counts(record))
        assert fit.ratio(record) >= 1.0, name
        if record["mode"] == "traced":
            for phase, bytes_ in record["phases"].items():
                predicted = (
                    max(prediction.phases.values())
                    if phase == "other"
                    else (prediction.phases[phase])
                )
                assert guard.BASELINE_MARGIN * predicted >= bytes_, (name, phase)
    assert math.ceil(fit.worst(rows) * 4) / 4 == guard.BASELINE_FACTOR
    assert guard.BASELINE_FACTOR <= 3.5


def test_every_constant_is_set_by_a_reading() -> None:
    """Each kept term, dropped, leaves a fit cell above its prediction."""
    rows = fit.fitted(_records())
    for estimator, phases in guard.CONSTANTS.items():
        for phase, constants in phases.items():
            read = fit.readings(rows, estimator, phase)
            for dropped in constants:
                assert any(
                    sum(constants[k] * terms[k] for k in constants if k != dropped) < peak
                    for _, terms, peak in read
                ), (estimator, phase, dropped)


def test_the_workers_count_every_process_and_a_replicate_for_each_busy_one() -> None:
    (record,) = [
        row for row in _records() if (row["cell"], row["mode"]) == ("gcomp-b20", "resident")
    ]
    base = fit.counts(record)
    assert guard.worker_bytes(base) == 0.0
    assert "bootstrap" in guard.baseline_prediction(base).phases
    four = dataclasses.replace(base, jobs=4)
    share = guard.WORKER_SHARE * guard.replicate_bytes(base)
    assert guard.worker_bytes(four) == 4 * WORKER_BYTES + HELPER_BYTES + 4 * share
    # loky starts every process; at most one is busy per replicate.
    assert guard.worker_bytes(dataclasses.replace(four, bootstrap=2)) == (
        4 * WORKER_BYTES + HELPER_BYTES + 2 * share
    )
    # A policy's history frame imports the dataframe libraries in each busy worker.
    policy = dataclasses.replace(four, policies=four.regimens * four.n_times)
    assert guard.worker_bytes(policy) == pytest.approx(
        4 * WORKER_BYTES
        + HELPER_BYTES
        + 4 * guard.POLICY_WORKER_BYTES
        + 4 * guard.WORKER_SHARE * guard.replicate_bytes(policy)
    )
    # Without a bootstrap nothing runs in a worker.
    assert guard.worker_bytes(dataclasses.replace(four, bootstrap=0)) == 0.0
    message = str(guard.baseline_refusal(guard.baseline_prediction(four), 1, explicit=False))
    assert "n_jobs=1" in message and "the memory available now" in message
    alone = str(guard.baseline_refusal(guard.baseline_prediction(base), 1, explicit=True))
    assert "n_jobs=1" not in alone


def test_the_refusal_names_the_phase_that_sets_the_peak() -> None:
    by_cell = {row["cell"]: fit.counts(row) for row in _records() if row["mode"] == "traced"}
    band = guard.baseline_prediction(by_cell["gcomp-n20w20"])
    assert band.largest == "band"
    assert "simultaneous=False" in str(guard.baseline_refusal(band, 1, explicit=True))
    simulated = guard.baseline_prediction(by_cell["parametric_gformula-c3"])
    assert simulated.largest == "simulation"
    assert "n_derivative_draws" in str(guard.baseline_refusal(simulated, 1, explicit=True))


def test_a_fit_outside_the_measured_range_says_so() -> None:
    counts = fit.counts(_records()[0])
    assert guard.outside_range(counts) is None
    wide = guard.baseline_prediction(dataclasses.replace(counts, n=10**7))
    message = str(guard.baseline_refusal(wide, 1, explicit=True))
    assert "outside the calibrated range" in message
    assert "10,000,000 units" in message
