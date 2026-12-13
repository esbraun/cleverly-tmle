"""What the longitudinal container accepts, and what it refuses rather than guesses at."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn.linear_model
from sklearn.dummy import DummyClassifier

from cleverly import SuperLearner
from cleverly._summary import vocabulary
from cleverly.exceptions import DataError, DataWarning, RefusalReason, WeightingWarning
from cleverly.learners.crossfit import Folds
from cleverly.longitudinal import (
    DynamicRegimen,
    LongitudinalData,
    LongitudinalError,
    Regimen,
    resolve_plans,
    resolve_regimens,
)
from cleverly.longitudinal.sequential import _check_categorical_fold_support


@pytest.fixture(autouse=True)
def _no_cost_check(monkeypatch: pytest.MonkeyPatch) -> None:
    """The cost check off: its plan step repeats the draws and calls these tests count, so the
    counts below are the fit's own (X138)."""
    from cleverly.learners import _cost

    monkeypatch.setattr(_cost, "COSTS", {})


def panel(n: int = 40, *, seed: int = 0) -> pd.DataFrame:
    """A small, valid two-time-point panel with monotone censoring."""
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal(n)
    a1 = rng.integers(0, 2, n).astype(float)
    c1 = (rng.random(n) < 0.8).astype(float)
    l2 = np.where(c1 == 1, rng.standard_normal(n), np.nan)
    a2 = np.where(c1 == 1, rng.integers(0, 2, n).astype(float), np.nan)
    c2 = np.where(c1 == 1, (rng.random(n) < 0.9).astype(float), np.nan)
    observed = (c1 == 1) & (c2 == 1)
    y = np.where(observed, rng.integers(0, 2, n).astype(float), np.nan)
    return pd.DataFrame({"W1": w1, "A1": a1, "C1": c1, "L2": l2, "A2": a2, "C2": c2, "Y": y})


#: The column declaration :func:`panel` answers to, shared by the container tests and by
#: the fits that go through ``LTMLE`` rather than restated at each of them.
COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}


def build(frame: pd.DataFrame, **overrides: Any) -> LongitudinalData:
    return LongitudinalData.from_frame(frame, **{**COLUMNS, **overrides})


def test_reads_the_panel() -> None:
    data = build(panel())
    assert data.n_times == 2
    assert data.baseline_names == ("W1",)
    assert data.time_varying_names == ((), ("L2",))
    assert data.family == "binomial"
    assert data.has_censoring


def test_refuses_column_names_that_are_not_strings() -> None:
    """A role naming a column by an integer is refused by name, not with a raw TypeError
    (X164-F4); an unused integer-named column is left alone."""
    frame = panel()
    index = {name: position for position, name in enumerate(frame.columns)}
    renamed = frame.rename(columns=index)
    columns = {
        "outcome": index["Y"],
        "treatment": [index["A1"], index["A2"]],
        "baseline": [index["W1"]],
        "time_varying": [[], [index["L2"]]],
        "censoring": [index["C1"], index["C2"]],
    }
    with pytest.raises(
        DataError, match=r"outcome= names the column 6, which is not a string; .*astype\(str\)"
    ):
        LongitudinalData.from_frame(renamed, **columns)
    restored = renamed.copy()
    restored.columns = restored.columns.astype(str)
    named = {
        key: (
            str(value)
            if isinstance(value, int)
            else [[str(c) for c in block] for block in value]
            if key == "time_varying"
            else [str(c) for c in value]
        )
        for key, value in columns.items()
    }
    assert LongitudinalData.from_frame(restored, **named).n_times == 2
    with pytest.raises(DataError, match=r"treatment= names the column 1,"):
        build(frame, treatment=[1, "A2"])
    assert build(frame.assign(**{"0": 0.0}).rename(columns={"0": 0})).n_times == 2


def test_masks_line_up_with_the_recursion() -> None:
    """``at_risk(t)`` at one node is the set the *previous* node is fitted on.

    That identity is what makes the backward recursion close, so it is checked here
    rather than left as a comment in the estimator.
    """
    data = build(panel())
    plan = (1.0, 1.0)
    for time in range(1, data.n_times):
        np.testing.assert_array_equal(data.at_risk(plan, time + 1), data.following(plan, time))
    np.testing.assert_array_equal(data.at_risk(plan, 1), np.ones(data.n, dtype=bool))


def test_history_grows_one_block_at_a_time() -> None:
    data = build(panel())
    assert data.covariate_history(1).shape == (data.n, 1)
    assert data.covariate_history(2).shape == (data.n, 2)
    # The mechanism at the second node conditions on the first treatment; the censoring
    # model at the same node additionally conditions on the second.
    assert data.history_design(2).shape == (data.n, 3)
    assert data.history_design(2, include_current=True).shape == (data.n, 4)
    at_regimen = data.history_design(2, treatment=(1.0, 0.0), include_current=True)
    np.testing.assert_array_equal(at_regimen[:, -2], np.ones(data.n))
    np.testing.assert_array_equal(at_regimen[:, -1], np.zeros(data.n))


class TestWhatARuleIsHandedAndWhatItMayReturn:
    """The contract between a dynamic rule and the container, checked from both ends."""

    def test_the_history_names_are_the_history_columns(self) -> None:
        """Otherwise the frame a rule reads is silently mislabelled.

        The correspondence is an accident of two independent loops -- the matrix skips a
        zero-width block and a zero-width block's names are the empty tuple -- so it holds
        until someone reorders one of them. A rule handed a mislabelled frame reads the
        wrong covariate and returns a perfectly valid-looking arm, which is exactly the
        kind of wrongness no downstream assertion can see.
        """
        data = build(panel())
        for time in range(1, data.n_times + 1):
            assert len(data.history_names(time)) == data.covariate_history(time).shape[1]
        assert data.history_names(1) == ("W1",)
        assert data.history_names(2) == ("W1", "L2")

    def test_the_baseline_frame_is_the_baseline_and_nothing_else(self) -> None:
        """What a working model's design is handed, and why it stops at ``W``.

        ``m(a-bar, V; beta)`` summarises ``E[Y^a-bar | V]``, so ``V`` has to be
        pre-treatment: a design reading ``L2`` would be conditioning on a consequence of
        the first node's arm, which is a different parameter. Kept out by omission rather
        than by a check, exactly as ``history_frame`` keeps the treatment out.
        """
        data = build(panel())
        frame = data.baseline_frame()
        assert tuple(frame.columns) == data.baseline_names == ("W1",)
        assert "L2" not in frame.columns
        assert "A1" not in frame.columns and "Y" not in frame.columns
        np.testing.assert_array_equal(np.asarray(frame["W1"]), data.baseline[:, 0])

    def test_a_rule_sees_the_history_and_nothing_else(self) -> None:
        """No outcome and no observed treatment, enforced by what the frame contains.

        Reading ``Y`` is not an intervention, and reading ``A1`` is a different object:
        under the regimen the earlier treatment is what the rule itself assigned, so a
        rule reading the *observed* one would be reading the treatment of a unit that
        deviated. Both are kept out by omission rather than by a check, which is what
        this pins.
        """
        from cleverly.longitudinal import LTMLE

        seen: list[list[str]] = []

        def watcher(history: Any) -> Any:
            seen.append(list(history.columns))
            return np.zeros(len(history))

        LTMLE(
            [DynamicRegimen("watched", (watcher, watcher), rule_kind="known")],
            outcome_learner=sklearn.linear_model.LinearRegression(),
            pseudo_learner=sklearn.linear_model.LinearRegression(),
            treatment_learner=SuperLearner(
                [
                    DummyClassifier(strategy="prior"),
                    sklearn.linear_model.LogisticRegression(max_iter=1000),
                ],
                task="classification",
                n_folds=2,
                random_state=0,
            ),
            n_folds=2,
            learner_folds=2,
            random_state=0,
        ).fit(panel(n=200, seed=1), **COLUMNS)
        assert seen == [["W1"], ["W1", "L2"]]

    def test_refuses_a_rule_that_returns_the_wrong_number_of_rows(self) -> None:
        data = build(panel())
        regimen = DynamicRegimen("short", (lambda history: np.zeros(3), 0.0), rule_kind="known")
        with pytest.raises(DataError, match="one arm per row"):
            regimen.assignment(data)

    def test_refuses_a_rule_that_returns_an_unknown_label(self) -> None:
        data = build(panel())
        regimen = DynamicRegimen(
            "dose", (lambda history: np.full(data.n, 0.5), 0.0), rule_kind="known"
        )
        with pytest.raises(DataError, match=r"assigns 0.5 at time 1.*levels"):
            resolve_plans((regimen,), data)

    def test_a_rule_that_raises_says_which_columns_it_had(self) -> None:
        """The commonest trap: one rule broadcast to every node, reading a late covariate.

        ``lambda h: h["L2"]`` is a perfectly good rule at the second node and a
        ``KeyError`` at the first, so the message has to name the node and the columns
        rather than let a bare ``KeyError`` surface.
        """
        data = build(panel())
        regimen = DynamicRegimen(
            "too early", (lambda history: history["L2"],) * 2, rule_kind="known"
        )
        with pytest.raises(DataError, match=r"time 1 .*raised KeyError"):
            regimen.assignment(data)
        with pytest.raises(DataError, match=r"\['W1'\]"):
            regimen.assignment(data)

    def test_a_rule_is_not_asked_to_answer_for_a_censored_unit(self) -> None:
        """Off the recorded set the history is the zero fill, so the arm is coerced.

        Not validated, coerced: such a row is masked out of every regression and every
        influence curve, so the only way its arm could matter is by putting a ``nan`` into
        a design matrix a learner is then called on. A rule that divides by a filled zero
        is the realistic way that happens.  ``L2 / L2`` is exactly that rule and nothing
        else: a valid arm of ``1`` wherever ``L2`` was recorded, and ``0 / 0`` -- ``nan``
        -- on precisely the rows the fill created.
        """
        data = build(panel())
        regimen = DynamicRegimen(
            "reciprocal",
            (0.0, lambda history: history["L2"] / history["L2"]),
            rule_kind="known",
        )
        assigned = regimen.assignment(data)
        (plan,) = resolve_plans((regimen,), data)
        censored = ~data.uncensored_through(1)
        assert censored.any()
        np.testing.assert_array_equal(assigned[censored, 1], None)
        np.testing.assert_array_equal(plan.values[censored, 1], 0.0)


def test_the_fill_for_censored_rows_carries_no_information() -> None:
    """The zero-fill is confined to rows nothing reads, and cannot encode anything.

    The container zero-fills the covariates of a unit censored before the node, so that
    a learner can be *called* on the whole matrix in one pass.  Two things together make
    that safe, and both are checked: the fill lands only where the unit is not at risk,
    and the container refuses a recorded value there in the first place
    (``test_refuses_a_node_recorded_after_censoring``), so there is no number for the
    fill to have replaced.
    """
    data = build(panel())
    reachable = data.uncensored_through(1)
    design = data.covariate_history(2)
    assert np.all(np.isfinite(design))
    np.testing.assert_array_equal(design[~reachable, 1], 0.0)
    np.testing.assert_array_equal(design[reachable, 1], data.time_varying[1][reachable, 0])


def test_the_fill_cannot_reach_the_estimate() -> None:
    """The claim the module docstring makes: replace the filled entries, get the same fit.

    ``data.py`` said this test existed; it did not. What was checked was *where* the fill
    lands, which is a statement about the container. This is the statement about the
    estimator, and it is the one that would fail if a mask slipped: the filled rows flow
    into ``covariate_history`` and hence into every mechanism model's training matrix, and
    only ``fit_mask=at_risk`` keeps them inert. Fill with something wild rather than
    something plausible, so a leak is a visible move rather than a rounding difference.

    A **dynamic rule** is in the regimen dict for the same reason, and it makes the test
    sharper than it was: the rule reads ``L2``, so replacing the filled entries with
    ``1e6`` flips the arm it assigns on every one of those rows. If a filled row could
    reach the estimate, this is not a rounding difference but the opposite arm.
    """
    from cleverly.longitudinal import LTMLE

    regimens: dict[str, Any] = {
        "always": 1,
        "never": 0,
        "treat if l2 rises": DynamicRegimen(
            "treat if l2 rises",
            (0, lambda history: (history["L2"] > 0.0).astype(float)),
            rule_kind="known",
        ),
    }
    frame = panel(n=400, seed=3)
    settings: dict[str, Any] = {
        "outcome_learner": sklearn.linear_model.LinearRegression(),
        "pseudo_learner": sklearn.linear_model.LinearRegression(),
        "treatment_learner": sklearn.linear_model.LogisticRegression(max_iter=1000),
        "n_folds": 2,
        "learner_folds": 2,
        "random_state": 0,
    }
    plain = LTMLE(regimens, **settings).fit(frame, **COLUMNS)

    # Every node after a unit's censoring time is nan and stays nan -- the container
    # refuses a recorded value there.  What the fill replaces those nans with is what is
    # under test, so it is reached through the built container rather than the frame.
    data = LongitudinalData.from_frame(frame, **COLUMNS)
    perturbed = [block.copy() for block in data.time_varying]
    censored = ~data.uncensored_through(1)
    assert censored.any()
    perturbed[1][censored, 0] = 1e6
    moved = LTMLE(regimens, **settings).fit(
        dataclasses.replace(data, time_varying=tuple(perturbed))
    )
    for name in plain:
        assert plain.psi(name) == moved.psi(name)
        np.testing.assert_array_equal(plain.influence_curves[name], moved.influence_curves[name])


def test_refuses_a_unit_that_returns_after_censoring() -> None:
    frame = panel()
    frame.loc[frame.index[0], ["C1", "C2"]] = [0.0, 1.0]
    with pytest.raises(DataError, match="monotone"):
        build(frame)


def test_refuses_a_node_recorded_after_censoring() -> None:
    frame = panel()
    censored = frame.index[frame["C1"] == 0][0]
    frame.loc[censored, "L2"] = 0.3
    with pytest.raises(DataError, match="had already left the study"):
        build(frame)


def test_refuses_a_node_missing_before_censoring() -> None:
    frame = panel()
    present = frame.index[frame["C1"] == 1][0]
    frame.loc[present, "A2"] = np.nan
    with pytest.raises(DataError, match="still in the study"):
        build(frame)


def test_refuses_an_outcome_missing_for_any_other_reason() -> None:
    """A missing outcome on an uncensored unit is a node, not an absence."""
    frame = panel()
    complete = frame.index[(frame["C1"] == 1) & (frame["C2"] == 1)][0]
    frame.loc[complete, "Y"] = np.nan
    with pytest.raises(DataError, match="never censored but have no"):
        build(frame)


def test_encodes_a_three_level_treatment_at_one_node() -> None:
    frame = panel()
    frame.loc[frame.index[0], "A1"] = 2.0
    data = build(frame)
    assert data.treatment_levels[0] == (0.0, 1.0, 2.0)
    assert set(data.treatment[:, 0]) == {0.0, 1.0, 2.0}
    assert data.treatment_levels[1] == (0.0, 1.0)


def test_each_node_keeps_its_own_string_labels() -> None:
    frame = panel()
    frame["A1"] = frame["A1"].map({0.0: "none", 1.0: "standard"})
    frame.loc[frame.index[0], "A1"] = "intensive"
    frame["A2"] = frame["A2"].map({0.0: "stop", 1.0: "continue"})
    data = build(frame)
    assert data.treatment_levels == (
        ("intensive", "none", "standard"),
        ("continue", "stop"),
    )
    (plan,) = resolve_plans(resolve_regimens({"step down": ("standard", "stop")}, 2), data)
    np.testing.assert_array_equal(plan.values[:, 0], 2.0)
    reachable = data.uncensored_through(1)
    np.testing.assert_array_equal(plan.values[reachable, 1], 1.0)
    np.testing.assert_array_equal(plan.values[~reachable, 1], 0.0)


def test_a_crossfit_refuses_a_training_fold_without_every_level() -> None:
    from cleverly.longitudinal import LTMLE, LongitudinalError

    frame = panel(n=80)
    present = frame.index[frame["A2"].notna()][0]
    frame.loc[present, "A2"] = 2.0
    with pytest.raises(
        LongitudinalError,
        match=r"treatment node 'A2'.*level.*2.0.*training fold",
    ) as caught:
        LTMLE(
            {"observed third arm": (0, 2)},
            outcome_learner=sklearn.linear_model.LinearRegression(),
            pseudo_learner=sklearn.linear_model.LinearRegression(),
            treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
            n_folds=2,
            learner_folds=2,
            random_state=0,
        ).fit(frame, **COLUMNS)
    message = str(caught.value)
    assert (
        "The split reads no treatment, outcome or covariate, so trying fold counts or "
        "seeds until one fits would choose the partition by the values it must not read." in message
    )
    assert (
        "Fit in sample (CrossFitting(enabled=False), or n_folds=1 on the engine), or collect "
        "more observations at the rare level"
    ) in message


def test_single_fold_categorical_support_advice_starts_a_sentence() -> None:
    """The no-cross-fit branch gives a grammatical remedy without fold advice."""
    target = np.array([0.0, 1.0, 2.0])
    eligible = np.array([True, True, False])

    with pytest.raises(LongitudinalError) as caught:
        _check_categorical_fold_support(
            target,
            eligible,
            Folds.single(len(target)),
            classes=(0.0, 1.0, 2.0),
            levels=("low", "medium", "high"),
            node_name="A1",
        )

    message = str(caught.value)
    assert ". Collect more observations at the rare level" in message
    assert "fold count" not in message and "n_folds" not in message


def test_a_binary_node_keeps_the_degenerate_fold_fallback() -> None:
    """The fold-support check starts at three levels, and this is the boundary.

    A two-level node whose rarer arm is missing from a training fold reaches the
    diagnosis it always did -- ``prepare_node``'s "no unit followed regimen" -- rather
    than the categorical refusal, because ``predict_probabilities`` delegates to
    ``predict_mean`` at two classes and that fallback is a documented behaviour rather
    than an accident.  Deleting the ``len(classes) < 3`` early return turns this red.
    """
    from cleverly.longitudinal import LTMLE, LongitudinalError

    # A larger panel than the file's other fixtures use. At n=80, the same seed that
    # zeroes out A2's rarer level also leaves C2's rarer censoring class thin enough
    # that the censoring learner's own inner split degenerates first, which is a
    # collision with the unstratified outer split rather than anything this test is
    # about. n=160 keeps that class populated while still reaching the "treat
    # throughout" regimen with no follower.
    frame = panel(n=160)
    frame.loc[frame["A2"] == 1.0, "A2"] = 0.0
    with pytest.raises(LongitudinalError, match="no unit followed regimen") as caught:
        LTMLE(
            {"treat throughout": (1, 1)},
            outcome_learner=sklearn.linear_model.LinearRegression(),
            pseudo_learner=sklearn.linear_model.LinearRegression(),
            treatment_learner=SuperLearner(
                [
                    DummyClassifier(strategy="prior"),
                    sklearn.linear_model.LogisticRegression(max_iter=1000),
                ],
                task="classification",
                n_folds=2,
                random_state=0,
            ),
            n_folds=2,
            learner_folds=2,
            random_state=0,
        ).fit(frame, **COLUMNS)
    message = str(caught.value)
    assert (
        "The split reads no treatment, outcome or covariate, so trying fold counts or "
        "seeds until one fits would choose the partition by the values it must not read." in message
    )
    assert (
        "Fit in sample (CrossFitting(enabled=False), or n_folds=1 on the engine), or choose a "
        "supported regimen"
    ) in message


def test_the_refusal_names_the_arms_a_rule_wanted() -> None:
    """``prepare_node``'s hint, in the analyst's labels rather than in dense codes.

    Counting the rows whose code is ``1`` and calling them "arm 1" names whichever label
    sorts second, so on this node it would say ``standard`` while meaning something else
    entirely -- and would say nothing at all about the two arms it did not count.  No
    test reached this message before, which is how it stayed wrong.
    """
    from cleverly.longitudinal import LTMLE, LongitudinalError

    frame = panel(n=120)
    frame["A2"] = frame["A2"].map({0.0: "none", 1.0: "standard"})
    # ``intensive`` exists at the node, but only on units that took ``A1 = 1`` -- so the
    # rule below asks for it from the followers of ``A1 = 0``, of whom none received it.
    treated_first = frame.index[(frame["C1"] == 1.0) & (frame["A1"] == 1.0)][:4]
    assert len(treated_first) == 4
    frame.loc[treated_first, "A2"] = "intensive"
    with pytest.raises(LongitudinalError, match=r"assigned 'intensive' to \d+, 'none' to 0"):
        LTMLE(
            [
                DynamicRegimen(
                    "escalate",
                    (0, lambda history: np.full(len(history), "intensive")),
                    rule_kind="known",
                )
            ],
            outcome_learner=sklearn.linear_model.LinearRegression(),
            pseudo_learner=sklearn.linear_model.LinearRegression(),
            treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
            n_folds=1,
            random_state=0,
        ).fit(frame, **COLUMNS)


def test_an_unknown_label_names_the_first_offending_value() -> None:
    """The vectorised encoder's refusal is the loop's, value for value.

    ``encode_assignment`` compares one level at a time rather than looking up one row at
    a time, so "which value was wrong" is recovered from the unmatched rows rather than
    from the position the loop stopped at.  It must still be the *first* such row, since
    that is the one an analyst reading a rule will look at.
    """
    frame = panel()
    frame["A1"] = frame["A1"].map({0.0: "none", 1.0: "standard"})
    data = build(frame)
    with pytest.raises(DataError, match=r"assigns 'intensive' at time 1.*\['none', 'standard'\]"):
        data.encode_assignment(np.asarray([["intensive", 0.0]] * data.n, dtype=object), "typo")


def test_encoding_ignores_labels_on_rows_with_no_decision_left() -> None:
    """A censored row is filled rather than validated, vectorised exactly as it was.

    The rule that produced it was handed a zero-filled history, so whatever it returned
    there is meaningless; refusing on it would reject a perfectly good regimen because of
    rows no regression reads.
    """
    frame = panel()
    data = build(frame)
    censored = ~data.uncensored_through(1)
    assert censored.any(), "the panel must censor somebody for this to test anything"
    assignment = np.empty((data.n, 2), dtype=object)
    assignment[:, 0] = 1.0
    assignment[:, 1] = 1.0
    assignment[censored, 1] = "not a level at all"
    encoded = data.encode_assignment(assignment, "survives the filler")
    np.testing.assert_array_equal(encoded[:, 0], np.ones(data.n))
    np.testing.assert_array_equal(encoded[censored, 1], 0.0)
    np.testing.assert_array_equal(encoded[~censored, 1], 1.0)


def test_a_coarse_numeric_node_warns_that_its_values_became_unordered_arms() -> None:
    """A dose column is estimable as arms, but that is unlikely to be what was meant.

    The reading is the analyst's to choose -- the same judgement
    ``MIN_CONTINUOUS_LEVELS`` already records for a point treatment -- so this warns
    rather than refusing.  What it must not do is stay silent: LTMLE has no
    ``treatment_kind=`` to declare the other reading with, so a reader who typed a dose
    gets arms and no notice that the spacing was discarded.
    """
    frame = panel()
    rng = np.random.default_rng(3)
    frame["A1"] = rng.integers(0, 12, len(frame)).astype(float)
    with pytest.warns(DataWarning, match=r"'A1' is numeric and takes 12 distinct values"):
        build(frame)


def test_too_many_levels_does_not_name_a_keyword_ltmle_lacks() -> None:
    """The remedy has to be one this entry point can act on.

    ``treatment_kind='continuous'`` is a ``CausalData`` keyword; ``LTMLE`` does not take
    it, so the shared encoder's default suggestion would send the reader to an argument
    that does not exist here.
    """
    frame = panel(n=200)
    rng = np.random.default_rng(4)
    frame["A1"] = rng.integers(0, 40, len(frame)).astype(float)
    with (
        pytest.raises(DataError, match="above the limit of 20") as raised,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore", DataWarning)
        build(frame)
    assert "treatment_kind" not in str(raised.value)
    assert "continuous_treatment=" in str(raised.value)
    assert "modified treatment policy" in str(raised.value)


def test_refuses_a_column_used_twice() -> None:
    with pytest.raises(DataError, match="more than one node"):
        build(panel(), baseline=["W1", "A1"])


def test_refuses_a_censoring_column_per_node_mismatch() -> None:
    with pytest.raises(DataError, match="one censoring column per time point"):
        build(panel(), censoring=["C1"])


def test_works_without_censoring_columns() -> None:
    frame = panel()
    frame = frame[frame["C1"] * frame["C2"] == 1].reset_index(drop=True)
    data = build(frame, censoring=None)
    assert not data.has_censoring
    assert data.uncensored.all()


class TestRegimens:
    def test_scalar_broadcasts_across_the_nodes(self) -> None:
        (always,) = resolve_regimens({"always": 1}, 3)
        assert always.values == (1.0, 1.0, 1.0)

    def test_keeps_declaration_order(self) -> None:
        regimens = resolve_regimens({"b": 0, "a": 1}, 2)
        assert [regimen.label for regimen in regimens] == ["b", "a"]

    def test_refuses_a_plan_of_the_wrong_length(self) -> None:
        with pytest.raises(DataError, match="assigns 3 arm"):
            resolve_regimens({"odd": (1, 0, 1)}, 2)

    def test_accepts_categorical_labels(self) -> None:
        assert Regimen("dose", ("high", "low")).values == ("high", "low")

    def test_a_rule_that_reads_the_history_is_a_dynamic_regimen(self) -> None:
        """This used to be a refusal, and the shape of the replacement is the point.

        A declared plan of rules comes back a ``DynamicRegimen`` rather than a
        ``Regimen`` -- so which class ``resolve_regimens`` returns *is* the statement
        about whether the followers are a fixed slice or a set this sample determines.
        A bare callable is no longer broadcast: it carries no declaration, and
        ``tests/unit/test_regimen_rule_declarations.py`` pins its refusal.
        """
        rule = DynamicRegimen("dynamic", (lambda history: history["W"],) * 2, rule_kind="known")
        resolved = resolve_regimens({"dynamic": rule}, 2)
        assert isinstance(resolved[0], DynamicRegimen)
        assert len(resolved[0].plan) == 2
        assert all(callable(node) for node in resolved[0].plan)

    def test_a_plan_with_no_rule_in_it_stays_static(self) -> None:
        """The load-bearing half of the previous test.

        A static plan must come back a ``Regimen``, because that is what keeps it on the
        broadcast path whose arithmetic is bit-for-bit what it was before rules existed.
        """
        assert isinstance(resolve_regimens({"early": (1, 0)}, 2)[0], Regimen)

    def test_a_plan_may_mix_a_constant_node_with_a_rule(self) -> None:
        rule = DynamicRegimen("then decide", (1, lambda history: history["L2"]), rule_kind="known")
        resolved = resolve_regimens([rule], 2)
        assert isinstance(resolved[0], DynamicRegimen)
        assert resolved[0].plan[0] == 1.0
        assert resolved[0].is_rule(2) and not resolved[0].is_rule(1)

    def test_an_array_plan_is_read_as_a_plan(self) -> None:
        """A numpy plan is a plan, and must not be diagnosed as a dynamic rule.

        ``np.ndarray`` does not register as a ``collections.abc.Sequence``, so a type
        test on that alone sends an ordinary plan to the message about rules -- the right
        refusal for the wrong input, which is worse than no message at all.
        """
        resolved = resolve_regimens({"early": np.array([1.0, 0.0])}, 2)
        assert resolved[0].values == (1.0, 0.0)

    def test_refuses_a_plan_that_is_neither_arm_nor_sequence(self) -> None:
        with pytest.raises(DataError, match="must be a treatment label"):
            resolve_regimens({"odd": object()}, 2)

    def test_refuses_no_regimens_at_all(self) -> None:
        with pytest.raises(DataError, match="needs regimens="):
            resolve_regimens(None, 2)

    def test_refuses_an_empty_mapping(self) -> None:
        with pytest.raises(DataError, match="no regimen reports no parameter"):
            resolve_regimens({}, 2)

    def test_refuses_a_duplicate_label(self) -> None:
        with pytest.raises(DataError, match="appears twice"):
            resolve_regimens([Regimen("a", (1.0, 1.0)), Regimen("a", (0.0, 0.0))], 2)

    def test_refuses_a_sequence_of_non_regimens(self) -> None:
        with pytest.raises(DataError, match="must hold Regimen or DynamicRegimen objects"):
            resolve_regimens([(1.0, 1.0)], 2)

    def test_refuses_a_spec_that_is_neither_mapping_nor_sequence(self) -> None:
        with pytest.raises(DataError, match="must be a mapping or a sequence"):
            resolve_regimens(1.0, 2)

    def test_refuses_a_plan_with_no_nodes(self) -> None:
        with pytest.raises(DataError, match="assigns no treatment at any time point"):
            Regimen("empty", ())

    def test_a_single_regimen_object_is_accepted(self) -> None:
        assert resolve_regimens(Regimen("a", (1.0, 0.0)), 2)[0].label == "a"


class TestObservationWeights:
    """A weight is a property of the unit, read exactly as the point-treatment container reads it.

    The whole intake is shared: this container and the point-treatment one both call
    ``_prepare_weights``, which resolves the kind, validates and normalises the column, warns
    about the two readings that need it, and records the :class:`WeightSpec`.  That is
    deliberate, because what a weight *means* cannot differ between one time point and
    several.  What these pin is that the container reaches that function at all, and reaches
    it with the column it was handed.  ``tests/unit/test_weight_intake.py`` pins the shared
    contract itself.
    """

    def test_no_weights_is_a_vector_of_ones(self) -> None:
        data = build(panel())
        assert not data.is_weighted
        np.testing.assert_array_equal(data.weights, np.ones(data.n))
        assert data.effective_n == pytest.approx(float(data.n))
        assert "unweighted" in data.weight_report().summary()

    def test_weights_are_normalised_to_mean_one(self) -> None:
        frame = panel().assign(w=lambda f: 2.5 + 0.75 * f["A1"])
        data = build(frame, weights="w")
        supplied = np.asarray(frame["w"], dtype=float)
        assert data.is_weighted
        assert float(np.mean(data.weights)) == pytest.approx(1.0)
        # The tilt is the *relative* weight, so what is stored is the supplied column
        # rescaled -- and the scale it was rescaled by is recoverable from the spec.
        np.testing.assert_allclose(data.weights, supplied / supplied.mean(), rtol=1e-12)
        assert data.weight_spec.scale == pytest.approx(float(supplied.mean()))
        assert data.weights_name == "w"

    def test_the_report_is_kish(self) -> None:
        frame = panel().assign(w=lambda f: 1.0 + 2.5 * (f["A1"] == 1))
        data = build(frame, weights="w")
        w = np.asarray(frame["w"], dtype=float)
        expected = float(w.sum() ** 2 / np.square(w).sum())
        report = data.weight_report()
        assert report.effective_n == pytest.approx(expected)
        assert data.effective_n == pytest.approx(expected)
        assert report.design_effect == pytest.approx(data.n / expected)
        estimand = report.summary(detail="full").section(vocabulary.WEIGHT_ESTIMAND).lines
        assert "weight-tilted population" in estimand[0]

    def test_estimated_weights_are_recorded(self) -> None:
        data = build(
            panel().assign(w=lambda f: 1.0 + 0.6 * f["A1"]), weights="w", weights_estimated=True
        )
        assert data.weight_spec.estimated
        assert "estimated" in data.weight_report().summary()

    def test_frequency_weights_are_refused(self) -> None:
        """Counts are a different experiment: they change what ``n`` means."""
        with pytest.raises(DataError, match="frequency"):
            build(panel().assign(w=2.0), weights="w", weights_type="frequency")

    def test_an_unknown_weights_type_names_the_two_it_knows(self) -> None:
        with pytest.raises(DataError, match="unknown weights_type"):
            build(panel().assign(w=1.0), weights="w", weights_type="replicate")

    @pytest.mark.parametrize(
        "column,message",
        [
            (lambda f: np.where(f["A1"] == 1, -1.0, 1.0), "negative"),
            (lambda f: np.where(f["A1"] == 1, np.nan, 1.0), "missing or non-finite"),
            (lambda f: np.zeros(len(f)), "sums to zero"),
        ],
    )
    def test_a_weight_that_is_not_one_is_refused(self, column: Any, message: str) -> None:
        with pytest.raises(DataError, match=message):
            build(panel().assign(w=column), weights="w")

    def test_a_missing_weight_column_is_named(self) -> None:
        with pytest.raises(DataError, match="columns not found"):
            build(panel(), weights="nope")

    def test_count_looking_weights_warn(self) -> None:
        rng = np.random.default_rng(0)
        frame = panel().assign(w=rng.integers(1, 5, size=40).astype(float))
        with pytest.warns(WeightingWarning, match="counts"):
            build(frame, weights="w")

    def test_concentrated_weights_warn_at_construction(self) -> None:
        # A design effect above four: the estimate rests on a small part of the sample, and
        # every sample-size-dependent setting -- g_bounds="auto" above all -- is resolved
        # from that smaller number rather than from the row count.
        heavy = np.where(np.arange(40) < 2, 50.5, 1.0)
        with pytest.warns(WeightingWarning, match="concentrated"):
            build(panel().assign(w=heavy), weights="w")

    def test_a_weight_column_changes_the_fingerprint_of_the_data(self) -> None:
        """Two fits differing only in the weights are different fits, and say so."""
        from cleverly.provenance import fingerprint_array

        plain = build(panel())
        weighted = build(panel().assign(w=lambda f: 1.0 + 0.6 * f["A1"]), weights="w")
        assert fingerprint_array(plain.weights) != fingerprint_array(weighted.weights)


class TestTheContainerRefusesByName:
    """The branches of ``LongitudinalData`` with no test, one per message."""

    def test_refuses_something_that_is_not_a_dataframe(self) -> None:
        with pytest.raises(DataError, match="pandas or polars DataFrame"):
            build(np.zeros((10, 3)))  # type: ignore[arg-type]

    def test_refuses_an_empty_treatment_list(self) -> None:
        with pytest.raises(DataError, match="at least one node"):
            build(panel(), treatment=[], time_varying=[], censoring=[])

    def test_names_the_columns_it_could_not_find(self) -> None:
        with pytest.raises(DataError, match="columns not found"):
            build(panel(), baseline=["nope"])

    def test_refuses_too_few_observations(self) -> None:
        with pytest.raises(DataError, match="at least 10 observations"):
            build(panel(n=9))

    def test_refuses_an_empty_baseline(self) -> None:
        with pytest.raises(DataError, match="baseline= is empty") as caught:
            build(panel(), baseline=[])
        assert caught.value.refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert caught.value.refusal.roadmap == "X63"

    def test_refuses_a_time_varying_block_per_node_mismatch(self) -> None:
        with pytest.raises(DataError, match="one \\(possibly empty\\) list per time point"):
            build(panel(), time_varying=[["L2"]])

    def test_refuses_an_unknown_family(self) -> None:
        with pytest.raises(DataError, match="family must be"):
            build(panel(), family="poisson")

    def test_refuses_a_non_binary_binomial_outcome(self) -> None:
        frame = panel()
        complete = frame.index[frame["Y"].notna()][0]
        frame.loc[complete, "Y"] = 4.0
        with pytest.raises(DataError, match="requires a 0/1 outcome"):
            build(frame, family="binomial")

    def test_refuses_a_non_binary_censoring_column(self) -> None:
        frame = panel()
        frame.loc[frame.index[0], "C1"] = 2.0
        with pytest.raises(DataError, match="still under observation after that time"):
            build(frame)

    def test_refuses_a_censoring_value_missing_while_under_observation(self) -> None:
        frame = panel()
        frame.loc[frame.index[0], "C1"] = np.nan
        with pytest.raises(DataError, match="were still under observation"):
            build(frame)

    def test_refuses_a_history_outside_the_node_range(self) -> None:
        data = build(panel())
        with pytest.raises(DataError, match="outside 1\\.\\.2"):
            data.covariate_history(3)

    def test_drops_a_constant_time_varying_covariate(self) -> None:
        """Screened on the same terms as a baseline covariate, and for a sharper reason.

        ``covariate_history`` stacks every block into one design, so a constant ``L_t``
        makes the history matrix singular at that node and at every node after it.  The
        screen runs on the rows still under observation: a censored unit's block is
        ``nan``, which is not missing data to be refused but a node that does not exist.
        """
        frame = panel()
        frame["const"] = np.where(frame["C1"] == 1, 1.0, np.nan)
        data = build(frame, time_varying=[[], ["L2", "const"]])
        assert data.time_varying_names == ((), ("L2",))
        assert "const" in data.dropped_covariates


def survival_panel(n: int = 60, *, seed: int = 0) -> pd.DataFrame:
    """A small, valid two-time-point panel with an absorbing event at each node.

    Two exits rather than one, which is the whole of what the container gains: a unit
    leaves by being censored *or* by having the event, and after either it has no further
    nodes.  The event's ``1`` is carried forward, which is what a wide survival frame
    looks like in practice.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.standard_normal(n)
    a1 = rng.integers(0, 2, n).astype(float)
    c1 = (rng.random(n) < 0.85).astype(float)
    y1 = np.where(c1 == 1, (rng.random(n) < 0.3).astype(float), np.nan)
    at_risk = (c1 == 1) & (y1 == 0)
    l2 = np.where(at_risk, rng.standard_normal(n), np.nan)
    a2 = np.where(at_risk, rng.integers(0, 2, n).astype(float), np.nan)
    c2 = np.where(at_risk, (rng.random(n) < 0.9).astype(float), np.nan)
    observed = at_risk & (c2 == 1)
    y2 = np.where(observed, (rng.random(n) < 0.4).astype(float), np.nan)
    y2 = np.where(y1 == 1, 1.0, y2)
    return pd.DataFrame(
        {"W1": w1, "A1": a1, "C1": c1, "Y1": y1, "L2": l2, "A2": a2, "C2": c2, "Y2": y2}
    )


SURVIVAL_COLUMNS: dict[str, Any] = {**COLUMNS, "outcome": ["Y1", "Y2"]}


def build_survival(frame: pd.DataFrame, **overrides: Any) -> LongitudinalData:
    return LongitudinalData.from_frame(frame, **{**SURVIVAL_COLUMNS, **overrides})


class TestASurvivalOutcome:
    """One event indicator per node, and the risk set it moves."""

    def test_a_sequence_of_outcome_columns_declares_survival(self) -> None:
        data = build_survival(survival_panel())
        assert data.is_survival
        assert data.event_names == ("Y1", "Y2")
        assert data.family == "binomial"
        # A single name is still an end-of-study outcome, and says so.
        assert not build(panel()).is_survival

    def test_the_masks_line_up_with_the_recursion(self) -> None:
        """``at_risk(t + 1) == following(t) & event-free at t``.

        The end-of-study identity is the special case where nobody leaves by the event,
        and ``test_masks_line_up_with_the_recursion`` above pins that one unedited.  This
        is the general statement, and the direction of the inclusion matters as much as
        the equality: the failures at ``t`` are in ``following(t)`` and not in
        ``at_risk(t + 1)``, because node ``t``'s regression is what observes them.
        """
        data = build_survival(survival_panel())
        plan = [1.0, 1.0]
        for time in range(1, data.n_times):
            following = data.following(plan, time)
            failed_here = following & ~data.event_free_through(time)
            assert failed_here.any(), "the panel must contain a failure to check this"
            np.testing.assert_array_equal(data.at_risk(plan, time + 1), following & ~failed_here)

    def test_the_first_nodes_at_risk_set_is_everybody(self) -> None:
        data = build_survival(survival_panel())
        assert data.at_risk([1.0, 1.0], 1).all()

    def test_a_carried_forward_event_is_accepted(self) -> None:
        """``Y2 = 1`` after ``Y1 = 1`` says the same absorbing thing twice, not a second event.

        The same licence the censoring sweep gives a unit that has already left, and it
        has to be given: requiring ``nan`` instead would refuse the shape almost every
        wide survival dataset arrives in.
        """
        frame = survival_panel()
        assert ((frame["Y1"] == 1) & (frame["Y2"] == 1)).any()
        data = build_survival(frame)
        assert data.event is not None
        np.testing.assert_array_equal(data.event[:, -1], np.asarray(frame["Y2"].fillna(0.0) == 1.0))

    def test_refuses_an_event_that_un_happens(self) -> None:
        frame = survival_panel()
        failed = frame.index[frame["Y1"] == 1][0]
        frame.loc[failed, "Y2"] = 0.0
        with pytest.raises(DataError, match="event is assumed absorbing"):
            build_survival(frame)

    def test_refuses_a_node_recorded_after_the_event(self) -> None:
        """A unit that has had the event has no treatment decision at the next node."""
        frame = survival_panel()
        failed = frame.index[frame["Y1"] == 1][0]
        frame.loc[failed, "A2"] = 1.0
        with pytest.raises(DataError, match="had already left the study"):
            build_survival(frame)

    def test_refuses_an_event_missing_while_at_risk(self) -> None:
        frame = survival_panel()
        present = frame.index[frame["C1"] == 1][0]
        frame.loc[present, "Y1"] = np.nan
        with pytest.raises(DataError, match="still at risk"):
            build_survival(frame)

    def test_refuses_a_non_binary_event(self) -> None:
        frame = survival_panel()
        present = frame.index[frame["C1"] == 1][0]
        frame.loc[present, "Y1"] = 2.0
        with pytest.raises(DataError, match="event indicator at every node"):
            build_survival(frame)

    def test_refuses_one_outcome_column_per_node_of_the_wrong_length(self) -> None:
        with pytest.raises(DataError, match="one event indicator per time point"):
            build_survival(survival_panel(), outcome=["Y1"])

    def test_refuses_a_continuous_family(self) -> None:
        """An event indicator is binary at every node; there is no other scale for it."""
        with pytest.raises(DataError, match="cannot apply to a survival outcome"):
            build_survival(survival_panel(), family="gaussian")

    def test_a_censored_unit_is_not_counted_as_event_free_forever(self) -> None:
        """It left before the event was observed, which is not the same as not having it.

        Both exits close the risk set, so a censored unit is out of ``at_risk`` by the
        censoring factor rather than by the event one -- and the event matrix carries
        ``False`` for it, which is what makes the matrix free of missing entries without
        that being a claim about what happened to it.
        """
        frame = survival_panel()
        data = build_survival(frame)
        censored = np.asarray(frame["C1"] == 0)
        assert censored.any()
        assert data.event is not None
        assert not data.event[censored].any()
        assert not data.at_risk([1.0, 1.0], 2)[censored].any()
