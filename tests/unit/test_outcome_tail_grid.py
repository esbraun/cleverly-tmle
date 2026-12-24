"""Qualification of point TMLE arm intervals across registered keys and actual fits."""

from __future__ import annotations

import warnings
from collections import Counter
from dataclasses import replace
from typing import Any, get_args

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from cleverly import OutcomeTailWarning
from cleverly import _support as s
from cleverly.datasets import make_linear_ate
from cleverly.estimators import TMLE
from tests.conftest import linear_in_sample
from tests.unit.test_known_score_att import _sampled_fit, _sampled_frame
from tests.unit.test_outcome_tail import BINARY, BOUNDED, UNBOUNDED
from tests.unit.test_replicate_weights import _brr_frame, _data

ROWS = {row.id: row for row in s.registered_rows()}
CONDITIONS = {
    ("binomial",): BINARY,
    ("gaussian", "bounded"): BOUNDED,
    ("gaussian", "unbounded"): UNBOUNDED,
}
UNDECLARED = {
    "T01.continuous",
    "T07",
    "T53.in_sample.continuous",
    "T55.in_sample",
    *(
        f"T52.{rule}.{walk}.continuous"
        for rule in ("sample_size", "scaled_var")
        for walk in ("newton", "one_step")
    ),
    *(
        f"T59.{path}_in_sample_{design}"
        for path in ("linearized", "refit")
        for design in ("brr", "fay", "jkn")
    ),
    "T59.linearized_in_sample_bootstrap",
}


def test_registered_arm_keys_keep_their_rows_and_point_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Synthetic keys check routing only. The fits below exercise the final reports.
    arms = {"P1", "P2", "P3", "P4"}
    matches = {}
    case_control = set()
    for row in ROWS.values():
        key = row.key
        if (key.kind, key.engine, key.treatment) != (
            "point",
            ("tmle",),
            ("binary",),
        ) or not key.family & arms:
            continue
        assert key.family <= arms
        condition = CONDITIONS[key.outcome]
        matches[row.id] = condition
        classified = s.classify_key(key, {})
        assert classified.row == row
        estimand = "ate"
        if row.targets is not None:
            # A row that declares its targets supports a named, measured estimate only.
            unnamed = s.support_for(classified, "influence_curve", kind="point")
            assert (unnamed.label, unnamed.row) == ("experimental", row.id)
            difference = s.Target("difference", ("1", "0"), None)
            arms_of_fit = s.ArmTargets({"ate": difference}, {"0": "0", "1": "1"})
            classified = replace(classified, arms=arms_of_fit)
        # Both case-control designs measured RR. An unnamed target has no such evidence.
        if key.weighting == "case_control":
            case_control.add(row.id)
            estimand = "rr"
            for kind in ("point", "wald"):
                unnamed = s.support_for(classified, "influence_curve", kind=kind)
                assert (unnamed.label, unnamed.row) == ("experimental", row.id)
                assert unnamed.limits == row.limits and not unnamed.evidence
                assert "It did not measure this contrast." in unnamed.reason
                assert unnamed.reason.count(condition) == 1
        point = s.support_for(classified, "influence_curve", kind="point", estimand=estimand)
        assert (point.label, point.row, point.limits, point.evidence) == (
            "supported",
            row.id,
            row.limits,
            row.evidence,
        )
        df = 31 if key.dependence == "replicate" else None
        interval = s.support_for(classified, "influence_curve", df, estimand=estimand)
        assert (interval.row, interval.limits) == (row.id, row.limits)
        with monkeypatch.context() as control:
            control.setattr(s, "_outcome_condition", lambda key: None)
            prior = s.support_for(classified, "influence_curve", df, estimand=estimand)
        if condition == UNBOUNDED:
            assert prior.label == "supported"
            assert condition not in point.reason
            assert row.licenses("wald_t" if df else "wald", key.family)
            assert (interval.label, interval.reason) == ("experimental", UNBOUNDED)
        else:
            assert point.reason.count(condition) == interval.reason.count(condition) == 1
            assert replace(interval, reason=interval.reason.replace(" " + condition, "")) == prior
            if row.id in case_control:
                assert interval.label == "supported" and interval.evidence == row.evidence
            if interval.label == "supported":
                clusters = "" if key.dependence in ("iid", "replicate") else s.CLUSTER_POPULATION
                sentences = (point.reason, clusters, s.RATE_CONDITION_SENTENCE)
                assert interval.reason == " ".join(filter(None, sentences))
                assert s.combine_support([point, interval]) == interval
            if row.id.startswith("T59.linearized_stacked_"):
                assert interval.label == "supported"
    assert case_control == {"T-case-control.design-i", "T-case-control.design-ii"}
    assert Counter(matches.values()) == {BINARY: 40, BOUNDED: 14, UNBOUNDED: 15}
    assert {name for name, condition in matches.items() if condition == UNBOUNDED} == UNDECLARED
    assert ROWS["T01.continuous"].limits == (
        "The canonical continuous study used a bounded Beta outcome without declared bounds. "
        "It gives no assurance about unseen extremes.",
    )


@pytest.mark.parametrize("name", ["T17", "T16.dose_identity", "T55.arms3", "D01"])
def test_other_axes_and_engines_keep_their_licensed_interval(name: str) -> None:
    row = ROWS[name]
    support = s.support_for(s.classify_key(row.key, {}), "influence_curve")
    assert (support.row, support.label) == (name, "supported")
    assert all(text not in support.reason for text in CONDITIONS.values())


def test_interval_kinds_and_status_precedence() -> None:
    row = ROWS["T01.continuous"]
    classification = s.classify_key(row.key, {})
    point = s.support_for(classification, "influence_curve", kind="point")
    assert s.support_for(classification, "constant_node_plugin") == point
    assert s.support_for(classification, "constant_node_plugin", policy=True) == point
    assert s.support_for(None, "influence_curve") == s.UNCLASSIFIED
    shown = s.support_for(classification, "sparse_arm_plugin")
    record = s.STATUS_RECORDS["sparse_arm_plugin"]
    assert record.shown_reason and record.shown_reason in shown.reason
    assert shown.reason.count(UNBOUNDED) == 1
    for kind in get_args(s.Kind):
        if kind == "point":
            continue
        support = s.support_for(classification, "influence_curve", kind=kind)
        assert support.label == "experimental" and support.reason.count(UNBOUNDED) == 1
        if kind not in row.kinds:
            assert f"Row {row.id} licenses no" in support.reason
        # Even a point-only parent on a row licensing derived intervals is insufficient.
        combined = s.combine_support([point], kind=kind, interval="wald")
        assert combined.label == "experimental" and combined.reason.count(UNBOUNDED) == 1


@pytest.mark.parametrize("name", ["T01.binary", "T01.continuous", "T55.stacked"])
def test_replay_and_composition_preserve_conditions(name: str) -> None:
    key = ROWS[name].key
    text = CONDITIONS[key.outcome]
    support = s.support_for(s.classify_key(key, {}), "influence_curve")
    assert s.replay_support(support, None) == support
    replay = s.replay_support(support, "Unmeasured truncation.")
    assert replay.label == "experimental" and "Unmeasured truncation." in replay.reason
    assert replay.reason.count(text) == 1
    mixed = s.combine_support([support, s.UNCLASSIFIED])
    assert mixed.label == "experimental" and mixed.reason.count(text) == 1
    assert s.UNCLASSIFIED.reason in mixed.reason


def _check_fit(result: Any, name: str) -> None:
    row = ROWS[name]
    condition = CONDITIONS[row.key.outcome]
    assert result.estimates
    for e in result.estimates.values():
        assert e.inference == "influence_curve"
        assert (e.support.row, e.support.limits) == (name, row.limits)
        assert e.support.reason.count(condition) == 1
        assert e.support.label == ("experimental" if condition == UNBOUNDED else "supported")


@pytest.mark.parametrize("name", ["T55.in_sample", "T55.binary", "T55.stacked"])
def test_known_treatment_probabilities(name: str) -> None:
    frame = _sampled_frame(n=2000)
    options: dict[str, Any] = {}
    if name != "T55.binary":
        frame["Y"] = 0.1 + 0.5 * frame.Y + np.random.default_rng(2).uniform(0, 0.3, len(frame))
        options.update(outcome_learner=LinearRegression())
    if name == "T55.stacked":
        options.update(cross_fit=True, n_folds=10, q_bounds=(0, 1))
    result = _sampled_fit(frame, "known_score", ("att", "atc"), **options)
    assert set(result.estimates) == {"att", "atc"}
    _check_fit(result, name)


@pytest.mark.parametrize(
    "name",
    [
        "T06",
        "T07",
        "T59.linearized_in_sample_brr",
        "T59.refit_in_sample_brr",
        "T59.linearized_stacked_brr",
    ],
)
def test_fixed_and_replicate_weights(name: str) -> None:
    frame, design = _brr_frame(L=16, per=40)
    if name != "T06":
        frame["y"] = 0.1 + 0.5 * frame.y + np.random.default_rng(5).uniform(0, 0.3, len(frame))
    options = linear_in_sample(estimands=("ate", "ey1", "ey0"))
    if name == "T07":
        options.update(fluctuation="linear")
    if name.startswith("T59"):
        options.update(
            outcome_by_arm=True, replicate_variance="refit" if "refit" in name else "linearized"
        )
        if "stacked" in name:
            options.update(cross_fit=True, n_folds=3, q_bounds=(0, 1))
        data = _data(frame, replicates=replace(design, strata="st"))
    else:
        data = _data(frame)
    _check_fit(TMLE(**options).fit(data).single(), name)


def test_arm_means_derived_difference_band_bootstrap_and_retarget() -> None:
    frame = make_linear_ate(n=2000, seed=1)[0]
    estimator = TMLE(**linear_in_sample(estimands=("ey1", "ey0"), simultaneous=True, n_bootstrap=3))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", OutcomeTailWarning)
        result = estimator.fit(frame, outcome="Y", treatment="A").single()
        _check_fit(result, "T01.continuous")
        assert result["ey1"].psi != result["ey0"].psi
        contrast = result.contrast(lambda p: p[0] - p[1], ("ey1", "ey0"))
        assert contrast.support.label == "experimental"
        assert contrast.support.reason.count(UNBOUNDED) == 1
        assert "No registered study checks this point contrast" in contrast.support.reason
        for record, kind in [
            (result.simultaneous, "simultaneous band"),
            (result["ey1"].bootstrap, "bootstrap interval"),
        ]:
            assert record.support.label == "experimental"
            assert record.support.reason.count(UNBOUNDED) == 1
            assert f"licenses no {kind}" in record.support.reason
        assert [str(w.message) for w in caught if w.category is OutcomeTailWarning] == [UNBOUNDED]
        caught.clear()
        estimates, _ = result.estimator.retarget(result.data, result.nuisance, estimands=("ate",))
        assert estimates["ate"].support == result["ey1"].support
        assert [str(w.message) for w in caught if w.category is OutcomeTailWarning] == [UNBOUNDED]


@pytest.mark.parametrize("condition", [UNBOUNDED, BINARY, BOUNDED])
def test_assessment_evalue_and_interval_plots_keep_the_condition(condition: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cleverly import plotting
    from tests.unit.test_outcome_tail import (
        _binary_fit,
        _binary_twins,
        _continuous,
        _direct,
        _workflow,
    )

    frame, seed = _continuous(10, 0)
    if condition == BINARY:
        result = _binary_fit(_binary_twins()[1], "prebuilt", "auto")
    elif condition == BOUNDED:
        result = _direct(frame.assign(Y=np.tanh(frame.Y)), seed, bounds=(-1, 1), cross_fit=True)
    else:
        result = _workflow(frame, seed)
    experimental = condition == UNBOUNDED
    with warnings.catch_warnings():
        warnings.simplefilter("error", OutcomeTailWarning)
        curve = result.diagnostics.truncation_curve([0.001, 0.002])
        rows = curve.to_frame()
        assert len(rows) == 2 and all(condition in reason for reason in rows["support_reason"])
        if experimental:
            assert set(rows["support"]) == {"experimental"}
        else:
            assert "support" not in rows
        value = result.sensitivity.evalue()
        assert value.support.label == result["ate"].support.label
        assert value.to_dict()["support_reason"] == value.support.reason
        code = "experimental" if experimental else "outcome_assumption"
        assert value.summary().note(code).text.count(condition) == 1
        full = " ".join(value.summary(detail="full").as_text().split())
        assert full.count(condition) == 1
        if experimental:
            assert "Why experimental:" not in full
            other = replace(
                value, support=replace(value.support, reason="Other cause. " + condition)
            )
            text = " ".join(other.summary(detail="full").as_text().split())
            assert text.count(condition) == 1
            assert "Why experimental: Other cause." in text
        assessment = result.assess(random_state=1)
        item = next(i for i in assessment.diagnostics.items if i.name == "nuisance_models")
        assert item.detail.count(condition) == 1
        assert ("experimental:" in item.detail) == experimental
        for draw, source in [
            (plotting.forest, result),
            (plotting.sensitivity, curve),
            (plotting.confounding, value),
        ]:
            figure = draw(source)
            try:
                assert " ".join(plotting.notes(figure)).count(condition) == 1
            finally:
                plt.close(figure)


def test_retargeting_each_draw_warns_only_on_the_outer_fit() -> None:
    from sklearn.linear_model import LogisticRegression

    from tests.unit.test_outcome_tail import _binary_twins, _tail_messages

    options = linear_in_sample(
        estimands=("ate",),
        outcome_learner=LogisticRegression(),
        cross_fit=True,
        n_folds=3,
        repeats=3,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", OutcomeTailWarning)
        result = TMLE(**options).fit(_binary_twins()[0], outcome="Y", treatment="A").single()
        assert result.n_repeats == 3 and _tail_messages(caught) == [BINARY]
        assert BINARY in result.sensitivity.evalue().support.reason
        result.sensitivity.omitted_confounding(cf_y=0.05, cf_d=0.05)
        assert _tail_messages(caught) == [BINARY]


@pytest.mark.parametrize("condition", [BINARY, UNBOUNDED])
@pytest.mark.parametrize("requested", [5, 200])
def test_bootstrap_notes_keep_the_outcome_once(condition: str, requested: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from cleverly import plotting
    from tests.unit.test_outcome_tail import _binary_twins, _continuous

    frame = _binary_twins()[0] if condition == BINARY else _continuous(10, 0)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", OutcomeTailWarning)
        result = (
            TMLE(**linear_in_sample(estimands=("ate",), n_bootstrap=requested, n_jobs=1))
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
        summary = result["ate"].bootstrap
        assert summary.n_replicates == summary.n_requested == requested
        assert summary.n_failed == 0
        experimental = condition == UNBOUNDED or requested == 5
        assert summary.support.label == ("experimental" if experimental else "supported")
        fig = plotting.bootstrap(result)
        try:
            notes = " ".join(plotting.notes(fig))
            assert notes.count(condition) == 1
            assert ("experimental" in notes) == experimental
            if requested == 5 and condition == BINARY:
                assert "5 usable" in notes and "200" in notes and "95%" in notes
        finally:
            plt.close(fig)
