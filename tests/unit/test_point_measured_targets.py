"""An arm functional reads supported only where a study of its point row scored it.

The composite TMLE's study scored one difference of the ordinary fit and most functionals of the
guarded one, and both fits report every mean, difference and ratio. The fits here are drawn from
that study's laws at n = 4,000, where no arm is sparse. The names each fit should support are
written out, so nothing here reads the declarations it tests.
``test_measured_target_inventory.py`` checks the declarations against the committed artifacts.

:class:`TestTheMechanism` patches the rows to a single target, so these tests keep their force
when a study measures the rest. :class:`TestMutations` turns each part of the rule off in turn.
"""

from __future__ import annotations

import dataclasses
import functools
import importlib
import sys
import warnings
from collections.abc import Callable, Iterable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import expit, logit

import cleverly
from cleverly import _support
from cleverly._inference_status import SPARSE_ARM_STATUS, STATUS_RECORDS
from cleverly._summary._estimates import plain_support_reason, reason_kind
from cleverly._support import (
    OTHER_REFERENCE_REASON,
    ArmTargets,
    Classification,
    MeasuredTarget,
    Target,
    arm_targets,
    custom_contrast_reason,
    support_for,
)
from cleverly.estimators import base as base_module
from cleverly.estimators._arm_leverage import _sparse_support, with_sparse_note
from cleverly.inference.results import linear_functional, ratio_contrast, smooth_contrast
from cleverly.sensitivity.evalue import evalue
from tests.studies import _composite_targets_law as law
from tests.studies import canonical_composite_drtmle as parent

# The shared fits run once per worker, so one worker takes the module.
pytestmark = pytest.mark.xdist_group("point_measured_targets")

N, SEED = 4_000, 712
ONLY_MID = "measured only the difference between arms {} and {}, not this estimate."


@functools.cache
def _frame(scenario: str) -> Any:
    return law.draw(scenario, N, SEED)


def _fit(scenario: str, setting: str, *, frame: Any = None, **options: Any) -> Any:
    options.setdefault("reference", "high" if scenario == law.THREE_ARM else None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return law.fit(
            _frame(scenario) if frame is None else frame, law.LAWS[scenario], setting, **options
        )


@functools.cache
def _shared(scenario: str, setting: str = "tables", reference: str | None = None) -> Any:
    return _fit(scenario, setting, **({} if reference is None else {"reference": reference}))


def _renamed(labels: tuple[str, str, str]) -> Any:
    """The three-arm fit with ``low``, ``mid`` and ``high`` renamed, in that order."""
    renamed = dataclasses.replace(law.LAWS[law.THREE_ARM], labels=labels)
    frame = _frame(law.THREE_ARM)
    names = dict(zip(law.LAWS[law.THREE_ARM].labels, labels, strict=True))
    return law.fit(frame.assign(A=frame["A"].map(names)), renamed, "tables", reference=labels[2])


def _supported(estimates: Any) -> set[str]:
    return {name for name, item in estimates.items() if item.support.label == "supported"}


def _pairs(first: str, second: str) -> set[str]:
    return {f"{stem}[{first} vs {second}]" for stem in law.STATISTICS}


LEVELS = {"ey[high]", "ey[low]", "ey[mid]"}
TWO = {"ey0", "ey1", "ate", "rr", "or"}
FROM_HIGH = LEVELS | _pairs("low", "high") | _pairs("mid", "high")
FROM_MID = LEVELS | _pairs("low", "mid") | _pairs("high", "mid")
#: Every design: the setting, the reference, the row, and what its studies scored.  Together they
#: score every functional, so the tests of an unscored one patch the declaration.
DESIGNS = (
    (law.BINARY, "tables", None, "D10.tmle_outcome_treatment", TWO),
    (law.BINARY, "guarded", None, "D10.outcome_treatment", TWO),
    (law.THREE_ARM, "tables", "high", "D10.tmle_three_arm", FROM_HIGH),
    (law.THREE_ARM, "tables", "mid", "D10.tmle_three_arm", FROM_MID),
    (law.THREE_ARM, "guarded", "high", "D10.three_arm", FROM_HIGH),
    (law.THREE_ARM, "guarded", "mid", "D10.three_arm", FROM_MID),
)
_IDS = [f"{row}-{reference}" for _, _, reference, row, _ in DESIGNS]


class TestEveryReportedName:
    @pytest.mark.parametrize(
        ("scenario", "setting", "reference", "row", "expected"), DESIGNS, ids=_IDS
    )
    def test_a_joint_request(
        self, scenario: str, setting: str, reference: str | None, row: str, expected: set[str]
    ) -> None:
        result = _shared(scenario, setting, reference)
        assert _supported(result.estimates) == expected
        assert len(result.estimates) == (5 if scenario == law.BINARY else 9)
        table = result.to_frame().set_index("estimand")
        declared = next(item for item in _support.registered_rows() if item.id == row)
        for name, estimate in result.estimates.items():
            support = estimate.support
            assert (support.row, support.limits) == (row, declared.limits)
            assert support.evidence == (declared.evidence if name in expected else ())
            import json

            assert (
                json.loads(table.loc[name, "caution_counts"])
                == estimate.to_dict()["caution_counts"]
            )
            assert json.loads(table.loc[name, "assumptions"]) == estimate.to_dict()["assumptions"]
            assert ("not this estimate" in support.reason) == (name not in expected)
            if name not in expected:
                assert reason_kind(support.reason) == "target"
                assert support.row_record is not None
                assert support.row_record.label == "supported"

    @pytest.mark.parametrize(
        ("scenario", "setting", "row"),
        [
            (scenario, setting, row)
            for scenario, setting, reference, row, _ in DESIGNS
            if reference != "mid"
        ],
    )
    def test_a_request_of_one_estimand_reads_the_label_of_the_joint_one(
        self, scenario: str, setting: str, row: str
    ) -> None:
        joint = _shared(scenario, setting, "high" if scenario == law.THREE_ARM else None)
        requests = ("ey", "ate", "rr", "or")
        found: set[str] = set()
        for request in requests:
            alone = _fit(scenario, setting, request=(request,))
            for name, estimate in alone.estimates.items():
                # ``ey`` names a two-armed fit's levels by label, ``ey1`` by code.
                twin = {"ey[0]": "ey0", "ey[1]": "ey1"}.get(name, name)
                support = joint[twin].support
                assert (estimate.support.label, estimate.support.row) == (support.label, row)
                assert estimate.psi == joint[twin].psi
                found.add(twin)
        assert found == set(joint.estimates)

    def test_the_guarded_fit_of_a_missing_outcome_alone(self) -> None:
        scenario = parent.OBSERVATIONAL
        frame, _ = parent.draw_from_seed(scenario, N, SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = parent.fit_cleverly(frame, parent.LAWS[scenario], simultaneous=False)
        assert {item.support.row for item in result.estimates.values()} == {"D10.outcome"}
        assert _supported(result.estimates) == {"ey0", "ey1", "ate", "rr", "or"}

    def test_a_target_without_an_arm_pair_is_not_declared(self) -> None:
        """The map holds arm functionals alone, so any other name reads as unmeasured."""
        result = _shared(law.BINARY)
        arms = arm_targets(result.data, 0.0)
        assert set(arms.targets) == {"ey[0]", "ey[1]", "ey0", "ey1", "ate", "rr", "or"}
        assert arms.labels == {"0": "0", "1": "1"}
        reversed_arms = arm_targets(result.data, 1.0)
        assert reversed_arms.targets["ate"] == Target("difference", ("0", "1"), None)


def _with_targets(
    patch: pytest.MonkeyPatch, prefix: str, targets: Iterable[MeasuredTarget], **changes: Any
) -> None:
    """Give every row whose id starts with ``prefix`` these targets, and any other change."""
    rows = tuple(
        replace(row, targets=tuple(targets), **changes) if row.id.startswith(prefix) else row
        for row in _support.registered_rows()
    )
    assert any(row.id.startswith(prefix) for row in rows)
    patch.setattr(_support, "registered_rows", lambda: rows)


MID_HIGH = MeasuredTarget("difference", ("2", "0"), None)


@pytest.fixture
def only_mid_high(monkeypatch: pytest.MonkeyPatch) -> None:
    _with_targets(monkeypatch, "D10.tmle_three_arm", [MID_HIGH])


@pytest.mark.usefixtures("only_mid_high")
class TestTheMechanism:
    def test_one_declared_pair_supports_one_difference(self) -> None:
        result = _fit(law.THREE_ARM, "tables")
        assert _supported(result.estimates) == {"ate[mid vs high]"}
        sentence = ONLY_MID.format('"mid"', '"high"')
        for name in set(result.estimates) - {"ate[mid vs high]"}:
            reason = result[name].support.reason
            assert reason.startswith(f"Row D10.tmle_three_arm {sentence}")
            assert "visit" not in reason

    def test_a_reversed_difference_is_the_same_evidence(self) -> None:
        result = _fit(law.THREE_ARM, "tables", reference="mid")
        assert _supported(result.estimates) == {"ate[high vs mid]"}

    def test_a_label_follows_its_arm_code_when_the_arms_are_renamed(self) -> None:
        # Codes follow the sorted labels: "A1" is code 0, "B12" code 1 and "C3" code 2.
        result = _renamed(("A1", "B12", "C3"))
        assert _supported(result.estimates) == {"ate[A1 vs C3]"}

    def test_a_quoted_label_that_looks_like_a_row_id_is_kept(self) -> None:
        result = _renamed(("A1", "B12", "C3"))
        reason = result["ey[A1]"].support.reason
        assert ONLY_MID.format('"C3"', '"A1"') in reason
        plain = plain_support_reason(reason)
        assert plain.startswith(
            'The validation study measured only the difference between arms "C3" and "A1", not'
        )
        assert "D10" not in plain
        plotting = pytest.importorskip("cleverly.plotting")
        figure = plotting.forest(result)
        labels = " ".join(t.get_text() for ax in figure.axes for t in ax.get_yticklabels())
        for text in (labels, str(result.summary())):
            assert all(arm in text for arm in ("A1", "B12", "C3"))
            assert "D10" not in text
        assert "D10" not in " ".join(plotting.notes(figure))

    @pytest.mark.parametrize("label", ['5" pipe', "a\\b", "low  dose", "x (A1) . y"])
    def test_a_label_survives_the_plain_reason_unchanged(self, label: str) -> None:
        row = next(r for r in _support.registered_rows() if r.id == "D10.tmle_three_arm")
        arms = ArmTargets({}, {"0": label, "2": "mid"})
        support = support_for(Classification(row.key, {}, row, arms=arms), "influence_curve")
        quoted = label.replace("\\", "\\\\").replace('"', '\\"')
        assert f'"mid" and "{quoted}", not' in plain_support_reason(support.reason)

    @pytest.mark.parametrize("kind", ["rr", "or"])
    @pytest.mark.parametrize("pair", [("ey[mid]", "ey[high]"), ("ey[high]", "ey[mid]")])
    def test_no_ratio_is_measured_by_a_difference(self, kind: Any, pair: tuple[str, str]) -> None:
        ratio = _fit(law.THREE_ARM, "tables").ratio(*pair, kind=kind)
        assert ratio.support.label == "experimental"
        assert ratio.support.reason.count("not this estimate") == 1

    def test_a_contrast_that_rebuilds_the_measured_difference_is_experimental(self) -> None:
        result = _fit(law.THREE_ARM, "tables")
        rebuilt = result.contrast(lambda x: x[0] - x[1], ["ey[mid]", "ey[high]"])
        assert rebuilt.psi == pytest.approx(result["ate[mid vs high]"].psi, abs=1e-12)
        assert rebuilt.support.label == "experimental"
        assert rebuilt.support.reason.count("not this estimate") == 1
        # The patched row measured no ratio, so the advice names none.
        row = next(r for r in _support.registered_rows() if r.id == "D10.tmle_three_arm")
        advice = custom_contrast_reason(row)
        assert "ratio" not in advice and rebuilt.support.reason.count(advice) == 1

    def test_a_retarget_reads_the_labels_of_the_fit(self) -> None:
        result = _fit(law.THREE_ARM, "tables")
        again, _ = result.estimator.retarget(
            result.data, result.nuisance, estimands=("ey", "ate", "rr", "or")
        )
        assert {n: e.support for n, e in again.items()} == {
            n: e.support for n, e in result.estimates.items()
        }

    def test_a_sparse_arm_and_an_unmeasured_target_are_both_named(self) -> None:
        # At the study's own n every arm count is under the floor.
        result = _fit(law.THREE_ARM, "tables", frame=_frame(law.THREE_ARM).iloc[:2000])
        record = STATUS_RECORDS[SPARSE_ARM_STATUS]
        assert record.shown_reason is not None
        for name, estimate in result.estimates.items():
            assert estimate.inference == SPARSE_ARM_STATUS
            support = estimate.support
            assert support.label == "experimental" and record.shown_reason in support.reason
            assert support.evidence == (record.reopened_by,)
            assert ("not this estimate" in support.reason) == (name != "ate[mid vs high]")
            if name != "ate[mid vs high]":
                assert support.reason.startswith("Row D10.tmle_three_arm measured only")
                assert support.row_record is not None
                assert record.shown_reason in support.row_record.reason
        ratio = result.ratio("ey[mid]", "ey[high]")
        assert ratio.support.label == "experimental"
        assert record.shown_reason in ratio.support.reason
        assert ratio.support.reason.count("not this estimate") == 1

    def test_a_restamp_and_a_note_reach_the_record_before_the_check(self) -> None:
        result = _fit(law.THREE_ARM, "tables")
        row = next(r for r in _support.registered_rows() if r.id == "D10.tmle_three_arm")
        arms = arm_targets(result.data, 0.0)
        classification = Classification(row.key, {}, row, arms=arms)
        level = result["ey[mid]"]
        restamped = _sparse_support(level, SPARSE_ARM_STATUS, classification, "A note.")
        noted = with_sparse_note(level, "A note.").support
        for support in (restamped, noted):
            assert "not this estimate" in support.reason and "A note." in support.reason
            assert support.row_record is not None
            assert support.row_record.label == "experimental"
            assert "A note." in support.row_record.reason
            assert "not this estimate" not in support.row_record.reason

    def test_a_condition_of_the_fit_is_kept_beside_the_target_reason(self) -> None:
        result = _fit(law.THREE_ARM, "tables", g_bounds=(0.2, 0.8))
        for name, estimate in result.estimates.items():
            assert estimate.support.label == "experimental"
            assert _support.TRUNCATION_OPENING in estimate.support.reason
            assert ("not this estimate" in estimate.support.reason) == (name != "ate[mid vs high]")
        ratio = result.ratio("ey[mid]", "ey[high]").support
        assert ratio.label == "experimental"
        assert _support.TRUNCATION_OPENING in ratio.reason and "not this estimate" in ratio.reason

    def test_a_withheld_interval_is_checked_as_a_point_estimate(self) -> None:
        row = next(r for r in _support.registered_rows() if r.id == "D10.tmle_three_arm")
        arms = arm_targets(_shared(law.THREE_ARM).data, 0.0)
        classification = Classification(row.key, {}, row, arms=arms)
        withheld = next(
            name for name, record in STATUS_RECORDS.items() if record.interval == "withheld"
        )

        def label(name: str | None) -> str:
            return support_for(classification, withheld, estimand=name).label

        assert label("ate[mid vs high]") == "supported"
        assert label("ey[mid]") == label("att") == label(None) == "experimental"
        # A withheld Wald interval says nothing about a percentile one.
        percentile = support_for(
            classification, withheld, kind="bootstrap", estimand="ate[mid vs high]"
        )
        assert "did not measure the percentile interval" in percentile.reason

    def test_save_and_load_keep_the_labels(self, tmp_path: Any) -> None:
        result = _fit(law.THREE_ARM, "tables")
        result.save(tmp_path / "fit.pkl")
        loaded = cleverly.load(tmp_path / "fit.pkl")
        assert {n: e.support for n, e in loaded.estimates.items()} == {
            n: e.support for n, e in result.estimates.items()
        }
        assert loaded.ratio("ey[mid]", "ey[high]").support.label == "experimental"


def _same_label(derived: Any, direct: Any) -> None:
    """A supported ratio cites the one study that scored it, and the row of the direct estimate."""
    assert (derived.label, derived.row, derived.limits) == ("supported", direct.row, direct.limits)
    assert len(derived.evidence) == 1 and set(derived.evidence) <= set(direct.evidence)


class TestDerivedRatios:
    """``ratio()`` reads its own target, composed from its inputs and never from its name."""

    @pytest.mark.parametrize("kind", ["rr", "or"])
    def test_a_measured_ratio_reads_the_label_of_the_direct_one(self, kind: Any) -> None:
        result = _shared(law.THREE_ARM, "guarded", "high")
        direct = result[f"{kind}[mid vs high]"]
        derived = result.ratio("ey[mid]", "ey[high]", kind=kind)
        assert derived.name == direct.name
        _same_label(derived.support, direct.support)
        for changes in (
            {"numerator": "ey[high]", "denominator": "ey[mid]"},
            {"numerator": "ey[mid]", "denominator": "ey[high]", "name": "ey[low]"},
        ):
            assert result.ratio(kind=kind, **changes).support.label == "supported"

    def test_an_unmeasured_ratio_of_two_measured_levels_is_experimental(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        levels = [MeasuredTarget("level", (code,), None) for code in ("0", "1", "2")]
        ratio = MeasuredTarget("risk_ratio", ("2", "0"), None)
        _with_targets(monkeypatch, "D10.three_arm", [*levels, ratio])
        result = _fit(law.THREE_ARM, "guarded")
        assert _supported(result.estimates) >= LEVELS
        assert result.ratio("ey[low]", "ey[mid]", name="rr[mid vs high]").support.label == (
            "experimental"
        )
        assert result.ratio("ey[mid]", "ey[mid]").support.label == "experimental"

    @pytest.mark.parametrize("setting", ["tables", "guarded"])
    @pytest.mark.parametrize("kind", ["rr", "or"])
    def test_a_ratio_under_another_reference_reads_the_label_of_the_direct_one(
        self, kind: Any, setting: str
    ) -> None:
        result = _shared(law.THREE_ARM, setting, "mid")
        for arm in ("low", "high"):
            derived = result.ratio(f"ey[{arm}]", "ey[mid]", kind=kind)
            _same_label(derived.support, result[f"{kind}[{arm} vs mid]"].support)
            # The guarded fit's comparison of low and mid was scored by the later study alone.
            later = setting == "tables" or arm == "low"
            assert derived.support.evidence == (
                "composite-tmle-targets" if later else "composite-missing-drtmle",
            )

    @pytest.mark.parametrize("setting", ["tables", "guarded"])
    def test_a_scored_pair_without_the_reference_says_to_change_it(self, setting: str) -> None:
        result = _shared(law.THREE_ARM, setting, "high")
        support = result.ratio("ey[low]", "ey[mid]").support
        assert support.label == "experimental"
        assert support.reason.startswith(OTHER_REFERENCE_REASON)
        assert "No registered study" not in support.reason
        # At another level no reference helps, so the reason gives no such advice.
        wide = _fit(law.THREE_ARM, setting, alpha_sig=0.1).ratio("ey[low]", "ey[mid]").support
        assert wide.label == "experimental" and OTHER_REFERENCE_REASON not in wide.reason
        assert "No registered study" in wide.reason

    def test_a_measured_ratio_of_unmeasured_levels_is_supported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ratio = MeasuredTarget("risk_ratio", ("2", "0"), None)
        _with_targets(monkeypatch, "D10.tmle_three_arm", [ratio])
        result = _fit(law.THREE_ARM, "tables")
        assert _supported(result.estimates) == {"rr[mid vs high]"}
        _same_label(result.ratio("ey[mid]", "ey[high]").support, result["rr[mid vs high]"].support)
        assert result.ratio("ey[mid]", "ey[high]", kind="or").support.label == "experimental"

    def test_the_evalue_of_a_measured_difference_needs_its_ratio_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        difference = MeasuredTarget("difference", ("1", "0"), None)
        ratio = MeasuredTarget("risk_ratio", ("1", "0"), None)
        labels = []
        for targets in ([difference], [ratio], [difference, ratio]):
            with monkeypatch.context() as patch:
                _with_targets(patch, "D10.tmle_outcome_treatment", targets)
                found = evalue(_fit(law.BINARY, "tables", request=("ate",)), "ate")
            assert found.scale == "risk ratio"
            labels.append(found.support.label)
        assert labels == ["experimental", "experimental", "supported"]

    def test_an_evalue_that_divides_by_a_mean_reads_its_label_too(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without its estimator a result cannot retarget, so the ATE is divided by ``ey0``."""
        difference = MeasuredTarget("difference", ("1", "0"), None)
        _with_targets(monkeypatch, "D10.tmle_outcome_treatment", [difference])
        result = _fit(law.BINARY, "tables")
        assert result["ate"].support.label == "supported"
        assert result["ey0"].support.label == "experimental"
        report = evalue(replace(result, estimator=None), "ate")
        assert report.support.label == "experimental"


def _ordinary(**options: Any) -> Any:
    """An ordinary complete-data fit, whose row licenses more kinds than the composite's."""
    from sklearn.linear_model import LogisticRegression

    from cleverly.datasets import make_binary_outcome
    from cleverly.estimators import TMLE

    frame, _ = make_binary_outcome(n=3_000, seed=3)
    settings: dict[str, Any] = {
        "outcome_learner": LogisticRegression(max_iter=1000),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "estimands": ("ey1", "ey0", "ate"),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 0,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        covariates = [name for name in frame.columns if name.startswith("W")]
        return (
            TMLE(**(settings | options))
            .fit(frame, outcome="Y", treatment="A", covariates=covariates)
            .single()
        )


ATE = MeasuredTarget("difference", ("1", "0"), None)
LEVEL_PAIR = tuple(MeasuredTarget("level", (code,), None) for code in "01")


class TestOtherReports:
    """The reports that reach no declaring row today, on a patched one.

    Each test first asserts that the unpatched label is supported, so a label that was
    experimental for another reason cannot pass for the target check.
    """

    def _row(self, result: Any) -> str:
        row = result["ate"].support.row
        assert row is not None and result["ate"].support.label == "supported"
        return str(row)

    def test_each_draw_of_a_repeated_fit_and_its_ratio(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options: dict[str, Any] = {"cross_fit": True, "n_folds": 5, "repeats": 3}
        plain = _ordinary(**options)
        row = self._row(plain)
        assert _supported(plain.estimates) == {"ey1", "ey0", "ate"}
        ratio = MeasuredTarget("risk_ratio", ("1", "0"), None)
        _with_targets(monkeypatch, row, [ATE, ratio])
        result = _ordinary(**options)
        for report in (result.estimates, *(draw.estimates for draw in result._repeats)):
            assert _supported(report) == {"ate"}
        # The ratio is corrected once over its draws, as the fitted one is, so its interval is the
        # one the study scored. An unmeasured target has none.
        fitted = _ordinary(**options, estimands=("rr", "ey1", "ey0"))["rr"]
        ratio_support = result.ratio("ey1", "ey0", kind="rr")
        assert ratio_support.ci == pytest.approx(fitted.ci, rel=1e-9)
        assert ratio_support.support.label == "supported"
        found = result.ratio("ey1", "ey0", kind="or").support
        assert found.label == "experimental" and "not this estimate" in found.reason
        assert result.contrast(lambda x: x[0] - x[1], ["ey1", "ey0"]).support.label == (
            "experimental"
        )

    def test_the_reports_of_a_cross_validated_fit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        options: dict[str, Any] = {"cross_fit": True, "n_folds": 10, "cv_evaluation": True}
        plain = _ordinary(**options)
        row = self._row(plain)
        _with_targets(monkeypatch, row, [ATE])
        result = _ordinary(**options)
        report = result.extra["cv_tmle"]
        before = plain.extra["cv_tmle"]
        for found, unpatched in (
            (result.estimates, plain.estimates),
            (report.fold_evaluated, before.fold_evaluated),
        ):
            assert _supported(unpatched) - {"ate"} != set()
            assert _supported(found) == {"ate"}
        # The pooled report is another estimator, so it takes no label of the row (X274).
        assert _supported(before.pooled) == _supported(report.pooled) == set()

    def test_a_band_is_not_checked_beyond_its_estimates(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options: dict[str, Any] = {"simultaneous": True, "band_reference": "t"}
        plain = _ordinary(**options)
        row = self._row(plain)
        assert plain.simultaneous.support.label == "supported"
        with monkeypatch.context() as patch:
            _with_targets(patch, row, [ATE, *LEVEL_PAIR])
            assert _ordinary(**options).simultaneous.support.label == "supported"
        _with_targets(monkeypatch, row, [ATE])
        assert _ordinary(**options).simultaneous.support.label == "experimental"

    def test_a_percentile_interval_reads_its_own_targets(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        options: dict[str, Any] = {"n_bootstrap": 200}
        plain = _ordinary(**options)
        row = self._row(plain)
        # The percentile study of this row scored the ATE alone (X287).
        assert plain["ate"].bootstrap.support.label == "supported"
        assert plain["ey1"].bootstrap.support.label == "experimental"
        with monkeypatch.context() as patch:
            _with_targets(patch, row, [*LEVEL_PAIR, replace(ATE, interval="percentile")])
            result = _ordinary(**options)
        assert _supported(result.estimates) == {"ey1", "ey0"}
        assert result["ate"].bootstrap.support.label == "supported"
        assert result["ey1"].bootstrap.support.label == "experimental"
        assert result.ratio("ey1", "ey0").bootstrap.support.label == "experimental"
        _with_targets(monkeypatch, row, [ATE])
        result = _ordinary(**options)
        assert _supported(result.estimates) == {"ate"}
        assert result["ate"].bootstrap.support.label == "experimental"

    def test_a_longitudinal_row_is_left_to_its_own_check(self) -> None:
        rows = [r for r in _support.registered_rows() if r.targets and r.key.kind != "point"]
        assert len(rows) > 40
        for row in rows:
            support = support_for(Classification(row.key, {}, row), "influence_curve")
            assert "not this estimate" not in support.reason and support.row_record is None

    @pytest.mark.parametrize(
        "route", ["linearized", "no_df", "retarget", "refit", "failed_refit", "jackknife"]
    )
    def test_a_restamp_after_the_fit_names_its_estimate(
        self, route: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Each variance route that rebuilds a label passes the name of the estimate it rebuilds.

        No row on these routes declares targets, so the name shows in no label today. The
        classifier is wrapped to record the name it was given and to write it into the reason, on
        the calls that come from the estimator's callbacks alone.
        """
        from cleverly.inference import replicate
        from tests.unit import test_cluster_jackknife as clusters
        from tests.unit import test_replicate_weights as weights

        # ``cleverly.estimators.tmle`` is also a function, which hides the module's attribute.
        module = importlib.import_module("cleverly.estimators.tmle")

        seen: list[str | None] = []

        def named(classification: Any, status: Any, *args: Any, **options: Any) -> Any:
            support = support_for(classification, status, *args, **options)
            if sys._getframe(1).f_code.co_name != "<lambda>":
                return support
            seen.append(options.get("estimand"))
            return replace(support, reason=f"<{options.get('estimand')}>")

        def with_a_failure(function: Any) -> Any:
            """``function`` with the first refit reported as failed, so every label is withheld."""

            def failing(estimates: Any, refits: Any, *args: Any, **options: Any) -> Any:
                refits = [(refits[0][0], None, "failed"), *refits[1:]]
                return function(estimates, refits, *args, **options)

            return failing

        if route == "jackknife":
            # The registry refuses a point jackknife; the construction still runs under the patch.
            monkeypatch.setattr(clusters.cluster_jackknife, "JACKKNIFE_FAMILY_REFUSALS", {})
            monkeypatch.setattr(module, "jackknife_count_refusal", lambda *args: None)
            monkeypatch.setattr(
                module, "jackknife_estimates", with_a_failure(module.jackknife_estimates)
            )
        if route == "failed_refit":
            monkeypatch.setattr(module, "refit_estimates", with_a_failure(module.refit_estimates))
        if route == "no_df":
            linearized = replicate.with_linearized

            def without_df(estimate: Any, *args: Any, **options: Any) -> Any:
                """One estimate on no degree of freedom, which withholds the others too."""
                found = linearized(estimate, *args, **options)
                if estimate.name != "ey1":
                    return found
                return replace(found, inference=replicate._NO_DF_STATUS, reference_df=None)

            monkeypatch.setattr(replicate, "with_linearized", without_df)

        def fitted() -> Any:
            if route == "jackknife":
                return clusters.fit_point(
                    clusters.point_frame(8), **clusters.glm_learners(cluster_variance="jackknife")
                )
            frame, design = weights._brr_frame()
            options = {"replicate_variance": "refit"} if "refit" in route else {}
            estimator = weights._tmle(estimands=["ey1", "ey0", "ate"], **options)
            return weights._fit(estimator, weights._data(frame, replicates=design))

        if route == "retarget":
            result = fitted()
            monkeypatch.setattr(module, "support_for", named)
            estimates, _ = result.estimator.retarget(
                result.data, result.nuisance, estimands=("ey1", "ey0", "ate")
            )
            # The labels show no exchange of two names on this route, so read the order.
            assert seen == list(estimates)
        else:
            monkeypatch.setattr(module, "support_for", named)
            estimates = fitted().estimates
        assert set(estimates) == {"ey1", "ey0", "ate"}
        if route in ("no_df", "failed_refit", "jackknife"):
            # A withheld label is the last one written, so it still shows the name.
            assert not any(item.supplies_inference for item in estimates.values())
            for name, estimate in estimates.items():
                assert f"<{name}>" in estimate.support.reason
        assert set(seen) == {"ey1", "ey0", "ate"}


class TestDirectCalls:
    """The public functions that see estimates and not their fit."""

    def _direct(self, estimates: Any, first: str, second: str, n: int) -> tuple[Any, ...]:
        difference = smooth_contrast(estimates, lambda x: x[0] - x[1], [first, second], n=n)
        weights = {first: 1.0, second: -1.0}
        total = linear_functional(estimates, weights, n=n, name="q", scale="difference")
        return difference, ratio_contrast(estimates, first, second, n=n, name="q"), total

    def test_no_direct_call_is_supported_on_a_declaring_point_row(self) -> None:
        result = _shared(law.THREE_ARM, "guarded", "high")
        assert {"ey[low]", "ey[mid]", "rr[mid vs high]"} <= _supported(result.estimates)
        for pair in (("ey[low]", "ey[mid]"), ("ey[mid]", "ey[high]")):
            for found in self._direct(result.estimates, *pair, result.n):
                assert found.support.label == "experimental"
                assert "D10.three_arm measured only" in found.support.reason
        assert result.ratio("ey[mid]", "ey[high]").support.label == "supported"

    def test_no_direct_call_is_supported_on_a_declaring_longitudinal_row(self) -> None:
        row = next(row for row in _support.registered_rows() if row.id == "G11.nodes4")
        record = support_for(Classification(row.key, {}, row), "influence_curve")
        assert record.label == "supported"
        found = _support.unchecked_derived(record, [record])
        assert found.label == "experimental"
        assert "G11.nodes4 measured" in found.reason and "not this estimate" in found.reason

    def test_a_point_row_without_targets_supports_no_direct_call_either(self) -> None:
        # A direct call sees estimates and not their fit, so it cannot match a study (X264).
        result = _ordinary()
        for found in self._direct(result.estimates, "ey1", "ey0", result.n):
            assert found.support.label == "experimental"
            assert "No registered study checks this point contrast" in found.support.reason
            assert "not this estimate" not in found.support.reason


class TestIndependentArithmetic:
    """Every functional against a solver of the armwise score written here."""

    def _solve(self, scenario: str, mu: np.ndarray) -> tuple[dict[Any, float], dict[Any, Any]]:
        frame, table = _frame(scenario), law.LAWS[scenario]
        w = frame["W"].to_numpy(dtype=int)
        observed = (frame["DeltaA"] == 1) & (frame["Delta"] == 1)
        outcome = frame["Y"].fillna(0.0).to_numpy(dtype=float)
        means, curves = {}, {}
        for column, label in enumerate(table.labels):
            follows = (observed & (frame["A"] == label)).to_numpy(dtype=float)
            inverse = 1.0 / table.composite[w, column]
            offset = logit(mu[w, column])

            def update(epsilon: float, offset: Any = offset, inverse: Any = inverse) -> np.ndarray:
                return np.asarray(expit(offset + epsilon * inverse))

            def score(
                epsilon: float, update: Any = update, weight: Any = follows * inverse
            ) -> float:
                return float(np.sum(weight * (outcome - update(epsilon))))

            targeted = update(brentq(score, -5.0, 5.0, xtol=1e-15))
            means[label] = float(targeted.mean())
            curves[label] = follows * inverse * (outcome - targeted) + targeted - means[label]
            assert abs(means[label] - mu[w, column].mean()) > 1e-3
        return means, curves

    @pytest.mark.parametrize("setting", ["tables", "drift"])
    @pytest.mark.parametrize(
        ("scenario", "reference"),
        [(law.BINARY, None), (law.THREE_ARM, "high"), (law.THREE_ARM, "mid")],
    )
    def test_the_estimates_and_their_curves(
        self, scenario: str, reference: str | None, setting: str
    ) -> None:
        table = law.LAWS[scenario]
        mu = np.full_like(table.mu, law.DRIFT_MU) if setting == "drift" else table.mu
        means, curves = self._solve(scenario, mu)
        result = _shared(scenario, setting, reference)
        checked = 0
        for name, functional in law.FUNCTIONALS[scenario].items():
            if name not in result.estimates:
                continue
            estimate = result[name]
            assert estimate.psi == pytest.approx(law.value(functional, means), abs=1e-8)
            first = functional.arms[0]
            slope: Callable[[float], float] = {
                "rr": lambda p: 1.0 / p,
                "or": lambda p: 1.0 / (p * (1.0 - p)),
            }.get(functional.statistic, lambda p: 1.0)
            curve = slope(means[first]) * curves[first]
            if len(functional.arms) == 2:
                second = functional.arms[1]
                curve = curve - slope(means[second]) * curves[second]
            np.testing.assert_allclose(estimate.influence_curve, curve, atol=1e-7)
            checked += 1
        assert checked == (5 if scenario == law.BINARY else 6 if reference == "mid" else 9)


# ------------------------------------------------------------------------- mutations

Mutation = Callable[[pytest.MonkeyPatch], None]


def _covers(change: Callable[[MeasuredTarget, Target, str], bool]) -> Mutation:
    def apply(patch: pytest.MonkeyPatch) -> None:
        patch.setattr(MeasuredTarget, "covers", change)

    return apply


_COVERS = MeasuredTarget.covers


def _ignore_the_statistic(item: MeasuredTarget, target: Target, interval: Any) -> bool:
    if len(target.regimens) != len(item.regimens):
        return False
    return _COVERS(item, replace(target, statistic=item.statistic), interval)


def _ignore_the_pair(item: MeasuredTarget, target: Target, interval: Any) -> bool:
    return _COVERS(item, replace(target, regimens=item.regimens), interval)


def _drop_the_reversal(item: MeasuredTarget, target: Target, interval: Any) -> bool:
    return target.regimens == item.regimens and _COVERS(item, target, interval)


def _match_labels(patch: pytest.MonkeyPatch) -> None:
    """Read the codes off the reported labels' order in the table, not off the data."""
    original = _support.arm_targets
    codes = {"high": "0", "low": "1", "mid": "2", "A1": "1", "B12": "2", "C3": "0"}

    def by_label(data: Any, reference: float) -> ArmTargets:
        arms = original(data, reference)
        swap = {code: codes.get(label, code) for code, label in arms.labels.items()}
        targets = {
            name: replace(item, regimens=tuple(swap[str(code)] for code in item.regimens))
            for name, item in arms.targets.items()
        }
        return ArmTargets(targets, arms.labels)

    patch.setattr(_support, "arm_targets", by_label)


def _accept_unknown_names(patch: pytest.MonkeyPatch) -> None:
    original = _support._is_measured
    patch.setattr(
        _support, "_is_measured", lambda row, target, i: target is None or original(row, target, i)
    )


def _skip_experimental_records(patch: pytest.MonkeyPatch) -> None:
    original = _support._qualify_point

    def only_supported(record: Any, *arguments: Any) -> Any:
        return record if record.label != "supported" else original(record, *arguments)

    patch.setattr(_support, "_qualify_point", only_supported)


def _skip_the_derived_check(patch: pytest.MonkeyPatch) -> None:
    patch.setattr(base_module.TMLEResult, "_target_checked", lambda self, derived, *_: derived)


def _read_the_target_off_the_name(patch: pytest.MonkeyPatch) -> None:
    def by_name(self: Any, derived: Any, names: Any, kind: Any = None) -> Any:
        parents = [self.estimates[name].support for name in names]
        arms = arm_targets(self.data, self.config.reference_arm)
        target = arms.targets.get(derived.name)
        support = _support.qualify_derived(derived.support, parents, target, "wald", arms)
        return replace(derived, support=support)

    patch.setattr(base_module.TMLEResult, "_target_checked", by_name)


def _let_a_contrast_read_the_row_record(patch: pytest.MonkeyPatch) -> None:
    original = base_module.TMLEResult._target_checked

    def skipped(self: Any, derived: Any, names: Any, kind: Any = None) -> Any:
        if kind is not None:
            return original(self, derived, names, kind)
        records = [_support.before_target_check(self.estimates[name].support) for name in names]
        return replace(
            derived, support=_support.combine_support(records, kind="derived", interval="wald")
        )

    patch.setattr(base_module.TMLEResult, "_target_checked", skipped)


class TestMutations:
    """Each part of the rule, turned off, must move a label the tests above pin."""

    @pytest.fixture(autouse=True)
    def _one_pair(self, only_mid_high: None) -> None:
        """The mutations run where a single difference is declared."""

    @staticmethod
    def _labels(names: tuple[str, ...] = ("ey[mid]", "ey[high]")) -> dict[str, str]:
        """The labels the unmutated rule pins, and those of the two derived estimates."""
        out: dict[str, str] = {}
        for reference in ("high", "mid"):
            result = _fit(law.THREE_ARM, "tables", reference=reference)
            out |= {f"{reference}/{n}": e.support.label for n, e in result.estimates.items()}
        # With the means alone, no direct ratio of the fit lends its label to the derived one.
        means = _fit(law.THREE_ARM, "tables", request=("ey",))
        out["ratio"] = means.ratio(*names).support.label
        out["named ratio"] = means.ratio(*names, name="ate[mid vs high]").support.label
        out["contrast"] = result.contrast(lambda x: x[0] - x[1], names).support.label
        renamed = _renamed(("A1", "B12", "C3"))
        out |= {f"renamed/{n}": e.support.label for n, e in renamed.estimates.items()}
        unknown = _support.support_for(
            Classification(
                next(r for r in _support.registered_rows() if r.id == "D10.tmle_three_arm").key,
                {},
                next(r for r in _support.registered_rows() if r.id == "D10.tmle_three_arm"),
                arms=_support.arm_targets(result.data, 0.0),
            ),
            "influence_curve",
            estimand="att",
        )
        out["unknown"] = unknown.label
        return out

    EXPECTED = frozenset({"high/ate[mid vs high]", "mid/ate[high vs mid]", "renamed/ate[A1 vs C3]"})

    def test_the_rule_supports_the_declared_pair_alone(self) -> None:
        found = {name for name, label in self._labels().items() if label == "supported"}
        assert found == self.EXPECTED

    @pytest.mark.parametrize(
        ("mutate", "moved"),
        [
            (_covers(_ignore_the_statistic), "high/rr[mid vs high]"),
            (_covers(_ignore_the_pair), "high/ate[low vs high]"),
            (_covers(_drop_the_reversal), "mid/ate[high vs mid]"),
            (_match_labels, "renamed/ate[A1 vs C3]"),
            (_accept_unknown_names, "unknown"),
            (_read_the_target_off_the_name, "named ratio"),
            (_let_a_contrast_read_the_row_record, "contrast"),
            (_skip_the_derived_check, "ratio"),
        ],
        ids=lambda item: item if isinstance(item, str) else "",
    )
    def test_a_dropped_part_moves_a_pinned_label(
        self, monkeypatch: pytest.MonkeyPatch, mutate: Mutation, moved: str
    ) -> None:
        before = self._labels()[moved]
        mutate(monkeypatch)
        assert self._labels()[moved] != before

    def test_dropping_the_reason_of_an_experimental_record_is_seen(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def reason() -> str:
            result = _fit(law.THREE_ARM, "tables", g_bounds=(0.2, 0.8))
            return str(result["ey[mid]"].support.reason)

        assert "not this estimate" in reason()
        _skip_experimental_records(monkeypatch)
        assert "not this estimate" not in reason()

    def test_a_point_target_matches_no_visit(self) -> None:
        point, visit = Target("level", ("1",), None), Target("level", ("1",), 3)
        assert MeasuredTarget("level", ("1",), None).covers(point, "wald")
        assert MeasuredTarget("level", ("1",), (1, 5)).covers(visit, "wald")
        assert not MeasuredTarget("level", ("1",), None).covers(visit, "wald")
        assert not MeasuredTarget("level", ("1",), (1, 5)).covers(point, "wald")
