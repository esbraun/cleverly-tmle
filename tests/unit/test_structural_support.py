"""The support label of ``StructuralNestedMean`` (RM42b).

The rows ``G42`` of :mod:`cleverly._support_rows` name the engine ``snmm``. Each covers one key
that the registered study ``structural-nested-mean`` (X44) fits: cross-fitted, with the point
estimate and the Wald interval. Each class below names a component that can vanish and a
witness that fails when it does.

* ``TestTheStudyRowsCoverTheFit`` pins that a cross-fitted ``GLM`` fit of two binary nodes reads
  a separate label for each target on ``G42.two_nodes``, that its band stays ``experimental``, and that the fit
  reads ``experimental`` once the ``G42`` rows are removed.
* ``TestAnUncoveredFitReadsExperimental`` pins the label, the reason and the nearest row of an
  in-sample fit, which no row covers, at every surface a reader meets: the estimate, the frame,
  the summary, the bands and a saved result.
* ``TestTheKeyReadsTheFit`` pins the axes of the support key, so a later row can cover a fit.
* ``TestARowCoversTheKey`` registers a row built from a fit's own key. The same fit then reads
  ``supported``, and a row that differs on one axis leaves it ``experimental``. The control
  that drops the classification reads the unclassified default and fails the first test.
* ``TestTheStatusesKeepTheirIntervals`` pins which statuses show an interval under the label
  and which withhold it.
* ``TestTheModelCheckCarriesTheLabel`` pins the label of the check and its refusal on a
  withheld status.
* ``TestARepeatedFitKeysItsSplits`` pins the four options of a repeated key (X165-F10b): the
  split source, the realized fold count, the splits the median combines and the unit count.
  The row ``G42.repeated``, which the study ``structural-nested-mean-repeated`` measured, covers
  drawn ``2 x 11`` and ``2 x 13`` fits at ``n = 500``; every other shape reads
  ``experimental`` with a reason that names the option on which it differs. A cluster-capped
  fit, whose splits are one partition, keys a single split.
* ``TestTheSplitOptionsCompare`` pins the boundary witnesses of the range options: 500 units
  covered and 499 not, 11 splits covered, 12 not and 13 covered.
* ``TestTheRepeatedRowsComparisonsBite`` mutates each of the four comparisons against
  ``G42.repeated`` (units, outer folds, parity of the split count, split source) and shows the
  fit that the comparison keeps ``experimental`` then reads ``supported``.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression

import cleverly
from cleverly import _support
from cleverly._summary import vocabulary
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import UNCLASSIFIED, SupportRow, structural_key
from cleverly.exceptions import CapabilityError, MethodConfigurationError, RefusalReason
from cleverly.learners import GLM
from cleverly.longitudinal import StructuralNestedMean, estimator, snmm
from cleverly.longitudinal import structural as module

from .. import discrete_law_structural as laws
from ._inference_status_support import assert_shows_interval
from .test_structural_nested_mean import GLMS, REGIMENS, SIM, _fit, _simulated

#: The reason of an estimate that no row covers, up to the nearest-row report.
NO_STUDY = "No registered study covers this configuration."

#: The known support of the simulated outcome, which a cross-fitted check of a continuous outcome needs.
BOUNDS = (-15.0, 15.0)


#: The default plans and one more, whose difference from never treating no study scored.
WITH_LATE = {"never": [0, 0], "always": [1, 1], "late": [0, 1]}
LATE = "ate_regimen[late vs never]"


def fit(frame: Any = None, **settings: Any) -> Any:
    """A cross-fitted GLM fit with two static regimens and its default bands."""
    options = {"regimens": REGIMENS, "n_folds": 5, **GLMS, "simultaneous": True} | settings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return snmm(_simulated() if frame is None else frame, **options, **SIM)


@pytest.fixture(scope="module")
def result() -> Any:
    return fit()


@pytest.fixture(scope="module")
def uncovered() -> Any:
    """An in-sample ``GLM`` fit. The ``G42`` rows are cross-fitted, so no row covers it."""
    return fit(n_folds=1)


def _assert_zero_plan_is_the_reference(result: Any, plan: str) -> None:
    """The rows declare the all-zero level on the checks of ``ey_reference``: the same statistic."""
    for estimates in [result.estimates, *(part.estimates for part in result._repeats)]:
        level, reference = estimates[f"ey_regimen[{plan}]"], estimates["ey_reference"]
        assert np.array_equal(level.influence_curve, reference.influence_curve)
        for field in ("psi", "inference", "reference_df", "support"):
            assert getattr(level, field) == getattr(reference, field), field
        if level.supplies_inference:
            assert level.std_error == reference.std_error


def _assert_labels(result: Any, row: str, missed: set[str]) -> None:
    """Check the final report and every split of a covered configuration."""
    assert missed < set(result.estimates)
    for estimates in [result.estimates, *(part.estimates for part in result._repeats)]:
        for name, estimate in estimates.items():
            record = estimate.support
            assert record.row == row, name
            if name in missed:
                assert record.label == "experimental" and record.evidence == (), name
                assert record.reason.startswith(f"Row {row} measured only "), name
                assert record.row_record is not None
                assert record.row_record == estimates["ey_reference"].support
            else:
                assert record.label == "supported", name
                assert record.row_record is None


class TestTheStudyRowsCoverTheFit:
    def test_every_estimate_but_an_unscored_difference_is_supported(self, result: Any) -> None:
        _assert_labels(result, "G42.two_nodes", set())
        _assert_zero_plan_is_the_reference(result, "never")
        assert set(result.to_frame()["support"]) == {"supported"}
        mixed = fit(regimens=WITH_LATE)
        _assert_labels(mixed, "G42.two_nodes", {LATE})
        for name, estimate in mixed.estimates.items():
            assert _support.before_target_check(estimate.support).evidence == (
                "structural-nested-mean",
                "structural-nested-mean-repeated",
            ), name
        assert list(mixed.to_frame()["support"]) == [
            estimate.support.label for estimate in mixed.estimates.values()
        ]
        assert LATE in mixed.summary().note("experimental").text

    def test_the_band_is_experimental_because_the_row_licenses_no_band(self, result: Any) -> None:
        assert result.simultaneous is not None
        support = result.simultaneous.support
        assert support.label == "experimental"
        assert "G42.two_nodes licenses no simultaneous band" in support.reason

    def test_removing_the_study_rows_leaves_the_fit_experimental(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        rows = tuple(row for row in _support.registered_rows() if not row.id.startswith("G42"))
        monkeypatch.setattr(_support, "registered_rows", lambda: rows)
        estimate = fit()["ey_regimen[always]"]
        assert estimate.support.label == "experimental"
        assert estimate.support.reason.startswith(NO_STUDY)

    def test_a_booster_regression_learner_keeps_the_row(self) -> None:
        """No row names a learner (X129), so a booster regression keeps the study row.

        The row's limits state the rate condition and the fixed-size booster an earlier draft
        of the study found biased; the label does not single the learner out.
        """
        booster = HistGradientBoostingRegressor(max_iter=10)
        result = fit(regression_learner=booster)
        _assert_labels(result, "G42.two_nodes", set())
        estimate = result["ey_regimen[always]"]
        assert estimate.support.label == "supported"
        assert estimate.support.row == "G42.two_nodes"
        assert any("rate condition" in limit for limit in estimate.support.limits)

    def test_no_study_row_names_a_learner(self) -> None:
        rows = [row for row in _support.registered_rows() if row.id.startswith("G42")]
        assert rows
        assert all(row.stacked_score_learners is None for row in rows)


class TestMeasuredRegimens:
    def test_means_and_differences_read_their_own_paths(self) -> None:
        plans = {"off": [0, 0], "early": [1, 0], "late": [0, 1], "both": [1, 1]}
        result = fit(regimens=plans, reference="off")
        missed = "ate_regimen[late vs off]"
        _assert_labels(result, "G42.two_nodes", {missed})
        reason = result[missed].support.reason
        assert "the plan (arm 1, then arm 0) from static arm 0 at visit 2" in reason
        assert reason in result.check_model(q_bounds=BOUNDS).support.reason

        # The early difference reverses. Two measured means alone do not cover their pair.
        reversed_fit = fit(regimens=plans, reference="early")
        _assert_labels(
            reversed_fit,
            "G42.two_nodes",
            {"ate_regimen[late vs early]", "ate_regimen[both vs early]"},
        )
        _assert_zero_plan_is_the_reference(reversed_fit, "off")

    def test_the_zero_plan_is_the_reference_mean_with_blip_features(self) -> None:
        result = fit(blip_features={1: ["W"], 2: ["W", "A1"]})
        assert result["ate_regimen[never vs always]"].psi != 0.0
        _assert_zero_plan_is_the_reference(result, "never")

    def test_three_nodes_cover_only_two_differences(self) -> None:
        frame = _simulated().assign(A3=np.random.default_rng(1).binomial(1, 0.5, 600))
        plans = {"zero": [0, 0, 0], "full": [1, 1, 1], "gap": [1, 0, 1], "other": [1, 1, 0]}
        result = snmm(
            frame,
            regimens=plans,
            outcome="Y",
            treatment=["A1", "A2", "A3"],
            baseline=["W"],
            time_varying=[["S1"], ["S2"], []],
            outcome_learner=GLM(family="gaussian"),
            treatment_learner=GLM(family="binomial"),
            random_state=0,
            simultaneous=False,
            n_folds=10,
        )
        _assert_labels(
            result,
            "G42.three_nodes",
            {f"ey_regimen[{plan}]" for plan in plans if plan != "zero"}
            | {"ate_regimen[other vs zero]"},
        )
        _assert_zero_plan_is_the_reference(result, "zero")
        for plan in ("full", "gap"):
            assert result[f"ate_regimen[{plan} vs zero]"].support.label == "supported"

    def test_categorical_nodes_use_their_own_dense_codes(self) -> None:
        rng = np.random.default_rng(1)
        frame = _simulated().assign(A1=rng.choice([2, 4, 7], 600), A2=rng.choice([3, 6, 9], 600))
        result = fit(
            frame,
            regimens={"base": [2, 3], "up": [4, 9], "down": [7, 6]},
            treatment_learner=GLM(family="multinomial"),
            n_folds=10,
        )
        _assert_labels(result, "G42.categorical", {"ey_regimen[down]"})
        _assert_zero_plan_is_the_reference(result, "base")

    def test_doses_match_exactly_at_each_node(self) -> None:
        rng = np.random.default_rng(1)
        frame = _simulated().assign(A1=rng.normal(size=600), A2=rng.normal(size=600))
        result = fit(
            frame,
            continuous_treatment=["A1", "A2"],
            treatment_learner=GLM(family="gaussian"),
            n_folds=10,
            regimens={
                "zero": [-0.0, 0.0],
                "mid": [0.5, 0.25],
                "high": [1.0, -0.5],
                "near": [0.5, np.nextafter(0.25, 1.0)],
            },
        )
        _assert_labels(
            result,
            "G42.dose",
            {"ey_regimen[high]", "ey_regimen[near]", "ate_regimen[near vs zero]"},
        )
        _assert_zero_plan_is_the_reference(result, "zero")
        reason = result["ey_regimen[high]"].support.reason
        assert "dose 0.5, then dose 0.25" in reason
        assert "dose 1.0, then dose -0.5" in reason
        assert "from dose 0.0 at visit 2" in reason

    def test_weights_do_not_inherit_the_unweighted_targets(self) -> None:
        frame = _simulated().assign(w=np.random.default_rng(1).uniform(0.5, 1.5, 600))
        result = fit(
            frame,
            weights="w",
            n_folds=10,
            regimens=REGIMENS | {"early": [1, 0]},
            reference="never",
        )
        _assert_labels(
            result,
            "G42.weighted",
            {"ey_regimen[early]", "ate_regimen[early vs never]"},
        )
        _assert_zero_plan_is_the_reference(result, "never")

    def test_disabling_the_check_changes_only_the_labels(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        result = fit(regimens=WITH_LATE)
        monkeypatch.setattr(estimator, "qualify_target", lambda record, *_: record)
        plain = fit(regimens=WITH_LATE)
        assert all(estimate.support.label == "supported" for estimate in plain.estimates.values())
        with pytest.raises(AssertionError, match=r"ate_regimen\[late vs never\]"):
            _assert_labels(plain, "G42.two_nodes", {LATE})
        for name, checked in result.estimates.items():
            other = plain[name]
            assert (checked.psi, checked.std_error, checked.ci, checked.pvalue) == (
                other.psi,
                other.std_error,
                other.ci,
                other.pvalue,
            )
            assert np.array_equal(checked.influence_curve, other.influence_curve)
            assert checked.inference == other.inference
        assert result.simultaneous.bands == plain.simultaneous.bands


class TestAnUncoveredFitReadsExperimental:
    def test_every_estimate_is_experimental_with_the_nearest_row(self, uncovered: Any) -> None:
        assert uncovered.estimates
        for name, estimate in uncovered.estimates.items():
            support = estimate.support
            assert support.label == "experimental", name
            assert support.row is None
            assert support.reason.startswith(NO_STUDY), name
            assert "Nearest row: G42.two_nodes" in support.reason, name
            assert "differing on splitting" in support.reason, name
            assert support is not UNCLASSIFIED

    def test_the_repr_and_the_frame_carry_the_label(self, uncovered: Any) -> None:
        assert repr(uncovered["ey_regimen[always]"]).count(", experimental") == 1
        frame = uncovered.to_frame()
        assert set(frame["support"]) == {"experimental"}
        assert all(str(reason).startswith(NO_STUDY) for reason in frame["support_reason"])

    def test_the_summary_prints_the_column_and_one_note_per_reason(self, uncovered: Any) -> None:
        summary = uncovered.summary(detail="full")
        assert summary.table("estimates").columns[-1] == vocabulary.SUPPORT
        assert summary.note_codes.count("experimental") == 1
        reasons = [
            line
            for line in summary.section(vocabulary.SECTION_SETTINGS).lines
            if line.startswith("Why the rows are experimental:")
        ]
        assert len(reasons) == 1
        reason = uncovered["ey_regimen[always]"].support.reason
        assert plain_support_reason(reason) in reasons[0]

    def test_the_bands_and_a_contrast_carry_the_label(self, uncovered: Any) -> None:
        assert uncovered.simultaneous is not None
        assert uncovered.simultaneous.support.label == "experimental"
        bands = uncovered.summary().note("simultaneous_bands").text
        assert vocabulary.NOTE_TEXTS["bands_experimental"] in bands
        derived = uncovered.contrast(
            lambda psi: psi[0] - psi[1],
            ["ey_regimen[always]", "ey_regimen[never]"],
        )
        assert derived.support.label == "experimental"

    def test_the_label_and_the_key_survive_save_and_load(
        self, uncovered: Any, tmp_path: Any
    ) -> None:
        path = tmp_path / "snmm.joblib"
        uncovered.save(path)
        loaded = cleverly.load(path)
        assert loaded.config.support_key == uncovered.config.support_key
        assert loaded.config.support_key is not None
        for name, estimate in uncovered.estimates.items():
            assert loaded[name].support == estimate.support
        assert loaded.simultaneous.support == uncovered.simultaneous.support

    def test_dropping_the_classification_fails_the_witness(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(module, "classify_structural_fit", lambda *a, **k: None)
        mutant = fit()
        estimate = mutant["ey_regimen[always]"]
        assert estimate.support == UNCLASSIFIED
        assert mutant.config.support_key is None
        assert not estimate.support.reason.startswith(NO_STUDY)


class TestTheKeyReadsTheFit:
    def key(self, **settings: Any) -> Any:
        return fit(**settings).config.support_key

    def test_the_engine_family_and_splitting(self) -> None:
        key = self.key()
        assert key.engine == ("snmm",)
        assert key.family == frozenset({"end_of_study", "blips", "regimens", "static"})
        assert key.splitting == ("cross_fitted",)
        assert key.weighting == "none"
        assert key.dependence == "iid"
        assert dict(key.options) == {"covariate_features": False, "single_split_folds": 5}

    def test_an_in_sample_fit_a_missing_regimen_and_a_covariate_feature(self) -> None:
        assert self.key(n_folds=1).splitting == ("in_sample",)
        assert self.key(regimens=None).family == frozenset({"end_of_study", "blips"})
        with_covariate = self.key(regimens=None, blip_features={2: ["S2"]})
        assert dict(with_covariate.options)["covariate_features"] is True

    def test_weights_and_clusters(self) -> None:
        frame = _simulated(clusters=8)
        frame["w"] = np.random.default_rng(1).uniform(0.5, 1.5, len(frame))
        assert self.key(frame=frame, weights="w").weighting == "fixed"
        assert self.key(frame=frame, weights="w", weights_estimated=True).weighting == "estimated"
        assert self.key(frame=frame, id="id").dependence == "below_floor"
        assert self.key(frame=_simulated(clusters=30), id="id").dependence == "t"

    def test_a_dose_node_reads_a_continuous_treatment_axis(self) -> None:
        key = _fit(laws.law_c(), None, None).config.support_key
        assert key.treatment[0] == "continuous"

    def test_the_learner_classes_are_in_the_classification_and_not_the_key(self) -> None:
        estimator = StructuralNestedMean(REGIMENS, **GLMS)
        key, learners = structural_key(
            estimator,
            _prepared(),
            cross_fitted=True,
            has_regimens=True,
            covariate_features=False,
            outer_folds=5,
            distinct_splits=1,
            combined_splits=1,
            split_source="drawn",
        )
        assert learners == {"outcome": GLM, "treatment": GLM, "regression": None}
        assert "GLM" not in repr(key)


def _prepared() -> Any:
    from cleverly.longitudinal.estimator import _SequentialEstimator

    return _SequentialEstimator._prepare(
        _simulated(),
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W"],
        time_varying=[["S1"], ["S2"]],
        censoring=None,
        id=None,
        weights=None,
        weights_type="probability",
        weights_estimated=False,
        family="auto",
    )


def covering_row(key: Any, *, row_id: str = "SNM-TEST", **replacements: Any) -> SupportRow:
    """A row that names every axis of ``key``, licenses every kind and pins the GLM learners."""

    return SupportRow(
        id=row_id,
        key=replace(key, **replacements),
        kinds=frozenset({"point", "wald", "wald_t", "band", "derived"}),
        evidence=("structural-nested-mean-test",),
        stacked_score_learners={"outcome": GLM, "treatment": GLM},
    )


class TestARowCoversTheKey:
    def test_a_row_built_from_the_fit_key_makes_the_fit_supported(
        self, result: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row = covering_row(result.config.support_key)
        monkeypatch.setattr(_support, "registered_rows", lambda: (row,))
        covered = fit()
        for name, estimate in covered.estimates.items():
            assert estimate.support.label == "supported", name
            assert estimate.support.row == "SNM-TEST"
            assert estimate.support.evidence == ("structural-nested-mean-test",)
        assert covered.simultaneous.support.label == "supported"
        assert set(covered.to_frame()["support"]) == {"supported"}
        derived = covered.contrast(
            lambda psi: psi[0] - psi[1], ["ey_regimen[always]", "ey_regimen[never]"]
        )
        assert derived.support.label == "supported"
        assert vocabulary.SUPPORT not in covered.summary().table("estimates").columns

    def test_a_row_that_differs_on_one_axis_leaves_the_fit_experimental(
        self, result: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        row = covering_row(result.config.support_key, weighting="fixed")
        monkeypatch.setattr(_support, "registered_rows", lambda: (row,))
        other = fit()
        estimate = other["ey_regimen[always]"]
        assert estimate.support.label == "experimental"
        assert "Nearest row: SNM-TEST" in estimate.support.reason
        assert "differing on weighting" in estimate.support.reason

    def test_a_row_that_names_another_learner_leaves_the_fit_experimental(
        self, result: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        row = replace(
            covering_row(result.config.support_key),
            stacked_score_learners={"outcome": LinearRegression},
        )
        monkeypatch.setattr(_support, "registered_rows", lambda: (row,))
        assert fit()["ey_regimen[always]"].support.label == "experimental"

    def test_a_row_without_the_band_kind_leaves_the_band_experimental(
        self, result: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:

        row = replace(
            covering_row(result.config.support_key),
            kinds=frozenset({"point", "wald", "derived"}),
        )
        monkeypatch.setattr(_support, "registered_rows", lambda: (row,))
        partial = fit()
        assert partial["ey_regimen[always]"].support.label == "supported"
        assert partial.simultaneous.support.label == "experimental"


class TestTheStatusesKeepTheirIntervals:
    def test_estimated_weights_show_the_plug_in_interval_under_the_label(self) -> None:
        frame = _simulated()
        frame["w"] = np.random.default_rng(1).uniform(0.5, 1.5, len(frame))
        estimated = fit(frame, weights="w", weights_estimated=True)
        assert_shows_interval(estimated, "estimated_weight_plugin", None)
        reason = estimated["ey_regimen[always]"].support.reason
        assert module.status_record("estimated_weight_plugin").shown_reason in reason
        assert "X50" in estimated["ey_regimen[always]"].support.evidence

    def test_few_clusters_show_a_t_interval_under_the_label(self) -> None:
        few = fit(_simulated(clusters=8), id="id", simultaneous=False)
        # The 8 clusters are drawn at random sizes, so the Kish count is about 7.86 and the
        # reference about t(5.86), not t(6).
        assert_shows_interval(few, "few_cluster_plugin", 6, df_tolerance=0.2)

    def test_two_clusters_withhold_the_interval(self) -> None:
        two = fit(_simulated(clusters=2), id="id", n_folds=1, simultaneous=False)
        assert two.inference_status == "no_cluster_variance_plugin"
        estimate = two["ey_regimen[always]"]
        assert estimate.support.label == "experimental"
        assert not estimate.supplies_inference
        with pytest.raises(CapabilityError):
            _ = estimate.ci
        assert two.simultaneous is None
        assert "support" in two.summary()

    def test_two_clusters_cross_fitted_over_eleven_splits_are_refused(self) -> None:
        """Two clusters realize two folds and admit one partition: one split is refused for
        its folds, and eleven are refused for their clusters, since eleven copies of one split
        are that split (X165-F10b)."""
        with pytest.raises(MethodConfigurationError, match="one split of 2 folds"):
            fit(_simulated(clusters=2), id="id", simultaneous=False)
        with pytest.raises(MethodConfigurationError) as raised:
            fit(_simulated(clusters=2), id="id", repeats=11, simultaneous=False)
        message = str(raised.value)
        assert "The data hold 2 clusters, which admit only 1 distinct 2-fold split;" in message
        assert "n_folds >= 5 with at least 5 clusters, or n_folds=1" in message

    def test_an_in_sample_adaptive_fit_withholds_the_interval(self) -> None:
        adaptive = fit(
            n_folds=1,
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            simultaneous=False,
        )
        assert adaptive.inference_status == "adaptive_baseline_plugin"
        estimate = adaptive["ey_regimen[always]"]
        assert estimate.support.label == "experimental"
        with pytest.raises(CapabilityError):
            _ = estimate.ci


class TestTheModelCheckCarriesTheLabel:
    def test_the_check_is_experimental_and_prints_the_reason(self, result: Any) -> None:
        """The structural side is supported, and the ``LTMLE`` side of the check has no row."""
        check = result.check_model(q_bounds=BOUNDS)
        assert check.support.label == "experimental"
        assert NO_STUDY in check.support.reason
        text = check.summary().note("experimental").text
        assert plain_support_reason(check.support.reason) in text

    def test_a_check_on_a_few_cluster_fit_runs_under_the_label(self) -> None:
        few = fit(_simulated(clusters=8), id="id", simultaneous=False)
        check = few.check_model(q_bounds=BOUNDS)
        assert check.support.label == "experimental"
        shown = module.status_record("few_cluster_plugin").shown_reason
        assert shown in check.support.reason

    def test_a_withheld_status_still_refuses_the_check(self) -> None:
        two = fit(_simulated(clusters=2), id="id", n_folds=1, simultaneous=False)
        with pytest.raises(CapabilityError) as raised:
            two.check_model()
        assert raised.value.refusal.reason == RefusalReason.INFERENCE_GAP


# ------------------------------------------------------------- repeated splits (X165-F10b)

#: The row of drawn repeated splits that the repeated-split study measured on two binary nodes.
REPEATED_ROW = "G42.repeated"


def repeated(frame: Any = None, **settings: Any) -> Any:
    """A drawn ``2 x 11`` fit at ``n = 500`` unless ``settings`` say otherwise."""
    options = {"n_folds": 2, "repeats": 11, "simultaneous": False} | settings
    return fit(_simulated(n=500) if frame is None else frame, **options)


def repeated_row(**options: Any) -> SupportRow:
    """The registered row ``G42.repeated`` with ``options`` replacing its own."""
    base = next(row for row in _support.registered_rows() if row.id == REPEATED_ROW)
    values = dict(base.key.options) | options
    return replace(base, key=replace(base.key, options=tuple(values.items())))


def _reason(result: Any) -> str:
    return str(result["ey_regimen[always]"].support.reason)


class TestARepeatedFitKeysItsSplits:
    def test_a_drawn_two_by_eleven_fit_keys_the_four_options(self) -> None:
        key = repeated().config.support_key
        assert key.splitting == ("cross_fitted", "repeated")
        assert dict(key.options) == {
            "covariate_features": False,
            "split_source": "drawn",
            "outer_folds": 2,
            "repeats": 11,
            "units": 500,
        }

    def test_the_registered_row_keys_the_measured_shape(self) -> None:
        row = repeated_row()
        assert row.key.splitting == ("cross_fitted", "repeated")
        assert row.key == repeated().config.support_key

    @pytest.mark.parametrize("repeats", [11, 13])
    def test_odd_counts_from_eleven_read_supported_on_the_repeated_row(self, repeats: int) -> None:
        result = repeated(repeats=repeats, regimens=WITH_LATE)
        _assert_labels(result, REPEATED_ROW, {LATE})
        _assert_zero_plan_is_the_reference(result, "never")
        derived = result.contrast(lambda x: x[0] - x[1], ["ey_regimen[always]", "ey_reference"])
        assert derived.support.label == "experimental"

    def test_an_even_count_reads_experimental(self) -> None:
        reason = _reason(repeated(repeats=12))
        assert "Nearest row: G42.repeated" in reason
        assert "differing on options (repeats)" in reason
        assert (
            "The fit combines 12 splits, an even count; the nearest row's study measured odd "
            "counts (one central split) only."
        ) in reason

    def test_fewer_units_than_the_row_read_experimental(self) -> None:
        assert repeated(_simulated(n=500))["ey_regimen[always]"].support.label == "supported"
        reason = _reason(repeated(_simulated(n=499)))
        assert "differing on options (units)" in reason
        assert "The fit has 499 units; the nearest row's study measured no fewer than 500." in (
            reason
        )

    @pytest.mark.parametrize("n_folds", [3, 4, 5, 10])
    def test_another_fold_count_reads_experimental(self, n_folds: int) -> None:
        reason = _reason(repeated(n_folds=n_folds))
        assert f"differing on options (outer_folds={n_folds})" in reason
        assert (
            f"The fit's splits have {n_folds} folds; the nearest row's study measured repeated "
            "fits of 2 folds only."
        ) in reason

    def test_three_levels_weights_and_clusters_read_experimental(self) -> None:
        three = _simulated(n=500)
        rng = np.random.default_rng(5)
        three["A2"] = np.where(three["A2"] == 1, rng.integers(1, 3, size=len(three)), 0)
        three_level = repeated(three)
        assert three_level.config.support_key.treatment == ("2", "3")
        assert "differing on treatment" in _reason(three_level)
        weighted = _simulated(n=500)
        weighted["w"] = np.random.default_rng(1).uniform(0.5, 1.5, len(weighted))
        assert "differing on" in _reason(repeated(weighted, weights="w"))
        assert repeated(weighted, weights="w")["ey_regimen[always]"].support.label == (
            "experimental"
        )
        clustered = repeated(_simulated(n=500, clusters=40), id="id")
        assert clustered.config.support_key.dependence == "t"
        assert "dependence" in _reason(clustered)
        assert clustered["ey_regimen[always]"].support.label == "experimental"

    def test_frozen_folds_read_experimental(self) -> None:
        drawn = repeated()
        folds = [split.folds for split in drawn.repeats]
        frozen = drawn.estimator.refit(drawn.data, frozen_folds=folds)
        assert frozen.config.split_source == "frozen"
        assert dict(frozen.config.support_key.options)["split_source"] == "frozen"
        reason = _reason(frozen)
        assert "differing on options (split_source='frozen')" in reason
        assert (
            "The fit's splits were supplied as frozen folds; the rows cover splits the fit draws."
        ) in reason
        # Frozen seeds draw the splits, so the refit keys them as drawn.
        seeded = drawn.estimator.refit(
            drawn.data, frozen_seeds=[split.seed for split in drawn.repeats]
        )
        assert seeded["ey_regimen[always]"].support.label == "supported"

    def test_a_refuters_slice_keeps_its_fit_source(self) -> None:
        from cleverly.validation._structural_refute import structural_frozen_folds

        drawn = repeated()
        rows = np.arange(drawn.data.n - 20)
        for parent, source in (
            (drawn, "drawn"),
            (
                drawn.estimator.refit(
                    drawn.data, frozen_folds=[split.folds for split in drawn.repeats]
                ),
                "frozen",
            ),
        ):
            for index in (None, rows):
                splits = structural_frozen_folds(parent, index)
                assert splits.source == source
                data = parent.data if index is None else parent.data.subset(index)
                refit = parent.estimator.refit(data, frozen_folds=splits)
                assert refit.config.split_source == source
                assert dict(refit.config.support_key.options)["split_source"] == source

    def test_frozen_copies_of_one_five_fold_split_are_that_split(self) -> None:
        """Eleven frozen copies of one five-fold split key a single split and read the single
        split's row, estimates and errors: the repeated flag reads the distinct partitions."""
        single = fit(_simulated(n=500), simultaneous=False, regimens=WITH_LATE)
        folds = single.repeats[0].folds
        copies = single.estimator.refit(single.data, frozen_folds=[folds] * 11)
        assert copies.n_repeats == 11
        assert copies.config.support_key.splitting == ("cross_fitted",)
        assert copies.config.support_key == single.config.support_key
        _assert_labels(copies, "G42.two_nodes", {LATE})
        for name, estimate in single.estimates.items():
            assert copies[name].support == estimate.support, name
            assert copies[name].support.row == "G42.two_nodes", name
            assert copies[name].psi == estimate.psi, name
            assert copies[name].std_error == estimate.std_error, name

    def test_a_cluster_capped_fit_keys_a_single_split(self) -> None:
        """Ten folds over five clusters put each cluster in its own fold: one partition, so
        eleven copies of it are that split."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            capped = fit(_simulated(clusters=5), id="id", n_folds=10, repeats=11)
        assert capped.n_repeats == 11
        assert {repeat.folds.n_folds for repeat in capped.repeats} == {5}
        assert capped.config.support_key.splitting == ("cross_fitted",)
        assert dict(capped.config.support_key.options) == {
            "covariate_features": False,
            "single_split_folds": 5,
        }


class TestTheSplitOptionsCompare:
    """Boundary witnesses of :func:`cleverly._support.option_covered` and its sentences."""

    def test_units_and_repeats_are_floors_and_repeats_must_be_odd(self) -> None:
        covered = _support.option_covered
        assert covered("units", 500, 500) and not covered("units", 499, 500)
        assert covered("units", 8000, 500)
        assert [covered("repeats", count, 11) for count in (10, 11, 12, 13, 14, 15)] == [
            False,
            True,
            False,
            True,
            False,
            True,
        ]
        assert covered("split_source", "drawn", "drawn")
        assert not covered("split_source", "frozen", "drawn")
        assert covered("outer_folds", 2, 2) and not covered("outer_folds", 3, 2)

    def test_a_repeated_fit_matches_no_row_that_lacks_the_range_options(self) -> None:
        mine = (("covariate_features", False), ("repeats", 11), ("units", 500))
        assert not _support.options_covered(mine, (("covariate_features", False),))
        assert _support.options_covered(mine, mine)

    def test_fewer_splits_than_the_row_name_the_floor(self) -> None:
        row = repeated_row(repeats=13).key
        fit_key = replace(row, options=repeated_row().key.options)
        assert _support.range_reason(fit_key, row) == (
            "The fit combines 11 splits; the nearest row's study measured no fewer than 13."
        )


class TestTheRepeatedRowsComparisonsBite:
    """Deliberate-mutation controls of the four comparisons against ``G42.repeated``.

    Each fit below reads ``experimental`` only because one comparison of
    :func:`cleverly._support.option_covered` fails. The control replaces that comparison with a
    wrong one, and the same fit then reads ``supported`` on the row (or, for the units floor read
    as an equality, a covered fit reads ``experimental``). A comparison that vanished would leave
    the witnesses of :class:`TestARepeatedFitKeysItsSplits` failing.
    """

    @staticmethod
    def _mutate(
        monkeypatch: pytest.MonkeyPatch, option: str, comparison: Callable[[Any, Any], bool]
    ) -> None:
        original = _support.option_covered

        def mutated(name: str, fit: Any, row: Any) -> bool:
            return comparison(fit, row) if name == option else original(name, fit, row)

        monkeypatch.setattr(_support, "option_covered", mutated)

    @staticmethod
    def _label(result: Any) -> tuple[str, str | None]:
        support = result["ey_regimen[always]"].support
        return support.label, support.row

    def test_units_read_as_a_floor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        below, above = repeated(_simulated(n=499)), repeated(_simulated(n=600))
        assert self._label(below)[0] == "experimental"
        assert self._label(above) == ("supported", REPEATED_ROW)
        self._mutate(monkeypatch, "units", lambda fit, row: True)
        assert self._label(repeated(_simulated(n=499))) == ("supported", REPEATED_ROW)
        self._mutate(monkeypatch, "units", lambda fit, row: fit == row)
        assert self._label(repeated(_simulated(n=600)))[0] == "experimental"

    def test_outer_folds_must_equal_the_rows(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert self._label(repeated(n_folds=3))[0] == "experimental"
        self._mutate(monkeypatch, "outer_folds", lambda fit, row: True)
        assert self._label(repeated(n_folds=3)) == ("supported", REPEATED_ROW)

    def test_an_even_count_fails_on_parity(self, monkeypatch: pytest.MonkeyPatch) -> None:
        assert self._label(repeated(repeats=12))[0] == "experimental"
        self._mutate(monkeypatch, "repeats", lambda fit, row: int(fit) >= int(row))
        assert self._label(repeated(repeats=12)) == ("supported", REPEATED_ROW)
        self._mutate(monkeypatch, "repeats", lambda fit, row: fit == row)
        assert self._label(repeated(repeats=13))[0] == "experimental"

    def test_frozen_folds_fail_on_the_split_source(self, monkeypatch: pytest.MonkeyPatch) -> None:
        drawn = repeated()
        folds = [split.folds for split in drawn.repeats]
        assert self._label(drawn.estimator.refit(drawn.data, frozen_folds=folds))[0] == (
            "experimental"
        )
        self._mutate(monkeypatch, "split_source", lambda fit, row: True)
        frozen = drawn.estimator.refit(drawn.data, frozen_folds=folds)
        assert self._label(frozen) == ("supported", REPEATED_ROW)
