"""How far the selector-path inference refusal reaches past the estimate accessors.

RM12 refuses ``ci``, ``pvalue`` and ``std_error`` on the greedy, ordered and discrete
collaborative paths.  Two surfaces reached those accessors from the inside, so each one
ran the expensive part of its work and then raised a message naming an accessor the caller
had never written.

*   :func:`~cleverly.rank_exposures` fitted one complete model per candidate and then
    read ``pvalue`` off every one of them, inside the Benjamini--Hochberg adjustment.  It
    now refuses before the first fit.  The nonzero control is a learner that raises when
    it is fitted: the refusal has to arrive without that learner being touched.
*   :func:`~cleverly.sensitivity.missingness_tilt` advertised ``available=True`` and then
    read ``std_error``.  It now reports the retained diagnostic under the names
    :func:`~cleverly.sensitivity.positivity.truncation_curve` already uses, and its
    point-estimate curve is unchanged.  The control is the same tilt on an ordinary TMLE
    fit of the same frame, whose column names must not move.

The round-trip case is here rather than beside the accessors because a saved selector fit
has to load with the status it was saved under, and refuse again.

The later classes follow the refusal into every other surface that publishes a spread of
the reported curve: the bootstrap limits, the repeat-spread report, the refutation frame,
the coverage study, the argument-aware capability rows, and the combined report.  Each
reads its names through :func:`~cleverly.inference.influence.spread_name`, so a test here
reads them the same way, and one literal table in ``tests/unit/test_inference.py`` pins
the names themselves.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LogisticRegression

from cleverly import rank_exposures
from cleverly._inference_status import STATUS_RECORDS
from cleverly._summary import vocabulary
from cleverly.assessment import AssessmentStatus
from cleverly.datasets import make_binary_outcome, make_instrument, make_missing_outcome
from cleverly.estimators import CTMLE, TMLE, _arm_leverage
from cleverly.exceptions import (
    CapabilityError,
)
from cleverly.inference.influence import spread_name
from cleverly.sensitivity import missingness_tilt, tipping_gamma
from cleverly.sensitivity.missingness import tipping_interval_refusal
from cleverly.validation import CoverageStudy, refute
from cleverly.validation.score import score_check
from tests.conftest import SELECTOR_CONFIGS, linear_ctmle, linear_in_sample

#: The selector-path record, read where every raise and report reads it.
WORKING_MECHANISM = STATUS_RECORDS["working_mechanism_plugin"]

#: The status every selector path stamps, and the three spread columns an ordinary fit's
#: tilt carries and a selector-path fit renames.  Read through ``spread_name`` rather than
#: spelt again, because the two tests below are one claim read from opposite sides.
DIAGNOSTIC = "working_mechanism_plugin"
INFERENTIAL_COLUMNS = frozenset({"std_err", "ci_lower", "ci_upper"})
DIAGNOSTIC_COLUMNS = frozenset(spread_name(name, DIAGNOSTIC) for name in INFERENTIAL_COLUMNS)

#: What the combined report writes when an operation it ran raised ``CapabilityError``.
DECLINED = "the operation declined this request"


class Unfittable(BaseEstimator):
    """A learner that fails when it is fitted, which is how "no fit ran" is measured.

    A refusal placed after the loop would fit this learner and raise ``AssertionError``
    here instead of ``CapabilityError`` at the entry point.  The test then fails on the
    exception type rather than on a count nobody maintains.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Unfittable:
        raise AssertionError("rank_exposures fitted a model before it refused")

    def predict(self, X: Any) -> Any:  # pragma: no cover - never reached
        raise AssertionError("rank_exposures predicted before it refused")


@pytest.fixture(scope="module")
def missing_frame() -> Any:
    return make_missing_outcome(n=400, seed=7)[0]


@pytest.fixture(scope="module")
def selector_fit(missing_frame: Any) -> Any:
    """A greedy C-TMLE that models response, which is what reaches the tilt."""
    return (
        linear_ctmle("greedy", selection_folds=3, estimands=("ate",))
        .fit(missing_frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


@pytest.fixture(scope="module")
def ordinary_fit(missing_frame: Any) -> Any:
    """The same frame under ordinary TMLE, which must keep the inferential columns.

    An arm of it sits under the in-sample arm support floor, so the fit switches the
    sparse-arm label off (X151-F5): the label would replace the ordinary status these
    controls read.
    """
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR", 0.0)
        patch.setattr(_arm_leverage, "ARM_SUPPORT_FLOOR_IN_SAMPLE", 0.0)
        return (
            TMLE(**linear_in_sample(estimands=("ate",)))
            .fit(missing_frame, outcome="Y", treatment="A", delta="Delta")
            .single()
        )


class TestRankExposuresRefusesBeforeItFits:
    """The multiplicity adjustment has no diagnostic form, so the entry point refuses."""

    @staticmethod
    def _call(estimator: Any) -> Any:
        frame, _ = make_instrument(n=300, seed=3)
        return rank_exposures(
            frame,
            outcome="Y",
            candidates=["A"],
            covariates=["W1", "W2"],
            estimator=estimator,
        )

    @pytest.mark.parametrize("strategy", sorted(SELECTOR_CONFIGS))
    def test_a_selector_path_is_refused_by_the_name_the_caller_wrote(self, strategy: str) -> None:
        with pytest.raises(CapabilityError) as raised:
            self._call(linear_ctmle(strategy, estimands=("ate",), **SELECTOR_CONFIGS[strategy]))
        message = str(raised.value)
        assert message.startswith("rank_exposures() is not defined here.")
        assert WORKING_MECHANISM.reason in message
        # The old message named an accessor no caller had written.
        assert ".pvalue" not in message

    def test_the_refusal_arrives_before_the_first_learner_is_fitted(self) -> None:
        estimator = linear_ctmle(
            "greedy",
            selection_folds=3,
            estimands=("ate",),
            outcome_learner=Unfittable(),
            treatment_learner=Unfittable(),
        )
        with pytest.raises(CapabilityError):
            self._call(estimator)

    def test_the_outcome_adaptive_path_is_refused_by_its_own_reason(self) -> None:
        """The shared ``oat`` design refuses at the entry point too, with its own reason.

        It was the control against a refusal broadened to every collaborative fit until
        RM20 gave it a status. The ordinary estimator below is that control now.
        """
        with pytest.raises(CapabilityError) as raised:
            self._call(linear_ctmle("oat", estimands=("ate",), oat_design="shared"))
        message = str(raised.value)
        assert message.startswith("rank_exposures() is not defined here.")
        assert STATUS_RECORDS["generated_design_plugin"].reason in message
        assert WORKING_MECHANISM.reason not in message

    def test_an_ordinary_estimator_is_untouched(self) -> None:
        """The control against a refusal broadened to every estimator."""
        result = self._call(TMLE(**linear_in_sample(estimands=("ate",))))
        frame = result.to_frame()
        assert {"std_err", "ci_lower", "ci_upper", "p_value"} <= set(frame.columns)
        assert np.isfinite(result[0].estimate.pvalue)
        assert np.isfinite(result[0].adjusted_pvalue)


class TestTheMissingnessTiltAgreesWithItsCapabilityRow:
    """The row says the tilt runs, so the tilt has to run and say what it reports."""

    @pytest.mark.parametrize("operation", ["missingness", "tipping_gamma"])
    def test_the_row_is_available_and_the_operation_answers(
        self, selector_fit: Any, operation: str
    ) -> None:
        capability = selector_fit.sensitivity.capability(operation)
        assert capability.available is True
        assert capability.reason is None
        # The defect was exactly this: an available row whose operation raised. A search
        # that detects no crossing returns ``None``, which is one of its two answers.
        getattr(selector_fit.sensitivity, operation)()

    def test_the_tilt_reports_the_diagnostic_columns(self, selector_fit: Any) -> None:
        curve = missingness_tilt(selector_fit, [-1.0, 0.0, 1.0])
        columns = set(curve.columns)
        assert columns >= DIAGNOSTIC_COLUMNS
        assert not (INFERENTIAL_COLUMNS & columns)

    def test_the_diagnostic_column_holds_the_retained_plug_in_error(
        self, selector_fit: Any
    ) -> None:
        curve = missingness_tilt(selector_fit, [0.0])
        assert float(curve["plugin_std_err"][0]) == selector_fit["ate"].plugin_std_error

    def test_the_curve_still_passes_through_the_reported_estimate(self, selector_fit: Any) -> None:
        """The point-estimate sweep is what the swap keeps, so it is checked here."""
        curve = missingness_tilt(selector_fit, [0.0])
        assert float(curve["psi"][0]) == pytest.approx(selector_fit["ate"].psi, abs=1e-12)

    def test_an_ordinary_fit_keeps_the_inferential_columns_at_mar(self, ordinary_fit: Any) -> None:
        """The control: the swap must not reach a fit with an interval.

        Off gamma = 0 the ordinary fit's ATE is re-targeted with its own influence curve
        (CDR-001), so every row keeps the inferential columns and none is a diagnostic.
        """
        curve = missingness_tilt(ordinary_fit, [-1.0, 0.0, 1.0])
        columns = set(curve.columns)
        assert columns >= INFERENTIAL_COLUMNS
        assert not columns & DIAGNOSTIC_COLUMNS
        assert float(curve["std_err"][1]) == ordinary_fit["ate"].std_error
        assert all(np.isfinite(float(value)) for value in curve["ci_lower"])


class TestTippingGammaSearchesThePointEstimateOnly:
    """One float carries no column name, so only the point-estimate search survives."""

    def test_the_point_search_finds_a_declared_crossing(self, selector_fit: Any) -> None:
        """A null placed between two swept estimates, so the crossing must exist."""
        curve = missingness_tilt(selector_fit, [0.0, 2.0])
        low, high = sorted(float(value) for value in curve["psi"])
        assert low < high, "the tilt moved the estimate by nothing, so no null separates it"
        null = 0.5 * (low + high)

        found = tipping_gamma(selector_fit, "ate", null_hypothesis=null, search=(0.0, 2.0))
        assert found is not None
        assert 0.0 < float(found) <= 2.0

    def test_the_interval_search_is_refused_by_name(self, selector_fit: Any) -> None:
        """A selector fit's tilt claims no interval off gamma = 0, so no limit can be followed."""
        with pytest.raises(CapabilityError) as raised:
            tipping_gamma(selector_fit, "ate", use_ci=True)
        message = str(raised.value)
        assert message.startswith("tipping_gamma(use_ci=True) follows a confidence limit")
        assert ".std_error" not in message

    def test_the_interval_search_answers_on_an_ordinary_fit(self, ordinary_fit: Any) -> None:
        """The control: the ordinary fit's targeted tilt has a limit to follow."""
        assert tipping_interval_refusal(ordinary_fit, "ate") is None
        found = tipping_gamma(ordinary_fit, "ate", use_ci=True)
        assert found is None or np.isfinite(found)


class TestARestoredSelectorFitStillRefuses:
    """``inference`` is a field with a class-level default, so its survival is pinned.

    A round trip that lost the field would read ``"influence_curve"``, publish a
    confidence interval for the selected working mechanism, and look exactly like a fit
    the package supports.
    """

    @pytest.fixture
    def restored(self, selector_fit: Any) -> Any:
        """A fresh round trip per test, because the tilt below writes the result's cache."""
        return pickle.loads(pickle.dumps(selector_fit))

    def test_the_restored_result_reports_the_diagnostic_status(self, restored: Any) -> None:
        assert restored["ate"].inference == "working_mechanism_plugin"

    def test_the_restored_result_still_refuses_its_interval(self, restored: Any) -> None:
        with pytest.raises(CapabilityError) as raised:
            _ = restored["ate"].ci
        assert WORKING_MECHANISM.reason in str(raised.value)

    def test_the_retained_diagnostic_survives_the_round_trip_bit_for_bit(
        self, restored: Any, selector_fit: Any
    ) -> None:
        assert restored["ate"].plugin_std_error == selector_fit["ate"].plugin_std_error

    def test_the_restored_tilt_reports_the_diagnostic_columns(self, restored: Any) -> None:
        """The two fixes meet here: a restored fit reaches the renamed columns too."""
        columns = set(missingness_tilt(restored, [0.0]).columns)
        assert columns >= DIAGNOSTIC_COLUMNS
        assert not (INFERENTIAL_COLUMNS & columns)


@pytest.fixture(scope="module")
def binary_frame() -> Any:
    return make_binary_outcome(n=400, seed=17)[0]


def _binary_selector(**extra: Any) -> CTMLE:
    return CTMLE(
        strategy="greedy",
        selection_folds=3,
        estimands=("ate",),
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        simultaneous=False,
        random_state=0,
        **extra,
    )


@pytest.fixture(scope="module")
def repeated_selector_fit(binary_frame: Any) -> Any:
    """A greedy fit over two cross-fitting draws, which is what reports a repeat spread."""
    return (
        _binary_selector(repeats=2, n_folds=2)
        .fit(binary_frame, outcome="Y", treatment="A")
        .single()
    )


class TestEverySpreadIsNamedByItsStatus:
    """Each frame and label that publishes the plug-in error names it as a diagnostic.

    The numbers are unchanged. Only the name moves, and it moves through ``spread_name``,
    so the control on each surface is an ordinary fit that keeps the inferential name.
    """

    def test_the_fit_declares_one_status(
        self, repeated_selector_fit: Any, ordinary_fit: Any
    ) -> None:
        assert repeated_selector_fit.inference_status == DIAGNOSTIC
        assert ordinary_fit.inference_status == "influence_curve"
        assert repeated_selector_fit["ate"].supplies_inference is False
        assert ordinary_fit["ate"].supplies_inference is True

    def test_the_bootstrap_limits_are_a_range(self, binary_frame: Any) -> None:
        refused = (
            _binary_selector(n_bootstrap=4, cross_fit=False)
            .fit(binary_frame, outcome="Y", treatment="A")
            .single()
        )
        row = refused["ate"].to_dict()
        low, high = refused["ate"].bootstrap.ci
        assert row[spread_name("bootstrap_ci_lower", DIAGNOSTIC)] == low
        assert row[spread_name("bootstrap_ci_upper", DIAGNOSTIC)] == high
        assert (
            row[spread_name("bootstrap_std_err", DIAGNOSTIC)] == refused["ate"].bootstrap.std_error
        )
        assert "bootstrap_std_err" not in row
        assert not {"bootstrap_ci_lower", "bootstrap_ci_upper"} & set(refused.to_frame().columns)
        assert "percentile range" in refused.summary()

    def test_the_repeat_spread_frame_names_the_diagnostic(self, repeated_selector_fit: Any) -> None:
        report = repeated_selector_fit.diagnostics.nuisance_models()
        columns = list(report.repeat_spread_frame().columns)
        assert columns[-2:] == [
            spread_name("reported_standard_error", DIAGNOSTIC),
            spread_name("ratio_to_standard_error", DIAGNOSTIC),
        ]
        assert "reported_standard_error" not in columns
        (table,) = [
            table for table in report.summary().tables if table.title == vocabulary.SPREAD_TABLE
        ]
        assert vocabulary.SPREAD_LABELS[spread_name("std_err", DIAGNOSTIC)] in table.columns
        assert vocabulary.SPREAD_LABELS["std_err"] not in table.columns

    def test_the_split_noise_share_names_the_diagnostic(self, repeated_selector_fit: Any) -> None:
        summary = repeated_selector_fit.summary()
        label = vocabulary.SPREAD_LABELS[spread_name("std_err", DIAGNOSTIC)]
        assert label in summary.table("estimates").columns
        assert f"its {label} includes the spread between splits" in (
            summary.note("repeated_splits").text
        )
        assert "std. error" not in summary.note("repeated_splits").text

    def test_the_nuisance_note_keeps_its_capitals(self, repeated_selector_fit: Any) -> None:
        """``str.capitalize`` printed "f18". The summary's note quotes the status's plain
        reason as written."""
        report = repeated_selector_fit.diagnostics.nuisance_models()
        assert report.inference_note == WORKING_MECHANISM.assessment_note
        text = report.summary().note("fit_status").text
        assert text == f"{vocabulary.NO_INTERVAL} {WORKING_MECHANISM.plain_reason}"

    def test_an_ordinary_report_has_no_note(self, ordinary_fit: Any) -> None:
        assert ordinary_fit.diagnostics.nuisance_models().inference_note is None

    def test_the_refutation_frame_names_the_diagnostic(self, repeated_selector_fit: Any) -> None:
        report = refute(
            repeated_selector_fit, tests=("random_common_cause",), n_replicates=2, random_state=0
        )
        test = report.tests[0]
        assert test.inference == DIAGNOSTIC
        columns = set(test.to_frame().columns)
        assert spread_name("std_error", DIAGNOSTIC) in columns
        assert "std_error" not in columns
        # The detail counts the shift in the same unit the frame names.
        assert f" {spread_name('standard errors', DIAGNOSTIC)} against" in test.detail

    def test_an_ordinary_refutation_detail_counts_standard_errors(self, ordinary_fit: Any) -> None:
        report = refute(
            ordinary_fit, tests=("random_common_cause",), n_replicates=2, random_state=0
        )
        detail = report.tests[0].detail
        assert " standard errors against" in detail
        assert spread_name("standard errors", DIAGNOSTIC) not in detail

    def test_a_failing_score_verdict_names_the_diagnostic(self, repeated_selector_fit: Any) -> None:
        """A zero tolerance fails every nonzero score, which is what reaches the verdict."""
        check = score_check(repeated_selector_fit, tolerance=0.0)
        assert not check.passed
        assert check.inference == DIAGNOSTIC
        unit = spread_name("standard errors", DIAGNOSTIC)
        assert f"The {unit} above" in check.one_line()
        reading = check.summary().reading
        assert "so the plug-in standard error may be wrong" in reading
        assert "so the standard error may be wrong" not in reading

    def test_an_ordinary_failing_score_verdict_is_unchanged(self, ordinary_fit: Any) -> None:
        check = score_check(ordinary_fit, tolerance=0.0)
        assert not check.passed
        assert check.inference == "influence_curve"
        assert "  The standard errors above are read off" in check.one_line()
        assert "so the standard error may be wrong" in check.summary().reading

    def test_the_coverage_study_labels_what_it_measured(self) -> None:
        study = CoverageStudy(
            dgp=lambda n, seed: make_binary_outcome(n=n, seed=seed),
            estimator=lambda: _binary_selector(cross_fit=False),
            n=300,
            n_replicates=3,
            seed=1,
            fit_kwargs={"outcome": "Y", "treatment": "A"},
        ).run()
        assert study.n_failed == 0
        assert study["ate"].inference == DIAGNOSTIC
        frame = study.to_frame()
        assert list(frame["inference"]) == [DIAGNOSTIC]
        assert spread_name("mean_std_error", DIAGNOSTIC) in frame.columns
        assert "mean_std_error" not in frame.columns
        verdict = study.verdict()
        assert "coverage and bias are consistent" not in verdict
        assert "certifies no confidence interval" in verdict


class TestTheArgumentAwareRowsAgreeWithTheCall:
    """A row that depends on the request is resolved for the request, before the call."""

    def test_the_interval_tipping_row_is_unavailable_with_the_raise_sentence(
        self, selector_fit: Any
    ) -> None:
        report = selector_fit.sensitivity.run_all(
            include_retargets=True, arguments={"tipping_gamma": {"use_ci": True}}
        )
        item = report["tipping_gamma"]
        assert item.status is AssessmentStatus.UNAVAILABLE
        refusal = tipping_interval_refusal(selector_fit, "ate")
        assert refusal is not None and refusal.condition in item.detail
        assert DECLINED not in item.detail

    def test_the_point_tipping_row_stays_available(self, selector_fit: Any) -> None:
        report = selector_fit.sensitivity.run_all(
            include_retargets=True, arguments={"tipping_gamma": {"use_ci": False}}
        )
        assert report["tipping_gamma"].status is not AssessmentStatus.UNAVAILABLE

    def test_an_ordinary_fit_reads_the_same_interval_tipping_row(self, ordinary_fit: Any) -> None:
        report = ordinary_fit.sensitivity.run_all(
            include_retargets=True, arguments={"tipping_gamma": {"use_ci": True}}
        )
        item = report["tipping_gamma"]
        # The targeted tilt carries an interval, so the row runs the interval search.
        assert item.status is not AssessmentStatus.UNAVAILABLE
        assert tipping_interval_refusal(ordinary_fit, "ate") is None

    def test_a_level_is_not_applicable_before_the_fit_is_refused(self, missing_frame: Any) -> None:
        """``ey1`` has no E-value on any fit, so the request says that, not the refusal."""
        fit = (
            linear_ctmle("greedy", selection_folds=3, estimands=("ate", "ey1", "ey0"))
            .fit(missing_frame, outcome="Y", treatment="A", delta="Delta")
            .single()
        )
        level = fit.sensitivity.run_all(arguments={"evalue": {"estimand": "ey1"}})["evalue"]
        assert level.status is AssessmentStatus.NOT_APPLICABLE
        contrast = fit.sensitivity.run_all(arguments={"evalue": {"estimand": "ate"}})["evalue"]
        assert contrast.status is AssessmentStatus.UNAVAILABLE
        assert WORKING_MECHANISM.reason in contrast.detail


class TestNoAvailableRowDeclinesOnASelectorPath:
    """The combined report never runs a row that then raises ``CapabilityError``.

    Such a row reads ``unavailable`` with "the operation declined this request", which
    is the state RM12 removes: the declared row said available and the call refused.
    A future reader that raises on a selector fit would be demoted to that row silently,
    so this contract runs every row, refits and retargets included, on all three paths.
    """

    @pytest.mark.parametrize("strategy", sorted(SELECTOR_CONFIGS))
    def test_every_row_that_ran_answered(self, missing_frame: Any, strategy: str) -> None:
        fit = (
            linear_ctmle(strategy, estimands=("ate", "ey1", "ey0"), **SELECTOR_CONFIGS[strategy])
            .fit(missing_frame, outcome="Y", treatment="A", delta="Delta")
            .single()
        )
        assert fit.inference_status == DIAGNOSTIC
        report = fit.assess(
            include_refits=True,
            include_retargets=True,
            arguments={"tipping_gamma": {"use_ci": True}},
            random_state=0,
        )
        items = (*report.diagnostics.items, *report.sensitivity.items)
        declined = [item.name for item in items if DECLINED in (item.detail or "")]
        assert declined == []
