"""The support label at the surfaces that read an estimate, each with a mutation control.

An experimental fit shows its label in an exposure ranking, the E-value row, the
``nuisance_models`` assessment item, the ``CoverageStudy`` summary, the bootstrap line, the
band header and the positivity sweep. Each test has a control that drops the label at its
source and fails the same assertion.
"""

from __future__ import annotations

import importlib
import pickle
import warnings
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cloudpickle
import numpy as np
import pytest

from cleverly import _support, rank_exposures
from cleverly import load as cleverly_load
from cleverly._summary._estimates import plain_support_reason
from cleverly._support import (
    CLUSTER_POPULATION,
    UNDECLARED_BOUNDS,
    Support,
    combine_support,
    stated_support,
)
from cleverly.assessment import _annotation_note
from cleverly.datasets import make_binary_outcome, make_clustered
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.estimators.serialize import dumps, loads
from cleverly.inference import influence as influence_module
from cleverly.inference import results as results_module
from cleverly.learners import ParametricMechanism, ParametricOutcome
from cleverly.plotting._curves import _band_note
from cleverly.plotting._diagnostics import _from_summary
from cleverly.sensitivity._derived import _derived_risk_ratio
from cleverly.sensitivity.evalue import evalue
from cleverly.sensitivity.positivity import truncation_curve
from cleverly.validation import CoverageStudy
from tests.conftest import linear_in_sample
from tests.unit._inference_status_support import assert_support_round_trips
from tests.unit.test_outcome_adaptive_per_arm import binary_frame
from tests.unit.test_outcome_tail import UNSEEN

SUPPORTED = Support(label="supported", reason="", evidence=(), row=None, limits=())

#: 82 clusters of 20 rows with the first three merged: an in-sample clustered binary fit on the
#: normal reference with 80 clusters (enough effective clusters for ``rank_exposures``'s max-T
#: adjustment), whose largest holds 60 rows, 2.93 times the mean. No registered row covers it:
#: T12 measured clusters up to 2.61 times the mean (X182-F13).
CLUSTER_SIZE = 20
N_CLUSTERED = 82 * CLUSTER_SIZE


def clustered_frame(n: int = N_CLUSTERED, seed: int = 5) -> Any:
    """``make_clustered`` with clusters of 20 rows, the first three merged into one."""
    frame = make_clustered(n=n, cluster_size=CLUSTER_SIZE, seed=seed, family="binomial")[0]
    frame["cluster"] = np.maximum(frame["cluster"].to_numpy() - 2, 0)
    return frame


def clustered_fit(
    estimands: tuple[str, ...] = ("ey1", "ey0", "ate"), *, n: int = N_CLUSTERED
) -> Any:
    """A clustered binary fit with the first three clusters merged."""
    frame = clustered_frame(n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(**linear_in_sample(estimands=estimands))
            .fit(frame, outcome="Y", treatment="A", id="cluster")
            .single()
        )


@pytest.fixture(scope="module")
def clustered() -> Any:
    return clustered_fit()


tmle_module = importlib.import_module("cleverly.estimators.tmle")


@pytest.fixture
def always_supported(monkeypatch: pytest.MonkeyPatch, without_sparse_arm_label: None) -> None:
    """The mutation: every estimate and provisional bootstrap decision reads as supported.

    The sparse-arm label (X151-F5) would keep these small clustered fits experimental through
    their inference status, so the mutation also sets the arm support floors to zero.
    """
    for module in (influence_module, results_module):
        monkeypatch.setattr(module, "support_for", lambda *args, **kwargs: SUPPORTED)


def nuisance_item(result: Any) -> Any:
    report = result.assess()
    items = [*report.validation.items, *report.diagnostics.items, *report.sensitivity.items]
    return next(item for item in items if item.name == "nuisance_models")


class TestEValue:
    def check(self, result: Any) -> None:
        row = evalue(result, "ate")
        assert row.support.label == "experimental"
        assert row.cautions
        assert [c["code"] for c in row.to_dict()["caution_counts"]] == [
            c.code for c in row.cautions
        ]
        for detail in ("short", "full"):
            body = row.summary(detail=detail).note("interval_assumptions").text
            assert body.count(CLUSTER_POPULATION) == 1
            for c in row.cautions:
                assert "".join(c.advice().split()) in "".join(body.split())

    def test_an_experimental_fit_marks_its_e_value(self, clustered: Any) -> None:
        self.check(clustered_fit(n=400))

    def test_the_derived_ratio_of_a_clustered_fit_is_experimental(self, clustered: Any) -> None:
        derived = _derived_risk_ratio(clustered, "ate")
        assert derived.support.label == "experimental"
        assert evalue(clustered, "ate").source_estimand == "ate"

    def test_a_support_that_reads_supported_fails(self, always_supported: None) -> None:
        with pytest.raises(AssertionError):
            self.check(clustered_fit(n=400))


class TestRankExposures:
    @staticmethod
    def ranking() -> Any:
        frame = clustered_frame()
        frame["B"] = (frame["W1"] > 0).astype(int) if "W1" in frame else frame["A"]
        covariates = [c for c in frame.columns if c.startswith("W")][:2]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return rank_exposures(
                frame,
                outcome="Y",
                candidates=["A", "B"],
                covariates=covariates,
                estimator=TMLE(**linear_in_sample(estimands=("ate",))),
                id="cluster",
            )

    def test_the_frame_carries_a_support_column(self) -> None:
        import json

        ranking = self.ranking()
        frame = ranking.to_frame()
        assert [json.loads(c) for c in frame["caution_counts"]] == [
            e.estimate.to_dict()["caution_counts"] for e in ranking.entries
        ]

    def test_the_adjustment_has_its_own_readings(self) -> None:
        import json

        result = self.ranking()
        for row in result.to_frame()["adjusted_caution_counts"]:
            assert [c["code"] for c in json.loads(row)] == [
                c.code for c in result.adjusted_cautions
            ]


class TestAssessmentItem:
    def test_the_nuisance_item_names_the_experimental_reason(self, clustered: Any) -> None:
        item = nuisance_item(clustered)
        for c in clustered["ate"].cautions:
            assert "".join(c.advice().split()) in "".join(item.detail.split())
        assert item.detail.count(CLUSTER_POPULATION) == 1

    def test_an_outcome_condition_stays_the_reason_when_it_is_the_only_one(self) -> None:
        reading = SimpleNamespace(cautions=(), assumptions=(UNDECLARED_BOUNDS,))
        fit = SimpleNamespace(estimates={"ate": reading})
        assert _annotation_note(fit).count(UNSEEN) == 1
        assert stated_support(
            Support("experimental", f"{UNDECLARED_BOUNDS} {CLUSTER_POPULATION}")
        ) == (
            (CLUSTER_POPULATION,),
            UNDECLARED_BOUNDS,
        )
        assert _band_note(reading, "band", []) == ["Assumptions: " + UNSEEN]

    def test_the_replicate_plot_gives_that_reason_too(self) -> None:
        frame, _ = make_binary_outcome(n=300, seed=2)
        frame["Y"] = frame["Y"] + np.random.default_rng(0).normal(size=len(frame))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = (
                TMLE(**linear_in_sample(estimands=("ate",), n_bootstrap=20))
                .fit(frame, outcome="Y", treatment="A")
                .single()
            )
        found = _from_summary("ate", result["ate"]).notes
        assert sum(UNSEEN in text for text in found) == 1
        assert not any(text.endswith("experimental.") for text in found)

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_a_supported_fit_adds_no_clause(self) -> None:
        frame = make_binary_outcome(n=300, seed=2)[0]
        result = (
            TMLE(**linear_in_sample(estimands=("ey1", "ey0")))
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )
        item = nuisance_item(result)
        assert "experimental" not in item.detail

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_a_label_dropped_at_the_estimate_fails(self) -> None:
        # A fit of its own: under the sparse-arm label (X151-F5) the inference status would
        # still name the experimental reason after the support is stripped.
        fit = clustered_fit()
        stripped = replace(
            fit,
            estimates={
                name: replace(estimate, support=SUPPORTED)
                for name, estimate in fit.estimates.items()
            },
        )
        item = nuisance_item(stripped)
        assert "experimental:" not in item.detail


class TestCoverageStudy:
    @staticmethod
    def study() -> Any:
        def dgp(n: int, seed: int) -> Any:
            frame = clustered_frame(n, seed)
            return frame, {"ate": 0.0}

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return CoverageStudy(
                dgp=dgp,
                estimator=lambda: TMLE(**linear_in_sample(estimands=("ate",))),
                n=400,
                n_replicates=2,
                fit_kwargs={"outcome": "Y", "treatment": "A", "id": "cluster"},
                seed=1,
            ).run()

    def check(self, study: Any) -> None:
        import json

        row = study["ate"]
        assert row.cautions
        assert (
            json.loads(study.to_frame()["caution_counts"].iloc[0])
            == row.to_dict()["caution_counts"]
        )
        for c in row.cautions:
            assert "".join(c.advice().split()) in "".join(
                study.summary().note("interval_assumptions").text.split()
            )

    def test_the_summary_and_frame_show_the_label(self) -> None:
        self.check(self.study())

    def test_missing_replication_cautions_fail(self) -> None:
        study = self.study()
        stripped = replace(study, summaries={"ate": replace(study["ate"], cautions=())})
        with pytest.raises(AssertionError):
            self.check(stripped)


class TestBootstrapAndBand:
    @staticmethod
    def weighted() -> Any:
        frame = make_binary_outcome(n=500, seed=3)[0]
        frame["w"] = np.random.default_rng(3).uniform(0.5, 2.0, len(frame))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (
                DRTMLE(
                    **linear_in_sample(
                        estimands=("ate", "ey0", "ey1"), simultaneous=True, n_bootstrap=3
                    )
                )
                .fit(frame, outcome="Y", treatment="A", weights="w", weights_estimated=True)
                .single()
            )

    def check(self, result: Any) -> None:
        assert result.simultaneous is not None
        assert result.simultaneous.support.label == "experimental"
        summary = result.summary()
        bands = summary.note("simultaneous_bands").text
        assert "The cautions above apply to the band too." in bands
        assert "estimated weights as known" in summary.note("interval_assumptions").text
        assert "estimated weights as known" not in bands
        opening = (
            "No validation study covers this kind of fit. The nearest validated kind of fit "
            "differs in observation weights. The interval conditions on the weights, and no "
            "result gives the contribution of the weight estimate to the curve."
        )
        reason = plain_support_reason(result.simultaneous.support.reason)
        assert reason.startswith(f"{opening} {opening} ")
        # Only the first copy goes. Both distinct leverage details and the opening
        # that introduces the second member must survive verbatim.
        expected = reason.removeprefix(f"{opening} ")
        first, separator, second = expected.removeprefix(f"{opening} ").partition(f" {opening} ")
        assert separator and first and second and first != second
        assert (
            "The cautions above apply to the bootstrap too."
            in summary.note("bootstrap_cautions").text
        )

    def test_a_band_at_a_shown_status_is_experimental_and_marked(self) -> None:
        self.check(self.weighted())

    def test_a_support_that_reads_supported_fails(self) -> None:
        result = self.weighted()
        self.check(result)
        # A provisional grant without a row or with three draws is demoted at attachment.
        # Mutate only the attached records so the band and every analytic label stay fixed.
        estimates = {
            name: replace(estimate, bootstrap=replace(estimate.bootstrap, cautions=()))
            for name, estimate in result.estimates.items()
        }
        mutated = replace(result, estimates=estimates)
        assert not any(e.bootstrap.cautions for e in mutated.estimates.values())
        # The bootstrap note then has nothing left to say, so it is absent.
        with pytest.raises(KeyError, match="bootstrap_cautions"):
            self.check(mutated)

    def test_a_band_without_its_support_fails(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(tmle_module, "band_support", lambda *a, **k: SUPPORTED)
        with pytest.raises(AssertionError):
            self.check(self.weighted())

    @pytest.mark.usefixtures("without_sparse_arm_label")
    def test_a_band_inherits_its_estimates_support(self) -> None:
        result = self.weighted()
        assert result.simultaneous.support == combine_support(
            [result.simultaneous.support, *(e.support for e in result.estimates.values())]
        )


class TestPositivitySweep:
    def check(self, result: Any) -> None:
        curve = truncation_curve(result)
        import json

        assert all(json.loads(c) for c in curve["caution_counts"])
        assert all(CLUSTER_POPULATION in s for s in curve["assumptions"])

    def test_the_sweep_keeps_the_condition_text(self, clustered: Any) -> None:
        self.check(clustered_fit(n=400))

    def test_a_retarget_that_reads_supported_fails(
        self, clustered: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from cleverly import _cautions

        original = _cautions.export

        def stripped(*args: Any, **kwargs: Any) -> Any:
            return {**original(*args, **kwargs), "caution_counts": []}

        monkeypatch.setattr(_cautions, "export", stripped)
        with pytest.raises(AssertionError):
            self.check(clustered_fit(n=400))


@pytest.mark.usefixtures("without_sparse_arm_label")
class TestCTMLEOutcomeAdaptive:
    @staticmethod
    def fit() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return (
                CTMLE(
                    strategy="oat",
                    outcome_learner=ParametricOutcome(),
                    treatment_learner=ParametricMechanism(),
                    cross_fit=False,
                    simultaneous=False,
                    random_state=0,
                    estimands=("ate",),
                )
                .fit(binary_frame(600, 21), outcome="Y", treatment="A")
                .single()
            )

    def check(self, result: Any) -> None:
        support = result["ate"].support
        assert (support.label, support.row) == ("supported", "C11.binary")
        import json

        assert (
            json.loads(result.to_frame()["caution_counts"].iloc[0])
            == result["ate"].to_dict()["caution_counts"]
        )

    def test_the_point_fit_reads_its_row(self) -> None:
        self.check(self.fit())

    def test_with_no_row_the_label_is_lost(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_support, "registered_rows", lambda: ())
        with pytest.raises(AssertionError):
            self.check(self.fit())


class TestPersistence:
    """``support``, ``config.support_key`` and the bootstrap and band fields survive a save."""

    @pytest.fixture(scope="class")
    def point(self) -> Any:
        return TestBootstrapAndBand.weighted()

    @pytest.fixture(scope="class")
    def longitudinal(self) -> Any:
        from tests.unit.test_longitudinal_cluster_status import fit_competing

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return fit_competing(40)

    @staticmethod
    def routes(result: Any, tmp_path: Path) -> dict[str, Any]:
        path = result.save(tmp_path / "fit.cleverly")
        return {
            "save/load": cleverly_load(path),
            "dumps/loads": loads(dumps(result)),
            "pickle": pickle.loads(pickle.dumps(result)),
            "cloudpickle": pickle.loads(cloudpickle.dumps(result)),
        }

    def test_an_experimental_point_fit_with_a_bootstrap_and_a_band(
        self, point: Any, tmp_path: Path
    ) -> None:
        assert point.config.support_key is not None
        assert point.simultaneous.support.label == "experimental"
        assert point["ate"].bootstrap.support.label == "experimental"
        for restored in self.routes(point, tmp_path).values():
            assert_support_round_trips(point, restored)
            assert restored.simultaneous.support.label == "experimental"
            assert restored["ate"].bootstrap.support.label == "experimental"

    def test_an_experimental_longitudinal_fit(self, longitudinal: Any, tmp_path: Path) -> None:
        assert longitudinal.config.support_key is not None
        for restored in self.routes(longitudinal, tmp_path).values():
            assert_support_round_trips(longitudinal, restored)
            for estimate in restored.estimates.values():
                assert estimate.support.label == "experimental"

    def test_a_loaded_estimate_that_lost_its_support_fails(
        self, point: Any, tmp_path: Path
    ) -> None:
        """The mutation: the loaded estimate carries the default support instead."""
        restored = loads(dumps(point))
        restored = replace(
            restored,
            estimates={
                name: replace(estimate, support=SUPPORTED)
                for name, estimate in restored.estimates.items()
            },
        )
        with pytest.raises(AssertionError):
            assert_support_round_trips(point, restored)

    def test_a_loaded_config_that_lost_its_key_fails(self, point: Any) -> None:
        restored = loads(dumps(point))
        restored = replace(restored, config=replace(restored.config, support_key=None))
        with pytest.raises(AssertionError):
            assert_support_round_trips(point, restored)
