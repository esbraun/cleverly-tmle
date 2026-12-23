"""Generated-outcome refutations and their deliberate negative controls."""

from __future__ import annotations

import re
from dataclasses import FrozenInstanceError, dataclass, replace
from types import SimpleNamespace
from typing import Any

import narwhals as nw
import numpy as np
import pandas as pd
import polars as pl
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATC, ATE, ATT, CausalStudy, PointTreatment, SuperLearner
from cleverly.data import CausalData
from cleverly.datasets import make_binary_outcome, make_linear_ate
from cleverly.exceptions import CapabilityError, DataError
from cleverly.study import ParameterKey
from cleverly.validation import (
    DEFAULT_OUTCOME_REPLICATES,
    EquivalenceBands,
    GaussianAdjustmentOutcome,
    GaussianIndependentOutcome,
    GaussianNoise,
    ReplicationFailure,
    refute,
)
from tests.unit._functional_tampering import FUNCTIONAL_TAMPERINGS
from tests.unit._refutation_support import RefitResult, StubResult, stub_estimate


@dataclass
class _MeanDifferenceEstimator:
    """Small deterministic refit seam that isolates generated-outcome behavior."""

    random_state: int | None = 0
    fail_calls: tuple[int, ...] = ()
    family: str = "auto"
    outcome_learner: Any = None

    def __post_init__(self) -> None:
        self.calls: list[tuple[int, CausalData]] = []

    def refit(
        self,
        data: CausalData,
        *,
        intermediate_value: float | None,
        random_state: int,
    ) -> Any:
        del intermediate_value
        call = len(self.calls)
        self.calls.append((random_state, data))
        if call in self.fail_calls:
            raise RuntimeError(f"failed draw {call}")
        treated = data.outcome[data.treatment == 1.0]
        control = data.outcome[data.treatment == 0.0]
        effect = float(np.mean(treated) - np.mean(control))
        standard_error = float(
            np.sqrt(np.var(treated, ddof=1) / treated.size + np.var(control, ddof=1) / control.size)
        )
        estimate = stub_estimate(effect, standard_error)
        return RefitResult(data, estimate)


def _eligible_result(*, estimator: Any = None, backend: str | None = None) -> Any:
    rng = np.random.default_rng(4)
    covariate_pairs = rng.normal(size=(120, 2))
    covariates = np.repeat(covariate_pairs, 2, axis=0)
    treatment = np.tile([0.0, 1.0], covariate_pairs.shape[0])
    if backend is None:
        data = CausalData.from_arrays(
            rng.normal(size=treatment.size),
            treatment,
            covariates,
            covariate_names=("W1", "W2"),
        )
    else:
        payload = {
            "Y": rng.normal(size=treatment.size),
            "A": treatment,
            "W1": covariates[:, 0],
            "W2": covariates[:, 1],
        }
        frame = pl.DataFrame(payload) if backend == "polars" else pd.DataFrame(payload)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=("W1", "W2"))
    return _result_for(data, estimator or _MeanDifferenceEstimator())


def _result_for(data: CausalData, estimator: Any) -> Any:
    """Wrap prepared rows in the structured provenance a generated outcome requires."""
    effect = CausalStudy(
        data,
        design=PointTreatment(
            outcome=data.outcome_name,
            treatment=data.treatment_name,
            adjustment=data.covariate_names,
        ),
    ).identify(ATE())
    identified = SimpleNamespace(
        estimand=effect.estimand,
        functional=effect.functional,
        identification=effect.identification,
        provider=effect.provider,
        _study=effect._study,
    )
    return StubResult(
        estimator=estimator,
        estimates={"ate": stub_estimate(2.0, 0.1)},
        data=data,
        identified_effect=identified,
        parameter_keys={"ate": ParameterKey("ate", "ate", value=1, reference=0)},
        intermediate_value=None,
    )


def _confounded_result(n_covariates: int, *, estimator: Any = None, seed: int = 11) -> Any:
    """Rows whose treatment depends on the same standardized covariate sum the process uses.

    A pipeline that ignores the covariates is biased here, and the bias does not depend on
    how many covariates carry the signal.
    """
    rng = np.random.default_rng(seed)
    covariates = rng.normal(size=(400, n_covariates))
    signal = covariates.sum(axis=1) / np.sqrt(n_covariates)
    treatment = (
        rng.uniform(size=covariates.shape[0]) < 1.0 / (1.0 + np.exp(-1.5 * signal))
    ).astype(float)
    data = CausalData.from_arrays(
        rng.normal(size=treatment.size),
        treatment,
        covariates,
        covariate_names=tuple(f"W{index + 1}" for index in range(n_covariates)),
    )
    return _result_for(data, estimator or _MeanDifferenceEstimator())


class TestOutcomeReplacement:
    def test_validates_length_finiteness_and_family_support(self) -> None:
        data = _eligible_result().data
        with pytest.raises(DataError, match="length"):
            data.with_outcome(np.zeros(data.n - 1))
        with pytest.raises(DataError, match="every outcome of the fit is observed"):
            data.with_outcome(np.full(data.n, np.nan))
        with pytest.raises(DataError, match="infinite value"):
            data.with_outcome(np.full(data.n, np.inf))
        with pytest.raises(DataError, match="requires 0/1"):
            data.with_outcome(np.arange(data.n), family="binomial")
        with pytest.raises(DataError, match="family"):
            data.with_outcome(np.zeros(data.n), family="poisson")

    def test_a_refusal_names_the_argument_the_caller_passed(self) -> None:
        data = _eligible_result().data
        with pytest.raises(DataError, match="negative_control_outcome has length"):
            data.with_outcome(np.zeros(data.n - 1), name="negative_control_outcome")

    def test_the_negative_control_branch_names_its_own_argument(self) -> None:
        result = _eligible_result()
        with pytest.raises(DataError, match="negative_control_outcome has length"):
            refute(
                result,
                tests=("negative_control_outcome",),
                negative_control_outcome=np.zeros(result.data.n - 1),
            )

    def test_preserves_roles_and_resolves_the_replacement_family(self) -> None:
        data = _eligible_result().data
        replaced = data.with_outcome(np.linspace(-1.0, 1.0, data.n))
        assert replaced.family == "gaussian"
        assert replaced.treatment is data.treatment
        assert replaced.covariates is data.covariates


class TestGeneratedProcesses:
    def test_declarations_are_immutable_and_replay_their_noise(self) -> None:
        process = GaussianAdjustmentOutcome(noise=GaussianNoise(0.0, 0.5))
        data = _eligible_result().data
        assert process.draw(data, seed=8) == pytest.approx(process.draw(data, seed=8))
        assert not np.array_equal(process.draw(data, seed=8), process.draw(data, seed=9))
        with pytest.raises(FrozenInstanceError):
            process.effect = 4.0  # type: ignore[misc]

    def test_dummy_and_nonzero_processes_pass(self) -> None:
        report = refute(
            _linear_ate_fit(ATE()),
            tests=("dummy_outcome", "simulated_outcome"),
            random_state=1,
        )
        assert report.passed
        assert report["dummy_outcome"].declared_effect == 0.0
        assert report["simulated_outcome"].declared_effect == 1.0
        assert report["simulated_outcome"].standard_errors
        assert report["simulated_outcome"].family == "gaussian"

    @pytest.mark.parametrize(
        "mutation",
        ["treatment-removed", "sign-reversed", "arms-reversed"],
        ids=("treatment-removed", "sign-reversed", "arms-reversed"),
    )
    def test_nonzero_mutations_fail(self, mutation: str, monkeypatch: pytest.MonkeyPatch) -> None:
        def mutated_term(process: Any, codes: Any, **_: Any) -> np.ndarray:
            treatment = np.asarray(codes, dtype=float)
            if mutation == "treatment-removed":
                return np.zeros_like(treatment)
            if mutation == "sign-reversed":
                return np.asarray(-process.effect * treatment)
            return np.asarray(process.effect * (1.0 - treatment))

        # Deliberately mutate the arm term the held draw reads. The truth reads its own copy
        # in ``_point_generated``, so the draw and the truth disagree, as a wrong draw would.
        import sys

        monkeypatch.setattr(sys.modules["cleverly.validation.refute"], "arm_term", mutated_term)
        report = refute(
            _eligible_result(),
            tests=("simulated_outcome",),
            simulated_outcome=GaussianAdjustmentOutcome(),
            n_replicates=400,
            random_state=12,
        )
        assert report.passed is False
        assert not report["simulated_outcome"].readings[0].inside

    def test_recorded_child_seed_replays_outcome_and_refit(self) -> None:
        result = _eligible_result()
        process = GaussianAdjustmentOutcome()
        report = refute(
            result,
            tests=("simulated_outcome",),
            simulated_outcome=process,
            n_replicates=10,
            random_state=31,
        )
        record = report["simulated_outcome"].records[2]
        replacement = result.data.with_outcome(
            process.draw(result.data, seed=record.seed), family=process.family
        )
        replay = _MeanDifferenceEstimator().refit(
            replacement, intermediate_value=None, random_state=record.seed
        )["ate"]
        assert replay.psi == record.estimate
        assert replay.std_error == record.std_error

    def test_refit_failures_are_retained_and_fail_the_rule(self) -> None:
        result = _eligible_result(estimator=_MeanDifferenceEstimator(fail_calls=(1, 3)))
        report = refute(
            result,
            tests=("dummy_outcome",),
            n_replicates=10,
            random_state=5,
        )
        test = report["dummy_outcome"]
        assert test.passed is None
        assert "failed" in test.detail
        assert [failure.replicate for failure in test.failures] == [1, 3]
        assert all(isinstance(item, ReplicationFailure) for item in test.failures)
        assert len(nw.from_native(report.draws_frame("dummy_outcome"), eager_only=True)) == 10

    def test_nonfinite_refit_is_retained_and_later_draws_continue(self) -> None:
        class NonfiniteEstimator(_MeanDifferenceEstimator):
            def refit(self, *args: Any, **kwargs: Any) -> Any:
                refitted = super().refit(*args, **kwargs)
                if len(self.calls) == 2:
                    refitted.estimate.psi = np.nan
                return refitted

        estimator = NonfiniteEstimator()
        test = refute(
            _eligible_result(estimator=estimator),
            tests=("dummy_outcome",),
            n_replicates=10,
            random_state=5,
        )["dummy_outcome"]
        assert len(estimator.calls) == 10
        assert [record.replicate for record in test.records] == [0, *range(2, 10)]
        assert [failure.replicate for failure in test.failures] == [1]
        assert test.failures[0].error_type == "ValueError"
        assert test.passed is None

    def test_all_failure_behavior_keeps_every_seed(self) -> None:
        result = _eligible_result(estimator=_MeanDifferenceEstimator(fail_calls=tuple(range(10))))
        report = refute(
            result,
            tests=("dummy_outcome",),
            n_replicates=10,
            random_state=9,
        )
        test = report["dummy_outcome"]
        assert test.passed is None
        assert not test.records
        assert len(test.failures) == 10
        assert len(test.child_seeds) == 10
        assert np.isnan(test.mean)
        # No draw succeeded, so there is no reading to print.
        assert test.readings == ()
        assert test.empirical_pvalue is None
        frame = nw.from_native(report.to_frame(), eager_only=True)
        assert frame["empirical_pvalue"].is_null().all()

    @pytest.mark.parametrize("backend", ["pandas", "polars"])
    def test_report_tables_use_the_input_backend(self, backend: str) -> None:
        result = _eligible_result(backend=backend)
        report = refute(
            result,
            tests=("dummy_outcome",),
            n_replicates=10,
        )
        assert type(report.to_frame()).__module__.startswith(backend)
        assert type(report.draws_frame("dummy_outcome")).__module__.startswith(backend)


class TestGeneratedOutcomeRefusals:
    def test_missing_identification_is_refused_before_a_refit(self) -> None:
        result = _eligible_result()
        result.identified_effect = None
        with pytest.raises(CapabilityError, match="this result records none"):
            refute(result, tests=("placebo", "dummy_outcome"), n_replicates=1)
        assert result.estimator.calls == []

    def test_process_subclasses_are_not_registered(self) -> None:
        class UnregisteredProcess(GaussianAdjustmentOutcome):
            pass

        result = _eligible_result()
        with pytest.raises(CapabilityError, match="registered declarations"):
            refute(
                result,
                tests=("simulated_outcome",),
                simulated_outcome=UnregisteredProcess(),
                n_replicates=1,
            )
        assert result.estimator.calls == []

    def test_band_subclasses_are_refused_before_mixed_operation_refits(self) -> None:
        class UnregisteredBands(EquivalenceBands):
            pass

        result = _eligible_result()
        with pytest.raises(CapabilityError, match="a subclass of EquivalenceBands is refused"):
            refute(
                result,
                tests=("placebo", "dummy_outcome"),
                outcome_bands=UnregisteredBands(),
                n_replicates=1,
            )
        assert result.estimator.calls == []

    def test_arbitrary_provider_name_is_not_backdoor_provenance(self) -> None:
        result = _eligible_result()
        result.identified_effect.provider = SimpleNamespace(name="explicit-adjustment")
        with pytest.raises(CapabilityError, match="registered backdoor provider provenance"):
            refute(result, tests=("dummy_outcome",), n_replicates=1)
        assert result.estimator.calls == []

    def test_inconsistent_target_artifacts_are_refused(self) -> None:
        result = _eligible_result()
        result.identified_effect.functional = replace(
            result.identified_effect.functional, target="att"
        )
        with pytest.raises(CapabilityError, match="inconsistent registered target provenance"):
            refute(result, tests=("dummy_outcome",), n_replicates=1)
        assert result.estimator.calls == []

    @pytest.mark.parametrize(("field", "value"), FUNCTIONAL_TAMPERINGS)
    def test_functional_metadata_tampering_is_refused_before_draw_or_refit(
        self,
        monkeypatch: pytest.MonkeyPatch,
        field: str,
        value: Any,
    ) -> None:
        result = _eligible_result()
        result.identified_effect.functional = replace(
            result.identified_effect.functional, **{field: value}
        )

        def forbidden_draw(*args: Any, **kwargs: Any) -> Any:
            pytest.fail("generated-outcome provenance must be checked before drawing")

        monkeypatch.setattr(GaussianIndependentOutcome, "draw", forbidden_draw)
        with pytest.raises(CapabilityError, match="registered identification artifact"):
            refute(result, tests=("dummy_outcome",), n_replicates=1)
        assert result.estimator.calls == []

    def test_incompatible_configured_family_is_refused(self) -> None:
        result = _eligible_result()
        result.estimator.family = "binomial"
        with pytest.raises(CapabilityError, match="configured with family='binomial'"):
            refute(result, tests=("dummy_outcome",), n_replicates=1)
        assert result.estimator.calls == []

    def test_a_declared_q_bounds_is_refused_before_a_refit(self) -> None:
        """A saved ``q_bounds`` states a scale the registered Gaussian process ignores.

        ``q_bounds`` is only ever non-``None`` on a fit this package itself refuses to
        cross-fit unbounded, so the estimator stand-in here carries one that a real fit
        could not: the point is to check the refusal, not to reach it through a fit that
        is refused earlier for an unrelated reason.
        """
        result = _eligible_result()
        result.estimator.q_bounds = (0.0, 1.0)
        with pytest.raises(CapabilityError, match=r"declares q_bounds=\(0\.0, 1\.0\)"):
            refute(result, tests=("dummy_outcome",), n_replicates=1)
        assert result.estimator.calls == []

    @pytest.mark.parametrize(
        "outcome_learner",
        [
            LogisticRegression(),
            SuperLearner(
                [
                    LogisticRegression(max_iter=200),
                    RandomForestClassifier(n_estimators=5, random_state=0),
                ]
            ),
            SuperLearner(
                [
                    ("logistic", LogisticRegression(max_iter=200)),
                    ("forest", RandomForestClassifier(n_estimators=5, random_state=0)),
                ]
            ),
            SuperLearner([LinearRegression()], task="classification"),
        ],
        ids=(
            "direct-classifier",
            "unnamed-all-classifier-library",
            "named-all-classifier-library",
            "explicit-classification-task",
        ),
    )
    def test_classification_only_saved_learner_is_refused_pre_refit(
        self, outcome_learner: Any
    ) -> None:
        result = _eligible_result()
        result.estimator.outcome_learner = outcome_learner
        with pytest.raises(CapabilityError, match="regression-capable saved outcome learner"):
            refute(result, tests=("dummy_outcome",), n_replicates=1)
        assert result.estimator.calls == []

    def test_mixed_ensemble_with_regression_candidate_is_eligible(self) -> None:
        estimator = _MeanDifferenceEstimator(
            outcome_learner=SuperLearner(
                [
                    LogisticRegression(max_iter=200),
                    RandomForestClassifier(n_estimators=5, random_state=0),
                    LinearRegression(),
                ]
            )
        )
        report = refute(
            _eligible_result(estimator=estimator),
            tests=("dummy_outcome",),
            n_replicates=10,
        )
        assert len(report["dummy_outcome"].records) == 10
        assert len(estimator.calls) == 10

    def test_real_binomial_fit_is_refused_before_refit(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        frame, _ = make_binary_outcome(n=100, seed=23)
        result = (
            CausalStudy(
                frame,
                design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
            )
            .identify(ATE())
            .estimate(
                outcome_learner=LogisticRegression(max_iter=1000),
                treatment_learner=LogisticRegression(max_iter=1000),
                n_folds=2,
                simultaneous=False,
                random_state=0,
            )
        )

        def unexpected_refit(*args: Any, **kwargs: Any) -> Any:
            pytest.fail("family preflight must run before estimator.refit")

        monkeypatch.setattr(result.estimator, "refit", unexpected_refit)
        with pytest.raises(CapabilityError, match="original outcome family='binomial'"):
            refute(result, tests=("dummy_outcome",), n_replicates=1)


class TestGeneratedOutcomeFailureBoundary:
    def test_generation_errors_propagate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken_sample(process: GaussianAdjustmentOutcome, *args: Any, **kwargs: Any) -> Any:
            del process, args, kwargs
            raise DataError("broken generation")

        monkeypatch.setattr(GaussianAdjustmentOutcome, "sample", broken_sample)
        with pytest.raises(DataError, match="broken generation"):
            refute(
                _eligible_result(),
                tests=("simulated_outcome",),
                n_replicates=10,
            )

    def test_replacement_errors_propagate(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def broken_replacement(*args: Any, **kwargs: Any) -> Any:
            raise DataError("broken replacement")

        monkeypatch.setattr(CausalData, "with_outcome", broken_replacement)
        with pytest.raises(DataError, match="broken replacement"):
            refute(
                _eligible_result(),
                tests=("dummy_outcome",),
                n_replicates=10,
            )

    def test_authoritative_refit_family_must_match_process(self) -> None:
        class WrongFamilyEstimator(_MeanDifferenceEstimator):
            def refit(self, *args: Any, **kwargs: Any) -> Any:
                refitted = super().refit(*args, **kwargs)
                refitted.data = SimpleNamespace(family="binomial")
                return refitted

        with pytest.raises(RuntimeError, match="authoritative family='binomial'"):
            refute(
                _eligible_result(estimator=WrongFamilyEstimator()),
                tests=("dummy_outcome",),
                n_replicates=10,
            )

    def test_malformed_refit_result_propagates(self) -> None:
        class MalformedResultEstimator(_MeanDifferenceEstimator):
            def refit(self, *args: Any, **kwargs: Any) -> Any:
                del args, kwargs
                return object()

        with pytest.raises(AttributeError):
            refute(
                _eligible_result(estimator=MalformedResultEstimator()),
                tests=("dummy_outcome",),
                n_replicates=10,
            )

    @pytest.mark.parametrize(
        ("change", "message"),
        [
            ("continuous", "continuous treatment"),
            ("axis", "effect derivation for the 'rr_tilt' axis"),
            ("msm", "an MSM on the 'arm' axis"),
            ("unknown-target", "nde effect derivation"),
            ("longitudinal", "longitudinal"),
            ("intermediate-data", "none on the functional"),
            ("intermediate-functional", "inconsistent registered target provenance"),
        ],
    )
    def test_unsupported_compositions_are_refused_pre_fit(self, change: str, message: str) -> None:
        result = _eligible_result()
        # Keep the structured records intact while isolating each routing guard.
        result.data = SimpleNamespace(**vars(result.data))
        result.data.n = len(result.data.outcome)
        result.data.is_binary_treatment = len(result.data.treatment_levels) == 2
        result.data.has_missing_outcome = not bool(np.all(result.data.observed))
        result.data.has_intermediate = False
        if change == "continuous":
            result.data.is_continuous_treatment = True
        elif change == "longitudinal":
            result.identified_effect.functional = replace(
                result.identified_effect.functional, longitudinal=True
            )
        elif change == "intermediate-data":
            result.data.has_intermediate = True
        elif change == "intermediate-functional":
            result.identified_effect.functional = replace(
                result.identified_effect.functional, intermediate=0.0
            )
        elif change == "axis":
            result.identified_effect.functional = replace(
                result.identified_effect.functional, axis="rr_tilt"
            )
        elif change == "msm":
            result.identified_effect.functional = replace(
                result.identified_effect.functional, msm=object()
            )
        else:
            result.parameter_keys["ate"] = replace(result.parameter_keys["ate"], estimand="nde")
        result.data.is_binary_treatment = len(result.data.treatment_levels) == 2
        result.data.has_missing_outcome = not bool(np.all(result.data.observed))
        with pytest.raises(CapabilityError, match=message):
            refute(result, tests=("dummy_outcome",), n_replicates=1)
        assert result.estimator.calls == []


def _linear_ate_fit(estimand: Any, *, labels: bool = False, n: int = 300, seed: int = 17) -> Any:
    """Fit a real TMLE on ``make_linear_ate`` with explicit parametric learners.

    The learners are passed rather than defaulted so the fit stays inside the fast tier;
    the default learner library costs 30 to 120 seconds per fit.
    """
    frame, _ = make_linear_ate(n=n, seed=seed)
    if labels:
        frame = frame.assign(A=np.where(np.asarray(frame["A"]) == 1.0, "treated", "control"))
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")),
    )
    return study.identify(estimand).estimate(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        # In sample: q_bounds stays None so the refit draws a Gaussian outcome onto the
        # real line unscaled, and a cross-fitted continuous fit refuses q_bounds=None.
        cross_fit=False,
        n_folds=2,
        simultaneous=False,
        random_state=seed,
    )


class TestContrastDirection:
    """The declared effect follows the parameter key, not the process alone."""

    def test_a_non_default_reference_declares_the_negated_effect(self) -> None:
        process = GaussianAdjustmentOutcome(effect=1.0)
        forward = refute(
            _linear_ate_fit(ATE()),
            tests=("simulated_outcome",),
            simulated_outcome=process,
            n_replicates=10,
            random_state=5,
        )["simulated_outcome"]
        # ATE(reference=1) reports code zero against code one, so the same process
        # declares the negated effect and the refits centre there.
        reversed_key = refute(
            _linear_ate_fit(ATE(reference=1)),
            tests=("simulated_outcome",),
            simulated_outcome=process,
            n_replicates=10,
            random_state=5,
        )["simulated_outcome"]
        assert forward.declared_effect == 1.0
        assert reversed_key.declared_effect == -1.0
        assert reversed_key.declared_effect == -forward.declared_effect
        assert forward.mean == pytest.approx(1.0, abs=0.6)
        assert reversed_key.mean == pytest.approx(-1.0, abs=0.6)

    @pytest.mark.parametrize("estimand", ["att", "atc"])
    def test_a_non_default_reference_negates_the_effect_for_att_and_atc(
        self, estimand: str
    ) -> None:
        # ate, att, and atc build their keys at one site, so the reversed reference has to
        # negate the declared effect for all three rather than for ate alone.
        target = {"att": ATT, "atc": ATC}[estimand]
        test = refute(
            _linear_ate_fit(target(reference=1)),
            estimand=estimand,
            tests=("simulated_outcome",),
            simulated_outcome=GaussianAdjustmentOutcome(effect=1.0),
            n_replicates=10,
            random_state=5,
        )["simulated_outcome"]
        assert test.declared_effect == -1.0
        assert test.mean == pytest.approx(-1.0, abs=0.6)

    def test_a_string_labelled_reference_resolves_to_its_arm_code(self) -> None:
        # "control" sorts before "treated", so reference="treated" is the non-default arm.
        test = refute(
            _linear_ate_fit(ATE(reference="treated"), labels=True),
            tests=("simulated_outcome",),
            simulated_outcome=GaussianAdjustmentOutcome(effect=1.0),
            n_replicates=10,
            random_state=5,
        )["simulated_outcome"]
        assert test.declared_effect == -1.0

    def test_an_unresolvable_key_endpoint_is_refused_pre_refit(self) -> None:
        result = _eligible_result()
        result.parameter_keys["ate"] = replace(result.parameter_keys["ate"], value="unknown-arm")
        with pytest.raises(CapabilityError, match="the parameter key value="):
            refute(result, tests=("simulated_outcome",), n_replicates=10)
        assert result.estimator.calls == []

    def test_a_one_arm_key_is_refused_pre_refit(self) -> None:
        result = _eligible_result()
        result.parameter_keys["ate"] = replace(result.parameter_keys["ate"], value=0, reference=0)
        with pytest.raises(CapabilityError, match="value and reference are the same arm"):
            refute(result, tests=("simulated_outcome",), n_replicates=10)
        assert result.estimator.calls == []

    def test_an_absent_key_endpoint_falls_back_to_the_fitted_reference(self) -> None:
        result = _eligible_result()
        # A key with neither endpoint named contrasts the other arm against the fit's reference.
        result.config = SimpleNamespace(reference_arm=0.0)
        result.parameter_keys["ate"] = replace(
            result.parameter_keys["ate"], value=None, reference=None
        )
        test = refute(
            result,
            tests=("simulated_outcome",),
            n_replicates=10,
            random_state=6,
        )["simulated_outcome"]
        assert test.declared_effect == 1.0


class TestRealFitAcceptance:
    """A genuine study, fitted and refitted, recovers the declared generated effect."""

    @pytest.mark.parametrize("estimand", ["ate", "att", "atc"])
    def test_real_fits_recover_the_declared_generated_effect(self, estimand: str) -> None:
        target = {"ate": ATE(), "att": ATT(), "atc": ATC()}[estimand]
        process = GaussianAdjustmentOutcome(effect=0.75, adjustment_scale=1.0)
        report = refute(
            _linear_ate_fit(target),
            estimand=estimand,
            tests=("simulated_outcome",),
            simulated_outcome=process,
            n_replicates=10,
            random_state=13,
        )
        test = report["simulated_outcome"]
        assert test.declared_effect == 0.75
        assert not test.failures
        assert len(test.records) == 10
        # The generated effect is constant, so ate, att, and atc all equal it.
        assert test.mean == pytest.approx(0.75, abs=0.6)

    def test_a_real_fit_passes_at_the_calibrated_budget(self) -> None:
        report = refute(
            _linear_ate_fit(ATE()),
            tests=("simulated_outcome",),
            simulated_outcome=GaussianAdjustmentOutcome(effect=0.75),
            random_state=13,
        )
        test = report["simulated_outcome"]
        assert test.declared_effect == 0.75
        assert test.rung == "L2"
        assert test.passed is True
        assert len(test.records) == DEFAULT_OUTCOME_REPLICATES
        assert (
            "the standard deviation of the draws) lies inside its equivalence band"
            in test.scope_sentence
        )
        # Each band reading carries the same caveat, so the sentence states it once.
        assert test.scope_sentence.count("Your own outcome law is not this one.") == 1
        assert "standardized bias" in test.detail

    def test_the_refute_cache_key_is_value_based(self) -> None:
        result = _linear_ate_fit(ATE())
        options: dict[str, Any] = {
            "tests": ("simulated_outcome",),
            "n_replicates": 10,
            "random_state": 7,
        }
        first = result.diagnostics.refute(
            simulated_outcome=GaussianAdjustmentOutcome(effect=0.5),
            **options,
        )
        # Fresh declarations, equal by value and distinct by identity.
        second = result.diagnostics.refute(
            simulated_outcome=GaussianAdjustmentOutcome(effect=0.5),
            **options,
        )
        assert first == second  # a copy of the one filed answer (X178-F7)
        assert len([key for key in result.assessment_cache if "refute" in key]) == 1


class TestAdjustmentSignalScale:
    """The confounding signal keeps its scale as the adjustment set widens."""

    @pytest.mark.parametrize("n_covariates", [1, 2, 5, 20, 50])
    def test_the_adjustment_standard_deviation_is_invariant_to_the_column_count(
        self, n_covariates: int
    ) -> None:
        rng = np.random.default_rng(2)
        covariates = rng.normal(size=(4000, n_covariates))
        process = GaussianAdjustmentOutcome(adjustment_scale=1.0)
        values = process.adjustment(covariates)
        # Under a mean reduction this would be about 1/sqrt(n_covariates), so the signal
        # would vanish against the fixed noise standard deviation of one.
        assert float(np.std(values)) == pytest.approx(1.0, abs=0.1)

    def test_constant_and_partly_constant_covariates_keep_the_active_count(self) -> None:
        rng = np.random.default_rng(3)
        active = rng.normal(size=(4000, 4))
        padded = np.hstack([active, np.ones((4000, 6))])
        process = GaussianAdjustmentOutcome(adjustment_scale=1.0)
        assert process.adjustment(padded) == pytest.approx(process.adjustment(active))
        assert process.adjustment(np.ones((10, 3))) == pytest.approx(np.zeros(10))

    @pytest.mark.parametrize("n_covariates", [2, 50])
    def test_an_unadjusted_estimator_is_detected_on_a_wide_adjustment_set(
        self, n_covariates: int
    ) -> None:
        # The stub takes a raw difference in means and never reads the covariates, while
        # treatment here depends on them. That bias must be visible at any column count.
        result = _confounded_result(n_covariates)
        test = refute(
            result,
            tests=("simulated_outcome",),
            simulated_outcome=GaussianAdjustmentOutcome(effect=1.0),
            n_replicates=400,
            random_state=4,
        )["simulated_outcome"]
        assert test.passed is False
        bias = next(reading for reading in test.readings if reading.name == "bias")
        assert not bias.inside
        assert abs(test.mean - 1.0) > 3.0 * test.spread
        # The licence sentence follows the result: a reading outside its band never prints
        # that it lies inside.
        assert (
            "the standard deviation of the draws) lies outside its equivalence band"
            in test.scope_sentence
        )
        assert (
            "the standard deviation of the draws) lies inside its equivalence band"
            not in test.scope_sentence
        )

    def test_a_dummy_outcome_still_passes_under_the_same_confounding(self) -> None:
        # The control for the test above: independent noise carries no covariate signal,
        # so the same unadjusted stub is unbiased for it.
        test = refute(
            _confounded_result(50),
            tests=("dummy_outcome",),
            n_replicates=400,
            random_state=4,
        )["dummy_outcome"]
        bias = next(reading for reading in test.readings if reading.name == "bias")
        assert bias.inside


class TestDrawBudget:
    def test_a_budget_below_the_floor_is_refused_before_any_refit(self) -> None:
        result = _eligible_result()
        with pytest.raises(CapabilityError, match="asked for 9 draw"):
            refute(result, tests=("dummy_outcome",), n_replicates=9)
        assert result.estimator.calls == []

    def test_a_mixed_call_refuses_the_budget_before_a_placebo_refit(self) -> None:
        result = _eligible_result()
        with pytest.raises(CapabilityError, match="at least 10"):
            refute(result, tests=("placebo", "dummy_outcome"), n_replicates=9)
        assert result.estimator.calls == []

    def test_the_declared_default_is_the_calibrated_minimum(self) -> None:
        assert DEFAULT_OUTCOME_REPLICATES == 400
        result = _eligible_result()
        test = refute(result, tests=("dummy_outcome",), random_state=2)["dummy_outcome"]
        assert len(result.estimator.calls) == DEFAULT_OUTCOME_REPLICATES
        assert test.n_replicates == DEFAULT_OUTCOME_REPLICATES

    def test_a_budget_below_the_calibrated_minimum_prints_at_l1(self) -> None:
        test = refute(_eligible_result(), tests=("dummy_outcome",), n_replicates=10)[
            "dummy_outcome"
        ]
        assert test.passed is None
        assert test.rung == "L1"


class TestDeclarationValidation:
    @pytest.mark.parametrize(
        ("build", "message"),
        [
            (lambda: GaussianNoise(mean=np.inf), "mean must be finite"),
            (lambda: GaussianNoise(mean=np.nan), "mean must be finite"),
            (lambda: GaussianNoise(standard_deviation=0.0), "finite and positive"),
            (lambda: GaussianNoise(standard_deviation=-1.0), "finite and positive"),
            (lambda: GaussianNoise(standard_deviation=np.nan), "finite and positive"),
            (lambda: GaussianAdjustmentOutcome(effect=np.nan), "effect must be finite"),
            (
                lambda: GaussianAdjustmentOutcome(adjustment_scale=np.inf),
                "adjustment_scale must be finite",
            ),
        ],
    )
    def test_unusable_declarations_are_refused(self, build: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            build()

    def test_a_nonpositive_replicate_count_is_refused(self) -> None:
        result = _eligible_result()
        with pytest.raises(ValueError, match="n_replicates must be positive"):
            refute(result, tests=("dummy_outcome",), n_replicates=0)
        assert result.estimator.calls == []


class TestDummyOutcomeNegativeControl:
    def test_a_manufactured_effect_on_a_null_outcome_fails(self) -> None:
        class LeakyEstimator(_MeanDifferenceEstimator):
            """Adds a fixed effect the null outcome cannot support."""

            def refit(self, *args: Any, **kwargs: Any) -> Any:
                refitted = super().refit(*args, **kwargs)
                refitted.estimate.psi += 0.5
                return refitted

        test = refute(
            _eligible_result(estimator=LeakyEstimator()),
            tests=("dummy_outcome",),
            n_replicates=400,
            random_state=8,
        )["dummy_outcome"]
        assert test.declared_effect == 0.0
        assert test.passed is False
        bias = next(reading for reading in test.readings if reading.name == "bias")
        assert not bias.inside
        assert test.spread > 0.0
        assert len(set(test.values)) == len(test.values)


def test_every_band_sentence_is_stated_for_the_side_the_reading_fell_on() -> None:
    """Each generated-outcome and plasmode row says 'lies inside' once, and the place flips it."""
    from cleverly.validation import _interpretation
    from cleverly.validation.refute import _band_sentence

    rows = [
        row
        for row in _interpretation.VERDICT_EVIDENCE
        if row.instrument in ("generated_outcome", "plasmode")
    ]
    assert {(row.instrument, row.rule) for row in rows} >= {
        (instrument, rule)
        for instrument in ("generated_outcome", "plasmode")
        for rule in ("bias_band", "se_ratio_band", "coverage_band")
    }
    from types import SimpleNamespace

    inside = SimpleNamespace(inside=True, lower=-0.1, upper=0.1, band=(-0.2, 0.2))
    crossing = SimpleNamespace(inside=False, lower=-0.1, upper=0.3, band=(-0.2, 0.2))
    outside = SimpleNamespace(inside=False, lower=0.3, upper=0.5, band=(-0.2, 0.2))
    for row in rows:
        assert row.sentence.count("lies inside") == 1, row.sentence
        assert _band_sentence(row.sentence, inside) == row.sentence
        flipped = _band_sentence(row.sentence, outside)
        assert "lies outside" in flipped and "lies inside" not in flipped
        crossed = _band_sentence(row.sentence, crossing)
        assert "is not shown inside" in crossed and "lies" not in crossed.split("inside")[0][-12:]


def test_a_crossing_generated_reading_is_reported_not_shown_inside(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Deliberate mutation of the band readings (plan review 14, m4): the generated-outcome and
    # plasmode report reads a crossing interval as "not shown inside", and one wholly beyond
    # the band as "outside".
    import sys

    from cleverly.validation._readings import band_readings

    module = sys.modules["cleverly.validation.refute"]

    def moved(shift: float) -> Any:
        def readings(*args: Any, **kwargs: Any) -> Any:
            shown = band_readings(*args, **kwargs)
            first = shown[0]
            edge = first.band[1]
            return (
                replace(first, lower=edge - 0.01 + shift, upper=edge + 0.01 + shift, inside=False),
                *shown[1:],
            )

        return readings

    # Calibrated at 10 draws, so the licence sentence prints too.
    monkeypatch.setattr(module, "DEFAULT_BAND_REPLICATES", 10)
    for shift, place in ((0.0, "not shown inside"), (0.5, "outside")):
        monkeypatch.setattr(module, "band_readings", moved(shift))
        test = refute(
            _eligible_result(),
            tests=("simulated_outcome",),
            simulated_outcome=GaussianAdjustmentOutcome(),
            n_replicates=10,
            random_state=12,
        )["simulated_outcome"]
        sentence = "the standard deviation of the draws) "
        assert sentence + ("is not shown inside" if shift == 0.0 else "lies outside") in (
            test.scope_sentence
        ), test.scope_sentence
        first = test.detail.split("; ")[0]
        assert f"] {place} [" in first, test.detail


# ----------------------------------------------- X173-F1/F2: only the default bands are calibrated


def _inside_readings(module: Any) -> Any:
    """``band_readings`` with every interval moved inside its band."""
    real = module.band_readings

    def readings(*args: Any, **kwargs: Any) -> Any:
        return tuple(
            replace(item, lower=item.estimate, upper=item.estimate, inside=True)
            for item in real(*args, **kwargs)
        )

    return readings


def _calibrated_run(
    monkeypatch: pytest.MonkeyPatch, bands: EquivalenceBands, name: str = "simulated_outcome"
) -> Any:
    """A ten-draw run with the verdict threshold lowered to ten and every reading inside."""
    import sys

    module = sys.modules["cleverly.validation.refute"]
    monkeypatch.setattr(module, "DEFAULT_BAND_REPLICATES", 10)
    monkeypatch.setattr(module, "band_readings", _inside_readings(module))
    options: dict[str, Any] = {"simulated_outcome": GaussianAdjustmentOutcome()}
    if name == "plasmode":
        options = {}
    return refute(
        _eligible_result(),
        tests=(name,),
        n_replicates=10,
        random_state=12,
        outcome_bands=bands,
        **options,
    )[name]


#: Bands that differ from the defaults in one field each.
_ONE_FIELD_CHANGES = {
    "bias": {"bias": 0.25},
    "se_ratio-low": {"se_ratio": (0.80, 1.15)},
    "se_ratio-high": {"se_ratio": (0.85, 1.20)},
    "coverage-low": {"coverage": (0.85, 0.99)},
    "coverage-high": {"coverage": (0.88, 1.0)},
}


class TestCalibratedBands:
    def test_the_threshold_is_four_hundred(self) -> None:
        import sys

        from cleverly.validation._readings import DEFAULT_BAND_REPLICATES

        assert DEFAULT_BAND_REPLICATES == 400
        assert sys.modules["cleverly.validation.refute"].DEFAULT_BAND_REPLICATES == 400
        assert not hasattr(EquivalenceBands(), "minimum_draws")

    @pytest.mark.parametrize("name", ["simulated_outcome", "dummy_outcome", "plasmode"])
    def test_default_bands_at_the_threshold_give_a_verdict(
        self, name: str, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        test = _calibrated_run(monkeypatch, EquivalenceBands(), name)
        assert test.rung == "L2" and test.passed is True, test.scope_sentence

    @pytest.mark.parametrize(
        "bands",
        [
            EquivalenceBands(bias=50.0, se_ratio=(0.01, 100.0), coverage=(0.0, 1.0)),
            EquivalenceBands(bias=0.05),
        ],
        ids=["loose", "strict"],
    )
    @pytest.mark.parametrize("name", ["simulated_outcome", "dummy_outcome", "plasmode"])
    def test_other_bands_give_no_verdict(
        self, name: str, bands: EquivalenceBands, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        test = _calibrated_run(monkeypatch, bands, name)
        assert test.passed is None and test.rung == "L1", test.scope_sentence
        assert "These bands differ from the calibrated ones" in test.scope_sentence
        assert test.evidence == (
            "Its bands differ from the calibrated ones, so it gives no pass or fail."
        )
        assert test.withheld == "its bands differ from the calibrated ones"
        assert f"[{-bands.bias:g}, {bands.bias:g}]" in test.detail, test.detail

    @pytest.mark.parametrize("change", list(_ONE_FIELD_CHANGES), ids=list(_ONE_FIELD_CHANGES))
    def test_each_field_counts(self, change: str, monkeypatch: pytest.MonkeyPatch) -> None:
        # Deliberate-mutation control: a helper that compared fewer fields would let one of
        # these one-field changes through to a verdict.
        from cleverly.validation._readings import calibrated_bands

        bands = EquivalenceBands(**_ONE_FIELD_CHANGES[change])
        assert calibrated_bands(bands) is False
        assert _calibrated_run(monkeypatch, bands).passed is None

    def test_ten_default_band_draws_give_no_verdict(self) -> None:
        test = refute(
            _eligible_result(),
            tests=("simulated_outcome",),
            simulated_outcome=GaussianAdjustmentOutcome(),
            n_replicates=10,
            random_state=12,
        )["simulated_outcome"]
        assert test.passed is None and test.rung == "L1"
        assert test.withheld == "its 10 repeats are fewer than the 400 its bands were calibrated at"

    def test_equal_values_of_other_types_are_the_defaults(self) -> None:
        from cleverly.validation._readings import calibrated_bands

        bands = EquivalenceBands(bias=np.float64(0.2), se_ratio=[0.85, 1.15])  # type: ignore[arg-type]
        assert bands.se_ratio == (0.85, 1.15) and type(bands.bias) is float
        assert calibrated_bands(bands)

    @pytest.mark.parametrize(
        ("field", "value", "text"),
        [
            ("coverage", "ab", "pair of numbers"),
            ("coverage", (1,), "pair of numbers"),
            ("coverage", (0.0, 1.2), "inside [0, 1]"),
            ("se_ratio", (0.9, float("nan")), "finite real numbers"),
            ("se_ratio", (0.0, 1.0), "positive lower limit"),
            ("se_ratio", (1.1, 0.9), "lower limit below its upper"),
            ("bias", True, "finite real numbers"),
            ("bias", -1.0, "positive half-width"),
            ("bias", float("inf"), "finite real numbers"),
        ],
    )
    def test_malformed_bands_are_refused_up_front(self, field: str, value: Any, text: str) -> None:
        with pytest.raises(ValueError, match=re.escape(text)):
            EquivalenceBands(**{field: value})
