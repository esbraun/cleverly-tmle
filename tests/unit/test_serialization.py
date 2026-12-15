"""Whole-result joblib persistence."""

from __future__ import annotations

import dataclasses
import functools
import gzip
import importlib
import inspect
import io
import math
import pickle
import pkgutil
import threading
import warnings
import zlib
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import cloudpickle
import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import FunctionTransformer

import cleverly
import cleverly.estimators.serialize as serialization
from cleverly import (
    ATE,
    CapabilityError,
    CausalStudy,
    CounterfactualMean,
    LongitudinalTreatment,
    ModifiedTreatmentPolicyEffect,
    NaturalCourseMean,
    PointTreatment,
    RegimeContrast,
    RiskRatio,
    VersionMismatchWarning,
    load,
)
from cleverly._assessment_cache import _unpack_cached
from cleverly.datasets import (
    make_binary_outcome,
    make_longitudinal,
    make_nonlinear_ate,
    make_shift_dose,
)
from cleverly.estimators import TMLE
from cleverly.estimators.serialize import dumps, loads, save
from cleverly.interventions import Shift
from cleverly.sensitivity import ConfounderStrengthGrid
from cleverly.validation import (
    BootstrapMeasurementError,
    EmpiricalInclusionRule,
    GaussianIndependentOutcome,
    RelativeGaussianNoise,
)
from cleverly.validation.score import DEFAULT_TOLERANCE
from tests import discrete_law_mar
from tests.conftest import IN_SAMPLE, OracleMissingness, OracleOutcome, OracleTreatment
from tests.unit._cache_answers import from_cache
from tests.unit._torch_support import walkable


def _from_cache(result: Any, call: Any, filed: Any) -> bool:
    """Whether ``call`` is answered from ``result``'s cache (a hit that files nothing new) with a
    copy equal to the filed answer (a cached answer is returned as a copy, X178-F7)."""
    value = from_cache(result, call)
    return pickle.dumps(value) == pickle.dumps(_unpack_cached(filed))


def _assert_same_graph(left: Any, right: Any, *, path: str = "result") -> None:
    """Compare every stored field without relying on array-hostile dataclass equality.

    Walk :func:`dataclasses.fields` rather than call ``==``, which ignores every
    ``compare=False`` field. ``AssessmentItem._report`` is one of those, so a
    payload-blind ``assert cached == report`` cannot see a diagnostic payload that the
    round trip dropped.
    """
    assert type(left) is type(right), path
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right, err_msg=path, strict=True)
        return
    if isinstance(left, pd.DataFrame):
        pd.testing.assert_frame_equal(left, right, check_exact=True, obj=path)
        return
    # A Series and an Index reach the final ``==`` as an elementwise comparison, whose
    # truth value raises even when the two are equal.
    if isinstance(left, pd.Series):
        pd.testing.assert_series_equal(left, right, check_exact=True, obj=path)
        return
    if isinstance(left, pd.Index):
        pd.testing.assert_index_equal(left, right, exact=True, obj=path)
        return
    if isinstance(left, BaseEstimator):
        _assert_same_graph(
            left.get_params(deep=False), right.get_params(deep=False), path=f"{path}.parameters"
        )
        _assert_same_graph(vars(left), vars(right), path=f"{path}.state")
        return
    if dataclasses.is_dataclass(left) and not isinstance(left, type):
        for field in dataclasses.fields(left):
            _assert_same_graph(
                getattr(left, field.name),
                getattr(right, field.name),
                path=f"{path}.{field.name}",
            )
        return
    if isinstance(left, Mapping):
        assert tuple(left) == tuple(right), path
        for key in left:
            _assert_same_graph(left[key], right[key], path=f"{path}[{key!r}]")
        return
    if isinstance(left, Sequence) and not isinstance(left, (str, bytes)):
        assert len(left) == len(right), path
        for index, (left_item, right_item) in enumerate(zip(left, right, strict=True)):
            _assert_same_graph(left_item, right_item, path=f"{path}[{index}]")
        return
    if type(left).__module__.startswith("cleverly") and hasattr(left, "__dict__"):
        _assert_same_graph(vars(left), vars(right), path=path)
        return
    # ``np.float64`` subclasses ``float`` and ``np.float32`` does not, so the plain
    # ``float`` guard would send a NaN of the narrower width to ``NaN == NaN``.
    if isinstance(left, (float, np.floating)) and math.isnan(left):
        assert math.isnan(right), path
        return
    assert left == right, path


def _capability_refusal(result: Any, operation: str) -> str:
    with pytest.raises(CapabilityError) as refusal:
        getattr(result.sensitivity, operation)()
    return str(refusal.value)


@pytest.fixture
def point_result():  # type: ignore[no-untyped-def]
    frame, _ = make_nonlinear_ate(n=300, seed=7)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3", "W4"),
        ),
    )
    return study.estimate(
        ATE(),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=3,
        learner_folds=2,
        random_state=7,
        simultaneous=False,
        **IN_SAMPLE,
    )


@pytest.fixture
def natural_course_result():  # type: ignore[no-untyped-def]
    law = discrete_law_mar.DiscreteLaw()
    study = CausalStudy(
        discrete_law_mar.frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            missingness="Delta",
        ),
    )
    return study.identify(NaturalCourseMean()).estimate(
        outcome_learner=OracleOutcome(law),
        treatment_learner=OracleTreatment(law),
        missingness_learner=OracleMissingness(law),
        cross_fit=False,
        simultaneous=False,
    )


def test_natural_course_round_trip_retains_score_and_capability_contract(
    natural_course_result, tmp_path: Path
) -> None:  # type: ignore[no-untyped-def]
    path = tmp_path / "natural-course.joblib"
    save(natural_course_result, path)
    restored = load(path)
    assert restored.psi("ey_obs") == natural_course_result.psi("ey_obs")
    assert tuple(restored.fluctuations) == ("natural_course",)
    np.testing.assert_array_equal(
        restored["ey_obs"].influence_curve,
        natural_course_result["ey_obs"].influence_curve,
    )
    np.testing.assert_array_equal(
        restored.nuisance.missingness,
        natural_course_result.nuisance.missingness,
    )
    assert restored.diagnostics.score_equations().passed
    assert restored.sensitivity.capability("missingness").available
    # ``ey_obs`` is a level, so the search defers on its threshold, after a load as before.
    assert restored.sensitivity.capability("tipping_gamma") == (
        natural_course_result.sensitivity.capability("tipping_gamma")
    )
    # The restored fit tilts its natural-course mean exactly as the original does.
    pd.testing.assert_frame_equal(
        restored.sensitivity.missingness(gamma=[0.0, 1.0]).to_frame(),
        natural_course_result.sensitivity.missingness(gamma=[0.0, 1.0]).to_frame(),
    )


def test_raw_natural_course_round_trip_recovers_unstructured_capabilities(tmp_path: Path) -> None:
    law = discrete_law_mar.DiscreteLaw()
    result = (
        TMLE(
            estimands=("ey_obs",),
            outcome_learner=OracleOutcome(law),
            treatment_learner=OracleTreatment(law),
            missingness_learner=OracleMissingness(law),
            cross_fit=False,
            simultaneous=False,
        )
        .fit(
            discrete_law_mar.frame(),
            outcome="Y",
            treatment="A",
            covariates=("W",),
            delta="Delta",
        )
        .single()
    )
    assert result.parameter_keys == {}

    path = tmp_path / "raw-natural-course.joblib"
    save(result, path)
    restored = load(path)
    assert not restored.diagnostics.capability("support").available
    assert restored.sensitivity.capability("missingness").available
    curve = restored.diagnostics.truncation_curve(bounds=(0.01, 0.05))
    assert set(curve["upper_bound"]) == {1.0}


@pytest.fixture
def binary_mean_result():  # type: ignore[no-untyped-def]
    frame, _ = make_nonlinear_ate(n=300, seed=7)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3", "W4"),
        ),
    )
    return study.estimate(
        CounterfactualMean(treatment=1),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=3,
        learner_folds=2,
        random_state=7,
        simultaneous=False,
        **IN_SAMPLE,
    )


@pytest.fixture
def risk_ratio_result():  # type: ignore[no-untyped-def]
    frame, _ = make_binary_outcome(n=300, seed=7)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3"),
        ),
    )
    return study.estimate(
        RiskRatio(),
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=3,
        learner_folds=2,
        random_state=7,
        simultaneous=False,
    )


@pytest.fixture
def categorical_point_result():  # type: ignore[no-untyped-def]
    """A fit whose adjustment set carries a three-level categorical variable.

    ``bootstrap_measurement_error`` perturbs a numeric variable and a categorical block by
    two different mechanisms, so a round-trip check needs one of each to exercise both.
    """
    frame, _ = make_nonlinear_ate(n=300, seed=7)
    frame = frame.assign(G=np.resize(["a", "b", "c"], len(frame)))
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3", "W4", "G"),
        ),
    )
    return study.estimate(
        ATE(),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=3,
        learner_folds=2,
        random_state=7,
        simultaneous=False,
        **IN_SAMPLE,
    )


@pytest.fixture
def continuous_result():  # type: ignore[no-untyped-def]
    frame, _ = make_shift_dose(n=120, seed=7)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3"),
            treatment_kind="continuous",
        ),
    )
    return study.identify(
        ModifiedTreatmentPolicyEffect(
            policies=(
                Shift(0.0, cap=10.0, name="natural course"),
                Shift(0.5, cap=10.0, name="up half"),
            )
        )
    ).estimate(
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        n_folds=2,
        learner_folds=2,
        random_state=7,
        simultaneous=False,
        **IN_SAMPLE,
    )


def test_file_round_trip_retains_the_complete_point_result(point_result, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    path = point_result.save(tmp_path / "analysis.joblib")
    restored = load(path)

    # Every stored field, so the name holds as the result grows one. A point fit stores
    # its learners and its solved corrections here, which psi and one influence curve
    # leave unread.
    for field in dataclasses.fields(point_result):
        _assert_same_graph(
            getattr(point_result, field.name), getattr(restored, field.name), path=field.name
        )

    # The learner classes the fixture asked for, which the field walk only checks agree.
    assert isinstance(restored.estimator.outcome_learner, LinearRegression)
    assert isinstance(restored.estimator.treatment_learner, LogisticRegression)
    assert restored.replayability.refit_nuisances


def test_loaded_result_can_refit_nuisances(point_result, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    restored = load(point_result.save(tmp_path / "refit.joblib"))
    report = restored.diagnostics.refute(n_replicates=5, tests=["placebo"], random_state=7)
    assert len(report["placebo"].values) == 5
    assert report["placebo"].statistic is not None


def test_generated_outcome_cache_and_records_survive_round_trip(point_result) -> None:  # type: ignore[no-untyped-def]
    kwargs = {
        "tests": ("dummy_outcome",),
        "dummy_outcome": GaussianIndependentOutcome(),
        "n_replicates": 10,
        "random_state": 17,
    }
    report = point_result.diagnostics.refute(**kwargs)
    assert _from_cache(point_result, lambda: point_result.diagnostics.refute(**kwargs), report)

    restored = loads(dumps(point_result))
    cached = restored.diagnostics.refute(**kwargs)
    assert cached == report
    assert cached["dummy_outcome"].child_seeds == report["dummy_outcome"].child_seeds


def test_simulated_confounding_cache_survives_round_trip(point_result) -> None:  # type: ignore[no-untyped-def]
    # Nonzero on both perturbation paths, and one benchmark covariate. An all-zero grid
    # is one anchor cell that never refits, and no benchmark covariate calibrates
    # nothing, so the round trip would agree even if the restored fit refit no cell and
    # calibrated no covariate.
    grid = ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.3))
    kwargs = {"grid": grid, "benchmark_covariates": ("W1",), "random_state": 17}
    report = point_result.sensitivity.simulated_confounding(**kwargs)
    assert _from_cache(
        point_result, lambda: point_result.sensitivity.simulated_confounding(**kwargs), report
    )

    # The witness that the recorded cells carry a refit and a calibration at all.
    assert report.complete
    assert len(report.cells) == 4
    assert report.cells[0].estimate == point_result["ate"].psi
    assert report.cells[0].displacement == 0.0
    assert any(abs(cell.displacement) > 0.05 for cell in report.cells[1:])
    assert len(report.calibrations) == 2
    assert all(row.strength != 0.0 for row in report.calibrations)

    restored = loads(dumps(point_result))
    replayed = restored.sensitivity.simulated_confounding(**kwargs)
    assert replayed == report
    assert replayed.cells == report.cells
    assert replayed.calibrations == report.calibrations
    assert replayed.latent_seed == report.latent_seed
    assert replayed.refit_seed == report.refit_seed == report.root_seed


def test_binary_mean_simulated_confounding_cache_survives_round_trip(
    binary_mean_result,
) -> None:  # type: ignore[no-untyped-def]
    kwargs = {
        "grid": ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.3)),
        "random_state": 17,
    }
    report = binary_mean_result.sensitivity.simulated_confounding(**kwargs)
    assert _from_cache(
        binary_mean_result,
        lambda: binary_mean_result.sensitivity.simulated_confounding(**kwargs),
        report,
    )
    assert report.complete
    assert report.estimand == "ey1"
    assert any(abs(cell.displacement or 0.0) > 0.01 for cell in report.cells[1:])

    restored = loads(dumps(binary_mean_result))
    replayed = restored.sensitivity.simulated_confounding(**kwargs)
    assert replayed == report
    assert replayed.cells == report.cells
    assert replayed.latent_seed == report.latent_seed


def test_ratio_simulated_confounding_cache_survives_round_trip(
    risk_ratio_result,
) -> None:  # type: ignore[no-untyped-def]
    kwargs = {
        "grid": ConfounderStrengthGrid(treatment=(0.0, 0.1), outcome=(0.0, 0.3)),
        "random_state": 17,
    }
    report = risk_ratio_result.sensitivity.simulated_confounding(**kwargs)
    assert _from_cache(
        risk_ratio_result,
        lambda: risk_ratio_result.sensitivity.simulated_confounding(**kwargs),
        report,
    )
    assert report.complete
    assert report.estimand == "rr"
    assert report.movement_scale == "log_ratio"
    assert all(report.to_frame()["movement_scale"] == "log_ratio")
    assert any(abs(cell.displacement or 0.0) > 0.01 for cell in report.cells[1:])

    restored = loads(dumps(risk_ratio_result))
    replayed = restored.sensitivity.simulated_confounding(**kwargs)
    assert replayed == report
    assert replayed.cells == report.cells
    assert replayed.movement_scale == report.movement_scale
    assert replayed.latent_seed == report.latent_seed


def test_continuous_simulated_confounding_cache_survives_round_trip(
    continuous_result,
) -> None:  # type: ignore[no-untyped-def]
    alias = next(name for name in continuous_result.estimates if name.startswith("ate_policy["))
    kwargs = {
        "estimand": alias,
        "grid": ConfounderStrengthGrid(treatment=(0.0, -0.2), outcome=(0.0, 0.3)),
        "benchmark_covariates": ("W1",),
        "random_state": 17,
    }
    report = continuous_result.sensitivity.simulated_confounding(**kwargs)
    assert _from_cache(
        continuous_result,
        lambda: continuous_result.sensitivity.simulated_confounding(**kwargs),
        report,
    )
    assert report.complete
    assert report.treatment_family == "continuous"
    assert len(report.cells) == 4
    assert any(abs(cell.displacement or 0.0) > 1e-4 for cell in report.cells[1:])
    assert report.calibrations[0].family == "gaussian"

    restored = loads(dumps(continuous_result))
    replayed = restored.sensitivity.simulated_confounding(**kwargs)
    assert replayed == report
    assert replayed.cells == report.cells
    assert replayed.calibrations == report.calibrations
    assert replayed.latent_seed == report.latent_seed


def test_measurement_error_cache_and_records_survive_round_trip(categorical_point_result) -> None:  # type: ignore[no-untyped-def]
    # Nonzero on both perturbation paths. A declaration with zero noise and no categorical
    # variable perturbs nothing, so the round trip would agree even if the restored fit
    # applied no measurement error at all.
    active = BootstrapMeasurementError(
        ("W1", "G"),
        numeric_noise=RelativeGaussianNoise(0.5),
        categorical_change_probability=0.4,
    )
    kwargs = {
        "tests": ("bootstrap_measurement_error",),
        "bootstrap_measurement_error": active,
        "n_replicates": 4,
        "measurement_error_rule": EmpiricalInclusionRule(alpha=0.5, minimum_draws=4),
        "random_state": 17,
    }
    report = categorical_point_result.diagnostics.refute(**kwargs)
    assert _from_cache(
        categorical_point_result,
        lambda: categorical_point_result.diagnostics.refute(**kwargs),
        report,
    )
    assert categorical_point_result["ate"].psi == report["bootstrap_measurement_error"].original

    # The witness that the recorded draws carry a perturbation at all.
    unperturbed = categorical_point_result.diagnostics.refute(
        **{
            **kwargs,
            "bootstrap_measurement_error": BootstrapMeasurementError(
                ("W1", "G"),
                numeric_noise=RelativeGaussianNoise(0.0),
                categorical_change_probability=0.0,
            ),
        }
    )["bootstrap_measurement_error"]
    assert report["bootstrap_measurement_error"].values != unperturbed.values

    restored = loads(dumps(categorical_point_result))
    cached = restored.diagnostics.refute(**kwargs)
    assert cached == report


def test_byte_round_trip_matches_file_round_trip(point_result) -> None:  # type: ignore[no-untyped-def]
    restored = loads(dumps(point_result))
    assert restored["ate"].psi == pytest.approx(point_result["ate"].psi)
    assert restored.parameter_keys == point_result.parameter_keys


def test_longitudinal_result_retains_the_complete_fitted_graph_and_assessment(
    tmp_path: Path,
) -> None:
    frame, _ = make_longitudinal(n=180, seed=11)
    frame = frame.assign(w=np.linspace(0.5, 2.0, len(frame)))
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1", "W2"),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
            weights="w",
        ),
    )
    original = study.estimate(
        # A third regimen, written as one arm per treatment node, so the fit reports two
        # contrasts. Two regimens report one, and one parameter leaves ``simultaneous``
        # None, which is the band this test needs to round-trip. The contrast estimand
        # also gives the only ``ParameterKey.reference`` that is not None.
        RegimeContrast({"always": 1, "never": 0, "late": (0, 1)}, reference="always"),
        outcome_learner=LinearRegression(),
        pseudo_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
        n_folds=3,
        learner_folds=2,
        random_state=0,
        simultaneous=True,
    )

    validation = original.validate()
    diagnostics = original.diagnostics.run_all()
    assessment = original.assess()
    refusal = _capability_refusal(original, "omitted_confounding")

    cache_operations = {key.split(":", 1)[0] for key in original.assessment_cache}
    assert {"validate", "diagnostics.run_all"} <= cache_operations
    cached_run_all = next(
        value
        for key, value in original.assessment_cache.items()
        if key.startswith("diagnostics.run_all:")
    )
    packed_payloads: list[Any] = [
        item._report for item in cached_run_all.items if dataclasses.is_dataclass(item._report)
    ]
    assert {
        "LongitudinalDiagnostics",
        "LongitudinalNuisanceDiagnostics",
        "LongitudinalScoreDiagnostics",
    } <= {type(payload).__name__ for payload in packed_payloads}
    # No ``hasattr`` guard: a renamed ``rows`` must raise here rather than empty the
    # selection and leave ``all([])`` reading as a pass.
    assert all(payload.rows for payload in packed_payloads)
    assert original.folds.n_folds == 3
    assert np.unique(original.folds.assignment).size == 3
    assert original.simultaneous is not None
    assert not np.all(original.data.uncensored)
    assert not np.allclose(original.data.weights, 1.0)
    assert any(
        np.any(np.abs(step.fluctuation.epsilon) > 1e-8)
        for fit in original.fits.values()
        for step in fit.steps
    )
    assert any(
        np.any(step.trained_on != step.at_risk)
        for fit in original.fits.values()
        for step in fit.steps
    )

    restored = load(original.save(tmp_path / "longitudinal.joblib"))

    result_fields = {field.name for field in dataclasses.fields(original)}
    assert result_fields == {
        "assessment_cache",
        "bootstrap",
        "bootstrap_band",
        "config",
        "data",
        "estimates",
        "estimator",
        "fit_warnings",
        "fitted_method",
        "identified_effect",
        "method",
        "msm",
        "parameter_index",
        "parameter_keys",
        "provenance",
        "repeats",
        "restricted_horizons",
        "restricted_index",
        "restricted_weights",
        "scaler",
        "selection",
        "drift",
        "simultaneous",
        "simulation",
    }
    for field in result_fields - {"assessment_cache"}:
        _assert_same_graph(getattr(original, field), getattr(restored, field), path=field)

    _assert_same_graph(
        original.assessment_cache, restored.assessment_cache, path="assessment_cache"
    )
    # A restored result answers from its own cache rather than recomputing, so the key the
    # pickle carried still resolves against the operation that wrote it.
    cached_validation = next(
        value for key, value in restored.assessment_cache.items() if key.startswith("validate:")
    )
    assert _from_cache(restored, restored.validate, cached_validation)

    # ``restored.validate()``, ``restored.diagnostics.run_all()`` and ``restored.assess()``
    # are cache hits, so they return the unpickled objects the comparison above already
    # covered. ``dataclasses.replace`` copies the restored graph with an empty cache,
    # because ``assessment_cache`` is ``init=False``, and that copy has to recompute each
    # operation from the restored nuisances and targeting steps. Do not move these calls
    # back onto ``restored``, which would delete the only recomputation this test does.
    recomputed = dataclasses.replace(restored)
    assert recomputed.assessment_cache == {}
    _assert_same_graph(validation, recomputed.validate(), path="validation")
    _assert_same_graph(diagnostics, recomputed.diagnostics.run_all(), path="diagnostics")
    _assert_same_graph(assessment, recomputed.assess(), path="assessment")
    _assert_same_graph(original.replayability, restored.replayability, path="replayability")
    assert restored.replayability.refit_nuisances
    assert _capability_refusal(restored, "omitted_confounding") == refusal


# ------------------------------------------------------------ the saved version


class _PayloadError(Exception):
    """What the payload below raises as it is unpickled."""


def _refuse_to_unpickle() -> None:
    raise _PayloadError("a class in this payload changed")


class _Unloadable:
    """Pickles as a call that raises, as a payload whose classes changed can."""

    def __reduce__(self) -> tuple[Any, ...]:
        return (_refuse_to_unpickle, ())


def _header(blob: bytes) -> dict[str, Any]:
    """The header of an artifact that :func:`dumps` wrote.

    joblib reads the first pickle of the gzip stream, and the header is that pickle.
    """
    header = joblib.load(io.BytesIO(blob))
    assert isinstance(header, dict)
    return header


def _artifact(header: dict[str, Any], payload: Any) -> bytes:
    """An artifact in the format :func:`dumps` writes, with ``header`` and ``payload``."""
    buffer = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buffer, compresslevel=3, mtime=0) as stream:
        joblib.dump(header, stream)
        cloudpickle.dump(payload, stream)
    return buffer.getvalue()


def _dumped(value: Any) -> bytes:
    """``value`` dumped bare by joblib, as a caller outside :func:`dumps` can write it."""
    buffer = io.BytesIO()
    joblib.dump(value, buffer, compress=3)
    return buffer.getvalue()


def _load(route: str, blob: bytes, tmp_path: Path) -> Any:
    """``blob`` loaded through the public file loader or the bytes loader."""
    if route == "bytes":
        return loads(blob)
    path = tmp_path / "artifact.joblib"
    path.write_bytes(blob)
    return load(path)


def _assert_same_estimates(restored: Any, original: Any) -> None:
    assert restored.estimates.keys() == original.estimates.keys()
    for name, estimate in original.estimates.items():
        assert restored[name].psi == estimate.psi
        assert restored[name].inference == estimate.inference
    assert restored.inference_status == original.inference_status


ROUTES = ["file", "bytes"]


def test_an_artifact_records_the_version_that_wrote_it(point_result, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    blob = dumps(point_result)
    assert blob == _artifact(_header(blob), point_result)
    assert _header(blob) == {"format": "cleverly.result", "cleverly_version": cleverly.__version__}
    path = point_result.save(tmp_path / "result.joblib")
    assert path.read_bytes() == blob


@pytest.mark.parametrize("route", ROUTES)
def test_the_same_version_loads_without_a_warning(point_result, tmp_path: Path, route: str) -> None:  # type: ignore[no-untyped-def]
    """The control for the witness below: a matching version warns nothing."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        restored = _load(route, dumps(point_result), tmp_path)
    _assert_same_estimates(restored, point_result)


@pytest.mark.parametrize("route", ROUTES)
def test_another_version_warns_and_loads_as_saved(point_result, tmp_path: Path, route: str) -> None:  # type: ignore[no-untyped-def]
    """A different recorded version warns, names both versions, and migrates nothing."""
    header = {**_header(dumps(point_result)), "cleverly_version": "0.0.0"}
    with pytest.warns(VersionMismatchWarning, match="saved by cleverly 0.0.0") as record:
        restored = _load(route, _artifact(header, point_result), tmp_path)
    message = str(record[0].message)
    assert f"this is cleverly {cleverly.__version__}" in message
    assert "no migration" in message
    assert record[0].filename == __file__
    _assert_same_estimates(restored, point_result)


@pytest.mark.parametrize("route", ROUTES)
def test_a_bare_artifact_warns_that_it_recorded_no_version(
    point_result, tmp_path: Path, route: str
) -> None:  # type: ignore[no-untyped-def]
    """A result dumped with no header, as a direct joblib dump writes it, still loads."""
    written_by = r"a writer that recorded no version \(an earlier release, or a direct joblib"
    with pytest.warns(VersionMismatchWarning, match=written_by) as record:
        restored = _load(route, _dumped(point_result), tmp_path)
    assert record[0].filename == __file__
    _assert_same_estimates(restored, point_result)


@pytest.mark.parametrize("route", ROUTES)
def test_a_payload_that_fails_to_load_names_both_versions(
    point_result, tmp_path: Path, route: str
) -> None:  # type: ignore[no-untyped-def]
    """The warning comes from the header, so it precedes the failed unpickle of the result."""
    header = {**_header(dumps(point_result)), "cleverly_version": "0.0.0"}
    with pytest.warns(VersionMismatchWarning), pytest.raises(_PayloadError) as raised:
        _load(route, _artifact(header, _Unloadable()), tmp_path)
    assert f"saved by cleverly 0.0.0; this is cleverly {cleverly.__version__}" in (
        raised.value.__notes__
    )


#: A pickle whose one object is a class the package does not define, as a bare artifact
#: whose result class moved or was removed holds.
_MISSING_CLASS = b"ccleverly.estimators.base\nNoSuchResult\n."


@pytest.mark.parametrize("compressed", [True, False], ids=["zlib", "uncompressed"])
@pytest.mark.parametrize("route", ROUTES)
def test_a_bare_artifact_that_fails_to_load_says_it_has_no_version_header(
    tmp_path: Path, route: str, compressed: bool
) -> None:
    """A bare artifact has no header to warn from, so the failure carries the note."""
    blob = zlib.compress(_MISSING_CLASS, 3) if compressed else _MISSING_CLASS
    with pytest.raises(AttributeError, match="NoSuchResult") as raised:
        _load(route, blob, tmp_path)
    (note,) = raised.value.__notes__
    assert note.startswith("cleverly could not read a version header from this artifact.")
    assert "direct joblib or pickle dump" in note
    assert "truncated or corrupt" in note
    assert note.endswith(f"This is cleverly {cleverly.__version__}")


@pytest.mark.parametrize("route", ROUTES)
def test_a_same_version_payload_that_fails_to_load_names_no_version_change(
    point_result, tmp_path: Path, route: str
) -> None:  # type: ignore[no-untyped-def]
    """The versions agree, so the note names corruption and a shared snapshot version."""
    blob = _artifact(_header(dumps(point_result)), _Unloadable())
    with pytest.raises(_PayloadError) as raised:
        _load(route, blob, tmp_path)
    (note,) = raised.value.__notes__
    assert f"records this cleverly version ({cleverly.__version__})" in note
    assert "truncated or corrupt" in note
    assert "saved by cleverly" not in note


def _flip_crc(blob: bytes) -> bytes:
    """``blob`` with the first byte of its gzip CRC32 trailer inverted."""
    return blob[:-8] + bytes([blob[-8] ^ 0xFF]) + blob[-7:]


#: Each damage to the stream's end, and what gzip or the loader raises for it. joblib
#: stops at the result's last opcode, before the trailer, so each case loads silently
#: unless the loader reads the stream to its end.
_DAMAGED_ENDS = {
    "flipped_crc": (_flip_crc, gzip.BadGzipFile, "CRC check failed"),
    "cut_trailer": (lambda blob: blob[:-4], EOFError, "end-of-stream marker"),
    "trailing_junk": (lambda blob: blob + b"junk", gzip.BadGzipFile, "Not a gzipped file"),
    "two_artifacts": (lambda blob: blob + blob, ValueError, "data after the result"),
}


@pytest.mark.parametrize("damage", sorted(_DAMAGED_ENDS))
@pytest.mark.parametrize("route", ROUTES)
def test_a_damaged_stream_end_is_refused(
    point_result, tmp_path: Path, route: str, damage: str
) -> None:  # type: ignore[no-untyped-def]
    change, error, message = _DAMAGED_ENDS[damage]
    with pytest.raises(error, match=message) as raised:
        _load(route, change(dumps(point_result)), tmp_path)
    assert "truncated or corrupt" in raised.value.__notes__[0]


@pytest.mark.parametrize("route", ROUTES)
def test_an_intact_stream_end_loads(point_result, tmp_path: Path, route: str) -> None:  # type: ignore[no-untyped-def]
    """The control for the damaged ends: the same bytes, unchanged, load."""
    _assert_same_estimates(_load(route, dumps(point_result), tmp_path), point_result)


@pytest.mark.parametrize("route", ROUTES)
def test_a_damaged_bare_gzip_dump_is_refused(point_result, tmp_path: Path, route: str) -> None:  # type: ignore[no-untyped-def]
    """A bare dump in gzip is read to its end as well, and its CRC is checked."""
    buffer = io.BytesIO()
    joblib.dump(point_result, buffer, compress=("gzip", 3))
    with pytest.raises(gzip.BadGzipFile, match="CRC check failed") as raised:
        _load(route, _flip_crc(buffer.getvalue()), tmp_path)
    assert raised.value.__notes__[0].startswith("cleverly could not read a version header")
    with pytest.warns(VersionMismatchWarning, match="recorded no version"):
        _load(route, buffer.getvalue(), tmp_path)


@pytest.mark.parametrize("route", ROUTES)
def test_an_artifact_that_holds_no_result_is_refused(
    point_result, tmp_path: Path, route: str
) -> None:  # type: ignore[no-untyped-def]
    header = _header(dumps(point_result))
    with pytest.raises(TypeError, match="fitted causal result"):
        _load(route, _artifact(header, {"not": "a result"}), tmp_path)


def test_non_result_objects_are_refused(tmp_path: Path) -> None:
    """Each refusal names the call that refused."""
    with pytest.raises(TypeError, match=r"^save expects a fitted causal result; got dict$"):
        save({"not": "a result"}, tmp_path / "bad.joblib")
    assert not (tmp_path / "bad.joblib").exists()
    with pytest.raises(TypeError, match=r"^dumps expects a fitted causal result; got dict$"):
        dumps({"not": "a result"})

    path = tmp_path / "bad-load.joblib"
    joblib.dump({"not": "a result"}, path)
    with pytest.raises(TypeError, match=r"^load expects a fitted causal result; got dict$"):
        load(path)
    with pytest.raises(TypeError, match=r"^loads expects a fitted causal result; got dict$"):
        loads(path.read_bytes())


def test_a_failed_save_keeps_the_earlier_artifact(point_result, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    """The write goes to a temporary file beside the destination, which a failure removes."""
    path = point_result.save(tmp_path / "result.joblib")
    saved = path.read_bytes()
    broken = loads(saved)
    broken.estimator.outcome_learner = FunctionTransformer(_Locked())
    with pytest.raises(TypeError, match="not serializable"):
        broken.save(path)
    assert path.read_bytes() == saved
    assert [entry.name for entry in tmp_path.iterdir()] == ["result.joblib"]


def test_a_failed_destination_write_preserves_the_os_error_and_earlier_artifact(
    point_result, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:  # type: ignore[no-untyped-def]
    path = point_result.save(tmp_path / "result.joblib")
    saved = path.read_bytes()
    original_dump = serialization.cloudpickle.dump

    def fail_during_payload(value: Any, stream: Any) -> Any:
        if value is point_result:
            stream.write(b"partial payload")
            raise OSError("destination is full")
        return original_dump(value, stream)

    monkeypatch.setattr(serialization.cloudpickle, "dump", fail_during_payload)
    with pytest.raises(OSError, match="destination is full") as raised:
        point_result.save(path)
    assert raised.value.__cause__ is None
    assert path.read_bytes() == saved
    assert [entry.name for entry in tmp_path.iterdir()] == ["result.joblib"]


class _Locked:
    """A callable that pickle cannot write, by value or by reference: it holds a lock."""

    def __init__(self) -> None:
        self.lock = threading.Lock()

    def __call__(self, values: Any) -> Any:
        return values


def test_non_picklable_components_fail_at_save(point_result) -> None:  # type: ignore[no-untyped-def]
    point_result.estimator.outcome_learner = FunctionTransformer(_Locked())
    with pytest.raises(TypeError, match="not serializable"):
        dumps(point_result)


def test_a_lambda_component_is_saved_by_value(point_result) -> None:  # type: ignore[no-untyped-def]
    point_result.estimator.outcome_learner = FunctionTransformer(lambda values: values + 1)
    restored = loads(dumps(point_result))
    assert restored.estimator.outcome_learner.func(1) == 2


# ------------------------------------------------------------ derived values


#: Every class in the package that owns a ``cached_property`` and that no artifact can
#: reach, with the reason it cannot.  A class named here needs no memo filter. A class
#: that becomes reachable needs the filter rather than an entry.
_UNREACHABLE_MEMO_OWNERS = {
    "cleverly.targets.base.TargetContext": (
        "built inside the estimator's per-group estimate loop, read by the target "
        "builders, and dropped when that loop ends. Each estimate keeps the arrays it "
        "computed and not the context that computed them, which "
        "`test_no_saved_result_carries_a_value_it_derived` witnesses on a real fit."
    ),
}


def _memo_names(owner: type) -> tuple[str, ...]:
    """The attribute names a ``cached_property`` declared on ``owner`` writes."""
    return tuple(
        name
        for name, attribute in vars(owner).items()
        if isinstance(attribute, functools.cached_property)
    )


def _memo_owners() -> dict[str, type]:
    """Every shipped class that declares a ``cached_property``, keyed by import path.

    Walking the package rather than naming the classes, because a list of names passes
    the day a new one is added, which is the day the artifact written by that version is
    already wrong.
    """
    modules = [cleverly]
    for found in pkgutil.walk_packages(cleverly.__path__, "cleverly."):
        if walkable(found.name):
            modules.append(importlib.import_module(found.name))
    owners: dict[str, type] = {}
    for module in modules:
        for obj in vars(module).values():
            if not inspect.isclass(obj) or not obj.__module__.startswith("cleverly"):
                continue
            if _memo_names(obj):
                owners[f"{obj.__module__}.{obj.__qualname__}"] = obj
    return owners


def _memos_in_graph(root: Any) -> list[str]:
    """Every ``cached_property`` memo a shipped object still holds under ``root``.

    Reads the descriptors on each visited object's own class, so the answer stays true
    for a memo added after this walk was written. Only a class this package ships can
    report one, because a dependency's memo is that dependency's business and pandas
    declares several.
    """
    found: list[str] = []
    seen: set[int] = set()
    stack: list[tuple[Any, str]] = [(root, "result")]
    while stack:
        value, path = stack.pop()
        if id(value) in seen:
            continue
        seen.add(id(value))
        if value is None or isinstance(value, (str, bytes, bytearray, int, float, complex)):
            continue
        # Neither carries a fitted result, and both are deep enough to dominate the walk.
        if type(value).__module__.split(".")[0] in {"numpy", "pandas", "polars"}:
            continue
        state = getattr(value, "__dict__", None)
        if isinstance(state, dict):
            for name, item in state.items():
                if type(value).__module__.startswith("cleverly") and isinstance(
                    getattr(type(value), name, None), functools.cached_property
                ):
                    found.append(f"{path}.{name}")
                stack.append((item, f"{path}.{name}"))
        if isinstance(value, Mapping):
            for key, item in value.items():
                stack.append((item, f"{path}[{key!r}]"))
        elif isinstance(value, (list, tuple, set, frozenset)):
            for index, item in enumerate(value):
                stack.append((item, f"{path}[{index}]"))
    return found


def test_every_memo_owner_either_drops_its_memos_or_reaches_no_artifact() -> None:
    """A ``cached_property`` on a persisted class is a stale verdict waiting to be written.

    ``save`` pickles the result whole and the default protocol writes the instance
    dictionary out verbatim, so every memo a caller warmed becomes part of the file. The
    sweep is the point: naming the three properties that were wrong would pass on the day
    a fourth is added, and the artifact written that day already carries it.

    A class reaches this assertion unless ``_UNREACHABLE_MEMO_OWNERS`` says why no
    artifact can hold it. Each exemption is checked against the walk, so a renamed class
    cannot leave a silent one behind.
    """
    owners = _memo_owners()

    assert "cleverly.estimators.base.TMLEResult" in owners, "check the package walk"
    assert set(_UNREACHABLE_MEMO_OWNERS) <= set(owners), (
        "an exemption names no shipped memo owner; rename it with the class, or delete it"
    )

    for path, owner in sorted(owners.items()):
        if path in _UNREACHABLE_MEMO_OWNERS:
            continue
        names = _memo_names(owner)
        warmed = dict.fromkeys(names, "a verdict the artifact must not carry")

        written = owner.__new__(owner)
        written.__dict__.update(warmed)
        assert not set(names) & set(written.__getstate__()), (
            f"{path} writes a memo into every artifact it is saved in"
        )


def test_no_saved_result_carries_a_value_it_derived(point_result) -> None:  # type: ignore[no-untyped-def]
    """The whole result graph, warmed as a caller warms it, then round-tripped.

    ``fit``, ``summary()``, ``save()`` is the ordinary order, and it wrote
    ``score_verdict`` into the file. The facades warmed here reach the memos ff5559e
    filtered, and the walk reaches every other object the artifact holds, including the
    one ``_UNREACHABLE_MEMO_OWNERS`` claims no artifact can reach.

    The warmed count is asserted first, because a walk that finds nothing before the
    round trip would find nothing after it for the wrong reason.
    """
    point_result.summary()
    point_result.sensitivity.run_all()
    assert point_result.diagnostics.capabilities

    warmed = _memos_in_graph(point_result)
    assert "result.score_verdict" in warmed
    assert "result.sensitivity" in warmed
    assert "result.diagnostics" in warmed
    assert any(name.endswith("._capability_map") for name in warmed)

    assert _memos_in_graph(loads(dumps(point_result))) == []


def test_a_loaded_result_recomputes_the_score_verdict(point_result) -> None:  # type: ignore[no-untyped-def]
    """The verdict memo stays out of the artifact, and the loaded result computes it again.

    A same-version round trip pins the write side: ``__getstate__`` drops the memo, so the
    loaded result reaches its verdict from the stored records.
    """
    fresh = point_result.score_verdict
    assert fresh.tolerance == pytest.approx(DEFAULT_TOLERANCE)
    assert "score_verdict" in point_result.__dict__

    state = point_result.__getstate__()
    assert "score_verdict" not in state
    assert state["estimates"] is point_result.estimates

    restored = loads(dumps(point_result))
    assert "score_verdict" not in restored.__dict__
    assert restored.score_verdict.tolerance == pytest.approx(DEFAULT_TOLERANCE)
    assert restored.score_verdict.rows == fresh.rows


def test_a_loaded_result_rebuilds_the_facades_it_was_saved_with(point_result) -> None:  # type: ignore[no-untyped-def]
    """The two facades are memos as well, and a saved one is this version's object graph.

    Each facade already drops its own verdicts, so what an artifact pinned here is a
    derived object rather than a stale answer. It is dropped for the same reason and at
    the same cost: one constructor call, against a class whose shape the file cannot
    check.
    """
    assert point_result.sensitivity is point_result.sensitivity
    assert point_result.diagnostics is point_result.diagnostics

    state = point_result.__getstate__()
    assert "sensitivity" not in state
    assert "diagnostics" not in state

    restored = loads(dumps(point_result))
    assert "sensitivity" not in restored.__dict__
    assert "diagnostics" not in restored.__dict__
    assert restored.sensitivity._result is restored
    assert restored.diagnostics._result is restored
    assert restored.sensitivity.capabilities == point_result.sensitivity.capabilities
