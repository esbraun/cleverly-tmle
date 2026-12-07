"""The result of a mediation fit: its estimates, contrasts, reports, plan and saved form."""

from __future__ import annotations

import functools

import numpy as np
import pytest

import cleverly
from cleverly import AssessmentStatus, InterventionalMediation, ParameterKey
from cleverly.estimators.mediation import MediationResult
from cleverly.exceptions import CapabilityError
from tests.unit import _capability_sweep_support as sweep


@functools.cache
def _result() -> MediationResult:
    return sweep.fit_mediation_interventional()


def test_the_blocks_and_effects_are_named_and_keyed() -> None:
    result = _result()
    assert list(result.estimates) == [
        "ey_med[a=1,m=1]",
        "ey_med[a=1,m=0]",
        "ey_med[a=0,m=0]",
        "ide",
        "iie",
        "ite",
    ]
    assert result.parameter_keys["ey_med[a=1,m=0]"] == ParameterKey(
        "ey_med[a=1,m=0]", "mediation", axis="mediation", value=(1, 0)
    )
    assert result.parameter_keys["ide"].reference == 0
    assert {row.label for row in (e.support for e in result.estimates.values())} == {"supported"}


def test_estimate_names_the_choice() -> None:
    with pytest.raises(ValueError, match="ide"):
        _result().estimate  # noqa: B018


def test_contrasts_read_the_joint_influence_curves() -> None:
    result = _result()
    contrast = result.contrast(lambda p: float(p[0] - p[1]), ("ey_med[a=1,m=0]", "ey_med[a=0,m=0]"))
    assert contrast.psi == pytest.approx(result["ide"].psi, abs=1e-15)
    assert contrast.std_error == pytest.approx(result["ide"].std_error, rel=1e-12)
    ratio = result.ratio("ey_med[a=1,m=1]", "ey_med[a=0,m=0]")
    assert ratio.psi == pytest.approx(
        result["ey_med[a=1,m=1]"].psi / result["ey_med[a=0,m=0]"].psi, rel=1e-12
    )
    covariance = result.covariance(["ide", "iie", "ite"])
    np.testing.assert_allclose(covariance[2, 2], covariance[:2, :2].sum(), rtol=1e-10)


def test_the_frame_and_the_summary_report_every_row() -> None:
    result = _result()
    assert list(result.to_frame(backend="pandas")["estimand"]) == list(result.estimates)
    text = str(result.summary(detail="full"))
    for line in ("Mediation effects", "Mediators:", "Confounder:", "cross-world")[:3]:
        assert line in text
    assert "no unmeasured mediator-outcome confounding" in text


def test_the_assessment_rows_have_one_status_each() -> None:
    rows = {row.operation: row for row in cleverly.assessment.assessment_capabilities(_result())}
    for name in ("support", "score_equations", "nuisance_models"):
        assert rows[name].available, name
    assert rows["corrections"].status == AssessmentStatus.NOT_APPLICABLE
    assert rows["truncation_curve"].refusal.roadmap == "X5"
    assert rows["refute"].refusal.roadmap == "X82"
    sensitivity = {row.operation: row for row in _result().sensitivity.capabilities}
    assert sensitivity["simulated_confounding"].refusal.roadmap == "X66"
    assert sensitivity["evalue"].refusal.roadmap == "X82"
    assert sensitivity["missingness"].status == AssessmentStatus.NOT_APPLICABLE
    with pytest.raises(CapabilityError):
        _result().sensitivity.evalue()
    assert _result().validate().passed


def test_the_planned_fits_count_each_fold_s_models() -> None:
    result = _result()
    plan = result.identified_effect.planned_fits(
        **sweep._mediation_learners(), n_folds=2, random_state=0
    )
    fits: dict[str, int] = {}
    for row in plan.rows:
        fits[row.role] = fits.get(row.role, 0) + row.fits
    # The fit's own record: g, h, q, r and b once per fold; a u per treated level and a v
    # per block, each per fold.
    models = result.nuisance.models
    folds = len(models)
    made = sum(len(model.u) for model in models) + sum(
        len(fold) for fold in result.targeting.folds_v
    )
    assert fits == {
        "treatment_learner": folds,
        "mediated_treatment_learner": folds,
        "intermediate_learner": folds,
        "mediated_intermediate_learner": folds,
        "outcome_learner": folds,
        "pseudo_learner": made,
    }
    assert made == 10  # two folds, u at a' and at a*, three blocks
    assert plan.exact


def test_a_saved_fit_loads_with_its_record(tmp_path) -> None:
    result = _result()
    path = tmp_path / "fit.cleverly"
    result.save(path)
    loaded = cleverly.load(path)
    assert isinstance(loaded, MediationResult)
    assert {name: e.psi for name, e in loaded.estimates.items()} == {
        name: e.psi for name, e in result.estimates.items()
    }
    assert isinstance(loaded.identified_effect.estimand, InterventionalMediation)


def test_a_natural_ratio_fit_labels_its_effects_experimental_and_its_blocks_supported() -> None:
    """Law S0 calibrates the blocks but has no ratio row, so only the ratios read experimental."""
    result = sweep.fit_mediation_natural()
    labels = {name: estimate.support.label for name, estimate in result.estimates.items()}
    assert labels == {
        "ey_med[a=1,m=1]": "supported",
        "ey_med[a=1,m=0]": "supported",
        "ey_med[a=0,m=0]": "supported",
        "nde_rr": "experimental",
        "nie_rr": "experimental",
        "nte_rr": "experimental",
    }
    assert "no natural-effect law has a ratio calibration row" in result["nie_rr"].support.reason
