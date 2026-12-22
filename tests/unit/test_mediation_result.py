"""The result of a mediation fit: its estimates, contrasts, reports, plan and saved form."""

from __future__ import annotations

import functools
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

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
    report = _result().validate()
    assert report.passed
    # X162-F6: the score row counts the fit's solved scores and reads a finite worst ratio.
    item = next(row for row in report.items if row.name == "score_equations")
    scores = _result().diagnostics.score_equations().scores
    assert f"{len(scores)} score row(s)" in item.detail
    assert len(scores) > 0 and "= nan" not in item.detail


def test_the_planned_fits_count_each_fold_s_models() -> None:
    result = _result()
    plan = result.identified_effect.planned_fits(
        **sweep._mediation_learners(), n_folds=10, random_state=0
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
    assert made == 50  # ten folds, u at a' and at a*, three blocks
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


def test_derived_estimates_read_experimental_where_no_study_measures_them() -> None:
    """X162-F1: a mediation support carries no row, so ratio() and contrast() name the gap.

    The natural fit's block ratio is the number nte_rr reports, and must read as nte_rr does.
    """
    natural = sweep.fit_mediation_natural()
    by_ratio = natural.ratio("ey_med[a=1,m=1]", "ey_med[a=0,m=0]")
    assert by_ratio.psi == pytest.approx(natural["nte_rr"].psi, rel=1e-12)
    assert by_ratio.support.label == natural["nte_rr"].support.label == "experimental"
    assert "ratio calibration row" in by_ratio.support.reason

    result = _result()
    # Law S calibrates the interventional effects on the ratio scale: a block ratio stays.
    assert result.ratio("ey_med[a=1,m=1]", "ey_med[a=0,m=0]").support.label == "supported"
    odds = result.ratio("ey_med[a=1,m=1]", "ey_med[a=0,m=0]", kind="or")
    assert odds.support.label == "experimental"
    assert "odds ratio" in odds.support.reason
    mediated = result.contrast(lambda p: float(p[0] / p[1]), ("iie", "ite"))
    assert mediated.support.label == "experimental"
    assert "beyond the effects the fit reports" in mediated.support.reason

    continuous = sweep.fit_mediation_continuous_outcome()
    assert {e.support.label for e in continuous.estimates.values()} == {"supported"}
    top, bottom = sorted(
        (name for name in continuous.estimates if name.startswith("ey_med")),
        key=lambda name: -continuous[name].psi,
    )[:2]
    assert continuous[bottom].psi > 0
    assert continuous.ratio(top, bottom).support.label == "experimental"


def test_an_incremental_block_ratio_reads_experimental() -> None:
    """X162-F1: the incremental effects are measured as differences only."""
    from cleverly import CausalStudy, IncrementalMediation, MediatedTreatment
    from cleverly.interventions import Incremental

    study = CausalStudy(
        sweep._mediation_frame(),
        design=MediatedTreatment(
            outcome="Y",
            treatment="A",
            mediators=("M1", "M2"),
            adjustment=("W",),
            intermediate_confounder="Z",
        ),
    )
    result = study.identify(IncrementalMediation([Incremental(2.0)])).estimate(
        **sweep._mediation_learners(), n_folds=10, random_state=0
    )
    assert result["ey_med_ipsi[odds x2]"].support.label == "supported"
    ratio = result.ratio("ey_med_ipsi[odds x2]", "ey_med_ipsi[natural]")
    assert ratio.support.label == "experimental"


def _positivity_frame(steep: float) -> Any:
    rng = np.random.default_rng(7)
    n = 2000
    w1, w2 = rng.normal(size=n), rng.normal(size=n)
    a = rng.binomial(1, expit(-1 + steep * w1))
    z = rng.binomial(1, expit(-0.4 + a + 0.5 * w1))
    m = 0.5 * a + 0.6 * z + 0.3 * w1 + rng.normal(size=n)
    y = rng.binomial(1, expit(-0.8 + 0.5 * a + 0.4 * z + 0.5 * m + 0.3 * w2))
    return pd.DataFrame({"W1": w1, "W2": w2, "A": a, "Z": z, "M": m, "Y": y})


@pytest.mark.parametrize("estimand", ["interventional", "incremental"])
def test_a_fit_under_near_positivity_warns_and_records_it(estimand: str) -> None:
    """X162-F9: the point fit's PositivityWarning, with a no-warning control at good overlap."""
    from cleverly import CausalStudy, IncrementalMediation, MediatedTreatment
    from cleverly.exceptions import PositivityWarning
    from cleverly.interventions import Incremental

    target = (
        InterventionalMediation()
        if estimand == "interventional"
        else IncrementalMediation([Incremental(2.0)])
    )
    design = MediatedTreatment(
        outcome="Y",
        treatment="A",
        mediators=("M",),
        adjustment=("W1", "W2"),
        intermediate_confounder="Z",
    )

    def fit(steep: float) -> Any:
        return CausalStudy(_positivity_frame(steep), design=design).estimate(
            target, **sweep._mediation_learners(), n_folds=3, random_state=0
        )

    with pytest.warns(PositivityWarning, match="below the truncation bound"):
        result = fit(4.0)
    assert any(w.category == "PositivityWarning" for w in result.fit_warnings)
    with warnings.catch_warnings():
        warnings.simplefilter("error", PositivityWarning)
        quiet = fit(0.4)
    assert not quiet.fit_warnings


def _nuisance_view(*, g: float = 0.5, h: float = 0.5, r: float | None = 0.5) -> Any:
    """A hand-built nuisance view: 100 rows, 20 of which carry the given value at level 1."""
    from types import SimpleNamespace

    def column(value: float) -> Any:
        out = np.full((100, 2), 0.5)
        out[:20, 1] = value
        return out

    oof = SimpleNamespace(g=column(g), h=column(h), r=None if r is None else column(r))
    model = SimpleNamespace(r=None if r is None else object())
    return SimpleNamespace(oof=oof, models=(model,))


@pytest.mark.parametrize(
    ("values", "incremental", "named"),
    [
        ({"g": 0.001}, False, "for g"),
        ({"g": 0.001}, True, None),  # an incremental fit does not truncate g
        ({"h": 0.001}, True, "for h"),
        ({"r": 0.001}, False, "for r"),
        ({"r": 0.999}, True, "for r"),  # the upper tail of r is the lower tail of 1 - r
        ({"r": None}, False, None),
        ({}, False, None),
    ],
)
def test_the_positivity_warning_reads_each_component(
    values: dict[str, Any], incremental: bool, named: str | None
) -> None:
    """X162-F9 witness: each of g, h, r and 1 - r trips the warning alone."""
    from cleverly.estimators.mediation import warn_positivity
    from cleverly.exceptions import PositivityWarning

    nuisance = _nuisance_view(**values)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        warn_positivity(nuisance, 0.01, (0, 1), incremental=incremental)
    messages = [str(w.message) for w in caught if issubclass(w.category, PositivityWarning)]
    if named is None:
        assert not messages
    else:
        assert len(messages) == 1 and f"20.0% {named}" in messages[0]
