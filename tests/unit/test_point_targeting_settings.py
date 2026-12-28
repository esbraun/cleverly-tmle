"""Targeting and interval settings refuse by name, before any learner (X150-F1, F2, F7).

An invalid ``g_bounds``, ``q_bounds``, ``submodel_alpha`` or ``alpha`` used to surface as a
raw ``TypeError`` or ``ValueError`` that named an engine argument, and ``submodel_alpha``
only after every learner had fit.  One dominant sampling weight saturated the automatic
propensity bound at one half.  The methods table said a method fits a continuous outcome
whose default cross-fitted call refuses for want of ``q_bounds``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, ATT, CausalStudy, Inference, PointTreatment, Targeting
from cleverly.datasets import make_binary_outcome, make_linear_ate
from cleverly.estimators import TMLE
from cleverly.exceptions import DataError, MethodConfigurationError
from cleverly.utils.bounds import auto_g_bounds_saturated

FITS: list[str] = []


class _CountingClassifier(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        FITS.append("g")
        return super().fit(X, y, sample_weight=sample_weight)


class _CountingRegressor(LinearRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        FITS.append("Q")
        return super().fit(X, y, sample_weight=sample_weight)


@pytest.fixture(autouse=True)
def _reset_fits() -> None:
    FITS.clear()


def _binary_study(**design: Any) -> CausalStudy:
    frame, _ = make_binary_outcome(n=400, seed=0)
    covariates = tuple(column for column in frame.columns if column not in {"Y", "A"})
    return CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=covariates, **design),
    )


@pytest.mark.parametrize(
    ("make", "fragment"),
    [
        (lambda: Targeting(g_bounds=None), "g_bounds"),  # type: ignore[arg-type]
        (lambda: Targeting(g_bounds=(0.6, 0.4)), "g_bounds pair"),
        (lambda: Targeting(g_bounds=-0.1), "scalar g_bounds"),
        (lambda: Targeting(g_bounds="tight"), "must be 'auto'"),  # type: ignore[arg-type]
        (lambda: Targeting(submodel_alpha=0.5), "submodel_alpha"),
        (lambda: Targeting(q_bounds=(1.0, 0.0)), "q_bounds"),
        (lambda: Targeting(q_bounds=(0.0, np.inf)), "q_bounds"),
        (lambda: Inference(alpha=1.5), "alpha"),
    ],
)
def test_a_malformed_setting_refuses_at_construction_by_its_own_name(
    make: Any, fragment: str
) -> None:
    with pytest.raises(MethodConfigurationError, match=fragment):
        make()


def test_numpy_scalars_pass_the_construction_checks() -> None:
    # A value read from an array is a NumPy scalar, not a Python float.
    assert Targeting(submodel_alpha=np.float32(0.999)).submodel_alpha == np.float32(0.999)
    assert Targeting(g_bounds=np.float64(0.01)).g_bounds == 0.01
    assert Inference(alpha=np.float64(0.05)).alpha == 0.05


def test_a_cumulative_bound_pair_stays_valid_for_the_longitudinal_engines() -> None:
    # An upper bound of one is the LTMLE default; the construction check must keep it.
    assert Targeting(g_bounds=(0.01, 1.0)).g_bounds == (0.01, 1.0)


@pytest.mark.parametrize(
    ("setting", "fragment"),
    [
        ({"alpha": 0.5}, "Targeting.submodel_alpha"),
        ({"alpha_sig": 1.5}, "Inference.alpha"),
        ({"g_bounds": None}, "g_bounds"),
    ],
)
def test_the_engine_refuses_the_same_settings_at_construction(
    setting: dict[str, Any], fragment: str
) -> None:
    with pytest.raises(MethodConfigurationError, match=fragment):
        TMLE(**setting)


def test_outcomes_outside_q_bounds_refuse_with_one_type_in_preview_and_fit() -> None:
    frame, _ = make_linear_ate(n=300, seed=1)
    covariates = tuple(column for column in frame.columns if column not in {"Y", "A"})
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=covariates)
    ).identify(ATE(reference=0))
    learners = {
        "outcome_learner": _CountingRegressor(),
        "treatment_learner": _CountingClassifier(),
    }
    with pytest.raises(DataError, match="outside q_bounds"):
        effect.planned_fits("tmle", q_bounds=(0.0, 1.0))
    with pytest.raises(DataError, match="outside q_bounds"):
        effect.estimate(q_bounds=(0.0, 1.0), **learners)
    assert FITS == []


def test_the_saturation_rule_sits_where_the_automatic_bound_reaches_one_half() -> None:
    assert auto_g_bounds_saturated(2.0)
    assert auto_g_bounds_saturated(10.0)
    assert not auto_g_bounds_saturated(20.0)
    # The witness: at n = 20 the rule is below its cap, at n = 10 it is at it.
    assert 5.0 / (np.sqrt(20.0) * np.log(20.0)) < 0.5 <= 5.0 / (np.sqrt(10.0) * np.log(10.0))


@pytest.mark.parametrize("weight", [1e3, 1e5])
def test_one_dominant_weight_refuses_before_any_learner(weight: float) -> None:
    frame, _ = make_binary_outcome(n=400, seed=0)
    frame = frame.assign(w=np.where(np.arange(len(frame)) == 0, weight, 1.0))
    with pytest.raises(DataError, match="effective sample size"):
        CausalStudy(
            frame,
            design=PointTreatment(
                outcome="Y",
                treatment="A",
                adjustment=tuple(c for c in frame.columns if c not in {"Y", "A", "w"}),
                weights="w",
            ),
        ).identify(ATE(reference=0)).estimate(
            outcome_learner=_CountingClassifier(), treatment_learner=_CountingClassifier()
        )
    assert FITS == []


def test_moderate_weights_still_fit() -> None:
    frame, _ = make_binary_outcome(n=400, seed=0)
    frame = frame.assign(w=np.where(np.arange(len(frame)) == 0, 10.0, 1.0))
    result = (
        CausalStudy(
            frame,
            design=PointTreatment(
                outcome="Y",
                treatment="A",
                adjustment=tuple(c for c in frame.columns if c not in {"Y", "A", "w"}),
                weights="w",
            ),
        )
        .identify(ATE(reference=0))
        .estimate(
            outcome_learner=_CountingClassifier(),
            treatment_learner=_CountingClassifier(),
            cross_fit=False,
        )
    )
    assert np.isfinite(result.psi("ate"))


def test_an_att_fit_alone_uses_its_fixed_bound_and_still_fits() -> None:
    # The ATT reads the fixed 0.025 bound, which no effective size saturates, so the
    # saturation refusal does not apply to it.
    frame, _ = make_binary_outcome(n=400, seed=0)
    # Kish size 549^2 / (150^2 + 399), about 13: saturated for the mean family, above the
    # floor of 3 that every fit needs.
    frame = frame.assign(w=np.where(np.arange(len(frame)) == 0, 150.0, 1.0))
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=tuple(c for c in frame.columns if c not in {"Y", "A", "w"}),
            weights="w",
        ),
    )
    with pytest.raises(DataError, match="effective sample size"):
        study.identify(ATE(reference=0)).estimate(
            outcome_learner=_CountingClassifier(), treatment_learner=_CountingClassifier()
        )
    result = study.identify(ATT(reference=0)).estimate(
        outcome_learner=_CountingClassifier(),
        treatment_learner=_CountingClassifier(),
        cross_fit=False,
    )
    assert np.isfinite(result.psi("att"))


def test_an_unset_band_on_a_repeated_riesz_fit_asks_only_where_one_is_defined() -> None:
    from cleverly.methods import CrossFitting, RieszTMLEMethod

    repeated = RieszTMLEMethod(cross_fitting=CrossFitting(repeats=2)).estimator_kwargs()
    assert repeated["simultaneous"] is None
    assert RieszTMLEMethod().estimator_kwargs()["simultaneous"] is True


def test_the_methods_table_names_the_setting_a_continuous_outcome_needs() -> None:
    frame, _ = make_linear_ate(n=300, seed=1)
    covariates = tuple(column for column in frame.columns if column not in {"Y", "A"})
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=covariates)
    ).identify(ATE(reference=0))
    records = {record.name: record for record in effect.available_methods()}
    needed = "q_bounds=(lower, upper) or cross_fit=False (this turns off cross-fitting)"
    for name in ("tmle", "collaborative_tmle", "drtmle"):
        assert records[name].available
        assert records[name].only == needed
    assert f"only with {needed}" in " ".join(str(effect.available_methods().summary()).split())
    # The question's own summary lists names only, so its note names the setting.
    assert f"only with {needed}" in " ".join(str(effect.summary()).split())


def test_a_binary_outcome_needs_no_setting() -> None:
    records = {
        record.name: record
        for record in _binary_study().identify(ATE(reference=0)).available_methods()
    }
    assert records["tmle"].only is None
    assert records["drtmle"].only is None
