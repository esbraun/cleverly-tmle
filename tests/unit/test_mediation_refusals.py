"""Every refusal of plan X5 3.8 that a static mediation fit can reach, each with its code."""

from __future__ import annotations

import functools
from collections.abc import Callable
from decimal import Decimal
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pytest

from cleverly import (
    ATE,
    CausalStudy,
    ControlledDirectEffect,
    InterventionalMediation,
    MediatedTreatment,
    ModelSpec,
    NaturalMediation,
    PointTreatment,
    TMLEMethod,
)
from cleverly.data.mediation_data import MediationData
from cleverly.exceptions import CapabilityError, CleverlyError, DataError
from tests.unit import _capability_sweep_support as sweep
from tests.unit._mediation_support import CellMean


def _design(**kwargs: Any) -> MediatedTreatment:
    roles: dict[str, Any] = {
        "outcome": "Y",
        "treatment": "A",
        "mediators": ("M1", "M2"),
        "adjustment": ("W",),
        "intermediate_confounder": "Z",
    }
    return MediatedTreatment(**{**roles, **kwargs})


@functools.cache
def _study(confounder: bool = True, continuous: bool = False) -> CausalStudy:
    frame = sweep._mediation_frame(confounder=confounder, continuous=continuous)
    return CausalStudy(frame, design=_design(intermediate_confounder="Z" if confounder else None))


def _code(error: CleverlyError) -> tuple[str, str | None]:
    return error.refusal.reason.value, error.refusal.roadmap


def _raises(call: Callable[[], Any], kind: type[CleverlyError]) -> tuple[str, str | None]:
    with pytest.raises(kind) as caught:
        call()
    return _code(caught.value)


def test_a_non_binary_confounder_refuses_before_any_learner() -> None:
    frame = sweep._mediation_frame()
    frame["Z"] = frame["Z"] + (frame["W"] > 1).astype(int)
    assert _raises(lambda: CausalStudy(frame, design=_design()), DataError) == (
        "implementation_gap",
        "F43",
    )


def test_natural_effects_refuse_a_confounder() -> None:
    code = _raises(lambda: _study().identify(NaturalMediation()), CapabilityError)
    assert code == ("invalid_declaration", None)


def test_ratio_scale_refuses_a_continuous_outcome() -> None:
    study = _study(continuous=True)
    code = _raises(lambda: study.identify(InterventionalMediation(scale="ratio")), CapabilityError)
    assert code == ("invalid_declaration", None)


def test_a_continuous_outcome_needs_bounds_that_hold_it() -> None:
    effect = _study(continuous=True).identify(InterventionalMediation())
    learners = sweep._mediation_learners()
    with pytest.raises(DataError, match="q_bounds"):
        effect.estimate(**learners, n_folds=2)
    with pytest.raises(DataError, match="leaves the declared bounds"):
        effect.estimate(**learners, n_folds=2, q_bounds=(-1.0, 1.0))


def _dose_frame() -> pd.DataFrame:
    """The 1,250-row continuous dose of the follow-up audit (EFA-010)."""
    rng = np.random.default_rng(119)
    x, a = rng.uniform(-1, 1, 1250), rng.uniform(0, 5, 1250)
    m = 0.25 * a + x + rng.uniform(-1, 1, 1250)
    y = 0.5 * a + 0.4 * m + x + rng.uniform(-1, 1, 1250)
    return pd.DataFrame({"x": x, "a": a, "m": m, "y": y})


_DOSE_ROLES: dict[str, Any] = {"outcome": "y", "treatment": "a", "adjustment": ("x",)}


@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_a_continuous_treatment_refuses_with_a_route_that_works(backend: str) -> None:
    frame = _dose_frame()
    native: Any = pl.from_pandas(frame) if backend == "polars" else frame
    before = frame.copy(deep=True)
    with pytest.raises(DataError) as caught:
        CausalStudy(native, design=MediatedTreatment(**_DOSE_ROLES, mediators=("m",)))
    message = str(caught.value)
    assert "needs a discrete treatment, and 'a' has 1250 distinct levels" in message
    # The keyword appears only on the design that takes it.
    assert message.count("treatment_kind") == message.count("PointTreatment(treatment_kind=") == 1
    pd.testing.assert_frame_equal(frame, before)
    CausalStudy(native, design=PointTreatment(**_DOSE_ROLES, treatment_kind="continuous"))
    # Two levels chosen by the analyst build.
    halves = frame.assign(a=(frame["a"] > 2.5).astype(int))
    CausalStudy(halves, design=MediatedTreatment(**_DOSE_ROLES, mediators=("m",)))


@pytest.mark.parametrize("kind", ["text", "decimal"])
def test_a_treatment_the_dose_design_cannot_read_is_not_sent_there(kind: str) -> None:
    codes = np.arange(1250) % 25
    values = [f"v{c:02d}" if kind == "text" else Decimal(int(c)) for c in codes]
    frame = pl.from_pandas(_dose_frame()).with_columns(pl.Series("a", values))
    with pytest.raises(DataError, match="'a' has 25 distinct levels") as caught:
        CausalStudy(frame, design=MediatedTreatment(**_DOSE_ROLES, mediators=("m",)))
    assert "PointTreatment" not in str(caught.value)
    with pytest.raises(DataError):
        CausalStudy(frame, design=PointTreatment(**_DOSE_ROLES, treatment_kind="continuous"))


def test_a_polars_object_treatment_still_builds() -> None:
    frame = _dose_frame().drop(columns="a")
    values = [int(i % 2) for i in range(1250)]
    native = pl.from_pandas(frame).with_columns(pl.Series("a", values, dtype=pl.Object))
    study = CausalStudy(native, design=MediatedTreatment(**_DOSE_ROLES, mediators=("m",)))
    np.testing.assert_array_equal(study.data.treatment, values)


@pytest.mark.parametrize("levels", [20, 1250])
@pytest.mark.parametrize("backend", ["pandas", "polars"])
def test_the_level_count_leaves_other_treatment_refusals_alone(backend: str, levels: int) -> None:
    frame = _dose_frame().assign(a=(np.arange(1250) % levels).astype(float))
    frame.loc[0, "a"] = np.nan
    native: Any = pl.from_pandas(frame, nan_to_null=False) if backend == "polars" else frame
    with pytest.raises(DataError, match="missing value") as caught:
        CausalStudy(native, design=MediatedTreatment(**_DOSE_ROLES, mediators=("m",)))
    assert "distinct levels" not in str(caught.value)
    with pytest.raises(DataError, match="not found"):
        MediationData.from_design(
            native,
            outcome="y",
            treatment="dose",
            covariates=["x"],
            mediators=["m"],
            confounder=None,
        )


def test_an_unknown_level_refuses() -> None:
    with pytest.raises(DataError, match="not a level"):
        _study().identify(InterventionalMediation(treated=5))


@pytest.mark.parametrize("role", ["missingness", "weights", "cluster", "strata"])
def test_the_undeclared_roles_refuse(role: str) -> None:
    assert _raises(lambda: _design(**{role: "W"}), CapabilityError) == (
        "implementation_gap",
        "X5",
    )


def test_the_design_and_estimand_redirect_each_other() -> None:
    point = CausalStudy(
        sweep._mediation_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",)),
    )
    for call in (
        lambda: point.identify(InterventionalMediation()),
        lambda: _study().identify(ATE()),
        lambda: _study().identify(ControlledDirectEffect(0.0)),
    ):
        assert _raises(call, CapabilityError) == ("api_redirection", None)


@pytest.mark.parametrize(
    ("overrides", "code"),
    [
        ({"fluctuation": "linear"}, ("implementation_gap", "X5")),
        ({"targeting": "one_step"}, ("implementation_gap", "X5")),
        ({"stopping": "scaled_var"}, ("implementation_gap", "X5")),
        ({"step_bound": 0.5}, ("implementation_gap", "X5")),
        ({"max_iter": 5}, ("implementation_gap", "X5")),
        ({"targeting_scheme": "fold"}, ("implementation_gap", "X5")),
        ({"cv_evaluation": True}, ("implementation_gap", "X5")),
        ({"simultaneous": True}, ("implementation_gap", "X5")),
        ({"n_bootstrap": 10}, ("inference_gap", "F2")),
        ({"nuisance_bound": 0.05}, ("invalid_declaration", None)),
    ],
)
def test_unread_method_settings_refuse_by_name(
    overrides: dict[str, Any], code: tuple[str, str | None]
) -> None:
    effect = _study().identify(InterventionalMediation())
    assert _raises(lambda: effect.planned_fits(**overrides), CleverlyError) == code


def test_repeated_splits_are_refused() -> None:
    effect = _study().identify(InterventionalMediation())
    with pytest.raises(CleverlyError) as caught:
        effect.planned_fits(repeats=3)
    assert _code(caught.value) == ("implementation_gap", "X5")
    assert "cross_fitting.repeats" in str(caught.value)


def test_keeping_the_fold_learners_is_refused_as_a_gap() -> None:
    effect = _study().identify(InterventionalMediation())
    with pytest.raises(CleverlyError) as caught:
        effect.planned_fits(keep_learners=True)
    assert caught.value.refusal.reason.value == "implementation_gap"
    assert "keep_learners is not yet available for MediationTMLE" in str(caught.value)


def test_only_tmle_is_available() -> None:
    methods = _study().identify(InterventionalMediation()).available_methods()
    available = {record.name for record in methods if record.available}
    assert available == {"tmle"}
    riesz = next(record for record in methods if record.name == "riesz_tmle")
    assert riesz.refusal.roadmap == "R2"
    assert "the Riesz engine has no adapter for" in riesz.refusal.condition
    with pytest.raises(CapabilityError):
        _study().identify(InterventionalMediation()).estimate("gcomp")


def test_the_score_tools_do_not_apply() -> None:
    effect = _study().identify(InterventionalMediation())
    for call in (lambda: effect.assess_score("W"), lambda: effect.targeting_curve("W")):
        assert _raises(call, CapabilityError) == ("invalid_declaration", None)


def test_other_fits_refuse_the_mediation_learners() -> None:
    point = CausalStudy(
        sweep._mediation_frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",)),
    )
    method = TMLEMethod(models=ModelSpec(mediated_treatment_learner=CellMean()))
    assert _raises(lambda: point.estimate(ATE(), method), CleverlyError) == (
        "invalid_declaration",
        None,
    )


def test_a_prepared_container_of_other_roles_refuses() -> None:
    data = MediationData.from_design(
        pd.DataFrame(sweep._mediation_frame()),
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1"],
        confounder=None,
    )
    with pytest.raises(DataError, match="not built for this"):
        CausalStudy(data, design=_design())


def test_a_measured_fit_reads_supported_with_the_claim_conditional_on_its_learners() -> None:
    """Plan X5 3.4: the label reads no learner, and its text states the nuisance condition."""
    from cleverly.estimators import mediation

    keywords = {
        "functional": "interventional",
        "confounder": True,
        "outcome": "binary",
        "arms": 2,
    }
    support = mediation.mediation_support(cross_fitted=True, **keywords)
    assert support.label == "supported"
    assert support.evidence == ("mediation-static",)
    assert "correctly specified nuisances" in support.reason
    assert "rate conditions of Theorem 3" in support.reason
    assert mediation.mediation_support(cross_fitted=False, **keywords).label == "experimental"
    assert mediation.mediation_support(cross_fitted=True, **{**keywords, "arms": 3}).label == (
        "experimental"
    )


def test_an_unmeasured_configuration_reads_experimental() -> None:
    """The natural effects of a continuous outcome have no registered study."""
    from cleverly.estimators import mediation

    assert ("natural", False, "continuous") not in mediation.MEDIATION_MEASURED
    support = mediation.mediation_support(
        functional="natural", confounder=False, outcome="continuous", cross_fitted=True, arms=2
    )
    assert support.label == "experimental"
    assert support.reason == (
        "No registered study measures natural mediation effects of a continuous outcome without a "
        "mediator-outcome confounder yet."
    )


#: Every measured (functional, confounder, outcome, scale), written out (X224).
_MEASURED = {
    ("interventional", True, "binary", "difference"),
    ("interventional", True, "binary", "ratio"),
    ("interventional", True, "continuous", "difference"),
    ("interventional", False, "binary", "difference"),
    ("natural", False, "binary", "difference"),
    ("incremental", True, "binary", "difference"),
    ("incremental", False, "binary", "difference"),
}


@pytest.mark.parametrize("scale", ["difference", "ratio"])
@pytest.mark.parametrize("outcome", ["binary", "continuous"])
@pytest.mark.parametrize("confounder", [True, False])
@pytest.mark.parametrize("functional", ["interventional", "natural", "incremental"])
def test_the_label_reads_the_design_the_effect_and_the_scale(
    functional: str, confounder: bool, outcome: str, scale: str
) -> None:
    """X224: law S's ratios have a confounder, so they license no ratio without one."""
    from cleverly.estimators import mediation

    support = mediation.mediation_support(
        functional=functional,
        confounder=confounder,
        outcome=outcome,
        scale=scale,
        cross_fitted=True,
        arms=2,
    )
    if (functional, confounder, outcome, scale) in _MEASURED:
        assert support.label == "supported"
        ratios = (functional, confounder, outcome, "ratio") in _MEASURED
        assert support.derives == (("risk ratio",) if ratios else ())
        return
    assert support.label == "experimental"
    assert support.evidence == ("X5",)
    design = f"{'with' if confounder else 'without'} a mediator-outcome confounder"
    assert design in support.reason
    assert ("ratio calibration row" in support.reason) == (scale == "ratio")


def test_the_support_needs_the_design() -> None:
    """A caller cannot leave the confounder out and read another design's label."""
    from cleverly.estimators import mediation

    with pytest.raises(TypeError, match="confounder"):
        mediation.mediation_support(
            functional="interventional", outcome="binary", cross_fitted=True, arms=2
        )


def test_a_cross_fitted_binary_incremental_fit_reads_supported() -> None:
    """``mediation-incremental`` measures the incremental effects of a binary outcome.

    A continuous outcome, an in-sample fit and the ratio scale (which the estimator refuses for
    incremental effects) each read experimental.
    """
    from cleverly.estimators import mediation

    keywords = {"functional": "incremental", "confounder": True, "arms": 2}
    support = mediation.mediation_support(outcome="binary", cross_fitted=True, **keywords)
    assert support.label == "supported"
    assert support.evidence == ("mediation-incremental",)
    assert "Theorem 4.1 of Hejazi et al. (2023), including its condition C4" in support.reason
    assert "Díaz" not in support.reason
    static = mediation.mediation_support(
        functional="interventional", confounder=True, outcome="binary", cross_fitted=True, arms=2
    )
    assert "Theorem 3 of Díaz et al. (2021)" in static.reason
    continuous = mediation.mediation_support(outcome="continuous", cross_fitted=True, **keywords)
    assert continuous.label == "experimental"
    assert "No registered study measures incremental mediation effects of a continuous" in (
        continuous.reason
    )
    in_sample = mediation.mediation_support(outcome="binary", cross_fitted=False, **keywords)
    assert in_sample.label == "experimental"
    assert "Theorem 4.1 of Hejazi et al. (2023) needs cross-fitting" in in_sample.reason
    ratio = mediation.mediation_support(
        outcome="binary", cross_fitted=True, scale="ratio", **keywords
    )
    assert ratio.label == "experimental"


# X162 audit minors (F3, F4, F5, F7, F8): refusals and texts the audit found missing or wrong.


def test_an_empty_adjustment_set_refuses_unless_randomized() -> None:
    with pytest.raises(DataError, match="non-empty adjustment set or randomized=True"):
        _design(adjustment=())
    assert _design(adjustment=(), randomized=True).adjustment == ()


@pytest.mark.parametrize("role", ["treatment", "outcome", "mediators", "adjustment"])
def test_a_role_name_that_is_not_a_string_refuses(role: str) -> None:
    value: Any = (0,) if role in ("mediators", "adjustment") else 0
    with pytest.raises(DataError, match="are not strings"):
        _design(**{role: value})


def test_a_treatment_given_as_a_list_still_names_one_column() -> None:
    with pytest.raises(DataError, match="takes one discrete treatment column"):
        _design(treatment=["A", "B"])


@pytest.mark.parametrize("value", [0, 1])
def test_a_binary_outcome_with_one_class_refuses_before_any_learner(value: int) -> None:
    frame = sweep._mediation_frame()
    frame["Y"] = value
    effect = CausalStudy(frame, design=_design()).identify(InterventionalMediation())
    message = f"outcome {1 - value} appears in 0"
    with pytest.raises(DataError, match=message):
        effect.planned_fits(**sweep._mediation_learners(), n_folds=2)
    with pytest.raises(DataError, match=message):
        effect.estimate(**sweep._mediation_learners(), n_folds=2)


def test_a_g_bounds_pair_with_its_own_cap_refuses(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.estimators import mediation
    from cleverly.exceptions import MethodConfigurationError

    def no_learner(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("a learner was fitted before the refusal")

    # Refused before any learner: a nuisance fit would raise AssertionError instead.
    monkeypatch.setattr(mediation, "fit_nuisances", no_learner)
    monkeypatch.setattr(mediation, "fit_incremental_pseudo", no_learner)
    effect = _study().identify(InterventionalMediation())
    learners = sweep._mediation_learners()
    with pytest.raises(MethodConfigurationError, match="Pass g_bounds as one number"):
        effect.planned_fits(**learners, n_folds=2, g_bounds=(0.001, 0.6))
    with pytest.raises(MethodConfigurationError, match="Pass g_bounds as one number"):
        effect.estimate(**learners, n_folds=2, g_bounds=(0.001, 0.6))


def test_a_three_arm_incremental_effect_refuses_as_the_table_states() -> None:
    from cleverly import IncrementalMediation
    from cleverly.interventions import Incremental

    frame = sweep._mediation_frame(arms=3, confounder=False)
    study = CausalStudy(frame, design=_design(intermediate_confounder=None))
    estimand = IncrementalMediation(interventions=(Incremental(2.0, name="up"),))
    assert _raises(lambda: study.identify(estimand), CapabilityError) == (
        "invalid_declaration",
        None,
    )


def test_the_incremental_bound_reason_names_h_and_r() -> None:
    from cleverly.estimators import mediation

    keywords = {
        "confounder": True,
        "outcome": "binary",
        "cross_fitted": True,
        "arms": 2,
        "n": 1000.0,
    }
    incremental = mediation.mediation_support(
        functional="incremental", tilt_ratio=2.0, bound=0.05, **keywords
    )
    assert incremental.label == "experimental"
    assert "given the mediators, h, and the confounder probability r are truncated" in (
        incremental.reason
    )
    assert "treatment mechanism" not in incremental.reason
    static = mediation.mediation_support(functional="interventional", bound=0.05, **keywords)
    assert "The treatment mechanism is truncated at g_bounds=0.05" in static.reason


def test_a_fold_whose_complement_holds_one_outcome_class_refuses() -> None:
    """X162-F3 edge: two rows of a class can share a fold, as the split stratifies by treatment."""
    from cleverly.estimators._mediation_nuisance import draw_folds

    frame = sweep._mediation_frame()
    frame["Y"] = 0
    frame.loc[[3, 7], "Y"] = 1
    study = CausalStudy(frame, design=_design())
    data = study.data
    assert isinstance(data, MediationData)
    seed = next(
        seed
        for seed in range(200)
        if len(set(draw_folds(data, 5, True, seed).assignment[[3, 7]])) == 1
    )
    effect = study.identify(InterventionalMediation())
    with pytest.raises(DataError, match="every row with outcome 1 falls in fold"):
        effect.planned_fits(**sweep._mediation_learners(), n_folds=5, random_state=seed)
