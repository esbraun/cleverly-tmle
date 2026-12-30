"""Typed study, identification, capability, and configuration contracts."""

import dataclasses
import inspect
import pickle
import re
import warnings
from dataclasses import FrozenInstanceError
from typing import Any

import numpy as np
import pandas as pd
import pytest
import sklearn.linear_model

import cleverly
from cleverly import (
    ATC,
    ATE,
    ATT,
    CapabilityError,
    CausalStudy,
    CleverlyError,
    ControlledDirectEffect,
    CounterfactualMean,
    CrossFitting,
    DataError,
    DRTMLEMethod,
    LongitudinalTreatment,
    MethodConfigurationError,
    ModelSpec,
    ModifiedTreatmentPolicy,
    MSMProjection,
    NaturalCourseMean,
    OddsRatio,
    PointTreatment,
    PopulationAttributableFraction,
    PopulationAttributableRisk,
    RegimeContrast,
    RegimeMean,
    RiskRatio,
    Runtime,
    TMLEMethod,
)
from cleverly._summary import vocabulary
from cleverly.data import CausalData
from cleverly.data.validate import RANDOMIZED_INTERCEPT
from cleverly.datasets import (
    make_binary_outcome,
    make_linear_ate,
    make_longitudinal,
    make_multi_arm,
    make_shift_dose,
)
from cleverly.estimators import TMLE
from cleverly.exceptions import PositivityWarning, RefusalReason
from cleverly.inference.multiplier import DEFAULT_BAND_SCALE, DEFAULT_KIND, DEFAULT_N_REPLICATES
from cleverly.inference.results import reported_status
from cleverly.interventions import Incremental, Shift, Stochastic
from cleverly.longitudinal import LTMLE, LongitudinalData
from cleverly.methods import SHORTCUTS, SURVIVAL_DRIFT_MAX_ITER
from cleverly.msm import MSM
from cleverly.study import (
    _ARM_STATEMENTS,
    _LONGITUDINAL_IDENTIFICATION,
    BackdoorMeanContrast,
    IncrementalEffect,
    IncrementalMean,
    _arm_scope,
    _matches_registered_point_identification,
    _point_identification,
)
from cleverly.targets import TARGETS
from cleverly.targets.base import (
    INTERMEDIATE_MECHANISM,
    MISSINGNESS_MECHANISM,
    POINT_NUISANCES,
)
from cleverly.targets.builtin import (
    BUILTIN_TARGETS,
    DR_DESIGN_CONDITIONAL_CLAUSE,
    DR_MECHANISM_HEAD,
    INTERMEDIATE_CAVEAT_PREFIX,
    MISSINGNESS_CAVEAT_PREFIX,
    TWO_ARM_POSITIVITY_PREFIX,
)
from tests import discrete_law_cde, discrete_law_mar
from tests.conftest import (
    FAST_KWARGS,
    IN_SAMPLE,
    OracleDirectOutcome,
    OracleIntermediate,
    OracleMissingness,
    OracleOutcome,
    OracleTreatment,
)
from tests.unit._functional_tampering import DESIGN_BOUND_FIELDS, DESIGN_FREE_FIELDS
from tests.unit._natural_course_support import NeverFit


def _study() -> CausalStudy:
    frame, _ = make_linear_ate(n=120, seed=19)
    return CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3", "W4"),
        ),
    )


def _fitted_nuisance_names(result: Any) -> tuple[str, ...]:
    """Map fitted point-treatment artifacts to the public identification vocabulary."""
    nuisance = result.nuisance
    names = ["outcome_regression", "treatment_mechanism"]
    if nuisance.intermediate is not None:
        names.append("intermediate_mechanism")
    if nuisance.missingness is not None:
        names.append("missingness_mechanism")
    return tuple(names)


def test_the_design_is_immutable_and_requires_an_identification_declaration() -> None:
    design = _study().design
    assert design.adjustment == ("W1", "W2", "W3", "W4")
    with pytest.raises(FrozenInstanceError):
        design.outcome = "changed"  # type: ignore[misc]
    with pytest.raises(ValueError, match="non-empty adjustment set"):
        PointTreatment(outcome="Y", treatment="A")


def test_a_bare_string_names_one_column_in_every_list_role() -> None:
    """``tuple("W1")`` would split the name into characters (X147-F7)."""
    design = PointTreatment(
        outcome="Y", treatment="A", adjustment="W1", strata="W1", treatment_adjustment="W1"
    )
    assert design.adjustment == ("W1",)
    assert design.strata == ("W1",)
    assert design.treatment_adjustment == ("W1",)
    assert cleverly.MediatedTreatment(
        outcome="Y", treatment="A", mediators="M", adjustment="W1"
    ).adjustment == ("W1",)
    assert cleverly.LongitudinalTreatment(
        outcome="Y", treatment=("A1", "A2"), baseline="W1"
    ).baseline == ("W1",)
    assert cleverly.TimeToEvent(
        time="t", event="e", treatment="A", baseline="W1", grid=(1, 2)
    ).baseline == ("W1",)


@pytest.mark.parametrize(
    "fields",
    [
        {"treatment": 0, "adjustment": ("W1",)},
        {"treatment": "A", "adjustment": (0, 1)},
        {"treatment": ("A", 1), "adjustment": ("W1",)},
    ],
    ids=["treatment", "adjustment", "vector-treatment"],
)
def test_an_integer_column_label_is_refused_with_the_rename(fields: dict[str, Any]) -> None:
    """A frame built as ``pd.DataFrame(array)`` has integer labels (X147-F5)."""
    with pytest.raises(DataError, match=r"not strings.*astype\(str\)"):
        PointTreatment(outcome="Y", **fields)


def _unused_label_frame(*labels: Any) -> pd.DataFrame:
    rng = np.random.default_rng(669)
    frame = pd.DataFrame(
        {"x": rng.normal(size=100), "a": rng.integers(2, size=100), "y": rng.integers(2, size=100)}
    )
    extra = pd.DataFrame({i: np.arange(100.0) + 1000 * i for i in range(len(labels))})
    extra.columns = pd.Index(labels, dtype=object)
    return pd.concat([frame, extra], axis=1)


_UNUSED_LABEL_DESIGN = PointTreatment(outcome="y", treatment="a", adjustment=("x",))


@pytest.mark.parametrize("labels", [(1,), (("p", 1),), (7, "7"), ("7", 7)], ids=repr)
def test_an_unused_column_may_carry_any_label(labels: tuple[Any, ...]) -> None:
    """Only a role needs a string name; an unused column is kept as it is (EFA-011)."""
    frame = _unused_label_frame(*labels)
    before = frame.copy(deep=True)
    study = CausalStudy(frame, design=_UNUSED_LABEL_DESIGN)
    plain = CausalStudy(frame[["x", "a", "y"]], design=_UNUSED_LABEL_DESIGN)
    np.testing.assert_array_equal(study.data.covariates, plain.data.covariates)
    np.testing.assert_array_equal(study.data.outcome, plain.data.outcome)
    kept = study._source
    assert list(kept.columns) == list(labels)
    for position, label in enumerate(labels):
        np.testing.assert_array_equal(kept[label], np.arange(100.0) + 1000 * position)
    pd.testing.assert_frame_equal(frame, before)
    # A role label is still refused, and the refusal leaves the frame alone.
    with pytest.raises(DataError, match="not strings"):
        PointTreatment(outcome="y", treatment="a", adjustment=(labels[0], 1))
    with pytest.raises(DataError, match="not strings"):
        CausalData.from_frame(frame, outcome="y", treatment="a")
    pd.testing.assert_frame_equal(frame, before)


def test_a_score_is_named_by_a_string() -> None:
    """narwhals reads an integer key as a row, so a score column needs a string name."""
    from cleverly import ConditionalContrast
    from cleverly.bases import Modifiers

    frame = _unused_label_frame(7, "7", ("p", 1))
    effect = CausalStudy(frame, design=_UNUSED_LABEL_DESIGN).identify(
        ConditionalContrast(Modifiers(["x"]))
    )
    np.testing.assert_array_equal(
        effect._external_score("7", ["x"], "external"), np.arange(100.0) + 1000
    )
    for label in (7, ("p", 1)):
        for call in (effect.assess_score, effect.targeting_curve):
            with pytest.raises(DataError, match="not strings") as caught:
                call(label, computed_from=["x"], score_kind="external")
            assert repr(label) in str(caught.value)


def test_the_study_cannot_be_pointed_at_a_design_it_did_not_prepare() -> None:
    """Freezing the design is not enough while the study can be handed a different one.

    ``_data`` is prepared once, at construction, from the design's column roles; ``identify``
    is the only reader of ``design``.  So a study whose ``design`` had been rebound would
    report an outcome column and adjustment set that no fitted number came from, and nothing
    downstream compares the two.
    """
    study = _study()
    other = PointTreatment(outcome="W1", treatment="A", adjustment=("W2", "W3"))
    with pytest.raises(AttributeError):
        study.design = other  # type: ignore[misc]
    assert study.design.outcome == "Y"


class TestAPreparedContainerIsReconciledWithTheDesign:
    """Handing the study a built container used to adopt it without a single check.

    ``prepare`` returned any ``CausalData``/``LongitudinalData`` unchanged, so every role on
    the design became a claim nothing had verified. The design is what
    ``IdentifiedEffect.functional`` records and ``summary()`` prints, so a design naming an
    adjustment set the container never adjusted for reported that set as identification --
    and this PR then persisted it. It is the data-construction half of the hazard
    ``test_the_study_cannot_be_pointed_at_a_design_it_did_not_prepare`` argues for rebinding.
    """

    @staticmethod
    def _prepared():  # type: ignore[no-untyped-def]
        frame, _ = make_linear_ate(n=120, seed=19)
        return frame, CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=("W1", "W2", "W3")
        )

    def test_a_matching_container_is_accepted_and_reported_truthfully(self) -> None:
        _, data = self._prepared()
        design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
        effect = CausalStudy(data, design=design).identify(ATE())
        assert effect.functional.adjustment == ("W1", "W2", "W3")
        assert "W1" in effect.summary()

    @pytest.mark.parametrize(
        ("design", "reason"),
        [
            (
                PointTreatment(outcome="Y", treatment="A", adjustment=("Z1",)),
                "adjusts for",
            ),
            (
                PointTreatment(outcome="W1", treatment="A", adjustment=("W1", "W2", "W3")),
                "outcome=",
            ),
            (
                PointTreatment(outcome="Y", treatment="W1", adjustment=("W1", "W2", "W3")),
                "treatment=",
            ),
            (
                PointTreatment(
                    outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"), cluster="G"
                ),
                "cluster=",
            ),
            (
                PointTreatment(
                    outcome="Y",
                    treatment="A",
                    adjustment=("W1", "W2", "W3"),
                    treatment_kind="continuous",
                ),
                "treatment_kind=",
            ),
            (
                PointTreatment(
                    outcome="Y",
                    treatment="A",
                    adjustment=("W1", "W2", "W3"),
                    outcome_family="binomial",
                ),
                "outcome_family=",
            ),
        ],
    )
    def test_every_role_the_design_states_is_checked(self, design, reason) -> None:  # type: ignore[no-untyped-def]
        _, data = self._prepared()
        with pytest.raises(DataError, match=reason):
            CausalStudy(data, design=design)

    def test_an_adjustment_set_survives_encoding_and_dropping(self) -> None:
        """``covariate_names`` is post-encoding, so the comparison uses the named columns.

        A categorical adjustment variable becomes several generated columns and a degenerate
        one is dropped outright, so comparing the stored names to the declaration directly
        would reject the very containers this check exists to accept.
        """
        frame, _ = make_linear_ate(n=120, seed=23)
        frame = frame.assign(G=pd.Categorical(np.where(frame["W1"] > 0, "high", "low")), C=1.0)
        data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=("W1", "G", "C"))
        assert data.dropped_covariates == ("C",)
        assert set(data.covariate_names) != {"W1", "G", "C"}
        design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "G", "C"))
        assert CausalStudy(data, design=design).data is data

    def test_a_longitudinal_container_is_reconciled_node_by_node(self) -> None:
        frame, _ = make_longitudinal(n=100, seed=11)
        columns = {
            "outcome": "Y",
            "treatment": ("A1", "A2"),
            "baseline": ("W1", "W2"),
            "time_varying": ((), ("L2",)),
            "censoring": ("C1", "C2"),
        }
        data = LongitudinalData.from_frame(frame, **columns)
        assert CausalStudy(data, design=LongitudinalTreatment(**columns)).data is data
        for role, changed in (
            ("baseline", {"baseline": ("W1",)}),
            ("outcome event nodes", {"outcome": ("Y1", "Y2")}),
            ("censoring", {"censoring": None}),
            ("time_varying", {"time_varying": (("L2",), ())}),
        ):
            with pytest.raises(DataError, match=role):
                CausalStudy(data, design=LongitudinalTreatment(**{**columns, **changed}))


def test_the_reserved_intercept_column_survives_the_constant_sweep() -> None:
    """One name, two packages, and only one thing standing between them and a bug.

    ``PointTreatment(randomized=True, adjustment=())`` is a claim of *no* adjustment, and the
    reserved constant column is what keeps the design well formed for learners that fit their
    own intercept. ``check_covariates`` drops constant columns, so the exemption keyed on that
    name is the only reason the column survives. If the two ends disagree on the name, the
    column is dropped and the fit has no covariates.
    """
    frame, _ = make_linear_ate(n=120, seed=29)
    study = CausalStudy(
        frame[["Y", "A"]], design=PointTreatment(outcome="Y", treatment="A", randomized=True)
    )
    assert study.data.covariate_names == (RANDOMIZED_INTERCEPT,)
    assert study.data.dropped_covariates == ()
    result = study.estimate(
        ATE(),
        outcome_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        **IN_SAMPLE,
    )
    assert np.isfinite(result.psi("ate"))
    # The design still says what it claimed: no adjustment variables at all.
    assert result.identified_effect.functional.adjustment == ()


def test_identification_is_inspectable_before_estimation() -> None:
    effect = _study().identify(ATE())
    assert effect.functional.adjustment == ("W1", "W2", "W3", "W4")
    assert effect.functional.treatment_levels == (0, 1)
    assert effect.identification.required_nuisances == (
        "outcome_regression",
        "treatment_mechanism",
    )
    full = effect.summary(detail="full")
    lines = full.section(vocabulary.SECTION_ASSUMPTIONS).lines
    assert "E_W[E(Y | A=a, W)" in lines[0]
    assert "- no unmeasured confounding: Y^a is independent of A given W" in lines
    # The design-bound sentence, not the registry's binary template.  ``"0" in summary``
    # held at the old truth too -- ``positivity: 0 < P(A = 1 | W) < 1`` contains both
    # digits -- so it could not tell the two apart.
    assert (
        "- positivity: P(A = a | W) > 0 almost surely for every supported treatment "
        "level a in [0, 1]" in lines
    )
    assert "0 < P(A = 1 | W) < 1" not in full
    # The models a fit needs are a program's record, not a line of the summary.
    assert "nuisance" not in full.lower()

    result = effect.estimate(**FAST_KWARGS, **IN_SAMPLE)
    assert _fitted_nuisance_names(result) == effect.identification.required_nuisances


def test_multi_arm_identification_names_every_level_and_fitted_mechanism() -> None:
    frame, _ = make_multi_arm(n=180, seed=17)
    effect = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    ).identify(ATE(reference="low"))

    assert effect.functional.treatment_levels == ("high", "low", "medium")
    summary = effect.summary(detail="full")
    assert dict(summary.header)[vocabulary.TREATMENT] == "A (levels high, low, medium)"
    lines = summary.section(vocabulary.SECTION_ASSUMPTIONS).lines
    for level in effect.functional.treatment_levels:
        assert repr(level) in lines[-1]
    assert "P(A = 1 | W)" not in summary
    assert "both counterfactual means" not in summary

    result = effect.estimate(**FAST_KWARGS, **IN_SAMPLE)
    assert result.nuisance.propensity.values.shape == (len(frame), 3)
    assert _fitted_nuisance_names(result) == effect.identification.required_nuisances


def test_missing_outcome_identification_matches_the_observed_data_fit() -> None:
    law = discrete_law_mar.DiscreteLaw()
    effect = CausalStudy(
        discrete_law_mar.frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",), missingness="Delta"),
    ).identify(ATE())

    assert effect.functional.missingness == "Delta"
    assert "E_W[E(Y | A=a, Delta=1, W)]" in effect.functional.expression
    assert any("missingness at random" in item for item in effect.identification.assumptions)
    assert any("response positivity" in item for item in effect.identification.assumptions)
    assert effect.identification.required_nuisances == (
        "outcome_regression",
        "treatment_mechanism",
        "missingness_mechanism",
    )
    names = [row[0].text for row in effect.summary().tables[0].rows]
    assert "outcome missing at random" in names
    assert "chance of a recorded outcome" in names

    result = effect.estimate(
        outcome_learner=OracleOutcome(law),
        treatment_learner=OracleTreatment(law),
        missingness_learner=OracleMissingness(law),
        cross_fit=False,
        simultaneous=False,
        random_state=0,
    )
    assert result.nuisance.missingness is not None
    assert result.nuisance.missingness.shape == (result.data.n, 2)
    assert _fitted_nuisance_names(result) == effect.identification.required_nuisances


@pytest.mark.parametrize("level", [0.0, 1.0])
def test_cde_identification_matches_each_fitted_score_factor(level: float) -> None:
    law = discrete_law_cde.DiscreteLaw()
    effect = CausalStudy(
        discrete_law_cde.frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            missingness="Delta",
            intermediate="Z",
        ),
    ).identify(ControlledDirectEffect(intermediate=level))

    assert effect.functional.intermediate == level
    assert effect.functional.intermediate_name == "Z"
    assert f"Z={level:g}" in effect.functional.expression
    assert "Delta=1" in effect.functional.expression
    assumptions = effect.identification.assumptions
    assert any("unmeasured treatment confounding" in item for item in assumptions)
    assert any("unmeasured intermediate confounding" in item for item in assumptions)
    assert any(f"intermediate positivity at Z = {level:g}" in item for item in assumptions)
    assert any("missingness at random" in item for item in assumptions)
    assert any("response positivity" in item for item in assumptions)
    assert any("observation-mechanism restriction" in item for item in assumptions)
    assert effect.identification.required_nuisances == (
        "outcome_regression",
        "treatment_mechanism",
        "intermediate_mechanism",
        "missingness_mechanism",
    )

    result = effect.estimate(
        outcome_learner=OracleDirectOutcome(law),
        treatment_learner=OracleTreatment(law),
        missingness_learner=OracleMissingness(law),
        intermediate_learner=OracleIntermediate(law),
        cross_fit=False,
        simultaneous=False,
        random_state=0,
    )
    assert result.nuisance.intermediate_density(level, 0.0) is not None
    assert _fitted_nuisance_names(result) == effect.identification.required_nuisances


def test_identification_functional_metadata_survives_pickle() -> None:
    effect = _study().identify(ATE())
    restored = pickle.loads(pickle.dumps(effect.functional))
    assert restored == effect.functional
    assert restored.expression == effect.functional.expression


def test_design_bound_identification_provenance_requires_the_complete_record() -> None:
    effect = _study().identify(ATE())
    assert effect._study is not None
    registered = TARGETS["ate"].identification
    assert _matches_registered_point_identification(
        effect.identification, registered, effect, effect._study.data, effect.functional.axis
    )
    # A fresh functional declares its support, so swapping its dynamic record for the
    # generic registry template is refused.
    assert not _matches_registered_point_identification(
        registered, registered, effect, effect._study.data, effect.functional.axis
    )

    altered_assumptions = dataclasses.replace(
        effect.identification, assumptions=("same citations, different claim",)
    )
    altered_nuisances = dataclasses.replace(
        effect.identification, required_nuisances=("outcome_regression",)
    )
    altered_restrictions = dataclasses.replace(
        effect.identification, model_restrictions=("a restriction the design does not declare",)
    )
    for altered in (altered_assumptions, altered_nuisances, altered_restrictions):
        assert altered.references == registered.references
        assert not _matches_registered_point_identification(
            altered, registered, effect, effect._study.data, effect.functional.axis
        )


def test_an_empty_model_restriction_prints_nothing() -> None:
    effect = _study().identify(ATE())
    assert effect.identification.model_restrictions == ()
    assert "restriction" not in effect.summary(detail="full")
    assert "model_restriction" not in effect.summary().note_codes


def test_a_model_restriction_prints_after_the_assumptions() -> None:
    effect = _study().identify(ATE())
    restricted = dataclasses.replace(
        effect,
        identification=dataclasses.replace(
            effect.identification,
            model_restrictions=("restriction one", "restriction two"),
        ),
    )
    summary = restricted.summary(detail="full")
    assert "model_restriction" in summary.note_codes
    lines = summary.section(vocabulary.SECTION_ASSUMPTIONS).lines
    assert lines[-2:] == (
        "- model restriction: restriction one",
        "- model restriction: restriction two",
    )
    statements = [f"- {item}" for item in effect.identification.assumptions]
    assert all(lines.index(item) < len(lines) - 2 for item in statements)


def test_a_result_prints_the_model_restrictions_of_its_identification() -> None:
    law = discrete_law_mar.DiscreteLaw()
    effect = CausalStudy(
        discrete_law_mar.frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",), missingness="Delta"),
    ).identify(ATE())
    restricted = dataclasses.replace(
        effect,
        identification=dataclasses.replace(
            effect.identification, model_restrictions=("restriction one",)
        ),
    )
    kwargs: dict[str, Any] = {
        "outcome_learner": OracleOutcome(law),
        "treatment_learner": OracleTreatment(law),
        "missingness_learner": OracleMissingness(law),
        "cross_fit": False,
        "simultaneous": False,
        "random_state": 0,
    }
    plain = effect.estimate(**kwargs).summary(detail="full").section("Assumptions").lines
    shown = restricted.estimate(**kwargs).summary(detail="full").section("Assumptions").lines
    assert not any("restriction" in line for line in plain)
    # The restriction follows the identification assumptions it narrows.
    last = max(shown.index(f"- {item}") for item in effect.identification.assumptions)
    assert shown.index("- model restriction: restriction one") > last


def test_a_cde_mar_record_with_stale_assumptions_is_refused() -> None:
    """A record whose missingness assumption omits the intermediate is not this design's."""
    cde = CausalStudy(
        discrete_law_cde.frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            missingness="Delta",
            intermediate="Z",
        ),
    ).identify(ControlledDirectEffect(intermediate=0.0))
    assert cde._study is not None
    cde_registered = TARGETS["ate"].identification
    assert _matches_registered_point_identification(
        cde.identification, cde_registered, cde, cde._study.data, cde.functional.axis
    )
    stale_assumptions = tuple(
        item.replace("given (A, Z, W)", "given (A, W)")
        if item.startswith("missingness at random")
        else item
        for item in cde.identification.assumptions
    )
    assert stale_assumptions != cde.identification.assumptions
    stale = dataclasses.replace(
        cde,
        identification=dataclasses.replace(cde.identification, assumptions=stale_assumptions),
    )
    assert not _matches_registered_point_identification(
        stale.identification,
        cde_registered,
        stale,
        cde._study.data,
        stale.functional.axis,
    )


#: One row per arm-indexed target: the estimand that selects it, the functional the record
#: prints, and the positivity sentence the design binds to it.  ``None`` in the positivity
#: column means the target states no positivity assumption at all.
#:
#: The rows are the completeness gate as well as the assertions.
#: ``test_the_estimand_table_covers_every_registered_arm_target`` compares the keys with
#: the registry, so registering an arm target without deciding what it prints fails here
#: rather than printing the counterfactual mean's functional under the new name.
ARM_ESTIMAND_TABLE: tuple[tuple[str, Any, str, str | None], ...] = (
    (
        "ate",
        ATE(),
        "E_W[E(Y | A=a, W)] - E_W[E(Y | A=0, W)] for a in [1]",
        "positivity: P(A = a | W) > 0 almost surely for every supported treatment level a in [0, 1]",
    ),
    (
        "att",
        ATT(),
        "E_{W | A=a}[E(Y | A=a, W) - E(Y | A=0, W)] for a in [1]",
        "positivity for the reference arm within each comparison population: "
        "P(A = 0 | W) > 0 wherever P(A = a | W) > 0, for every comparison arm a",
    ),
    (
        "atc",
        ATC(),
        "E_{W | A=0}[E(Y | A=a, W) - E(Y | A=0, W)] for a in [1]",
        "positivity for each comparison arm within the reference population: "
        "P(A = a | W) > 0 wherever P(A = 0 | W) > 0, for every comparison arm a",
    ),
    (
        "ey",
        CounterfactualMean(),
        "E_W[E(Y | A=a, W)] for a in [0, 1]",
        "positivity: P(A = a | W) > 0 almost surely for every supported treatment level a in [0, 1]",
    ),
    (
        "ey1",
        CounterfactualMean(treatment=1),
        "E_W[E(Y | A=1, W)]",
        "positivity for the evaluated arm: P(A = 1 | W) > 0 almost surely",
    ),
    (
        "ey0",
        CounterfactualMean(treatment=0),
        "E_W[E(Y | A=0, W)]",
        "positivity for the evaluated arm: P(A = 0 | W) > 0 almost surely",
    ),
    (
        "ey_obs",
        NaturalCourseMean(),
        "E(Y) under the observed treatment course",
        None,
    ),
    (
        "par",
        PopulationAttributableRisk(),
        "E(Y) - E_W[E(Y | A=0, W)]",
        "positivity for the reference intervention: P(A = 0 | W) > 0 almost surely",
    ),
    (
        "paf",
        PopulationAttributableFraction(),
        "1 - E_W[E(Y | A=0, W)] / E(Y)",
        "positivity for the reference intervention: P(A = 0 | W) > 0 almost surely",
    ),
    (
        "rr",
        RiskRatio(),
        "E_W[E(Y | A=a, W)] / E_W[E(Y | A=0, W)] for a in [1]",
        "positivity: P(A = a | W) > 0 almost surely for every supported treatment level a in [0, 1]",
    ),
    (
        "or",
        OddsRatio(),
        "(E_W[E(Y | A=a, W)] / (1 - E_W[E(Y | A=a, W)])) / "
        "(E_W[E(Y | A=0, W)] / (1 - E_W[E(Y | A=0, W)])) for a in [1]",
        "positivity: P(A = a | W) > 0 almost surely for every supported treatment level a in [0, 1]",
    ),
)


@pytest.mark.parametrize(
    ("estimand", "expression", "positivity"),
    [row[1:] for row in ARM_ESTIMAND_TABLE],
    ids=[row[0] for row in ARM_ESTIMAND_TABLE],
)
def test_arm_functionals_and_positivity_are_target_specific(
    estimand: Any, expression: str, positivity: str | None
) -> None:
    """Each arm-indexed target prints its own functional and its own treatment support."""
    effect = _study().identify(estimand)
    assert effect.functional.expression == expression
    assumptions = effect.identification.assumptions
    stated = [item for item in assumptions if "positivity" in item]
    if positivity is None:
        assert stated == []
    else:
        assert positivity in stated


def test_the_estimand_table_covers_every_registered_arm_target() -> None:
    """A newly registered arm target fails here rather than borrowing another's prose."""
    assert {row[0] for row in ARM_ESTIMAND_TABLE} == {
        target.name for target in TARGETS.values() if target.parameter_axis == "arm"
    }
    identified = {name: _study().identify(estimand) for name, estimand, _, _ in ARM_ESTIMAND_TABLE}
    assert {name: effect.functional.target for name, effect in identified.items()} == {
        name: name for name in identified
    }


def test_conditional_effects_do_not_claim_support_at_every_arm() -> None:
    study = _study()
    for estimand in (ATT(), ATC()):
        effect = study.identify(estimand)
        assert not any(
            "every supported treatment level" in item for item in effect.identification.assumptions
        )


def test_population_intervention_records_state_their_definedness_and_nuisances() -> None:
    study = _study()
    natural = study.identify(NaturalCourseMean())
    assert natural.identification.required_nuisances == ()
    # The record explains the empty nuisance list and the adjustment set summary() prints.
    assert any(
        "functional of the observed law alone" in item
        for item in natural.identification.assumptions
    )
    for estimand in (PopulationAttributableRisk(), PopulationAttributableFraction()):
        effect = study.identify(estimand)
        assert effect.identification.required_nuisances == (
            "outcome_regression",
            "treatment_mechanism",
        )
    assert any(
        "natural-course risk E(Y) is strictly positive" in item
        for item in study.identify(PopulationAttributableFraction()).identification.assumptions
    )


@pytest.mark.parametrize(
    ("estimand", "condition"),
    [
        (RiskRatio(), "both counterfactual risks are strictly positive"),
        (OddsRatio(), "both counterfactual risks lie strictly inside (0, 1)"),
        (PopulationAttributableFraction(), "natural-course risk E(Y) is strictly positive"),
    ],
    ids=["rr", "or", "paf"],
)
def test_every_boundary_undefined_estimand_states_its_definedness_condition(
    estimand: Any, condition: str
) -> None:
    """``cleverly.inference.delta`` raises on each of these; the record states all three.

    The attributable fraction stated its condition and the two ratios did not, which is
    an inconsistent treatment of one class of condition rather than a difference between
    the estimands.
    """
    effect = _study().identify(estimand)
    assert any(condition in item for item in effect.identification.assumptions)


def test_multi_arm_att_and_atc_name_their_distinct_target_populations() -> None:
    frame, _ = make_multi_arm(n=180, seed=41)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    att = study.identify(ATT(reference="low"))
    atc = study.identify(ATC(reference="low"))

    assert "E_{W | A=a}" in att.functional.expression
    assert att.functional.expression.endswith("for a in ['high', 'medium']")
    assert "A='low'" in att.functional.expression
    assert "E_{W | A='low'}" in atc.functional.expression
    assert atc.functional.expression.endswith("for a in ['high', 'medium']")
    assert "A=a" in atc.functional.expression
    assert "P(A = 'low' | W) > 0 wherever P(A = a | W) > 0" in " ".join(
        att.identification.assumptions
    )
    assert "P(A = a) > 0 for every comparison arm a" in " ".join(att.identification.assumptions)
    assert "P(A = a | W) > 0 wherever P(A = 'low' | W) > 0" in " ".join(
        atc.identification.assumptions
    )
    assert "P(A = 'low') > 0" in " ".join(atc.identification.assumptions)

    selected = study.identify(CounterfactualMean(treatment="medium"))
    assert selected.functional.treatment_value == "medium"
    assert selected.functional.expression == "E_W[E(Y | A='medium', W)]"
    assert "for a in" not in selected.functional.expression
    assert "P(A = 'medium' | W) > 0" in " ".join(selected.identification.assumptions)
    assert not any(
        "every supported treatment level" in item for item in selected.identification.assumptions
    )


@pytest.mark.parametrize(
    ("contrast", "population"),
    [(ATT(), "P(A = a | W) > 0"), (ATC(), "P(A = 0 | W) > 0")],
)
def test_cde_conditional_mechanism_positivity_names_both_arms_and_population(
    contrast: Any,
    population: str,
) -> None:
    effect = CausalStudy(
        discrete_law_cde.frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            missingness="Delta",
            intermediate="Z",
        ),
    ).identify(ControlledDirectEffect(intermediate=0.0, contrast=contrast))
    intermediate = next(
        item
        for item in effect.identification.assumptions
        if item.startswith("intermediate positivity")
    )
    response = next(
        item for item in effect.identification.assumptions if item.startswith("response positivity")
    )
    for item in (intermediate, response):
        assert "b in {a, 0}" in item
        assert population in item


def _mar_study(**design: Any) -> CausalStudy:
    return CausalStudy(
        discrete_law_mar.frame().assign(
            weight=lambda frame: 0.5 + 0.25 * frame["W"],
            cluster=lambda frame: np.arange(len(frame)) // 10,
        ),
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), missingness="Delta", **design
        ),
    )


@pytest.mark.parametrize(
    "estimand",
    [PopulationAttributableRisk(), PopulationAttributableFraction()],
    ids=["par", "paf"],
)
def test_missing_population_interventions_identify_the_mar_stack(estimand: Any) -> None:
    effect = _mar_study().identify(estimand)
    observed = "E_{A,W}[E(Y | Delta=1, A, W)]"
    reference = "E_W[E(Y | A=0, Delta=1, W)]"
    expected = (
        f"{observed} - {reference}"
        if effect.functional.target == "par"
        else f"1 - {reference} / {observed}"
    )
    assert effect.functional.expression == expected
    identification = effect.identification
    assert "missingness_mechanism" in identification.required_nuisances
    assert "outcome_regression" in identification.required_nuisances
    assert "treatment_mechanism" in identification.required_nuisances
    assumptions = " ".join(identification.assumptions)
    assert "missingness at random for Delta" in assumptions
    assert "P(Delta = 1 | A, W) > 0 almost surely, for the natural-course term" in assumptions
    assert "product positivity at the reference arm" in assumptions
    assert identification.dr_condition.startswith(
        "consistent if m(A, W) = E(Y | Delta = 1, A, W) is consistent, or if both"
    )
    assert "does not rescue the natural-course term" in identification.dr_condition
    assert "Díaz, Carone & van der Laan (2016)" in identification.references
    assert "Díaz & van der Laan (2017)" in identification.references
    available = {item.name for item in effect.available_methods() if item.available}
    assert available == {"tmle", "adaptive_iptw"}


def test_the_attributable_dr_condition_names_the_design_columns() -> None:
    frame = discrete_law_mar.frame().rename(columns={"A": "exposed", "Y": "event"})
    effect = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="event", treatment="exposed", adjustment=("W",), missingness="Delta"
        ),
    ).identify(PopulationAttributableFraction())
    condition = effect.identification.dr_condition
    assert condition.startswith(
        "consistent if m(exposed, W) = E(event | Delta = 1, exposed, W) is consistent"
    )
    assert "P(exposed = 0 | W) P(Delta = 1 | exposed = 0, W)" in condition
    assert "m(A, W)" not in condition


@pytest.mark.parametrize(
    "design",
    [{}, {"weights": "weight"}, {"cluster": "cluster"}],
    ids=["plain", "weighted", "clustered"],
)
@pytest.mark.usefixtures("without_sparse_arm_label")
def test_missing_population_interventions_estimate_the_exact_law(design: dict[str, Any]) -> None:
    """The study reaches the engine's joint route; the unweighted fit is the exact law."""
    law = discrete_law_mar.DiscreteLaw()
    study = _mar_study(**design)
    effect = study.identify(PopulationAttributableRisk())
    result = effect.estimate(
        outcome_learner=OracleOutcome(law),
        treatment_learner=OracleTreatment(law),
        missingness_learner=OracleMissingness(law),
        **IN_SAMPLE,
    )
    assert np.isfinite(result.psi())
    assert reported_status(result.estimates) == "influence_curve"
    if "weights" not in design:
        # A cluster changes the variance only. The weighted law is a tilt, so its truth
        # is another number, which tests/unit/test_influence_gateaux_attributable_mar.py
        # checks against the tilted functional.
        assert result.psi() == pytest.approx(discrete_law_mar.TRUTH["par"], abs=1e-10)


def test_missing_natural_course_identification_names_only_its_two_nuisances() -> None:
    effect = CausalStudy(
        discrete_law_mar.frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            missingness="Delta",
        ),
    ).identify(NaturalCourseMean())
    assert effect.functional.expression == "E_{A,W}[E(Y | Delta=1, A, W)]"
    assert effect.identification.required_nuisances == (
        "outcome_regression",
        "missingness_mechanism",
    )
    assumptions = " ".join(effect.identification.assumptions)
    assert "missingness at random" in assumptions
    assert "response positivity" in assumptions
    assert "no treatment mechanism" in effect.identification.dr_condition


def test_point_treatment_targets_state_no_interference_separately() -> None:
    """Every potential-outcome target exposes the SUTVA component the API omitted."""
    by_name = {target.name: target for target in BUILTIN_TARGETS}
    checked = 0
    for target in BUILTIN_TARGETS:
        assumptions = target.identification.assumptions
        if not any(item.startswith("consistency:") for item in assumptions):
            continue
        checked += 1
        assert sum("no interference" in item for item in assumptions) == 1, target.name
    assert checked >= 10
    assert sum("no interference" in item for item in _LONGITUDINAL_IDENTIFICATION.assumptions) == 1
    assert (
        sum(item.startswith("consistency:") for item in _LONGITUDINAL_IDENTIFICATION.assumptions)
        == 1
    )
    for name in ("ey_ipsi", "ate_ipsi"):
        assert any(
            "no positivity assumption" in item for item in by_name[name].identification.assumptions
        )
    for name in ("ey_regime", "ate_regime"):
        assert any(
            "positivity *for the regime*" in item
            for item in by_name[name].identification.assumptions
        )
    for name in ("ey_policy", "ate_policy"):
        assert any(
            "positivity *for the assigned dose*" in item
            for item in by_name[name].identification.assumptions
        )
    for name in ("ey_rr_tilt", "ate_rr_tilt"):
        assert any(
            "wherever the tilt keeps it" in item
            for item in by_name[name].identification.assumptions
        )


def test_an_unknown_reference_is_refused_during_identification() -> None:
    with pytest.raises(ValueError, match="is not a treatment level"):
        _study().identify(ATE(reference="not-an-arm"))


def test_stratified_parameter_keys_are_structured_before_the_alias_is_displayed() -> None:
    frame, _ = make_linear_ate(n=120, seed=20)
    frame = frame.assign(S=(frame["W1"] > 0).astype(int))
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2", "W3", "W4", "S"),
            strata=("S",),
        ),
    )
    result = study.identify(ATE()).estimate(**FAST_KWARGS, **IN_SAMPLE)
    assert result.parameter_keys["ate[S=0]"].stratum == (0,)
    assert result.parameter_keys["ate[S=1]"].stratum == (1,)


def test_method_availability_is_structured_and_refuses_before_fitting(monkeypatch) -> None:
    effect = _study().identify(ATE())
    methods = {record.name: record for record in effect.available_methods()}
    assert methods["tmle"].available
    assert methods["riesz_tmle"].available
    assert not methods["atmle"].available
    assert "TrialWithExternalData" in (methods["atmle"].reason or "")
    refused = _study().identify(ATT())
    record = {item.name: item for item in refused.available_methods()}["riesz_tmle"]
    assert not record.available
    assert "the ATT and ATC divide" in (record.reason or "")

    class MustNotConstruct:
        def __init__(self, **kwargs) -> None:
            raise AssertionError("nuisance fitting path was reached")

    monkeypatch.setattr("cleverly.study.TMLE", MustNotConstruct)
    monkeypatch.setattr("cleverly.riesz.engine.RieszTMLE", MustNotConstruct)
    with pytest.raises(CapabilityError, match="the ATT and ATC divide"):
        refused.estimate(method="riesz_tmle")


def test_a_controlled_direct_effect_refuses_the_variants_before_fitting(monkeypatch) -> None:
    """The variant check has to read the intermediate, not only the functional's target.

    A ``ControlledDirectEffect``'s ``functional.target`` is its *contrast's* name -- ``ate`` --
    so a check reading the target alone declared C-TMLE and DR-TMLE available for it, and both
    engines then refused partway through a fit.  Refusing after nuisance fitting has started is
    the thing ``docs/architecture-invariants.md`` puts at the identification boundary.
    """
    frame, _ = make_linear_ate(n=120, seed=21)
    study = CausalStudy(
        frame.assign(Z=(frame["W1"] > 0).astype(int)),
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W1", "W2"), intermediate="Z"
        ),
    )
    effect = study.identify(ControlledDirectEffect(intermediate=1.0))
    methods = {record.name: record for record in effect.available_methods()}
    assert methods["tmle"].available
    for name in ("collaborative_tmle", "drtmle"):
        assert not methods[name].available
        assert "controlled direct effect" in (methods[name].reason or "")

    monkeypatch.setattr("cleverly.study.CTMLE", _MustNotConstruct)
    monkeypatch.setattr("cleverly.study.DRTMLE", _MustNotConstruct)
    for name in ("collaborative_tmle", "drtmle"):
        with pytest.raises(CapabilityError, match="controlled direct effect"):
            effect.estimate(method=name)


class _CapturedEngine(Exception):
    """Raised by an engine stand-in, carrying the keywords the study built it with."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("captured")
        self.kwargs = kwargs


@pytest.mark.parametrize(
    ("estimand", "target"),
    [(ATE(), "ate"), (RiskRatio(), "rr"), (OddsRatio(), "or"), (CounterfactualMean(), "ey")],
)
def test_a_listed_collaborative_tmle_selects_for_the_identified_estimand(
    monkeypatch: pytest.MonkeyPatch, estimand: Any, target: str
) -> None:
    """X147-F2: ``available_methods`` lists collaborative TMLE for these estimands, so the
    default selection is made for the estimand the study reports, not a fixed ``'ate'``.  An
    explicit value passes through unchanged."""
    from cleverly import CollaborativeTMLEMethod

    frame, _ = make_binary_outcome(n=200, seed=3)
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    ).identify(estimand)
    methods = {record.name: record for record in effect.available_methods()}
    assert methods["collaborative_tmle"].available

    def capture(**kwargs: Any) -> None:
        raise _CapturedEngine(**kwargs)

    monkeypatch.setattr("cleverly.study.CTMLE", capture)
    with pytest.raises(_CapturedEngine) as caught:
        effect.estimate(method="collaborative_tmle")
    assert caught.value.kwargs["selection_estimand"] == target
    with pytest.raises(_CapturedEngine) as caught:
        effect.estimate(CollaborativeTMLEMethod(selection_estimand="ey"))
    assert caught.value.kwargs["selection_estimand"] == "ey"
    # strategy="oat" selects nothing, so its default stays the engine's own.
    with pytest.raises(_CapturedEngine) as caught:
        effect.estimate(CollaborativeTMLEMethod(strategy="oat"))
    assert caught.value.kwargs["selection_estimand"] == "ate"


def test_a_projection_keeps_the_collaborative_selection_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A conditional-contrast projection is no point mean, so the study leaves the engine's
    default and the engine refuses the strategy with its own reason (review of X147-F2)."""
    from cleverly import ConditionalContrast
    from cleverly.bases import Linear, Modifiers

    frame, _ = make_binary_outcome(n=200, seed=3)
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    ).identify(ConditionalContrast(Modifiers(["W1"]), model=Linear(["W1"])))

    def capture(**kwargs: Any) -> None:
        raise _CapturedEngine(**kwargs)

    monkeypatch.setattr("cleverly.study.CTMLE", capture)
    with pytest.raises(_CapturedEngine) as caught:
        effect.estimate(method="collaborative_tmle")
    assert caught.value.kwargs["selection_estimand"] == "ate"


def test_a_collaborative_selection_for_an_unreported_estimand_is_a_refusal() -> None:
    """An explicit selection estimand the fit does not report is a configuration error that
    carries a refusal, raised before any learner fits."""
    from cleverly import CollaborativeTMLEMethod

    frame, _ = make_binary_outcome(n=200, seed=3)
    effect = CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    ).identify(RiskRatio())
    with pytest.raises(MethodConfigurationError, match="not among the requested") as caught:
        effect.estimate(
            CollaborativeTMLEMethod(selection_estimand="ate"),
            outcome_learner=NeverFit(),
            treatment_learner=NeverFit(),
        )
    assert caught.value.refusal.reason is RefusalReason.INVALID_DECLARATION
    assert "leave it unset" in (caught.value.refusal.alternative or "")


class _MustNotConstruct:
    """An engine stand-in proving a refusal happened before nuisance fitting."""

    def __init__(self, *args, **kwargs) -> None:
        raise AssertionError("nuisance fitting path was reached")


@pytest.mark.parametrize(
    ("estimand", "reason"),
    [
        ("ate", "not a typed causal estimand"),
        (None, "not a typed causal estimand"),
        (ATE, "not a typed causal estimand"),
    ],
)
def test_an_untyped_estimand_is_refused_by_name(estimand, reason, monkeypatch) -> None:
    """``identify("ate")`` used to die on ``'str' object has no attribute 'name'``.

    Every legacy call site spelled its estimands as strings, so that is the first thing a
    migrating reader tries.  The provider dereferences ``estimand.name`` as its opening move,
    so the failure surfaced from inside identification with nothing pointing at the typed
    object to pass instead.  ``ATE`` the *class* is here too: it has a ``name`` attribute, so
    it got further than a string did and failed later and less legibly.
    """
    monkeypatch.setattr("cleverly.study.TMLE", _MustNotConstruct)
    with pytest.raises(CapabilityError, match=reason) as raised:
        _study().identify(estimand)
    if estimand == "ate":
        assert "ATE()" in str(raised.value)


def test_a_string_contrast_on_a_controlled_direct_effect_is_refused_at_construction() -> None:
    with pytest.raises(DataError, match="typed arm contrast"):
        ControlledDirectEffect(intermediate=1.0, contrast="ate")


@pytest.mark.parametrize(
    ("estimand", "reason"),
    [
        (RegimeMean(regimens=(0, 1), horizons=(1, 2)), "one time point"),
        (RegimeContrast(regimens=(0, 1), horizons=(1,)), "one time point"),
        (MSMProjection(MSM.linear(), horizons=(1,)), "one time point"),
        (IncrementalMean(interventions=[Incremental(2.0)], horizons=(1,)), "one time point"),
        (
            IncrementalEffect(interventions=[Incremental(1.0), Incremental(2.0)], horizons=(1,)),
            "one time point",
        ),
        (MSMProjection(MSM.linear(), regimens={"always": 1}), "longitudinal regimen cells"),
    ],
)
def test_a_sequential_declaration_on_a_point_design_is_refused(
    estimand, reason, monkeypatch
) -> None:
    """A declaration that cannot take effect is refused, not dropped.

    ``horizons=`` and ``MSMProjection(regimens=...)`` are read only on the longitudinal path.
    On a point design they were silently discarded, so the fit answered a different question
    from the one written down and reported it under the name of the one asked for.
    """
    monkeypatch.setattr("cleverly.study.TMLE", _MustNotConstruct)
    with pytest.raises(CapabilityError, match=reason):
        _study().identify(estimand)


def test_a_continuous_dose_refuses_by_axis_and_admits_a_working_model() -> None:
    """The dose rule is about the parameter axis, and ``msm`` is not an arm axis.

    The refusal named targets rather than axes, so a continuous-dose ``MSMProjection`` was
    turned away with the message "is arm-indexed" -- which ``TARGETS["msm"].parameter_axis``
    contradicts, and which the engine contradicts too: ``tests/unit/test_continuous_msm.py``
    fits exactly this composition.  The two genuinely arm-shaped axes stay refused, and now
    say which axis they are.
    """
    rng = np.random.default_rng(11)
    n = 180
    w = rng.normal(size=n)
    a = 0.4 * w + rng.normal(size=n)
    frame = pd.DataFrame({"Y": 1.0 + 2.0 * a + 0.3 * w, "A": a, "W": w})
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), treatment_kind="continuous"
        ),
    )

    result = study.estimate(
        MSMProjection(MSM.linear(doses=np.linspace(-1.5, 1.5, 9))),
        outcome_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        cross_fit=False,
        density_bins=8,
        simultaneous=False,
        random_state=3,
    )
    # The same slope and score the engine-level test pins, reached through the typed API.
    assert result["msm[a]"].psi == pytest.approx(2.0, abs=2e-6)
    assert abs(result["msm[a]"].score) < 1e-10
    assert result.parameter_keys["msm[a]"].term == "a"

    known = Stochastic(lambda frame: np.full((len(frame), 2), 0.5), "coin", density_kind="known")
    for refused, fragment, code in (
        (ATE(), "ATE is indexed by treatment arm", RefusalReason.DIFFERENT_ESTIMAND),
        (
            RegimeMean(regimens=(0.5,)),
            "sets the continuous dose by a fixed value or a deterministic rule",
            RefusalReason.DIFFERENT_ESTIMAND,
        ),
        (
            RegimeMean(regimens=(known,)),
            "sets the continuous dose by a known stochastic density",
            RefusalReason.IMPLEMENTATION_GAP,
        ),
    ):
        with pytest.raises(CapabilityError, match=fragment) as raised:
            study.identify(refused)
        assert raised.value.refusal.reason is code
        assert "ModifiedTreatmentPolicy" in str(raised.value)


#: The calls that each continuous-dose alternative writes, read back out of the message.
_STUDY_ALTERNATIVES = (
    "ModifiedTreatmentPolicy([Shift(0.5, cap=None)])",
    "MSMProjection(MSM.linear(doses=[0.0, 0.5, 1.0]))",
)
_ENGINE_ALTERNATIVES = ("policies=[Shift(0.5, cap=None)]", "msm=MSM.linear(doses=[0.0, 0.5, 1.0])")


def test_an_arm_target_on_a_continuous_dose_has_one_code_at_both_entry_points() -> None:
    """The ATE of a dose is a different question at the study and at the engine.

    The mean under one fixed dose is not pathwise differentiable, so both entry points refuse
    it as ``different_estimand``. Each alternative is a call that the message writes out, and
    the test runs that exact text.
    """
    rng = np.random.default_rng(11)
    n = 180
    w = rng.normal(size=n)
    a = 0.4 * w + rng.normal(size=n)
    frame = pd.DataFrame({"Y": 1.0 + 2.0 * a + 0.3 * w, "A": a, "W": w})
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W",), treatment_kind="continuous"
        ),
    )
    learners = {
        "outcome_learner": sklearn.linear_model.LinearRegression(),
        "treatment_learner": sklearn.linear_model.LogisticRegression(max_iter=1000),
        "cross_fit": False,
        "density_bins": 8,
        "random_state": 3,
    }
    names = {
        "ModifiedTreatmentPolicy": ModifiedTreatmentPolicy,
        "MSMProjection": MSMProjection,
        "MSM": MSM,
        "Shift": Shift,
    }

    with pytest.raises(CapabilityError) as from_study:
        study.estimate(ATE(), **learners)
    with pytest.raises(cleverly.CleverlyError) as from_engine:
        TMLE(**learners).fit(
            frame, outcome="Y", treatment="A", covariates=["W"], treatment_kind="continuous"
        )
    for raised, calls in ((from_study, _STUDY_ALTERNATIVES), (from_engine, _ENGINE_ALTERNATIVES)):
        record = raised.value.refusal
        assert record.reason is RefusalReason.DIFFERENT_ESTIMAND
        assert record.roadmap is None
        assert "not pathwise differentiable" in record.condition
        assert record.alternative is not None
        assert "answers a different question" in record.alternative
        for call in calls:
            assert call in record.alternative

    with warnings.catch_warnings():
        # cap=None lets a shifted dose pass the largest observed one, which warns.
        warnings.simplefilter("ignore", PositivityWarning)
        policy = study.estimate(eval(_STUDY_ALTERNATIVES[0], names), **learners)
    assert np.isfinite(policy["ey_policy[+0.5]"].psi)
    working = study.estimate(eval(_STUDY_ALTERNATIVES[1], names), simultaneous=False, **learners)
    assert working["msm[a]"].psi == pytest.approx(2.0, abs=1e-6)
    for call in _ENGINE_ALTERNATIVES:
        keyword, _, value = call.partition("=")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", PositivityWarning)
            fitted = TMLE(**learners, **{keyword: eval(value, names)}).fit(
                frame, outcome="Y", treatment="A", covariates=["W"], treatment_kind="continuous"
            )
        assert fitted is not None


def test_keyword_shortcuts_normalize_to_the_same_typed_method() -> None:
    normalized = TMLEMethod().with_overrides(
        outcome_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        n_folds=4,
        random_state=7,
    )
    declared = TMLEMethod(
        models=ModelSpec(
            outcome_learner=sklearn.linear_model.LinearRegression(),
            treatment_learner=sklearn.linear_model.LogisticRegression(max_iter=1000),
        ),
        cross_fitting=CrossFitting(n_folds=4),
        runtime=Runtime(random_state=7),
    )
    assert dataclasses.replace(normalized, models=ModelSpec()) == dataclasses.replace(
        declared, models=ModelSpec()
    )
    assert type(normalized.models.outcome_learner) is type(declared.models.outcome_learner)
    assert (
        normalized.models.outcome_learner.get_params()
        == declared.models.outcome_learner.get_params()
    )
    assert type(normalized.models.treatment_learner) is type(declared.models.treatment_learner)
    assert (
        normalized.models.treatment_learner.get_params()
        == declared.models.treatment_learner.get_params()
    )


def test_a_shortcut_named_like_a_field_sets_that_field() -> None:
    """The rule that stops a keyword from silently moving a different knob.

    ``alpha=`` mapped to ``Targeting.submodel_alpha`` -- the 0.9995 logistic-submodel bound --
    while the field named ``alpha`` was ``Inference.alpha``, the interval level.  Both are
    floats near zero-to-one, so nothing raised and nothing looked wrong; the interval simply
    stayed at 95% while the shrink bound moved.  This checks the general property rather than
    that one pair, so the next shortcut added cannot reintroduce it.
    """
    fields = {
        group: {f.name for f in dataclasses.fields(getattr(TMLEMethod(), group))}
        for group in SHORTCUTS
    }
    for group, mapping in SHORTCUTS.items():
        for shortcut, attribute in mapping.items():
            assert attribute in fields[group], f"{group}.{attribute} is not a field"
            owners = [other for other, names in fields.items() if shortcut in names]
            assert owners in ([], [group]), (
                f"shortcut {shortcut!r} sets {group}.{attribute} but is also the name of a "
                f"field on {owners}; a caller will reasonably expect it to set that one"
            )


def test_every_engine_and_the_method_share_one_default_band() -> None:
    """``Inference`` serves two engines, and both draw the same default band.

    The engines once drew 1,000 and 2,000 multiplier draws, and ``"auto"`` deferred to each.
    Both now default to the Mammen multiplier at 10,000 draws on the logit scale, so the method
    states the default once and an engine that drifts from it fails here.
    """
    point = inspect.signature(TMLE).parameters
    sequential = inspect.signature(LTMLE).parameters
    for parameters in (point, sequential):
        assert parameters["n_multiplier"].default == DEFAULT_N_REPLICATES == 10_000
        assert parameters["multiplier_kind"].default == DEFAULT_KIND == "mammen"
        assert parameters["band_scale"].default == DEFAULT_BAND_SCALE == "logit"
    assert sequential["g_bounds"].default == "auto"

    method = TMLEMethod()
    assert method.inference.n_multiplier == DEFAULT_N_REPLICATES
    for longitudinal in (False, True):
        kwargs = method.estimator_kwargs(longitudinal=longitudinal)
        assert kwargs["n_multiplier"] == DEFAULT_N_REPLICATES
        assert kwargs["multiplier_kind"] == DEFAULT_KIND
        assert kwargs["band_scale"] == DEFAULT_BAND_SCALE
    # An explicit request still wins on both paths.
    asked = TMLEMethod().with_overrides(n_multiplier=400)
    assert asked.estimator_kwargs()["n_multiplier"] == 400
    assert asked.estimator_kwargs(longitudinal=True)["n_multiplier"] == 400


def test_the_interval_level_and_the_submodel_bound_are_reachable_separately() -> None:
    method = TMLEMethod().with_overrides(alpha=0.10, submodel_alpha=0.99)
    assert method.inference.alpha == 0.10
    assert method.targeting.submodel_alpha == 0.99
    # And they land on the engine under the names it uses, which are the other way around.
    kwargs = method.estimator_kwargs()
    assert kwargs["alpha_sig"] == 0.10
    assert kwargs["alpha"] == 0.99
    with pytest.raises(MethodConfigurationError, match="alpha_sig") as raised:
        TMLEMethod().with_overrides(alpha_sig=0.10)
    assert isinstance(raised.value, CleverlyError)


@pytest.mark.parametrize(
    "option",
    [
        {"missingness_learner": sklearn.linear_model.LogisticRegression(max_iter=1000)},
        {"intermediate_learner": sklearn.linear_model.LogisticRegression(max_iter=1000)},
        {"screen_treatment": True},
        {"min_retain": 2},
        {"stratify_folds": "outcome"},
        {"targeting_scheme": "foldwise"},
        {"cv_evaluation": True},
        {"fluctuation": "linear"},
        {"nuisance_bound": 0.02},
        {"target_weights": True},
    ],
    ids=lambda option: next(iter(option)),
)
def test_every_point_only_option_is_refused_by_longitudinal_translation(
    option: dict[str, object],
) -> None:
    """A normalized declaration must reach the engine or fail before construction.

    These are the 13 point-only fields in the shared configuration. ``n_bootstrap``,
    ``bootstrap_resampling``, ``density_bins``, ``ratio``, ``targeting``, ``step_size`` and
    ``repeats`` reach ``LTMLE`` and are not in the list. Pinning the whole list prevents a
    future field from disappearing just because the two engine signatures differ.

    ``stratify_folds`` is refused earlier than the rest: :class:`CrossFitting` now checks
    the fold policy in ``__post_init__``, so ``with_overrides`` itself raises rather than
    waiting for ``estimator_kwargs(longitudinal=True)``. The other options still refuse at
    translation, so wrapping both statements finds whichever one raises.
    """
    name = next(iter(option))
    with pytest.raises(MethodConfigurationError, match=name) as raised:
        method = TMLEMethod().with_overrides(**option)
        method.estimator_kwargs(longitudinal=True)
    assert isinstance(raised.value, CleverlyError)


@pytest.mark.parametrize(
    ("option", "engine", "value"),
    [
        ({"targeting": "one_step"}, "targeting", "one_step"),
        ({"step_size": 0.002}, "step_size", 0.002),
        ({"survival_model": "hazard"}, "survival_model", "hazard"),
        ({"isotonic": True}, "isotonic", True),
    ],
    ids=lambda value: next(iter(value)) if isinstance(value, dict) else None,
)
def test_the_survival_curve_options_reach_the_longitudinal_engine(
    option: dict[str, object], engine: str, value: object
) -> None:
    kwargs = TMLEMethod().with_overrides(**option).estimator_kwargs(longitudinal=True)
    assert kwargs[engine] == value


@pytest.mark.parametrize("option", [{"survival_model": "hazard"}, {"isotonic": True}])
def test_a_point_treatment_translation_refuses_the_survival_curve_options(
    option: dict[str, object],
) -> None:
    with pytest.raises(MethodConfigurationError, match="no curve"):
        TMLEMethod().with_overrides(**option).estimator_kwargs()


def test_cross_fit_false_keeps_its_supported_longitudinal_meaning() -> None:
    method = TMLEMethod().with_overrides(cross_fit=False)
    assert method.estimator_kwargs(longitudinal=True)["n_folds"] == 1


def test_repeats_reaches_the_longitudinal_engine() -> None:
    method = TMLEMethod().with_overrides(repeats=3)
    assert method.estimator_kwargs(longitudinal=True)["repeats"] == 3


def test_drtmle_translates_for_the_time_to_event_engine() -> None:
    kwargs = DRTMLEMethod().estimator_kwargs(longitudinal=True)
    assert kwargs["survival_model"] == "hazard"
    assert kwargs["simultaneous"] is False
    assert kwargs["max_iter"] == SURVIVAL_DRIFT_MAX_ITER
    assert kwargs["guard"] == DRTMLEMethod().guard


def test_a_longitudinal_option_refuses_before_engine_construction(monkeypatch) -> None:
    frame, _ = make_longitudinal(n=100, seed=23)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1", "W2"),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
        ),
    )
    effect = study.identify(RegimeMean({"always": 1}))
    monkeypatch.setattr("cleverly.study.LTMLE", _MustNotConstruct)
    with pytest.raises(MethodConfigurationError, match="min_retain"):
        effect.estimate(min_retain=2)


def test_estimation_options_cannot_reassign_study_roles() -> None:
    effect = _study().identify(ATE())
    with pytest.raises(MethodConfigurationError, match="Study-design roles belong on the design"):
        effect.estimate(covariates=["W1"])


def test_an_invalid_method_declaration_uses_the_library_error_hierarchy() -> None:
    effect = _study().identify(ATE())
    with pytest.raises(MethodConfigurationError) as raised:
        effect.estimate(method=object())  # type: ignore[arg-type]
    assert isinstance(raised.value, CleverlyError)


# ------------------------------------------------------------- the missing-outcome boundary


def _complete_indicator_study() -> CausalStudy:
    """A design that declares a response indicator which is identically one.

    The outcome is binary so that ``paf`` -- which needs counterfactual risks -- is one of
    the three estimands the row below reaches.
    """
    frame, _ = make_binary_outcome(n=200, seed=19)
    frame = frame.copy()
    frame["Delta"] = 1
    return CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W1", "W2"),
            missingness="Delta",
        ),
    )


@pytest.mark.parametrize(
    "estimand",
    [NaturalCourseMean(), PopulationAttributableRisk(), PopulationAttributableFraction()],
    ids=["ey_obs", "par", "paf"],
)
def test_a_declared_but_complete_response_indicator_identifies_the_observed_law(
    estimand: Any,
) -> None:
    """The construction keys on the outcome being missing, not on the declaration.

    ``TargetContext.observed_mean`` keys on the observation mask.  A response indicator
    that is identically one leaves no missing outcome, so E[Y] is exactly the empirical
    mean and the estimator fits the complete-data path, with no response mechanism.
    """
    study = _complete_indicator_study()
    assert not study.data.has_missing_outcome
    effect = study.identify(estimand)
    assert effect.functional.target in {"ey_obs", "par", "paf"}
    result = effect.estimate(**FAST_KWARGS)
    assert np.isfinite(result.psi())
    # No response mechanism is fitted, which is what the empty/short nuisance list claims.
    assert result.nuisance.missingness is None


def test_the_natural_course_mean_matches_the_empirical_mean_exactly() -> None:
    """A nonzero witness for the row above: the fit is the empirical mean, not a surrogate."""
    study = _complete_indicator_study()
    result = study.identify(NaturalCourseMean()).estimate(**FAST_KWARGS)
    outcome = np.asarray(study.data.outcome, dtype=float)
    assert result.psi("ey_obs") == pytest.approx(float(np.mean(outcome)), rel=0.0, abs=1e-12)


def test_the_sibling_intermediate_refusal_is_a_cleverly_error_too() -> None:
    """A complete-outcome ``par`` beside ``intermediate=`` raises a library error.

    docs/architecture-invariants.md says a caller never has to catch an
    implementation-language exception beside a library one, and this refusal once raised
    ``NotImplementedError``.
    """
    frame, _ = make_linear_ate(n=120, seed=21)
    frame = frame.assign(Z=(frame["W1"] > 0).astype(int))
    with pytest.raises(CapabilityError) as raised:
        TMLE(estimands=("par",), **FAST_KWARGS, **IN_SAMPLE).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=("W1", "W2"),
            intermediate="Z",
        )
    assert isinstance(raised.value, CleverlyError)
    assert "do not yet support intermediate=" in str(raised.value)


# ------------------------------------------------------------------ no silent fall-through


def test_an_unregistered_arm_target_refuses_instead_of_printing_another_functional() -> None:
    """A registered arm target with no entry is refused, not given ``ey``'s functional.

    The fall-through returned ``E_W[E(Y | A=a, W)]`` -- the counterfactual mean's
    functional -- under whatever name the new target carried, in the record ``summary()``
    prints and ``save()`` persists.
    """
    functional = _study().identify(ATE()).functional
    invented = dataclasses.replace(functional, target="ate_but_different")
    with pytest.raises(CapabilityError, match="has no identified expression"):
        _ = invented.expression


def test_an_unregistered_arm_target_refuses_instead_of_borrowing_positivity_prose() -> None:
    study = _study()
    design = study.design
    assert isinstance(design, PointTreatment)
    functional = study.identify(ATE()).functional
    invented = dataclasses.replace(functional, target="ate_but_different")
    with pytest.raises(CapabilityError, match="states no design-bound support of its own"):
        _arm_scope(design, invented)


#: The one registered arm target with no row in ``_ARM_STATEMENTS``, and why it needs
#: none. Its record keeps only the complete-outcome assumption, so the two-arm positivity
#: sentence whose branch resolves the arms is dropped before that branch runs, and its
#: functional asks nothing of the treatment mechanism.
_NO_ARM_SUPPORT_TO_STATE = "ey_obs"


def test_the_arm_statement_rows_cover_every_target_that_can_reach_them() -> None:
    """The completeness claim, read off ``_ARM_STATEMENTS`` rather than through a table.

    ``ARM_ESTIMAND_TABLE`` covered the same ground transitively, which left the rows
    themselves referenced by no test at all: a dead row and a deleted one both passed.

    A target reaches ``_arm_scope`` when its registered assumptions carry the two-arm
    positivity sentence, because the branch that resolves the arms is the branch that
    rewrites that sentence.  ``ey_obs`` carries it and still never arrives: its own filter
    keeps the complete-outcome assumption alone, and drops every other registered sentence
    before that branch.
    """
    declared = {
        name
        for name, target in TARGETS.items()
        if any(
            item.startswith(TWO_ARM_POSITIVITY_PREFIX) for item in target.identification.assumptions
        )
    }
    assert _NO_ARM_SUPPORT_TO_STATE in declared
    assert _NO_ARM_SUPPORT_TO_STATE not in _ARM_STATEMENTS
    assert set(_ARM_STATEMENTS) | {_NO_ARM_SUPPORT_TO_STATE} == declared


def test_the_natural_course_mean_resolves_no_arms(monkeypatch: pytest.MonkeyPatch) -> None:
    """The exclusion above is a fact about the code, not a note beside it.

    ``ey_obs`` carried a row returning an empty positivity sentence. The row never ran,
    and the caller dropped that empty sentence in silence, so a target that did reach it
    would have lost its statement rather than been refused.
    """

    def _must_not_resolve(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("ey_obs reached _arm_scope")

    monkeypatch.setattr("cleverly.study._arm_scope", _must_not_resolve)
    effect = _study().identify(NaturalCourseMean())
    assert effect.functional.target == _NO_ARM_SUPPORT_TO_STATE
    assert not any("positivity" in item for item in effect.identification.assumptions)


def test_a_row_stating_no_treatment_support_is_refused_rather_than_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty sentence reads as "this target needs none" and prints as nothing."""
    monkeypatch.setitem(_ARM_STATEMENTS, "ate", lambda scope: ("", "at every arm"))
    with pytest.raises(CapabilityError, match="states no treatment support"):
        _study().identify(ATE())


def test_a_conditioning_event_names_the_population_it_conditions_on() -> None:
    study = _study()
    design = study.design
    assert isinstance(design, PointTreatment)
    functional = study.identify(ATT()).functional
    invented = dataclasses.replace(functional, target="ate")
    with pytest.raises(CapabilityError, match="names no population it conditions on"):
        _point_identification(TARGETS["att"].identification, design, invented)


def test_the_printed_expression_and_positivity_resolve_one_reference_arm() -> None:
    """Two implementations of the reference-arm default could print different arms."""
    frame, _ = make_multi_arm(n=180, seed=17)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    design = study.design
    assert isinstance(design, PointTreatment)
    for estimand in (ATE(), ATE(reference="medium"), ATT(reference="high")):
        effect = study.identify(estimand)
        scope, _, _ = _arm_scope(design, effect.functional)
        assert scope.reference == effect.functional.reference_arm
        assert repr(scope.reference) in effect.functional.expression


# ------------------------------------------------------------------- the unsupported arm


def test_an_unavailable_treatment_is_refused_at_identification() -> None:
    """Deleting the guard left the whole unit suite green and printed ``E(Y | A=7, W)``."""
    with pytest.raises(DataError, match=r"treatment 7 is not available; choose from"):
        _study().identify(CounterfactualMean(treatment=7))


def test_an_unavailable_treatment_is_refused_when_the_narrowing_runs() -> None:
    """The second copy of the guard, reached only when a record names a missing arm."""
    frame, _ = make_multi_arm(n=180, seed=17)
    study = CausalStudy(
        frame,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3")),
    )
    effect = study.identify(CounterfactualMean(treatment="medium"))
    assert effect.functional.target == "ey"
    result = effect.estimate(**FAST_KWARGS, **IN_SAMPLE)
    tampered = dataclasses.replace(effect, estimand=CounterfactualMean(treatment="nowhere"))
    with pytest.raises(DataError, match=r"treatment 'nowhere' is not available; choose from"):
        tampered._select_point_parameters(result, result.method)


# --------------------------------------------------- the design-bound double-robustness


def test_a_missing_outcome_design_binds_the_double_robustness_condition() -> None:
    """``g`` alone is not sufficient once a response mechanism enters the product."""
    effect = CausalStudy(
        discrete_law_mar.frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",), missingness="Delta"),
    ).identify(ATE())
    condition = effect.identification.dr_condition
    assert "g * P(Delta = 1 | A, W)" in condition
    assert "either Qbar(A, W) or g(W) is consistent" not in condition
    complete = _study().identify(ATE()).identification.dr_condition
    assert "either Qbar(A, W) or g(W) is consistent" in complete


#: What ``att`` and ``atc`` say about their own remainder, and what ``msm`` says about
#: its own.  Neither is a fact a design decides, so a narrowed record keeps both.  ``ate``
#: is the fourth registered case and has no such tail: its sentence writes the mechanism
#: half as a condition, which a design resolves rather than adds to.
_CONDITIONING_TAIL = "randomness of the conditioning event"
_PROJECTION_TAIL = "beta is defined as a projection"

_MAR_DESIGN = PointTreatment(outcome="Y", treatment="A", adjustment=("W",), missingness="Delta")
_CDE_MAR_DESIGN = PointTreatment(
    outcome="Y", treatment="A", adjustment=("W",), missingness="Delta", intermediate="Z"
)


@pytest.mark.parametrize(
    ("design", "product", "rows"),
    [
        (
            _MAR_DESIGN,
            "g * P(Delta = 1 | A, W)",
            (
                ("att", ATT(), _CONDITIONING_TAIL),
                ("atc", ATC(), _CONDITIONING_TAIL),
                ("msm", MSMProjection(MSM.linear()), _PROJECTION_TAIL),
            ),
        ),
        # A design declaring intermediate= identifies a ControlledDirectEffect and nothing
        # else, and that estimand takes an arm contrast, so ``msm`` has no row here.
        (
            _CDE_MAR_DESIGN,
            "g * q_z * pi",
            (
                (
                    "att",
                    ControlledDirectEffect(intermediate=0.0, contrast=ATT()),
                    _CONDITIONING_TAIL,
                ),
                (
                    "atc",
                    ControlledDirectEffect(intermediate=0.0, contrast=ATC()),
                    _CONDITIONING_TAIL,
                ),
            ),
        ),
    ],
    ids=["mar", "cde-mar"],
)
def test_a_narrowed_remainder_keeps_what_the_target_says_about_its_own(
    design: PointTreatment, product: str, rows: tuple[tuple[str, Any, str], ...]
) -> None:
    """The design writes the mechanism half, and the target keeps the rest of its sentence.

    Replacing the whole registered sentence deleted the conditioning-event term and the
    projection note.  No test read either one: both appeared nowhere outside the registry,
    so every suite stayed green while the record lost half of what it says.
    """
    frame = discrete_law_cde.frame() if design.intermediate else discrete_law_mar.frame()
    study = CausalStudy(frame, design=design)
    for target, estimand, phrase in rows:
        condition = study.identify(estimand).identification.dr_condition
        registered = TARGETS[target].identification.dr_condition
        # The tail is read off the registry, so rewording it below the head stays free.
        # The phrase is pinned too, so deleting the tail from the registry fails here
        # rather than leaving the comparison to hold vacuously.
        kept = registered.removeprefix(DR_MECHANISM_HEAD)
        assert phrase in kept
        assert kept != registered
        assert condition.endswith(kept)
        # ... and the design-bound mechanism half stands where the registered head was.
        assert product in condition
        assert DR_MECHANISM_HEAD not in condition


def test_a_narrowed_mean_remainder_resolves_its_condition_rather_than_extending_it() -> None:
    """``ate`` states the mechanism half as a condition, so a design answers it.

    The fourth row of the case above: the registered sentence for the counterfactual mean
    ends with the clause a study resolves, and nothing else follows it, so the design-bound
    statement stands alone.
    """
    registered = TARGETS["ate"].identification.dr_condition
    assert registered.endswith(DR_DESIGN_CONDITIONAL_CLAUSE)
    condition = (
        CausalStudy(
            discrete_law_mar.frame(),
            design=PointTreatment(
                outcome="Y", treatment="A", adjustment=("W",), missingness="Delta"
            ),
        )
        .identify(ATE())
        .identification.dr_condition
    )
    assert "with delta=" not in condition
    assert condition.startswith("consistent if either Qbar(A, W) is consistent")


def test_a_conditional_caveat_survives_when_its_replacement_does_not_apply() -> None:
    """The shift target's ``with delta=:`` paragraph is dropped only when it is replaced."""
    frame, _ = make_shift_dose(n=200, seed=11)
    study = CausalStudy(
        frame,
        design=PointTreatment(
            outcome="Y", treatment="A", adjustment=("W1", "W2"), treatment_kind="continuous"
        ),
    )
    shifts = (Shift(0.0, cap=None), Shift(0.5, cap=None))
    effect = study.identify(ModifiedTreatmentPolicy(policies=shifts))
    assumptions = effect.identification.assumptions
    assert any(item.startswith(MISSINGNESS_CAVEAT_PREFIX) for item in assumptions)
    assert any(item.startswith(INTERMEDIATE_CAVEAT_PREFIX) for item in assumptions)


# ------------------------------------------------------------------- the provenance guard


def test_every_field_of_the_functional_is_classified_for_provenance() -> None:
    """A new field on the record forces a decision rather than shipping unchecked.

    ``DESIGN_BOUND_FIELDS`` is written by hand, and ``_tamperings`` refuses a matrix that
    does not cover it.  Neither notices a field the tuple never names, so a field added to
    the record and to neither tuple would keep every refusal suite green while nothing
    forges it.
    """
    declared = {field.name for field in dataclasses.fields(BackdoorMeanContrast)}
    classified = set(DESIGN_BOUND_FIELDS) | set(DESIGN_FREE_FIELDS)
    assert not set(DESIGN_BOUND_FIELDS) & set(DESIGN_FREE_FIELDS)
    assert declared == classified, (
        f"unclassified fields {sorted(declared - classified)}; stale names "
        f"{sorted(classified - declared)}. Decide for each new field: if a design writes "
        "it, add it to tests.unit._functional_tampering.DESIGN_BOUND_FIELDS and a forged "
        "value to _FORGED_FUNCTIONAL_VALUES, so every tampering surface gets a row for it; "
        "otherwise add it to DESIGN_FREE_FIELDS. A renamed field needs renaming in "
        "whichever tuple names it."
    )


def test_the_matcher_refuses_a_record_with_no_bound_study() -> None:
    """An effect built without a study carries no design to reconstruct the record from.

    Pinned rather than left to chance, because the matcher's answer for a record without a
    study is "refuse", and a caller could expect the opposite.
    """
    effect = _study().identify(ATE())
    assert effect._study is not None
    data = effect._study.data
    detached = dataclasses.replace(effect, _study=None)
    assert detached._study is None
    assert not _matches_registered_point_identification(
        effect.identification,
        TARGETS["ate"].identification,
        detached,
        data,
        effect.functional.axis,
    )


def test_a_tampered_intermediate_refuses_rather_than_raising_out_of_the_matcher() -> None:
    """``float("x")`` used to escape the guard, because the narrowing sat outside the try."""
    effect = CausalStudy(
        discrete_law_cde.frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            missingness="Delta",
            intermediate="Z",
        ),
    ).identify(ControlledDirectEffect(intermediate=0.0))
    assert effect._study is not None
    tampered = dataclasses.replace(
        effect, estimand=ControlledDirectEffect.__new__(ControlledDirectEffect)
    )
    object.__setattr__(tampered.estimand, "intermediate", "x")
    object.__setattr__(tampered.estimand, "contrast", ATE())
    object.__setattr__(tampered.estimand, "name", "controlled_direct_effect")
    assert not _matches_registered_point_identification(
        effect.identification,
        TARGETS["ate"].identification,
        tampered,
        effect._study.data,
        effect.functional.axis,
    )


def test_the_study_declares_no_nuisance_name_the_registry_does_not_own() -> None:
    """The four names are declared once, beside ``Identification``."""
    effect = CausalStudy(
        discrete_law_cde.frame(),
        design=PointTreatment(
            outcome="Y",
            treatment="A",
            adjustment=("W",),
            missingness="Delta",
            intermediate="Z",
        ),
    ).identify(ControlledDirectEffect(intermediate=0.0))
    assert set(effect.identification.required_nuisances) <= set(POINT_NUISANCES)
    assert {INTERMEDIATE_MECHANISM, MISSINGNESS_MECHANISM} <= set(
        effect.identification.required_nuisances
    )


@pytest.mark.parametrize(
    "request_type", ["ModifiedTreatmentPolicy", "ModifiedTreatmentPolicyEffect"]
)
def test_a_typed_policy_request_refuses_a_risk_ratio_tilt(request_type: str) -> None:
    """A tilt reports ey_rr_tilt, so a typed ey_policy request would fail only at estimate."""
    import cleverly
    from cleverly.interventions import RiskRatioTilt

    with pytest.raises(CapabilityError, match="ey_rr_tilt and ate_rr_tilt"):
        getattr(cleverly, request_type)(policies=(RiskRatioTilt(1.0), RiskRatioTilt(0.25)))


def _listing_cases() -> list[Any]:
    """Designs and questions on which every listed method is previewed (X147-F8)."""
    from cleverly import LongitudinalTreatment, RegimeContrast, TimeToEvent
    from cleverly.bases import Linear, Modifiers
    from cleverly.datasets import make_binary_outcome, make_longitudinal, make_point_survival

    binary, _ = make_binary_outcome(n=300, seed=1)
    point = cleverly.CausalStudy(
        binary, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    )
    panel, _ = make_longitudinal(n=300, seed=11)
    longitudinal = cleverly.CausalStudy(
        panel,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1", "W2"),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
        ),
    )
    survival, _ = make_point_survival(n=300, seed=4, n_times=4)
    time_to_event = cleverly.CausalStudy(
        survival,
        design=TimeToEvent(
            time="time", event="event", treatment="A", baseline=("W1", "W2"), grid=(1, 2, 3, 4)
        ),
    )
    contrast = RegimeContrast({"always": 1, "never": 0}, reference="never")
    return [
        pytest.param(point, cleverly.ATE(), id="point-ate"),
        pytest.param(point, cleverly.RiskRatio(), id="point-rr"),
        pytest.param(point, cleverly.OddsRatio(), id="point-or"),
        pytest.param(point, cleverly.CounterfactualMean(), id="point-ey"),
        pytest.param(
            point,
            cleverly.ConditionalContrast(
                Modifiers(["W1"], domains={"W1": (-4, 4)}), model=Linear(["W1"])
            ),
            id="point-conditional-contrast",
        ),
        pytest.param(longitudinal, contrast, id="longitudinal-contrast"),
        pytest.param(
            time_to_event,
            RegimeContrast({"arm1": 1, "arm0": 0}, reference="arm0", horizons=(2, 4)),
            id="time-to-event-contrast",
        ),
    ]


@pytest.mark.parametrize(("study", "estimand"), _listing_cases())
def test_every_listed_method_previews_at_its_defaults_or_names_its_setting(
    study: Any, estimand: Any
) -> None:
    """A listed method fits at its defaults, or ``only`` names the setting that fits.

    ``planned_fits`` raises every refusal a fit raises before its first learner, so a
    listed method whose preview refuses at its defaults, with no ``only`` note, is a
    listing that offers what the fit refuses (README: ``available_methods`` lists the
    estimators that can answer the question).
    """
    effect = study.identify(estimand)
    for record in effect.available_methods():
        if not record.available or record.only is not None:
            continue
        effect.planned_fits(record.name)


def test_each_only_note_names_a_setting_that_previews() -> None:
    """The ``only`` notes this listing gives are settings that fit (X147-F8)."""
    from cleverly.bases import Linear, Modifiers
    from cleverly.datasets import make_binary_outcome, make_longitudinal

    binary, _ = make_binary_outcome(n=300, seed=1)
    projection = cleverly.CausalStudy(
        binary, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3"))
    ).identify(
        cleverly.ConditionalContrast(
            Modifiers(["W1"], domains={"W1": (-4, 4)}), model=Linear(["W1"])
        )
    )
    (record,) = [m for m in projection.available_methods() if m.name == "collaborative_tmle"]
    assert record.only == "strategy='oat', oat_design='per_arm'"
    projection.planned_fits(cleverly.CollaborativeTMLEMethod(strategy="oat", oat_design="per_arm"))

    panel, _ = make_longitudinal(n=300, seed=11)
    regimes = cleverly.CausalStudy(
        panel,
        design=cleverly.LongitudinalTreatment(
            outcome="Y",
            treatment=("A1", "A2"),
            baseline=("W1", "W2"),
            time_varying=((), ("L2",)),
            censoring=("C1", "C2"),
        ),
    ).identify(cleverly.RegimeContrast({"always": 1, "never": 0}, reference="never"))
    (record,) = [m for m in regimes.available_methods() if m.name == "parametric_gformula"]
    assert record.only == "covariate_types= declaring the law of 'L2'"
    regimes.planned_fits(cleverly.ParametricGFormulaMethod(covariate_types={"L2": "normal"}))


@pytest.mark.parametrize("backend", ["polars", "pyarrow"])
def test_the_listing_and_the_count_come_back_in_the_study_backend(backend: str) -> None:
    """``to_frame`` returns the backend the study was built from (X147-F9)."""
    import narwhals as nw

    frame, _ = make_linear_ate(n=200, seed=1)
    native = nw.from_native(frame, eager_only=True)
    native = native.to_polars() if backend == "polars" else native.to_arrow()
    study = cleverly.CausalStudy(
        native,
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4")),
    )
    effect = study.identify(ATE())
    expected = type(native)
    assert type(effect.available_methods().to_frame()) is expected
    plan = effect.planned_fits(
        outcome_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=sklearn.linear_model.LogisticRegression(),
        random_state=0,
        q_bounds=(-20.0, 20.0),
    )
    assert type(plan.to_frame()) is expected
    assert type(plan.to_frame(backend="pandas")) is pd.DataFrame


def _catalog_effect(kind: str) -> Any:
    from scipy.linalg import hadamard

    from cleverly.longitudinal import Separable

    rng = np.random.default_rng(72115197)
    n = 960
    frame = pd.DataFrame({k: rng.integers(0, 2, n) for k in ("A", "Y", "L", "D")})
    frame["u"] = rng.normal(size=n)
    frame["v"] = rng.normal(size=n)
    frame["d"], frame["d2"] = rng.uniform(1, 3, (2, n))
    frame["psu"] = np.arange(n) % 32
    frame["stratum"] = frame.psu // 2
    frame["w"] = rng.uniform(1, 1.5, n)
    args: dict[str, Any] = {"outcome": "Y", "treatment": "A", "adjustment": ("u", "v")}
    target: Any = ATE()
    if kind == "phase":
        frame["pi"] = 0.5
        frame["A"] = frame.A.where(frame.D == 1)
        args.update(phase_two="D", phase_one=("u", "v", "Y"), sampling_probability="pi")
    if kind == "case":
        args.update(case_control=cleverly.CaseControl(prevalence=0.45))
    panel, _, sampling = kind.partition("_")
    if not sampling:
        sampling = kind
    if sampling in ("pair", "brr"):
        cols = tuple(f"rep{i}" for i in range(32))
        signs = hadamard(32)[1:17][frame.stratum.to_numpy()]
        frame[list(cols)] = ((frame.psu.to_numpy() % 2)[:, None] == (signs < 0)) * (
            2 * frame.w.to_numpy()
        )[:, None]
        args.update(
            weights="w",
            cluster="psu",
            replicates=cleverly.ReplicateDesign(
                columns=cols, type="BRR", strata="stratum" if sampling == "pair" else None, degf=16
            ),
        )
    if panel == "continuous":
        frame["Y"] = frame.u**2 / 10
    if panel in ("fixed", "binary", "continuous"):
        fixed = panel == "fixed"
        return CausalStudy(
            frame,
            design=LongitudinalTreatment(
                outcome="Y",
                baseline=("u", "v"),
                time_varying=((), ("L",)),
                treatment=("d", "d2") if fixed else ("A", "D"),
                continuous_treatment=("d", "d2") if fixed else (),
                **{k: args[k] for k in ("weights", "cluster", "replicates") if k in args},
            ),
        ).identify(
            RegimeContrast(
                {"low": (1.4, 1.4), "high": (2.6, 2.6)}
                if fixed
                else {"low": (0, 0), "high": (1, 1)},
                reference="low",
            )
        )
    if kind in ("separable", "event"):
        frame["time"] = np.minimum(4, rng.integers(1, 9, n))
        observed = (frame.time < 4) | (rng.random(n) < 0.16)
        frame["event"] = observed * rng.integers(1, 3, n)
        return CausalStudy(
            frame,
            design=cleverly.TimeToEvent(
                time="time",
                event="event",
                treatment="A",
                baseline=("u", "v"),
                grid=(1, 2, 3, 4),
                causes={1: "relapse", 2: "death"},
            ),
        ).identify(
            RegimeContrast(
                {"never": 0, "always": 1}
                if kind == "event"
                else {
                    "never": 0,
                    "split": Separable(arms={"relapse": 1, "death": 0}, first="death"),
                },
                reference="never",
                horizons=(4,),
            )
        )
    return CausalStudy(frame, design=PointTreatment(**args)).identify(target)


_FULL = "cross_fit=False (this turns off cross-fitting)"
_BOUNDS = "q_bounds=(lower, upper)"
_ZERO = "q_bounds=(0, upper)"
_DERIVATIVE = "method=CollaborativeTMLEMethod(strategy='derivative')"
_OAT = "strategy='oat', oat_design='per_arm'"
_PER_ARM = f"method=CollaborativeTMLEMethod({_OAT})"
_POINT = " (point estimate only)"
_POOLED = "method=DRTMLEMethod(reduced_crossfit='pooled')"
_DEPENDENCE = " (predictions can depend on the held-out fold)"
_GUARD = "method=DRTMLEMethod(guard=()) (ordinary TMLE)"
_PANEL = {"tmle", "sdr", "ipsi", "riesz_tmle"}
_BRR = {"tmle": None, "riesz_tmle": None, "collaborative_tmle": _DERIVATIVE}
_EXPECTED: dict[str, dict[str, str | None]] = {
    "phase": {"tmle": None},
    "case": {"tmle": None},
    "fixed": {"parametric_gformula": None},
    "fixed_pair": {},
    "fixed_brr": {},
    "binary": dict.fromkeys(_PANEL | {"gcomp", "ipw", "parametric_gformula"}),
    "binary_pair": dict.fromkeys(_PANEL),
    "binary_brr": dict.fromkeys(_PANEL),
    "pair": {**_BRR, "drtmle": f"{_POOLED}{_DEPENDENCE} or {_FULL}"},
    "brr": {**_BRR, "drtmle": None},
}


@pytest.mark.parametrize("kind", ["binary", "event", "continuous"])
def test_longitudinal_scale_settings(kind: str) -> None:
    rows = _catalog_effect(kind).available_methods()
    for row in rows:
        if not row.available:
            continue
        if kind == "continuous" and row.name in {"tmle", "sdr", "ipsi"}:
            assert row.only == f"{_BOUNDS} or {_FULL}"
        elif kind == "continuous" and row.name in {"gcomp", "riesz_tmle"}:
            assert row.only == _BOUNDS
        else:
            assert row.only is None


def test_fixed_dose_gformula_control() -> None:
    assert _catalog_effect("fixed").planned_fits("parametric_gformula").total_fits == 4


@pytest.mark.parametrize("kind", _EXPECTED)
def test_catalog_design_exclusions(kind: str, monkeypatch: pytest.MonkeyPatch) -> None:
    effect = _catalog_effect(kind)
    from cleverly.learners import crossfit, library

    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("error")
        patch.setattr(
            library, "default_library", lambda *a, **kw: pytest.fail("listing built learners")
        )
        patch.setattr(
            crossfit, "psu_balanced_folds", lambda *a, **kw: pytest.fail("listing drew folds")
        )
        patch.setattr(
            type(effect), "_counted_fits", lambda *a: pytest.fail("listing planned a fit")
        )
        patch.setattr(TMLE, "_folds", lambda *a: pytest.fail("listing drew folds"))
        rows = effect.available_methods()
    expected = _EXPECTED[kind]
    assert {r.name: (r.available, r.only) for r in rows} == {
        name: (name in expected, expected.get(name))
        for name in (
            "tmle",
            "adaptive_iptw",
            "collaborative_tmle",
            "drtmle",
            "sdr",
            "ipsi",
            "gcomp",
            "ipw",
            "parametric_gformula",
            "riesz_tmle",
            "ep",
            "atmle",
        )
    }
    _check_catalog(effect)
    if kind in ("brr", "pair"):
        method = cleverly.CollaborativeTMLEMethod(strategy="derivative")
        assert effect.planned_fits(method).total_fits == (2 if kind == "pair" else 10)
        with pytest.raises(CapabilityError) as caught:
            effect.planned_fits(
                cleverly.CollaborativeTMLEMethod(strategy="oat", oat_design="per_arm")
            )
        assert "strategy='oat'" in caught.value.refusal.condition
        assert "strategy='derivative'" in caught.value.refusal.alternative
    if kind == "phase":
        with pytest.raises(MethodConfigurationError):
            effect.planned_fits("riesz_tmle", cross_fit=False)
        with pytest.raises(MethodConfigurationError):
            effect.planned_fits("adaptive_iptw", invalid_override=True)


def _point_questions(design: str, real: bool) -> Any:
    from cleverly.bases import Linear, Modifiers

    rng = np.random.default_rng(117)
    n = 240
    frame = pd.DataFrame({k: rng.integers(0, 2, n) for k in ("A", "Y", "M", "S", "D")})
    frame["u"], frame["v"] = rng.uniform(-1, 1, (2, n))
    frame["dose"] = rng.uniform(1, 3, n)
    frame["id"] = np.arange(n) % 60
    frame["p"] = 0.5
    frame["p0"] = 0.5
    frame["w"] = rng.uniform(1, 2, n)
    if real:
        frame["Y"] = 2 + frame.Y + frame.u
    args: dict[str, Any] = {"outcome": "Y", "adjustment": ("u", "v", "S")}
    if "cluster" in design:
        args["cluster"] = "id"
    if "strata" in design:
        args["strata"] = ("S",)
    if "missing" in design:
        indicator = "M" if "distinct" in design else "D"
        frame["Y"] = frame.Y.where(frame[indicator] == 1)
        args["missingness"] = indicator
    if "negative" in design:
        frame["Y"] = frame.u
    if "restricted" in design:
        args["treatment_adjustment"] = ("u",)
    if "delta" in design:
        frame["A"] = frame.A.where(frame.D == 1)
        args["treatment_missingness"] = "D"
    if "weights" in design:
        args["weights"] = "w"
    if "known" in design:
        if "weights" in design:
            args["mechanism_law"] = "sample"
        args["treatment_probabilities"] = {0: "p0", 1: "p"}
    study = CausalStudy(frame, design=PointTreatment(treatment="A", **args))
    # Declare the modifier domain so EP tests the method instead of refusing the target.
    domain = (-6.0, 6.0) if design in ("phase", "case", "pair", "brr") else (-1.0, 1.0)
    for target in (
        ATE(),
        ATT(),
        RiskRatio(),
        OddsRatio(),
        CounterfactualMean(),
        NaturalCourseMean(),
        PopulationAttributableRisk(),
        PopulationAttributableFraction(),
        cleverly.OptimalRuleValue(),
        IncrementalMean([Incremental(2.0)]),
        MSMProjection(MSM.linear()),
        *(
            cleverly.ConditionalContrast(
                Modifiers(["u"], domains={"u": domain}), model=Linear(["u"]), scale=scale
            )
            for scale in ("difference", "log_ratio")
        ),
    ):
        yield study, target
    if (
        "delta" in design
        or ("known" in design and "weights" in design)
        or design in ("phase", "case", "pair", "brr")
    ):
        return
    direct = CausalStudy(frame, design=PointTreatment(treatment="A", intermediate="M", **args))
    for natural in (
        NaturalCourseMean(),
        PopulationAttributableRisk(),
        PopulationAttributableFraction(),
    ):
        with pytest.raises(CleverlyError):
            direct.identify(natural)
    projections = tuple(
        cleverly.ConditionalContrast(
            Modifiers(["u"], domains={"u": (-1.0, 1.0)}), model=Linear(["u"]), scale=scale
        )
        for scale in ("difference", "log_ratio")
    )
    for contrast in (ATE(), RiskRatio(), OddsRatio()):
        yield direct, ControlledDirectEffect(intermediate=1, contrast=contrast)
    if "strata" not in design:
        # Identification itself refuses a projection with both strata and an intermediate.
        for contrast in projections:
            yield direct, ControlledDirectEffect(intermediate=1, contrast=contrast)
    # Known arm probabilities do not declare a continuous treatment density.
    if design != "known":
        yield (
            CausalStudy(
                frame, design=PointTreatment(treatment="dose", treatment_kind="continuous", **args)
            ),
            cleverly.ModifiedTreatmentPolicyEffect((Shift(0.0, cap=None), Shift(0.17, cap=2.7))),
        )


def _advertised_plans(name: str, note: str) -> Any:
    """Translate the public settings in a point-method note to real preview calls."""
    from cleverly.riesz import AnalyticRepresenter

    if note == "survival_model='hazard', targeting='one_step'":
        assert name == "tmle"
        yield name, {"survival_model": "hazard", "targeting": "one_step"}
        return
    method: Any = name
    full = {"cross_fit": False}
    bounds = {"q_bounds": (-1.0, 5.0)}
    zero = {"q_bounds": (0.0, 5.0)}
    if (
        note
        == f"{_BOUNDS} for direct learning with cross-fitting, or representer=AnalyticRepresenter(), {_FULL}"
    ):
        assert name == "riesz_tmle"
        yield name, bounds
        yield name, dict(full, representer=AnalyticRepresenter())
        return
    for scale, options in (("", {}), (", " + _BOUNDS, bounds)):
        if note == f"{_POOLED}{scale}{_DEPENDENCE} or {_FULL}":
            assert name == "drtmle"
            yield DRTMLEMethod(reduced_crossfit="pooled"), options
            yield name, full
            return
        if note == f"{_PER_ARM}{scale}{_POINT} or {_FULL}":
            assert name == "collaborative_tmle"
            yield cleverly.CollaborativeTMLEMethod(strategy="oat", oat_design="per_arm"), options
            yield name, full
            return
    if note.startswith(_GUARD):
        assert name == "drtmle"
        method = DRTMLEMethod(guard=())
        note = note.removeprefix(_GUARD)
    elif note.startswith(_DERIVATIVE):
        assert name == "collaborative_tmle"
        method = cleverly.CollaborativeTMLEMethod(strategy="derivative")
        note = note.removeprefix(_DERIVATIVE)
    elif note == _OAT or note.startswith(_PER_ARM + _POINT):
        assert name == "collaborative_tmle"
        method = cleverly.CollaborativeTMLEMethod(strategy="oat", oat_design="per_arm")
        note = "" if note == _OAT else note.removeprefix(_PER_ARM + _POINT)
    settings = {
        "": [{}],
        _BOUNDS: [bounds],
        _ZERO: [zero],
        _FULL: [full],
        f"{_FULL} and {_ZERO}": [dict(full, **zero)],
        f"{_BOUNDS} or {_FULL}": [bounds, full],
        f" and either {_BOUNDS} or {_FULL}": [bounds, full],
        " and " + _ZERO: [zero],
        " and " + _FULL: [full],
        ", " + _FULL: [full],
    }
    assert note in settings, (name, note)
    for option in settings[note]:
        yield method, option


def _check_catalog(effect: Any) -> None:
    for row in effect.available_methods():
        if not row.available:
            with pytest.raises(CleverlyError) as denied:
                effect.planned_fits(row.name)
            refusal = denied.value.refusal
            assert row.only is None and row.refusal is not None
            if (
                refusal.reason is RefusalReason.INVALID_DECLARATION
                and row.refusal.reason is not RefusalReason.INVALID_DECLARATION
            ):
                # The outcome-scale check runs first. Declare a scale to reach the reason that
                # no setting removes.
                with pytest.raises(CleverlyError) as denied:
                    effect.planned_fits(row.name, q_bounds=(0.0, 5.0))
                refusal = denied.value.refusal
            assert refusal.reason == row.refusal.reason
            assert refusal.condition.endswith(row.refusal.condition)
            assert refusal.alternative == row.refusal.alternative
            assert refusal.roadmap == row.refusal.roadmap
        else:
            _check_offer(effect, row)


def _check_offer(effect: Any, row: Any) -> None:
    if row.only is None:
        effect.planned_fits(row.name)
        return
    with pytest.raises(CleverlyError):
        effect.planned_fits(row.name)
    plans = list(_advertised_plans(row.name, row.only))
    assert plans, row
    for method, options in plans:
        effect.planned_fits(method, **options)


def test_unknown_alternative_is_not_an_advertised_plan() -> None:
    with pytest.raises(AssertionError):
        list(_advertised_plans("collaborative_tmle", _DERIVATIVE + " or strategy='greedy'"))


@pytest.mark.parametrize(
    "design",
    [
        "plain",
        "cluster",
        "missing",
        "strata",
        "cluster_strata",
        "missing_strata",
        "known",
        "weights",
        "cluster_missing",
    ],
)
@pytest.mark.parametrize("real", [False, True])
def test_point_catalog_matches_previews(
    design: str, real: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from functools import lru_cache

    from cleverly.learners import library

    # Fit counting only reads the candidates. Reuse identical unfitted libraries
    # within this case while exercising every guard in the real preview.
    monkeypatch.setattr(library, "default_library", lru_cache(maxsize=32)(library.default_library))
    for study, target in _point_questions(design, real):
        if isinstance(target, cleverly.OptimalRuleValue) and (
            "missing" in design or design == "cluster_strata"
        ):
            # Identification itself refuses these learned rules, before a catalog exists.
            with pytest.raises(CleverlyError):
                study.identify(target)
            continue
        effect = study.identify(target)
        _check_catalog(effect)


def test_separable_preview_needs_joint_hazard_targeting() -> None:
    effect = _catalog_effect("separable")
    row = next(r for r in effect.available_methods() if r.name == "tmle")
    with pytest.raises(CleverlyError):
        effect.planned_fits(row.name)
    assert row.available and row.only
    assert "survival_model='hazard'" in row.only and "targeting='one_step'" in row.only
    assert (
        effect.planned_fits(row.name, survival_model="hazard", targeting="one_step").total_fits
        == 90
    )


@pytest.mark.parametrize(
    "design",
    [
        "panels",
        "small",
        "delta_missing",
        "delta_distinct_missing",
        "cluster_delta_missing",
        "phase",
        "case",
        "restricted",
        "restricted_weights",
        "restricted_missing",
        "restricted_missing_weights",
        "delta",
        "cluster_delta",
        "delta_strata",
        "delta_weights",
        "cluster_delta_strata_weights",
        "restricted_delta",
        "weights_known",
        "negative",
        "cluster_negative",
        "cluster",
        "cluster_missing",
        "pair",
        "brr",
    ],
)
def test_crossed_catalog_matches_previews(design: str, monkeypatch: pytest.MonkeyPatch) -> None:
    from functools import lru_cache

    from cleverly.learners import library

    monkeypatch.setattr(library, "default_library", lru_cache(maxsize=32)(library.default_library))
    for effect in _crossed_effects(design):
        for row in effect.available_methods():
            _check_crossed_row(effect, row)


def _crossed_effects(design: str) -> Any:
    if design == "small":
        i = np.arange(10)
        frame = pd.DataFrame(
            {"A": i % 2, "Y": i // 4 % 2, "D": (i % 4 < 2).astype(int), "u": i / 10}
        )
        frame[["A", "Y"]] = frame[["A", "Y"]].where(frame.D == 1)
        yield CausalStudy(
            frame,
            design=PointTreatment(
                treatment="A",
                outcome="Y",
                adjustment=("u",),
                treatment_missingness="D",
                missingness="D",
            ),
        ).identify(ATE())
        i = np.arange(40)
        yield CausalStudy(
            pd.DataFrame({"A": i % 2, "u": i / 40, "Y": (i / 40) ** 2}),
            design=LongitudinalTreatment(
                treatment=("A",), baseline=("u",), time_varying=((),), outcome="Y"
            ),
        ).identify(RegimeContrast({"low": (0,), "high": (1,)}, reference="low"))
        return
    if design == "panels":
        for panel in ("binary", "fixed", "continuous"):
            for suffix in ("", "_pair", "_brr"):
                effect = _catalog_effect(panel + suffix)
                _check_catalog(effect)
                yield effect
        yield _catalog_effect("event")
        yield _catalog_effect("separable")
        return
    sample = design in ("phase", "case", "pair", "brr")
    base = _catalog_effect(design)._study if sample else None
    for real in [False] if sample else [True] if "negative" in design else [False, True]:
        for study, target in _point_questions(design, real):
            if isinstance(target, cleverly.OptimalRuleValue) and (
                "missing" in design or "delta" in design
            ):
                with pytest.raises(CleverlyError):
                    study.identify(target)
                continue
            if "delta" in design and isinstance(
                target,
                (
                    ATT,
                    NaturalCourseMean,
                    PopulationAttributableRisk,
                    PopulationAttributableFraction,
                    IncrementalMean,
                ),
            ):
                with pytest.raises(CleverlyError):
                    study.identify(target)
                continue
            yield (base if sample else study).identify(target)
    if design in ("phase", "case"):
        from cleverly.interventions.learned import LearnedRule

        yield base.identify(cleverly.LearnedRuleValue(LearnedRule()))


def _check_crossed_row(effect: Any, row: Any) -> None:
    if row.available:
        _check_offer(effect, row)
        return
    assert row.refusal and row.only is None
    for method, settings in _denied_plans(row.name):
        try:
            effect.planned_fits(method, **settings)
        except CleverlyError:
            continue
        except ValueError as exc:
            if "q_bounds" in settings and effect._study.data.family == "binomial":
                assert str(exc) == "q_bounds does not apply to a binary outcome"
                continue
            # Per-arm OAT raises an unstructured error for coincident missingness.
            assert row.name == "collaborative_tmle" and method.oat_design == "per_arm"
            assert "no recorded row has a missing outcome" in str(exc)
            continue
        pytest.fail(f"{effect.estimand!r} accepts {method!r} with {settings}")


def _survival_frame() -> pd.DataFrame:
    """Two visits, an event column per visit, no censoring and a known fair treatment."""
    rng = np.random.default_rng(3)
    n = 200
    frame = pd.DataFrame({"u": rng.normal(size=n), "p0": 0.5, "p1": 0.5})
    first = rng.random(n) < 0.25
    frame["A1"] = rng.integers(0, 2, n)
    frame["A2"] = pd.Series(rng.integers(0, 2, n), dtype=float).where(~first)
    frame["Y1"] = first.astype(int)
    frame["Y2"] = (first | (rng.random(n) < 0.3)).astype(int)
    frame["A"], frame["time"] = frame.A1, np.where(first, 1, 2)
    frame["event"] = frame.Y2
    frame["B"], frame["L"] = rng.integers(0, 2, (2, n))
    frame["score"] = frame.u**2 / 10
    return frame


def _check_rows(effect: Any) -> dict[str, Any]:
    """The rows of the listing by name, each checked against the preview in both directions."""
    rows = {row.name: row for row in effect.available_methods()}
    for row in rows.values():
        _check_crossed_row(effect, row)
    return rows


@pytest.mark.parametrize("tilt", [False, True])
def test_restricted_means_leave_ipsi_out(tilt: bool) -> None:
    from cleverly.study import RESTRICTED_IPSI_REFUSAL

    study = CausalStudy(
        _survival_frame(),
        design=LongitudinalTreatment(
            outcome=("Y1", "Y2"),
            treatment=("A1", "A2"),
            baseline=("u",),
            time_varying=((), ()),
        ),
    )
    plans: dict[str, Any] = {"low": (0, 0), "high": Incremental(2.0) if tilt else (1, 1)}
    targeted = set() if tilt else {"tmle", "sdr"}
    for restricted in ((), (2,)):
        effect = study.identify(RegimeMean(plans, restricted_horizons=restricted))
        rows = _check_rows(effect)
        available = {name for name, row in rows.items() if row.available}
        if restricted:
            assert available == targeted
            assert rows["ipsi"].refusal == RESTRICTED_IPSI_REFUSAL
            with pytest.raises(CapabilityError) as caught:
                effect.estimate(method="ipsi")
            assert caught.value.refusal.alternative == RESTRICTED_IPSI_REFUSAL.alternative
        else:
            assert {"ipsi", *targeted} <= available
    # The settings that the refusal says to leave out are the ones that rmst() cannot take.
    asked = {"horizons": (2,), "restricted_horizons": (2,)}
    named = re.findall(r"(\w+)=", RESTRICTED_IPSI_REFUSAL.alternative.split(", fit")[0])
    kept = {name: value for name, value in asked.items() if name not in named}
    result = study.identify(RegimeMean(plans, **kept)).estimate(
        method="ipsi",
        outcome_learner=sklearn.linear_model.LinearRegression(),
        pseudo_learner=sklearn.linear_model.LinearRegression(),
        treatment_learner=sklearn.linear_model.LogisticRegression(),
    )
    assert np.isfinite(result.rmst("high", 2).psi)


def test_a_markov_order_leaves_the_parametric_gformula_out() -> None:
    from cleverly.longitudinal.estimator import GFORMULA_MARKOV_REFUSAL

    for order in (None, 0):
        design = LongitudinalTreatment(
            outcome="Y1",
            treatment=("A", "B"),
            baseline=("u",),
            time_varying=((), ("L",)),
            markov_order=order,
        )
        effect = CausalStudy(_survival_frame(), design=design).identify(
            RegimeContrast({"low": (0, 0), "high": (1, 1)}, reference="low")
        )
        row = _check_rows(effect)["parametric_gformula"]
        assert row.available == (order is None)
        assert row.refusal == (None if order is None else GFORMULA_MARKOV_REFUSAL)


@pytest.mark.parametrize("outcome", ["Y1", "score"])
def test_mediation_scale_settings(outcome: str) -> None:
    study = CausalStudy(
        _survival_frame(),
        design=cleverly.MediatedTreatment(
            outcome=outcome, treatment="A", mediators=("L",), adjustment=("u",)
        ),
    )
    for target in (
        cleverly.InterventionalMediation(),
        cleverly.NaturalMediation(),
        cleverly.IncrementalMediation((Incremental(2.0),)),
    ):
        effect = study.identify(target)
        assert _check_rows(effect)["tmle"].only == (None if outcome == "Y1" else _BOUNDS)
        if outcome == "score":
            for settings in ({}, {"cross_fit": False}):
                with pytest.raises(DataError):
                    effect.planned_fits("tmle", **settings)


def test_a_known_baseline_treatment_is_tilted_over_a_time_grid() -> None:
    """Only the baseline decision of a time-to-event design has a declared mechanism.

    Under a fair known treatment, doubling the odds treats two thirds, so the weights are 4/3
    and 2/3. Nobody is censored, so the weighted share of early events is the IPW risk.
    """
    frame = _survival_frame()
    for known in (None, {0: "p0", 1: "p1"}):
        study = CausalStudy(
            frame,
            design=cleverly.TimeToEvent(
                time="time",
                event="event",
                treatment="A",
                baseline=("u",),
                treatment_probabilities=known,
            ),
        )
        effect = study.identify(IncrementalMean((Incremental(2.0),)))
        available = {name for name, row in _check_rows(effect).items() if row.available}
        fits = {"tmle", "gcomp", "ipw"} if known else set()
        assert available == {"parametric_gformula", *fits}
    result = effect.estimate(method="ipw")
    weights = np.where(frame.A == 1, 4 / 3, 2 / 3)
    for time in (1, 2):
        risk = np.average(frame[f"Y{time}"], weights=weights)
        assert result.estimates[f"risk_regimen[odds x2 @ t={time}]"].psi == pytest.approx(risk)


def test_the_gformula_is_offered_only_for_a_treatment_it_can_draw() -> None:
    """It simulates the natural treatment of every unit at a tilted node with two levels."""
    frame = _survival_frame()
    frame["C"] = np.arange(len(frame)) % 3
    frame["q0"] = frame.p0.where(frame.Y1 == 0)

    def offered(design: Any, plan: Any) -> set[str]:
        effect = CausalStudy(frame, design=design).identify(RegimeMean({"plan": plan}))
        return {name for name, row in _check_rows(effect).items() if row.available}

    def panel(**settings: Any) -> Any:
        fields = {
            "outcome": ("Y1", "Y2"),
            "treatment": ("A1", "A2"),
            "baseline": ("u",),
            "time_varying": ((), ()),
        }
        return LongitudinalTreatment(**{**fields, **settings})

    late = (0, Incremental(2.0))
    assert "parametric_gformula" in offered(panel(), late)
    # A unit with an event at the first visit has no declared probability at the second.
    partial = panel(treatment_probabilities={"A2": {0: "q0", 1: "q0"}})
    assert "parametric_gformula" not in offered(partial, late)
    assert "parametric_gformula" in offered(partial, (0, 1))
    # A three-arm decision.
    arms = {"outcome": "Y1", "treatment": ("C",), "time_varying": ((),)}
    tilt = Incremental({1: 2.0})
    assert "parametric_gformula" not in offered(panel(**arms), (tilt,))
    assert "parametric_gformula" in offered(panel(**arms), (1,))


def test_the_gformula_is_not_offered_for_a_visit_with_a_flag_and_a_dose() -> None:
    from cleverly.longitudinal.estimator import GFORMULA_MIXED_NODE_REFUSAL

    from ..longitudinal_mtp import MIXED_COLUMNS, mixed_regimens

    rng = np.random.default_rng(31)
    frame = pd.DataFrame({name: rng.integers(2, size=120) for name in ("Y", "F1", "F2", "W", "L2")})
    frame["D1"], frame["D2"] = rng.random((2, 120))
    study = CausalStudy(frame, design=LongitudinalTreatment(**MIXED_COLUMNS))
    effect = study.identify(RegimeMean(mixed_regimens(("dose up",))))
    row = {row.name: row for row in effect.available_methods()}["parametric_gformula"]
    assert row.refusal == GFORMULA_MIXED_NODE_REFUSAL
    for call in (effect.planned_fits, effect.estimate):
        with pytest.raises(CapabilityError):
            call(method="parametric_gformula")


@pytest.mark.parametrize("known", [False, True])
@pytest.mark.parametrize("causes", [None, {1: "relapse", 2: "death"}])
def test_a_held_treatment_has_no_later_decision(known: bool, causes: Any) -> None:
    frame = _survival_frame()
    if causes:
        frame["event"] *= 1 + frame.B
    study = CausalStudy(
        frame,
        design=cleverly.TimeToEvent(
            time="time",
            event="event",
            treatment="A",
            baseline=("u",),
            causes=causes,
            treatment_probabilities={0: "p0", 1: "p1"} if known else None,
        ),
    )
    with pytest.raises(CapabilityError, match="declares 2 nodes") as caught:
        study.identify(RegimeMean({"late": (0, Incremental(2.0))}))
    assert caught.value.refusal.reason == RefusalReason.DIFFERENT_ESTIMAND
    repeated = _check_rows(study.identify(RegimeMean({"always": (1, 1)})))
    assert repeated["tmle"].available


def _denied_plans(name: str) -> Any:
    """Cross every method-specific escape route with both splits and both scales."""
    from itertools import product

    from cleverly.riesz import AnalyticRepresenter

    methods: list[Any] = [name]
    extras: list[dict[str, Any]] = [{}]
    if name == "collaborative_tmle":
        collaborative = cleverly.CollaborativeTMLEMethod
        methods.extend(
            [
                collaborative(strategy="derivative"),
                collaborative(strategy="oat", oat_design="per_arm"),
                collaborative(strategy="oat", oat_design="shared"),
                collaborative(strategy="ordered"),
                collaborative(strategy="discrete", candidates=(("u",),)),
                collaborative(strategy="lasso"),
                collaborative(strategy="learners", treatment_candidates=()),
            ]
        )
    if name == "drtmle":
        methods.extend(
            [
                DRTMLEMethod(guard=()),
                DRTMLEMethod(reduced_crossfit="pooled"),
                DRTMLEMethod(guard=(), reduced_crossfit="pooled"),
            ]
        )
    if name == "riesz_tmle":
        extras.append({"representer": AnalyticRepresenter()})
    if name == "tmle":
        extras.append({"survival_model": "hazard", "targeting": "one_step"})
    for method, extra, split, bounds in product(
        methods,
        extras,
        ({}, {"cross_fit": False}, {"cross_fit": True}),
        ({}, {"q_bounds": (0.0, 5.0)}, {"q_bounds": (-1.0, 5.0)}),
    ):
        yield method, {**extra, **split, **bounds}


@pytest.mark.parametrize("design", ["cluster", "cluster_missing", "cluster_delta"])
def test_cluster_alternatives_keep_the_declared_question(design: str) -> None:
    ordinary = (
        "Keep the clusters. Use ordinary TMLE (method='tmle') with settings that fit this design."
    )
    for study, target in _point_questions(design, True):
        if not isinstance(target, (ATE, RiskRatio, cleverly.ConditionalContrast)):
            continue
        if isinstance(target, ATE) and design != "cluster_delta":
            continue
        if isinstance(target, cleverly.ConditionalContrast) and design != "cluster":
            continue
        effect = study.identify(target)
        row = next(r for r in effect.available_methods() if r.name == "collaborative_tmle")
        method = cleverly.CollaborativeTMLEMethod(strategy="oat", oat_design="per_arm")
        with pytest.raises(CapabilityError) as caught:
            effect.planned_fits(method, cross_fit=False)
        assert row.refusal and row.refusal.alternative == caught.value.refusal.alternative
        if isinstance(target, RiskRatio):
            with pytest.raises(CapabilityError) as denied:
                effect.planned_fits("tmle", cross_fit=False)
            if design == "cluster_delta":
                assert row.refusal == denied.value.refusal
            else:
                assert row.refusal.alternative == denied.value.refusal.condition
        else:
            assert row.refusal.alternative == ordinary
            effect.planned_fits(
                "tmle",
                cross_fit=False,
                **(
                    {"q_bounds": (0.0, 5.0)}
                    if isinstance(target, cleverly.ConditionalContrast)
                    and target.scale == "log_ratio"
                    else {}
                ),
            )


@pytest.mark.parametrize(
    "request_args",
    [
        {"estimands": value}
        for value in (42, None, "unknown", [], [[]], ["ate", 42], ["ate", "unknown"])
    ]
    + [{"effect_modification": "bad"}],
)
def test_cluster_refusal_precedes_target_validation(request_args: dict[str, Any]) -> None:
    from cleverly.estimators.ctmle import CTMLE

    study, _ = next(_point_questions("cluster", False))
    with pytest.raises(CapabilityError) as caught:
        CTMLE(**request_args)._planned_fits(study.data)
    refusal = caught.value.refusal
    assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP
    assert refusal.roadmap == "F22"
    assert refusal.alternative == (
        "Keep the clusters. Use ordinary TMLE (method='tmle') with settings that fit this design."
    )


@pytest.mark.parametrize(
    "names, derivative",
    [
        (["ey_obs"], False),
        (["par"], False),
        (["paf"], False),
        (["ate", "par"], False),
        (["ate", "ey_obs"], False),
        (["ate", "paf"], False),
        (["ate", "att"], False),
        (["ate", "rr"], True),
        ("all", False),
    ],
)
def test_cluster_advice_checks_every_missing_outcome_target(
    names: list[str] | str, derivative: bool
) -> None:
    from cleverly.estimators.ctmle import CTMLE

    study, _ = next(_point_questions("cluster_missing", False))
    with pytest.raises(CapabilityError) as caught:
        CTMLE(estimands=names)._planned_fits(study.data)
    refusal = caught.value.refusal
    assert refusal.roadmap == "F22"
    assert ("strategy='derivative'" in refusal.alternative) is derivative
    engine = CTMLE(estimands=names, strategy="derivative", cross_fit=False)
    if derivative:
        engine._planned_fits(study.data)
    else:
        with pytest.raises(CapabilityError):
            engine._planned_fits(study.data)
        with pytest.raises(CapabilityError):
            CTMLE(estimands=names, strategy="derivative")._planned_fits(study.data)


def test_coincident_missingness_requires_recorded_nonrespondents() -> None:
    study, target = next(_point_questions("delta_missing", False))
    effect = study.identify(target)
    rows = {row.name: row for row in effect.available_methods()}
    assert {name: row.only for name, row in rows.items() if row.available} == {
        "tmle": _FULL,
        "adaptive_iptw": _FULL,
        "drtmle": _FULL,
    }
    oat = cleverly.CollaborativeTMLEMethod(strategy="oat", oat_design="per_arm")
    refusal = rows["collaborative_tmle"].refusal
    assert refusal.reason.value == "invalid_declaration"
    for call in (effect.planned_fits, effect.estimate):
        with pytest.raises(CapabilityError) as caught:
            call(oat, cross_fit=False)
        assert caught.value.refusal == refusal
        assert str(caught.value) == refusal.condition
        with pytest.raises(CapabilityError) as split:
            call(oat, cross_fit=True, n_folds=2)
        assert split.value.refusal.reason.value == "implementation_gap"


def test_crossed_catalog_rejects_false_exclusion_with_joint_settings() -> None:
    study, target = next(
        (study, target)
        for study, target in _point_questions("delta", True)
        if isinstance(target, cleverly.ConditionalContrast) and target.scale == "log_ratio"
    )
    effect = study.identify(target)
    rows = {row.name: row for row in effect.available_methods()}
    assert rows["tmle"].available and rows["tmle"].only == f"{_FULL} and {_ZERO}"
    denied = dataclasses.replace(
        rows["tmle"], available=False, only=None, refusal=rows["ep"].refusal
    )
    with pytest.raises(pytest.fail.Exception, match="accepts"):
        _check_crossed_row(effect, denied)


def test_negative_outcome_precludes_log_ratio_even_in_sample() -> None:
    for study, target in _point_questions("negative", True):
        if isinstance(target, cleverly.ConditionalContrast) and target.scale == "log_ratio":
            curve = study.identify(dataclasses.replace(target, model=None))
            ep = next(r for r in curve.available_methods() if r.name == "ep")
            assert not ep.available and "negative" in ep.refusal.condition
            rows = {r.name: r for r in study.identify(target).available_methods()}
            for name in ("tmle", "collaborative_tmle", "ep"):
                assert not rows[name].available
                assert "negative" in rows[name].refusal.condition
                assert "different question" in rows[name].refusal.alternative
            return
    pytest.fail("missing log-ratio fixture")
