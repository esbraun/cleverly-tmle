r"""Where the omitted-variable bound stops, and what it says it is missing.

Chernozhukov, Cinelli, Newey, Sharma and Syrgkanis (2026) derive the bound under a
consistently estimated treatment mechanism and a complete outcome.  Several shipped fits
fall outside what this package implements, and each one reported a robustness value with
nothing in the report to say so: a DR-TMLE fit, a collaborative TMLE fit, a fit with a
response mechanism, a fit with an intermediate variable, and a median-combined repeated
fit whose capability rows said available.  This module pins the refusals that replaced
those numbers, and the arithmetic witnesses that say what the numbers were.

The instruments differ because the claims differ.

*   The refusals are pinned against :func:`fit_wide_bound_refusal` itself rather than
    against a respelt sentence, and every entry point is asked for the same fit, because
    the defect was one surface refusing while three others computed.
*   Witness 4 is an *inequality* on one instrument law.  It computes the number the
    C-TMLE refusal now blocks, through :func:`_elements_for`, and shows it is smaller than
    the plain fit's.  Delete the ``collaborative_tmle`` rule and the public call stops
    raising, which is the nonzero control: the test fails on the ``pytest.raises`` rather
    than on a tolerance.
*   Witness 5 and the conditional-effect witness are *exact*.  :mod:`tests.discrete_law`
    has a known :math:`\nu_0^2`, and a mechanism pinned to known wrong values makes every
    term of the Riesz identity a closed form of the law.  Each wrong mechanism moves the
    doubly robust estimate away from the plug-in, so a score that squared the fitted
    representer twice, or read the fitted mechanism where the identity needs the observed
    arm, fails by a visible margin rather than by a tolerance.
"""

from __future__ import annotations

import copy
import inspect
import pickle
import re
from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from cleverly import ATE, CausalStudy, NaturalCourseMean, PointTreatment
from cleverly._inference_status import STATUS_RECORDS
from cleverly._summary._estimates import without_roadmap
from cleverly._summary.vocabulary import NOTE_TEXTS
from cleverly.assessment import AssessmentStatus
from cleverly.datasets import (
    make_binary_outcome,
    make_instrument,
    make_linear_ate,
    make_missing_outcome,
    make_nonlinear_ate,
    make_shift_dose,
)
from cleverly.estimators import CTMLE, DRTMLE, TMLE
from cleverly.exceptions import CapabilityError, DataError, RefusalReason
from cleverly.interventions import Incremental, Shift
from cleverly.msm import MSM
from cleverly.sensitivity.omitted_variable import (
    _FIT_WIDE_BOUND_RULES,
    NU2_ESTIMATORS,
    OMITTED_VARIABLE_OPERATIONS,
    SensitivityBounds,
    _elements_for,
    benchmark,
    contour_data,
    fit_wide_bound_refusal,
    omitted_variable_bounds,
    resolve_parameter,
    robustness_value,
    sensitivity_elements,
)
from tests import discrete_law as law
from tests import discrete_law_mar
from tests.conftest import (
    FAST_KWARGS,
    IN_SAMPLE,
    ConstantProbability,
    OracleMissingness,
    OracleOutcome,
    OracleTreatment,
    fast_tmle,
    linear_in_sample,
)
from tests.unit._direct_effect_support import cde_frame, fit_cde
from tests.unit._exact_sensitivity_support import binary_oracle_fit

# --------------------------------------------------------------------------- the fits


class PinnedMechanism:
    """A wrong mechanism that varies with ``W``, duck-typed for :class:`OracleTreatment`.

    A constant mechanism makes the fitted representer ``+-2`` on every row, so the doubly
    robust estimate and the plug-in agree and a witness cannot tell them apart.  Three
    distinct wrong values, none of them the law's, break that tie.
    """

    def __init__(self, g: tuple[float, ...]) -> None:
        self.g = np.asarray(g, dtype=float)

    def propensity(self, covariates: Any) -> Any:
        return self.g[np.rint(np.asarray(covariates, dtype=float).reshape(-1)).astype(int)]


#: ``g_hat(w)`` for the three levels of :data:`tests.discrete_law.P_W`.  The law's own
#: values are ``(0.4, 0.6, 0.25)``.  These are the values of the reviewer's probe.
WRONG_MECHANISM: tuple[float, ...] = (0.5, 0.3, 0.6)


def _blocked(result: Any, nu2_estimator: str = "auto") -> Any:
    """The ``ate`` elements a refusal blocks: :func:`sensitivity_elements` minus its rule table.

    Every entry point reaches :func:`_elements_for` once :func:`fit_wide_bound_refusal`
    returns ``None``.  Called directly, it yields the number the refusal withholds, which
    is what each witness below measures.
    """
    return _elements_for(result, result.repeats[0], resolve_parameter(result, "ate"), nu2_estimator)


@pytest.fixture(scope="module")
def plain_fit() -> Any:
    """A complete-outcome arm-indexed fit, which the bound answers for."""
    frame, _ = make_linear_ate(n=400, seed=90)
    return (
        fast_tmle(**IN_SAMPLE, estimands=("ate",)).fit(frame, outcome="Y", treatment="A").single()
    )


@pytest.fixture(scope="module")
def drtmle_fit() -> Any:
    """A DR-TMLE fit of the exact law at the pinned :data:`WRONG_MECHANISM`.

    One fixture answers two questions.  It is a ``drtmle`` fit, so it pins that refusal;
    and its mechanism is wrong by a known amount, so the number the refusal blocks is the
    closed form witness 5 asserts.
    """
    return (
        DRTMLE(
            outcome_learner=OracleOutcome(law.DiscreteLaw()),
            treatment_learner=OracleTreatment(PinnedMechanism(WRONG_MECHANISM)),
            reduced_outcome_learner=LinearRegression(),
            reduced_mechanism_residual_learner=LinearRegression(),
            reduced_treatment_learner=LinearRegression(),
            estimands=("ate",),
            cross_fit=False,
            simultaneous=False,
            random_state=0,
        )
        .fit(law.frame(), outcome="Y", treatment="A", covariates=["W"])
        .single()
    )


@pytest.fixture(scope="module")
def instrument_pair() -> tuple[Any, Any]:
    """The plain and collaborative fits of one instrument law, in that order."""
    frame, _ = make_instrument(n=2000, seed=44)
    plain = (
        fast_tmle(**IN_SAMPLE, estimands=("ate",)).fit(frame, outcome="Y", treatment="A").single()
    )
    collaborative = (
        CTMLE(**FAST_KWARGS, **IN_SAMPLE, estimands=("ate",), selection_folds=3)
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )
    return plain, collaborative


@pytest.fixture(scope="module")
def collaborative_fit(instrument_pair: tuple[Any, Any]) -> Any:
    return instrument_pair[1]


@pytest.fixture(scope="module")
def response_fit() -> Any:
    """An arm-indexed fit that models response, which the bound covers since X82 part G."""
    frame, _ = make_missing_outcome(n=500, seed=91)
    return (
        fast_tmle(**IN_SAMPLE, estimands=("ate",))
        .fit(frame, outcome="Y", treatment="A", delta="Delta")
        .single()
    )


@pytest.fixture(scope="module")
def intermediate_fit() -> Any:
    """The controlled direct effect at ``Z = 0``, which the bound covers since X82 part G."""
    return fit_cde(cde_frame(), ("ate",))[0.0]


@pytest.fixture(scope="module")
def repeated_fit() -> Any:
    """A median over two cross-fitting draws, which the bound admits since X82 part G."""
    frame, _ = make_binary_outcome(n=400, seed=17)
    return fast_tmle(repeats=2, estimands=("ate",)).fit(frame, outcome="Y", treatment="A").single()


@pytest.fixture(scope="module")
def ipsi_fit() -> Any:
    """A real incremental fit, whose estimand contains the mechanism."""
    frame, _ = make_nonlinear_ate(n=300, seed=0)
    return (
        TMLE(**{**FAST_KWARGS, **IN_SAMPLE}, incremental=[Incremental(1.0), Incremental(2.0)])
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


@pytest.fixture(scope="module")
def shift_fit() -> Any:
    """A real modified-treatment-policy fit on a continuous dose."""
    frame, _ = make_shift_dose(n=300, seed=0)
    return (
        TMLE(**linear_in_sample(policies=[Shift(0.0, cap=None), Shift(0.5, cap=5.0)]))
        .fit(frame, outcome="Y", treatment="A", covariates=["W1", "W2", "W3"])
        .single()
    )


@pytest.fixture(scope="module")
def msm_fit() -> Any:
    """A real point-treatment working-model fit."""
    frame, _ = make_linear_ate(n=300, seed=0)
    return (
        TMLE(**{**FAST_KWARGS, **IN_SAMPLE}, msm=MSM.linear())
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


@pytest.fixture(scope="module")
def msm_logit_fit() -> Any:
    """A working model under a logit link, whose coefficient is not linear in the regression."""
    frame, _ = make_binary_outcome(n=300, seed=3)
    return (
        TMLE(**{**FAST_KWARGS, **IN_SAMPLE}, msm=MSM.linear(link="logit"))
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


@pytest.fixture(scope="module")
def natural_course_fit() -> Any:
    """The missing-outcome natural-course mean, whose tilt rows are unavailable too."""
    mar = discrete_law_mar.DiscreteLaw()
    study = CausalStudy(
        discrete_law_mar.frame(),
        design=PointTreatment(outcome="Y", treatment="A", adjustment=("W",), missingness="Delta"),
    )
    return study.identify(NaturalCourseMean()).estimate(
        outcome_learner=OracleOutcome(mar),
        treatment_learner=OracleTreatment(mar),
        missingness_learner=OracleMissingness(mar),
        cross_fit=False,
        simultaneous=False,
    )


@pytest.fixture(scope="module")
def ratio_only_fit() -> Any:
    """An arm-indexed fit that reports ratios alone, so the bound has no parameter here."""
    frame, _ = make_binary_outcome(n=400, seed=92)
    return (
        fast_tmle(**IN_SAMPLE, estimands=("rr", "or"))
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


#: The refused fits, with the covariate :func:`benchmark` would have dropped.  The
#: covariate is carried beside the fit because ``benchmark`` is the one entry point that
#: takes an argument the fit's own columns decide.  Every one is a real fit of its kind,
#: so each rule is reached through the fields a fit sets rather than through a tampered
#: configuration.
REFUSED_FITS: tuple[tuple[str, str], ...] = (
    ("drtmle_fit", "W"),
    ("collaborative_fit", "W1"),
    ("ipsi_fit", "W1"),
    ("msm_logit_fit", "W1"),
    ("ratio_only_fit", "W1"),
)

#: Every public entry point that reaches :func:`sensitivity_elements`, called the way a
#: user would.  The defect was that each of the five computed its own way in; a rule that
#: only ``elements`` consulted would leave the other four reporting numbers.
ENTRY_POINTS: dict[str, Any] = {
    "elements": lambda result, covariate: sensitivity_elements(result, "ate"),
    "omitted_variable_bounds": lambda result, covariate: omitted_variable_bounds(result, "ate"),
    "robustness_value": lambda result, covariate: robustness_value(result, "ate"),
    "contour_data": lambda result, covariate: contour_data(result, "ate", grid_size=3),
    "benchmark": lambda result, covariate: benchmark(result, [covariate], estimand="ate"),
}


class TestOneRefusalReachesEveryEntryPoint:
    """The defect: five entry points, each with its own way into the elements.

    ``benchmark`` matters most here. It refits the whole model, so a refusal it reached
    only through its own second call would have paid for a fit before saying no.
    """

    @pytest.mark.parametrize(("fixture", "covariate"), REFUSED_FITS)
    @pytest.mark.parametrize("entry", sorted(ENTRY_POINTS))
    def test_every_entry_point_raises_the_rule_tables_own_reason(
        self, request: pytest.FixtureRequest, fixture: str, covariate: str, entry: str
    ) -> None:
        result = request.getfixturevalue(fixture)
        with pytest.raises(CapabilityError) as refusal:
            ENTRY_POINTS[entry](result, covariate)
        assert str(refusal.value) == fit_wide_bound_refusal(result).message()

    @pytest.mark.parametrize(("fixture", "covariate"), REFUSED_FITS)
    def test_the_five_declared_rows_carry_that_same_reason(
        self, request: pytest.FixtureRequest, fixture: str, covariate: str
    ) -> None:
        result = request.getfixturevalue(fixture)
        expected = fit_wide_bound_refusal(result)
        assert expected is not None
        for operation in OMITTED_VARIABLE_OPERATIONS:
            row = result.sensitivity.capability(operation)
            assert not row.available, operation
            assert row.status is AssessmentStatus.UNAVAILABLE, operation
            assert row.refusal == expected, operation

    def test_an_unrefused_fit_still_answers_every_entry_point(self, plain_fit: Any) -> None:
        """The nonzero control. A rule table that refused everything would pass above."""
        assert fit_wide_bound_refusal(plain_fit) is None
        assert sensitivity_elements(plain_fit, "ate").nu2 > 0
        assert robustness_value(plain_fit, "ate")["rv"] > 0
        assert omitted_variable_bounds(plain_fit, "ate").max_bias > 0
        assert len(contour_data(plain_fit, "ate", grid_size=3)) == 9
        for operation in OMITTED_VARIABLE_OPERATIONS:
            row = plain_fit.sensitivity.capability(operation)
            assert row.available and row.reason is None, operation


class TestEachReasonNamesTheMissingResult:
    """Correction 2. "Not implemented" alone tells a reader nothing about the science."""

    @pytest.mark.parametrize(
        ("fixture", "phrase"),
        [
            ("drtmle_fit", "no nu^2 estimate for a 'drtmle' fit"),
            ("collaborative_fit", "no nu^2 estimate for a 'collaborative_tmle' fit"),
        ],
    )
    def test_the_reason_names_the_result_the_package_does_not_have(
        self, request: pytest.FixtureRequest, fixture: str, phrase: str
    ) -> None:
        refusal = fit_wide_bound_refusal(request.getfixturevalue(fixture))
        assert refusal is not None
        reason = refusal.message()
        assert phrase in reason
        assert "not implemented" not in reason

    def test_the_collaborative_reason_names_the_conditioning_set(
        self, collaborative_fit: Any
    ) -> None:
        """``E[alpha_W | A]`` holds only for an empty selection; the set is part of it."""
        refusal = fit_wide_bound_refusal(collaborative_fit)
        assert refusal is not None
        reason = refusal.message()
        assert "E[alpha_W | A, V]" in reason
        assert "W_S" in reason
        # The representer is that average only where the working mechanism is P(A | V).
        assert "Where the working mechanism is P(A | V) in the limit" in reason

    def test_a_real_incremental_fit_hears_its_own_reason(self, ipsi_fit: Any) -> None:
        """The axis is the one the fit records, not one written into its configuration."""
        assert ipsi_fit.config.parameter_axis == "ipsi"
        refusal = fit_wide_bound_refusal(ipsi_fit)
        assert refusal is not None
        reason = refusal.message()
        assert "indexed by 'ipsi'" in reason
        assert "part of the estimand" in reason
        assert "well posed" not in reason

    def test_a_real_msm_fit_is_admitted(self, msm_fit: Any) -> None:
        """Nonzero control: X82 part G covers this axis, so no fit-wide rule refuses it."""
        assert fit_wide_bound_refusal(msm_fit) is None
        for name in msm_fit.estimates:
            assert sensitivity_elements(msm_fit, name).nu2 > 0, name

    @pytest.mark.parametrize("nu2_estimator", ["doubly_robust", "plugin"])
    def test_a_continuous_dose_shift_is_refused(self, shift_fit: Any, nu2_estimator: str) -> None:
        """The dose has no atoms, so the shift's representer is a fitted density ratio."""
        refusal = fit_wide_bound_refusal(shift_fit)
        assert refusal is not None
        assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert "continuous dose" in refusal.message()
        assert "dose_atoms" in refusal.message()
        with pytest.raises(CapabilityError, match="continuous dose"):
            sensitivity_elements(shift_fit, "ey_policy[+0.5]", nu2_estimator=nu2_estimator)

    def test_a_non_identity_msm_names_its_link(self, msm_logit_fit: Any) -> None:
        refusal = fit_wide_bound_refusal(msm_logit_fit)
        assert refusal is not None
        assert "link='logit'" in refusal.message()
        assert "no Riesz representer" in refusal.message()

    @pytest.mark.parametrize("fixture", ["drtmle_fit", "collaborative_fit"])
    def test_a_mechanism_refusal_names_the_assumption_it_lacks(
        self, request: pytest.FixtureRequest, fixture: str
    ) -> None:
        refusal = fit_wide_bound_refusal(request.getfixturevalue(fixture))
        assert refusal is not None
        reason = refusal.message()
        assert "does not assume a consistent treatment mechanism" in reason
        assert "standard error" in reason

    def test_a_natural_course_fit_reports_no_linear_arm_parameter(
        self, natural_course_fit: Any
    ) -> None:
        """A natural-course fit reports ``ey_obs`` alone, so the parameter rule refuses it.

        The response mechanism no longer refuses the bound (X82 part G).  The tilt still
        answers for ``ey_obs``; the tipping search waits only for the level's threshold.
        """
        refusal = fit_wide_bound_refusal(natural_course_fit)
        assert refusal == dict(_FIT_WIDE_BOUND_RULES)["bound_parameters"](natural_course_fit)
        assert natural_course_fit.sensitivity.capability("missingness").available
        tipping = natural_course_fit.sensitivity.capability("tipping_gamma")
        assert tipping.requires_arguments == ("null_hypothesis",)


class TestTheRuleTableIsOrderedAndEveryRuleIsReachable:
    """The names are the introspection contract, so the order is pinned without a message.

    ``longitudinal`` first is not a preference. ``LongitudinalData`` declares no
    ``has_missing_outcome``, so the response rule would raise ``AttributeError`` on a
    longitudinal result instead of refusing it, and the message a user reads would be a
    traceback.
    """

    def test_the_declared_order_is_the_one_the_rules_assume(self) -> None:
        assert [name for name, _ in _FIT_WIDE_BOUND_RULES] == [
            "longitudinal",
            "sampling_design",
            "drtmle",
            "adaptive_iptw",
            "collaborative_tmle",
            "parameter_axis",
            "bound_parameters",
        ]

    def test_the_longitudinal_reason_is_the_literal_the_facade_published(self) -> None:
        rules = dict(_FIT_WIDE_BOUND_RULES)

        class Elsewhere:
            assessment_family = "longitudinal"

        refusal = rules["longitudinal"](Elsewhere())
        assert refusal.condition == (
            "no longitudinal sensitivity derivation is registered: the bound needs a "
            "per-period latent law that identifies the bias of a sequential g-formula target "
            "(docs/roadmap.md F16 tracks this stop)."
        )
        assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP
        assert refusal.roadmap == "F16"

    def test_a_later_rule_placed_before_longitudinal_would_have_raised(self) -> None:
        """Why the order is a contract rather than a preference.

        A longitudinal result answers no ``config.parameter_axis``, so this is what the
        axis rule would meet if ``longitudinal`` were moved after it.
        """
        rules = dict(_FIT_WIDE_BOUND_RULES)

        class Elsewhere:
            assessment_family = "longitudinal"
            data = object()

        with pytest.raises(AttributeError):
            rules["parameter_axis"](Elsewhere())
        assert fit_wide_bound_refusal(Elsewhere()) is not None

    @pytest.mark.parametrize(
        ("rule", "fixture", "tamper"),
        [
            ("drtmle", "plain_fit", {"fitted_method": "drtmle"}),
            ("collaborative_tmle", "plain_fit", {"fitted_method": "collaborative_tmle"}),
            ("parameter_axis", "plain_fit", {"parameter_axis": "rr_tilt"}),
            ("bound_parameters", "ratio_only_fit", {}),
        ],
    )
    def test_each_rule_is_the_one_a_matching_fit_reaches(
        self,
        request: pytest.FixtureRequest,
        rule: str,
        fixture: str,
        tamper: dict[str, str],
    ) -> None:
        result = request.getfixturevalue(fixture)
        if "parameter_axis" in tamper:
            result = replace(result, config=replace(result.config, **tamper))
        elif tamper:
            result = replace(result, **tamper)
        own = dict(_FIT_WIDE_BOUND_RULES)[rule](result)
        assert own is not None
        assert fit_wide_bound_refusal(result) == own


class TestAnArmIndexedFitWithNoLinearParameter:
    """Conflict (a): the old message contradicted itself on a fit that has arms.

    A fit reporting only ratios is indexed by arms. It heard that "a fit whose
    counterfactuals are not arms does not have" a Riesz representer, which is a statement
    about a different fit.
    """

    def test_it_is_refused_as_arm_indexed_and_reporting_no_linear_estimand(
        self, ratio_only_fit: Any
    ) -> None:
        assert ratio_only_fit.config.parameter_axis == "arm"
        with pytest.raises(CapabilityError) as refusal:
            sensitivity_elements(ratio_only_fit, "ate")
        message = str(refusal.value)
        assert "arm-indexed fit reported none of them" in message
        assert "counterfactuals are not arms" not in message

    def test_a_ratio_request_keeps_the_pointer_to_the_evalue(self, ratio_only_fit: Any) -> None:
        with pytest.raises(CapabilityError, match=r"sensitivity\.evalue\(\)"):
            sensitivity_elements(ratio_only_fit, "rr")

    def test_an_attributable_fraction_is_refused_without_that_pointer(self, plain_fit: Any) -> None:
        """Correction 7. ``evalue`` has no attributable-fraction branch to send anyone to.

        The pointer belongs to the two ratio scales and to nothing else, so offering it
        here sent the reader from one refusal to a second one. The refusal reads the
        estimand name alone, so the plain fit serves. The public facade and the resolver
        must give the same sentence.
        """
        with pytest.raises(CapabilityError) as refusal:
            resolve_parameter(plain_fit, "paf")
        message = str(refusal.value)
        assert "linear functional of the outcome regression" in message
        assert "evalue" not in message
        with pytest.raises(CapabilityError) as public:
            plain_fit.sensitivity.omitted_confounding("paf")
        assert str(public.value) == message


class TestANonpositiveRieszSecondMoment:
    """Correction 4. The old code substituted the plug-in value and said nothing.

    ``# pragma: no cover`` marked the branch unreachable, so nothing failed when a
    mechanism this wrong reached it. The substitution is not a smaller estimate of the
    same thing: the plug-in squares the same fitted representer, so it reports the second
    moment of the wrong function under the name of the right one.
    """

    @pytest.fixture(scope="class")
    def hopeless_mechanism_fit(self) -> Any:
        frame, _ = make_linear_ate(n=400, seed=94)
        return (
            # P(A = 1 | W) = 0.01 on every row. nu^2 is nu_0^2 minus the squared error of
            # the fitted representer, so a mechanism this wrong drives it below zero with no
            # monkeypatching. The g_bounds are wide enough that truncation does not rescue it.
            TMLE(
                outcome_learner=LinearRegression(),
                treatment_learner=ConstantProbability(0.01),
                g_bounds=(0.001, 0.999),
                cross_fit=False,
                estimands=("ate",),
                simultaneous=False,
                random_state=0,
            )
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )

    def test_the_doubly_robust_estimator_refuses_rather_than_substituting(
        self, hopeless_mechanism_fit: Any
    ) -> None:
        with pytest.raises(CapabilityError) as refusal:
            sensitivity_elements(hopeless_mechanism_fit, "ate")
        message = str(refusal.value)
        assert "'doubly_robust' estimator of nu^2" in message
        assert "nu2_estimator='auto' resolved to 'doubly_robust'" in message

    def test_the_plugin_value_it_no_longer_returns_was_there_all_along(
        self, hopeless_mechanism_fit: Any
    ) -> None:
        """The control that makes the refusal a choice rather than a failure.

        The plug-in estimate exists and is positive on this fit, which is exactly what the
        old branch fell back to. Asserting it here says the refusal declines a value it
        could have returned.
        """
        fallback = sensitivity_elements(hopeless_mechanism_fit, "ate", nu2_estimator="plugin")
        assert fallback.nu2 > 0
        assert fallback.nu2_estimator == "plugin"

    def test_it_is_a_capability_error_so_a_battery_keeps_running(
        self, hopeless_mechanism_fit: Any
    ) -> None:
        """``run_all`` catches ``CapabilityError`` alone. A ``ValueError`` aborts it."""
        report = hopeless_mechanism_fit.sensitivity.run_all()
        assert report["robustness_value"].status == "unavailable"
        assert "declined this request" in report["robustness_value"].detail
        # The rows after it still ran, which is what a ``ValueError`` would have cost.
        assert {item.name for item in report.items} == {
            row.operation for row in hopeless_mechanism_fit.sensitivity.capabilities
        }
        hopeless_mechanism_fit.assessment_cache.clear()

    def test_an_unknown_name_is_still_a_plain_value_error(self, plain_fit: Any) -> None:
        with pytest.raises(ValueError, match="nu2_estimator must be one of"):
            sensitivity_elements(plain_fit, "ate", nu2_estimator="riesz")

    @pytest.mark.parametrize("fixture", ["drtmle_fit", "repeated_fit"])
    def test_an_unknown_name_is_reported_before_any_refusal(
        self, request: pytest.FixtureRequest, fixture: str
    ) -> None:
        """The argument is checked first, so a refused fit does not hide a typo.

        ``CapabilityError`` subclasses ``ValueError``, so the type is compared exactly.
        """
        with pytest.raises(ValueError, match="nu2_estimator must be one of") as raised:
            sensitivity_elements(request.getfixturevalue(fixture), "ate", nu2_estimator="riesz")
        assert type(raised.value) is ValueError


class TestTheDocumentedEstimatorNames:
    """Correction 8. The docstrings listed ``"analytic"`` and ``"riesz"``, which raise."""

    #: Every site that documents the argument.  Two of them are unrendered helpers, and
    #: they are checked anyway: the defect was three sites drifting apart, and a site that
    #: Sphinx never reads drifts as easily as one it does.
    DOCUMENTED = (
        sensitivity_elements,
        omitted_variable_bounds,
        benchmark,
        robustness_value,
        contour_data,
    )

    @pytest.mark.parametrize("name", NU2_ESTIMATORS)
    def test_every_documented_value_is_accepted(self, plain_fit: Any, name: str) -> None:
        elements = sensitivity_elements(plain_fit, "ate", nu2_estimator=name)
        assert elements.nu2 > 0
        assert elements.nu2_estimator == ("doubly_robust" if name == "auto" else name)

    def test_every_docstring_lists_exactly_the_accepted_values(self) -> None:
        pattern = re.compile(r"nu2_estimator : \{([^}]*)\}")
        for function in self.DOCUMENTED:
            match = pattern.search(function.__doc__ or "")
            assert match is not None, function.__name__
            listed = tuple(part.strip().strip('"') for part in match.group(1).split(","))
            assert listed == NU2_ESTIMATORS, function.__name__


class TestTheCollaborativeSecondMomentIsSmallerByConstruction:
    r"""Witness 4. The number the C-TMLE refusal blocks, and why it is optimistic.

    The selected working mechanism is near-constant here, so its representer is close to
    :math:`E[\alpha_W \mid A]`. By Jensen's inequality the second moment of a conditional
    mean is no larger than the second moment of what it averages, so :math:`\nu^2` falls
    and the robustness value rises. Nothing about the estimand changed.

    The comparison needs :func:`_elements_for` because the public call now refuses, which
    is the whole point: the number exists, it is computable, and it is not a bound.
    """

    def test_the_public_call_refuses_and_the_blocked_number_is_the_smaller_one(
        self, instrument_pair: tuple[Any, Any]
    ) -> None:
        plain, collaborative = instrument_pair
        with pytest.raises(CapabilityError):
            sensitivity_elements(collaborative, "ate")
        blocked = _blocked(collaborative)
        full = sensitivity_elements(plain, "ate")
        assert blocked.nu2 < full.nu2
        # The residual outcome variance is the same regression's on both fits, so the
        # whole difference is the representer's -- which is the claim.
        assert blocked.sigma2 == pytest.approx(full.sigma2, rel=0.1)

    def test_the_smaller_moment_is_the_one_that_reads_as_more_robust(
        self, instrument_pair: tuple[Any, Any]
    ) -> None:
        """The consequence a reader would have acted on, stated as a number."""
        plain, collaborative = instrument_pair
        blocked = _blocked(collaborative)
        assert blocked.max_bias < sensitivity_elements(plain, "ate").max_bias


#: ``P(W = w)``, ``g_0(w)`` and the pinned ``g_hat(w)`` as the realised sample has them,
#: for the longhand below.
_P_W = law.PROBS.sum(axis=(1, 2))
_G0 = law.G_EXACT
_G_HAT = np.asarray(WRONG_MECHANISM)


class TestTheDoublyRobustShortfallOnAKnownLaw:
    r"""Witness 5, exact. :math:`\nu_0^2` is a closed form of twelve cell probabilities.

    With the pinned :math:`\hat g` the fitted ATE representer is
    :math:`\hat\alpha = A / \hat g - (1 - A) / (1 - \hat g)`, a known wrong function of
    the truth :math:`\alpha_0 = A / g_0 - (1 - A) / (1 - g_0)`. The Riesz identity says
    the doubly robust estimator equals :math:`\nu_0^2 - E[(\hat\alpha - \alpha_0)^2]`.
    Both terms are written here from the law's constants, with no library code, and the
    plug-in :math:`E[\hat\alpha^2]` is a third, different closed form.
    """

    #: :math:`\nu_0^2 = E[1/g_0 + 1/(1 - g_0)]`, written out from the law's own constants.
    NU2_TRUTH = float(np.sum(_P_W * (1.0 / _G0 + 1.0 / (1.0 - _G0))))

    #: :math:`E[(\hat\alpha - \alpha_0)^2]`, one term per arm, since the indicators are
    #: disjoint.
    SHORTFALL = float(
        np.sum(
            _P_W
            * (
                _G0 * (1.0 / _G_HAT - 1.0 / _G0) ** 2
                + (1.0 - _G0) * (1.0 / (1.0 - _G_HAT) - 1.0 / (1.0 - _G0)) ** 2
            )
        )
    )

    #: :math:`E[\hat\alpha^2] = E[g_0 / \hat g^2 + (1 - g_0) / (1 - \hat g)^2]`.
    PLUGIN = float(np.sum(_P_W * (_G0 / _G_HAT**2 + (1.0 - _G0) / (1.0 - _G_HAT) ** 2)))

    def test_the_law_supplies_the_truth_this_witness_needs(self) -> None:
        """The reviewer's probe read 3.202522675737 and 5.321286848073 off this law."""
        truth, shortfall, plugin = self.NU2_TRUTH, self.SHORTFALL, self.PLUGIN
        assert truth == pytest.approx(4.4, abs=1e-12)
        assert truth - shortfall == pytest.approx(3.202522675737, abs=1e-11)
        assert plugin == pytest.approx(5.321286848073, abs=1e-11)

    def test_the_blocked_estimate_falls_short_of_the_truth_by_that_amount(
        self, drtmle_fit: Any
    ) -> None:
        with pytest.raises(CapabilityError):
            sensitivity_elements(drtmle_fit, "ate")
        blocked = _blocked(drtmle_fit)
        assert blocked.nu2_estimator == "doubly_robust"
        assert blocked.nu2 < self.NU2_TRUTH
        assert blocked.nu2 == pytest.approx(self.NU2_TRUTH - self.SHORTFALL, abs=1e-12)

    def test_the_plugin_estimate_is_a_different_wrong_number(self, drtmle_fit: Any) -> None:
        """Which is why the old fallback was not a repair, and why this witness is not blind.

        The plug-in squares the same fitted ``alpha``. Here it overshoots the truth, 5.32
        against 4.4, while the doubly robust value falls short. A doubly robust branch
        that returned the plug-in would fail the test above by more than two.
        """
        plugin = _blocked(drtmle_fit, "plugin")
        robust = _blocked(drtmle_fit)
        assert plugin.nu2 == pytest.approx(self.PLUGIN, abs=1e-12)
        assert plugin.nu2 - robust.nu2 > 2.0


class TestTheConditionalEffectScoreReadsTheObservedArm:
    r"""The ATT and ATC doubly robust :math:`\nu^2`, exact on the known law.

    The ATT's own score weights the contrast by :math:`1\{A = c\} / P(A = c)`. With
    :math:`\hat g = 1/2` the fitted representer is :math:`(1\{A = c\} - 1\{A \ne c\}) / s`,
    with :math:`s = P(A = c)`, so the estimator is :math:`4/s - 1/s^2` and the plug-in is
    :math:`1/s^2`. The Riesz identity gives the same number as
    :math:`\nu_0^2 - E[(\hat\alpha - \alpha_0)^2]`, and both are written here from the
    law.

    The control: a score that read the fitted :math:`\hat g_c / s` in place of the
    observed arm returned :math:`1/s^2`. For the ATT that is 5.4083 against
    :math:`\nu_0^2 = 4.5971`, above the truth, which the identity forbids. For the ATC it
    is 3.0779 against the closed form 3.9397. Both differ from the closed form by more
    than 0.8.
    """

    @pytest.fixture(scope="class")
    def half_mechanism_fit(self) -> Any:
        return (
            TMLE(
                outcome_learner=OracleOutcome(law.DiscreteLaw()),
                # 1/2 on every row, which the law's three propensities never equal, so the
                # fitted representer is a known wrong function of the truth.
                treatment_learner=ConstantProbability(0.5),
                estimands=("att", "atc"),
                cross_fit=False,
                simultaneous=False,
                random_state=0,
            )
            .fit(law.frame(), outcome="Y", treatment="A", covariates=["W"])
            .single()
        )

    @staticmethod
    def _longhand(estimand: str) -> tuple[float, float, float]:
        """``(s, nu_0^2, E[(alpha_hat - alpha_0)^2])`` for the arm ``estimand`` conditions on."""
        g_c = _G0 if estimand == "att" else 1.0 - _G0
        share = float(np.sum(_P_W * g_c))
        odds = g_c / (1.0 - g_c)
        # alpha_0 is 1/s on the conditioning arm and -odds/s on the other; alpha_hat is
        # 1/s and -1/s. Squares and differences only, so the sign convention drops out.
        # The truth is the law's own oracle, which the witness of the curve differentiates.
        truth = float(law.riesz_second_moment(law.PROBS, estimand))
        error = float(np.sum(_P_W * (1.0 - g_c) * (odds - 1.0) ** 2)) / share**2
        return share, truth, error

    @pytest.mark.parametrize("estimand", ["att", "atc"])
    def test_the_estimate_is_the_riesz_identity_evaluated_longhand(
        self, half_mechanism_fit: Any, estimand: str
    ) -> None:
        share, truth, error = self._longhand(estimand)
        elements = sensitivity_elements(half_mechanism_fit, estimand)
        assert elements.nu2_estimator == "doubly_robust"
        assert elements.nu2 == pytest.approx(truth - error, abs=1e-12)
        assert elements.nu2 == pytest.approx(4.0 / share - 1.0 / share**2, abs=1e-12)
        assert elements.nu2 <= truth

    @pytest.mark.parametrize("estimand", ["att", "atc"])
    def test_the_plugin_is_the_value_the_fitted_score_returned(
        self, half_mechanism_fit: Any, estimand: str
    ) -> None:
        share, _, _ = self._longhand(estimand)
        plugin = sensitivity_elements(half_mechanism_fit, estimand, nu2_estimator="plugin")
        robust = sensitivity_elements(half_mechanism_fit, estimand)
        assert plugin.nu2 == pytest.approx(1.0 / share**2, abs=1e-12)
        assert abs(plugin.nu2 - robust.nu2) > 0.8


class TestTheIntermediateRepresenterReadsTheLevel:
    """The intermediate bound's representer is zero off the targeted level of ``Z``.

    That weight is why ``cf_d`` measures a joint strength over the treatment and
    intermediate mechanisms, which the summary prints.
    """

    def test_the_representer_vanishes_off_the_level_and_not_on_it(
        self, intermediate_fit: Any
    ) -> None:
        assert fit_wide_bound_refusal(intermediate_fit) is None
        elements = sensitivity_elements(intermediate_fit, "ate")
        level = intermediate_fit.data.intermediate == intermediate_fit.intermediate_value
        assert 0 < int(level.sum()) < level.size
        assert np.all(elements.riesz_representer[~level] == 0.0)
        assert np.all(elements.riesz_representer[level] != 0.0)
        assert np.isfinite(elements.nu2) and elements.nu2 > 0
        summary = omitted_variable_bounds(intermediate_fit, "ate").summary()
        assert summary.note("joint_strength").text == NOTE_TEXTS["joint_strength"].format(
            mechanisms="the intermediate variable"
        )


class TestTheResponseRepresenterCarriesTheIndicator:
    """The response representer is zero on every row with no outcome, under both estimators."""

    @pytest.mark.parametrize("nu2_estimator", ["auto", "plugin"])
    def test_the_representer_is_zero_on_rows_with_no_outcome(
        self, response_fit: Any, nu2_estimator: str
    ) -> None:
        elements = sensitivity_elements(response_fit, "ate", nu2_estimator=nu2_estimator)
        unobserved = ~response_fit.data.observed
        assert unobserved.any()
        assert np.count_nonzero(elements.riesz_representer[unobserved]) == 0
        # Nonzero witness: the observed rows carry the representer.
        assert np.count_nonzero(elements.riesz_representer[~unobserved]) > 0


# ------------------------------------------------------- the plug-in limits (RM22, F26)

#: The six accessors that read the bound's curve, which refuse under the plug-in.
LIMIT_ACCESSORS: tuple[str, ...] = (
    "ci_lower",
    "ci_upper",
    "robustness_value_ci",
    "plugin_interval_lower",
    "plugin_interval_upper",
    "robustness_value_plugin_interval",
)

#: The strength of the RM22 contract, at which each bound is read.
STRONG = {"cf_y": 0.5, "cf_d": 0.3, "rho": 1.0}


def _refusal_text(accessor: str, reason: str) -> str:
    """The exact message a guarded accessor raises, from the bound's own stored reason.

    ``reason`` is :attr:`MechanismRefusal.text`, which already opens with
    ``nu2_estimator='plugin': `` and ends with a full stop.
    """
    return f"SensitivityBounds.{accessor} is not defined under {reason}"


def _assert_the_limits_refuse(bound: Any, key: str = "other_learner") -> None:
    """Every guarded accessor raises the bound's stored refusal, which has clause ``key``."""
    stored = bound.limit_refusal
    assert stored is not None and stored.key == key
    assert stored.text.startswith("nu2_estimator='plugin': ")
    assert "This fit does not qualify: " in stored.text
    for accessor in LIMIT_ACCESSORS:
        with pytest.raises(CapabilityError) as refused:
            getattr(bound, accessor)
        assert str(refused.value).startswith(_refusal_text(accessor, stored.text))
        assert refused.value.refusal.reason is RefusalReason.INFERENCE_GAP
        assert refused.value.refusal.roadmap == stored.roadmap
        assert refused.value.refusal.alternative == stored.alternative


class TestThePluginLimitsRefuse:
    """A fit whose mechanism is not a declared logistic model has no plug-in limits.

    The oracle learners and the SuperLearner of these fits are not a scikit-learn
    ``LogisticRegression``, so the plug-in bound keeps its point quantities (the bounds,
    ``max_bias`` and ``rv``) and the six accessors that read the curve refuse with the F26
    reason.  The mapping and the summary say so, and the elements carry no curve.  The doubly
    robust bound on the same fit reports finite limits, which is what makes each refusal
    withhold a number.  ``test_omitted_variable_plugin_refusals.py`` pins every clause.
    """

    @pytest.fixture(scope="class")
    def exact_fit(self) -> Any:
        return binary_oracle_fit()[0]

    @pytest.mark.parametrize("estimand", ["ate", "att", "atc"])
    def test_each_limit_accessor_refuses(self, exact_fit: Any, estimand: str) -> None:
        bound = omitted_variable_bounds(exact_fit, estimand, nu2_estimator="plugin", **STRONG)
        assert bound.nu2_estimator == "plugin"
        _assert_the_limits_refuse(bound, "other_learner")
        assert bound.limit_refusal.text.endswith(
            "This fit does not qualify: the treatment learner is OracleTreatment, "
            "not LogisticRegression."
        )

    def test_a_fitted_mechanism_refuses_too(self, plain_fit: Any) -> None:
        """The exact law's plug-in is exact; a learned mechanism is the case F26 is about."""
        bound = omitted_variable_bounds(plain_fit, "ate", nu2_estimator="plugin")
        _assert_the_limits_refuse(bound, "super_learner")

    def test_the_refusal_names_the_doubly_robust_alternative(self, exact_fit: Any) -> None:
        refusal = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin").limit_refusal
        assert refusal is not None
        assert refusal.alternative == (
            "Fit the bound with nu2_estimator='doubly_robust', which has derived limits for any "
            "mechanism learner."
        )
        assert refusal.roadmap == "F26"

    @pytest.mark.parametrize("estimand", ["ate", "att", "atc"])
    def test_the_doubly_robust_bound_reports_finite_limits(
        self, exact_fit: Any, estimand: str
    ) -> None:
        """The nonzero witness: the refusal withholds a number the other estimator gives."""
        bound = omitted_variable_bounds(exact_fit, estimand, **STRONG)
        assert bound.nu2_estimator == "doubly_robust"
        assert np.isfinite(bound.ci_lower) and bound.ci_lower < bound.lower
        assert np.isfinite(bound.ci_upper) and bound.ci_upper > bound.upper
        assert 0.0 <= bound.robustness_value_ci <= bound.robustness_value
        assert bound.plugin_interval_lower == bound.ci_lower

    @pytest.mark.parametrize("estimand", ["ate", "att", "atc"])
    def test_the_point_quantities_remain(self, exact_fit: Any, estimand: str) -> None:
        """The plug-in bounds are the formula at the plug-in nu^2, written here by hand."""
        elements = sensitivity_elements(exact_fit, estimand, nu2_estimator="plugin")
        bound = omitted_variable_bounds(exact_fit, estimand, nu2_estimator="plugin", **STRONG)
        strength = np.sqrt(STRONG["cf_y"] * STRONG["cf_d"] / (1.0 - STRONG["cf_d"]))
        max_bias = np.sqrt(elements.sigma2 * elements.nu2)
        psi = exact_fit.psi(estimand)
        assert bound.max_bias == pytest.approx(max_bias, abs=1e-12)
        assert bound.lower == pytest.approx(psi - strength * max_bias, abs=1e-12)
        assert bound.upper == pytest.approx(psi + strength * max_bias, abs=1e-12)
        at_rv = omitted_variable_bounds(
            exact_fit,
            estimand,
            cf_y=bound.robustness_value,
            cf_d=bound.robustness_value,
            nu2_estimator="plugin",
        )
        assert min(abs(at_rv.lower), abs(at_rv.upper)) < 1e-4

    def test_the_mapping_names_the_estimator_and_omits_the_limits(self, exact_fit: Any) -> None:
        plugin = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin").to_dict()
        robust = omitted_variable_bounds(exact_fit, "att").to_dict()
        assert plugin["nu2_estimator"] == "plugin"
        assert (
            plugin["limit_refusal"]
            == omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin").limit_refusal.text
        )
        assert not set(plugin) & set(LIMIT_ACCESSORS)
        assert list(plugin) == [
            "estimand",
            "nu2_estimator",
            "nu2_correction",
            "limit_refusal",
            "psi",
            "cf_y",
            "cf_d",
            "rho",
            "max_bias",
            "bias",
            "lower",
            "upper",
            "robustness_value",
        ]
        # The doubly robust mapping keeps its keys and their order.
        assert list(robust) == [
            "estimand",
            "psi",
            "cf_y",
            "cf_d",
            "rho",
            "max_bias",
            "bias",
            "lower",
            "upper",
            "ci_lower",
            "ci_upper",
            "robustness_value",
            "robustness_value_ci",
            "limit_rung",
            "limit_licensed",
            "limit_sentence",
            "rva_limit_licensed",
            "rva_limit_sentence",
        ]

    def test_the_summary_says_why(self, exact_fit: Any) -> None:
        plugin = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin").summary()
        robust = omitted_variable_bounds(exact_fit, "att").summary()
        assert plugin.note("limits_withheld").kind == "warning"
        assert "limits_withheld" not in robust.note_codes
        # The plug-in table has no limits column and no limit robustness value; the doubly
        # robust one has both.
        assert plugin.table("other").columns == ("", "estimate", "range")
        assert robust.table("other").columns[-1] == "95% one-sided limits"
        assert [row[0].text for row in plugin.table("Robustness value").rows] == ["estimate"]
        assert [row[0].text for row in robust.table("Robustness value").rows] == [
            "estimate",
            "95% limit",
        ]

    def test_the_robustness_value_reports_no_limit_value(self, exact_fit: Any) -> None:
        plugin = robustness_value(exact_fit, "att", nu2_estimator="plugin")
        robust = robustness_value(exact_fit, "att")
        assert list(plugin) == [
            "nu2_estimator",
            "nu2_correction",
            "rv",
            "max_bias",
            "limit_refusal",
        ]
        assert plugin["nu2_correction"] is None
        assert plugin["nu2_estimator"] == "plugin"
        assert plugin["limit_refusal"].startswith("nu2_estimator='plugin': ")
        assert not any("rva" in key for key in plugin)
        assert list(robust) == ["rv", "rva", "max_bias", "limit_licensed", "limit_sentence"]
        assert plugin["rv"] == pytest.approx(robust["rv"], abs=1e-6)

    def test_identical_plugin_bounds_compare_equal(self, exact_fit: Any) -> None:
        """A plug-in bound stores no limit, so it equals its twin and its pickle round trip.

        It stored NaN before, and NaN compares unequal to itself, so the dataclass equality
        failed for two identical bounds.
        """
        first = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin", **STRONG)
        second = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin", **STRONG)
        assert first._ci_lower is None and first._robustness_value_ci is None
        assert first == second
        assert pickle.loads(pickle.dumps(first)) == first

    def test_the_summary_uses_the_refusal_text(self, exact_fit: Any) -> None:
        """The summary line carries the accessors' own reason, not a second wording of it."""
        plugin = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin")
        stored = plugin.limit_refusal
        assert stored is not None
        settings = plugin.summary(detail="full").section("Settings").lines
        # The summary prints the refusal without its pointer into the roadmap.
        reason = without_roadmap(stored.text).replace(" docs/roadmap.md F26 tracks this stop.", "")
        assert f"Why the limits are withheld: {reason}" in settings
        assert not any("roadmap" in line for line in settings)
        assert stored.alternative in plugin.summary().note("limits_withheld").text

    def test_the_elements_carry_no_curve(self, exact_fit: Any) -> None:
        plugin = sensitivity_elements(exact_fit, "att", nu2_estimator="plugin")
        robust = sensitivity_elements(exact_fit, "att")
        assert plugin.psi_nu2 is None and plugin.psi_max_bias is None
        assert np.asarray(plugin.psi_sigma2).shape == (law.N,)
        assert robust.psi_nu2 is not None and robust.psi_max_bias is not None

    def test_the_status_refuses_first_and_the_estimator_second(self, exact_fit: Any) -> None:
        """A non-inferential status answers the inferential names; F26 answers the others."""
        bound = copy.copy(omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin"))
        status = next(iter(STATUS_RECORDS))
        object.__setattr__(bound, "inference", status)
        with pytest.raises(CapabilityError) as by_status:
            _ = bound.ci_lower
        assert "F26" not in str(by_status.value)
        assert bound.limit_refusal is not None
        with pytest.raises(CapabilityError) as by_estimator:
            _ = bound.plugin_interval_lower
        assert str(by_estimator.value).startswith(
            _refusal_text("plugin_interval_lower", bound.limit_refusal.text)
        )
        assert bound.to_dict()["inference"] == status

    def test_a_doubly_robust_bound_round_trips_with_its_limits(self, exact_fit: Any) -> None:
        """A pickle round trip keeps the estimator and the limits it derives."""
        current = omitted_variable_bounds(exact_fit, "att", **STRONG)
        restored = pickle.loads(pickle.dumps(current))
        assert restored.nu2_estimator == "doubly_robust"
        assert restored.ci_lower == current.ci_lower

    def test_a_guard_that_refuses_nothing_fails_the_witness(
        self, exact_fit: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """The mutation control: without the guard the F26 reason is lost.

        A plug-in bound stores no limit, so an accessor with no guard still raises, but it
        says only that nothing was stored. The witness requires the F26 reason, so it fails.
        """
        bound = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin")
        monkeypatch.setattr(
            SensitivityBounds, "_limit_refusal", lambda self, operation, diagnostic=False: None
        )
        with pytest.raises(AssertionError):
            _assert_the_limits_refuse(bound)

    def test_the_assessment_row_names_the_stop(self, exact_fit: Any) -> None:
        report = replace(exact_fit).sensitivity.run_all(
            arguments={"robustness_value": {"estimand": "att", "nu2_estimator": "plugin"}}
        )
        item = report["robustness_value"]
        assert item.status is AssessmentStatus.COMPLETED
        stored = omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin").limit_refusal
        assert stored is not None
        assert item.detail.endswith(f"no confidence-limit value: {stored.text}")
        assert "F26" in item.detail


# ------------------------------------------------- replace() on a stored limit (RM20 review)

#: The constructor's parameters, in order, as commit bcf1a486 left them.
PUBLIC_PARAMETERS: tuple[str, ...] = (
    "estimand",
    "psi",
    "cf_y",
    "cf_d",
    "rho",
    "confounding_strength",
    "max_bias",
    "lower",
    "upper",
    "ci_lower",
    "ci_upper",
    "level",
    "robustness_value",
    "robustness_value_ci",
    "null_hypothesis",
    "inference",
    "nu2_estimator",
    "limit_refusal",
    "plugin_mechanism",
    "nu2_correction",
    "features",
    "limit_reading",
    "assumption",
    "mechanism_learner",
    "max_bias_upper",
    "limit_scale",
    "limit_clamped",
    "sup_side",
    "nu2_upper_estimator",
    "natural_course",
    "rva_reading",
    "rule_conditions",
)


class TestReplaceKeepsTheStoredLimits:
    """``dataclasses.replace()`` rebuilds a bound whose limits live under private names.

    Commit bcf1a486 moved the three limits to ``_ci_lower``, ``_ci_upper`` and
    ``_robustness_value_ci`` behind refusing accessors, and ``replace()`` passes every field
    under its stored name, so it raised ``TypeError`` on every bound.  Each bound kind below
    stores a different limit shape: finite limits, ``None`` limits, and finite limits behind
    a non-inferential status.
    """

    @pytest.fixture(scope="class")
    def exact_fit(self) -> Any:
        return binary_oracle_fit()[0]

    @pytest.fixture(scope="class")
    def bounds(self, exact_fit: Any) -> dict[str, SensitivityBounds]:
        derived = omitted_variable_bounds(exact_fit, "att", **STRONG)
        withheld = copy.copy(derived)
        object.__setattr__(withheld, "inference", next(iter(STATUS_RECORDS)))
        return {
            "derived": derived,
            "plugin": omitted_variable_bounds(exact_fit, "att", nu2_estimator="plugin", **STRONG),
            "non_inferential": withheld,
        }

    @pytest.mark.parametrize("kind", ["derived", "plugin", "non_inferential"])
    def test_a_bare_replace_returns_an_equal_bound(
        self, bounds: dict[str, SensitivityBounds], kind: str
    ) -> None:
        bound = bounds[kind]
        copied = replace(bound)
        assert copied == bound
        assert copied._ci_lower == bound._ci_lower
        assert copied._robustness_value_ci == bound._robustness_value_ci

    @pytest.mark.skipif(not hasattr(copy, "replace"), reason="copy.replace is new in 3.13")
    @pytest.mark.parametrize("kind", ["derived", "plugin", "non_inferential"])
    def test_copy_replace_returns_an_equal_bound(
        self, bounds: dict[str, SensitivityBounds], kind: str
    ) -> None:
        assert copy.replace(bounds[kind]) == bounds[kind]

    def test_a_replaced_field_takes_its_new_value(
        self, bounds: dict[str, SensitivityBounds]
    ) -> None:
        bound = bounds["derived"]
        moved = replace(bound, psi=bound.psi + 1.0)
        assert moved.psi == bound.psi + 1.0
        assert moved != bound
        assert moved.ci_lower == bound.ci_lower

    def test_a_public_limit_wins_over_its_stored_value(
        self, bounds: dict[str, SensitivityBounds]
    ) -> None:
        """``replace()`` passes the stored ``_ci_lower`` beside the caller's ``ci_lower``."""
        bound = bounds["derived"]
        moved = replace(bound, ci_lower=bound.ci_lower - 1.0, robustness_value_ci=0.0)
        assert moved.ci_lower == bound.ci_lower - 1.0
        assert moved.robustness_value_ci == 0.0
        assert moved.ci_upper == bound.ci_upper

    def test_an_unknown_keyword_still_raises(self, bounds: dict[str, SensitivityBounds]) -> None:
        with pytest.raises(TypeError, match="unexpected keyword argument 'bogus'"):
            replace(bounds["derived"], bogus=1.0)

    def test_the_public_signature_is_unchanged(self) -> None:
        parameters = inspect.signature(SensitivityBounds).parameters
        assert tuple(parameters) == PUBLIC_PARAMETERS
        required = [name for name, p in parameters.items() if p.default is p.empty]
        assert required == list(PUBLIC_PARAMETERS[:-17])

    @pytest.mark.parametrize(
        ("kind", "accessor"),
        [("plugin", name) for name in LIMIT_ACCESSORS]
        + [("non_inferential", name) for name in LIMIT_ACCESSORS[:3]],
    )
    def test_the_accessors_still_refuse_after_a_replace(
        self, bounds: dict[str, SensitivityBounds], kind: str, accessor: str
    ) -> None:
        with pytest.raises(CapabilityError):
            getattr(replace(bounds[kind]), accessor)


# ------------------------------------------------------------------ argument checks (X175-F4)


@cache
def _guide_fit() -> Any:
    frame, _ = make_linear_ate(300, seed=1)
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2", "W3", "W4"))
    return CausalStudy(frame, design=design).estimate(ATE(), **linear_in_sample())


def test_a_benchmark_that_names_a_covariate_twice_is_refused_by_name() -> None:
    result = _guide_fit()
    with pytest.raises(DataError, match=r"names \['W1'\] more than once"):
        benchmark(result, covariates=("W1", "W2", "W1"))
    with pytest.raises(DataError, match="more than once"):
        result.sensitivity.benchmark(covariates=["W1", "W1"])


@pytest.mark.parametrize("name", ["cf_y", "cf_d", "rho"])
@pytest.mark.parametrize("flag", [True, np.bool_(False)])
def test_a_boolean_strength_is_refused(name: str, flag: Any) -> None:
    strengths: dict[str, Any] = {"cf_y": 0.03, "cf_d": 0.03, "rho": 1.0, name: flag}
    with pytest.raises(ValueError, match=f"{name} must be a number; got the boolean"):
        omitted_variable_bounds(_guide_fit(), "ate", **strengths)


@pytest.mark.parametrize("grid_size", [0, 1, True, 2.0])
def test_a_contour_needs_at_least_two_points_per_axis(grid_size: Any) -> None:
    with pytest.raises(ValueError, match="grid_size must be"):
        contour_data(_guide_fit(), "ate", grid_size=grid_size)


def test_a_two_point_contour_spans_zero_to_the_bound() -> None:
    frame = contour_data(_guide_fit(), "ate", grid_size=2, grid_bounds=(0.1, 0.2)).to_frame()
    assert sorted(set(frame["cf_d"])) == [0.0, 0.1]
    assert sorted(set(frame["cf_y"])) == [0.0, 0.2]
