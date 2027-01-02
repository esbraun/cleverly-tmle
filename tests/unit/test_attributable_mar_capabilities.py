"""Post-fit capabilities of a joint natural-course fit with missing outcomes.

A joint fit reports ``ey_obs``, ``par`` or ``paf`` beside arm means.  It fits the
treatment mechanism, so every reader of ``g`` runs.  Each assessment that a
natural-course target defeats keeps a target-specific refusal: the E-value and the
simulated-confounding surface.  The missingness tilt re-mixes every reported target.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly import CapabilityError, PositivityWarning, load
from cleverly.estimators import TMLE
from cleverly.exceptions import RefusalReason
from cleverly.inference.results import reported_status
from cleverly.targets.population_intervention import NATURAL_COURSE_SUPPORT_REFUSAL
from tests.unit.test_attributable_mar_stack import _frame

JOINT = ("ey_obs", "ey0", "par", "paf")


def _fit(estimands: tuple[str, ...] = JOINT, *, arms: int = 2, **extra: Any) -> Any:
    frame = extra.pop("frame", None)
    roles = extra.pop("roles", {})
    settings: dict[str, Any] = {"cross_fit": False, "random_state": 1, **extra}
    return (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            missingness_learner=LogisticRegression(),
            estimands=estimands,
            **settings,
        )
        .fit(
            _frame(arms=arms) if frame is None else frame,
            outcome="Y",
            treatment="A",
            covariates=("W1", "W2"),
            delta="Delta",
            **roles,
        )
        .single()
    )


@pytest.fixture(scope="module")
def joint() -> Any:
    return _fit()


class TestTheInferenceStatus:
    @pytest.mark.parametrize(
        ("estimands", "extra"),
        [
            pytest.param(JOINT, {}, id="in-sample"),
            pytest.param(("ey_obs", "ey", "par", "paf"), {"arms": 3}, id="three-arm"),
            pytest.param(JOINT, {"cross_fit": True, "n_folds": 5}, id="stacked"),
            pytest.param(
                ("ey_obs", "ey", "par"),
                {"arms": 3, "cross_fit": True, "n_folds": 5},
                id="stacked-three-arm",
            ),
            pytest.param(
                JOINT,
                {"frame": _frame().assign(w=np.linspace(0.5, 1.5, 400)), "roles": {"weights": "w"}},
                id="weighted",
            ),
            pytest.param(
                JOINT,
                {
                    "frame": _frame().assign(c=np.arange(400) // 8),
                    "roles": {"id": "c"},
                },
                id="clustered",
            ),
        ],
    )
    def test_every_admitted_route_reports_influence_curve_inference(
        self, estimands: tuple[str, ...], extra: dict[str, Any]
    ) -> None:
        result = _fit(estimands, **extra)
        assert reported_status(result.estimates) == "influence_curve"
        assert {"ey_obs", "par", "paf"} & set(result.estimates)


class TestTheReadersOfTheTreatmentMechanism:
    def test_the_support_report_runs_on_a_joint_fit(self, joint: Any) -> None:
        report = joint.diagnostics.support()
        assert report is not None

    def test_the_scalar_three_arm_natural_course_still_refuses_support(self) -> None:
        scalar = _fit(("ey_obs",), arms=3)
        with pytest.raises(CapabilityError) as caught:
            scalar.diagnostics.support()
        assert str(caught.value).endswith(NATURAL_COURSE_SUPPORT_REFUSAL.message())

    def test_the_scalar_three_arm_readers_run(self) -> None:
        scalar = _fit(("ey_obs",), arms=3)
        models = scalar.diagnostics.nuisance_models()
        assert models is not None
        curve = scalar.diagnostics.truncation_curve(mechanism=True)
        assert set(curve["estimand"]) == {"ey_obs"}

    def test_each_fluctuation_has_a_score_row_near_zero(self, joint: Any) -> None:
        check = joint.diagnostics.score_equations()
        frame = check.to_frame()
        rows = frame[frame["kind"] == "fluctuation"]
        assert set(rows["name"]) == {"natural_course", "mean"}
        assert bool(rows["passed"].all())

    @pytest.mark.parametrize("mechanism", [False, True], ids=["treatment", "response"])
    def test_the_truncation_curve_replays_both_fluctuations(
        self, joint: Any, mechanism: bool
    ) -> None:
        curve = joint.diagnostics.truncation_curve(mechanism=mechanism)
        assert set(curve["estimand"]) == set(JOINT)
        fitted = curve.groupby("estimand")["fitted_psi"].first()
        for name in JOINT:
            assert fitted[name] == joint.psi(name)


def test_the_three_arm_scalar_fit_warns_on_a_low_realised_response() -> None:
    """At K = 3 the natural-course warning reads the realised arm's response."""
    rng = np.random.default_rng(4)
    n = 1200
    a = np.repeat([0.0, 1.0, 2.0], n // 3)
    w = rng.normal(size=n)
    delta = np.where(a == 2.0, np.arange(n) % 400 == 0, rng.random(n) < 0.8).astype(float)
    y = rng.binomial(1, 0.4, size=n).astype(float)
    frame = pd.DataFrame({"Y": np.where(delta == 1.0, y, np.nan), "A": a, "W": w, "Delta": delta})
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        TMLE(
            outcome_learner=LogisticRegression(),
            missingness_learner=LogisticRegression(C=1e6),
            estimands=("ey_obs",),
            cross_fit=False,
            nuisance_bound=0.01,
        ).fit(frame, outcome="Y", treatment="A", covariates=("W",), delta="Delta")
    messages = [
        str(item.message) for item in caught if issubclass(item.category, PositivityWarning)
    ]
    assert any("natural-course response-residual covariate" in text for text in messages)


class TestTheTargetSpecificRefusals:
    def test_the_e_value_names_the_natural_course_comparison(self, joint: Any) -> None:
        with pytest.raises(CapabilityError) as caught:
            joint.sensitivity.evalue("par")
        assert str(caught.value).startswith(
            "an E-value is defined for a two-arm risk ratio or contrast, and par compares "
            "the natural course with one reference arm."
        )
        assert caught.value.refusal.reason is RefusalReason.DIFFERENT_ESTIMAND

    def test_the_e_value_names_the_natural_course_mean(self, joint: Any) -> None:
        with pytest.raises(CapabilityError) as caught:
            joint.sensitivity.evalue("ey_obs")
        assert str(caught.value).startswith(
            "an E-value is defined for a two-arm risk ratio or contrast, and ey_obs is the "
            "natural-course mean, not a two-arm contrast."
        )
        assert caught.value.refusal.reason is RefusalReason.DIFFERENT_ESTIMAND

    def test_the_e_value_sentence_is_the_same_on_complete_data(self) -> None:
        frame = _frame().assign(Y=lambda f: f["Y"].fillna(0.0)).drop(columns="Delta")
        complete = (
            TMLE(
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                estimands=("paf",),
                cross_fit=False,
            )
            .fit(frame, outcome="Y", treatment="A", covariates=("W1", "W2"))
            .single()
        )
        with pytest.raises(CapabilityError, match="paf compares the natural course"):
            complete.sensitivity.evalue("paf")

    def test_the_omitted_variable_bound_answers_for_the_arm_mean(self, joint: Any) -> None:
        """X82 part G: the response mechanism no longer refuses the bound of ``ey0``."""
        bound = joint.sensitivity.omitted_confounding("ey0")
        assert bound.features == ("response",)
        assert bound.max_bias > 0.0

    def test_a_par_bound_request_names_the_linear_estimands(self, joint: Any) -> None:
        from cleverly.sensitivity.omitted_variable import sensitivity_elements

        with pytest.raises(CapabilityError) as caught:
            sensitivity_elements(joint, "par")
        assert "is not one" in str(caught.value)
        assert "missingness tilt" not in str(caught.value)

    def test_the_default_tilt_sweep_covers_the_natural_course_targets(self, joint: Any) -> None:
        frame = joint.sensitivity.missingness()
        assert set(frame["estimand"]) == {"ey_obs", "ey0", "par", "paf"}
        row = joint.sensitivity.capability("missingness")
        assert row.available
        assert "skips" not in row.interpretation

    @pytest.mark.parametrize("operation", ["missingness", "tipping_gamma"])
    def test_a_fit_with_no_arm_mean_tilts_par_and_paf(self, operation: str) -> None:
        result = _fit(("par", "paf"))
        call = getattr(result.sensitivity, operation)
        if operation == "missingness":
            assert set(call()["estimand"]) == {"par", "paf"}
        else:
            call("par")

    @pytest.mark.parametrize("estimands", [JOINT, ("ey0", "par")], ids=["joint", "par_and_ey0"])
    def test_the_tipping_row_defers_on_the_estimand(self, estimands: tuple[str, ...]) -> None:
        """The row defers on the estimand, and naming one lifts the deferral.

        The bare call refuses for itself and names every parameter it could answer for.
        """
        result = _fit(estimands)
        row = result.sensitivity.capability("tipping_gamma")
        assert not row.available
        assert row.status.value == "deferred"
        assert "estimand" in row.requires_arguments
        assert "choose an explicit estimand from" in str(row.reason)
        assert all(repr(name) in str(row.reason) for name in estimands)
        with pytest.raises(CapabilityError) as caught:
            result.sensitivity.tipping_gamma()
        assert all(repr(name) in str(caught.value) for name in estimands)
        result.sensitivity.tipping_gamma("par")

    def test_simulated_confounding_refuses_at_the_identification_stop(self, joint: Any) -> None:
        # X82 part F (e) lifted the fit-wide missing-outcome stop, so this fit meets the
        # next one: it records no backdoor identification metadata.
        with pytest.raises(CapabilityError, match=r"needs identification metadata"):
            joint.sensitivity.simulated_confounding("par")


class TestRefitsAndPersistence:
    def test_placebo_and_subset_refutations_run(self, joint: Any) -> None:
        report = joint.diagnostics.refute(
            estimand="par", tests=("placebo", "subset"), n_replicates=2, random_state=1
        )
        assert report is not None

    def test_a_saved_joint_fit_reloads_both_fluctuations(self, joint: Any, tmp_path: Any) -> None:
        path = tmp_path / "joint.joblib"
        joint.save(path)
        back = load(path)
        assert tuple(back.fluctuations) == ("natural_course", "mean")
        for name in JOINT:
            assert back.psi(name) == joint.psi(name)
            np.testing.assert_array_equal(back[name].influence_curve, joint[name].influence_curve)


@pytest.mark.parametrize("estimands", [("ey_obs",), ("par",), ("ey0", "paf")])
def test_a_missing_treatment_keeps_its_refusal_of_the_natural_course(
    estimands: tuple[str, ...],
) -> None:
    """X23's data-layer refusal: a missing treatment leaves P(A | W) unidentified."""
    frame = _frame()
    frame["DeltaA"] = (np.arange(len(frame)) % 7 != 0).astype(float)
    frame.loc[frame["DeltaA"] == 0.0, "A"] = np.nan
    with pytest.raises(CapabilityError, match="read the treatment law of every row"):
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            missingness_learner=LogisticRegression(),
            estimands=estimands,
            cross_fit=False,
        ).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=("W1", "W2"),
            delta="Delta",
            treatment_delta="DeltaA",
        )


def test_the_ratio_of_the_two_means_is_one_minus_the_paf(joint: Any) -> None:
    """The log-ratio interval of 1 - PAF, the tmle3 form, from the same-row curves."""
    ratio = joint.ratio("ey0", "ey_obs")
    assert ratio.scale == "ratio"
    assert ratio.psi == pytest.approx(1.0 - joint.psi("paf"), abs=1e-14)
    observed = np.asarray(joint["ey_obs"].influence_curve)
    reference = np.asarray(joint["ey0"].influence_curve)
    log_curve = reference / joint.psi("ey0") - observed / joint.psi("ey_obs")
    n = observed.size
    # The ratio carries the reference arm's leverage multiplier (X151-F5).
    assert ratio.leverage is not None and ratio.leverage.scales_variance
    se = np.sqrt(np.var(log_curve, ddof=1) / n * ratio.leverage.multiplier)
    from tests.unit.test_policy_ratio_interval import _direct_mar

    assert ratio._pre_mar_std_error() == pytest.approx(se, rel=1e-10)
    gross = _direct_mar(joint, "nat", np.arange(n))
    assert gross > 0
    assert ratio.std_error == pytest.approx(np.sqrt(se**2 + gross), rel=1e-10)
    low, high = ratio.ci
    assert low < ratio.psi < high
