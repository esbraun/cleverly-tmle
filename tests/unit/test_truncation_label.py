"""A fixed ``g_bounds`` narrower than every covered bound makes a fit experimental (X182-F5).

A bound inside the range of the true propensity leaves the remainder
``E[(g - g_b) / g_b (Q_hat - Q)]``, first order and outside the influence curve, so the interval
misses it and the estimate is no longer doubly robust. A fit reads experimental, with the
truncation condition, when its estimate divides by an estimated probability that ``g_bounds``
bounds and the fixed bound is narrower than both the bound its row's studies ran
(:data:`cleverly._support_rows.STUDIED_G_BOUNDS`, else the default threshold) and ``"auto"``
resolved at the fit. The fit keeps its row. The statistical witness is the audit's smoke
(cleverly-beta-plans ``rows/X182/probes/p13_g_bounds_smoke.py``: coverage 0.885 at
``g_bounds=0.3`` against 0.920 at ``"auto"``, 200 replicates), cited and not gated here.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import _support
from cleverly._support import (
    NUISANCE_FLOOR_ALTERNATIVE,
    NUISANCE_FLOOR_OPENING,
    TRUNCATION_OPENING,
    is_nuisance_floor_condition,
    is_truncation_condition,
    nuisance_floor_reason,
    registered_rows,
    truncation_reason,
)
from cleverly._support_rows import STUDIED_G_BOUNDS
from cleverly.effect_curves import score_assessment_support
from cleverly.estimators import TMLE
from cleverly.estimators.ep import ep_status
from cleverly.estimators.mediation import mediation_support
from cleverly.learners import GLM
from cleverly.longitudinal import (
    LTMLE,
    BlipProjection,
    LongitudinalData,
    SequentialGComputation,
)
from cleverly.utils.bounds import resolve_g_bounds
from tests.studies.evidence.registry import registered

N = 1000

# The fixtures' arms are sparse under the floor, and this module reads the truncation label.
pytestmark = pytest.mark.usefixtures("without_sparse_arm_label")


def _frame(n: int = N, seed: int = 0, continuous: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(1.5 * w))
    if continuous:
        y = np.clip(0.5 + 0.1 * a + 0.1 * w + 0.05 * rng.normal(size=n), 0.0, 1.0)
    else:
        y = rng.binomial(1, expit(0.5 * a + w))
    return pd.DataFrame({"W": w, "A": a, "Y": y})


def _glm() -> LogisticRegression:
    return LogisticRegression(C=np.inf, max_iter=1000)


def _fit(
    g_bounds: Any = "auto",
    *,
    cross_fit: bool = False,
    frame: pd.DataFrame | None = None,
    **settings: Any,
) -> Any:
    if frame is None:
        frame = _frame()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                outcome_learner=settings.pop("outcome_learner", _glm()),
                treatment_learner=_glm(),
                g_bounds=g_bounds,
                cross_fit=cross_fit,
                random_state=0,
                **settings,
            )
            .fit(frame, outcome="Y", treatment="A")
            .single()
        )


def _supports(result: Any) -> list[Any]:
    return [estimate.support for estimate in result.estimates.values()]


def _truncated(result: Any) -> bool:
    supports = _supports(result)
    flagged = [TRUNCATION_OPENING in support.reason for support in supports]
    assert len(set(flagged)) == 1, "every estimate of a fit reads the same condition"
    return flagged[0]


class TestPointFits:
    @pytest.mark.parametrize("cross_fit", [False, True])
    @pytest.mark.parametrize("bounds", [0.3, (0.05, 0.95)])
    def test_a_narrow_bound_reads_experimental_and_keeps_its_row(
        self, cross_fit: bool, bounds: Any
    ) -> None:
        base = _fit(cross_fit=cross_fit)
        narrow = _fit(bounds, cross_fit=cross_fit)
        assert {s.label for s in _supports(base)} == {"supported"}
        assert {s.label for s in _supports(narrow)} == {"experimental"}
        assert {s.row for s in _supports(narrow)} == {s.row for s in _supports(base)}
        assert _truncated(narrow)
        for support in _supports(narrow):
            assert support.reason.count(TRUNCATION_OPENING) == 1
            # The condition names no roadmap item, so it adds no evidence.
            assert support.evidence == ()
        conditions = narrow.config.support_conditions
        assert [is_truncation_condition(c) for c in conditions] == [True]
        assert conditions[0].roadmap is None

    @pytest.mark.parametrize("bounds", ["auto", (0.01, 0.99), 0.01, 0.02])
    def test_a_covered_bound_reads_supported(self, bounds: Any) -> None:
        # 0.02 is narrower than the default threshold and wider than "auto" at n = 1,000.
        assert resolve_g_bounds("auto", N)[0] > 0.02
        result = _fit(bounds)
        assert {s.label for s in _supports(result)} == {"supported"}
        assert not _truncated(result)

    def test_the_att_bound_reads_its_own_auto(self) -> None:
        # "auto" is 0.025 on the ATT, so (0.025, 0.975) is covered there and not on the ATE.
        att = _fit((0.025, 0.975), estimands=("att",))
        assert {s.label for s in _supports(att)} == {"supported"}
        ate = _fit((0.025, 0.975), estimands=("ate",))
        assert _truncated(ate)

    def test_a_row_that_studied_a_narrower_bound_covers_it(self) -> None:
        # T02.continuous ran (0.025, 0.975); "auto" at n = 1,000 is about 0.023.
        frame = _frame(continuous=True)
        settings = {"outcome_learner": LinearRegression(), "q_bounds": (0.0, 1.0)}
        studied = _fit((0.025, 0.975), cross_fit=True, frame=frame, **settings)
        assert {s.row for s in _supports(studied)} == {"T02.continuous"}
        assert {s.label for s in _supports(studied)} == {"supported"}
        narrower = _fit((0.03, 0.97), cross_fit=True, frame=frame, **settings)
        assert {s.row for s in _supports(narrower)} == {"T02.continuous"}
        assert _truncated(narrower)

    @pytest.mark.parametrize("settings", [{}, {"multiplier_kind": "rademacher"}])
    def test_the_band_states_the_condition_once(self, settings: dict[str, Any]) -> None:
        # The band combines its own kind with its estimates, which carry the condition already.
        band = _fit((0.3, 0.7), **settings).simultaneous
        assert band is not None and band.support.label == "experimental"
        assert band.support.reason.count(TRUNCATION_OPENING) == 1

    def test_the_deliberate_mutation_drops_the_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_support, "truncation_reason", lambda *args, **kwargs: None)
        result = _fit(0.3)
        assert {s.label for s in _supports(result)} == {"supported"}


class TestPassedBack:
    """A caller that passes the fit's saved conditions back never doubles the sentence."""

    def test_a_retarget_with_the_saved_conditions_reads_one_sentence(self) -> None:
        narrow = _fit(0.3)
        estimator = TMLE(
            outcome_learner=_glm(), treatment_learner=_glm(), g_bounds=0.3, cross_fit=False
        )
        estimates, _ = estimator.retarget(
            narrow.data,
            narrow.nuisance,
            estimands=("ate",),
            conditions=narrow.config.support_conditions,
        )
        assert estimates["ate"].support.reason.count(TRUNCATION_OPENING) == 1

    def test_a_retarget_reads_the_bound_it_targets(self) -> None:
        fitted = _fit()
        estimator = TMLE(outcome_learner=_glm(), treatment_learner=_glm(), cross_fit=False)
        kwargs = {"estimands": ("ate",), "conditions": fitted.config.support_conditions}
        at_fit, _ = estimator.retarget(
            fitted.data,
            fitted.nuisance,
            g_bounds=fitted.config.g_bounds,
            g_bounds_conditional=fitted.config.g_bounds_conditional,
            **kwargs,
        )
        assert at_fit["ate"].support.label == "supported"
        narrow, _ = estimator.retarget(
            fitted.data,
            fitted.nuisance,
            g_bounds=(0.2, 0.8),
            g_bounds_conditional=(0.2, 0.8),
            **kwargs,
        )
        assert narrow["ate"].support.reason.count(TRUNCATION_OPENING) == 1

    def test_the_positivity_sweep_labels_each_bound_by_its_own(self) -> None:
        fitted = _fit()
        lower = float(fitted.config.g_bounds[0])
        frame = fitted.diagnostics.truncation_curve([0.2, lower, 0.025]).to_frame()
        assert "support" not in frame
        assert set(frame["bound"]) == {0.2, lower, 0.025}
        assert set(frame.loc[frame["is_fitted_bound"], "estimand"]) == set(fitted.estimates)
        for _, row in frame.iterrows():
            import json

            assert isinstance(json.loads(row["caution_counts"]), list)
            if row["is_fitted_bound"]:
                assert (
                    json.loads(row["caution_counts"])
                    == fitted[row["estimand"]].to_dict()["caution_counts"]
                )


def _riesz(representer: Any, g_bounds: Any) -> Any:
    import cleverly as cl

    study = cl.CausalStudy(
        _frame(), design=cl.PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(cl.ATE(reference=0)).estimate(
            cl.RieszTMLEMethod(representer=representer),
            outcome_learner=_glm(),
            treatment_learner=_glm(),
            random_state=1,
            **({} if g_bounds == "auto" else {"g_bounds": g_bounds}),
        )


class TestRieszFits:
    def test_the_riesz_engine_refuses_a_bound(self) -> None:
        # The Riesz engine keeps the default bound, so no Riesz fit reads a narrow one.
        from cleverly.exceptions import MethodConfigurationError
        from cleverly.riesz import AnalyticRepresenter

        assert _riesz(AnalyticRepresenter(), "auto")["ate"].support.label == "supported"
        with pytest.raises(MethodConfigurationError, match="g_bounds"):
            _riesz(AnalyticRepresenter(), 0.3)


class TestExemptRoutes:
    def test_a_declared_mechanism_is_not_truncated_by_its_bound(self) -> None:
        frame = _frame()
        frame["p"] = np.clip(expit(1.5 * frame["W"]), 0.15, 0.85)
        rng = np.random.default_rng(1)
        frame["A"] = rng.binomial(1, frame["p"])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            result = (
                TMLE(outcome_learner=_glm(), g_bounds=(0.1, 0.9), cross_fit=False)
                .fit(
                    frame,
                    outcome="Y",
                    treatment="A",
                    covariates=["W"],
                    treatment_probabilities=frame["p"].to_numpy(),
                )
                .single()
            )
        assert not _truncated(result)

    def test_point_bounded_groups_skip_the_direct_representer(self) -> None:
        key = _support.SupportKey(
            kind="point",
            engine=("riesz_tmle",),
            family=frozenset({"mean"}),
            outcome="binary",
            missing=("complete",),
            treatment=("binary",),
            weighting="unweighted",
            splitting=("in_sample",),
            dependence="",
            qualifiers=frozenset(),
            options=(("representer", "direct"),),
        )
        result = _fit()
        groups = _support._point_bounded_groups(TMLE(), result.data, key, ("ate",))
        assert groups == ()


class TestPolicyFits:
    """A policy's ratio reads ``g_bounds`` only through a categorical factor it changes."""

    def test_a_policy_that_reads_no_bounded_probability_drops_the_condition(
        self, exact_grid_law: Any, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dataclasses import replace

        from tests.unit import test_truncation_policy_ratio as policy

        monkeypatch.setitem(policy.SETTINGS, "g_bounds", 0.3)
        identity = policy._fit("categorical identity")
        assert not identity.nuisance.policies.reads_bounded_probability
        # No registered row covers these fits, so a row with the fit's key stands in.
        proto = next(row for row in registered_rows() if row.id == "T01.binary")
        stand_in = replace(proto, key=identity.config.support_key)
        monkeypatch.setattr(_support, "registered_rows", lambda: (stand_in,))
        identity = policy._fit("categorical identity")
        assert {e.support.label for e in identity.estimates.values()} == {"supported"}
        # The witness: the policy that changes the flag reads the bounded probability.
        moving = policy._fit("categorical density")
        assert moving.nuisance.policies.reads_bounded_probability
        assert [is_truncation_condition(c) for c in moving.config.support_conditions] == [True]

    def test_a_dose_policy_divides_by_no_bounded_probability(self, exact_grid_law: Any) -> None:
        from types import SimpleNamespace

        from tests.unit import test_point_vector_treatment as point_tests

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _, scalar = point_tests._sample_fits("density")
        assert scalar.data.is_continuous_treatment
        policy = SimpleNamespace(_axis="policy", _groups=lambda estimands: ["policy"])
        key = scalar.config.support_key
        assert _support._point_bounded_groups(policy, scalar.data, key, ("ate",)) == ()
        arm = SimpleNamespace(_axis="arm", _groups=lambda estimands: ["policy"])
        assert _support._point_bounded_groups(arm, scalar.data, key, ("ate",)) == ("policy",)


class TestOtherLabels:
    def test_the_ep_curve_and_the_score_assessment_read_the_condition(self) -> None:
        reason = truncation_reason([((0.3, 0.7), False)], N)
        assert reason is not None
        settings = {
            "scale": "difference",
            "mode": "schedule",
            "target": "curve",
            "outcome": "continuous",
            "measured_rule": True,
            "declared_learner": False,
            "weighted": False,
            "clustered": False,
            "missing": False,
            "by_arm": True,
            "n_folds": 5,
            "arms": 2,
            "known_mechanism": False,
        }
        assert ep_status(**settings)[0] == "supported"
        label, text = ep_status(**settings, truncation=reason)
        assert label == "experimental" and TRUNCATION_OPENING in text
        configuration = {
            "scale": "difference",
            "outcome": "continuous",
            "known_mechanism": False,
            "weighted": False,
            "clusters": None,
            "missing": False,
            "arms": 2,
            "n_folds": 10,
        }
        single, _ = score_assessment_support(**configuration)
        assert single.label == "supported"
        single, paired = score_assessment_support(**configuration, truncated=True)
        assert single.label == paired.label == "experimental"
        assert "g_bounds" in single.reason

    def test_mediation_reads_a_bound_above_auto(self) -> None:
        auto = resolve_g_bounds("auto", N)[0]
        common = {
            "functional": "interventional",
            "confounder": True,
            "outcome": "binary",
            "n_folds": 10,
        }
        assert mediation_support(**common, arms=2, bound=auto, n=N).label == "supported"
        assert mediation_support(**common, arms=2, bound=auto / 2, n=N).label == "supported"
        narrow = mediation_support(**common, arms=2, bound=0.1, n=N)
        assert narrow.label == "experimental" and narrow.evidence == ()

    def test_the_longitudinal_rule_advises_auto(self) -> None:
        assert truncation_reason([((0.01, 1.0), False)], None, longitudinal=True) is None
        assert truncation_reason([((0.005, 1.0), False)], None, longitudinal=True) is None
        # The upper bound counts too.
        assert truncation_reason([((0.01, 0.9), False)], None, longitudinal=True) is not None
        reason = truncation_reason([((0.05, 1.0), False)], None, longitudinal=True)
        assert reason is not None
        # The cumulative default is the sample-size rule, so the advice names it.
        assert "g_bounds='auto'" in reason and ",." not in reason
        assert reason.endswith(_support.TRUNCATION_LONGITUDINAL_ALTERNATIVE)

    def test_a_fitted_mediation_bound_reaches_the_label(self) -> None:
        from tests.unit import _capability_sweep_support as sweep

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fitted = sweep.fit_mediation_interventional()
        assert {e.support.label for e in fitted.estimates.values()} == {"supported"}
        # The same fit at a bound far above "auto" reads experimental through the engine.
        original = mediation_support

        def narrow(**kwargs: Any) -> Any:
            assert kwargs["bound"] == pytest.approx(resolve_g_bounds("auto", kwargs["n"])[0])
            return original(**{**kwargs, "bound": 0.2})

        import cleverly.estimators.mediation as mediation_module

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(mediation_module, "mediation_support", narrow)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                relabelled = sweep.fit_mediation_interventional()
        assert {e.support.label for e in relabelled.estimates.values()} == {"experimental"}


def _missing_frame(n: int = 2000) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(0.5 * w))
    y = rng.binomial(1, expit(0.5 * a + w)).astype(float)
    # P(observed) spans about (0.05, 0.99), so a floor of 0.3 binds on a tenth of the rows.
    observed = rng.binomial(1, expit(1.0 + 1.5 * w))
    return pd.DataFrame({"W": w, "A": a, "Y": np.where(observed == 1, y, np.nan), "D": observed})


def _missing_fit(
    nuisance_bound: float = 0.01, *, frame: pd.DataFrame | None = None, **settings: Any
) -> Any:
    frame = _missing_frame() if frame is None else frame
    fit_kwargs = settings.pop("fit_kwargs", {})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            TMLE(
                outcome_learner=_glm(),
                treatment_learner=_glm(),
                missingness_learner=_glm(),
                nuisance_bound=nuisance_bound,
                random_state=0,
                **{"estimands": ("ate",), "cross_fit": False, **settings},
            )
            .fit(frame, outcome="Y", treatment="A", delta="D", **fit_kwargs)
            .single()
        )


def _floored(result: Any) -> list[int]:
    return [
        e.support.reason.count(NUISANCE_FLOOR_OPENING + "outcome")
        for e in result.estimates.values()
    ]


class TestNuisanceFloor:
    """A ``nuisance_bound`` above the studied floor 0.01 makes a fit experimental (X182-F7)."""

    @pytest.mark.parametrize(("cross_fit", "row"), [(False, "T25"), (True, "T26.binary")])
    def test_a_raised_floor_reads_experimental_and_keeps_its_row(
        self, cross_fit: bool, row: str
    ) -> None:
        for floor in (0.01, 0.005):
            covered = _missing_fit(floor, cross_fit=cross_fit)
            assert {e.support.label for e in covered.estimates.values()} == {"supported"}
            assert {e.support.row for e in covered.estimates.values()} == {row}
        for floor in (0.1, 0.3):
            raised = _missing_fit(floor, cross_fit=cross_fit)
            assert {e.support.label for e in raised.estimates.values()} == {"experimental"}
            assert {e.support.row for e in raised.estimates.values()} == {row}
            assert _floored(raised) == [1]
            conditions = raised.config.support_conditions
            assert [is_nuisance_floor_condition(c) for c in conditions] == [True]
            assert conditions[0].roadmap is None
            assert conditions[0].alternative == NUISANCE_FLOOR_ALTERNATIVE

    def test_a_complete_fit_is_not_floored(self) -> None:
        result = _fit(estimands=("ate",), nuisance_bound=0.3)
        assert {e.support.label for e in result.estimates.values()} == {"supported"}
        assert not any(is_nuisance_floor_condition(c) for c in result.config.support_conditions)

    def test_the_natural_course_reads_the_floor(self) -> None:
        result = _missing_fit(0.3, estimands=("ey_obs",))
        assert {e.support.row for e in result.estimates.values()} != {None}
        assert set(_floored(result)) == {1}

    def test_a_declared_treatment_mechanism_still_reads_the_floor(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from dataclasses import replace

        frame = _missing_frame()
        declared = {"treatment_probabilities": expit(0.5 * frame["W"]).to_numpy()}
        settings = {"frame": frame, "fit_kwargs": {**declared, "covariates": ["W"]}}
        # No registered row covers the fit, so a row with the fit's key stands in.
        key = _missing_fit(0.3, **settings).config.support_key
        proto = next(row for row in registered_rows() if row.id == "T25")
        monkeypatch.setattr(_support, "registered_rows", lambda: (replace(proto, key=key),))
        conditions = _missing_fit(0.3, **settings).config.support_conditions
        assert [is_nuisance_floor_condition(c) for c in conditions] == [True]
        conditions = _missing_fit(0.01, **settings).config.support_conditions
        assert conditions == ()

    def test_both_conditions_read_once_each_with_their_own_advice(self) -> None:
        result = _missing_fit(0.3, g_bounds=0.3)
        conditions = result.config.support_conditions
        assert sorted(is_truncation_condition(c) for c in conditions) == [False, True]
        assert sorted(is_nuisance_floor_condition(c) for c in conditions) == [False, True]
        advice = {c.alternative for c in conditions}
        assert advice == {_support.TRUNCATION_ALTERNATIVE, NUISANCE_FLOOR_ALTERNATIVE}
        reason = result.estimates["ate"].support.reason
        assert reason.count(TRUNCATION_OPENING) == 1 and _floored(result) == [1]

    def test_a_retarget_with_the_saved_conditions_reads_one_sentence(self) -> None:
        raised = _missing_fit(0.3)
        estimator = TMLE(
            outcome_learner=_glm(),
            treatment_learner=_glm(),
            missingness_learner=_glm(),
            nuisance_bound=0.3,
            cross_fit=False,
        )
        kwargs = {"estimands": ("ate",), "conditions": raised.config.support_conditions}
        estimates, _ = estimator.retarget(raised.data, raised.nuisance, **kwargs)
        assert estimates["ate"].support.reason.count(NUISANCE_FLOOR_OPENING) == 1
        lowered, _ = estimator.retarget(raised.data, raised.nuisance, nuisance_bound=0.01, **kwargs)
        assert NUISANCE_FLOOR_OPENING + "outcome" not in lowered["ate"].support.reason

    def test_the_mechanism_sweep_labels_each_floor_by_its_own(self) -> None:
        for fitted_floor in (0.01, 0.3):
            fitted = _missing_fit(fitted_floor)
            frame = fitted.diagnostics.truncation_curve([0.3, 0.01], mechanism=True).to_frame()
            assert set(frame["bound"]) == {0.3, 0.01}
            for _, row in frame.iterrows():
                import json

                assert isinstance(json.loads(row["caution_counts"]), list)
                if np.isclose(row["bound"], fitted_floor):
                    assert (
                        json.loads(row["caution_counts"])
                        == fitted[row["estimand"]].to_dict()["caution_counts"]
                    )

    def test_drtmle_and_a_missing_treatment_read_the_floor(self) -> None:
        from cleverly.estimators import DRTMLE

        frame = _missing_frame()
        settings = {"outcome_learner": _glm(), "treatment_learner": _glm()}
        settings["missingness_learner"] = _glm()
        settings["reduced_outcome_learner"] = LinearRegression()
        settings["reduced_mechanism_residual_learner"] = LinearRegression()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fits = {
                floor: DRTMLE(**settings, nuisance_bound=floor, estimands=("ate",), cross_fit=False)
                .fit(frame, outcome="Y", treatment="A", delta="D")
                .single()
                for floor in (0.01, 0.3)
            }
        assert {e.support.label for e in fits[0.01].estimates.values()} == {"supported"}
        assert set(_floored(fits[0.3])) == {1}
        # A missing treatment adds its own mechanism to the sentence.
        frame["DA"] = 1
        frame.loc[frame.index[::17], ["A", "DA"]] = [np.nan, 0]
        fit_kwargs = {"fit_kwargs": {"treatment_delta": "DA"}}
        reason = _missing_fit(0.3, frame=frame, **fit_kwargs).estimates["ate"].support.reason
        assert "treatment missingness mechanism are bounded below" in reason

    def test_the_deliberate_mutation_drops_the_label(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(_support, "nuisance_floor_reason", lambda *args, **kwargs: None)
        result = _missing_fit(0.3)
        assert {e.support.label for e in result.estimates.values()} == {"supported"}

    def test_the_floor_rule(self) -> None:
        mechanisms = ["outcome missingness mechanism"]
        assert nuisance_floor_reason(0.01 * (1 + 1e-12), mechanisms) is None
        assert nuisance_floor_reason(0.3, []) is None
        both = nuisance_floor_reason(0.3, [*mechanisms, "intermediate mechanism"])
        assert both is not None and " are bounded below at nuisance_bound=0.3" in both


LONGITUDINAL_COLUMNS = {
    "outcome": "Y",
    "treatment": ["A1", "A2"],
    "baseline": ["W1", "W2"],
    "time_varying": [[], ["L2"]],
    "censoring": ["C1", "C2"],
}
REGIMENS = {"always": 1, "never": 0}


def _panel(n: int = 300) -> pd.DataFrame:
    from cleverly.datasets import make_longitudinal

    frame, _ = make_longitudinal(n=n, seed=0, censoring=True)
    return frame


def _quiet(fit: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return fit()


def _ltmle(g_bounds: Any) -> LTMLE:
    return LTMLE(
        REGIMENS,
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        censoring_learner=GLM(family="binomial"),
        n_folds=1,
        g_bounds=g_bounds,
        simultaneous=False,
        random_state=0,
    )


def _labels(result: Any) -> set[tuple[str, str | None, bool]]:
    return {
        (e.support.label, e.support.row, TRUNCATION_OPENING in e.support.reason)
        for e in result.estimates.values()
    }


class TestLongitudinalFits:
    @pytest.mark.parametrize("bounds", [(0.01, 1.0), 0.01])
    def test_the_default_cumulative_bound_reads_supported(self, bounds: Any) -> None:
        # Enough rows follow each plan for the width of its outcome models.
        result = _quiet(lambda: _ltmle(bounds).fit(_panel(4_000), **LONGITUDINAL_COLUMNS))
        assert _labels(result) == {("supported", "G01", False)}

    def test_a_narrow_cumulative_bound_reads_experimental(self) -> None:
        result = _quiet(lambda: _ltmle((0.05, 1.0)).fit(_panel(), **LONGITUDINAL_COLUMNS))
        assert _labels(result) == {("experimental", "G01", True)}

    def test_the_blip_projection_reads_the_condition(self) -> None:
        def fit(bounds: tuple[float, float]) -> Any:
            return BlipProjection(
                features={2: ["L2"]},
                outcome_learner=GLM(family="binomial"),
                treatment_learner=GLM(family="binomial"),
                pseudo_learner=GLM(family="gaussian"),
                n_folds=5,
                g_bounds=bounds,
                random_state=0,
            ).fit(_panel(), **LONGITUDINAL_COLUMNS)

        row = "G66.pre_node_censoring.two_nodes"
        # Few of these rows decide the other two blips, which reads experimental at any bound.
        dense = "blip_projection[A2:1.0:intercept]"
        for bounds, expected in (
            ((0.01, 1.0), ("supported", row, False)),
            ((0.05, 1.0), ("experimental", row, True)),
        ):
            result = _quiet(lambda bounds=bounds: fit(bounds))
            support = result[dense].support
            assert result[dense].stamped_df is None
            assert (support.label, support.row, TRUNCATION_OPENING in support.reason) == expected
            assert all(shown == expected[2] for _, _, shown in _labels(result))
            # The summary says which rows a reason holds for.
            why = [
                w
                for w in str(result.summary(detail="full")).split("Why ")[1:]
                if " experimental: " in w
            ]
            assert why and all(not w.startswith("the rows are") for w in why)
            named = [dense in w.split("experimental: ")[0] for w in why]
            assert any(named) == expected[2]

    def test_the_g_computation_baseline_is_exempt(self) -> None:
        # The baseline's bound moves diagnostics only, so on G01's row it adds no condition,
        # where LTMLE at the same bound does.
        data = LongitudinalData.from_frame(_panel(), **LONGITUDINAL_COLUMNS)
        g01 = next(row for row in registered_rows() if row.id == "G01")
        classification = _support.Classification(g01.key, {}, g01)
        gcomp = SequentialGComputation(REGIMENS, g_bounds=(0.05, 1.0))
        exempt = _support.longitudinal_truncation(classification, gcomp, data, ())
        assert exempt.conditions == ()
        flagged = _support.longitudinal_truncation(classification, _ltmle((0.05, 1.0)), data, ())
        assert [is_truncation_condition(c) for c in flagged.conditions] == [True]
        # Every factor declared known leaves no estimated factor in the product.
        known = ("known_treatment@1", "known_treatment@2", "known_censoring@1", "known_censoring@2")
        declared = _support.longitudinal_truncation(
            classification, _ltmle((0.05, 1.0)), data, known
        )
        assert declared.conditions == ()


class TestReplays:
    """The longitudinal truncation curve replays a fit at other bounds under the fit's record."""

    REASON = truncation_reason([((0.05, 1.0), False)], None, longitudinal=True)

    def test_a_replay_at_the_fitted_bound_reproduces_the_record(self) -> None:
        from cleverly._support import REPLICATE_BELOW_FLOOR_REASON, Support, replay_support

        assert self.REASON is not None
        fitted = Support(
            "experimental", f"{self.REASON} {REPLICATE_BELOW_FLOOR_REASON}", ("X",), row="G01"
        )
        assert replay_support(fitted, self.REASON) == fitted

    def test_a_replay_at_another_narrow_bound_names_that_bound(self) -> None:
        from cleverly._support import Support, replay_support

        other = truncation_reason([((0.2, 1.0), False)], None, longitudinal=True)
        assert self.REASON is not None and other is not None
        fitted = Support("experimental", f"Before. {self.REASON} After.", ("X",), row="G01")
        replayed = replay_support(fitted, other)
        assert replayed.reason == f"Before. {other} After."
        supported = Support("supported", "Row G01 covers this configuration.", ("s",), row="G01")
        moved = replay_support(supported, other)
        assert moved.label == "experimental" and moved.reason == other and moved.evidence == ()
        assert replay_support(supported, None) == supported

    def test_the_curve_relabels_a_narrow_replay(self) -> None:
        from cleverly.longitudinal import estimator as module

        fitted = _quiet(lambda: _ltmle((0.01, 1.0)).fit(_panel(), **LONGITUDINAL_COLUMNS))
        replay = module._refit_bound(fitted, fitted.repeats[0], (0.05, 1.0))
        labels = {e.support.label for e in replay.estimates.values()}
        assert labels == {"experimental"}
        at_fit = module._refit_bound(fitted, fitted.repeats[0], (0.01, 1.0))
        assert {e.support for e in at_fit.estimates.values()} == {
            e.support for e in fitted.estimates.values()
        }


class TestLongitudinalFactors:
    """Which factors of the cumulative product the bound reaches."""

    @staticmethod
    def data() -> Any:
        return LongitudinalData.from_frame(_panel(), **LONGITUDINAL_COLUMNS)

    def test_a_dose_node_is_not_bounded_and_a_mixed_one_only_on_the_density_route(self) -> None:
        assert _support._bounded_node("categorical", "classifier")
        assert not _support._bounded_node("continuous", "density")
        assert _support._bounded_node("mixed", "density")
        assert not _support._bounded_node("mixed", "classifier")

    def test_ipsi_counts_only_its_censoring_factors(self) -> None:
        data = self.data()
        bounds = (0.05, 1.0)
        known_censoring = ("known_censoring@1", "known_censoring@2")
        assert _support.longitudinal_bound_reason("ipsi", data, (), "density", bounds, "G01")
        # With every censoring factor known only the tilted treatment factors remain.
        assert (
            _support.longitudinal_bound_reason(
                "ipsi", data, known_censoring, "density", bounds, "G01"
            )
            is None
        )
        assert _support.longitudinal_bound_reason(
            "tmle", data, known_censoring, "density", bounds, "G01"
        )


def _manifest_bounds(slug: str, records: dict[str, Any]) -> list[tuple[float, float]] | None:
    """The fixed bounds a study's manifest records, or ``None`` when it records none."""
    path = records[slug].artifacts / "manifest.json"
    if not path.is_file():
        return None
    configuration = json.loads(path.read_text(encoding="utf-8")).get("configuration", {})
    value = configuration.get("g_bounds")
    if value is None or isinstance(value, str):
        return None
    values = value.values() if isinstance(value, dict) else [value]
    pairs = []
    for item in values:
        if isinstance(item, (int, float)):
            pairs.append((float(item), 1.0 - float(item)))
        else:
            pairs.append((float(item[0]), float(item[1])))
    return pairs


def test_each_studied_bound_is_the_narrowest_its_evidence_ran() -> None:
    """An entry is the narrowest bound any study of the row ran, when narrower than the default.

    A cell at that bound measured the row's interval there. A study that records no bound ran
    ``"auto"`` or the default and adds nothing. C11's ``g_bounds_by_cell`` cell is measured
    against the clipped parameter, not the ATE, and the manifests read here do not hold it.
    """
    records = {record.slug: record for record in registered()}
    expected: dict[str, tuple[float, float]] = {}
    for row in registered_rows():
        if "known_mechanism" in row.key.qualifiers or row.key.kind != "point":
            continue
        ran = [_manifest_bounds(slug, records) for slug in row.evidence if slug in records]
        pairs = [pair for found in ran if found for pair in found]
        if not pairs:
            continue
        narrowest = max(pairs, key=lambda pair: pair[0])
        if narrowest[0] > 0.01 + 1e-12:
            expected[row.id] = narrowest
    assert dict(STUDIED_G_BOUNDS) == expected


def test_every_studied_row_is_a_registered_row() -> None:
    ids = {row.id for row in registered_rows()}
    assert set(STUDIED_G_BOUNDS) <= ids
