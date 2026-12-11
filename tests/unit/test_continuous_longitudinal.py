"""The continuous-time longitudinal TMLE on draws: reduction, refusals, warnings, folds, the cap.

T-e5, T-e14, T-e17, T-e18, T-e21, T-e22 and T-e23 of X6 part (e), and the result's methods. The
exact-law checks are in ``test_continuous_longitudinal_exact.py``.
"""

from __future__ import annotations

import json
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from cleverly.exceptions import (
    CapabilityError,
    DataError,
    MethodConfigurationError,
    PositivityWarning,
)
from cleverly.inference.sparse import influence_row
from cleverly.interventions import Incremental, Rule, Shift, Static, Stochastic
from cleverly.sensitivity import evalue
from cleverly.survival import (
    ContinuousLongitudinalData,
    ContinuousLongitudinalResult,
    ContinuousLongitudinalTMLE,
    ContinuousSurvivalTMLE,
    CoxHazard,
    longitudinal,
)
from cleverly.survival import _longitudinal_nuisance as nuisance
from cleverly.survival import longitudinal_result as labels
from cleverly.survival.diagnostics import continuous_truncation_curve
from cleverly.survival.longitudinal_result import (
    LONGITUDINAL_DEFAULTS,
    continuous_longitudinal_support,
)
from cleverly.validation import refute
from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct

pytestmark = pytest.mark.xdist_group("continuous_longitudinal")

COX = {
    "hazard_library": [CoxHazard("main")],
    "visit_library": [CoxHazard("main")],
    "censoring_library": [CoxHazard("main")],
}
REGIMES = {"always": 1, "never": 0}


def _fit(frame: pd.DataFrame, horizons: Any = (10.0, 20.0), **kwargs: Any) -> Any:
    settings: dict[str, Any] = {
        "regimens": REGIMES,
        "reference": "never",
        "cross_fit": False,
        "random_state": 0,
        **COX,
    }
    settings.update(kwargs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousLongitudinalTMLE(list(horizons), **settings).fit(frame, **CT_COLUMNS)


@pytest.fixture(scope="module")
def frame() -> pd.DataFrame:
    return simulate_ct(300, 1)


@pytest.fixture(scope="module")
def result(frame: pd.DataFrame) -> Any:
    return _fit(frame)


# ---------------------------------------------------------------------- T-e5


@pytest.mark.parametrize("end", [30.0, 20.0])
def test_reduces_to_the_baseline_engine(end: float) -> None:
    """T-e5 (ii): with no visit, the initial fits and the targeted risks match the baseline.

    Both engines fit on the window up to the last target time, 20: at ``end`` 30 follow-up runs
    past it, and at ``end`` 20 the end of follow-up puts a mass of censorings at it, which
    neither censoring fit reads (Fix-21).
    """
    frame = simulate_ct(300, 3, end=end, visits=False)
    if end == 20.0:
        assert np.any((frame["stop"] == 20.0) & (frame["event"] == 0))
    else:
        assert np.any(frame["stop"] > 20.0)
    data = ContinuousLongitudinalData.from_frame(
        frame,
        id="id",
        start="start",
        stop="stop",
        event="event",
        treatment="A",
        baseline=["W1", "W2"],
        time_varying=["L"],
    )
    libraries = {"hazard_library": [CoxHazard("main")], "censoring_library": [CoxHazard("main")]}
    for steps, tol in ((0, None), (500, 1e-3)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            baseline = ContinuousSurvivalTMLE(
                [10.0, 20.0],
                cross_fit=False,
                random_state=0,
                variance="influence_curve",
                max_iter=steps,
                tol=tol,
                **libraries,
            ).fit_data(data.baseline_view())
            engine = ContinuousLongitudinalTMLE(
                [10.0, 20.0],
                regimens={"0": 0, "1": 1},
                cross_fit=False,
                random_state=0,
                max_iter=steps,
                tol=tol,
                visit_library=[CoxHazard("main")],
                **libraries,
            ).fit_data(data)
        for name, estimate in baseline.items():
            other = engine[name]
            if steps == 0:
                # The untargeted plug-in and its influence curve at the initial hazards.
                assert other.psi == pytest.approx(estimate.psi, abs=1e-10)
                np.testing.assert_allclose(
                    other.influence_curve, estimate.influence_curve, atol=1e-10
                )
            elif name.startswith(("cif_", "ate_")):
                # Each engine stops within its own cutoff, one regime at a time here.
                sigma = estimate.std_error * np.sqrt(300)
                assert abs(other.psi - estimate.psi) <= 2 * 1e-3 * sigma


def test_saturated_fits_reduce_to_the_baseline_engine(monkeypatch: Any) -> None:
    """T-e5 (i): with no visit and saturated learners in sample, no walk moves and every
    estimate, standard error and influence curve equals the baseline engine's to 1e-10.

    1,500 units keep every cell of ``(A, W1, W2, L)`` populated with survivors, so no hazard
    jump reaches one and the saturated initial fits solve every score. The baseline refuses a
    user treatment learner in sample, so the test sets ``cross_fit`` after construction, as
    the longitudinal side lifts C13.
    """
    from tests.unit._continuous_longitudinal_support import (
        CellClassifier,
        CellHazard,
        CellRegressor,
    )

    monkeypatch.setattr(longitudinal, "_user_learners_in_sample", lambda estimator: None)
    data = ContinuousLongitudinalData.from_frame(
        simulate_ct(1500, 3, visits=False),
        id="id",
        start="start",
        stop="stop",
        event="event",
        treatment="A",
        baseline=["W1", "W2"],
        time_varying=["L"],
    )
    saturated = {
        "hazard_library": [CellHazard()],
        "censoring_library": [CellHazard()],
        "treatment_learner": CellClassifier(),
        "g_bounds": 1e-6,
        "tol": 1e-12,
        "random_state": 0,
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        baseline_estimator = ContinuousSurvivalTMLE(
            [10.0, 20.0], variance="influence_curve", **saturated
        )
        baseline_estimator.cross_fit = False
        baseline = baseline_estimator.fit_data(data.baseline_view())
        engine = ContinuousLongitudinalTMLE(
            [10.0, 20.0],
            regimens={"0": 0, "1": 1},
            cross_fit=False,
            visit_library=[CellHazard()],
            continuation_learner=CellRegressor(),
            **saturated,
        ).fit_data(data)
    assert baseline.record.steps == 0 and baseline.record.converged
    assert engine.record.steps == ((0,), (0,)) and engine.record.converged
    for name, estimate in baseline.items():
        other = engine[name]
        assert other.psi == pytest.approx(estimate.psi, abs=1e-10), name
        assert other.std_error == pytest.approx(estimate.std_error, abs=1e-10), name
        np.testing.assert_allclose(other.influence_curve, estimate.influence_curve, atol=1e-10)


# ---------------------------------------------------------------------- the result


def test_result_reads_every_regime(result: Any) -> None:
    assert isinstance(result, ContinuousLongitudinalResult)
    assert result.arms == ("never", "always")
    curve = result.curve()
    assert list(curve["arm"]).count("always vs never") == 4
    rd = result["ate_regimen[always vs never, 1 @ t=10]"]
    always, never = (result[f"cif_regimen[{a}, 1 @ t=10]"] for a in ("always", "never"))
    assert rd.psi == pytest.approx(always.psi - never.psi)
    ratio = result.ratio("cif_regimen[always, 1 @ t=10]", "cif_regimen[never, 1 @ t=10]")
    assert ratio.psi == pytest.approx(always.psi / never.psi)
    total = result.contrast(
        lambda x: x[0] + x[1], ["cif_regimen[always, 1 @ t=20]", "cif_regimen[always, 2 @ t=20]"]
    )
    assert total.support.label == "experimental"
    json.dumps(result.to_dict(), allow_nan=False)
    assert len(result.to_frame()) == len(result)
    assert set(result.initial_estimates) <= set(result)


def test_initial_estimates_follow_the_arms(frame: pd.DataFrame) -> None:
    """With no step, each initial risk is its estimate, whatever order the regimes came in.

    The record keeps the regimes in the order given and the result puts the reference first;
    here the two orders differ, so reading the record in the result's order would swap them.
    """
    fit = _fit(frame, regimens={"never": 0, "always": 1}, reference="always", max_iter=0)
    assert fit.arms == ("always", "never")
    assert fit.record.regimes == ("never", "always")
    initial = fit.initial_estimates
    assert set(initial) == {name for name in fit if not name.startswith("rr_")}
    for name, value in initial.items():
        assert value == pytest.approx(fit[name].psi, abs=1e-12)
    always, never = (fit[f"cif_regimen[{a}, 1 @ t=10]"].psi for a in ("always", "never"))
    assert always != pytest.approx(never)


#: A configuration the registered study measures: every condition of the support rule holds.
MEASURED: dict[str, Any] = {
    "n": 1_000,
    "causes": 2,
    "cross_fitted": True,
    "settings": dict(LONGITUDINAL_DEFAULTS),
    "event_share": 0.15,
    "variance_rel_sd": 0.15,
    "followers": {"always": 100, "never": 60},
    "past_cap": {"always": (4, 0.05), "never": (4, 0.1)},
    "last": 30.0,
    "bounded_share": 0.0,
    "jump_bounded": False,
    "visit_bounded": False,
}


def _label(scale: str = "difference", **changes: Any) -> Any:
    return continuous_longitudinal_support(scale=scale, **{**MEASURED, **changes})


def test_a_measured_risk_and_difference_read_supported() -> None:
    """Every condition of the rule holds: risks and differences read supported, ratios do not."""
    for scale in ("level", "difference"):
        support = _label(scale)
        assert support.label == "supported", support.reason
        assert support.evidence == (labels.CONTINUOUS_LONGITUDINAL_STUDY,)
    ratio = _label("ratio")
    assert ratio.label == "experimental"
    assert ratio.reason == labels.RATIO_REASON


_LOW, _HIGH = labels.LONGITUDINAL_EVENT_SHARE
_FLOOR = labels.LONGITUDINAL_PAST_CAP_SHARE


@pytest.mark.parametrize(
    ("inside", "outside", "text"),
    [
        ({"n": labels.LONGITUDINAL_N}, {"n": labels.LONGITUDINAL_N - 1}, "units"),
        ({"causes": 2}, {"causes": 1}, "1 cause,"),
        ({"causes": 2}, {"causes": 3}, "3 causes"),
        ({"event_share": _LOW}, {"event_share": np.nextafter(_LOW, 0.0)}, "outside the shares"),
        ({"event_share": _HIGH}, {"event_share": np.nextafter(_HIGH, 1.0)}, "outside the shares"),
        (
            {"variance_rel_sd": labels.LONGITUDINAL_REL_SD},
            {"variance_rel_sd": np.nextafter(labels.LONGITUDINAL_REL_SD, 1.0)},
            "sparse",
        ),
        (
            {"followers": {"always": 100, "never": labels.LONGITUDINAL_FOLLOWERS}},
            {"followers": {"always": 100, "never": labels.LONGITUDINAL_FOLLOWERS - 1}},
            "regime 'never' at every decision visit",
        ),
        (
            {"past_cap": {"always": (4, _FLOOR), "never": (4, 0.1)}},
            {"past_cap": {"always": (4, np.nextafter(_FLOOR, 1.0)), "never": (4, 0.1)}},
            "regime 'always''s followers",
        ),
        (
            {"bounded_share": labels.LONGITUDINAL_BOUNDED_SHARE},
            {"bounded_share": np.nextafter(labels.LONGITUDINAL_BOUNDED_SHARE, 1.0)},
            "weight floor",
        ),
        ({"jump_bounded": False}, {"jump_bounded": True}, labels.JUMP_BOUND_REASON),
        ({"visit_bounded": False}, {"visit_bounded": True}, labels.VISIT_BOUND_REASON),
        ({"cross_fitted": True}, {"cross_fitted": False}, "in sample"),
    ],
)
def test_each_condition_has_a_witness_on_each_side(
    inside: dict[str, Any], outside: dict[str, Any], text: str
) -> None:
    """Plan 3.5.9: each constant read from the study's floors, a value at it and one past it."""
    for scale in ("level", "difference"):
        assert _label(scale, **inside).label == "supported"
        support = _label(scale, **outside)
        assert support.label == "experimental"
        assert text in support.reason
        assert support.evidence == ("X6",)


@pytest.mark.parametrize("key", sorted(LONGITUDINAL_DEFAULTS))
def test_each_setting_away_from_the_measured_value_reads_experimental(key: str) -> None:
    changed = {"tol": 1e-3, "g_bounds": 0.01, "norm": "variance"}.get(key, "other")
    support = _label(settings={**LONGITUDINAL_DEFAULTS, key: changed})
    assert support.label == "experimental"
    assert f"sets {key} away from the default" in support.reason


def test_every_shortfall_is_named() -> None:
    """The reason lists every condition that fails, not only the first."""
    support = _label(n=500, causes=1, event_share=0.5, jump_bounded=True)
    assert support.reason.count("registered continuous-time-longitudinal study") >= 3
    assert labels.JUMP_BOUND_REASON in support.reason


def test_each_estimate_reads_its_own_time_cause_and_regimes(result: Any) -> None:
    """The result passes each estimate its own event share, curve, followers and cap share.

    The fixture is in sample with one-member libraries, so every estimate reads experimental;
    the label is recomputed from the record and the data by each name's regime, cause and time.
    """
    record, data = result.record, result.data
    regimes = list(record.regimes)
    estimator = result.estimator
    settings = {key: getattr(estimator, key) for key in LONGITUDINAL_DEFAULTS}
    for name, estimate in result.items():
        head, rest = name.split("[", 1)
        arms, tail = rest.rstrip("]").split(", ")
        cause, time = tail.split(" @ t=")
        index = estimator.horizons.index(float(time))
        involved = arms.split(" vs ")
        expected = continuous_longitudinal_support(
            scale={"cif_regimen": "level", "ate_regimen": "difference"}.get(head, "ratio"),
            n=result.n,
            causes=len(result.causes),
            cross_fitted=False,
            settings=settings,
            event_share=float(np.mean((data.event == int(cause)) & (data.time <= float(time)))),
            variance_rel_sd=influence_row(name, estimate.influence_curve).variance_rel_sd,
            followers={a: record.followers_at_last[regimes.index(a)] for a in involved},
            past_cap={
                a: (record.caps[regimes.index(a)], record.past_cap_share[regimes.index(a)][index])
                for a in involved
            },
            last=estimator.horizons[-1],
            bounded_share=record.bounded_share,
            jump_bounded=record.jump_bound_share > 0,
            visit_bounded=record.visit_bound_share > 0,
        )
        assert estimate.support == expected, name
        assert estimate.support.label == "experimental"


def test_a_chosen_shipped_library_reads_no_learner_reason(result: Any) -> None:
    """The label does not read which hazard libraries the fit used (X129).

    The fixture's one-member Cox libraries are shipped learners, which C13 lets through in
    sample. The library does not certify nuisance learners, so the label names no learner; the
    fixture reads experimental only because it is in sample.
    """
    for estimate in result.values():
        assert "learner" not in estimate.support.reason
        assert "in sample" in estimate.support.reason


def test_restricted_means_and_assessments_refuse(result: Any) -> None:
    """C9, and the refits and sensitivity analyses the plan refuses (3.5.11)."""
    with pytest.raises(CapabilityError, match="restricted mean is not one of its targets"):
        result.rmtl("always", 10.0)
    with pytest.raises(CapabilityError, match="restricted mean"):
        result.rmst("always", 10.0)
    with pytest.raises(CapabilityError, match="no adapter replays") as caught:
        result.refute()
    assert caught.value.refusal.roadmap == "X105"
    with pytest.raises(CapabilityError, match="point exposure") as caught:
        result.sensitivity.evalue()
    assert caught.value.refusal.reason.value == "inference_gap"
    with pytest.raises(CapabilityError, match="not a target time"):
        result.curve(times=[15.0])


def test_summary_diagnostics_and_batteries_read_the_record(result: Any) -> None:
    """T-e19: the summary, the record's diagnostics, and batteries that name each refusal."""
    record = result.record
    assert "irregular visits" in str(result.summary())
    assert "Assumptions" in str(result.summary(detail="full"))
    support = result.diagnostics.support()
    assert support.bounded_share == record.bounded_share
    assert support.caps == dict(zip(record.regimes, record.caps, strict=True))
    scores = result.diagnostics.score_equations()
    assert scores.passed == record.converged
    assert scores.cutoff == record.cutoff
    with pytest.raises(CapabilityError, match="s_n / N"):
        result.diagnostics.score_equations(tolerance=1e-3)
    nuisances = result.diagnostics.nuisance_models()
    assert [row.role for row in nuisances.rows][-2:] == ["censoring hazard", "treatment"]
    report = result.assess()
    refused = {item.name: item.refusal for item in report.diagnostics.items if item.refusal}
    assert refused["refute"].roadmap == "X105"
    assert refused["truncation_curve"].roadmap == "X105"
    reasons = {item.refusal.reason.value for item in report.sensitivity.items}
    assert reasons == {"inference_gap"}
    assert result.validate().passed
    with pytest.raises(CapabilityError, match="no adapter replays") as caught:
        refute(result)
    assert caught.value.refusal.roadmap == "X105"
    with pytest.raises(CapabilityError, match="no adapter replays"):
        continuous_truncation_curve(result)
    with pytest.raises(CapabilityError, match="point exposure"):
        evalue(result)


def test_record_states_the_window_and_the_cap(result: Any) -> None:
    """The record of 3.5.3: the history window, K* and the share past it."""
    record = result.record
    assert "window" in record.history_restriction
    assert all(cap >= 1 for cap in record.caps)
    assert all(share >= 0.0 for row in record.past_cap_share for share in row)


# ---------------------------------------------------------------------- T-e14, T-e17


@pytest.mark.parametrize("seed", range(20))
def test_risks_are_monotone_and_sum_below_one(seed: int) -> None:
    """T-e14: each regime's plug-in risks rise with the target time; the causes sum to <= 1.

    The plan names the default learners. The hazards here are one-member Cox libraries in
    sample, with no step, for the fast tier. The property rests on the binned continuation,
    which keeps its default learner here.
    """
    fit = _fit(simulate_ct(120, 100 + seed), horizons=(20.0, 25.0, 30.0), max_iter=0)
    for arm in fit.arms:
        risks = np.array(
            [[fit[f"cif_regimen[{arm}, {c} @ t={t}]"].psi for t in (20, 25, 30)] for c in (1, 2)]
        )
        assert np.all(np.diff(risks, axis=1) >= -1e-12)
        assert np.all(risks.sum(axis=0) <= 1 + 1e-12)


def test_threads_and_memory_budget_do_not_change_the_fit(frame: pd.DataFrame) -> None:
    """T-e17: n_jobs and a budget above the prediction leave every estimate bit-identical."""
    one = _fit(frame)
    many = _fit(frame, n_jobs=4, max_memory_bytes=10**10)
    for name, estimate in one.items():
        assert many[name].psi == estimate.psi
        np.testing.assert_array_equal(many[name].influence_curve, estimate.influence_curve)
    with pytest.raises(Exception, match="memory"):
        _fit(frame, max_memory_bytes=10**4)


# ---------------------------------------------------------------------- T-e18


@pytest.mark.parametrize(
    ("value", "kind"),
    [
        (Stochastic(lambda x: 0.5, name="half", density_kind="known"), "a known stochastic policy"),
        (Shift(1.0, None), "a modified treatment policy"),
        (Incremental(2.0), "an odds tilt"),
        ({"visits": 1}, "an intervention on the visit intensity"),
    ],
)
def test_other_policies_refuse(value: Any, kind: str) -> None:
    """C7: every policy other than a static level or a deterministic rule."""
    with pytest.raises(CapabilityError, match=kind) as caught:
        ContinuousLongitudinalTMLE([10.0], regimens={"a": value, "never": 0})
    assert "not built in continuous time" in str(caught.value)


def _known(function: Any) -> Rule:
    return Rule(function, "rule", rule_kind="known")


def test_rules_need_the_known_declaration(frame: pd.DataFrame) -> None:
    """S1: a Rule declared known is a regime; a bare callable or an undeclared Rule refuses."""

    def treat_when_l(f: Any) -> Any:
        return (f["L"] == 1).astype(int)

    fit = _fit(frame, regimens={"rule": _known(treat_when_l), "never": 0})
    assert fit.arms == ("never", "rule")
    with pytest.raises(CapabilityError, match="needs a declaration") as caught:
        ContinuousLongitudinalTMLE([10.0], regimens={"rule": treat_when_l, "never": 0})
    assert caught.value.refusal.reason.value == "invalid_declaration"
    # A Rule whose declaration was changed after it was built refuses at the estimator.
    undeclared = _known(treat_when_l)
    object.__setattr__(undeclared, "rule_kind", None)
    with pytest.raises(CapabilityError, match="needs a declaration"):
        ContinuousLongitudinalTMLE([10.0], regimens={"rule": undeclared, "never": 0})
    object.__setattr__(undeclared, "rule_kind", "estimated")
    with pytest.raises(CapabilityError, match="learned from the analysis sample"):
        ContinuousLongitudinalTMLE([10.0], regimens={"rule": undeclared, "never": 0})


def test_static_intervention_reads_its_level(frame: pd.DataFrame) -> None:
    fit = _fit(frame, regimens={"always": Static(1), "never": Static(0)})
    assert fit.arms == ("never", "always")


def test_continuous_and_multilevel_treatments_refuse(frame: pd.DataFrame) -> None:
    """C7 for a continuous treatment, C14 for more than two levels."""
    continuous = frame.assign(A=frame["A"] + np.linspace(0.01, 0.5, len(frame)))
    with pytest.raises(CapabilityError, match="a continuous treatment"):
        _fit(continuous)
    three = frame.assign(A=np.where(frame["L"] == 1, 2, frame["A"]))
    with pytest.raises(CapabilityError, match="treatment with 3 levels is not built"):
        _fit(three, regimens={"always": 1, "never": 0})


def test_rule_outside_the_levels_refuses(frame: pd.DataFrame) -> None:
    """C10."""
    with pytest.raises(DataError, match="rule 'bad' returned 2 at"):
        _fit(frame, regimens={"bad": _known(lambda f: np.full(len(f), 2)), "never": 0})
    with pytest.raises(DataError, match="returned None"):
        _fit(frame, regimens={"bad": _known(lambda f: [None] * len(f)), "never": 0})


def test_mistakes_raise_the_library_errors(frame: pd.DataFrame, result: Any) -> None:
    """X171-F1: a static level outside the levels and a short rule are data errors; settings and
    contrast names are configuration errors, so code catching ``CleverlyError`` sees them all."""
    with pytest.raises(DataError, match="sets the treatment to 2"):
        _fit(frame, regimens={"always": 2, "never": 0})
    with pytest.raises(DataError, match="returned 1 values"):
        _fit(frame, regimens={"short": _known(lambda f: [1]), "never": 0})
    for settings in (
        {"regimens": ("always", "never")},
        {"regimens": REGIMES, "norm": "max"},
        {"regimens": REGIMES, "reference": "sometimes"},
    ):
        with pytest.raises(MethodConfigurationError):
            ContinuousLongitudinalTMLE([10.0], **settings)
    for horizons in ([], [-1.0], [20.0, 10.0]):
        with pytest.raises(MethodConfigurationError, match="horizons"):
            ContinuousLongitudinalTMLE(horizons, regimens=REGIMES)
    name = "cif_regimen[always, 1 @ t=10]"
    with pytest.raises(MethodConfigurationError, match="not a reported estimate"):
        result.contrast(lambda x: x[0], ["nope"])
    with pytest.raises(MethodConfigurationError, match="not one string"):
        result.contrast(lambda x: x[0], name)


def test_follow_up_and_first_events_refuse(frame: pd.DataFrame) -> None:
    """C11 past the follow-up, C12 with no event of a cause by the first target time."""
    with pytest.raises(DataError, match="followed only to"):
        _fit(frame, horizons=(10.0, 40.0))
    with pytest.raises(DataError, match="have no event of cause"):
        _fit(frame, horizons=(1e-4, 10.0))


def test_user_learners_in_sample_refuse() -> None:
    """C13: a user learner for any nuisance with cross_fit=False."""
    from sklearn.linear_model import LogisticRegression

    with pytest.raises(MethodConfigurationError, match="Lemma S8"):
        ContinuousLongitudinalTMLE(
            [10.0], regimens=REGIMES, cross_fit=False, treatment_learner=LogisticRegression()
        )
    ContinuousLongitudinalTMLE([10.0], regimens=REGIMES, cross_fit=True, treatment_learner=None)


def test_visit_cap_below_one_refuses() -> None:
    """C15: a training fold with fewer than five followers who visit."""
    sparse = simulate_ct(80, 7, visit_rate=0.004)
    with pytest.raises(DataError, match=r"training fold \d+ holds \d+ units"):
        _fit(sparse, cross_fit=True, n_folds=10, horizons=(20.0, 30.0))


def test_few_followers_and_past_cap_warn() -> None:
    """W1 below 30 followers at the last target; W2 above 0.05 past the cap."""
    frame = simulate_ct(150, 11, visit_rate=0.4)
    with pytest.warns(UserWarning) as caught:
        ContinuousLongitudinalTMLE(
            [10.0, 20.0], regimens=REGIMES, cross_fit=False, random_state=0, **COX
        ).fit(frame, **CT_COLUMNS)
    texts = [str(w.message) for w in caught]
    assert any("fewer than 30" in t and "experimental" in t for t in texts)
    assert any("visit more than K*" in t for t in texts)


def test_visit_at_a_death_is_dropped_with_a_warning() -> None:
    """The order rule of 3.5.1: a visit recorded at the death time follows the death."""
    frame = pd.DataFrame(
        {
            "id": [0, 0, 1],
            "start": [0.0, 2.0, 0.0],
            "stop": [2.0, 2.0, 3.0],
            "event": [0, 1, 0],
            "W1": [0, 0, 1],
            "W2": [1, 1, 2],
            "L": [0, 1, 0],
            "A": [1, 1, 0],
        }
    )
    with pytest.warns(UserWarning, match="1 unit records a visit and a death"):
        data = ContinuousLongitudinalData.from_frame(
            frame,
            id="id",
            start="start",
            stop="stop",
            event="event",
            treatment="A",
            baseline=["W1", "W2"],
            time_varying=["L"],
        )
    assert data.dropped_visits == 1


# ---------------------------------------------------------------------- T-e21, T-e23


class _Stop(Exception):
    """Raised after the first hazard fit, which holds every fold label the test reads."""


def _first_hazard_fit(frame: pd.DataFrame, monkeypatch: Any) -> tuple[Any, Any, Any]:
    """The segments, the outer folds by unit and the first hazard fit's inner labels by row."""
    seen: list[Any] = []
    outer: list[Any] = []
    calls: list[Any] = []
    original_segments, original_folds = nuisance.segments, nuisance.unit_folds

    def segments(*args: Any) -> Any:
        seen.append(original_segments(*args))
        return seen[-1]

    def unit_folds(event: Any, n_folds: int, rng: Any) -> Any:
        outer.append(original_folds(event, n_folds, rng))
        return outer[-1]

    def fit_hazard(
        library: Any, X: Any, time: Any, event: Any, entry: Any, folds: Any, w: Any, rows=None
    ):
        calls.append(folds.copy())
        raise _Stop

    with monkeypatch.context() as patch:
        patch.setattr(nuisance, "segments", segments)
        patch.setattr(nuisance, "unit_folds", unit_folds)
        patch.setattr(nuisance, "fit_hazard", fit_hazard)
        with pytest.raises(_Stop):
            _fit(frame, cross_fit=True, n_folds=3)
    return seen[0], outer[0], calls[0]


def _one_label_per_unit(seg: Any, folds: Any, inner: Any) -> bool:
    """Whether the first outer fold's training rows carry one inner label per unit."""
    train = folds[seg.unit] != np.unique(folds)[0]
    units = seg.unit[train]
    if inner.size != units.size:
        return False
    return all(np.unique(inner[units == unit]).size == 1 for unit in np.unique(units))


def test_folds_are_drawn_by_unit(frame: pd.DataFrame, monkeypatch: Any) -> None:
    """T-e21: every unit's rows share one outer fold and one inner label.

    The fit stops after its first hazard fit, which holds the labels. Mutation: the labels
    copied to the rows by row rather than by unit; the assertion fails.
    """
    seg, folds, inner = _first_hazard_fit(frame, monkeypatch)
    assert folds.shape == (frame["id"].nunique(),)
    assert _one_label_per_unit(seg, folds, inner)

    def by_row(labels: Any, unit: Any) -> Any:
        return np.random.default_rng(0).permutation(labels[unit])

    monkeypatch.setattr(longitudinal, "by_unit", by_row)
    assert not _one_label_per_unit(*_first_hazard_fit(frame, monkeypatch))


def _cap_by_hand(frame: pd.DataFrame, folds: Any, level: int, last: float) -> int:
    """K* counted from the frame: the largest K whose every training fold holds 5 followers.

    A follower through visit K - 1 took ``level`` at baseline and at visits 1 to K - 1, and
    counts when its visit K falls before the last target time.
    """
    ids = {unit: i for i, unit in enumerate(np.sort(frame["id"].unique()))}
    histories = [
        (ids[unit], rows["start"].to_numpy(), rows["A"].to_numpy())
        for unit, rows in frame.sort_values(["id", "start"]).groupby("id")
    ]
    K = 0
    while True:
        K += 1
        units = np.array(
            [
                i
                for i, start, a in histories
                if start.size > K and start[K] < last and np.all(a[:K] == level)
            ],
            dtype=int,
        )
        if units.size == 0:
            return K - 1
        if min(np.count_nonzero(folds[units] != fold) for fold in np.unique(folds)) < 5:
            return K - 1


def test_visit_cap_under_cross_fitting(monkeypatch: Any) -> None:
    """T-e23: one unit holds the most visits; the cross-fitted fit runs at K* counted by hand.

    A 200-unit draw (the plan's 400 halved for the fast tier; one unit still holds the most
    visits). The share's hand computation is on PL2, in the exact file. Mutation: the cap at
    the full-sample maximum. A training fold then holds no follower that far, and the
    continuation learner predicts the one label its rows carry, so the fit runs, and the cap
    it records is not the hand count.
    """
    frame = simulate_ct(200, 4)
    counts = frame.groupby("id").size() - 1
    assert (counts == counts.max()).sum() == 1
    outer: list[Any] = []
    original = nuisance.unit_folds

    def unit_folds(event: Any, n_folds: int, rng: Any) -> Any:
        outer.append(original(event, n_folds, rng))
        return outer[-1]

    horizons = [10.0, 20.0, 30.0]
    estimator = ContinuousLongitudinalTMLE(
        horizons, regimens=REGIMES, reference="never", n_folds=10, random_state=0, **COX
    )
    with monkeypatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(nuisance, "unit_folds", unit_folds)
        fit = estimator.fit(frame, **CT_COLUMNS)
    assert all(np.isfinite(e.psi) and np.isfinite(e.std_error) for e in fit.values())
    hand = tuple(
        _cap_by_hand(frame, outer[0], REGIMES[r], horizons[-1]) for r in fit.record.regimes
    )
    assert fit.record.caps == hand
    assert max(hand) < counts.max()

    monkeypatch.setattr(nuisance, "visit_cap", lambda *args, **kwargs: (int(counts.max()), -1, 0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mutated = estimator.fit(frame, **CT_COLUMNS)
    assert mutated.record.caps == (int(counts.max()),) * len(REGIMES)
    assert mutated.record.caps != hand


# ---------------------------------------------------------------------- T-e22


def _scheduled(off_schedule: bool, seed: int = 5) -> pd.DataFrame:
    """Every unit with W2 above -1 visits at day 5 unless it left before.

    A Cox visit model on W2 then puts a jump of one or more at day 5 on the units with the
    largest W2. With ``off_schedule`` the unit with the largest W2 skips the visit, so a row
    whose fitted jump reaches one does not visit there.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=200)
    top = int(np.argmax(x))
    rows = []
    for unit in range(200):
        w1 = int(rng.random() < 0.5)
        a = int(rng.random() < 0.5)
        l0 = int(rng.random() < 0.5)
        death = rng.exponential(1 / 0.04)
        cause = 1 + int(rng.random() < 0.4)
        end = min(death, 12.0)
        event = cause if death < 12.0 else 0
        base = {"id": unit, "W1": w1, "W2": x[unit], "A": a}
        visits = x[unit] > -1 and not (off_schedule and unit == top)
        if end > 5.0 and visits:
            rows.append({**base, "start": 0.0, "stop": 5.0, "event": 0, "L": l0})
            rows.append({**base, "start": 5.0, "stop": end, "event": event, "L": 1 - l0})
        else:
            rows.append({**base, "start": 0.0, "stop": end, "event": event, "L": l0})
    return pd.DataFrame.from_records(rows)


def test_visit_jump_bound(monkeypatch: Any) -> None:
    """T-e22: a visit jump of one stays where every row at risk visits, and is bounded elsewhere."""
    largest: list[float] = []
    original = longitudinal.visit_exit

    def spy(deaths: Any, visit: Any) -> Any:
        largest.append(float(visit.max()))
        return original(deaths, visit)

    monkeypatch.setattr(longitudinal, "visit_exit", spy)
    scheduled = _fit(_scheduled(False), horizons=(4.0, 10.0))
    # Witness: the fitted jump reaches one at day 5, where every row at risk visits.
    assert max(largest) == 1.0
    assert scheduled.record.visit_bound_share == 0.0
    assert all(np.isfinite(e.std_error) for e in scheduled.values())
    with pytest.warns(PositivityWarning, match="a visit jump of one or more"):
        ContinuousLongitudinalTMLE(
            [4.0, 10.0], regimens=REGIMES, cross_fit=False, random_state=0, **COX
        ).fit(_scheduled(True), **CT_COLUMNS)
    skipped = _fit(_scheduled(True), horizons=(4.0, 10.0))
    assert skipped.record.visit_bound_share > 0.0
    assert all("bounded below one" in e.support.reason for e in skipped.values())
    assert all(np.isfinite(e.std_error) for e in skipped.values())


def test_visit_jump_bound_under_cross_fitting(monkeypatch: Any) -> None:
    """T-e22 under cross-fitting: the scheduled-visit judgment reads the full-sample rows.

    The unit with the largest W2 skips the day-5 visit. It is held out of one fold, whose
    training rows all visit at day 5, so its stitched jump reaches one there although it does
    not visit; the full-sample judgment then bounds the jump. That witness carries the check.
    The plan's mutation (a jump of one kept everywhere) does not make the score non-finite:
    the S_k = 0 guard keeps every term finite, and the bound share it would zero is computed
    from the mutated rule itself, so the test does not run it.
    """
    calls: list[tuple[Any, Any, Any, Any]] = []
    original = longitudinal.scheduled_parts

    def spy(factual: Any, at_risk: Any, exits: Any) -> Any:
        out = original(factual, at_risk, exits)
        calls.append((factual, at_risk, exits, out))
        return out

    monkeypatch.setattr(longitudinal, "scheduled_parts", spy)
    estimator = ContinuousLongitudinalTMLE(
        [4.0, 10.0], regimens=REGIMES, n_folds=5, random_state=0, **COX
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        warnings.simplefilter("error", PositivityWarning)
        with pytest.raises(PositivityWarning, match="a visit jump of one or more"):
            estimator.fit(_scheduled(True), **CT_COLUMNS)
    # Witness: a held-out row's stitched jump reaches one where it does not visit.
    # (X139 B2: the node's rows come a block at a time; a missed time unschedules the node's.)
    skipped = [bool(((f >= 1.0) & r & ~e).any() and out[1].any()) for f, r, e, out in calls]
    assert any(skipped)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(_scheduled(True), **CT_COLUMNS)
    assert fit.record.cross_fitted
    assert fit.record.visit_bound_share > 0.0
    assert all("bounded below one" in e.support.reason for e in fit.values())
    assert all(np.isfinite(e.std_error) for e in fit.values())


def test_scheduled_visits_are_judged_over_the_whole_node(monkeypatch: Any) -> None:
    """X139 B2: the scheduled-visit judgment ORs every block's rows before it combines them.

    With small blocks (``NODE_CELLS`` lowered) some block's own rows would schedule a time that
    another block's held-out row unschedules; the witness finds one, so judging each block
    alone (the mutation) would keep a jump of one the node bounds. The small-block fit equals
    the one-block fit to rounding, with the same bound share.
    """
    from cleverly.survival import _longitudinal_targeting as T

    estimator = ContinuousLongitudinalTMLE(
        [4.0, 10.0], regimens=REGIMES, n_folds=5, random_state=0, **COX
    )

    def fitted() -> Any:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return estimator.fit(_scheduled(True), **CT_COLUMNS)

    whole = fitted()
    nodes: list[list[Any]] = []
    sweep, original = longitudinal._NodeSource.sweep, longitudinal.scheduled_parts

    def swept(self: Any, n_jobs: int) -> Any:
        nodes.append([])
        return sweep(self, n_jobs)

    def spy(factual: Any, at_risk: Any, exits: Any) -> Any:
        out = original(factual, at_risk, exits)
        nodes[-1].append(out)
        return out

    monkeypatch.setattr(T, "NODE_CELLS", 2**12)
    monkeypatch.setattr(longitudinal._NodeSource, "sweep", swept)
    monkeypatch.setattr(longitudinal, "scheduled_parts", spy)
    blocked = fitted()
    witness = False
    for parts in nodes:
        if len(parts) < 2:
            continue
        missed = np.logical_or.reduce([miss for _, miss in parts])
        alone = np.logical_or.reduce([reach & ~miss for reach, miss in parts])
        witness |= bool((alone & missed).any())
    assert witness
    assert blocked.record.visit_bound_share == whole.record.visit_bound_share
    pd.testing.assert_frame_equal(blocked.to_frame(), whole.to_frame(), rtol=1e-9, atol=1e-12)


def test_in_sample_fits_take_the_default_libraries(monkeypatch: Any) -> None:
    """C13 lets the shipped hazard learners through in sample."""
    estimator = ContinuousLongitudinalTMLE([10.0], regimens=REGIMES, cross_fit=False, **COX)
    assert estimator._default_nuisances_only()
    assert longitudinal.IN_SAMPLE_LEARNER_TEXT.startswith("an in-sample fit")


class _Captured(Exception):
    pass


def test_default_treatment_model_reads_the_baseline_interaction(
    frame: pd.DataFrame, monkeypatch: Any
) -> None:
    """The default treatment selection fits on ``[X, b W, b L, b s_k]``; a supplied learner on ``X``."""
    seen: list[Any] = []

    def spy(learner: Any, design: Any, *args: Any) -> Any:
        # The design is built per row set (X171-F8): read the training rows' design.
        seen.append((learner, design(np.flatnonzero(args[1]))))
        raise _Captured

    monkeypatch.setattr(nuisance, "_fit_propensity", spy)
    with pytest.raises(_Captured):
        _fit(frame)
    learner, design = seen[0]
    assert learner is None
    p = (design.shape[1] + 3) // 2
    X, bX = design[:, :p], design[:, p:]
    # The first-visit indicator is the design's last column: the visit count (third from the
    # end) is zero exactly there.  It is interacted with W, L and s_k, the columns that vary at
    # baseline; the previous treatment there is the constant filler.
    b = X[:, -1]
    assert set(np.unique(b)) == {0.0, 1.0}
    np.testing.assert_array_equal(b, (X[:, -3] == 0).astype(float))
    np.testing.assert_array_equal(X[b == 1, -4], nuisance.NO_PREVIOUS)
    np.testing.assert_array_equal(bX, b[:, None] * np.column_stack([X[:, :-4], X[:, -2]]))

    from sklearn.linear_model import LogisticRegression

    supplied = LogisticRegression()
    seen.clear()
    monkeypatch.setattr(longitudinal, "_user_learners_in_sample", lambda estimator: None)
    with pytest.raises(_Captured):
        _fit(frame, treatment_learner=supplied)
    assert seen[0][0] is supplied
    np.testing.assert_array_equal(seen[0][1], X)


def _old_window(monkeypatch: Any) -> None:
    """The window before X171-F7: ``A(s_{-1})`` filled with code 0, no first-visit indicator."""

    def treatment_design(data: Any, coded: Any, visits: Any) -> Any:
        index = data.visit_index[visits]
        previous = np.where(index > 0, coded[np.maximum(visits - 1, 0)], 0)
        return np.column_stack(
            [
                data.baseline[data.unit[visits]],
                data.covariates[visits],
                previous.astype(float),
                index.astype(float),
                data.visit_time[visits],
            ]
        )

    def by_baseline(X: Any, baseline: Any) -> Any:
        b = np.asarray(baseline, dtype=float)[:, None]
        return np.hstack([X, b, b * X])

    monkeypatch.setattr(nuisance, "treatment_design", treatment_design)
    monkeypatch.setattr(nuisance, "by_baseline", by_baseline)


def test_relabelling_the_arms_leaves_every_estimate_in_place(
    frame: pd.DataFrame, monkeypatch: Any
) -> None:
    """X171-F7 witness: recoding the treatment (``A -> 1 - A``, the regimens' levels swapped)
    gives the same initial and targeted estimates, to rounding, under the default libraries.

    The window fills the baseline's ``A(s_{-1})`` with the midpoint of the codes and carries a
    first-visit indicator, so recoding maps each column to an affine function of the same
    columns, and a standardized column to its negative: the lasso members' penalty does not
    move either.  Mutation control: the 0 filler without the indicator pools "no previous visit"
    with "previously at level 0" and moves both the initial and the targeted estimates.
    """
    flipped = frame.copy()
    flipped["A"] = 1 - flipped["A"]

    def gaps() -> tuple[float, float]:
        settings = {"hazard_library": None, "visit_library": None, "censoring_library": None}
        a = _fit(frame, **settings)
        b = _fit(flipped, regimens={"always": 0, "never": 1}, **settings)
        initial = max(
            abs(a.initial_estimates[k] - b.initial_estimates[k]) for k in a.initial_estimates
        )
        targeted = max(abs(a[k].psi - b[k].psi) for k in a)
        return initial, targeted

    initial, targeted = gaps()
    assert initial < 1e-10 and targeted < 1e-10
    _old_window(monkeypatch)
    initial, targeted = gaps()
    assert initial > 1e-4 and targeted > 1e-4


def test_continuation_inner_fold_without_events_predicts_the_constant() -> None:
    """An inner training fold of the default continuation can hold no event.

    The whole training set has events (so the outer guard of ``ContinuationModel.fit`` passes),
    but every event sits in inner fold 0, so the fit on folds 1 and 2 sees one label.  Before
    the guard, that raised scikit-learn's single-class error and lost the fit; the declared
    run of part (e) lost one fit of 3,200 to it.  The single-label member predicts its label,
    and the cross-validated choice and the final fit proceed.
    """
    rng = np.random.default_rng(3)
    X = rng.normal(size=(90, 2))
    folds = np.repeat([0, 1, 2], 30)
    y = np.where(folds == 0, rng.uniform(0.05, 0.4, size=90), 0.0)
    w = np.ones(90)

    for value in (0.0, 1.0):
        member = nuisance._SoftLogistic(np.inf, 0).fit(X[:20], np.full(20, value), w[:20])
        np.testing.assert_array_equal(member.predict(X), np.full(90, value))

    fitted = nuisance._DefaultContinuation(folds, 0).fit(X, y, w)
    held = folds == 0
    # Both members train on the same event-free folds for held fold 0, so both predict zero
    # there and carry the same clipped loss on it.
    zero = nuisance._SoftLogistic(np.inf, 0).fit(X[~held], y[~held], w[~held])
    np.testing.assert_array_equal(zero.predict(X[held]), np.zeros(int(held.sum())))
    assert np.all(np.isfinite(fitted.losses_))
    prediction = fitted.predict(X)
    assert np.all((prediction > 0) & (prediction < 1))


def test_the_fit_preview_bounds_the_fits_it_counts(frame: pd.DataFrame, monkeypatch: Any) -> None:
    """``_planned_fits`` takes ``fit``'s arguments, refuses what its checks refuse, and bounds
    every model class's fits from above; the refit refuses, and its preview refuses alike."""
    from sklearn.linear_model import LogisticRegression

    from cleverly._planned_fits import refit_plan

    settings: dict[str, Any] = {
        "regimens": REGIMES,
        "reference": "never",
        "cross_fit": False,
        "random_state": 0,
        **COX,
    }
    estimator = ContinuousLongitudinalTMLE([10.0, 20.0], **settings)
    plan = estimator._planned_fits(frame, **CT_COLUMNS)
    assert all(row.bound == "upper" for row in plan.rows)
    roles = {row.role for row in plan.rows}
    assert {"hazard_library", "visit_library", "censoring_library"} <= roles
    assert {"treatment_learner", "continuation_learner"} <= roles
    planned = {name: count for name, count, _ in plan.candidates}

    calls: dict[str, int] = {"CoxHazard": 0, "LogisticRegression": 0}
    for cls in (CoxHazard, LogisticRegression):
        original = cls.fit

        def counted_kw(
            self: Any, *args: Any, _o: Any = original, _n: str = cls.__name__, **kwargs: Any
        ) -> Any:
            calls[_n] += 1
            return _o(self, *args, **kwargs)

        monkeypatch.setattr(cls, "fit", counted_kw)
    # The library fits read their rows in place through ``_fit_rows`` (X171-F8): one fit each.
    original_rows = CoxHazard._fit_rows

    def counted_rows(self: Any, *args: Any, **kwargs: Any) -> Any:
        calls["CoxHazard"] += 1
        return original_rows(self, *args, **kwargs)

    monkeypatch.setattr(CoxHazard, "_fit_rows", counted_rows)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = estimator.fit(frame, **CT_COLUMNS)
    assert 0 < calls["CoxHazard"] <= planned["CoxHazard"]
    assert 0 < calls["LogisticRegression"] <= planned["LogisticRegression"]

    with pytest.raises(CapabilityError) as refit_error:
        estimator.refit(result.data)
    with pytest.raises(CapabilityError) as plan_error:
        refit_plan(result)
    assert str(plan_error.value) == str(refit_error.value)
    assert refit_error.value.refusal.roadmap == "X105"

    # A last target time past every regime's follow-up: refusal C12, before any learner.
    beyond = ContinuousLongitudinalTMLE([10.0, 500.0], **settings)
    with pytest.raises(DataError) as fit_error:
        beyond.fit(frame, **CT_COLUMNS)
    with pytest.raises(DataError) as preview_error:
        beyond._planned_fits(frame, **CT_COLUMNS)
    assert str(preview_error.value) == str(fit_error.value)


def test_a_baseline_covariate_changing_within_a_unit_is_named() -> None:
    """X139 A6: the vectorised check names the first changing column, then its first unit."""
    frame = simulate_ct(40, 1)
    ContinuousLongitudinalData.from_frame(frame, **CT_COLUMNS)  # constant baselines pass
    units = frame.groupby("id").size()
    several = units[units > 1].index
    later, earlier = int(several[3]), int(several[1])
    changed = frame.copy()
    # W2 changes in an earlier unit than W1, but W1 is the first column, so it is named.
    changed.loc[changed.index[changed["id"] == later][-1], "W1"] += 1
    changed.loc[changed.index[changed["id"] == earlier][-1], "W2"] += 1
    with pytest.raises(DataError, match=rf"'W1' changes within unit {later}\b"):
        ContinuousLongitudinalData.from_frame(changed, **CT_COLUMNS)
    changed.loc[changed["id"] == later, "W1"] = frame.loc[frame["id"] == later, "W1"]
    with pytest.raises(DataError, match=rf"'W2' changes within unit {earlier}\b"):
        ContinuousLongitudinalData.from_frame(changed, **CT_COLUMNS)


def _traced_guard_fit(
    covariates: int, resident: int | None, monkeypatch: pytest.MonkeyPatch
) -> tuple[int, Any]:
    """Fit at ``n = 300`` with ``covariates`` columns and ``resident`` kept blocks.

    Returns the traced peak and the guard's :class:`LongitudinalMemory`.
    """
    import tracemalloc

    from cleverly.survival import longitudinal as L

    frame = simulate_ct(300, 1)
    rng = np.random.default_rng(0)
    extra = [f"V{k}" for k in range(covariates - 2)]
    ids = frame["id"].to_numpy()
    values = rng.normal(size=(ids.max() + 1, len(extra)))
    for k, name in enumerate(extra):
        frame[name] = values[ids, k]
    columns = {**CT_COLUMNS, "baseline": ["W1", "W2", *extra]}
    seen: dict[str, Any] = {}
    shape = L.longitudinal_memory
    run = L._Fit.run

    def recorded(**kwargs: Any) -> Any:
        seen["memory"] = shape(**kwargs)
        return seen["memory"]

    def forced(self: Any) -> Any:
        self.forced = (resident,)
        return run(self)

    with monkeypatch.context() as patch:
        patch.setattr(L, "longitudinal_memory", recorded)
        patch.setattr(L._Fit, "run", forced)
        settings: dict[str, Any] = {
            "regimens": REGIMES,
            "reference": "never",
            "cross_fit": False,
            "random_state": 0,
            **COX,
        }
        tracemalloc.start()
        try:
            start = tracemalloc.get_traced_memory()[0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ContinuousLongitudinalTMLE([10.0, 20.0], **settings).fit(frame, **columns)
            peak = tracemalloc.get_traced_memory()[1] - start
        finally:
            tracemalloc.stop()
    return peak, seen["memory"]


@pytest.mark.parametrize(("terms", "upper"), [("interaction", 1.5), ("treatment", 1.8)])
def test_the_nuisance_term_bounds_the_nuisance_phase(
    terms: str, upper: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X171-F8: the nuisance phase's traced peak is within a small factor of the guard's term.

    The fit stops at the targeting, after every hazard and treatment selection, at n 1,000 with
    50 baseline columns.  With the interaction Cox design (the default library's widest) the
    hazard selection sets the peak, and the term is within 1.5x of it.  With the narrow
    treatment design the treatment selection sets the peak; its term prices up to a quarter more
    block rows than the design while it builds, so the upper factor is wider (1.6 measured).  A short warm-up fit first
    loads the lazy imports and caches, which would otherwise add a run-order-dependent share to
    the peak.  Mutation control: pricing the cells at four bytes falls below the peak, so the
    bound is not vacuous.
    """
    import tracemalloc

    from cleverly.survival import _memory
    from cleverly.survival import longitudinal as L

    frame = simulate_ct(1000, 1)
    rng = np.random.default_rng(0)
    extra = [f"V{k}" for k in range(48)]
    ids = frame["id"].to_numpy()
    values = rng.normal(size=(ids.max() + 1, len(extra)))
    for k, name in enumerate(extra):
        frame[name] = values[ids, k]
    columns = {**CT_COLUMNS, "baseline": ["W1", "W2", *extra]}
    library = [CoxHazard(terms)]
    seen: dict[str, Any] = {}
    shape = L.longitudinal_memory

    class Stop(Exception):
        pass

    def recorded(**kwargs: Any) -> Any:
        seen.update(kwargs)
        return shape(**kwargs)

    def stop(*args: Any, **kwargs: Any) -> float:
        raise Stop

    monkeypatch.setattr(L, "longitudinal_memory", recorded)
    monkeypatch.setattr(L, "default_cutoff", stop)
    est = ContinuousLongitudinalTMLE(
        [10.0, 20.0],
        regimens=REGIMES,
        reference="never",
        random_state=0,
        hazard_library=library,
        visit_library=library,
        censoring_library=library,
    )
    with warnings.catch_warnings(), pytest.raises(Stop):  # warm lazy imports and caches
        warnings.simplefilter("ignore")
        est.fit(frame[frame["id"] < 200], **columns)
    tracemalloc.start()
    try:
        start = tracemalloc.get_traced_memory()[0]
        with warnings.catch_warnings(), pytest.raises(Stop):
            warnings.simplefilter("ignore")
            est.fit(frame, **columns)
        peak = tracemalloc.get_traced_memory()[1] - start
    finally:
        tracemalloc.stop()

    def predicted() -> int:
        counts = ("segment_rows", "visits", "covariates", "design_width")
        unit_rows = _memory.F8 * 4 * seen["units"] * seen["targets"]
        return _memory.longitudinal_nuisance_bytes(**{k: seen[k] for k in counts}) + unit_rows

    assert peak <= predicted() <= upper * peak, (peak, predicted())
    monkeypatch.setattr(_memory, "F8", 4)
    assert predicted() < peak


@pytest.mark.parametrize("covariates", [2, 50])
def test_the_memory_guard_bounds_the_measured_peak(
    covariates: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 A7, B6: the prediction bounds the traced peak within 1.5x, whole and streamed.

    Every node walked whole is priced at four node states; streamed (no block kept, small
    blocks so each node has several) at one state per block in flight.  Mutation control
    (review N1): pricing the whole walk at one state per block, as the streamed walk is
    priced, falls below the whole walk's peak.
    """
    from cleverly.survival import _longitudinal_targeting as T

    if covariates == 2:  # one block of about the node's size
        peak, memory = _traced_guard_fit(covariates, None, monkeypatch)
        assert peak <= memory.whole <= 1.5 * peak, (peak, memory)
    # Small blocks, so each node has many: whole, then streamed.
    monkeypatch.setattr(T, "NODE_CELLS", 2**14)
    peak, memory = _traced_guard_fit(covariates, None, monkeypatch)
    assert memory.blocks > 4
    assert peak <= memory.whole <= 1.5 * peak, (peak, memory)
    assert memory.streamed + memory.kept_block < peak  # the N1 mutation fails the bound
    peak, memory = _traced_guard_fit(covariates, 0, monkeypatch)
    assert peak <= memory.streamed <= 1.5 * peak, (peak, memory)


def test_each_kept_block_costs_what_the_guard_prices(monkeypatch: pytest.MonkeyPatch) -> None:
    """X139 B6: keeping blocks between passes adds about ``kept_block`` each to the walk.

    The traced peak of the node walks with 100 of the largest node's blocks kept, less the
    peak with none, against 100 times the priced block (the walks' peaks: at ``n = 300`` the
    censoring products outweigh a streamed walk).  Mutation control: a kept block that also
    held its rebuilt copy would add about twice as much and fail the upper bound.
    """
    import tracemalloc

    from cleverly.survival import _longitudinal_stream as stream
    from cleverly.survival import _longitudinal_targeting as T

    monkeypatch.setattr(T, "NODE_CELLS", 2**14)
    walk_blocks = stream.walk_blocks
    peaks: list[int] = []

    def traced(*args: Any, **kwargs: Any) -> Any:
        tracemalloc.reset_peak()
        before = tracemalloc.get_traced_memory()[0]
        out = walk_blocks(*args, **kwargs)
        peaks.append(tracemalloc.get_traced_memory()[1] - before)
        return out

    monkeypatch.setattr(stream, "walk_blocks", traced)
    walks = {}
    for resident in (0, 100):
        peaks.clear()
        _, memory = _traced_guard_fit(2, resident, monkeypatch)
        walks[resident] = max(peaks)
    assert memory.blocks > 100
    priced = 100 * memory.kept_block
    added = walks[100] - walks[0]
    assert 0.75 * priced <= added <= 1.5 * priced, (added, priced)


def test_a_walked_node_frees_its_grid_sized_state(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 B7: no node's ``(E, c, M)`` state outlives its soft outcome.

    Every pass kept each walked node's final state until the pass ended, and ``run`` kept the
    initial pass alive through the targeted pass. Mutation control: keep ``record`` in ``walks``
    unchanged and the earlier nodes' states are still alive at the next node's walk.
    """
    import gc
    import weakref

    from cleverly.survival import _longitudinal_targeting as T
    from cleverly.survival._memory import LongitudinalMemory

    # Every node walked whole (the spy reads ``walk_node``), whatever memory is free.
    monkeypatch.setattr(LongitudinalMemory, "resident", lambda self, budget: (None, self.whole))
    walk_node = T.walk_node
    states: list[weakref.ref[Any]] = []

    def watched(problem: Any, initial: Any, **kwargs: Any) -> Any:
        gc.collect()
        alive = [ref for ref in states if ref() is not None]
        assert not alive, f"{len(alive)} earlier node states still alive"
        record = walk_node(problem, initial, **kwargs)
        states.append(weakref.ref(record.state.exits))
        return record

    monkeypatch.setattr(T, "walk_node", watched)
    _fit(frame, max_iter=2)
    assert len(states) >= 4  # two regimes, an initial and a targeted pass each


def test_the_walk_frees_the_initial_fit_after_its_first_step(
    frame: pd.DataFrame, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 L4: the whole walk hands its initial fit over, and the walk lets it go.

    A wrapper of ``walk_node`` that holds its arguments (the L4 timing harness did) kept the
    initial fit alive as a fifth node state, 1.2x the guard's whole-walk price at n 2,000; the
    walk itself already freed it. This checks the handover contract wrappers rely on: the fit
    arrives in a list and is gone once a step is accepted. Mutation control: read the list
    without emptying it (``initial[0]`` in ``walk_node``) and the fit outlives the first step.
    """
    import gc
    import weakref

    from cleverly.survival import _longitudinal_targeting as T
    from cleverly.survival._memory import LongitudinalMemory

    monkeypatch.setattr(LongitudinalMemory, "resident", lambda self, budget: (None, self.whole))
    walk_node, direction = T.walk_node, T._direction
    seen: dict[str, Any] = {"directions": 0, "checked": 0}

    def watched(problem: Any, initial: Any, **kwargs: Any) -> Any:
        assert isinstance(initial, list), "the initial fit must be handed over"
        seen["initial"], seen["directions"] = weakref.ref(initial[0].exits), 0
        return walk_node(problem, initial, **kwargs)

    def directed(*args: Any, **kwargs: Any) -> Any:
        seen["directions"] += 1
        if seen["directions"] > 1:  # a step was accepted before this direction
            gc.collect()
            assert seen["initial"]() is None, "the initial fit outlived the first step"
            seen["checked"] += 1
        return direction(*args, **kwargs)

    monkeypatch.setattr(T, "walk_node", watched)
    monkeypatch.setattr(T, "_direction", directed)
    _fit(frame, max_iter=2)
    assert seen["checked"] >= 1


class _Exclusive:
    """Counts how many calls of user learners run at once (the learner lock keeps it at one)."""

    def __init__(self) -> None:
        import threading

        self.lock = threading.Lock()
        self.running = 0
        self.most = 0
        self.calls = 0

    def __enter__(self) -> None:
        with self.lock:
            self.running += 1
            self.calls += 1
            self.most = max(self.most, self.running)

    def __exit__(self, *exc: object) -> None:
        with self.lock:
            self.running -= 1


#: The concurrency counter of the user learners below; module level, as ``clone`` copies params.
_COUNTER = _Exclusive()


class _UserCox(BaseEstimator):
    """A user hazard learner (not a shipped class) that wraps a main-terms Cox model."""

    def fit(self, X: Any, time: Any, event: Any, entry: Any = None) -> Any:
        self.model_ = CoxHazard("main").fit(X, time, event, entry=entry)
        return self

    def cumulative_hazard(self, X: Any, times: Any) -> Any:
        with _COUNTER:
            return self.model_.cumulative_hazard(X, times)


class _UserContinuation(BaseEstimator):
    """A user continuation learner: a ridge regression of the soft fractions."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Any:
        from sklearn.linear_model import Ridge

        self.model_ = Ridge(alpha=1.0).fit(X, y, sample_weight=sample_weight)
        return self

    def predict(self, X: Any) -> Any:
        with _COUNTER:
            return self.model_.predict(X)


@pytest.mark.parametrize("cross_fit", [False, True])
def test_kept_blocks_and_threads_do_not_change_a_bit(
    cross_fit: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X139 B2: the whole result is the same for every count of kept blocks and ``n_jobs``.

    Small blocks (``NODE_CELLS`` lowered) give each node several, so the streamed walk rebuilds
    blocks, replays steps and takes ladders; one run takes ladders of one rung, so every
    rejection rejects the whole ladder and a second pass follows.  The cross-fitted case fits
    user learners for every hazard and the continuation (small continuation blocks, so the
    generic path makes several calls per block), and none of their calls overlaps on the block
    threads (review B1, finding 2).  Mutation controls (each fails here): replay skipping the
    last accepted step; ``ladder_decision`` replaced by taking the first rung; the sizing
    sweep's ``floor_cells`` counted on every build; the learner lock removed.
    """
    from cleverly.survival import _longitudinal_nuisance as N
    from cleverly.survival import _longitudinal_stream as stream
    from cleverly.survival import _longitudinal_targeting as T
    from cleverly.survival import longitudinal as L

    frame = simulate_ct(100 if cross_fit else 160, 5)
    monkeypatch.setattr(T, "NODE_CELLS", 2**14)
    seen: dict[str, Any] = {}
    run = L._Fit.run
    walk_blocks = stream.walk_blocks

    def counted(self: Any) -> Any:
        self.forced = (seen["resident"],)
        out = run(self)
        seen["replayed"], seen["passes"] = self.replayed, self.passes
        seen["floor"] = list(self.floor_cells)
        return out

    def walked(*args: Any, **kwargs: Any) -> Any:
        out = walk_blocks(*args, **kwargs)
        seen["halvings"] += out.walk.halvings
        return out

    monkeypatch.setattr(L._Fit, "run", counted)
    monkeypatch.setattr(stream, "walk_blocks", walked)
    counter = _COUNTER
    counter.calls = counter.most = 0
    settings: dict[str, Any] = {"cross_fit": cross_fit, "max_iter": 20}
    runs: list[tuple[int | None, int, int]] = [(None, 1, 4), (2, 1, 4), (0, 1, 4), (0, 4, 4)]
    runs += [(None, 4, 4), (0, 1, 1)]
    if cross_fit:
        monkeypatch.setattr(N, "CONTINUATION_CELLS", 2**15)
        user = _UserCox()
        settings.update(
            hazard_library=[user],
            visit_library=[user],
            censoring_library=[user],
            continuation_learner=_UserContinuation(),
        )
        runs = [(None, 1, 4), (0, 4, 4), (2, 4, 1)]
    results = {}
    for resident, jobs, ladder in runs:
        seen["resident"], seen["halvings"] = resident, 0
        monkeypatch.setattr(stream, "LADDER", ladder)
        fit = _fit(frame, n_jobs=jobs, **settings)
        results[(resident, jobs, ladder)] = (fit, seen["replayed"], seen["floor"], seen["halvings"])
    reference, _, floor, halvings = results[runs[0]]
    assert halvings > 0  # the fixture rejects steps, so the ladders' halving rule is exercised
    want = reference.to_frame()
    for key, (fit, replayed, counts, _) in results.items():
        got = fit.to_frame()
        pd.testing.assert_frame_equal(got, want, check_exact=True, obj=str(key))
        assert counts == floor, key
        if key[0] is not None:
            assert replayed > 0, key  # the replay ran: blocks were rebuilt after steps
    if cross_fit:
        assert counter.calls > 0
        assert counter.most == 1  # no two user-learner calls overlapped
    else:
        # One step per walk: the ladders are trimmed to the rungs the dense loop can reach,
        # and a walk whose step cap is spent ends without another ladder (review B2-1).
        short = {}
        for resident in (None, 0):
            seen["resident"], seen["halvings"] = resident, 0
            monkeypatch.setattr(stream, "LADDER", 4)
            short[resident] = _fit(frame, n_jobs=1, **{**settings, "max_iter": 1}).to_frame()
        pd.testing.assert_frame_equal(short[0], short[None], check_exact=True)


# ---------------------------------------------------------------------- the fitting window


def _window_law(n: int = 4000, seed: int = 1, end: float = 30.0) -> pd.DataFrame:
    """Censoring proportional in L (coefficient 0.6) on all follow-up, ended at ``end``."""
    rng = np.random.default_rng(seed)
    L = rng.normal(size=n)
    A = (rng.random(n) < 0.5).astype(float)
    death = rng.exponential(1 / (0.02 * np.exp(0.3 * A)), n)
    censor = rng.exponential(1 / (0.02 * np.exp(0.6 * L)), n)
    time = np.minimum.reduce([death, censor, np.full(n, end)])
    return pd.DataFrame(
        {
            "id": np.arange(n),
            "start": 0.0,
            "stop": time,
            "event": np.where(time == death, 1, 0),
            "A": A,
            "W": rng.normal(size=n),
            "L": L,
        }
    )


def _censoring_slope(time: np.ndarray, censored: np.ndarray, L: np.ndarray) -> float:
    """A main-terms Cox fit of the censoring hazard on L alone, read as its coefficient."""
    model = CoxHazard("main").fit(L[:, None], time, censored.astype(float))
    return float(np.diff(model.linear_predictor(np.array([[0.0], [1.0]])))[0])


@pytest.mark.parametrize("horizon", [15.0, 30.0])
def test_the_nuisances_are_fitted_on_the_window_up_to_the_last_target_time(
    horizon: float,
) -> None:
    """Fix-21: the end of follow-up at day 30 is no censoring the fit reads.

    At ``horizon`` 15 follow-up runs past the last target time; at 30 the end of follow-up
    puts a mass of censorings at it. Either way the censoring fit stops short of it and reads
    the proportional coefficient 0.6 (X131 Part C P0).
    """
    frame = _window_law()
    L = frame["L"].to_numpy()
    time = frame["stop"].to_numpy()
    censored = frame["event"].to_numpy() == 0
    # Witness: the law has the feature, a mass of censorings at day 30, and a fit that reads
    # it (through all follow-up, or cut at day 30 with the mass kept) bends to about 0.3.
    assert np.mean(censored & (time == 30.0)) > 0.2
    assert _censoring_slope(time, censored, L) < 0.42
    if horizon == 30.0:
        # The inclusive cut: the window to day 30 with the censorings at it kept.
        assert _censoring_slope(time, censored & (time <= horizon), L) < 0.42
    columns = {**CT_COLUMNS, "baseline": ["W"], "time_varying": ["L"]}
    unit = np.zeros((2, 7))
    unit[1, 2] = 1.0  # the window [A, W, L, A_prev, k, s_k, 1{k = 0}], L one apart
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = ContinuousLongitudinalTMLE(
            [horizon], regimens=REGIMES, reference="never", cross_fit=False, max_iter=0, **COX
        ).fit(frame, **columns)
    slope = float(np.diff(fit.record.censoring.model.linear_predictor(unit))[0])
    assert slope == pytest.approx(0.6, abs=0.12)


def test_a_refit_on_the_same_data_records_the_same_digests(
    frame: pd.DataFrame, result: Any
) -> None:
    """X171-F2: the result carries its provenance, and a refit reads the same data and folds."""
    first = result.provenance
    assert first is not None
    assert first.n == result.n
    assert first.random_state == 0
    assert {"numpy", "sklearn"} <= set(first.package_versions)
    again = _fit(frame).provenance
    assert again.data_fingerprint == first.data_fingerprint
    assert again.fold_fingerprint == first.fold_fingerprint
    assert again.design_fingerprint == first.design_fingerprint
    other = _fit(frame.assign(W1=frame["W1"] + 1.0)).provenance
    assert other.data_fingerprint != first.data_fingerprint
    folded = _fit(frame, cross_fit=True, n_folds=2).provenance
    assert folded.fold_fingerprint != first.fold_fingerprint


def test_the_segment_design_read_by_rows_is_the_built_design(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hazard fits read the segment design's rows as they need them (X171-F8): every read,
    whole rows or the treatment column, is the built design's, across the design's blocks."""
    frame = simulate_ct(400, 11)
    data = ContinuousLongitudinalData.from_frame(
        frame,
        id="id",
        start="start",
        stop="stop",
        event="event",
        treatment="A",
        baseline=["W1", "W2"],
        time_varying=["L"],
    )
    monkeypatch.setattr(nuisance, "_DESIGN_BLOCK", 16)
    coded = np.asarray(data.treatment, dtype=int)
    visits = np.flatnonzero(np.arange(data.visit_time.size) % 5 != 2)
    built = nuisance.design(data, coded, visits)
    source = nuisance.DesignRows(data, coded, visits)
    assert source.shape == built.shape
    rng = np.random.default_rng(0)
    for rows in (np.arange(visits.size), rng.permutation(visits.size)[:37], np.array([], int)):
        np.testing.assert_array_equal(source[rows], built[rows])
        np.testing.assert_array_equal(source[rows, :1], built[rows, :1])
