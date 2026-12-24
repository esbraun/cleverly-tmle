"""X315. Compact deterministic fits with fixed cells and deliberate broken paths."""

from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from cleverly import CaseControl, ReplicateDesign
from cleverly._inference_status import SPARSE_ARM_STATUS
from cleverly.data import CausalData
from cleverly.estimators import CTMLE, DRTMLE, TMLE, two_phase
from cleverly.estimators import _propensity_calibration as cal
from cleverly.inference.multiplier import _band_endpoints
from cleverly.sensitivity import omitted_variable as ovb
from tests.diagnostics.x315_block_noise.mechanism import tmle
from tests.diagnostics.x315_block_noise.mechanism_support import audit

ROLES = {"outcome": "Y", "treatment": "A", "covariates": ["x"]}
MEANS = ("ey1", "ey0", "ate")
ALL = (*MEANS, "att", "atc", "rr")


def _fit(frame, targets=ALL, *, options=None, **design):
    kwargs = {
        "cross_fit": False,
        "simultaneous": False,
        "estimands": targets,
        "outcome_learner": LogisticRegression(max_iter=500),
        "treatment_learner": LogisticRegression(C=0.02, max_iter=500, tol=1e-10),
        "random_state": 0,
        **(options or {}),
    }
    return TMLE(**kwargs).fit(frame, **ROLES, **design).single()


def _cells():
    # Four score levels, none reaches 160. Within-cell heterogeneity gives
    # both signs of the bound a nonzero covariance with the effect curve.
    rows = []
    for x, t in zip((-2, -1, 1, 2), (68, 94, 106, 132), strict=True):
        for a, n in enumerate((200 - t, t)):
            cases = n * (40 + 15 * a + 5 * x) // 100
            rows.extend([(x, a, int(i < cases)) for i in range(n)])
    return pd.DataFrame(rows, columns=["x", "A", "Y"], dtype=float)


def _stored(result):
    return tmle._stored_variance(result.fluctuations)


def _baseline(frame, **kwargs):
    with patch.object(TMLE, "_guard_calibration", return_value=False):
        return _fit(frame, **kwargs)


class _FixedScores(LogisticRegression):
    def predict_proba(self, X):
        g = np.where(np.asarray(X)[:, 0] < 0, 0.4, 0.6)
        return np.column_stack([1 - g, g])


def test_support_promotion_and_narrowing_require_bypassing_the_veto(monkeypatch):
    arm = np.repeat([1, 0, 1, 0], [20, 180, 180, 20])
    residual = np.tile([-1.0, 1.0], 200)
    frame = pd.DataFrame({"x": np.repeat([-1.0, 1.0], 200), "A": arm, "Y": arm + residual})
    kwargs = {
        "targets": MEANS,
        "options": {
            "treatment_learner": _FixedScores(),
            "outcome_learner": LinearRegression(),
            "q_bounds": (-4.0, 4.0),
        },
    }
    old = _baseline(frame, **kwargs)
    guarded = _fit(frame, **kwargs)
    monkeypatch.setattr(cal, "_same_support", lambda *args, **kw: True)
    broken = _fit(frame, **kwargs)
    for fit, r, status, total in [
        (old, 9, SPARSE_ARM_STATUS, 20 * 10**2 + 180 * (10 / 9) ** 2),
        (guarded, 9, SPARSE_ARM_STATUS, 20 * 10**2 + 180 * (10 / 9) ** 2),
        (broken, 1.5, "influence_curve", 20 * (20 / 7) ** 2 + 180 * (40 / 21) ** 2),
    ]:
        assert set(fit.estimates) == set(MEANS)
        for name in MEANS:
            estimate = fit[name]
            assert estimate.inference == status
            assert estimate.leverage.label_count == pytest.approx(
                (20 * r**2 + 180) ** 2 / (20 * r**4 + 180), rel=1e-9
            )
            assert np.sum(estimate.influence_curve**2) == pytest.approx(
                total * (2 if name == "ate" else 1), rel=1e-9
            )
            if fit is broken:
                assert estimate.std_error < old[name].std_error
            else:
                assert estimate.std_error == old[name].std_error
    np.testing.assert_array_equal(_stored(old).mean, _stored(guarded).mean)


def _check_counts(result):
    v = _stored(result)
    prop = result.nuisance.propensity
    columns = prop.columns_for(result.data.treatment)
    ref = prop.column_for(0.0)
    counts = audit(v, columns, np.asarray(result.data.weights), ref)
    other = 1 - ref
    keys = {
        "ey0": f"mean:{ref}",
        "ey1": f"mean:{other}",
        "att": f"ref:{ref}:pair:{ref}:{other}",
        "atc": f"ref:{ref}:pair:{other}:{ref}",
    }
    summary = result.to_frame().set_index("estimand")
    for name, key in keys.items():
        if name not in result.estimates:
            continue
        expected = counts[key]["label_count"]
        assert summary.loc[name, "arm_count"] == pytest.approx(expected, rel=1e-9)
        assert result[name].leverage.label_count == pytest.approx(expected, rel=1e-9)


def test_stored_and_recomputed_counts_and_target_subsets():
    frame = _cells().assign(w=np.tile([0.0, 1.0, 1.0, 1.0, 1.0], 160))
    result = _fit(frame, weights="w")
    old = _baseline(frame, weights="w")
    raw = _fit(frame, weights="w", options={"calibrate_propensity": False})
    assert _stored(raw) is None
    assert "raw_propensity_variance" in raw.config.support_key.qualifiers
    assert not np.allclose(_stored(result).mean, _stored(old).mean)
    _check_counts(result)
    assert result["ate"].psi > 0
    for name in ALL:
        assert result[name].psi == raw[name].psi == old[name].psi
        assert result[name].propensity_calibration is not None
        assert result[name].std_error != old[name].std_error
    for name in ("atc", "ey1"):
        subset = _fit(frame, (name,), weights="w")
        np.testing.assert_array_equal(_stored(subset).mean, _stored(result).mean)
        np.testing.assert_array_equal(_stored(subset).conditional, _stored(result).conditional)
        assert subset[name].leverage.label_count == result[name].leverage.label_count

    def recompute():
        return result.estimator._leveraged(
            result.repeats[0].estimates, result.data, result.config, [result.nuisance], None, None
        )

    correct = recompute()
    with patch.object(TMLE, "_guard_calibration", return_value=False):
        wrong = recompute()
    with patch.object(tmle, "_stored_variance", return_value=_stored(old)):
        stale = _fit(frame, weights="w")
    for name in ("ey1", "att", "atc"):
        expected = result[name].leverage.label_count
        assert correct[name].leverage.label_count == pytest.approx(expected, rel=1e-9)
        for mutation in (wrong, stale):
            assert abs(mutation[name].leverage.label_count - expected) > 1e-3


def test_signed_effects_and_plugin_atc_covariance():
    fit = _fit(_cells())
    old = _baseline(_cells())
    treated, control = fit["ey1"], fit["ey0"]
    assert treated.psi > control.psi > 0
    # Fix the critical value to isolate the endpoint map from multiplier draws.
    for result in (old, fit):
        bands, scales = _band_endpoints(list(result.estimates.items()), 2.0, "identity")
        assert scales["ate"] == "identity" and scales["rr"] == "log"
        assert np.mean(bands["ate"]) == pytest.approx(fit["ate"].psi, rel=1e-9)
        assert np.mean(np.log(bands["rr"])) == pytest.approx(np.log(fit["rr"].psi), rel=1e-9)
    np.testing.assert_allclose(
        fit["ate"].influence_curve,
        treated.influence_curve - control.influence_curve,
        atol=1e-10,
        rtol=1e-9,
    )
    np.testing.assert_allclose(
        fit["rr"].influence_curve,
        treated.influence_curve / treated.psi - control.influence_curve / control.psi,
        atol=1e-10,
        rtol=1e-9,
    )

    def bound(result):
        return ovb.omitted_variable_bounds(
            result, "atc", nu2_estimator="plugin", cf_y=0.3, cf_d=0.3
        )

    before = bound(old)
    with patch.object(ovb, "bound_limits", wraps=ovb.bound_limits) as limits:
        after = bound(fit)
    assert before.limit_refusal is after.limit_refusal is None
    assert before.lower == after.lower and before.upper == after.upper
    assert after.lower < fit["atc"].psi < after.upper
    assert after.ci_lower != before.ci_lower and after.ci_upper != before.ci_upper
    estimate = fit["atc"]
    elements = ovb.sensitivity_elements(fit, "atc", nu2_estimator="plugin")
    bias = after.confounding_strength * elements.psi_max_bias
    covariance = np.cov(estimate.influence_curve, bias)[0, 1]
    assert abs(covariance) > 1e-4
    for sign, end in ((-1, after.lower), (1, after.upper)):
        (read,) = [call.kwargs for call in limits.call_args_list if call.kwargs.get("psi") == end]
        curve = estimate.influence_curve + sign * bias
        np.testing.assert_allclose(read["influence_curve"], curve, rtol=1e-9, atol=1e-10)
        variance = np.var(curve, ddof=1) / len(curve) * estimate.leverage.multiplier
        assert read["std_error"] ** 2 == pytest.approx(variance, rel=1e-9)

    refused = _fit(_cells(), options={"treatment_learner": LogisticRegression(solver="liblinear")})
    assert bound(refused).limit_refusal.key == "liblinear"


def test_declared_indicators_and_replicate_refits():
    engine = TMLE(cross_fit=False)
    frame = _cells().assign(observed=1.0, wt=1.0, psu=np.arange(800) % 8)

    def data(**roles):
        return CausalData.from_frame(frame, weights="wt", **ROLES, **roles)

    assert engine._guard_calibration(data())
    incomplete = np.arange(800) > 0
    assert not engine._guard_calibration(replace(data(), observed=incomplete))
    assert not engine._guard_calibration(replace(data(), treatment_observed=incomplete))
    for role in ("delta", "treatment_delta"):
        declared = data(**{role: "observed"})
        assert not declared.has_missing_outcome and not declared.has_missing_treatment
        assert not engine._guard_calibration(declared)
    columns = tuple(f"jk{i}" for i in range(8))
    for i, col in enumerate(columns):
        frame[col] = (frame.psu != i) * 8 / 7
    outer = data(id="psu", replicates=ReplicateDesign(columns=columns, type="JK1"))
    inner = outer.with_replicate_weights(0)
    assert outer.replicates is not None and inner.replicates is None
    np.testing.assert_array_equal(inner.cluster, outer.cluster)
    assert inner.cluster is not None
    assert not engine._guard_calibration(outer) and not engine._guard_calibration(inner)


def test_unaffected_routes():
    frame = _cells()
    fit = _fit(frame)
    engine = fit.estimator
    data = fit.data
    nuisance = fit.nuisance
    assert not TMLE(cross_fit=True)._guard_calibration(data)
    repeated = TMLE(cross_fit=False)
    repeated.repeats = 2
    assert not repeated._guard_calibration(data)
    assert not engine._guard_calibration(replace(data, strata=np.arange(800) % 2))
    assert not engine._guard_calibration(replace(data, cluster=np.arange(800) % 4))
    for estimator in (CTMLE, DRTMLE):
        assert not estimator._calibrates_variance
    for field in (
        "regimes",
        "policies",
        "incremental",
        "msm",
        "effect_modification",
        "treatment_observation",
        "riesz",
    ):
        assert (
            engine._variance_mechanism(
                data,
                replace(nuisance, **{field: object()}),
                fit.config.g_bounds,
                fit.config.g_bounds_conditional,
                0.0,
                auto_mean=True,
                auto_conditional=True,
            )
            is None
        )
    known = _fit(frame.assign(g0=0.5, g1=0.5), treatment_probabilities={0: "g0", 1: "g1"})
    assert _stored(known) is None


def test_design_one_keeps_within_stratum_variance():
    frame = _cells()
    design = CaseControl(prevalence=0.4)
    result = _fit(frame, case_control=design)
    old = _baseline(frame, case_control=design)
    fixed = _fit(frame.assign(w=result.data.weights), weights="w")
    assert not np.allclose(_stored(result).mean, _stored(old).mean)
    _check_counts(result)
    case = frame.Y.to_numpy() == 1
    for name in ("ey0", "rr"):
        assert result[name].psi == old[name].psi == fixed[name].psi
        curve = fixed[name].influence_curve
        expected = (
            sum(mask.sum() * np.var(curve[mask], ddof=1) for mask in (case, ~case))
            / len(frame) ** 2
        )
        assert result[name].variance / result[name].leverage.multiplier == pytest.approx(
            expected, rel=1e-9
        )
        assert abs(fixed[name].variance / result[name].variance - 1) > 1e-5


def test_first_pass_raw_and_mapped_counts(monkeypatch):
    frame = _cells()
    # Hide A on a fixed subset with extra omissions among controls. Quadratic
    # terms let the phase-one regression change the span of the tilt columns.
    frame["C"] = np.where(
        (frame.index % 5 == 0) | ((frame.Y == 0) & (frame.index % 7 == 0)), 0.0, 1.0
    )
    frame.loc[frame.C == 0, ["A"]] = np.nan
    design = {
        "phase_two": "C",
        "phase_one": ["Y", "x"],
        "options": {
            "sampling_learner": LogisticRegression(),
            "phase_one_learner": make_pipeline(
                PolynomialFeatures(include_bias=False), LinearRegression()
            ),
        },
        "targets": MEANS,
    }
    result = _fit(frame, **design)
    old = _baseline(frame, **design)
    assert not np.allclose(_stored(result).mean, _stored(old).mean)
    _check_counts(result)
    for name in MEANS:
        assert result[name].psi == old[name].psi
        assert result[name].std_error != old[name].std_error
    state = result.nuisance.design
    np.testing.assert_array_equal(state.phase_two, frame.C.to_numpy() == 1)
    for field in ("sampling", "initial", "phase_one_fit", "targets"):
        np.testing.assert_array_equal(getattr(state, field), getattr(old.nuisance.design, field))
    original = two_phase._first_pass

    def damaged(engine, data):
        engine._calibrates_variance = True
        return original(engine, data)

    monkeypatch.setattr(two_phase, "_first_pass", damaged)
    broken = _fit(frame, **design)
    assert not np.allclose(state.targets, broken.nuisance.design.targets)
    assert np.max(np.abs(state.sampling - broken.nuisance.design.sampling)) > 1e-6


def test_matched_sets_keep_cluster_calibration():
    frame = _cells()
    # One case and one control per set at each matching level.
    matched = frame.assign(group=frame.groupby(["x", "Y"]).cumcount())
    matched["set"] = matched.x * 1000 + matched.group
    matched = matched[matched.groupby("set").Y.transform("size") == 2]
    design = CaseControl(
        matched_set="set",
        matched_on="x",
        prevalence_given_match=dict.fromkeys(matched.x.unique(), 0.4),
    )
    result = _fit(matched, targets=MEANS, case_control=design)
    assert result.data.cluster is not None
    assert not result.estimator._guard_calibration(result.data)
    old = _baseline(matched, targets=MEANS, case_control=design)
    np.testing.assert_array_equal(_stored(result).mean, _stored(old).mean)
    assert result["ate"].std_error == old["ate"].std_error
