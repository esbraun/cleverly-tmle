"""The learner checks on longitudinal TMLE fits, X130 Part C.

The numbers T1 to T11 refer to the tests of the X130 Part C plan (``plan-C.md``, section 4,
plans repository). Each test of a term that vanishes at the truth carries a nonzero witness or a
deliberate-mutation control that fails when the term is wrong. Where the plan's seed count would
not fit the fast tier, the test runs fewer seeds against the exact binomial bound at its own
count, and says so.
"""

from __future__ import annotations

import copy
import math
import re
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.special import expit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor

from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
from cleverly.exceptions import CapabilityError, RefusalReason
from cleverly.interventions import Incremental
from cleverly.learners._training_share import _TrainingShare
from cleverly.longitudinal import IPSI
from cleverly.validation import _density_checks as dc
from cleverly.validation import _learner_longitudinal as ll
from cleverly.validation import planned_refits, refute
from cleverly.validation._learner_assessment import (
    _fit_seed,
    _frozen_options,
    _predictions,
    _refit,
    _shared_estimator,
    learner_assessment,
)
from cleverly.validation._learner_refusals import REPLICATE_DESIGN_CONDITION
from tests.studies import _learner_assessment_longitudinal_laws as laws
from tests.unit._capability_sweep_support import KINDS

pytestmark = [
    pytest.mark.filterwarnings("ignore"),
    pytest.mark.xdist_group("learner_assessment_longitudinal"),
]

LC_COLUMNS = {
    "outcome": "Y",
    "treatment": ["A1", "A2", "A3"],
    "baseline": ["W1", "W2"],
    "time_varying": [["L1"], ["L2"], ["L3"]],
}


# ---------------------------------------------------------------------- fits


def kind(name: str) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return KINDS[name].build()


def lc_fit(pipeline: str = "P-ok", n: int = 400, seed: int = 1) -> Any:
    """A study pipeline's fit on LC at a fast-tier size."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return laws.fit(pipeline, laws.draw("LC", n, seed), seed)


def uncensored_lc(n: int, seed: int) -> pd.DataFrame:
    """LC's trajectories with no censoring node."""
    paths = laws._lc_paths(n, np.random.default_rng(seed))
    return pd.DataFrame({k: v for k, v in paths.items() if not k.startswith("pi")})


def _glms(**options: Any) -> dict[str, Any]:
    return {
        "outcome_learner": LinearRegression(),
        "pseudo_learner": LinearRegression(),
        "treatment_learner": LogisticRegression(max_iter=1000),
        "simultaneous": False,
        **options,
    }


def ipsi_fit(tilts: Any, *, censored: bool = False, n: int = 300, seed: int = 4) -> Any:
    """An end-of-study IPSI fit on LC, with or without its censoring nodes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if censored:
            frame = laws.draw_lc(n, seed)
            columns = {**LC_COLUMNS, "censoring": ["C1", "C2", "C3"]}
            options = _glms(censoring_learner=LogisticRegression(max_iter=1000))
        else:
            frame, columns, options = uncensored_lc(n, seed), LC_COLUMNS, _glms()
        estimator = IPSI(
            [Incremental(float(d)) for d in tilts],
            n_folds=2,
            q_bounds=laws.LC_Q_BOUNDS,
            random_state=3,
            **options,
        )
        return estimator.fit(frame, **columns), frame


def survival_frame(n: int, seed: int) -> pd.DataFrame:
    """A three-node survival design with no censoring: ``Y_t`` is absorbing."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=n)
    alive = np.ones(n, dtype=bool)
    columns: dict[str, np.ndarray] = {"W": w}
    for t in (1, 2, 3):
        a = (rng.random(n) < expit(0.3 * w)).astype(float)
        y = (rng.random(n) < expit(-1.5 + 0.5 * a + 0.3 * w)).astype(float)
        columns[f"A{t}"] = np.where(alive, a, np.nan)
        columns[f"Y{t}"] = np.where(alive, y, 1.0)
        alive &= y == 0
    return pd.DataFrame(columns)


def _phi(estimate: Any) -> np.ndarray:
    return float(estimate.psi) + np.asarray(estimate.influence_curve, dtype=float)


def _refit_at(result: Any, share: float, seed: int = 11) -> Any:
    fit_seed = _fit_seed(result)
    refitted = _refit(
        result,
        _shared_estimator(result, share, seed),
        seed=seed if fit_seed is None else fit_seed,
        options=_frozen_options(result),
        replicate=0,
    )
    assert not hasattr(refitted, "error_type"), getattr(refitted, "message", "")
    return refitted


def _check(assessment: Any, name: str) -> Any:
    return next(check for check in assessment.checks if check.name == name)


def _alias_at(result: Any, delta: float) -> str:
    """The mean alias of the tilt ``delta`` (``natural course`` at 1)."""
    label = "natural course" if delta == 1.0 else f"odds x{delta:g}"
    return next(a for a in result.estimates if a.startswith("ey_regimen[") and label in a)


# ---------------------------------------------------------------------- T1: refusals


@pytest.mark.parametrize("name", ["ltmle", "sdr", "ipsi", "ltmle_hazard", "stochastic_categorical"])
def test_t1_learners_run_on_each_longitudinal_fit(name: str) -> None:
    fit = kind(name)
    assessment = fit.diagnostics.learners(checks=("calibration", "history"))
    assert _check(assessment, "calibration").status == "ran"
    assert _check(assessment, "history").status in ("ran", "refused")
    row = fit.diagnostics.capability("learners")
    assert row.available


def test_t1_rc2_replicate_weights_refuse_every_learner_tool() -> None:
    fit = kind("replicate_ltmle_jk1")
    with pytest.raises(CapabilityError) as caught:
        fit.diagnostics.learners()
    refusal = caught.value.refusal
    assert refusal.reason is RefusalReason.IMPLEMENTATION_GAP and refusal.roadmap == "X130"
    assert REPLICATE_DESIGN_CONDITION.format(what="learners()") in str(caught.value)
    assert not fit.diagnostics.capability("learners").available
    request = {
        "estimand": next(iter(fit.estimates)),
        "tests": ("subset",),
        "subset_fraction": (0.7, 0.3),
    }
    with pytest.raises(CapabilityError, match="replicate weights"):
        planned_refits(fit, n_replicates=3, **request)
    with pytest.raises(CapabilityError, match="replicate weights"):
        refute(fit, n_replicates=3, **request)


def test_t1_rc3_a_joint_learner_refuses_the_role_refits(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = copy.copy(kind("ltmle"))
    estimator = copy.copy(fit.estimator)
    estimator.joint_learner = object()
    object.__setattr__(fit, "estimator", estimator)
    alias = next(iter(fit.estimates))
    for name in ("drift", "overfit_gap", "swaps"):
        assert ll.refit_refusal(fit, name, alias) == ll.RC3_JOINT_LEARNER
    assert ll.refit_refusal(fit, "subsample", alias) is None


def test_t1_rc4_a_direct_representer_refuses_every_refit(monkeypatch: pytest.MonkeyPatch) -> None:
    import cleverly.riesz.assessment as riesz

    fit = kind("ltmle")
    monkeypatch.setattr(riesz, "strategy", lambda result: "direct")
    assessment = learner_assessment(fit, ("drift", "subsample"))
    for check in assessment.checks:
        assert check.status == "refused" and check.reading == ll.RC4_DIRECT_REPRESENTER


def test_t1_rc5_a_weighted_fit_refuses_the_history_test() -> None:
    frame = laws.draw_lc(400, 2)
    frame["w"] = 1.0 + 0.5 * (frame["W2"] == 1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = CausalStudy(frame, design=LongitudinalTreatment(**laws.lc_columns(), weights="w"))
        fit = study.identify(RegimeMean({"always": 1})).estimate(
            **_glms(censoring_learner=LogisticRegression(max_iter=1000)),
            n_folds=2,
            q_bounds=laws.LC_Q_BOUNDS,
            random_state=1,
        )
    check = _check(learner_assessment(fit, ("history",)), "history")
    assert check.status == "refused" and check.reading == ll.RC5_WEIGHTED_HISTORY


def test_t1_rc7_an_ipsi_fit_has_no_weight_reading() -> None:
    fit, _ = ipsi_fit([1.0, 2.0], censored=True)
    check = _check(learner_assessment(fit, ("calibration",)), "calibration")
    assert any(ll.RC7_IPSI_WEIGHTS in line for line in check.detail)


def test_t1_rc8_survival_ctmle_omits_the_history_test(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = kind("ltmle")
    monkeypatch.setattr(ll, "variant", lambda result: "SurvivalCTMLE")
    check = _check(learner_assessment(fit, ("history",)), "history")
    assert check.status == "refused" and check.reading == ll.RC8_COLLABORATIVE_HISTORY
    assert not ll.history_applies(fit)


def test_t1_rc10_density_checks_on_arm_coded_nodes() -> None:
    check = _check(learner_assessment(kind("ltmle"), ("density",)), "density")
    assert check.status == "refused" and check.reading == ll.RC10_NO_CONTINUOUS_NODE


def test_t1_rc11_an_uncensored_ipsi_fit_at_delta_one_refuses_the_role_refits() -> None:
    fit, _ = ipsi_fit([1.0])
    assessment = learner_assessment(fit, ("calibration", "history", "drift", "overfit_gap"))
    for name in ("drift", "overfit_gap"):
        check = _check(assessment, name)
        assert check.status == "refused" and check.reading == ll.RC11_NOT_RUN
    assert ll.RC11_NO_BEARING in _check(assessment, "calibration").reading
    assert ll.RC11_NO_BEARING in _check(assessment, "history").reading
    swaps = _check(learner_assessment(fit, ("swaps",)), "swaps")
    assert swaps.status == "refused" and swaps.reading == ll.RC11_NOT_RUN
    assert ll.ladder_line(fit, next(iter(fit.estimates))) == ll.RC11_LADDER


def test_t1_rc11_the_default_estimand_is_the_tilt_away_from_one() -> None:
    fit, _ = ipsi_fit([1.0, 2.0])
    default = ll.default_estimand(fit)
    assert "odds x2" in default
    assert ll.ipsi_delta_one(fit, default) is None
    at_one = _alias_at(fit, 1.0)
    assert ll.ipsi_delta_one(fit, at_one) == "uncensored"
    drift = _check(learner_assessment(fit, ("drift",), estimand=at_one), "drift")
    assert drift.status == "refused" and drift.reading == ll.RC11_NOT_RUN


def test_t1_rc11_exactness_witness_on_an_uncensored_fit() -> None:
    fit, frame = ipsi_fit([1.0, 2.0])
    at_one, at_two = _alias_at(fit, 1.0), _alias_at(fit, 2.0)
    np.testing.assert_allclose(_phi(fit[at_one]), frame["Y"].to_numpy(), atol=1e-10, rtol=0)
    refitted = _refit_at(fit, 0.5)
    # Drift's Delta, computed past the status: exactly 0 at delta = 1, nonzero at delta = 2.
    assert abs(float(refitted[at_one].psi) - float(fit[at_one].psi)) < 1e-12
    assert abs(float(refitted[at_two].psi) - float(fit[at_two].psi)) > 1e-6


def test_t1_rc11_a_censored_fit_at_delta_one_runs_every_check() -> None:
    fit, frame = ipsi_fit([1.0, 2.0], censored=True)
    at_one = _alias_at(fit, 1.0)
    assert ll.ipsi_delta_one(fit, at_one) == "censored"
    assessment = learner_assessment(fit, ("calibration", "history", "drift"), estimand=at_one)
    assert all(check.status != "refused" for check in assessment.checks)
    assert ll.IPSI_CENSORED_LINE in _check(assessment, "calibration").reading
    refitted = _refit_at(fit, 0.5)
    assert abs(float(refitted[at_one].psi) - float(fit[at_one].psi)) > 1e-6
    # The inverse-censoring factor is what breaks the telescoping: phi is not Y on the
    # retained rows, where a weight without 1{C = 1} / omega would make it so.
    retained = frame["Y"].notna().to_numpy()
    phi = _phi(fit[at_one])[retained]
    assert np.max(np.abs(phi - frame["Y"].to_numpy()[retained])) > 1e-3


def test_t1_rc11_extends_to_an_uncensored_survival_fit() -> None:
    """The code step's check (n-c3-2): ``phi`` is the event indicator row by row at delta 1."""
    frame = survival_frame(300, 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = IPSI([Incremental(1.0), Incremental(2.0)], n_folds=2, random_state=3, **_glms()).fit(
            frame,
            outcome=["Y1", "Y2", "Y3"],
            treatment=["A1", "A2", "A3"],
            baseline=["W"],
            time_varying=[[], [], []],
        )
    assert fit.data.is_survival
    for alias, estimate in fit.estimates.items():
        horizon = int(re.search(r"t=(\d)", alias).group(1))  # type: ignore[union-attr]
        if alias.startswith("risk_regimen[natural course"):
            indicator = frame[f"Y{horizon}"].to_numpy()
            np.testing.assert_allclose(_phi(estimate), indicator, atol=1e-10, rtol=0)
            assert ll.ipsi_delta_one(fit, alias) == "uncensored"
        elif alias.startswith("risk_regimen[odds x2"):
            indicator = frame[f"Y{horizon}"].to_numpy()
            assert np.max(np.abs(_phi(estimate) - indicator)) > 1e-3


# ---------------------------------------------------------------------- T2: share-1 exactness


def _same_estimates(left: Any, right: Any, tolerance: float = 1e-12) -> None:
    for alias, estimate in left.estimates.items():
        other = right[alias]
        assert float(other.psi) == pytest.approx(float(estimate.psi), abs=tolerance), alias
        assert float(other.std_error) == pytest.approx(float(estimate.std_error), abs=tolerance)


SHARE_ONE_KINDS = [
    "ltmle",
    "sdr",
    "ipsi",
    "ltmle_hazard",
    "ltmle_hazard_time_varying",
    "stochastic_categorical",
    "categorical_mtp",
    "ltmle_mtp_censored",
    "mixed_mtp",
    "eliminated",
    "longitudinal_msm",
    "survival_drtmle",
    "ltmle_known_sample_weights",
]


@pytest.mark.parametrize("name", SHARE_ONE_KINDS)
def test_t2_a_share_one_refit_reproduces_the_fit(name: str) -> None:
    fit = kind(name)
    _same_estimates(fit, _refit_at(fit, 1.0))


def test_t2_a_share_one_refit_reproduces_a_cross_fitted_lc_fit() -> None:
    fit = lc_fit("P-ok-SDR")
    refitted = _refit_at(fit, 1.0)
    _same_estimates(fit, refitted)
    moved = _refit_at(fit, 0.5)
    alias = next(iter(fit.estimates))
    assert abs(float(moved[alias].psi) - float(fit[alias].psi)) > 1e-6


def test_t2_the_no_covariate_hazard_design_keeps_the_pseudo_fallback_unwrapped() -> None:
    fit = kind("ltmle_hazard")
    assert not ll.fits_pseudo_regression(fit)
    estimator = ll.shared_estimator(fit, 0.5, 3)
    assert getattr(estimator, "pseudo_learner", None) is None
    # Mutation: wrapping the resolved fallback sets a pseudo learner the design refuses (H6).
    mutated = copy.copy(estimator)
    mutated.pseudo_learner = _TrainingShare(LinearRegression(), 0.5, 3, classification=False)
    assert ll.preflight(mutated, fit.data) is not None


# ---------------------------------------------------------------------- T3: unit thinning


def _recorded_units(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any, tuple[int, ...]]]:
    """Each share fit's (units seen, units kept, units padded); ``None`` units when absent."""
    seen: list[tuple[Any, Any, tuple[int, ...]]] = []
    original = _TrainingShare._rows

    def recording(self: Any, y: Any, groups: Any, units: Any = None) -> Any:
        rows = original(self, y, groups, units)
        if units is None:
            seen.append((None, None, ()))
        else:
            codes = np.asarray(units)
            kept = codes if rows is None else codes[rows]
            seen.append((set(codes.tolist()), set(kept.tolist()), self.padded_units_))
        return rows

    monkeypatch.setattr(_TrainingShare, "_rows", recording)
    return seen


def _consistent(seen: list[tuple[Any, Any, tuple[int, ...]]], seed: int, n: int) -> bool:
    keys = np.random.default_rng(seed).random(n)
    chosen = set(np.flatnonzero(keys < 0.5).tolist())
    for units, kept, padded in seen:
        if units is None:
            return False
        if kept - set(padded) != units & chosen:
            return False
    return True


@pytest.mark.parametrize("name", ["ltmle", "ltmle_hazard", "ltmle_mtp_censored", "sdr"])
def test_t3_every_fit_trains_on_one_unit_set(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    fit = kind(name)
    seen = _recorded_units(monkeypatch)
    _refit_at(fit, 0.5, seed=21)
    assert seen and _consistent(seen, 21, int(fit.data.n))


def test_t3_mutation_a_per_fit_draw_breaks_the_unit_set(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = kind("ltmle")
    seen = _recorded_units(monkeypatch)
    recording = _TrainingShare._rows
    calls = iter(range(10_000))

    def per_fit(self: Any, y: Any, groups: Any, units: Any = None) -> Any:
        # Part A's draw: each fit seeds its own keys, so units drift across nodes.
        self.seed = int(self.seed) + next(calls)
        return recording(self, y, groups, units)

    monkeypatch.setattr(_TrainingShare, "_rows", per_fit)
    _refit_at(fit, 0.5, seed=21)
    assert not _consistent(seen, 21, int(fit.data.n))


def test_t3_mutation_record_thinning_keeps_partial_units(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = kind("ltmle_hazard")
    seen = _recorded_units(monkeypatch)
    recording = _TrainingShare._rows

    def by_record(self: Any, y: Any, groups: Any, units: Any = None) -> Any:
        # Record thinning: the share is drawn over records, so a unit keeps some records.
        found = recording(self, y, groups, None)
        if units is not None:
            codes = np.asarray(units)
            seen[-1] = (set(codes.tolist()), set(codes[found].tolist()), ())
        return found

    monkeypatch.setattr(_TrainingShare, "_rows", by_record)
    _refit_at(fit, 0.5, seed=21)
    assert not _consistent(seen, 21, int(fit.data.n))


# ---------------------------------------------------------------------- T4: slopes


def _linear_lc(n: int, seed: int) -> Any:
    """An uncensored LC fit: its recursion is exactly linear under ``always``."""
    frame = uncensored_lc(n, seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = CausalStudy(frame, design=LongitudinalTreatment(**LC_COLUMNS))
        return study.identify(RegimeMean({"always": 1})).estimate(
            **_glms(), n_folds=5, q_bounds=laws.LC_Q_BOUNDS, random_state=seed
        )


def _slopes(result: Any) -> dict[str, float]:
    check = _check(learner_assessment(result, ("calibration",)), "calibration")
    return {
        key: value
        for key, value in check.values.items()
        if key.endswith("_slope") and key.startswith("regression")
    }


def test_t4a_the_slope_reads_the_regression_target() -> None:
    fit = lc_fit("P-ok")
    # Node 1's target is node 2's fluctuated prediction (the last node's is the outcome).
    step = next(iter(fit.fits.values())).steps[0]
    target = np.asarray(step.regression_target, dtype=float)
    pseudo = np.asarray(step.pseudo_outcome, dtype=float)
    rows = np.isfinite(target) & np.isfinite(pseudo)
    # The witness: past a nonzero fluctuation the two targets differ.
    assert np.max(np.abs(target[rows] - pseudo[rows])) > 1e-3
    _, names = ll.calibration_reports(fit)
    assert "regression step[regimen=always, t=1]" in names
    from cleverly.validation.nuisance import _continuous_report

    def slope(target: np.ndarray) -> float:
        report = _continuous_report(
            "step",
            np.asarray(step.initial, dtype=float),
            target,
            fit.data.weights,
            None,
            mask=step.trained_on,
            folds=fit.folds.assignment,
        )
        return float(report.metrics["calibration_slope"])

    check = _check(learner_assessment(fit, ("calibration",)), "calibration")
    shown = check.values["regression step[regimen=always, t=1]_slope"]
    assert shown == pytest.approx(slope(target), abs=1e-6)
    # Mutation: the slope read off the pseudo outcome is another number.
    assert abs(slope(pseudo) - shown) > 1e-4


def test_t4b_an_oracle_regression_has_slope_one_and_a_scaled_one_does_not() -> None:
    from cleverly.validation.nuisance import _continuous_report

    def slope(predicted: np.ndarray, actual: np.ndarray, folds: np.ndarray) -> tuple[float, float]:
        report = _continuous_report(
            "regression", predicted, actual, np.ones(actual.size), None, folds=folds
        )
        return (
            float(report.metrics["calibration_slope"]),
            float(report.metrics["calibration_slope_se"]),
        )

    rng = np.random.default_rng(0)
    oracle, scaled = [], []
    for _ in range(20):
        x = rng.normal(size=4000)
        truth = 0.5 + 0.8 * x
        y = truth + rng.normal(size=4000)
        folds = rng.integers(0, 5, 4000)
        oracle.append(slope(truth, y, folds))
        scaled.append(slope(1.5 * truth, y, folds)[0])
    for value, se in oracle:
        assert abs(value - 1.0) < 4 * se
    assert np.mean(scaled) == pytest.approx(1 / 1.5, abs=0.02)


def test_t4c_a_cross_fitted_glm_reads_a_conservative_slope_se() -> None:
    """A direction witness, not an invariant (n-new-3): a future cross-fit-aware SE would fail
    it on purpose, and that change updates this test with it. Plan: 200 seeds; here 30."""
    values, ses = [], []
    for seed in range(30):
        found = _check(learner_assessment(_linear_lc(1000, seed), ("calibration",)), "calibration")
        key = "regression step[regimen=always, t=1]_slope"
        values.append(found.values[key])
        ses.append(found.values[key + "_se"])
    assert np.mean(ses) >= 2.0 * np.std(values)


def test_t4d_labels_follow_the_estimator() -> None:
    assert ll.slope_label(kind("ltmle")) == "regression step"
    assert ll.slope_label(kind("sdr")) == "regression"
    assert ll.slope_label(kind("ipsi")) == "regression"
    assert ll.slope_measured(kind("sdr")) == ll.SDR_SLOPE_MEASURED
    assert ll.slope_measured(kind("ipsi")) == ll.IPSI_SLOPE_MEASURED


def test_t4e_overfitting_at_the_last_node_carries_into_the_node_before() -> None:
    """Over 20 seeds of the declared stream ``t4e`` (P-overfit-last against P-ok).

    The carry-over is read at node ``T - 1 = 2``, whose target the overfit node-3 regression
    composes; at node 1 it is diluted by node 2's correct GLM.
    """
    key = "regression step[regimen=always, t=2]_slope"
    differences, nulls = [], []
    for seed in range(20):
        frame = laws.draw("LC", 600, laws_t4e_seed(seed))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            glm = laws.fit("P-ok", frame, seed)
            knn = laws.fit("P-overfit-last", frame, seed)
            again = laws.fit("P-ok", frame, seed)
        differences.append(_slopes(knn)[key] - _slopes(glm)[key])
        nulls.append(_slopes(again)[key] - _slopes(glm)[key])
    d = np.asarray(differences)
    assert abs(d.mean()) > 3 * d.std(ddof=1) / math.sqrt(d.size)
    # Mutation: the all-GLM fit against itself.
    assert np.all(np.asarray(nulls) == 0.0)


def laws_t4e_seed(index: int) -> int:
    """The declared stream ``t4e`` of the study module."""
    from tests.studies.learner_assessment_longitudinal import seed_of

    return seed_of("t4e", index)


def test_t4f_an_in_sample_fit_tests_no_slope() -> None:
    fit = lc_fit("P-ins")
    check = _check(learner_assessment(fit, ("calibration",)), "calibration")
    assert not _slopes(fit)
    assert check.flagged is not True


# ---------------------------------------------------------------------- T5: history test


def _binomial_99(count: int, level: float = 0.05) -> tuple[int, int]:
    return int(stats.binom.ppf(0.005, count, level)), int(stats.binom.ppf(0.995, count, level))


def _fixed_law(n: int, seed: int, levels: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.column_stack([rng.normal(size=n), rng.integers(0, 2, n)])
    eta = 0.6 * x[:, 0] - 0.4 * x[:, 1]
    if levels == 2:
        p = np.column_stack([1 - expit(eta), expit(eta)])
    else:
        logits = np.column_stack([np.zeros(n), eta, -eta / 2])
        p = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = (rng.random(n)[:, None] > np.cumsum(p, axis=1)).sum(axis=1)
    return labels, p, x


@pytest.mark.parametrize(
    "case", ["bernoulli", "three levels", "indicator only"], ids=lambda c: c.replace(" ", "-")
)
def test_t5a_the_level_with_a_fixed_known_mechanism(case: str) -> None:
    """Plan: 2,000 seeds; here 400 against the exact 99% binomial range at 400."""
    seeds, hits = 400, 0
    for seed in range(seeds):
        labels, p, x = _fixed_law(200, seed, 3 if case == "three levels" else 2)
        if case == "indicator only":
            x = x[:, 1:]
        found = dc.history_test(
            labels,
            p,
            x,
            [case == "indicator only"] * x.shape[1] if case == "indicator only" else [False, True],
            np.random.default_rng(10_000 + seed),
            draws=199,
        )
        hits += found.pvalue <= 0.05
    low, high = _binomial_99(seeds)
    assert low <= hits <= high


def test_t5b_the_fixed_pvalue_lies_on_its_grid() -> None:
    values = []
    for seed in range(300):
        labels, p, x = _fixed_law(150, seed)
        found = dc.history_test(
            labels, p, x, [False, True], np.random.default_rng(seed), draws=99, sequential=False
        )
        values.append(found.pvalue * 100)
    grid = np.asarray(values)
    assert np.allclose(grid, np.round(grid), atol=1e-9)
    counts = np.histogram(grid, bins=10, range=(0.5, 100.5))[0]
    assert stats.chisquare(counts).pvalue > 1e-3


def _gdrop_flags(seeds: int, basis: Any = None) -> int:
    flagged = 0
    for seed in range(seeds):
        fit = lc_fit("P-gdrop", n=1000, seed=7_000 + seed)
        check = _check(learner_assessment(fit, ("history",), history_basis=basis), "history")
        flagged += bool(check.flagged)
    return flagged


def test_t5c_the_reduction_blind_spot_is_flagged() -> None:
    """Plan: 60 seeds at 0.9; here 12 seeds, at least 10 flagged; the mutations' bounds at 12."""
    assert _gdrop_flags(12) >= 10
    high = int(stats.binom.ppf(0.99, 12, 0.05))
    assert _gdrop_flags(12, laws.own_input_basis(laws.dropped_index)) <= high
    assert _gdrop_flags(12, laws.intercept_basis) <= high


def test_t5d_mutation_redrawing_from_the_marginal_rate_breaks_the_level() -> None:
    seeds, hits = 200, 0
    for seed in range(seeds):
        labels, p, x = _fixed_law(200, seed)
        marginal = np.tile(p.mean(axis=0), (p.shape[0], 1))
        statistic = dc.history_test(
            labels, p, x, [False, True], np.random.default_rng(seed), draws=199
        )
        mutated = dc.history_test(
            labels, marginal, x, [False, True], np.random.default_rng(seed), draws=199
        )
        hits += mutated.pvalue <= 0.05
        del statistic
    assert hits > _binomial_99(seeds)[1]


def test_t5e_a_cross_fitted_correct_logistic_reads_conservatively() -> None:
    """Plan: 100 seeds; here 25."""
    fitted, oracle = [], []
    for seed in range(25):
        fit = lc_fit("P-ok", n=1000, seed=8_000 + seed)
        check = _check(learner_assessment(fit, ("history",)), "history")
        fitted.append(check.values["history_ratio[treatment[t=2]]"])
        truth = laws.lc_oracle_node(laws.draw("LC", 1000, 8_000 + seed), 2)
        found = dc.history_test(
            truth["labels"],
            truth["probabilities"],
            truth["x"],
            [False, True, False, False, True],
            np.random.default_rng(seed),
            draws=199,
            sequential=False,
        )
        oracle.append(found.statistic / found.null_mean)
    assert np.mean(fitted) < 0.8
    assert 0.9 <= np.mean(oracle) <= 1.1


def test_t5f_a_twenty_node_family_can_flag() -> None:
    draws = dc.family_draws(20)
    assert draws + 1 == 8000
    rng = np.random.default_rng(3)
    x = rng.normal(size=(400, 2))
    labels = (rng.random(400) < expit(2.0 * x[:, 0])).astype(int)
    wrong = np.full((400, 2), 0.5)
    found = dc.history_test(labels, wrong, x, [False, False], rng, draws=draws)
    assert 20 * found.pvalue <= 0.05
    # Mutation: with M + 1 = 200 the smallest adjusted p-value is 20 / 200 > 0.05.
    small = dc.history_test(labels, wrong, x, [False, False], rng, draws=199)
    assert 20 * small.pvalue > 0.05


def test_t5h_clusters_below_the_floor_refuse_and_omissions_are_listed() -> None:
    fit = kind("ltmle_mtp_censored")
    check = _check(learner_assessment(fit, ("history",)), "history")
    assert check.status in ("ran", "refused")
    names = {model.name: model.omission for model in ll.node_models(fit)}
    assert any(o is not None and "continuous" in o for o in names.values())


def _six_nodes(seed: int, basis: str) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    nodes = []
    for node in range(6):
        if basis == "indicator":
            x = rng.integers(0, 2, (300, 2)).astype(float)
        else:
            x = rng.normal(size=(300, 2))
        truth = expit(1.2 * x[:, 0] - 0.5)
        labels = (rng.random(300) < truth).astype(int)
        fitted = np.full(300, truth.mean()) if node == 0 else truth
        nodes.append((labels, np.column_stack([1 - fitted, fitted]), x))
    return nodes


@pytest.mark.parametrize("basis", ["continuous", "indicator"])
def test_t5i_sequential_stopping_gives_the_fixed_flags(basis: str) -> None:
    """Plan: 200 seeds; here 60, flags compared on every seed."""
    draws = dc.family_draws(6)
    for seed in range(60):
        for labels, p, x in _six_nodes(seed, basis):
            flags = [basis == "indicator"] * 2
            fixed = dc.history_test(
                labels, p, x, flags, np.random.default_rng(seed), draws=draws, sequential=False
            )
            sequential = dc.history_test(
                labels, p, x, flags, np.random.default_rng(seed), draws=draws
            )
            assert (fixed.pvalue <= 0.05 / 6) == (sequential.pvalue <= 0.05 / 6)
            if sequential.pvalue <= 0.05 / 6:
                assert not sequential.stopped
            if sequential.stopped:
                assert sequential.pvalue == pytest.approx((20 + sequential.ties) / sequential.draws)


def test_t5i_mutation_stopping_on_ties_stops_a_flagged_node() -> None:
    draws = 999
    stream = np.zeros(draws)
    # 15 strict exceedances and 5 ties in the first half, nothing after.
    stream[:15] = 2.0
    stream[15:20] = 1.0
    fixed = dc.sequential_pvalue(1.0, stream, 0.5, draws=draws, stop=None)
    assert fixed.pvalue == pytest.approx(18.5 / (draws + 1))
    honest = dc.sequential_pvalue(1.0, stream, 0.5, draws=draws)
    assert not honest.stopped and honest.pvalue == fixed.pvalue
    mutated = dc.sequential_pvalue(1.0, stream, 0.5, draws=draws, stop_on_ties=True)
    assert mutated.stopped and mutated.pvalue > 0.05


def test_t5i_mutation_stopping_at_nineteen_misreports_a_flagged_node() -> None:
    draws = 999
    stream = np.zeros(draws)
    stream[:19] = 2.0
    fixed = dc.sequential_pvalue(1.0, stream, 0.0, draws=draws, stop=None)
    assert fixed.pvalue == pytest.approx(20 / (draws + 1))
    mutated = dc.sequential_pvalue(1.0, stream, 0.0, draws=draws, stop=19)
    assert (
        mutated.stopped and mutated.pvalue == pytest.approx(1.0) and mutated.pvalue > fixed.pvalue
    )


def test_t5j_a_long_redraw_is_estimated_and_warned(monkeypatch: pytest.MonkeyPatch) -> None:
    fit = kind("ltmle")
    monkeypatch.setattr(ll, "redraw_rate", lambda: 1.0)
    planned = _check(learner_assessment(fit, ("history",), plan_only=True), "history")
    assert planned.status == "planned" and "Estimated redraw time" in planned.reading
    assert planned.values["redraw_seconds"] > ll.REDRAW_WARNING_SECONDS

    def stop(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("redraws started")

    monkeypatch.setattr(dc, "history_test", stop)
    with pytest.warns(UserWarning, match="may take about"), pytest.raises(RuntimeError):
        learner_assessment(fit, ("history",))


# ---------------------------------------------------------------------- T6: continuous nodes


def test_t6a_the_coverage_regressors_include_earlier_doses() -> None:
    fit = lc_fit_lm("P-dok")
    nodes = ll.node_densities(fit)
    assert [node.x.shape[1] for node in nodes] == [2, 4]


def lc_fit_lm(pipeline: str, n: int = 600, seed: int = 1) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return laws.fit(pipeline, laws.draw("LM", n, seed), seed)


def test_t6e_the_coverage_family_follows_its_size() -> None:
    fit = lc_fit_lm("P-dok")
    check = _check(learner_assessment(fit, ("density",)), "density")
    assert check.status == "ran"
    assert check.values.get("max_draws") == dc.family_draws(2)


def test_t6b_the_right_side_at_h_a_h_breaks_balance_only_under_a_shift() -> None:
    from tests.studies import _learner_assessment_longitudinal_cells as cells

    frame = laws.draw("LM", 4000, 3)

    def largest(components: Any) -> float:
        test = dc.balance_test(components)
        return float(np.max(np.abs(test.means / test.std_errors)))

    honest = largest(cells._oracle_balance_components(frame, right_at_a=False))
    mutated = largest(cells._oracle_balance_components(frame, right_at_a=True))
    assert mutated > 20 and honest < 5
    # At a zero shift the true ratio is 1 and the two sides coincide, so the mutation is moot.
    still = frame.copy()
    zero = [
        (name, np.ones(len(still)), columns, rows)
        for name, _, columns, rows in cells._oracle_balance_components(still, right_at_a=True)
    ]
    assert np.max(np.abs(dc.balance_test(zero).means)) < 1e-12


def test_t6_balance_runs_on_each_node() -> None:
    fit = lc_fit_lm("P-rok")
    check = _check(learner_assessment(fit, ("ratio_balance",)), "ratio_balance")
    assert check.status == "ran"
    assert any("t=2" in key for key in check.values)


# ---------------------------------------------------------------------- T7: overfit gap


def test_t7_an_unbounded_in_sample_fit_reports_rc6_and_refits_nothing() -> None:
    frame = uncensored_lc(300, 5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = CausalStudy(frame, design=LongitudinalTreatment(**LC_COLUMNS))
        fit = study.identify(RegimeMean({"always": 1})).estimate(
            **_glms(), cross_fit=False, random_state=1
        )
    check = _check(learner_assessment(fit, ("overfit_gap",)), "overfit_gap")
    assert check.status == "refused" and check.refits == 0
    assert "q_bounds" in check.reading


def test_t7_a_three_cluster_in_sample_fit_asks_for_three_folds() -> None:
    fit = lc_fit("P-ins", n=300)
    data = copy.copy(fit.data)
    object.__setattr__(data, "cluster", np.arange(300) % 3)
    clustered = copy.copy(fit)
    object.__setattr__(clustered, "data", data)
    estimator, _ = ll.gap_estimator(clustered)
    assert estimator.n_folds == 3


# ---------------------------------------------------------------------- T8: drift movement


def test_t8_every_new_entry_is_zero_at_share_one_and_moves_at_one_half() -> None:
    fit = lc_fit("P-ok")
    base = _predictions(fit)
    assert any(key.startswith("log cumulative weight") for key in base)
    same = _predictions(_refit_at(fit, 1.0))
    moved = _predictions(_refit_at(fit, 0.5))
    for key, values in base.items():
        np.testing.assert_array_equal(same[key], values)
        assert np.nanmax(np.abs(moved[key] - values)) > 0, key


# ---------------------------------------------------------------------- T9: swaps


def test_t9_the_pseudo_fallback_follows_a_swapped_outcome_learner() -> None:
    fit = kind("ltmle")
    swapped = KNeighborsRegressor(n_neighbors=5)
    estimator, _ = ll.swapped_estimator(fit, {"outcome": swapped})
    if getattr(fit.estimator, "pseudo_learner", None) is None:
        assert estimator.pseudo_learner is None or estimator.pseudo_learner is swapped
    explicit = LinearRegression()
    estimator, _ = ll.swapped_estimator(fit, {"outcome": swapped, "pseudo": explicit})
    assert estimator.pseudo_learner is explicit


def test_t9_a_pseudo_alternative_on_the_no_covariate_hazard_design_is_refused() -> None:
    fit = kind("ltmle_hazard")
    estimator, _ = ll.swapped_estimator(fit, {"pseudo": LinearRegression()})
    assert ll.preflight(estimator, fit.data) is not None


# ---------------------------------------------------------------------- T10: ladder


@pytest.mark.parametrize("name", ["ltmle", "sdr", "ipsi"])
def test_t10_the_ladder_runs_on_a_longitudinal_fit(name: str) -> None:
    fit = kind(name)
    report = refute(
        fit,
        estimand=next(iter(fit.estimates)),
        tests=("subset",),
        subset_fraction=(0.7, 0.3),
        n_replicates=3,
    )
    assert report.tests[0].passed is None


def test_t10_an_se_at_0_8_moves_rho_by_1_25() -> None:
    from cleverly.validation._readings import subset_reading

    rng = np.random.default_rng(0)
    values = rng.normal(0.0, 0.1, size=40)
    honest = subset_reading(values, std_error=0.1, n=1000, m=700)
    scaled = subset_reading(values, std_error=0.08, n=1000, m=700)
    assert scaled.rho / honest.rho == pytest.approx(1.25, rel=1e-12)


# ---------------------------------------------------------------------- T11: plot and summary


def test_t11_the_panels_draw_and_the_summary_carries_cannot_show() -> None:
    import matplotlib

    matplotlib.use("Agg")
    fit = kind("ltmle")
    assessment = fit.diagnostics.learners(checks=("calibration", "history"))
    figure = assessment.plot()
    assert figure is not None
    text = str(assessment.summary())
    history = _check(assessment, "history")
    assert history.cannot_show == ll.HISTORY_CANNOT_SHOW
    assert "history" in text


def test_t11_the_user_guide_example_runs() -> None:
    frame = laws.draw_lc(500, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        study = CausalStudy(frame, design=LongitudinalTreatment(**laws.lc_columns()))
        fit = study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            n_folds=5,
            q_bounds=laws.LC_Q_BOUNDS,
            random_state=0,
        )
    assessment = fit.diagnostics.learners(checks=("calibration", "history"))
    assert [check.status for check in assessment.checks] == ["ran", "ran"]
    assert not any(getattr(check, "passed", None) for check in assessment.checks)
