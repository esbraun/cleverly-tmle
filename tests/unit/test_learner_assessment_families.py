"""``learners()`` on the families and point mechanisms of X130 Part D.

The numbers refer to the tests of the X130 Part D plan, section 4. The library never reports that a learner passed: a check is flagged, unflagged
(``False``), or carries no flag rule (``None``).
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly._reruns_pending import pending_limits
from cleverly.validation import _learner_families as families
from cleverly.validation._learner_assessment import learner_assessment
from tests.conftest import uncorrected_variance

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")


# ---------------------------------------------------------------------- point fits (1.2.9)


def _g(w: np.ndarray) -> np.ndarray:
    """The true propensity of :func:`_frame`: it needs ``W2**2``, which a GLM cannot fit."""
    return expit(-0.5 + 0.7 * w[:, 0] + 0.8 * w[:, 1] ** 2)


def _frame(n: int, seed: int = 0, *, missing: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 2))
    a = (rng.random(n) < _g(w)).astype(int)
    y = 1.0 + a + w[:, 0] + rng.normal(size=n)
    frame = pd.DataFrame({"W1": w[:, 0], "W2": w[:, 1], "A": a, "Y": y})
    if missing:
        observed = rng.random(n) < expit(1.5 - 0.5 * w[:, 0] + 0.3 * a)
        frame["Y"] = np.where(observed, y, np.nan)
        frame["D"] = observed.astype(int)
    return frame


class _OracleG(ClassifierMixin, BaseEstimator):
    """A classifier whose ``predict_proba`` returns :func:`_g` at the rows it predicts."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _OracleG:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        p = _g(np.asarray(X, dtype=float))
        return np.column_stack([1.0 - p, p])


def _fit(
    frame: pd.DataFrame,
    treatment: Any = None,
    *,
    roles: dict[str, Any] | None = None,
    **options: Any,
) -> Any:
    roles = dict(roles or {})
    if "D" in frame:
        roles["missingness"] = "D"
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), **roles)
    options.setdefault("random_state", 1)
    options.setdefault("q_bounds", (-30.0, 30.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression() if treatment is None else treatment,
                **options,
            )
        )


def test_t4a_point_propensity_reads_the_stored_unbounded_array_and_its_window() -> None:
    frame = _frame(600)
    fit = _fit(frame)
    models = {model.name: model for model in families.point_mechanisms(fit)}
    propensity = models["propensity"]
    assert propensity.omission is None
    # The stored out-of-fold array, both arms, before any bound.
    np.testing.assert_array_equal(propensity.probabilities, fit.nuisance.propensity.values)
    np.testing.assert_array_equal(propensity.labels, frame["A"].to_numpy())
    np.testing.assert_array_equal(propensity.x, fit.data.mechanism_covariates)


def test_t4b_an_oracle_propensity_hands_the_test_the_true_probabilities() -> None:
    # The exact null holds through the extraction: the arrays the test reads are the truth.
    frame = _frame(500, seed=3)
    fit = _fit(frame, treatment=_OracleG())
    model = {m.name: m for m in families.point_mechanisms(fit)}["propensity"]
    truth = _g(frame[["W1", "W2"]].to_numpy())
    np.testing.assert_allclose(model.probabilities[:, 1], truth, rtol=0, atol=1e-12)
    # Mutations: the other level column, or the bounded probability, is not the truth.
    assert np.max(np.abs(model.probabilities[:, 0] - truth)) > 0.1
    bounded = np.clip(truth, 0.1, 0.9)
    assert np.max(np.abs(bounded - truth)) > 0.01


def test_t4a_a_declared_treatment_covariate_subset_is_the_propensity_window() -> None:
    frame = _frame(500, seed=4)
    fit = _fit(frame, roles={"treatment_adjustment": ("W1",)})
    model = {m.name: m for m in families.point_mechanisms(fit)}["propensity"]
    assert model.x is not None and model.x.shape[1] == 1
    np.testing.assert_array_equal(model.x[:, 0], frame["W1"].to_numpy())


def test_t4d_point_witness_flags_a_propensity_missing_a_square() -> None:
    """Nonzero witness: the GLM misses W2**2, which the slope cannot see and the basis of
    (W1, W2) can. The oracle propensity at the same seeds stays mostly unflagged.

    Control: the basis of the GLM's own inputs ``(W1, W2)``, to which its residuals are
    nearly orthogonal, flags it at most 7 times (the 99% binomial bound for 5% at 60 seeds),
    so the detection comes from the missing square, not from the wiring.
    """

    def own_inputs(x: np.ndarray) -> np.ndarray:
        return x

    flagged = oracle = own = 0
    for seed in range(60):
        frame = _frame(1000, seed=100 + seed)
        fit = _fit(frame)
        flagged += bool(learner_assessment(fit, checks=("history",))["history"].flagged)
        control = learner_assessment(fit, checks=("history",), history_basis=own_inputs)
        own += bool(control["history"].flagged)
        check = learner_assessment(_fit(frame, treatment=_OracleG()), checks=("history",))
        oracle += bool(check["history"].flagged)
    assert flagged >= 54
    assert oracle <= 7
    assert own <= 7


def test_t1_point_history_joins_the_defaults_and_names_its_remainder() -> None:
    fit = _fit(_frame(400, seed=5))
    report = learner_assessment(fit, plan_only=True)
    assert "history" in [check.name for check in report.checks]
    ran = learner_assessment(fit, checks=("history",))["history"]
    assert ran.status == "ran" and ran.flagged in (True, None)
    assert families.POINT_HISTORY_REMAINDER in ran.reading
    for word in ("pass", "adequate", "valid"):
        assert word not in ran.reading.lower()
    assert "go unflagged" in ran.cannot_show


def test_t1_point_history_reads_missingness_on_a_and_w() -> None:
    frame = _frame(800, seed=6, missing=True)
    fit = _fit(frame)
    models = {m.name: m for m in families.point_mechanisms(fit)}
    missing = models["missingness"]
    assert missing.omission is None
    np.testing.assert_array_equal(missing.labels, np.isfinite(frame["Y"]).astype(int))
    assert missing.x is not None and missing.x.shape[1] == 3  # (A, W1, W2)
    # The probability at each row's own arm, not one column for every row.
    arm = frame["A"].to_numpy()
    stored = np.asarray(fit.nuisance.missingness)
    np.testing.assert_array_equal(missing.probabilities[:, 1], stored[np.arange(arm.size), arm])
    check = learner_assessment(fit, checks=("history",))["history"]
    assert "Bonferroni over 2 mechanism(s)" in check.reading


def test_r_d12_an_in_sample_point_fit_omits_the_history_test() -> None:
    fit = _fit(_frame(300, seed=7), cross_fit=False)
    assert not families.point_history_applies(fit)
    check = learner_assessment(fit, checks=("history",))["history"]
    assert check.status == "refused" and check.reading == families.IN_SAMPLE_HISTORY


def test_r_d10_a_weighted_point_fit_refuses_the_history_test() -> None:
    frame = _frame(300, seed=8)
    frame["wt"] = np.random.default_rng(0).uniform(0.5, 2.0, size=len(frame))
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"), weights="wt")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                outcome_learner=LinearRegression(),
                treatment_learner=LogisticRegression(),
                q_bounds=(-30.0, 30.0),
                random_state=1,
            )
        )
    assert not families.point_history_applies(fit)
    check = learner_assessment(fit, checks=("history",))["history"]
    assert check.status == "refused" and check.reading == families.WEIGHTED_DESIGN_HISTORY


def test_point_history_basis_full_is_refused_on_a_point_fit() -> None:
    fit = _fit(_frame(300, seed=9))
    with pytest.raises(ValueError, match="history_basis='full'"):
        learner_assessment(fit, checks=("history",), history_basis="full")


def _ctmle(frame: pd.DataFrame, **settings: Any) -> Any:
    from cleverly import CollaborativeTMLEMethod, ModelSpec, Targeting

    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    models = ModelSpec(outcome_learner=LinearRegression(), treatment_learner=LogisticRegression())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(ATE())
            .estimate(
                method=CollaborativeTMLEMethod(
                    models=models, targeting=Targeting(q_bounds=(-30.0, 30.0)), **settings
                ),
                random_state=1,
            )
        )


def test_t4f_ctmle_selected_propensity_is_read_with_numbers_only() -> None:
    frame = _frame(1000, seed=10)
    fit = _ctmle(frame, strategy="greedy")
    check = learner_assessment(fit, checks=("history",))["history"]
    assert check.status == "ran"
    assert families.CTMLE_HISTORY_LINE in check.reading
    # No flag rule holds for it: flagged is None, and no adjusted p-value is reported.
    assert check.flagged is None
    assert "history_adjusted[propensity]" not in check.values
    assert "history_null_mean[propensity]" in check.values
    # Mutation control: read as an ordinary mechanism, the same arrays would flag on this law
    # (the selection's working model misses W2**2), so dropping the rule changes the reading.
    models = families.point_mechanisms(fit)
    ordinary = families.run_history(
        models,
        cluster=None,
        seed=0,
        plan_only=False,
        basis=None,
        measured="",
        would_show="",
        cannot_show="",
        unit="mechanism",
    )
    assert ordinary.flagged is True


# ---------------------------------------------------------------------- effect curves (1.2.4)


def _curve_fits() -> tuple[Any, Any]:
    from cleverly import ConditionalContrast
    from cleverly.bases import Linear, Modifiers

    rng = np.random.default_rng(5)
    n = 400
    w = rng.normal(size=n)
    a = rng.binomial(1, expit(0.4 * w))
    y = rng.binomial(1, expit(-0.3 + 0.5 * w + a * (0.4 + 0.5 * w)))
    frame = pd.DataFrame({"Y": y, "A": a, "W": w})
    design = PointTreatment(outcome="Y", treatment="A", adjustment=("W",))
    learners = {
        "outcome_learner": LogisticRegression(),
        "treatment_learner": LogisticRegression(),
        "random_state": 0,
    }
    contrast = ConditionalContrast(Modifiers(["W"]), model=Linear(["W"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        projection = CausalStudy(frame, design=design).identify(contrast).estimate(**learners)
        ep = CausalStudy(frame, design=design).identify(contrast).estimate(method="ep", **learners)
    return projection, ep


@pytest.fixture(scope="module")
def curve_fits() -> tuple[Any, Any]:
    return _curve_fits()


def test_t6_a_projection_curve_reads_its_producing_fit_cell_for_cell(curve_fits: Any) -> None:
    projection, _ = curve_fits
    curve = projection.effect_curve()
    routed = curve.diagnostics.learners(checks=("calibration", "history"), random_state=3)
    direct = projection.diagnostics.learners(
        checks=("calibration", "history"), estimand="cate_projection[W]", random_state=3
    )
    # The first non-intercept coefficient is the default, and every check matches.
    assert routed.estimand == "cate_projection[W]"
    assert routed.checks == direct.checks
    assert routed.route == families.PROJECTION_CURVE_LINE.format(name="cate_projection[W]")
    assert direct.route is None
    assert routed.summary().notes[0].text.startswith("These checks read coefficient")


def test_t6_a_cde_curve_reads_its_producing_fit() -> None:
    """A controlled direct effect curve routes ``learners()`` to its producing fit.

    Every other row of its facade keeps the CDE refusal: they build the total effect's
    pseudo-outcome, which ``learners()`` never builds.
    """
    from cleverly.effect_modification import CDE_CURVE_TOOLS_REFUSAL
    from tests.unit._capability_sweep_support import KINDS

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        projection = KINDS["projection+intermediate"].build()
    curve = projection.effect_curve()
    rows = {row.operation: row for row in curve.diagnostics.capabilities}
    assert rows["learners"].available
    assert rows["calibration"].refusal == CDE_CURVE_TOOLS_REFUSAL
    routed = curve.diagnostics.learners(checks=("calibration", "overfit_gap"), random_state=3)
    direct = projection.diagnostics.learners(
        checks=("calibration", "overfit_gap"), estimand=routed.estimand, random_state=3
    )
    assert routed.checks == direct.checks
    assert routed.route == families.PROJECTION_CURVE_LINE.format(name=routed.estimand)
    assert "intermediate" in direct.checks[1].reading


def test_t6_an_ep_curve_reads_its_nuisance_fit(curve_fits: Any) -> None:
    _, ep = curve_fits
    routed = ep.diagnostics.learners(checks=("calibration",), random_state=3)
    nuisance_fit = ep.fit.nuisance_fit
    direct = nuisance_fit.diagnostics.learners(
        checks=("calibration",), estimand=routed.estimand, random_state=3
    )
    assert routed.checks == direct.checks
    assert routed.route == families.EP_CURVE_LINE
    # Mutation control: the producing EPFit is not what the checks read.
    assert families.curve_route(ep)[0] is nuisance_fit


def test_r_d5_a_curve_with_no_producing_fit_refuses(curve_fits: Any) -> None:
    import dataclasses

    from cleverly.exceptions import CapabilityError, RefusalReason
    from cleverly.validation._learner_refusals import learner_tools_refusal

    projection, _ = curve_fits
    bare = dataclasses.replace(projection.effect_curve(), fit=None)
    refusal = learner_tools_refusal(bare, "learners()")
    assert refusal is not None and refusal.reason is RefusalReason.IMPLEMENTATION_GAP
    assert refusal.message().startswith(
        "learners() refuses this curve: it keeps no producing fit, and the learner tools read "
        "the fit's nuisances."
    )
    with pytest.raises(CapabilityError, match="keeps no producing fit"):
        learner_assessment(bare)


# ---------------------------------------------------------------------- stratified thinning (2.4)


def test_t3_stratified_rule_floors_nests_and_keeps_every_two_psu_stratum_at_half() -> None:
    from cleverly.learners._training_share import (
        realized_deviation,
        share_preflight,
        stratified_kept,
    )

    strata = np.repeat(np.arange(12), 2)  # a BRR design: 12 strata of 2 PSUs
    keys = np.random.default_rng(4).random(strata.size)
    half = stratified_kept(keys, strata, 0.5)
    # Share 1/2 keeps exactly one PSU of each stratum.
    np.testing.assert_array_equal(np.bincount(strata[half]), np.ones(12, dtype=int))
    # Share 1/4 keeps floor(0.5) = 0 PSUs per stratum, so the preflight omits it.
    assert not stratified_kept(keys, strata, 0.25).any()
    omission = share_preflight(0.25, strata, unit="PSU")
    assert omission is not None and omission.startswith("share 1/4 keeps too few PSUs")
    assert "2-PSU stratum" in omission and "strata 0 to 11" in omission
    assert share_preflight(0.5, strata, unit="PSU") is None
    # Mutation: half-up rounding would keep one PSU of each stratum at share 1/4.
    assert sum(int(np.floor(0.25 * 2 + 0.5)) for _ in range(12)) == 12
    # Mutation: global Bernoulli keys at share 1/2 empty some stratum on this witness.
    bernoulli = keys < 0.5
    assert (np.bincount(strata[bernoulli], minlength=12) == 0).any()
    # Nested: a smaller share's set lies inside a larger one's.
    uneven = np.repeat(np.arange(3), (10, 7, 23))
    k = np.random.default_rng(1).random(uneven.size)
    quarter, half_u = stratified_kept(k, uneven, 0.25), stratified_kept(k, uneven, 0.5)
    assert not (quarter & ~half_u).any()
    np.testing.assert_array_equal(np.bincount(uneven[half_u]), [5, 3, 11])
    assert realized_deviation(uneven, 0.5) == pytest.approx(0.5 - 3 / 7)


def test_t3_a_stratified_share_wrapper_trains_on_the_global_kept_units() -> None:
    from cleverly.learners._training_share import _TrainingShare, stratified_kept

    n = 40
    strata = np.repeat([0, 1], (30, 10))
    x = np.arange(n, dtype=float).reshape(-1, 1)
    y = (np.arange(n) % 2).astype(float)
    share = _TrainingShare(LogisticRegression(), share=0.5, seed=7, unit_strata=strata)
    rows = np.arange(5, 40)  # one fold's training rows
    share.fit(x[rows], y[rows], units=rows)
    kept = stratified_kept(np.random.default_rng(7).random(n), strata, 0.5)
    # The fit trains on the global kept set intersected with its rows, padding aside.
    assert share.padded_units_ == ()
    assert share.n_trained_ == int(kept[rows].sum())


# ---------------------------------------------------------------------- mediation (1.2.1)


def _law_s() -> Any:
    from tests.studies import _mediation_static_law as law

    return law


@pytest.fixture(scope="module")
def mediation_fit() -> Any:
    law = _law_s()
    s = law.LAWS["S"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return law.fit(s, s.draw(600, 123), "truth", seed=7)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_mediation_refit_checks_run_end_to_end(monkeypatch: pytest.MonkeyPatch) -> None:
    """The gap, drift, swaps and ladder run through ``learners()`` on law S.

    The swaps take one main-terms GLM in every role, so the call is quick; the default set
    (which adds the default library) is read on a plan in
    ``test_mediation_default_swaps_add_the_default_library``.
    """
    from cleverly.learners import GLM
    from cleverly.validation import _learner_assessment as assessment
    from cleverly.validation import _subsample_ladder

    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 2)
    monkeypatch.setattr(assessment, "DRIFT_MAX_DRAWS", 5)
    law = _law_s()
    s = law.LAWS["S"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = law.fit(s, s.draw(500, 11), "truth", seed=3)
    report = learner_assessment(
        fit,
        checks=("overfit_gap", "drift", "swaps", "subsample"),
        alternatives={"GLM": GLM()},
        random_state=0,
    )
    by = {check.name: check for check in report.checks}
    for name in ("overfit_gap", "drift", "swaps", "subsample"):
        assert by[name].status == "ran", (name, by[name].reading)
        assert by[name].cannot_show, name
    assert "GLM: shift" in by["swaps"].reading
    assert by["swaps"].refits == 2 * assessment.SWAP_SEEDS
    assert by["subsample"].flagged is None
    assert families.LADDER_NOT_MEASURED in by["subsample"].reading


def test_mediation_default_swaps_add_the_default_library(mediation_fit: Any) -> None:
    """X179-F1: the default set is the main-terms GLM and the default library, each priced."""
    planned = learner_assessment(mediation_fit, checks=("swaps",), plan_only=True)
    assert "(GLM, default library)" in planned["swaps"].reading
    assert planned["swaps"].values["default_library_fits"] > 0


def test_t2_mediation_refit_and_share_one_reproduce_the_fit(mediation_fit: Any) -> None:
    from cleverly.validation._learner_assessment import (
        _frozen_options,
        _refit,
        _shared_estimator,
    )

    fit = mediation_fit
    again = fit.estimator.refit(fit.data, frozen_folds=fit.nuisance.folds)
    shared = _refit(
        fit, _shared_estimator(fit, 1.0, 5), seed=7, options=_frozen_options(fit), replicate=0
    )
    for name in fit.estimates:
        for other in (again, shared):
            assert abs(other[name].psi - fit[name].psi) <= 1e-12
            assert abs(other[name].plugin_std_error - fit[name].plugin_std_error) <= 1e-12


def test_t2_every_mediation_role_is_wrapped_once(mediation_fit: Any) -> None:
    from cleverly.learners._training_share import _TrainingShare
    from cleverly.validation._learner_assessment import _shared_estimator

    shared = _shared_estimator(mediation_fit, 0.5, 5)
    for attr, _ in families.MEDIATION_ROLES:
        wrapper = getattr(shared, attr)
        assert isinstance(wrapper, _TrainingShare)
        assert not isinstance(wrapper.learner, _TrainingShare)
        assert wrapper.unit_strata is not None
    # An unset mediated_* learner's fallback is resolved and wrapped in its own role's
    # wrapper: the mutation leaving the attribute None fails the isinstance check above.


def test_t3_mediation_share_fits_train_on_one_global_kept_set(
    mediation_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.learners._training_share import _TrainingShare, stratified_kept
    from cleverly.validation._learner_assessment import _shared_estimator

    seen: list[tuple[np.ndarray, int]] = []
    original = _TrainingShare.fit

    def recording(
        self: Any, X: Any, y: Any, sample_weight: Any = None, groups: Any = None, units: Any = None
    ) -> Any:
        assert units is not None, "a mediation fit site did not pass units"
        out = original(self, X, y, sample_weight, groups, units)
        seen.append((np.asarray(units), out.n_trained_))
        return out

    monkeypatch.setattr(_TrainingShare, "fit", recording)
    fit = mediation_fit
    estimator = _shared_estimator(fit, 0.5, 11)
    estimator.refit(fit.data, frozen_folds=fit.nuisance.folds)
    kept = stratified_kept(np.random.default_rng(11).random(fit.data.n), np.zeros(fit.data.n), 0.5)
    assert len(seen) > 20
    for units, trained in seen:
        # Each fit trains on the global kept rows inside its own training rows (padding of a
        # missing class aside, which these balanced targets never need).
        assert trained == int(kept[units].sum())


def test_t4_mediation_mechanisms_read_the_unbounded_view_and_their_windows(
    mediation_fit: Any,
) -> None:
    fit = mediation_fit
    models = {model.name: model for model in families.mediation_mechanisms(fit)}
    assert set(models) == {"g", "h", "q", "r"}
    view = fit.nuisance.oof
    np.testing.assert_array_equal(models["g"].probabilities, view.g)
    np.testing.assert_array_equal(models["h"].probabilities, view.h)
    a = np.asarray(fit.data.treatment, dtype=int)
    np.testing.assert_array_equal(models["r"].probabilities[:, 1], view.r[np.arange(a.size), a])
    p, m = fit.data.covariates.shape[1], np.asarray(fit.data.mediators).reshape(a.size, -1).shape[1]
    # g on W, h on (M, W) (not (Z, M, W)), q on (A, W), r on (A, M, W).
    assert models["g"].x.shape[1] == p
    assert models["h"].x.shape[1] == m + p
    assert models["q"].x.shape[1] == 1 + p
    assert models["r"].x.shape[1] == 1 + m + p
    # The view is unbounded: some g lies below the targeting's bound on this law.
    assert float(np.min(view.g)) < fit.targeting.bound or float(np.max(view.g)) <= 1.0


def test_t4c_mediation_witness_h_without_m1_is_flagged() -> None:
    """The h fitted without M1 is flagged on at least 0.9 of 60 seeds; the correct h rarely is.

    At n = 1000 the witness was flagged on 45 of 60 seeds, so the test draws n = 2000.

    Control: the basis of the wrong h's own inputs ``(M2, W)``, to which its residuals are
    nearly orthogonal, flags it at most 7 times (the 99% binomial bound for 5% at 60 seeds),
    so the detection comes from the missing M1, not from the wiring.
    """
    law = _law_s()
    s = law.LAWS["S"]

    def own_inputs(x: np.ndarray) -> np.ndarray:
        # h's window is (M1, M2, W1, ..., Wp); the other windows pass through.
        return x[:, 1:] if x.shape[1] == h_width else x

    flagged = correct = own = 0
    h_width = 0
    for seed in range(60):
        frame = s.draw(2000, 9_100 + seed)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            wrong = law.fit(s, frame, "h2", seed=seed)
            right = law.fit(s, frame, "truth", seed=seed)
        h_width = {m.name: m for m in families.mediation_mechanisms(wrong)}["h"].x.shape[1]
        check = learner_assessment(wrong, checks=("history",))["history"]
        # The flag is on h itself: its adjusted p-value is at or below the family level.
        flagged += check.values["history_adjusted[h]"] <= 0.05
        correct += bool(learner_assessment(right, checks=("history",))["history"].flagged)
        control = learner_assessment(wrong, checks=("history",), history_basis=own_inputs)
        own += control["history"].values["history_adjusted[h]"] <= 0.05
    assert flagged >= 54
    assert correct <= 7
    assert own <= 7


def _incremental_mediation(n: int = 2000) -> Any:
    from cleverly.data.mediation_data import MediationData
    from cleverly.estimators.mediation import MediationTMLE
    from cleverly.interventions import Incremental
    from cleverly.learners import GLM
    from tests import discrete_law_mediation as law_module

    frame = law_module.draw().frame().sample(n, random_state=0).reset_index(drop=True)
    data = MediationData.from_design(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W"],
        mediators=["M1", "M2"],
        confounder="Z",
    )
    roles = {attr: GLM() for attr, _ in families.MEDIATION_ROLES}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return MediationTMLE(
            functional="incremental",
            interventions=(Incremental(2.0),),
            cross_fit=True,
            n_folds=3,
            random_state=0,
            **roles,
        ).fit(data)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t1_incremental_mediation_reads_de_ipsi_and_refits_its_pseudo_regressions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An incremental fit: the default ``de_ipsi``, the pseudo omission, its own remainder,
    and a share-1 refit through the incremental pseudo-regressions that repeats the fit."""
    from cleverly.validation import _learner_assessment as assessment
    from cleverly.validation import _subsample_ladder

    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 2)
    monkeypatch.setattr(assessment, "DRIFT_MAX_DRAWS", assessment.DRIFT_START_DRAWS)
    fit = _incremental_mediation()
    report = learner_assessment(
        fit, checks=("calibration", "history", "overfit_gap", "drift"), random_state=0
    )
    assert report.estimand.startswith("de_ipsi[")
    by = {check.name: check for check in report.checks}
    assert families.INCREMENTAL_PSEUDO_OMISSION in by["calibration"].reading
    for check in by.values():
        assert check.status == "ran", (check.name, check.reading)
        if check.name != "history":  # the history test states its own remainder
            assert check.reading.endswith(families.FAMILY_REMAINDERS["incremental mediation"])
    shared = assessment._refit(
        fit,
        assessment._shared_estimator(fit, 1.0, 5),
        seed=0,
        options=assessment._frozen_options(fit),
        replicate=0,
    )
    for name in fit.estimates:
        assert abs(shared[name].psi - fit[name].psi) <= 1e-12, name
        assert abs(shared[name].plugin_std_error - fit[name].plugin_std_error) <= 1e-12, name
    # Mutation control: half the units moves the estimate.
    half = assessment._refit(
        fit,
        assessment._shared_estimator(fit, 0.5, 5),
        seed=0,
        options=assessment._frozen_options(fit),
        replicate=0,
    )
    assert abs(half[report.estimand].psi - fit[report.estimand].psi) > 1e-6


def test_t5_pseudo_slopes_read_the_stored_target_and_join_the_family(mediation_fit: Any) -> None:
    fit = mediation_fit
    reports, lines = families.mediation_pseudo_reports(fit)
    names = [report.name for report in reports]
    assert names[:2] == ["pseudo u[0]", "pseudo u[1]"]
    assert sum(name.startswith("pseudo v[") for name in names) == 3
    assert not lines
    # Mutation control: the stored target is not the regression's own prediction.
    target, predicted = fit.targeting.v_target, fit.targeting.v_observed
    assert target is not None and predicted is not None
    assert float(np.max(np.abs(target - predicted))) > 1e-3
    check = learner_assessment(fit, checks=("calibration",))["calibration"]
    # Ten slopes (five models and five pseudo-regressions) and, since X132 Part C, the eight
    # inverse-weight members, in one family.
    assert "pseudo v[" in check.reading and "18 tested model(s)" in check.reading
    assert check.values["family_size"] == 18.0
    assert check.flagged in (True, None)


def test_r_d12_in_sample_mediation_omits_history_and_tested_pseudo_slopes() -> None:
    law = _law_s()
    s = law.LAWS["S"]
    frame = s.draw(400, 5)
    estimator = law.engine(s, "truth", seed=3)
    estimator.cross_fit = False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = estimator.fit(law.mediation_data(s, frame))
    assert not families.mediation_history_applies(fit)
    check = learner_assessment(fit, checks=("history", "calibration"))
    assert check["history"].reading == families.IN_SAMPLE_HISTORY
    assert families.mediation_pseudo_reports(fit) == ([], [])
    assert check["calibration"].flagged is None


def test_t1_mediation_runs_with_the_first_effect_and_plans_history(mediation_fit: Any) -> None:
    report = learner_assessment(mediation_fit, plan_only=True)
    assert report.estimand == "ide"
    assert [c.name for c in report.checks] == [
        "calibration",
        "overfit_gap",
        "drift",
        "swaps",
        "history",
    ]
    ladder = learner_assessment(mediation_fit, checks=("subsample",), plan_only=True)
    assert ladder["subsample"].refits == 120


# ---------------------------------------------------------------------- continuous survival (1.2.2)


class _OracleCS(ClassifierMixin, BaseEstimator):
    """Law CS's true propensity ``expit(X1 - X2 + X3)`` on the baseline ``(X1, ..., X4)``."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _OracleCS:
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        p = expit(x[:, 0] - x[:, 1] + x[:, 2])
        return np.column_stack([1.0 - p, p])


def _cs_fit(n: int = 500, seed: int = 5, treatment: Any = None, **options: Any) -> Any:
    from cleverly.survival import ContinuousSurvivalTMLE
    from cleverly.survival.cox import CoxHazard
    from tests.studies import continuous_survival_law as law

    settings = {
        "cross_fit": True,
        "n_folds": 5,
        "learner_folds": 3,
        "simultaneous": False,
        "random_state": 0,
        "hazard_library": (CoxHazard("interaction"),),
        "censoring_library": (CoxHazard("main"),),
        "treatment_learner": (
            LogisticRegression(C=np.inf, max_iter=2000) if treatment is None else treatment
        ),
    }
    settings.update(options)
    estimator = ContinuousSurvivalTMLE(
        law.TIMES, arms=law.ARMS, reference=law.REFERENCE, causes=law.CAUSES, **settings
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            law.sample(n, seed),
            time="time",
            event="event",
            treatment="Z",
            baseline=list(law.BASELINE),
        )


@pytest.fixture(scope="module")
def cs_fit() -> Any:
    return _cs_fit()


def test_t1_continuous_survival_runs_with_the_first_risk_difference(cs_fit: Any) -> None:
    report = learner_assessment(cs_fit, plan_only=True)
    assert report.estimand.startswith("ate_regimen[treated vs control, cause1 @ t=0.46")
    assert [c.name for c in report.checks][-1] == "history"
    ran = learner_assessment(cs_fit, checks=("calibration", "history", "overfit_gap"))
    assert families.CS_HAZARD_OMISSION in ran["calibration"].reading
    assert families.CS_REMAINDER in ran["history"].reading
    # R-D6: a cross-fitted fit with a user treatment learner refuses the in-sample refit.
    assert ran["overfit_gap"].status == "refused"
    from cleverly.survival.engine import treatment_learner_refusal

    refusal = treatment_learner_refusal(object(), cross_fit=False)
    assert refusal is not None
    assert ran["overfit_gap"].reading == families.CS_GAP_LEAD + refusal.refusal.condition
    assert ran["overfit_gap"].refits == 0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_continuous_survival_drift_and_swaps_run_end_to_end(
    cs_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Drift names the selections rerun on thinned units; the default swaps run."""
    from cleverly.validation import _learner_assessment as assessment

    monkeypatch.setattr(assessment, "DRIFT_MAX_DRAWS", assessment.DRIFT_START_DRAWS)
    ran = learner_assessment(cs_fit, checks=("drift", "swaps"), random_state=0)
    assert ran["drift"].status == "ran", ran["drift"].reading
    assert families.CS_DRIFT_SELECTION_LINE in ran["drift"].detail
    assert ran["swaps"].status == "ran", ran["swaps"].reading
    assert "main-terms: shift" in ran["swaps"].reading
    # X179-F1: no flexible hazard learner exists to swap in, and the reading says so.
    assert families.CS_NO_FLEXIBLE_HAZARD in ran["swaps"].reading
    assert families.CS_NO_FLEXIBLE_HAZARD in ran["swaps"].cannot_show


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t1_r_d11_default_propensity_selection_is_named() -> None:
    """R-D11: with no treatment learner the default selection is read as the learner."""
    result = _cs_fit(400, treatment=None, treatment_learner=None)
    assert result.record.propensity is not None
    ran = learner_assessment(result, checks=("calibration", "history", "overfit_gap"))
    line = families.cs_selection_line(result)
    assert line.startswith("The default propensity selection chose")
    assert line in ran["history"].reading
    # No user treatment learner: the in-sample refit is not refused.
    assert ran["overfit_gap"].status == "ran", ran["overfit_gap"].reading


def test_t2_continuous_survival_share_one_reproduces_the_fit(cs_fit: Any) -> None:
    from cleverly.validation._learner_assessment import (
        _frozen_options,
        _refit,
        _shared_estimator,
    )

    seed = int(cs_fit.estimator.random_state)
    shared = _refit(
        cs_fit,
        _shared_estimator(cs_fit, 1.0, 3),
        seed=seed,
        options=_frozen_options(cs_fit),
        replicate=0,
    )
    for name in cs_fit.estimates:
        assert abs(shared[name].psi - cs_fit[name].psi) <= 1e-12
        assert abs(shared[name].plugin_std_error - cs_fit[name].plugin_std_error) <= 1e-12


def test_t3_continuous_survival_fits_and_selection_folds_use_the_kept_units(
    cs_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from cleverly.survival import engine
    from cleverly.validation._learner_assessment import (
        _frozen_options,
        _refit,
        _shared_estimator,
    )

    calls: list[tuple[np.ndarray, np.ndarray]] = []
    original = engine._fit_propensity

    def recording(
        learner: Any, L: Any, A: Any, train: Any, predict: Any, folds: Any, rs: Any
    ) -> Any:
        calls.append((np.asarray(train).copy(), np.asarray(folds).copy()))
        return original(learner, L, A, train, predict, folds, rs)

    monkeypatch.setattr(engine, "_fit_propensity", recording)
    estimator = _shared_estimator(cs_fit, 0.5, 9)
    kept = np.asarray(estimator._training_units)
    assert kept.sum() == cs_fit.n // 2
    _refit(cs_fit, estimator, seed=0, options=_frozen_options(cs_fit), replicate=0)
    assert len(calls) == 5
    for train, inner in calls:
        assert not (train & ~kept).any()
        # The selection's inner labels cover the kept training units only (a mutation drawing
        # them on every unit would hold the full training count).
        assert inner.size == int(train.sum())


def test_t4b_an_oracle_cs_propensity_hands_the_test_the_true_probabilities() -> None:
    from tests.studies import continuous_survival_law as law

    fit = _cs_fit(n=400, seed=8, treatment=_OracleCS())
    frame = law.sample(400, 8)
    truth = expit(frame["X1"] - frame["X2"] + frame["X3"]).to_numpy()
    np.testing.assert_allclose(fit.record.p1, truth, rtol=0, atol=1e-12)
    check = learner_assessment(fit, checks=("history",))["history"]
    assert check.status == "ran"


def test_t4d_cs_witness_propensity_without_x3_is_flagged() -> None:
    """The propensity fitted on (X1, X2) is flagged on at least 0.9 of the seeds; the oracle
    rarely is.

    Control: the basis of the witness's own inputs ``(X1, X2)`` flags it at most 4 times (the
    99.7% binomial bound for 5% at 20 seeds). Twenty seeds, not 60, keep the fast tier's time
    (each seed fits the survival engine twice); the study measures the rates.
    """
    from sklearn.compose import ColumnTransformer
    from sklearn.pipeline import make_pipeline

    def own_inputs(x: np.ndarray) -> np.ndarray:
        return x[:, :2]

    flagged = oracle = own = 0
    for seed in range(20):
        reduced = ColumnTransformer([("keep", "passthrough", [0, 1])])
        learner = make_pipeline(reduced, LogisticRegression(C=np.inf, max_iter=2000))
        fit = _cs_fit(n=1000, seed=600 + seed, treatment=learner)
        flagged += bool(learner_assessment(fit, checks=("history",))["history"].flagged)
        control = learner_assessment(fit, checks=("history",), history_basis=own_inputs)
        own += bool(control["history"].flagged)
        truth = _cs_fit(n=1000, seed=600 + seed, treatment=_OracleCS())
        oracle += bool(learner_assessment(truth, checks=("history",))["history"].flagged)
    assert flagged >= 18
    assert oracle <= 4
    assert own <= 4


def test_t9_continuous_survival_ladder_gives_no_verdict(
    cs_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    planned = learner_assessment(cs_fit, checks=("subsample",), plan_only=True)
    assert planned["subsample"].refits == 120
    from cleverly.validation import _subsample_ladder
    from cleverly.validation._learner_assessment import _subsample_planned

    # Six refits per rung keep the fast tier fast; the reading's rule does not depend on R.
    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 6)
    check = families.cs_ladder_check(
        _cs_fit(n=300, seed=11),
        families.cs_default_estimand(cs_fit),
        3,
        False,
        planned=_subsample_planned,
    )
    assert check.flagged is None
    assert families.CS_LADDER_LINE in check.reading
    assert "0.076 to 0.093" in check.reading
    # While the refutation study's rerun is pending, the reading says so after the line it quotes.
    for limit in pending_limits(("refuter-calibration-continuous-survival",)):
        assert check.reading.index(limit) > check.reading.index(families.CS_LADDER_LINE)


# ------------------------------------------------------------ continuous longitudinal (1.2.8)


@pytest.fixture(scope="module")
def cl_fit() -> Any:
    from cleverly.survival import CoxHazard
    from cleverly.survival.longitudinal import ContinuousLongitudinalTMLE
    from tests.unit._continuous_longitudinal_support import CT_COLUMNS, simulate_ct

    libraries = {
        key: [CoxHazard("main")] for key in ("hazard_library", "visit_library", "censoring_library")
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ContinuousLongitudinalTMLE(
            [10.0, 20.0],
            regimens={"always": 1, "never": 0},
            reference="never",
            cross_fit=True,
            random_state=0,
            treatment_learner=LogisticRegression(),
            **libraries,
        ).fit(simulate_ct(200, 1), **CT_COLUMNS)


def _with_rows(result: Any, **changes: Any) -> Any:
    """A shallow copy of ``result`` whose record carries changed treatment rows."""
    import copy
    from dataclasses import replace

    rows = replace(result.record.treatment_rows, **changes)
    out = copy.copy(result)
    object.__setattr__(out, "record", replace(result.record, treatment_rows=rows))
    return out


@pytest.mark.xdist_group("learner_families_cl")
def test_cl_storage_keeps_every_decision_row_out_of_fold(cl_fit: Any) -> None:
    """3.6: one row per decision visit, its coded treatment, its outer fold and ``TX``."""
    rows = cl_fit.record.treatment_rows
    assert rows.p1.shape == rows.treatment.shape == rows.unit.shape == rows.visit.shape
    assert rows.window.shape == (rows.p1.size, 7)
    assert np.all((rows.p1 > 0.0) & (rows.p1 < 1.0))
    # The window's previous-treatment column holds the midpoint filler at the first visit, the
    # visit-index column is the row's visit, and the last column is the first-visit indicator
    # (X171-F7).
    from cleverly.survival._longitudinal_nuisance import NO_PREVIOUS

    np.testing.assert_array_equal(rows.window[:, 4], rows.visit)
    assert np.all(rows.window[rows.visit == 0, 3] == NO_PREVIOUS)
    np.testing.assert_array_equal(rows.window[:, 6], (rows.visit == 0).astype(float))
    # Every unit decides at visit 0; a unit's rows come from one model, never its own fold's
    # training fit: two units in the same fold share the index, and the five folds all occur.
    assert np.unique(rows.unit[rows.visit == 0]).size == 200
    per_unit = {u: set(rows.fold[rows.unit == u]) for u in np.unique(rows.unit)}
    assert all(len(f) == 1 for f in per_unit.values())
    assert np.unique(rows.fold).size == cl_fit.record.n_folds


@pytest.mark.xdist_group("learner_families_cl")
def test_cl_learners_reads_calibration_and_history_and_refuses_refits(cl_fit: Any) -> None:
    """T1 (1.2.8, R-D2): the facade runs; refit checks refuse with X105 (d)."""
    report = cl_fit.diagnostics.learners(checks="all", random_state=3)
    by = {check.name: check for check in report.checks}
    assert by["calibration"].status == "ran"
    assert families.CL_INTENSITY_OMISSION in by["calibration"].reading
    assert by["history"].status == "ran"
    assert "treatment at visit 0" in by["history"].reading
    for name in ("overfit_gap", "drift", "swaps", "subsample"):
        assert by[name].status == "refused"
        assert by[name].reading == families.CL_REFIT_REFUSAL
    assert all(check.flagged is not True for check in report.checks if check.status != "ran")
    assert "passed" not in str(report.summary()).lower()


@pytest.mark.xdist_group("learner_families_cl")
def test_cl_mutated_probabilities_are_flagged(cl_fit: Any) -> None:
    """Mutation controls: sharpened probabilities flag calibration, detached ones history."""
    from scipy.special import logit

    rows = cl_fit.record.treatment_rows
    # Three times the fitted log-odds: a slope near 1/3, inside (0, 1).
    sharpened = _with_rows(cl_fit, p1=expit(3.0 * logit(rows.p1)))
    check = learner_assessment(sharpened, checks=("calibration",), random_state=1).checks[0]
    assert check.flagged is True
    honest = learner_assessment(cl_fit, checks=("calibration",), random_state=1).checks[0]
    assert (
        check.values["treatment at the visits_slope"]
        < honest.values["treatment at the visits_slope"]
    )
    # Probabilities shuffled across rows: the label depends on L, which the window carries.
    shuffled = _with_rows(cl_fit, p1=np.random.default_rng(0).permutation(rows.p1))
    history = learner_assessment(shuffled, checks=("history",), random_state=1).checks[0]
    assert history.flagged is True


@pytest.mark.xdist_group("learner_families_cl")
def test_cl_small_visits_are_omitted(cl_fit: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    """A visit with fewer rows than the floor is skipped with an omission."""
    counts = np.bincount(cl_fit.record.treatment_rows.visit)
    floor = int(counts.min()) + 1
    monkeypatch.setattr(families, "CL_MIN_VISIT_ROWS", floor)
    models = families.cl_visit_models(cl_fit)
    omitted = [model for model in models if model.omission is not None]
    assert omitted and all("fewer than" in str(model.omission) for model in omitted)
    assert len(models) == counts.size


@pytest.mark.xdist_group("learner_families_cl")
def test_cl_in_sample_record_omits_history(cl_fit: Any) -> None:
    """R-D12: without cross-fitting the history test has no null."""
    import copy
    from dataclasses import replace

    in_sample = copy.copy(cl_fit)
    object.__setattr__(in_sample, "record", replace(cl_fit.record, cross_fitted=False))
    check = learner_assessment(in_sample, checks=("history",), random_state=0).checks[0]
    assert check.status == "refused"
    assert check.reading == families.IN_SAMPLE_HISTORY


@pytest.mark.xdist_group("learner_families_cl")
def test_t10_cl_rows_survive_save_and_load(cl_fit: Any, tmp_path: Any) -> None:
    """T10: the stored rows round-trip through ``save`` and ``load``."""
    import cleverly

    path = cl_fit.save(tmp_path / "cl")
    loaded = cleverly.load(path)
    np.testing.assert_array_equal(loaded.record.treatment_rows.p1, cl_fit.record.treatment_rows.p1)
    before = learner_assessment(cl_fit, checks=("calibration",), random_state=0)
    after = learner_assessment(loaded, checks=("calibration",), random_state=0)
    assert after.checks[0].reading == before.checks[0].reading


# ------------------------------------------------------------------------- blip (1.2.3)


def _blip(
    n: int = 300,
    n_folds: int = 2,
    *,
    clusters: int = 0,
    censored: bool = False,
    treatment_learner: Any = None,
) -> Any:
    from cleverly.datasets import make_longitudinal
    from cleverly.learners import GLM
    from cleverly.longitudinal import BlipProjection

    frame, _ = make_longitudinal(n=n, seed=0, censoring=censored)
    extra: dict[str, Any] = {}
    if clusters:
        frame = frame.assign(site=np.arange(n) % clusters)
        extra["id"] = "site"
    if censored:
        extra["censoring"] = ["C1", "C2"]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return BlipProjection(
            features={2: ["L2"]},
            outcome_learner=GLM(family="binomial"),
            treatment_learner=(
                GLM(family="binomial") if treatment_learner is None else treatment_learner
            ),
            censoring_learner=GLM(family="binomial"),
            n_folds=n_folds,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            **extra,
        )


@pytest.fixture(scope="module")
def blip_fit() -> Any:
    # Large enough that a half-share refit fits every node cell's GLM.
    return _blip(1000)


def test_t1_blip_reads_every_node_in_one_family(blip_fit: Any) -> None:
    """1.2.3: calibration and history read each node fit, names prefixed by the node."""
    report = blip_fit.diagnostics.learners(checks=("calibration", "history"), random_state=0)
    by = {check.name: check for check in report.checks}
    assert by["calibration"].status == "ran"
    assert "node 1: " in by["calibration"].reading and "node 2: " in by["calibration"].reading
    assert by["history"].status == "ran"
    assert "node 1: treatment[t=1]" in by["history"].reading
    assert by["history"].flagged in (True, None)
    assert report.estimand == next(iter(blip_fit))
    # X132 Part B: each node fit's inverse-weight members join the slopes in one family.
    from cleverly.validation import inverse_weight_calibration

    reading = inverse_weight_calibration(blip_fit)
    slopes, _, _ = families.blip_calibration_reports(blip_fit)
    tested = sum(test.tested for test in reading.tests)
    assert reading.family_size == len(slopes) + tested
    assert by["calibration"].values["family_size"] == reading.family_size
    assert {test.name.split(":")[0] for test in reading.tests} == {"node 1", "node 2"}
    assert "node 2: treatment[1] arm 1" in by["calibration"].reading


def test_t1_censored_blip_tests_the_retention_as_members() -> None:
    """Censoring before a node: each node's censoring model is tested; the pre-node retention
    is tested as inverse-weight members by the calibration check (X132 Part B) and named as
    untested by the history check, with how its error enters the projection."""
    from cleverly.validation import _learner_longitudinal as longitudinal
    from cleverly.validation import _weight_longitudinal as weights

    result = _blip(1000, censored=True)
    assert result.retention is not None
    report = learner_assessment(result, checks=("calibration", "history"), random_state=0)
    by = {check.name: check for check in report.checks}
    assert "node 2: censoring[t=1]" in by["calibration"].reading
    assert "node 2: censoring[t=1]" in by["history"].reading
    assert families.BLIP_RETENTION_MEMBERS in by["calibration"].reading
    assert families.BLIP_RETENTION_OMISSION not in by["calibration"].reading
    assert families.BLIP_RETENTION_OMISSION in by["history"].reading
    assert by["history"].cannot_show == longitudinal.HISTORY_CANNOT_SHOW
    # The retention at node 1 is the model node 1's fit reads (same rows, design and split),
    # so it is tested once: its member's statistic equals node 1's censoring member's.
    retention = weights._retention_collect(result, floor=weights.IW_FLOOR)
    assert retention is not None
    ((name, spec),) = retention.named
    assert name == "pre-node censoring[1] retention"
    own = spec.build(name, {"statistics": True, "family": 1, "seed": 0})
    reading = weights.blip_members(result, slopes=0, seed=0)
    (node,) = [t for t in reading.tests if t.name == "node 1: censoring[1] retention"]
    assert own.statistic == pytest.approx(node.statistic, rel=1e-12)
    assert not any(t.name.startswith("pre-node") for t in reading.tests)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t2_blip_share_one_refit_reproduces_the_fit(blip_fit: Any) -> None:
    """T2: every role wrapped at share 1, with the frozen split and seed, repeats the fit."""
    from cleverly.learners._training_share import _TrainingShare

    estimator = families.blip_shared_estimator(blip_fit, 1.0, 11)
    assert estimator.pseudo_learner is None
    for attr in ("outcome_learner", "treatment_learner", "censoring_learner"):
        assert isinstance(getattr(estimator, attr), _TrainingShare)
    refit = estimator.refit(blip_fit.data, **families.blip_frozen_options(blip_fit))
    for name in blip_fit:
        assert refit[name].psi == pytest.approx(blip_fit[name].psi, rel=0, abs=1e-12)
        assert refit[name].plugin_std_error == pytest.approx(
            blip_fit[name].plugin_std_error, rel=0, abs=1e-12
        )
    # Mutation control: half the units moves the estimate.
    half = families.blip_shared_estimator(blip_fit, 0.5, 11).refit(
        blip_fit.data, **families.blip_frozen_options(blip_fit)
    )
    assert any(half[name].psi != pytest.approx(blip_fit[name].psi) for name in blip_fit)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t2_blip_share_one_with_a_task_free_super_learner_repeats_the_fit() -> None:
    """A ``SuperLearner(task=None)`` treatment learner, wrapped unresolved, still repeats the
    fit at share 1: the binary treatment resolves the same task inside the wrapper."""
    from cleverly.learners import GLM, SuperLearner

    learner = SuperLearner([GLM(family="binomial"), GLM(family="binomial", interactions=2)])
    result = _blip(1000, treatment_learner=learner)
    estimator = families.blip_shared_estimator(result, 1.0, 11)
    refit = estimator.refit(result.data, **families.blip_frozen_options(result))
    for name in result:
        assert refit[name].psi == pytest.approx(result[name].psi, rel=0, abs=1e-12)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_blip_gap_refits_in_sample() -> None:
    """The overfit gap refits a cross-fitted blip in sample (one fold), and vice versa."""
    report = learner_assessment(_blip(500), checks=("overfit_gap",), random_state=0)
    check = report.checks[0]
    assert check.status == "ran", check.reading
    assert "gap_se" in check.values


def test_r_d3_mediation_without_estimator_refuses_refits(mediation_fit: Any) -> None:
    """R-D3: an artifact without its estimator reads calibration; refit checks refuse."""
    import copy

    bare = copy.copy(mediation_fit)
    object.__setattr__(bare, "estimator", None)
    report = bare.diagnostics.learners(checks=("calibration", "overfit_gap", "drift"))
    by = {check.name: check for check in report.checks}
    assert by["calibration"].status == "ran"
    for name in ("overfit_gap", "drift"):
        assert by[name].status == "refused"
        assert by[name].reading == families.NO_STORED_ESTIMATOR


_PASS_WORDS = ("passed", "passes", "adequate", "is valid", "verified", "certif")


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "fixture",
    [
        "mediation_fit",
        "cs_fit",
        pytest.param("cl_fit", marks=pytest.mark.xdist_group("learner_families_cl")),
        "blip_fit",
        "atmle_fit",
    ],
)
def test_t8_every_reading_names_its_limits_and_its_remainder(
    fixture: str, request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T8: every check of every family, refits included, at reduced draw counts.

    A reading that ran names what it cannot show and its family's remainder, and never passes
    a learner. A refused refit check read nothing and carries no ``cannot_show``, as Part A's
    and Part C's refused refit checks do; a refused single-fit check (history, density,
    balance) names its check's limit, as Part C's do.
    """
    from cleverly.learners import GLM
    from cleverly.validation import _learner_assessment as assessment
    from cleverly.validation import _subsample_ladder

    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 2)
    monkeypatch.setattr(assessment, "DRIFT_MAX_DRAWS", assessment.DRIFT_START_DRAWS)
    monkeypatch.setattr(assessment, "SWAP_SEEDS", 2)
    result = request.getfixturevalue(fixture)
    alternatives = None if fixture == "cs_fit" else {"GLM": GLM()}
    report = learner_assessment(result, checks="all", alternatives=alternatives, random_state=0)
    remainder = families.family_remainder(result)
    assert remainder is not None
    names = {check.name for check in report.checks}
    assert {"calibration", "overfit_gap", "drift", "swaps", "subsample", "history"} <= names
    for check in report.checks:
        if check.name == "reassignment":
            # A3's law covers point binary treatments; every family here refuses it before any
            # refit, with its own fail-only text (tests/unit/test_reassignment.py).
            assert check.status == "refused", check.reading
            continue
        text = " ".join((check.reading, check.would_show, check.cannot_show)).lower()
        assert not any(word in text for word in _PASS_WORDS), (check.name, text)
        if check.name == "subsample":
            assert check.flagged is None
        if check.status == "refused":
            assert remainder not in check.reading, check.name
            single_fit = check.name in ("history", "density", "ratio_balance")
            assert bool(check.cannot_show) == single_fit, (check.name, check.reading)
        else:
            assert check.cannot_show, check.name
            own = [text for text in families.check_remainders() if text in check.reading]
            assert check.reading.endswith(remainder) or own, (check.name, check.reading)
            assert not (own and remainder in check.reading), check.name
    if fixture == "cs_fit":
        assert families.CS_LADDER_LINE in {c.name: c for c in report.checks}["subsample"].reading


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t9_blip_ladder_reads_panel_units_without_a_verdict(
    blip_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T9 (1.2.3): whole panel units, Part A's reference, ``flagged=None``, not measured."""
    from cleverly.validation import _subsample_ladder

    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 4)
    report = learner_assessment(blip_fit, checks=("subsample",), random_state=0)
    check = report.checks[0]
    assert check.flagged is None
    assert families.LADDER_NOT_MEASURED in check.reading
    assert "rho at" in check.reading


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t1_blip_ladder_on_a_clustered_panel_draws_whole_clusters(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """T1 (clustered panel): the ladder keeps whole clusters and counts n and m in clusters.

    A row draw splits clusters and reads ``m`` in rows; both assertions fail under it.
    """
    from cleverly.validation import _subsample_ladder

    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 2)
    result = _blip(1000, clusters=100)
    site = np.asarray(result.data.cluster)
    drawn: list[np.ndarray] = []
    rungs = families.ladder_rungs

    def spy(estimand: str, fractions: Any, draw: Any, *args: Any, **kwargs: Any) -> Any:
        def recording(fraction: float) -> Any:
            index, m, kept = draw(fraction)
            drawn.append(index)
            assert m == int(fraction * 100)
            return index, m, kept

        return rungs(estimand, fractions, recording, *args, **kwargs)

    monkeypatch.setattr(families, "ladder_rungs", spy)
    check = learner_assessment(result, checks=("subsample",), random_state=0).checks[0]
    assert check.flagged is None
    assert check.status == "ran", check.reading
    assert "clusters)" in check.reading, check.reading
    assert drawn
    for index in drawn:
        kept = np.unique(site[index])
        # Every row of every kept cluster is drawn.
        assert np.isin(site, kept).sum() == index.size


# --------------------------------------------------------------- augmented trial (1.2.5)


def _atmle(
    form: str = "cv",
    *,
    controls_only: bool = False,
    n: int = 600,
    seed: int = 0,
    missing: bool = False,
) -> Any:
    from cleverly import (
        AdaptiveTMLEMethod,
        CrossFitting,
        ModelSpec,
        TrialATE,
        TrialWithExternalData,
    )

    rng = np.random.default_rng(seed)
    s = rng.binomial(1, 0.5, n)
    w = rng.normal(size=n)
    external_p = 0.0 if controls_only else 0.3
    a = np.where(s == 1, rng.binomial(1, 0.5, n), rng.binomial(1, external_p, n))
    y = 1.0 + a + w + 0.5 * (1 - s) + rng.normal(size=n)
    frame = pd.DataFrame({"Y": y, "A": a, "W": w, "S": s})
    roles: dict[str, Any] = {}
    if missing:
        # Observation falls steeply in W, so some rows' observation probability lies below
        # the lower probability bound: the bounded and the raw values then differ.
        observed = rng.random(n) < expit(1.5 + 2.5 * w)
        frame["R"] = observed.astype(int)
        frame.loc[~observed, "Y"] = np.nan
        roles["missingness_learner"] = LogisticRegression()
    method = AdaptiveTMLEMethod(
        form=form,
        models=ModelSpec(
            outcome_learner=LinearRegression(), treatment_learner=LogisticRegression(), **roles
        ),
        cross_fitting=CrossFitting(n_folds=3),
    ).with_overrides(random_state=0)
    design = TrialWithExternalData(
        outcome="Y",
        treatment="A",
        adjustment=("W",),
        source="S",
        missingness="R" if missing else None,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return (
            CausalStudy(frame, design=design)
            .identify(TrialATE(population="trial"))
            .estimate(method=method)
        )


@pytest.fixture(scope="module")
def atmle_fit() -> Any:
    return _atmle()


@pytest.mark.parametrize("form", ["cv", "pooled"])
def test_t2_t7_atmle_frozen_refit_reproduces_the_fit(form: str) -> None:
    """T2, T7: the frozen refit at share 1 is the fit; unfrozen at 1/2 reselects (witness)."""
    from cleverly.estimators.atmle_result import refit_trial_effect

    result = _atmle(form)
    shared = families.atmle_shared_estimator(result, 1.0, 3)
    refit = shared.refit(result.data)
    assert refit["ate"].psi == result["ate"].psi
    assert refit["ate"].plugin_std_error == result["ate"].plugin_std_error
    columns = [(model.effect_columns, model.bias_columns) for model in result.fit.working_models]
    # A witness share seed per form, at which the selection on the half share differs.
    half = families.atmle_shared_estimator(result, 0.5, {"cv": 3, "pooled": 1}[form])
    learners = {
        key: getattr(half, attr) for attr, key in families.ATMLE_ROLES if key in result.learners
    }
    frozen = refit_trial_effect(result, learners=learners)
    assert [(m.effect_columns, m.bias_columns) for m in frozen.fit.working_models] == columns
    # Mutation: rerunning the selection on the half share changes the selected columns.
    rerun = refit_trial_effect(result, learners=learners, frozen=False)
    assert [(m.effect_columns, m.bias_columns) for m in rerun.fit.working_models] != columns


def test_t1_atmle_checks_run_with_the_frozen_line(atmle_fit: Any, monkeypatch: Any) -> None:
    """1.2.5: calibration, history, drift and the ladder run; each refit names the freeze."""
    from cleverly.validation import _subsample_ladder

    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 3)
    report = atmle_fit.diagnostics.learners(
        checks=("calibration", "history", "overfit_gap", "subsample"), random_state=1
    )
    by = {check.name: check for check in report.checks}
    assert by["calibration"].status == "ran"
    for name in ("treatment mechanism g", "trial membership pi", "Pi(W, A)", "outcome Qt"):
        assert name in by["calibration"].reading
    assert by["history"].status == "ran"
    assert families.ATMLE_HISTORY_LINE in by["history"].reading
    assert by["overfit_gap"].reading == families.ATMLE_CV_GAP
    assert by["subsample"].flagged is None
    assert families.ATMLE_FROZEN_LINE in by["subsample"].reading


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_atmle_pooled_gap_and_controls_only_mechanisms() -> None:
    """The pooled gap refits in sample with the frozen model; controls only read Pi(W, 0)."""
    gap = learner_assessment(_atmle("pooled"), checks=("overfit_gap",), random_state=0).checks[0]
    assert gap.status == "ran", gap.reading
    assert families.ATMLE_FROZEN_LINE in gap.reading
    controls = _atmle("pooled", controls_only=True)
    models = {model.name: model for model in families.atmle_mechanisms(controls)}
    pi0 = models["trial membership Pi(W, 0)"]
    a = np.asarray(controls.data.treatment, dtype=float)
    np.testing.assert_array_equal(pi0.rows, a == 0.0)
    assert pi0.x is not None and pi0.x.shape[1] == 1
    assert "trial membership Pi(W, A)" not in models


def test_atmle_history_reads_the_raw_out_of_fold_pi(atmle_fit: Any) -> None:
    """Pi on (W, A), at the row's own arm and before the bounds; mutation: other arm."""
    fit = atmle_fit.fit
    model = {m.name: m for m in families.atmle_mechanisms(atmle_fit)}["trial membership Pi(W, A)"]
    a = np.asarray(atmle_fit.data.treatment, dtype=float)
    own = np.where(a == 1.0, fit.source_raw[:, 1], fit.source_raw[:, 0])
    assert model.probabilities is not None
    np.testing.assert_array_equal(model.probabilities[:, 1], own)
    other = np.where(a == 1.0, fit.source_raw[:, 0], fit.source_raw[:, 1])
    assert not np.allclose(model.probabilities[:, 1], other)
    np.testing.assert_array_equal(model.x[:, -1], a)  # type: ignore[index]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t1_t4a_atmle_missing_outcomes_read_raw_g_delta_and_calibrate_q() -> None:
    """Missing outcomes: Q(S, W, A) calibrates; history reads g_delta before its bound.

    The observation law dips below the lower probability bound, so the bounded column differs
    from the raw one on some rows (a nonzero witness); a mutation reading it fails.
    """
    result = _atmle(missing=True)
    fit = result.fit
    raw = np.asarray(fit.missingness_raw, dtype=float)
    bounded = np.asarray(fit.out_of_fold.g_delta, dtype=float)
    assert np.isfinite(raw).all()
    assert np.any(raw < bounded), "the witness needs rows below the lower bound"
    np.testing.assert_array_equal(np.maximum(raw, bounded.min()), bounded)
    model = {m.name: m for m in families.atmle_mechanisms(result)}["missingness g_delta"]
    assert model.probabilities is not None
    np.testing.assert_array_equal(model.probabilities[:, 1], raw)
    # Mutation: the bounded column is not what the test reads.
    assert not np.array_equal(model.probabilities[:, 1], bounded)
    observed = np.asarray(result.data.observed, dtype=bool)
    np.testing.assert_array_equal(model.labels, observed.astype(np.int64))
    np.testing.assert_array_equal(model.x[:, 0], np.asarray(result.data.source, dtype=float))  # type: ignore[index]
    report = learner_assessment(result, checks=("calibration", "history"), random_state=0)
    by = {check.name: check for check in report.checks}
    assert by["calibration"].status == "ran", by["calibration"].reading
    for name in ("outcome Q(S, W, A)", "missingness g_delta"):
        assert name in by["calibration"].reading
    assert by["history"].status == "ran", by["history"].reading
    assert "missingness g_delta" in by["history"].reading


def test_t3_atmle_share_thins_within_the_trial_and_external_samples(
    atmle_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2.4: the trial and external rows are strata of one global floor(f n_s) row set.

    Mutation: Part C's Bernoulli rule on the same keys keeps a different count in some
    sample, so a share that ignored the strata would fail the count assertion.
    """
    from cleverly.learners import _training_share
    from cleverly.learners._training_share import stratified_kept

    calls: list[tuple[np.ndarray, np.ndarray]] = []
    original = _training_share._TrainingShare._rows

    def rows(self: Any, y: Any, groups: Any, units: Any = None) -> Any:
        kept = original(self, y, groups, units)
        assert units is not None and self.unit_strata is not None
        codes = np.asarray(units)
        calls.append((codes, codes if kept is None else codes[kept]))
        return kept

    monkeypatch.setattr(_training_share._TrainingShare, "_rows", rows)
    seed = 11
    shared = families.atmle_shared_estimator(atmle_fit, 0.5, seed)
    shared.refit(atmle_fit.data)
    source = np.asarray(atmle_fit.data.source, dtype=np.int64)
    keys = np.random.default_rng(seed).random(source.size)
    expected = stratified_kept(keys, source, 0.5)
    np.testing.assert_array_equal(
        np.bincount(source[expected]), np.floor(0.5 * np.bincount(source))
    )
    bernoulli = keys < 0.5
    assert not np.array_equal(np.bincount(source[bernoulli]), np.floor(0.5 * np.bincount(source)))
    assert calls
    for units, kept in calls:
        np.testing.assert_array_equal(np.sort(kept), np.sort(units[expected[units]]))


def test_r_d7_atmle_without_working_models_refuses_refits(atmle_fit: Any) -> None:
    """R-D7: calibration still reads; each refit check refuses."""
    import copy
    from dataclasses import replace

    bare = copy.copy(atmle_fit)
    object.__setattr__(bare, "fit", replace(atmle_fit.fit, working_models=()))
    report = learner_assessment(bare, checks=("calibration", "drift", "subsample"))
    by = {check.name: check for check in report.checks}
    assert by["calibration"].status == "ran"
    assert by["drift"].reading == families.NO_STORED_ESTIMATOR
    assert by["subsample"].reading == families.NO_STORED_ESTIMATOR


# --------------------------------------------------------------- sampling designs (1.2.7)


def _brr(strata: str | None = "st") -> Any:
    from cleverly.estimators import TMLE
    from tests.unit._capability_sweep_support import _linear_frame, _replicate_fit, linear_in_sample

    return _replicate_fit(
        TMLE(**linear_in_sample(estimands=("ate",))), _linear_frame(), "BRR", strata=strata
    )


def _matched() -> Any:
    from cleverly import CaseControl
    from cleverly.estimators import TMLE
    from tests.unit import _two_phase_support as law

    declaration = CaseControl(
        matched_set="set", matched_on="W1", prevalence_given_match=law.prevalence_given_w1()
    )
    estimator = TMLE(
        outcome_learner=LogisticRegression(max_iter=1000),
        treatment_learner=LogisticRegression(max_iter=1000),
        cross_fit=False,
        random_state=0,
    )
    return estimator.fit(
        law.matched_sample(150, 2, 4),
        outcome="Y",
        treatment="A",
        covariates=["W1", "W2"],
        case_control=declaration,
    ).single()


@pytest.fixture
def quick_drift(monkeypatch: pytest.MonkeyPatch) -> None:
    from cleverly.validation import _learner_assessment, _subsample_ladder

    monkeypatch.setattr(_learner_assessment, "DRIFT_START_DRAWS", 3)
    monkeypatch.setattr(_learner_assessment, "DRIFT_MAX_DRAWS", 3)
    monkeypatch.setattr(_subsample_ladder, "LADDER_DRAWS", 3)


def _recording_shares(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any, Any]]:
    """Record every design share fit: the wrapper, its units and the units it kept.

    A fit that passes no ``units`` is recorded with ``None`` in both places before the wrapper
    raises, so a test sees it even though the refit reports it only as a failure.
    """
    from cleverly.learners import _training_share

    calls: list[tuple[Any, Any, Any]] = []
    original = _training_share._TrainingShare._rows

    def rows(self: Any, y: Any, groups: Any, units: Any = None) -> Any:
        if self.unit_groups is None:
            return original(self, y, groups, units)
        calls.append((self, None, None))
        kept = original(self, y, groups, units)
        codes = np.asarray(units)
        calls[-1] = (self, codes, codes if kept is None else codes[kept])
        return kept

    monkeypatch.setattr(_training_share._TrainingShare, "_rows", rows)
    return calls


def _every_fit_passed_units(calls: list[tuple[Any, Any, Any]]) -> None:
    assert calls, "no design share fit ran"
    missing = [type(wrapper.learner).__name__ for wrapper, units, _ in calls if units is None]
    assert not missing, f"design share fits without units: {missing}"


def test_t3_a_design_share_without_units_raises() -> None:
    """A design share refuses a fit that passes no units, at every share (the guard)."""
    from cleverly.learners._training_share import _TrainingShare

    x = np.arange(8.0).reshape(-1, 1)
    y = np.arange(8.0)
    groups = np.repeat(np.arange(4), 2)
    for share in (1.0, 0.5):
        wrapper = _TrainingShare(
            LinearRegression(), share=share, unit_groups=groups, unit_strata=np.zeros(4)
        )
        with pytest.raises(ValueError, match="without units"):
            wrapper.fit(x, y, groups=groups)
        wrapper.fit(x, y, groups=groups, units=np.arange(8))


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t3_drtmle_replicate_reduced_regressions_keep_the_global_psus(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A DR-TMLE replicate fit: every fit, the reduced regressions included, passes units.

    Each fit keeps whole PSUs, and every fit of the refit keeps the one global PSU set that
    :func:`stratified_kept` draws from the share's seed; none draws its own groups.
    """
    from cleverly.learners._training_share import stratified_kept
    from cleverly.validation._learner_assessment import (
        ReplicationFailure,
        _refit,
        _shared_estimator,
    )
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["replicate_drtmle_known"].build()
    design = families.design_thinning(fit.data)
    assert design is not None
    calls = _recording_shares(monkeypatch)
    refit = _refit(fit, _shared_estimator(fit, 0.5, 7), seed=0, options={}, replicate=0)
    assert not isinstance(refit, ReplicationFailure), refit
    _every_fit_passed_units(calls)
    assert any(type(wrapper.learner) is LinearRegression for wrapper, _, _ in calls)
    count = int(design.groups.max()) + 1
    expected = stratified_kept(np.random.default_rng(7).random(count), design.strata, 0.5)
    for _, units, kept_units in calls:
        seen = np.unique(design.groups[units])
        np.testing.assert_array_equal(np.unique(design.groups[kept_units]), seen[expected[seen]])
        # Whole PSUs: every row of a kept PSU among the fit's rows is kept.
        assert np.isin(units[expected[design.groups[units]]], kept_units).all()


def test_t3_two_psu_brr_witness_omits_share_quarter(
    quick_drift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """T3: share 1/4 keeps floor(0.5) = 0 PSUs, so it runs no refit; 1/2 keeps one each."""
    from cleverly.learners._training_share import stratified_kept

    fit = _brr()
    design = families.design_thinning(fit.data)
    assert design is not None and design.unit == "PSU"
    sizes = np.bincount(design.strata)
    assert set(sizes) == {2}
    omitted = families.design_preflight(design, (0.5, 0.25))
    assert set(omitted) == {0.25}
    assert "share 1/4 keeps no PSU of a 2-PSU stratum (strata 1-16)" in omitted[0.25]
    kept = stratified_kept(np.random.default_rng(3).random(sizes.size * 2), design.strata, 0.5)
    np.testing.assert_array_equal(np.bincount(design.strata[kept]), np.ones(sizes.size))
    # Mutations: global Bernoulli keys at 1/2 empty some stratum; half-up rounding keeps one
    # PSU of two at 1/4, an effective share of 1/2.
    bernoulli = np.random.default_rng(3).random(sizes.size * 2) < 0.5
    assert np.any(np.bincount(design.strata[bernoulli], minlength=sizes.size) == 0)
    assert math.floor(0.25 * 2 + 0.5) == 1
    calls = _recording_shares(monkeypatch)
    check = learner_assessment(fit, checks=("drift",), random_state=0).checks[0]
    assert check.status == "ran", check.reading
    assert "drift reads share 1/2 only" in check.reading
    assert check.values["draws_0.5"] == 3 and "draws_0.25" not in check.values
    assert check.refits == 3
    _every_fit_passed_units(calls)
    # Every recorded fit keeps whole PSUs, one of the two in each stratum it sees.
    groups = design.groups
    for _, units, kept_units in calls:
        kept_psus = set(groups[kept_units])
        assert all(np.all(np.isin(units[groups[units] == g], kept_units)) for g in kept_psus)
        assert np.all(np.bincount(design.strata[list(kept_psus)]) <= 1)


def test_t3_unstratified_replicates_say_so_and_ladder_refuses(quick_drift: None) -> None:
    """R-D9 and the unstratified reading; refits read the linearized design SE."""
    fit = _brr(strata=None)
    design = families.design_thinning(fit.data)
    assert design is not None and "unstratified" in design.lines[0]
    report = learner_assessment(fit, checks=("drift", "subsample"), random_state=0)
    by = {check.name: check for check in report.checks}
    assert by["subsample"].reading == families.REPLICATE_LADDER_REFUSAL
    assert any("unstratified" in line for line in by["drift"].detail)


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_t3_a_replicate_panel_drift_states_the_design_rule(quick_drift: None) -> None:
    """A replicate panel's drift detail states the fixed-count design rule, not Bernoulli."""
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["replicate_ltmle_jk1"].build()
    check = learner_assessment(fit, checks=("drift",), random_state=0).checks[0]
    assert check.status == "ran", check.reading
    text = " ".join(check.detail)
    assert "floor(f n_s) of each design stratum" in text
    assert "each kept with probability f" not in text


def _design_fit(kind: str) -> Any:
    from tests.unit._capability_sweep_support import KINDS

    if kind == "two_phase_declared":
        return _declared_two_phase(continuous=False)
    if kind == "case_control_matched":
        return _matched()
    return KINDS[kind].build()


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize(
    "kind",
    [
        "replicate_brr_refit",
        "tmle_two_phase",
        "two_phase_declared",
        "tmle_case_control",
        "case_control_matched",
    ],
)
def test_t2_design_share_one_reproduces_psi_and_the_plugin_se(kind: str) -> None:
    """T2: a share-1 refit with every design wrapper reproduces psi and the plug-in SE.

    Replicate weights through the refit route (refit linearized, read against the fit's
    linearized SE), two-phase with a fitted and
    with a declared pi(V) (the sampling and phase-one learners wrapped without a seed and
    seeded later), design I and design II; every estimand, to 1e-12.
    """
    from cleverly.validation._learner_assessment import (
        ReplicationFailure,
        _fit_seed,
        _refit,
        _shared_estimator,
        _unit_se,
    )

    fit = _design_fit(kind)
    assert families.design_thinning(fit.data) is not None
    estimator = _shared_estimator(fit, 1.0, 7)
    if kind == "replicate_brr_refit":
        assert fit.estimator.replicate_variance == "refit"
        assert estimator.replicate_variance == "linearized"
    if kind.startswith("tmle_two_phase") or kind == "two_phase_declared":
        assert type(estimator.phase_one_learner).__name__ == "_TrainingShare"
    seed = _fit_seed(fit)
    refit = _refit(fit, estimator, seed=0 if seed is None else seed, options={}, replicate=0)
    assert not isinstance(refit, ReplicationFailure), refit
    for name in fit.estimates:
        assert refit[name].psi == pytest.approx(fit[name].psi, rel=1e-12, abs=1e-12), name
        # The unit of every refit reading is the fit's linearized design SE, which the
        # share-1 refit reproduces; on every design but the refit route it is the reported SE.
        unit = _unit_se(fit, name)
        assert refit[name].plugin_std_error == pytest.approx(unit, rel=1e-12, abs=1e-12), name
        if kind == "replicate_brr_refit":
            # Witness: the refit route reports the refitted replicate SE, a different number,
            # so reading drift or the swaps in it would mismatch the refits' own SEs.
            assert abs(fit[name].plugin_std_error / unit - 1) > 1e-3, name
        else:
            assert unit == fit[name].plugin_std_error, name


def test_t3_two_phase_thins_cohort_members_with_both_phase_two_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two-phase: the sampling learner's share keeps C = 0 and C = 1 cohort members alike."""
    from cleverly.validation._learner_assessment import _refit, _shared_estimator
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["tmle_two_phase"].build()
    design = families.design_thinning(fit.data)
    assert design is not None and design.unit == "cohort member"
    calls = _recording_shares(monkeypatch)
    estimator = _shared_estimator(fit, 0.5, 7)
    _refit(fit, estimator, seed=0, options={}, replicate=0)
    _every_fit_passed_units(calls)
    phase_two = np.asarray(fit.data.two_phase.phase_two)
    kept_states = {bool(state) for _, _, kept in calls for state in phase_two[kept]}
    assert kept_states == {True, False}
    # Every fit of one refit keeps the same cohort members where its rows overlap.
    kept_sets = [set(kept) for _, _, kept in calls]
    unit_sets = [set(units) for _, units, _ in calls]
    for i in range(len(calls)):
        for j in range(i):
            both = unit_sets[i] & unit_sets[j]
            assert kept_sets[i] & both == kept_sets[j] & both


def test_t9_design_one_ladder_reads_the_per_stratum_reference(quick_drift: None) -> None:
    """2.5: design I subsamples within the outcome strata; the reading is not a verdict."""
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["tmle_case_control"].build()
    design = families.design_thinning(fit.data)
    assert design is not None
    np.testing.assert_array_equal(design.strata, np.asarray(fit.data.outcome) == 1.0)
    check = learner_assessment(fit, checks=("subsample",), random_state=0).checks[0]
    assert check.status == "ran" and check.flagged is None
    assert "per-stratum variance" in check.reading
    assert families.LADDER_NOT_MEASURED in check.reading


def test_t9_stratified_reference_is_exact_and_differs_from_pooled() -> None:
    """2.5 witness: the reference equals sum_h W_h^2 S_h^2 (1/m_h - 1/n_h); pooled differs.

    Two strata with means -1 and +1: the between-stratum variance enters the pooled
    reference only, so a mutation to the pooled form changes the value.
    """
    rng = np.random.default_rng(0)
    strata = np.repeat([0, 1], [300, 200])
    d = np.where(strata == 0, -1.0, 1.0) + rng.normal(size=500)
    kept = np.zeros(500, dtype=bool)
    kept[:150] = True
    kept[300:400] = True
    expected = (0.6**2) * np.var(d[:300], ddof=1) * (1 / 150 - 1 / 300) + (0.4**2) * np.var(
        d[300:], ddof=1
    ) * (1 / 100 - 1 / 200)
    got = families.stratified_reference_sd(d, strata, kept)
    assert got == pytest.approx(np.sqrt(expected), rel=1e-12)
    pooled = np.sqrt(np.var(d, ddof=1) / 500 * (500 / 250 - 1))
    assert pooled > got * 1.1
    # Mutation: n_h in place of n_h - 1 changes the value.
    biased = (0.6**2) * np.var(d[:300]) * (1 / 150 - 1 / 300) + (0.4**2) * np.var(d[300:]) * (
        1 / 100 - 1 / 200
    )
    assert np.sqrt(biased) != pytest.approx(got, rel=1e-6)


def _design_one(
    n_cases: int = 201, n_controls: int = 303, prevalence_se: float = 0.0
) -> tuple[Any, Any]:
    """A design I fit with unequal odd stratum counts, and the curve before the design map.

    ``0.7 n_h`` is not an integer in either stratum (140.7 and 212.1), so the ladder's
    realized counts differ from ``0.7 n_h`` and from half-up rounding.
    """
    from cleverly import CaseControl
    from cleverly.estimators import TMLE, two_phase
    from tests.unit import _two_phase_support as law
    from tests.unit._capability_sweep_support import linear_in_sample

    seen: list[Any] = []
    original = two_phase.case_control_estimates

    def record(estimates: Any, data: Any) -> Any:
        seen.append(dict(estimates))
        return original(estimates, data)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(two_phase, "case_control_estimates", record)
        fit = (
            TMLE(**linear_in_sample(outcome_learner=LogisticRegression(max_iter=1000)))
            .fit(
                law.case_control_sample(n_cases, n_controls, 2),
                outcome="Y",
                treatment="A",
                covariates=["W1", "W2"],
                case_control=CaseControl(prevalence=law.prevalence(), prevalence_se=prevalence_se),
            )
            .single()
        )
    return fit, seen[-1]


def _recording_references(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, Any, Any, float]]:
    """Record each per-stratum reference the ladder computes: its inputs and its value."""
    calls: list[tuple[Any, Any, Any, float]] = []
    original = families.stratified_reference_sd

    def record(influence: Any, strata: Any, kept: Any) -> float:
        value = original(influence, strata, kept)
        calls.append((np.array(influence), np.array(strata), np.array(kept), value))
        return value

    monkeypatch.setattr(families, "stratified_reference_sd", record)
    return calls


def _design_one_formula(
    full: np.ndarray, case: np.ndarray, kept: np.ndarray, q0: float, *, ddof: int = 1
) -> float:
    """q0^2 V_1 (1/m_1 - 1/n_1) + (1 - q0)^2 V_0 (1/m_0 - 1/n_0), the plan's variance."""
    total = 0.0
    for members, weight in ((case, q0), (~case, 1.0 - q0)):
        n_s, m_s = int(members.sum()), int(np.count_nonzero(kept[members]))
        total += weight**2 * float(np.var(full[members], ddof=ddof)) * (1 / m_s - 1 / n_s)
    return total


@pytest.mark.parametrize("prevalence_se", [0.0, 0.03])
def test_t9_design_one_reference_is_exact_through_the_ladder(
    prevalence_se: float, quick_drift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """2.5 witness: design I's ladder reference is the plan's formula to 1e-12.

    ``V_s`` are the ``n_s - 1``-denominator variances of the full-data curve (the curve before
    the design map, over the design weights). On a fixed ``q_0`` (``prevalence_se = 0``) and
    on an estimated one, whose ``a_0`` term the within-stratum variance removes. Mutations:
    the pooled reference, the ``q_0`` variance term added, ``n_s`` denominators, and the stored
    curve read without dividing out its ``s_y`` factor each differ.
    """
    fit, before = _design_one(prevalence_se=prevalence_se)
    case = np.asarray(fit.data.outcome, dtype=float) == 1.0
    weights = np.asarray(fit.data.weights, dtype=float)
    q0 = float(fit.data.case_control.prevalence)
    full = np.asarray(before["ate"].influence_curve, dtype=float) / weights
    calls = _recording_references(monkeypatch)
    check = learner_assessment(fit, checks=("subsample",), random_state=0).checks[0]
    assert check.status == "ran", check.reading
    assert calls
    n = case.size
    stored = np.asarray(fit["ate"].influence_curve, dtype=float)
    a0 = float(full[case].mean() - full[~case].mean())
    for _, strata, kept, got in calls:
        np.testing.assert_array_equal(strata, case.astype(np.int64))
        expected = _design_one_formula(full, case, kept, q0)
        assert got == pytest.approx(math.sqrt(expected), rel=1e-12, abs=0)
        m = int(kept.sum())
        pooled = math.sqrt(np.var(full * weights, ddof=1) / n * (n / m - 1))
        assert abs(pooled / got - 1) > 1e-3
        with_q0 = math.sqrt(expected + (0.03 * a0) ** 2)
        assert abs(with_q0 / got - 1) > 1e-6
        biased = math.sqrt(_design_one_formula(full, case, kept, q0, ddof=0))
        assert abs(biased / got - 1) > 1e-4
        # The stored curve carries s_y: read as is, it inflates the reference.
        raw = _unpatched_reference(stored, case.astype(np.int64), kept)
        assert abs(raw / got - 1) > 1e-4
    if prevalence_se > 0:
        # The a_0 term moves the reported SE but not the reference.
        fixed, _ = _design_one(prevalence_se=0.0)
        assert fit["ate"].plugin_std_error > fixed["ate"].plugin_std_error * (1 + 1e-6)


def _unpatched_reference(influence: np.ndarray, strata: np.ndarray, kept: np.ndarray) -> float:
    """``sqrt(sum_h W_h^2 S_h^2 (1/m_h - 1/n_h))`` computed directly, without the module."""
    n = influence.size
    total = 0.0
    for h in np.unique(strata):
        members = strata == h
        n_h, m_h = int(members.sum()), int(np.count_nonzero(kept[members]))
        total += (n_h / n) ** 2 * float(np.var(influence[members], ddof=1)) * (1 / m_h - 1 / n_h)
    return math.sqrt(total)


def test_t9_rounding_witness_reads_the_realized_floor_counts(
    quick_drift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The ladder keeps m_h = floor(f n_h) and reads the reference at that realized m_h.

    At f = 0.7 on 201 cases and 303 controls, ``f n_h`` is 140.7 and 212.1. Mutations: the
    reference at ``f n_h`` or at half-up counts (141, 212) differs; a floor of 1 would run a
    rung at which a stratum keeps no unit, which the preflight omits and names instead.
    """
    from cleverly.validation._subsample_ladder import ladder_fractions

    fit, _ = _design_one()
    case = (np.asarray(fit.data.outcome, dtype=float) == 1.0).astype(np.int64)
    sizes = np.bincount(case)
    assert ladder_fractions(int(sizes.sum())) == (0.7,)
    calls = _recording_references(monkeypatch)
    check = learner_assessment(fit, checks=("subsample",), random_state=0).checks[0]
    assert check.status == "ran", check.reading
    assert len(calls) == 1  # one reference per rung, at the rung's realized counts
    for influence, strata, kept, got in calls:
        np.testing.assert_array_equal(np.bincount(strata[kept]), np.floor(0.7 * sizes))
        assert got == pytest.approx(_unpatched_reference(influence, strata, kept), rel=1e-12)

        def at(
            counts: np.ndarray, contributions: np.ndarray = influence, labels: np.ndarray = strata
        ) -> float:
            n = contributions.size
            total = 0.0
            for h, m_h in enumerate(counts):
                values = contributions[labels == h]
                total += (
                    (values.size / n) ** 2 * np.var(values, ddof=1) * (1 / m_h - 1 / values.size)
                )
            return math.sqrt(total)

        assert at(np.floor(0.7 * sizes)) == pytest.approx(got, rel=1e-12)
        assert abs(at(0.7 * sizes) / got - 1) > 1e-4
        assert abs(at(np.floor(0.7 * sizes + 0.5)) / got - 1) > 1e-4
    # A floor of 1 would keep one unit of a 1-unit stratum at f = 0.7; the preflight omits it.
    tiny = families.DesignThinning(
        "case_control_unmatched",
        np.arange(6),
        np.array([0, 0, 0, 0, 0, 1]),
        "row",
        (),
    )
    omitted = families.design_preflight(tiny, (0.7,), name="fraction")
    assert omitted == {0.7: "fraction 7/10 keeps no row of a 1-row stratum (stratum 2)"}


def test_t9_per_stratum_scaling_witness_moves_rho_by_exactly_1_25(
    quick_drift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two-phase: contributions scaled by 0.8 move every rung's rho by exactly 1.25."""
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["tmle_two_phase"].build()
    base = learner_assessment(fit, checks=("subsample",), random_state=4).checks[0]
    original = families.ladder_contributions
    monkeypatch.setattr(
        families,
        "ladder_contributions",
        lambda result, estimand, design: 0.8 * original(result, estimand, design),
    )
    scaled = learner_assessment(fit, checks=("subsample",), random_state=4).checks[0]
    keys = [key for key in base.values if key.startswith("rho at") and "," not in key]
    assert keys
    for key in keys:
        assert scaled.values[key] / base.values[key] == pytest.approx(1.25, rel=1e-12)


def test_t9_unstratified_scaling_witness_moves_rho_by_exactly_1_25(quick_drift: None) -> None:
    """Design II reads Part A's reference: the fit's SE scaled by 0.8 moves rho by 1.25."""
    import copy
    from dataclasses import replace

    fit = _matched()
    name = next(iter(fit.estimates))
    base = learner_assessment(fit, checks=("subsample",), random_state=4).checks[0]
    shrunk = copy.copy(fit)
    estimates = dict(fit.estimates)
    # The plug-in SE is the root of the stored variance; Part A's reference reads only the SE.
    estimates[name] = replace(estimates[name], variance=0.64 * estimates[name].variance)
    assert estimates[name].plugin_std_error == pytest.approx(
        0.8 * fit[name].plugin_std_error, rel=1e-12
    )
    object.__setattr__(shrunk, "estimates", estimates)
    scaled = learner_assessment(
        shrunk, estimand=name, checks=("subsample",), random_state=4
    ).checks[0]
    keys = [key for key in base.values if key.startswith("rho at") and "," not in key]
    assert keys
    for key in keys:
        assert scaled.values[key] / base.values[key] == pytest.approx(1.25, rel=1e-12)


def test_t9_two_phase_ladder_feeds_the_reference_end_to_end(
    quick_drift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The two-phase ladder hands the reference the fit's curve, its strata and floor counts.

    The curve is the stored influence curve row for row (the unit is the cohort member), the
    strata are the design's, each stratum keeps floor(f n_h), and the value equals
    sum_h (n_h / n)^2 S_h^2 (1/m_h - 1/n_h) computed here.
    """
    from cleverly.validation._subsample_ladder import ladder_fractions
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["tmle_two_phase"].build()
    design = families.design_thinning(fit.data)
    assert design is not None
    name = next(iter(fit.estimates))
    stored = np.asarray(fit[name].influence_curve, dtype=float)
    se = math.sqrt(uncorrected_variance(fit[name]))
    # The stored curve is on the inference scale: the plug-in SE, before the arm leverage
    # multiplier, is its sample SD over sqrt(n).
    assert se == pytest.approx(np.std(stored, ddof=1) / math.sqrt(stored.size), rel=1e-12)
    calls = _recording_references(monkeypatch)
    check = learner_assessment(fit, estimand=name, checks=("subsample",), random_state=0).checks[0]
    assert check.status == "ran", check.reading
    fractions = ladder_fractions(stored.size)
    assert len(calls) == len(fractions)  # one reference per rung
    sizes = np.bincount(design.strata)
    for fraction, (influence, strata, kept, got) in zip(fractions, calls, strict=True):
        np.testing.assert_array_equal(influence, stored)
        np.testing.assert_array_equal(strata, design.strata)
        np.testing.assert_array_equal(
            np.bincount(strata[kept], minlength=sizes.size), np.floor(fraction * sizes + 1e-12)
        )
        assert got == pytest.approx(_unpatched_reference(stored, design.strata, kept), rel=1e-12)


def test_t9_design_ladder_preflight_omits_a_rung_before_any_refit(
    quick_drift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A rung at which a stratum keeps no unit is omitted and named; no refit runs for it."""
    from cleverly.validation import _subsample_ladder
    from tests.unit._capability_sweep_support import KINDS

    fit = KINDS["tmle_case_control"].build()
    monkeypatch.setattr(_subsample_ladder, "ladder_fractions", lambda n: (0.7, 0.004))
    check = learner_assessment(fit, checks=("subsample",), random_state=0).checks[0]
    assert check.status == "ran", check.reading
    assert "Omitted before any refit: fraction 0.004 keeps no row" in check.reading
    assert check.refits == 3
    assert not any("0.004" in key for key in check.values)
    plan = learner_assessment(fit, checks=("subsample",), plan_only=True).checks[0]
    assert "fraction 0.004 keeps no row" in plan.reading
    monkeypatch.setattr(_subsample_ladder, "ladder_fractions", lambda n: (0.004,))
    refused = learner_assessment(fit, checks=("subsample",), random_state=0).checks[0]
    assert refused.status == "refused" and not refused.refits
    assert refused.reading.startswith("Refused before any refit: fraction 0.004 keeps no row")


def test_m1_two_phase_strata_fall_back_to_one_when_too_fine() -> None:
    """A continuous declared pi(V), many discrete combinations, or a tiny stratum: one stratum.

    Control: four well-filled strata are kept as they are.
    """
    from types import SimpleNamespace

    rng = np.random.default_rng(0)
    n = 400
    phase_two = rng.random(n) < 0.5

    def data(**record: Any) -> Any:
        fields = {"sampling_probability": None, "phase_one": None, "phase_one_names": ()}
        fields.update(record)
        return SimpleNamespace(
            n=n,
            replicates=None,
            case_control=None,
            two_phase=SimpleNamespace(phase_two=phase_two, **fields),
        )

    continuous = families.design_thinning(data(sampling_probability=rng.uniform(0.2, 0.8, n)))
    assert continuous is not None and set(continuous.strata) == {0}
    assert f"more than {families.MAX_SAMPLING_STRATA}" in continuous.lines[0]
    assert "falls back to one stratum" in continuous.lines[0]
    many = np.column_stack([rng.integers(0, 2, n), rng.integers(0, 15, n)]).astype(float)
    fitted = families.design_thinning(data(phase_one=many, phase_one_names=("W1", "K")))
    assert fitted is not None and set(fitted.strata) == {0}
    assert "falls back to one stratum" in fitted.lines[0]
    tiny_levels = np.where(np.arange(n) < 3, 0.9, 0.4)
    tiny = families.design_thinning(data(sampling_probability=tiny_levels))
    assert tiny is not None and set(tiny.strata) == {0}
    assert "fewer than 4" in tiny.lines[0]
    four = rng.integers(0, 4, n).astype(float).reshape(-1, 1)
    kept = families.design_thinning(data(phase_one=four, phase_one_names=("V",)))
    assert kept is not None and len(set(kept.strata)) == 4
    assert "falls back" not in kept.lines[0]


def _declared_two_phase(continuous: bool) -> Any:
    """A two-phase fit with a declared pi(V): continuous (one level per row) or four levels."""
    from cleverly.estimators import TMLE
    from tests.unit import _two_phase_support as law
    from tests.unit._capability_sweep_support import linear_in_sample

    frame = law.cohort(600, 5)
    rng = np.random.default_rng(1)
    pi = law.sampling(frame["W1"], frame["Y"])
    if continuous:
        pi = np.clip(pi + rng.uniform(-0.05, 0.05, pi.size), 0.05, 0.95)
    frame["pi"] = pi
    return (
        TMLE(
            **linear_in_sample(
                outcome_learner=LogisticRegression(max_iter=1000),
                phase_one_learner=LinearRegression(),
            )
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W1", "W2"],
            phase_two="C",
            phase_one=["W1", "Y"],
            sampling_probability="pi",
        )
        .single()
    )


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_m1_a_continuous_declared_pi_thins_one_stratum_and_says_so(quick_drift: None) -> None:
    """A continuous declared pi(V) would make every row a stratum; drift and the ladder run."""
    fit = _declared_two_phase(continuous=True)
    design = families.design_thinning(fit.data)
    assert design is not None and set(design.strata) == {0}
    report = learner_assessment(fit, checks=("drift", "subsample"), random_state=0)
    by = {check.name: check for check in report.checks}
    assert by["drift"].status == "ran", by["drift"].reading
    assert "draws_0.25" in by["drift"].values
    assert any("falls back to one stratum" in line for line in by["drift"].detail)
    assert by["subsample"].status == "ran", by["subsample"].reading
    assert "falls back to one stratum" in by["subsample"].reading
    # Control: the same law declared at its four levels keeps four strata.
    levels = families.design_thinning(_declared_two_phase(continuous=False).data)
    assert levels is not None and len(set(levels.strata)) == 4


def test_m1_preflight_checks_the_phase_two_count_for_positivity() -> None:
    """floor(f n_{s, C=1}) = 0 in a stratum omits the share; the unit count alone would not."""
    strata = np.repeat([0, 1], [10, 10])
    phase_two = np.zeros(20, dtype=bool)
    phase_two[:3] = True
    phase_two[10:16] = True
    design = families.DesignThinning(
        "two_phase", np.arange(20), strata, "cohort member", (), phase_two=phase_two
    )
    omitted = families.design_preflight(design, (0.5, 0.25))
    assert set(omitted) == {0.25}
    assert "too few phase-two members for the positivity of pi(V)" in omitted[0.25]
    assert "stratum 1" in omitted[0.25]
    # Mutation: without the phase-two count, both shares pass (floor(f 10) >= 2).
    blind = families.DesignThinning("two_phase", np.arange(20), strata, "cohort member", ())
    assert families.design_preflight(blind, (0.5, 0.25)) == {}


def test_t9_design_two_ladder_keeps_whole_matched_sets(
    quick_drift: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Design II: whole matched sets, Part A's reference with sets as units."""
    fit = _matched()
    design = families.design_thinning(fit.data)
    assert design is not None and design.unit == "matched set"
    seen: list[np.ndarray] = []
    original = type(fit.data).subset

    def subset(self: Any, index: Any) -> Any:
        seen.append(np.asarray(index))
        return original(self, index)

    monkeypatch.setattr(type(fit.data), "subset", subset)
    check = learner_assessment(fit, checks=("subsample",), random_state=0).checks[0]
    assert check.flagged is None
    assert "matched sets as units" in check.reading
    sets = np.asarray(fit.data.cluster)
    for index in seen:
        kept_sets = np.unique(sets[index])
        assert np.isin(np.flatnonzero(np.isin(sets, kept_sets)), index).all()


def test_refute_redirects_a_design_ladder() -> None:
    """A tuple subset_fraction on a design redirects (two-phase) or refuses (R-D9)."""
    from cleverly.exceptions import CapabilityError
    from cleverly.validation import refute
    from tests.unit._capability_sweep_support import KINDS

    for kind, text in (("tmle_two_phase", "per-stratum"), ("replicate_brr", "replicate weights")):
        fit = KINDS[kind].build()
        with pytest.raises(CapabilityError, match=text):
            refute(
                fit,
                estimand=next(iter(fit.estimates)),
                tests=("subset",),
                subset_fraction=(0.7, 0.3),
                n_replicates=3,
            )


@pytest.mark.parametrize("family", ["mediation", "survival", "trial"])
def test_every_family_prices_its_refits_or_says_why(
    family: str, request: pytest.FixtureRequest
) -> None:
    """X179-F1: a plan prices the swaps' default-library refits on every family that has them."""
    fixture = {"mediation": "mediation_fit", "survival": "cs_fit", "trial": "atmle_fit"}[family]
    result = request.getfixturevalue(fixture)
    planned = learner_assessment(
        result, checks=("overfit_gap", "drift", "swaps"), plan_only=True, random_state=0
    )
    swaps = planned["swaps"]
    if family == "survival":
        # Main-terms Cox and GLM swaps: no default-library fit to count.
        assert "default_library_fits" not in swaps.values
        assert families.CS_NO_FLEXIBLE_HAZARD in swaps.cannot_show
    else:
        assert swaps.values["default_library_fits"] > 0, swaps.reading
        assert "candidate fits of the default learner library" in swaps.reading
        assert "not priced (" not in swaps.reading, swaps.reading


def test_the_trial_default_library_swap_refits_the_library(
    atmle_fit: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """X179-F1: the "default library" swap refits the library for the outcome and treatment
    learners. ``None`` used to be dropped (the swap refitted the fit's own learners), and then
    reached the fit unresolved; the refit now resolves it as a fit does."""
    from cleverly.estimators import atmle_result
    from cleverly.validation._learner_assessment import _swap_sets

    resolved: list[str] = []
    original = atmle_result.resolve_learner

    def stand_in(spec: Any, *, task: str, **options: Any) -> Any:
        if spec is None:
            # The library itself costs a minute here; a main-terms stand-in shows the route.
            resolved.append(task)
            return LinearRegression() if task == "regression" else LogisticRegression()
        return original(spec, task=task, **options)

    monkeypatch.setattr(atmle_result, "resolve_learner", stand_in)
    built = _swap_sets(atmle_fit, None)
    assert "default library" in built.chosen
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        refitted = built.sets["default library"].refit(atmle_fit.data, random_state=0)
    assert sorted(resolved) == sorted(
        [
            "classification",
            "regression" if atmle_fit.data.family != "binomial" else "classification",
        ]
    )
    assert np.isfinite(next(iter(refitted.estimates.values())).psi)
    resolved.clear()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        built.sets["baseline"].refit(atmle_fit.data, random_state=0)
    assert resolved == []
