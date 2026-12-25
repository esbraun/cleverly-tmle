"""What reads a learned-rule estimate after its variance adds the covariance between folds (X332).

``test_learned_rule_fold_covariance.py`` checks the term and the estimates that carry it. This
module checks each place that builds an estimate, the refits that hold or relearn the rules, the
notes and the plots.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import importlib
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

import cleverly
from cleverly import _support as support_module
from cleverly._summary import vocabulary
from cleverly._support import LEARNED_RULE_REASON, NO_FOLD_COVARIANCE_REASON
from cleverly._support_rows import point_row
from cleverly.bases import Modifiers
from cleverly.estimators import _nuisance as nuisance_module
from cleverly.inference import influence_variance
from cleverly.inference.delta import Transform, implied_correlation, mover_ci
from cleverly.inference.results import transform_estimate
from cleverly.interventions import LearnedRule, NaturalCourse, Static
from cleverly.interventions.learned import freeze_learned_rule
from cleverly.sensitivity import benchmark
from cleverly.validation import refute
from tests.unit._learned_rule_support import (
    COVARIATES,
    NAME,
    assert_reads_experimental,
    fit,
    learned_tmle,
)
from tests.unit.test_learned_rule_fold_covariance import (
    DIRECT,
    KNOWN,
    REPORTS,
    VALUE,
    copied,
    effect_frame,
    fitted,
)

# ``cleverly.validation.refute`` names the function, so read the module by its path.
assessment_module = importlib.import_module("cleverly.validation._learner_assessment")
refute_module = importlib.import_module("cleverly.validation.refute")

pytestmark = pytest.mark.xdist_group("learned_rule_fold_covariance_readers")

# ------------------------------------------------------------------- the construction sites

#: Every place in ``src/cleverly`` that builds an estimate, or changes the value of one, without
#: passing ``folds=``, and why no covariance between folds reaches it.
ARMS = "reads arm means or their contrasts, never a learned rule"
OWN = "an estimator with its own targets, which offers no learned rule"
WAIVED: dict[tuple[str, str], str] = {
    ("effect_curves.py", "score_assessment.estimate"): OWN,
    ("estimators/atmle_result.py", "fit_trial_effect"): OWN,
    ("estimators/atmle_result.py", "refit_trial_effect"): OWN,
    ("estimators/base.py", "TMLEResult._unreported_ratio"): ARMS,
    ("estimators/base.py", "TMLEResult.coefficients"): "coefficients of a working model",
    ("estimators/base.py", "TMLEResult._projection_coefficients"): "coefficients of a projection",
    ("estimators/dose_response.py", "DoseResponseTMLE._target"): OWN,
    ("estimators/iptw.py", "AdaptiveIPTW._assemble"): OWN,
    ("estimators/iptw.py", "AdaptiveIPTW._record.with_error"): OWN,
    ("estimators/mediation.py", "MediationTMLE._static_estimates"): OWN,
    ("estimators/mediation.py", "MediationTMLE._incremental_estimates"): OWN,
    ("estimators/two_phase.py", "_rebuilt"): "two-phase sampling refuses learned rules",
    ("inference/influence.py", "median_estimates"): "each split's variance already holds the term",
    ("inference/influence.py", "ratio_estimates"): ARMS,
    ("longitudinal/blip.py", "BlipProjection._estimates"): OWN,
    ("longitudinal/estimator.py", "LongitudinalResult.coefficients"): OWN,
    ("longitudinal/estimator.py", "_estimates"): OWN,
    ("longitudinal/estimator.py", "_policy_estimates"): OWN,
    ("longitudinal/estimator.py", "_msm_estimates"): OWN,
    ("longitudinal/structural.py", "StructuralNestedMean._estimates.build"): OWN,
    ("sensitivity/_tilt_targeting.py", "targeted_tilt_estimates.report.finish"): ARMS,
    ("sensitivity/missingness.py", "_plugin_spread"): ARMS,
    ("sensitivity/missingness.py", "_tilt_points"): ARMS,
    ("survival/longitudinal_result.py", "build_result.build"): OWN,
    ("survival/result.py", "build_estimates.build"): OWN,
    ("survival/result.py", "_TargetedRisks._derive"): OWN,
    ("survival/result.py", "ContinuousSurvivalResult._restricted"): OWN,
    ("targets/base.py", "TargetContext.finish_unscaled"): "working-model and projection targets",
}
CARRIED = {
    ("estimators/_strata.py", "stratum_mixture"),
    ("estimators/tmle.py", "TMLE._stratum_estimates.embedded"),
    ("estimators/tmle.py", "_average_over_folds"),
    ("estimators/tmle.py", "_with_arm_components"),
    ("inference/influence.py", "make_estimate"),
    ("inference/results.py", "smooth_contrast"),
    ("inference/results.py", "transform_estimate"),
    ("inference/results.py", "ratio_contrast"),
    ("interventions/learned.py", "mean_over_splits"),
    ("targets/base.py", "TargetContext.finish"),
}


def _construction_sites() -> dict[tuple[str, str], bool]:
    """Each function that builds an estimate or replaces its value, and whether it passes on."""
    root = Path(cleverly.__file__).parent
    sites: dict[tuple[str, str], bool] = {}
    for path in sorted(root.rglob("*.py")):

        def visit(node: ast.AST, scope: tuple[str, ...], path: Path = path) -> None:
            if isinstance(node, ast.FunctionDef | ast.ClassDef):
                scope = (*scope, node.name)
            if isinstance(node, ast.Call):
                called = getattr(node.func, "id", getattr(node.func, "attr", ""))
                fields = {keyword.arg for keyword in node.keywords}
                if called in ("ParameterEstimate", "make_estimate") or (
                    called == "replace" and "psi" in fields
                ):
                    key = (path.relative_to(root).as_posix(), ".".join(scope))
                    sites[key] = sites.get(key, True) and "folds" in fields
            for child in ast.iter_child_nodes(node):
                visit(child, scope)

        visit(ast.parse(path.read_text(encoding="utf-8")), ())
    return sites


def test_every_construction_site_carries_the_term_or_says_why_not() -> None:
    """A new way to build an estimate must state what it does with the covariance."""
    sites = _construction_sites()
    assert {key for key, carries in sites.items() if carries} == CARRIED
    assert {key for key, carries in sites.items() if not carries} == set(WAIVED)


# --------------------------------------------------------------- where the term is 0 or scales


class ConstantBlip(RegressorMixin, BaseEstimator):
    """A rule learner that treats every row, whatever it reads."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> ConstantBlip:
        self.fitted_ = True
        return self

    def predict(self, X: Any) -> np.ndarray:
        return np.ones(len(X))


@pytest.mark.parametrize("report", REPORTS)
def test_a_constant_rule_adds_nothing(report: str) -> None:
    ours, today = (
        fit(
            effect_frame(),
            learned_rule=LearnedRule(loss="blip", learner=ConstantBlip(), fold_covariance=on),
            **REPORTS[report],
        )[NAME]
        for on in (True, False)
    )
    assert np.all(ours.folds.transfers[0] == 0.0) and today.folds is None
    assert (ours.psi, ours.variance, ours.ci) == (today.psi, today.variance, today.ci)


@pytest.mark.parametrize("report", REPORTS)
def test_the_term_scales_with_the_square_of_the_outcome(report: str) -> None:
    frame = effect_frame(outcome="continuous")
    learner = make_pipeline(
        PolynomialFeatures(2, interaction_only=True, include_bias=False), LinearRegression()
    )
    large = frame.assign(Y=10.0 * frame["Y"])
    one, ten = (
        fit(data, outcome_learner=learner, q_bounds=(0.0, top), **REPORTS[report])[NAME]
        for data, top in ((frame, 15.0), (large, 150.0))
    )
    assert abs(one.folds.covariance) > 1e-9
    assert ten.folds.covariance == pytest.approx(100.0 * one.folds.covariance, rel=1e-6)


def test_the_arm_leverage_label_stays_and_no_multiplier_reaches_the_term() -> None:
    """A learned rule takes the sparse-arm label alone, so the term is added unscaled."""
    value = fitted("fold_evaluated")[NAME]
    assert value.leverage is None
    assert value.variance == value.folds.influence_variance + value.folds.added


# ------------------------------------------------------------------------ frozen replays


def test_a_frozen_replay_keeps_the_term_on_its_own_folds_only() -> None:
    result = fit(effect_frame())
    frozen = freeze_learned_rule(result)
    same = fit(effect_frame(), learned_rule=frozen)
    assert same[NAME].std_error == pytest.approx(result[NAME].std_error, rel=1e-12)
    assert same[NAME].folds.added > 0.0
    other = fit(effect_frame(), learned_rule=frozen, random_state=1)
    assert other[NAME].folds is None


# ------------------------------------------------------------------------ containment


def _limits(
    means: tuple[float, float], variances: tuple[float, float], difference: float
) -> tuple[float, float]:
    """The interval of a difference of two means from their logit intervals, by hand."""
    parts = []
    for mean, variance in zip(means, variances, strict=True):
        half = 1.959964 * np.sqrt(variance) / (mean * (1.0 - mean))
        parts.append((float(expit(logit(mean) - half)), float(expit(logit(mean) + half))))
    correlation = implied_correlation(difference, *variances)
    return mover_ci(means[0], parts[0], means[1], parts[1], correlation=correlation)


def _shortfalls(low: float, high: float, *, learned: int, draws: int = 20_000) -> np.ndarray:
    """How far each longer interval falls inside today's, as a share of today's length.

    The curves of the two means have a correlation of 0 to .95, as those of a learned rule and a
    known regime do: both read the outcomes of the rows that the two treat alike.
    """
    rng = np.random.default_rng(3)
    short = np.empty(draws)
    for index in range(draws):
        means = tuple(rng.uniform(low, high, 2))
        first, second = (0.7 * m * (1.0 - m) / 1_000 * rng.uniform(0.5, 4.0) for m in means)
        curves = first + second - 2.0 * rng.uniform(0.0, 0.95) * np.sqrt(first * second)
        added = rng.uniform(0.0, 1.5, 2) * (first, second)
        if learned == 1:
            added[1] = 0.0
            extra = added[0]
        else:
            extra = rng.uniform(0.0, 2.0) * added.sum()
        today = _limits(means, (first, second), curves)
        ours = _limits(means, (first + added[0], second + added[1]), curves + extra)
        assert np.all(np.isfinite(ours))
        short[index] = max(ours[0] - today[0], today[1] - ours[1]) / (today[1] - today[0])
    return short


def test_a_difference_of_two_risks_contains_todays_interval_for_common_outcomes() -> None:
    """One learned value beside a known regime, with both means in .1 to .9."""
    assert _shortfalls(0.1, 0.9, learned=1).max() <= 1e-9


def test_a_rare_outcome_can_shorten_one_side_a_little() -> None:
    """With a mean near 0 and a standard error as large, the upper end moves inward."""
    assert _shortfalls(0.002, 0.03, learned=1).max() < 0.006
    difference = 0.01**2 + 0.12**2 - 2.0 * 0.8 * 0.01 * 0.12
    today = _limits((0.01, 0.5), (0.01**2, 0.12**2), difference)
    ours = _limits((0.01, 0.5), (0.011**2, 0.12**2), difference + 0.000021)
    assert today[1] == pytest.approx(-0.313776, abs=1e-5)
    assert ours[1] == pytest.approx(-0.315870, abs=1e-5)


def test_an_end_can_move_inward_when_the_curves_are_negatively_correlated() -> None:
    """The containment is no general property of MOVER, not even for common outcomes."""
    today = _limits((0.12, 0.12), (0.0025, 0.01), 0.0175)
    ours = _limits((0.12, 0.12), (0.0036, 0.01), 0.0186)
    assert today[0] == pytest.approx(-0.385020, abs=1e-5)
    assert ours[0] == pytest.approx(-0.384542, abs=1e-5)
    assert ours[1] - ours[0] > today[1] - today[0]


def test_two_learned_values_keep_finite_limits_when_the_correlation_is_clipped() -> None:
    clipped = implied_correlation(0.5, 4.0, 1.0)
    assert clipped == 1.0
    assert np.all(np.isfinite(_shortfalls(0.3, 0.7, learned=2, draws=5_000)))


def test_a_clustered_interval_contains_the_curve_s() -> None:
    frame = effect_frame(600, 2)
    frame["c"] = np.arange(600) // 6
    columns = {"outcome": "Y", "treatment": "A", "covariates": COVARIATES, "id": "c"}
    ours, today = (
        learned_tmle(learned_rule=LearnedRule(fold_covariance=on)).fit(frame, **columns).single()
        for on in (True, False)
    )
    value, bare = ours[NAME], today[NAME]
    assert value.folds.added > 0.0
    assert value.folds.influence_variance == pytest.approx(bare.variance, rel=1e-12)
    assert value.ci[0] < bare.ci[0] < bare.ci[1] < value.ci[1]


def test_a_clustered_weighted_stacked_fit_keeps_its_centring_mass() -> None:
    """The curve's part is recomputed on the clusters' weight, as without the term."""
    rng = np.random.default_rng(5)
    frame = effect_frame(480, 5)
    frame["c"] = np.r_[np.repeat(np.arange(100), 2), 100 + np.repeat(np.arange(4), 70)]
    frame["weight"] = np.where(frame["c"] < 100, 0.3, 3.0) * rng.uniform(0.8, 1.2, 480)
    columns = {"outcome": "Y", "treatment": "A", "covariates": COVARIATES, "id": "c"}
    ours, today = (
        learned_tmle(
            cv_evaluation=False,
            learned_rule=LearnedRule(fold_covariance=on),
            interventions=[Static(1.0, name="all")],
            estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        )
        .fit(frame, weights="weight", weights_estimated=False, **columns)
        .single()
        for on in (True, False)
    )
    for name in (NAME, DIRECT):
        value, bare = ours[name], today[name]
        assert value.folds.influence_variance == pytest.approx(bare.variance, rel=1e-12)
        assert value.variance == value.folds.variance
        np.testing.assert_array_equal(value.centring, bare.centring)
        for part, plain in zip(value.components or (), bare.components or (), strict=True):
            own = part.variance if part.folds is None else part.folds.influence_variance
            assert own == pytest.approx(plain.variance, rel=1e-12)
    assert any(part.folds is not None for part in ours[DIRECT].components)
    built = ours.contrast(lambda p: p[0] - p[1], [NAME, KNOWN])
    assert built.folds.influence_variance == pytest.approx(today[DIRECT].variance, rel=1e-6)
    # Control: the variance on one mass per row is another number.
    plain = influence_variance(ours[NAME].influence_curve, frame["c"].to_numpy())
    assert plain != pytest.approx(today[NAME].variance, rel=1e-2)


@pytest.mark.parametrize("arm", [0.0, 1.0])
def test_the_direct_contrast_reads_three_full_variances(arm: float) -> None:
    """A stacked risk difference and ``result.contrast()`` give one interval.

    With the curve's variance for the learned mean alone, the implied correlation of this sample
    is clipped and the direct interval against treating no one is 18% shorter.
    """
    result = fit(
        effect_frame(200, 6),
        interventions=[Static(arm, name="known")],
        estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        **REPORTS["stacked"],
    )
    direct = result["ate_learned_rule[learned rule vs known]"]
    built = result.contrast(lambda p: p[0] - p[1], [NAME, "ey_known_regime[known]"])
    assert direct.folds.added > 0.0 and direct.interval_scale == "mover"
    assert direct.ci == pytest.approx(built.ci, abs=1e-8)


def test_the_direct_contrast_over_splits_reads_the_split_means() -> None:
    """The two means it stores are averaged over the splits, as the difference is."""
    result = fit(
        effect_frame(200, 6),
        repeats=3,
        interventions=[Static(1.0, name="all")],
        **REPORTS["stacked"],
    )
    direct = result[DIRECT]
    contrast = result.contrast(lambda p: p[0] - p[1], [NAME, KNOWN])
    for part, name in zip(direct.components, (NAME, KNOWN), strict=True):
        assert part.psi == pytest.approx(result[name].psi, abs=1e-12)
        assert part.variance == pytest.approx(result[name].variance, rel=1e-12)
    assert direct.interval_scale == contrast.interval_scale == "mover"
    np.testing.assert_allclose(direct.ci, contrast.ci, atol=1e-8)
    assert direct.pvalue == pytest.approx(contrast.pvalue, abs=1e-8)


def test_a_stratum_s_direct_contrast_reads_them_too() -> None:
    frame = effect_frame(600, 6)
    frame["S"] = np.arange(600) % 2
    result = (
        learned_tmle(
            interventions=[Static(0.0, name="known")],
            estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
            **REPORTS["stacked"],
        )
        .fit(frame, outcome="Y", treatment="A", covariates=(*COVARIATES, "S"), strata="S")
        .single()
    )
    added = []
    for stratum in ("[S=0]", "[S=1]"):
        direct = result[f"ate_learned_rule[learned rule vs known]{stratum}"]
        names = [f"{NAME}{stratum}", f"ey_known_regime[known]{stratum}"]
        built = result.contrast(lambda p: p[0] - p[1], names)
        assert direct.interval_scale == "mover"
        assert direct.ci == pytest.approx(built.ci, abs=1e-8)
        added.append(direct.folds.added)
    assert max(added) > 0.0


def test_a_transform_scales_the_term_by_its_slope_squared() -> None:
    value = fitted("fold_evaluated")[NAME]
    mapped = transform_estimate(
        value, Transform("three times", lambda x: 3.0 * x, lambda x: x / 3.0)
    )
    assert mapped.folds.covariance == pytest.approx(9.0 * value.folds.covariance)


# ------------------------------------------------------------------------ the refits


@functools.cache
def _pair() -> tuple[Any, Any]:
    """One fit with the term, and the same fit without it."""
    ours, today = (
        fit(
            effect_frame(),
            learned_rule=LearnedRule(fold_covariance=on),
            interventions=[Static(1.0, name="all")],
            estimands=("ey_learned_rule", "ate_learned_rule"),
        )
        for on in (True, False)
    )
    assert ours[NAME].std_error > 1.01 * today[NAME].std_error
    return ours, today


def _report(result: Any, test: str, estimand: str = NAME, **options: Any) -> Any:
    report = refute(
        result, estimand=estimand, tests=(test,), n_replicates=3, random_state=7, **options
    )
    return report.tests[0]


def test_the_subset_test_and_its_ladder_read_the_curve_s_error() -> None:
    """The refits hold the fold rules, so their scatter carries no covariance between folds."""
    ours, today = (_report(r, "subset", subset_fraction=(0.5, 0.8)) for r in _pair())
    names = [item.name for item in dataclasses.fields(ours)]
    assert ours.statistic is not None and "statistic_pvalue" in names
    for name in names:
        assert repr(getattr(ours, name)) == repr(getattr(today, name)), name


def test_the_placebo_learns_its_rules_again_and_keeps_its_verdict() -> None:
    ours, today = (_report(r, "placebo", DIRECT) for r in _pair())
    assert list(ours.values) == list(today.values)
    assert ours.statistic == today.statistic
    assert ours.statistic_pvalue == today.statistic_pvalue is not None
    # Each refit learns its rules, so its own standard error holds the term.
    pairs = list(zip(ours.standard_errors, today.standard_errors, strict=True))
    assert all(full >= curve for full, curve in pairs) and any(
        full > 1.01 * curve for full, curve in pairs
    )


def test_the_noise_shift_is_in_units_of_the_reported_error() -> None:
    pair = _pair()
    ours, today = (_report(r, "random_common_cause") for r in pair)
    assert list(ours.values) == list(today.values)
    label, spread = ours.extras[0]
    assert label.endswith("(SE units)")
    raw = [
        test.extras[0][1] * r[NAME].std_error for test, r in zip((ours, today), pair, strict=True)
    ]
    assert raw[0] == pytest.approx(raw[1], rel=1e-9)
    assert spread < 0.99 * today.extras[0][1]


def test_a_changed_outcome_or_treatment_drops_the_pairs_of_a_frozen_rule() -> None:
    estimator = copy.copy(_pair()[0].estimator)
    estimator.learned_rule = freeze_learned_rule(_pair()[0])
    assert estimator.learned_rule.pair_rules is not None
    replay = refute_module._in_place_replay(estimator)
    assert replay.learned_rule.pair_rules is None and replay.learned_rule.pair_folds == ()


def test_a_refit_that_reads_a_point_fits_no_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []
    original = nuisance_module.check_pair_support

    def counted(*args: Any) -> None:
        calls.append(1)
        original(*args)

    monkeypatch.setattr(nuisance_module, "check_pair_support", counted)
    result = fit(
        effect_frame(),
        estimands=("ey_optimal_rule",),
        interventions=[],
    )
    assert len(calls) == 1
    benchmark(result, ["W2"], estimand="ey_optimal_rule[learned rule]", random_state=0)
    assert len(calls) == 1
    # Control: the same short refit with the pairs fits them.
    learned_tmle(estimands=("ey_optimal_rule",)).fit(result.data)
    assert len(calls) == 2
    shared = assessment_module._shared_estimator(_pair()[0], 0.5, 0)
    assert shared.learned_rule.fold_covariance is False


def test_the_benchmark_runs_on_a_fit_with_the_term() -> None:
    modifiers = Modifiers(["W1"], domains={"W1": (-1.0, 1.0)})
    ours, today = (
        benchmark(
            fit(
                effect_frame(),
                learned_rule=LearnedRule(loss="ep", modifiers=modifiers, fold_covariance=on),
            ),
            ["W2"],
            estimand=NAME,
            random_state=0,
        )
        for on in (True, False)
    )
    assert (ours.cf_y, ours.cf_d) == (today.cf_y, today.cf_d)


# ------------------------------------------------------------------------ the notes


def _codes(result: Any) -> list[str]:
    return [item.code for item in result.summary().notes]


@pytest.mark.parametrize("report", REPORTS)
def test_a_copied_comparator_gets_a_note(report: str) -> None:
    result = copied(report)
    assert result.summary().note("copied_comparator").text == (
        f"{DIRECT}: The learned rule gave the same treatment as the comparator on every row of "
        "this fit, so their difference is zero in this fit."
    )
    # Control: a rule that differs in one row gets none, though the difference is near 0.
    assert "copied_comparator" not in _codes(copied(report, 1))


def test_the_note_reads_each_stratum_and_the_observed_treatment() -> None:
    frame = effect_frame()
    frame["S"] = (np.arange(len(frame)) % 2).astype(float)
    rule = freeze_learned_rule(
        learned_tmle(estimands=("ey_learned_rule",))
        .fit(frame, outcome="Y", treatment="A", covariates=(*COVARIATES, "S"))
        .single()
    )
    treat = np.where(frame["S"] == 1.0, 1, np.arange(len(frame)) % 4 == 0).astype(np.int8)
    rule = replace(rule, treat=treat, pair_rules=None, pair_folds=())
    result = (
        learned_tmle(
            learned_rule=rule,
            interventions=[Static(1.0, name="all")],
            estimands=("ey_learned_rule", "ey_known_regime", "ate_learned_rule"),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=(*COVARIATES, "S"), strata="S")
        .single()
    )
    text = result.summary().note("copied_comparator").text
    assert "[S=1.0]" in text and "[S=0.0]" not in text and "every row of the stratum" in text
    observed = replace(rule, treat=frame["A"].to_numpy().astype(np.int8))
    natural = (
        learned_tmle(
            learned_rule=observed,
            interventions=[NaturalCourse()],
            estimands=("ey_learned_rule", "ate_learned_rule"),
        )
        .fit(frame, outcome="Y", treatment="A", covariates=(*COVARIATES, "S"))
        .single()
    )
    # The natural course averages the observed outcomes, so equal treatments leave a difference.
    assert natural["ate_learned_rule[learned rule vs natural course]"].psi != 0.0
    assert "copied_comparator" not in _codes(natural)


def test_the_summary_names_both_parts_of_the_standard_error() -> None:
    ours, today = _pair()
    text = ours.summary().note("fold_covariance").text
    assert text.endswith(
        f"it would be {ours[NAME].curve_std_error:.3g} and {ours[DIRECT].curve_std_error:.3g}."
    )
    assert "fold_covariance" not in _codes(today)


# ------------------------------------------------------------------------ the plots


def test_the_influence_plot_says_what_the_variance_adds() -> None:
    from cleverly.plotting import _diagnostics

    ours, today = _pair()
    curve = np.asarray(ours[NAME].influence_curve)
    total = float(np.sum((curve - curve.mean()) ** 2))

    def said(result: Any) -> str:
        return str(_diagnostics._variance_gap(result[NAME], result, total, curve.size, curve.size))

    assert "adds the covariance between the folds that learned its rule" in said(ours)
    assert "folds that learned" not in said(today)


def test_the_forest_plot_draws_the_reported_interval() -> None:
    pytest.importorskip("matplotlib")
    from cleverly.plotting import forest

    result = fitted("fold_evaluated")
    figure = forest(result)
    drawn = np.concatenate(
        [
            np.asarray(segment, dtype=float)[:, 0]
            for ax in figure.axes
            for collection in ax.collections
            if hasattr(collection, "get_segments")
            for segment in collection.get_segments()
        ]
    )
    for name in (VALUE, KNOWN, DIRECT):
        for limit in result[name].ci:
            assert np.min(np.abs(drawn - limit)) < 1e-9
    bare = result[VALUE].folds.influence_variance
    assert np.min(np.abs(drawn - (result[VALUE].psi - 1.96 * np.sqrt(bare)))) > 1e-4


# ------------------------------------------------------------------------ the support key


def _qualifier(result: Any) -> bool:
    return "no_fold_covariance" in result.config.support_key.qualifiers


def test_a_fit_without_the_term_reads_experimental() -> None:
    ours, today = _pair()
    assert not _qualifier(ours) and _qualifier(today)
    assert today[NAME].support.label == "experimental"
    # Only the fit without the term says that its standard error leaves the covariance out.
    assert ours[NAME].support.reason == LEARNED_RULE_REASON
    assert today[NAME].support.reason == f"{LEARNED_RULE_REASON} {NO_FOLD_COVARIANCE_REASON}"
    two = fit(effect_frame(), n_folds=2)
    assert _qualifier(two) and two[NAME].support.label == "experimental"
    # No key holds it in sample, where there are no folds.
    whole = fit(effect_frame(), cross_fit=False, cv_evaluation=False)
    assert not _qualifier(whole)


def test_a_row_for_the_family_would_change_the_label(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mutation control: with a withdrawn row back, the default fold-evaluated fit is supported."""
    row = point_row(
        "T24", ("learned-rule-cvtmle",), families=("P11",), splitting=("fold_evaluated",)
    )
    frame = effect_frame()
    assert_reads_experimental(fit(frame).estimates)
    rows = (*support_module.registered_rows(), row)
    monkeypatch.setattr(support_module, "registered_rows", lambda: rows)
    assert fit(frame)[NAME].support.label == "supported"


@pytest.mark.parametrize("beside", [Static(1), NaturalCourse()])
def test_each_name_keeps_its_reason_when_it_is_retargeted_alone(beside: Any) -> None:
    """A retarget that names one value or contrast keeps the family of its fit, and its reason."""
    result = fit(effect_frame(), interventions=[beside])
    assert_reads_experimental(result.estimates)
    stems = {name.split("[")[0] for name in result.estimates}
    assert len(stems) == 3
    for stem in stems:
        alone, _ = result.estimator.retarget(result.data, result.nuisance, estimands=(stem,))
        assert_reads_experimental(alone)


def test_the_summary_says_why_in_plain_words() -> None:
    sentence = vocabulary.EXPERIMENTAL_REASONS["learned_rule"].split("{names}")[0]
    assert sentence in " ".join(str(fit(effect_frame()).summary()).split())


def test_a_replay_on_other_folds_reads_experimental() -> None:
    result = fit(effect_frame())
    frozen = freeze_learned_rule(result)
    assert not _qualifier(fit(effect_frame(), learned_rule=frozen))
    other = fit(effect_frame(), learned_rule=frozen, random_state=1)
    assert _qualifier(other) and other[NAME].support.label == "experimental"
