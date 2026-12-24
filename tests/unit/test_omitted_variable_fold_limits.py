"""Fold-evaluated omitted-variable limits, including ordinary median fits (X325)."""

from __future__ import annotations

from dataclasses import replace
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.estimators import TMLE
from cleverly.exceptions import CapabilityError
from cleverly.inference import interval_reference
from cleverly.interventions import Static
from cleverly.sensitivity import omitted_variable as ov
from tests.unit import _learned_rule_support as support
from tests.unit.test_omitted_variable_part_g import TableProbability

pytestmark = pytest.mark.filterwarnings("ignore")


@cache
def _fit(
    name: str = "ate",
    *,
    design: str = "iid",
    repeats: int = 1,
    stopping: bool = False,
    targeting: str = "pooled",
    fold: bool = True,
    alpha: float = 0.05,
) -> Any:
    j, k = np.divmod(np.arange(240), 8)
    w = j % 2
    a = (k < 4).astype(int)
    y = ((3 * k + j) % 7 < 2 + a + w).astype(int)
    frame = pd.DataFrame({"J": j, "W": w, "A": a, "Y": y})
    options: dict[str, Any] = {}
    if design == "unequal":
        frame = frame.iloc[:-2]
    elif design == "strata":
        frame["S"] = j % 3
        plan = PointTreatment(outcome="Y", treatment="A", adjustment=("W", "S"), strata=("S",))
        return (
            CausalStudy(frame, design=plan)
            .identify(ATE())
            .estimate(
                outcome_learner=LogisticRegression(),
                treatment_learner=LogisticRegression(),
                cross_fit=True,
                n_folds=3,
                cv_evaluation=True,
                simultaneous=False,
                random_state=0,
            )
        )
    elif design != "iid":
        options["id"] = "J"
        if design == "weighted":
            frame = frame.loc[k >= w].copy()
            frame["weight"] = 8 / (8 - frame.W)
            options["weights"] = "weight"
        elif design == "conditional":
            frame["weight"] = np.where(a == int(name == "att"), 1, 1 + w)
            options["weights"] = "weight"
    stop = {"step_bound": 0.01, "stopping": "sample_size"} if stopping else {}
    return (
        TMLE(
            outcome_learner=LogisticRegression(),
            treatment_learner=LogisticRegression(),
            cross_fit=True,
            n_folds=3,
            targeting_scheme=targeting,
            cv_evaluation=fold,
            estimands=(name,),
            simultaneous=False,
            random_state=0,
            repeats=repeats,
            alpha_sig=alpha,
            **stop,
        )
        .fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=["W"],
            **options,
        )
        .single()
    )


def _bound(result: Any, v: float, name: str = "ate", level: float = 0.975) -> Any:
    return ov.omitted_variable_bounds(result, name, cf_y=v, cf_d=v, rho=1, level=level)


@pytest.mark.parametrize(
    ("design", "stem", "alpha"),
    [
        ("iid", "ate", 0.05),
        ("unequal", "ate", 0.10),
        ("unequal", "ey1", 0.05),
        ("cluster", "ate", 0.05),
        ("weighted", "ate", 0.10),
        ("conditional", "att", 0.05),
        ("conditional", "atc", 0.05),
        ("strata", "ate", 0.05),
    ],
)
def test_matching_one_sided_level_recovers_each_interval(
    design: str, stem: str, alpha: float
) -> None:
    result = _fit(stem, design=design, alpha=alpha)
    if design == "strata":
        assert "ate" in result.estimates and len(result.estimates) == 4
    for name, estimate in result.estimates.items():
        assert estimate.covariance_rule == "fold_evaluated"
        if design == "cluster":
            assert estimate.reference_df == 27
        if stem == "ey1":
            assert estimate.interval_scale == "range_logit"
        matched = _bound(result, 0, name, 1 - alpha / 2)
        assert (matched.ci_lower, matched.ci_upper) == pytest.approx(estimate.ci, abs=1e-12)
        assert _bound(result, 0, name, 0.90).ci_lower > matched.ci_lower


def _never(*args: Any, **kwargs: Any) -> Any:
    pytest.fail("a withheld limit reached the limit calculation or its reference reading")


def test_stopping_conflict_survives_changes_of_the_median(monkeypatch: pytest.MonkeyPatch) -> None:
    result = _fit(repeats=3, stopping=True)
    draws = ov._bound_draws(result, "ate", "auto")
    psi = np.array([d.psi for d in draws])
    scale = np.array([d.elements.max_bias for d in draws])
    assert result["ate"].residual_margin == pytest.approx(0.00193045, abs=1e-5)
    assert max(abs(d.curve.mean()) for d in draws) == pytest.approx(0.00285520, abs=1e-5)
    assert np.argsort(psi)[1] == 1
    assert np.argsort(psi - scale)[1] == 0
    root = brentq(lambda v: np.median(psi - v / np.sqrt(1 - v) * scale), 0, 0.9)
    for operation in ("_clamped_limit", "_signed_limit_gap", "_limit_reading"):
        monkeypatch.setattr(ov, operation, _never)
    for v in (0.0, 1e-10, (np.sqrt(5) - 1) / 2):
        bound = _bound(result, v)
        shift = v / np.sqrt(1 - v) * scale
        assert bound.lower == pytest.approx(np.median(psi - shift))
        assert bound.upper == pytest.approx(np.median(psi + shift))
        assert bound.robustness_value == pytest.approx(root)
        assert bound.limit_refusal.key == "fold_median_stopping"
        assert bound.limit_reading is bound.rva_reading is None
        assert bound.limit_clamped == (False, False)
        assert bound._ci_lower is bound._ci_upper is bound._robustness_value_ci is None
        for accessor in (
            "ci_lower",
            "ci_upper",
            "robustness_value_ci",
            "plugin_interval_lower",
            "plugin_interval_upper",
            "robustness_value_plugin_interval",
        ):
            with pytest.raises(CapabilityError, match="declared stopping rule"):
                getattr(bound, accessor)
    value = ov.robustness_value(result, "ate", rho=1, level=0.975)
    assert value["rv"] == pytest.approx(root)
    assert value["limit_refusal"] == bound.limit_refusal.text


def _scale(p: np.ndarray) -> float:
    # Joint law in (W, A, Y) order. Refit both saturated regressions after moving mass.
    law = p.reshape(2, 2, 2) / p.sum()
    wa = law.sum(axis=2)
    w = wa.sum(axis=1)
    q = law[:, :, 1] / wa
    g = wa[:, 1] / w
    sigma2 = np.sum(wa * q * (1 - q))
    nu2 = w @ (1 / g + 1 / (1 - g))
    return float(np.sqrt(sigma2 * nu2))


def test_ordinary_bias_curve_differentiates_the_saturated_law() -> None:
    counts = np.array([21, 9, 4, 6, 5, 5, 8, 22])
    w, a, y = np.unravel_index(np.repeat(np.arange(8), counts), (2, 2, 2))
    frame = pd.DataFrame({"W": w, "A": a, "Y": y})
    result = (
        TMLE(
            outcome_learner=TableProbability([[0.3, 0.6], [0.5, 22 / 30]]),
            treatment_learner=TableProbability([0.25, 0.75], treatment=True),
            cross_fit=False,
            estimands=("ate",),
            simultaneous=False,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A", covariates=["W"])
        .single()
    )
    elements = ov.sensitivity_elements(result, "ate")
    p = counts / counts.sum()
    assert elements.max_bias == pytest.approx(_scale(p), abs=1e-10)
    assert np.std(elements.psi_sigma2) > 0.01
    assert np.std(elements.psi_nu2) > 0.01
    derivative = [(_scale(p + d) - _scale(p - d)) / 2e-6 for d in 1e-6 * np.eye(8)]
    np.testing.assert_allclose(elements.psi_max_bias, np.repeat(derivative, counts), atol=1e-8)


def _variance(curve: np.ndarray, folds: list[np.ndarray], cluster: Any, mass: np.ndarray) -> float:
    """Work on full-sample sums, independent of the fold implementation."""
    if cluster is None:
        return float(curve @ curve / len(curve) ** 2)
    variance = 0.0
    for rows in folds:
        _, index = np.unique(cluster[rows], return_inverse=True)
        totals = np.bincount(index, curve[rows])
        weights = np.bincount(index, mass[rows])
        read = (weights > 0) | (np.bincount(index, np.abs(curve[rows])) > 0)
        shares = weights[read] / weights.sum()
        terms = (totals[read] - shares * totals.sum()) / (1 - shares)
        m = len(terms)
        variance += (m - 1) / m * (terms @ terms)
    return float(variance / len(curve) ** 2)


def _reference(
    result: Any, draws: Any, name: str, k: float, side: int, mutation: str = ""
) -> float:
    estimate = result[name]
    data = result.data
    mass = np.asarray(data.weights)
    if name in ("att", "atc") and mutation != "total":
        mass = mass * (np.asarray(data.treatment) == int(name == "att"))
    points, variances = [], []
    for i, draw in enumerate(draws):
        repeat = result.repeats[0 if mutation == "first" else i]
        folds = [np.asarray(rows) for _, rows in repeat.nuisance.folds]
        if mutation == "pool":
            folds = [np.arange(data.n)]
        bias = side * k * draw.elements.psi_max_bias
        if mutation == "wrong sign":
            bias = -bias
        if mutation == "one summand":
            for rows in folds:
                factor = data.n / (len(rows) * len(folds))
                bias[rows] *= factor
        base = draw.curve.copy()
        if mutation == "double scale":
            for rows in folds:
                factor = data.n / (len(rows) * len(folds))
                base[rows] *= factor
                bias[rows] *= factor
        curve = base + bias
        variance = _variance(curve, folds, data.cluster, mass)
        if mutation == "orthogonal":
            variance = _variance(draw.curve, folds, data.cluster, mass) + _variance(
                bias, folds, data.cluster, mass
            )
        points.append(draw.psi + side * k * draw.elements.max_bias)
        variances.append(variance)
    combine = np.mean if mutation == "mean" else np.median
    center = float(combine(points))
    displacement = 0 if mutation == "no displacement" else (np.array(points) - center) ** 2
    variance = float(combine(np.array(variances) + displacement))
    if estimate.leverage is not None and estimate.leverage.scales_variance:
        variance *= estimate.leverage.multiplier
    read = interval_reference(
        estimate,
        level=0.975,
        sided="one",
        psi=center,
        std_error=np.sqrt(variance),
        influence_curve=curve if len(draws) == 1 else None,
        margin=estimate.residual_margin,
    )
    return read.lower if side < 0 else read.upper


@pytest.mark.parametrize(
    ("design", "name", "repeats", "mutations"),
    [
        ("unequal", "ate", 1, ("double scale", "one summand", "orthogonal", "wrong sign")),
        ("conditional", "att", 1, ("total", "pool")),
        ("conditional", "atc", 1, ("total", "pool")),
        ("weighted", "ate", 3, ("first", "pool")),
        ("iid", "ate", 3, ("mean", "no displacement")),
    ],
)
def test_signed_fold_limits(
    design: str, name: str, repeats: int, mutations: tuple[str, ...]
) -> None:
    result = _fit(name, design=design, repeats=repeats)
    draws = ov._bound_draws(result, name, "auto")
    assert len(draws) == repeats
    if design == "weighted":
        # Each repeat reads the same 30 clusters with three fold means removed.
        assert result[name].reference_df == 27
        assert len({tuple(np.sort(r.nuisance.folds[0][1])) for r in result.repeats}) == repeats
    assert all(not d.widened for d in draws)
    zero = _bound(result, 0, name)
    assert (zero.ci_lower, zero.ci_upper) == pytest.approx(result[name].ci, abs=1e-12)
    bound = _bound(result, 0.2, name)
    k = 0.2 / np.sqrt(0.8)
    for side, actual in [(-1, bound.ci_lower), (1, bound.ci_upper)]:
        expected = _reference(result, draws, name, k, side)
        assert actual == pytest.approx(expected, abs=1e-12)
        for mutation in mutations:
            mutant = _reference(result, draws, name, k, side, mutation)
            assert abs(mutant - expected) > 1e-10, mutation
    if repeats > 1:
        root = brentq(lambda v: _reference(result, draws, name, v / np.sqrt(1 - v), -1), 0, 0.5)
        assert bound.robustness_value_ci == pytest.approx(root, abs=1e-10)
        assert ov.robustness_value(result, name, level=0.975)["rva"] == pytest.approx(
            root, abs=1e-10
        )


@pytest.mark.parametrize("fold", [False, True])
def test_known_regime_follows_its_own_headline(fold: bool) -> None:
    from tests.unit.test_learned_rule_contrast import KNOWN, REDUCTION, _reduction

    learned, standalone = _reduction(fold, leveraged=False)
    name = REDUCTION[KNOWN]
    assert (learned[KNOWN].covariance_rule == "fold_evaluated") is fold
    for fit, key in ((learned, KNOWN), (standalone, name)):
        zero = _bound(fit, 0, key)
        assert (zero.ci_lower, zero.ci_upper) == pytest.approx(fit[key].ci, abs=1e-12)
    a = _bound(learned, 0.05, KNOWN)
    b = _bound(standalone, 0.05, name)
    assert (a.ci_lower, a.ci_upper) == pytest.approx((b.ci_lower, b.ci_upper), abs=1e-10)


def test_learned_split_means_stay_one_draw() -> None:
    result = support.fit(interventions=[Static(1)], repeats=2)
    for name in result.estimates:
        (draw,) = ov._bound_draws(result, name, "auto")
        assert draw.psi == pytest.approx(np.mean([repeat.psi[name] for repeat in result.repeats]))
        zero = _bound(result, 0, name)
        assert (zero.ci_lower, zero.ci_upper) == pytest.approx(result[name].ci, abs=1e-12)
        positive = _bound(result, 0.05, name)
        assert positive.ci_lower < positive.lower < positive.upper < positive.ci_upper


@pytest.mark.parametrize(("fold", "repeats"), [(True, 1), (False, 3)])
def test_admitted_widening_and_reference_curve(
    fold: bool, repeats: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    result = _fit(stopping=True, fold=fold, repeats=repeats)
    estimate = result["ate"]
    draws = ov._bound_draws(result, "ate", "auto")
    margin = estimate.residual_margin if fold else max(abs(d.curve.mean()) for d in draws)
    assert estimate.rule_widened
    assert (estimate.covariance_rule == "fold_evaluated") is fold
    calls = []

    def capture(headline: Any, **kwargs: Any) -> Any:
        assert headline is estimate
        calls.append(kwargs)
        return interval_reference(headline, **kwargs)

    monkeypatch.setattr(ov, "bound_limits", capture)
    for v in (0, 0.05):
        calls.clear()
        bound = _bound(result, v)
        assert bound.ci_lower < bound.lower <= bound.upper < bound.ci_upper
        if fold and v == 0:
            assert (bound.ci_lower, bound.ci_upper) == pytest.approx(estimate.ci, abs=1e-12)
        for side, call in zip((-1, 1), calls[:2], strict=True):
            assert call["margin"] == pytest.approx(margin, abs=1e-14)
            if fold:
                d = draws[0]
                k = v / np.sqrt(1 - v)
                expected = d.curve + side * k * d.elements.psi_max_bias
                np.testing.assert_allclose(call["influence_curve"], expected)
                assert estimate.leverage.scales_variance
                assert call["std_error"] == pytest.approx(
                    np.sqrt(estimate.leverage.multiplier) * np.linalg.norm(expected) / len(expected)
                )
            else:
                assert call["influence_curve"] is None


@pytest.mark.parametrize("design", ["iid", "cluster"])
def test_even_widened_repeats_still_withhold_limits(design: str) -> None:
    result = _fit(design=design, stopping=True, repeats=2)
    bound = _bound(result, 0.05)
    assert bound.limit_refusal.key == "fold_median_stopping"
    assert bound.lower < bound.psi < bound.upper
    assert bound.robustness_value > 0


@pytest.mark.parametrize("stopping", [True, False])
def test_limit_readings_in_summaries_assessment_and_point_contour(stopping: bool) -> None:
    import matplotlib.pyplot as plt

    result = _fit(stopping=stopping, repeats=3)
    settings = {"estimand": "ate", "level": 0.975}
    arguments = {
        "omitted_confounding": {**settings, "cf_y": 0.05, "cf_d": 0.05},
        "robustness_value": settings,
    }
    bound = _bound(result, 0.05)
    value = result.sensitivity.robustness_value(**settings)
    report = result.sensitivity.run_all(arguments=arguments)
    detail = report["robustness_value"].detail
    assert f"[{bound.lower:.4g}, {bound.upper:.4g}]" in report["omitted_confounding"].detail
    assert f"{bound.robustness_value:.4g}" in detail
    assert value["rv"] == pytest.approx(bound.robustness_value)
    row = bound.summary().table("other").rows[0]
    assert row[2].value == pytest.approx((bound.lower, bound.upper))
    if stopping:
        assert len(row) == 3
    else:
        assert row[3].value == pytest.approx((bound.ci_lower, bound.ci_upper))
    for obj in (bound, value):
        summary = obj.summary(detail="full")
        rows = summary.table("Robustness value" if obj is bound else "other").rows
        assert rows[0][1].value == pytest.approx(bound.robustness_value)
        if stopping:
            assert len(rows) == 1
            assert bound.limit_refusal.text in " ".join(summary.section("Settings").lines)
            assert "rv_limit" not in summary.note_codes
            assert "declared stopping rule" in obj.summary().note("limits_withheld").text
            assert "plug-in limit" not in summary
        else:
            assert rows[1][1].value == pytest.approx(bound.robustness_value_ci)
    if stopping:
        assert bound.limit_refusal.text in detail
        assert ov._UNREACHABLE_RV not in detail
        for mapping in (bound.to_dict(), value):
            assert mapping["limit_refusal"] == bound.limit_refusal.text
            assert (
                not {
                    "rva",
                    "rv_plugin_interval",
                    "ci_lower",
                    "ci_upper",
                    "plugin_interval_lower",
                    "plugin_interval_upper",
                    "robustness_value_ci",
                    "robustness_value_plugin_interval",
                    "limit_scale",
                    "limit_clamped",
                    "limit_sentence",
                    "limit_licensed",
                }
                & mapping.keys()
            )
    else:
        assert value["rva"] == pytest.approx(bound.robustness_value_ci)
        assert f"{bound.robustness_value_ci:.4g}" in detail
    # The public figure is a point contour, even on a fit that supplies limits.
    contour = ov.contour_data(result, "ate", grid_size=6)
    figure = contour.plot(robustness=value)
    try:
        ax = figure.axes[0]
        (marker,) = [line for line in ax.lines if line.get_gid() == "cleverly-robustness-value"]
        assert marker.get_xydata()[0] == pytest.approx([value["rv"]] * 2)
        assert not any("interval" in str(a.get_gid()) for a in ax.collections)
    finally:
        plt.close(figure)


def test_stacked_headline_ignores_its_fold_diagnostic() -> None:
    result = _fit(fold=False, targeting="fold")
    estimate = result["ate"]
    diagnostic = result.extra["cv_tmle"].fold_evaluated["ate"]
    assert diagnostic.covariance_rule == "fold_evaluated"
    assert estimate.covariance_rule != "fold_evaluated"
    bound = _bound(result, 0)
    assert (bound.ci_lower, bound.ci_upper) == pytest.approx(estimate.ci, abs=1e-12)
    assert abs(bound.ci_lower - diagnostic.ci[0]) > 1e-7


def test_reference_keeps_the_original_central_curve_after_reranking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    result = _fit(repeats=3)
    draws = ov._bound_draws(result, "ate", "auto")
    assert np.argsort([d.psi for d in draws])[1] == 1
    assert np.argsort([d.psi - d.elements.max_bias for d in draws])[1] == 0
    # Isolate the curve-sensitive t rule from the binary arm leverage cap.
    estimate = replace(result["ate"], curve_t_reference=True, leverage=None)
    np.testing.assert_allclose(estimate.influence_curve, draws[1].curve)

    def capture(headline: Any, **options: Any) -> Any:
        assert headline is estimate and options["influence_curve"] is None
        original = interval_reference(headline, **options)
        reranked = interval_reference(headline, **{**options, "influence_curve": draws[0].curve})
        assert abs(original.lower - reranked.lower) > 1e-8
        return original

    monkeypatch.setattr(ov, "bound_limits", capture)
    assert ov._limit(draws, result, 1, -1, estimate, 0.975) < 0


def test_equal_widened_residuals_and_previous_refusals() -> None:
    result = _fit(stopping=True)
    (draw,) = ov._bound_draws(result, "ate", "auto")
    assert ov._has_limits(draw.elements)
    assert (
        ov._combined_elements((draw, draw), result["ate"]).limit_refusal.key
        == "fold_median_stopping"
    )
    prior = ov._consistent_mechanism_limits("drtmle")
    blocked = replace(draw, elements=replace(draw.elements, limit_refusal=prior, psi_max_bias=None))
    assert ov._combined_elements((draw, blocked), result["ate"]).limit_refusal is prior
    missing = replace(draw, elements=replace(draw.elements, psi_max_bias=None))
    assert ov._combined_elements((draw, missing), result["ate"]).limit_refusal is None


def test_score_offset_and_guarded_diagnostic() -> None:
    result = _fit(stopping=True)
    estimate = replace(result["ate"], score_offset=0.001)
    assert abs(estimate.residual_margin - abs(estimate.influence_curve.mean())) > 1e-5
    offset = replace(result, estimates={"ate": estimate})
    bound = _bound(offset, 0)
    assert (bound.ci_lower, bound.ci_upper) == pytest.approx(estimate.ci, abs=1e-12)
    guarded = replace(
        result, estimates={"ate": replace(estimate, inference="constant_arm_cell_plugin")}
    )
    diagnostic = _bound(guarded, 0.05)
    with pytest.raises(CapabilityError):
        _ = diagnostic.ci_lower
    assert diagnostic.plugin_interval_lower < diagnostic.lower
    assert diagnostic.plugin_interval_upper > diagnostic.upper
