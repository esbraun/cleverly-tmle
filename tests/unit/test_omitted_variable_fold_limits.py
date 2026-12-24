"""Fold-evaluated omitted-variable limits, including ordinary median fits (X325)."""

from __future__ import annotations

from functools import cache
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import brentq
from sklearn.linear_model import LogisticRegression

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
        options["strata"] = ("S",)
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
            covariates=["W", "S"] if design == "strata" else ["W"],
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
        assert "ate" in result.estimates and "ate[S=0]" in result.estimates
    for name, estimate in result.estimates.items():
        assert estimate.covariance_rule == "fold_evaluated"
        if design == "cluster":
            assert estimate.reference_df == 27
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
        if mutation == "double scale":
            for rows in folds:
                bias[rows] *= data.n / (len(rows) * len(folds))
        curve = draw.curve + bias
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
        ("unequal", "ate", 1, ("double scale", "orthogonal", "wrong sign")),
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
