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
    frame = pd.DataFrame(dict(J=j, W=w, A=a, Y=y))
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
    stop = dict(step_bound=0.01, stopping="sample_size") if stopping else {}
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
        .fit(frame, outcome="Y", treatment="A", covariates=["W"], **options)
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
