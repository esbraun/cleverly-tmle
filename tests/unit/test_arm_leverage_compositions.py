"""The arm leverage correction and label on the compositions that skipped them (X151-F5 0.2.12).

The plans repository's ``rows/X151/fixes/F5/v0212/plan.md``, section 2.1, states the rule. A
composition whose clever covariate is an arm indicator over a propensity (a deterministic
regime) is corrected on the rows that follow it. Elsewhere (a contrast of regimes that share
rows, an incremental tilt and the other compositions, the longitudinal engines) the estimate
takes the sparse-arm label where the smallest row count among the arms its clever covariate
divides by is under the floor, so a well-supported fit is unchanged. Each check pairs a sparse
fit with a balanced one, and the mutation that returns the report unchanged (the early return
these compositions had) fails it.
"""

from __future__ import annotations

import sys
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly._inference_status import ARM_SUPPORT_FLOOR, SPARSE_ARM_STATUS
from cleverly.estimators import TMLE
from cleverly.interventions import Incremental, Rule, Static
from tests.conftest import FAST_KWARGS

TMLE_MODULE = sys.modules[TMLE.__module__]


def _frame(n: int, intercept: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    p1 = 1.0 / (1.0 + np.exp(-(intercept + 1.0 * x)))
    a = rng.binomial(1, p1)
    return pd.DataFrame({"x": x, "a": a, "y": rng.binomial(1, 0.3 + 0.2 * a)})


def _fit(frame: pd.DataFrame, **options: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = TMLE(**{**FAST_KWARGS, **options}).fit(
            frame, outcome="y", treatment="a", covariates=["x"]
        )
    return fitted.single() if hasattr(fitted, "single") else fitted


def _dynamic(threshold: float, name: str) -> Rule:
    return Rule(lambda w: np.where(w["x"] > threshold, 1, 0), name=name, rule_kind="known")


# A regime's curve reads the bounded fitted mechanism: the calibrated variance propensity
# (X151-F18) does not apply to regimes. The arm fit it is compared with turns the calibration off
# too, so both read the same weights.
@pytest.fixture(scope="module")
def plain() -> Any:
    return _fit(_frame(400, -1.2), estimands=("ey1", "ey0", "ate"), calibrate_propensity=False)


@pytest.fixture(scope="module")
def regimes() -> Any:
    return _fit(
        _frame(400, -1.2),
        interventions=[Static(1, name="treat"), Static(0, name="ctrl"), _dynamic(0.8, "dyn")],
    )


def test_a_static_regime_takes_the_arm_means_factor_and_label(plain: Any, regimes: Any) -> None:
    arm = plain.estimates["ey1"].leverage
    regime = regimes.estimates["ey_regime[treat]"].leverage
    assert arm is not None and regime is not None
    assert regime.label_count == pytest.approx(arm.label_count, rel=1e-10)
    assert regime.multiplier == pytest.approx(arm.multiplier, rel=1e-10)
    assert regime.df == pytest.approx(arm.df, rel=1e-10)
    assert regimes.estimates["ey_regime[treat]"].inference == plain.estimates["ey1"].inference


def test_two_static_regimes_give_the_ates_factor(plain: Any) -> None:
    """Two static regimes alone target the arm columns, so their residual shares are the ATE's."""
    statics = _fit(
        _frame(400, -1.2), interventions=[Static(1, name="treat"), Static(0, name="ctrl")]
    )
    ate = plain.estimates["ate"].leverage
    contrast = statics.estimates["ate_regime[ctrl vs treat]"].leverage
    assert ate is not None and contrast is not None
    assert len(contrast.arms) == 2
    assert contrast.multiplier == pytest.approx(ate.multiplier, rel=1e-6)
    assert contrast.label_count == pytest.approx(ate.label_count, rel=1e-10)
    assert sorted(contrast.shares) == pytest.approx(sorted(ate.shares), rel=1e-6)


def test_a_dynamic_regime_reads_its_own_followers(plain: Any, regimes: Any) -> None:
    dynamic = regimes.estimates["ey_regime[dyn]"].leverage
    one, zero = plain.estimates["ey1"].leverage, plain.estimates["ey0"].leverage
    assert dynamic is not None and one is not None and zero is not None
    assert not np.isclose(dynamic.multiplier, one.multiplier, rtol=1e-4)
    assert not np.isclose(dynamic.multiplier, zero.multiplier, rtol=1e-4)
    # The mutation: the early return leaves the regime mean uncorrected.
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_leveraged", lambda self, estimates, *a, **k: dict(estimates))
        skipped = _fit(
            _frame(400, -1.2),
            interventions=[Static(1, name="treat"), Static(0, name="ctrl"), _dynamic(0.8, "dyn")],
        )
    assert skipped.estimates["ey_regime[dyn]"].leverage is None


def test_two_dynamic_regimes_that_share_rows_give_a_labelled_contrast() -> None:
    """A sparse treated arm (P(A = 1) about 0.08) and two rules that treat nearly everyone: the
    followers share most rows, so the contrast has no derived factor and is labelled."""
    fitted = _fit(
        _frame(300, -2.8, seed=2),
        interventions=[_dynamic(-2.5, "most"), _dynamic(-2.0, "nearly")],
    )
    contrast = fitted.estimates["ate_regime[nearly vs most]"]
    assert contrast.leverage is None
    assert contrast.inference == SPARSE_ARM_STATUS
    assert "not derived" in contrast.support.reason


def test_an_incremental_tilt_is_labelled_below_the_floor_only() -> None:
    sparse = _fit(_frame(250, -3.0, seed=1), incremental=[Incremental(2.0)])
    balanced = _fit(_frame(400, 0.0, seed=1), incremental=[Incremental(2.0)])
    assert {e.inference for e in sparse.estimates.values()} == {SPARSE_ARM_STATUS}
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(TMLE, "_leveraged", lambda self, estimates, *a, **k: dict(estimates))
        skipped = _fit(_frame(250, -3.0, seed=1), incremental=[Incremental(2.0)])
    assert SPARSE_ARM_STATUS not in {e.inference for e in skipped.estimates.values()}


# ---------------------------------------------------------------------------- longitudinal


def _ltmle_fit(frame: pd.DataFrame) -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly.longitudinal import LTMLE

    estimator = LTMLE(
        {"always": 1, "never": 0},
        n_folds=1,
        random_state=3,
        g_bounds=0.001,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        censoring_learner=LogisticRegression(max_iter=1000),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        )


def _longitudinal(share_treated: float | None) -> pd.DataFrame:
    from cleverly.datasets import make_longitudinal

    frame = make_longitudinal(n=500, seed=0)[0]
    if share_treated is not None:
        flip = np.random.default_rng(1).uniform(size=len(frame)) < share_treated
        for column in ("A1", "A2"):
            frame.loc[flip & frame[column].notna(), column] = 1
    return frame


def test_a_sparse_ltmle_history_is_labelled_and_a_balanced_one_is_not() -> None:
    import cleverly.longitudinal.estimator as estimator_module

    sparse = _ltmle_fit(_longitudinal(0.8))
    assert sparse.fits["never"].effective_n < ARM_SUPPORT_FLOOR < sparse.fits["always"].effective_n
    assert sparse.estimates["ey_regimen[never]"].inference == SPARSE_ARM_STATUS
    assert sparse.estimates["ate_regimen[never vs always]"].inference == SPARSE_ARM_STATUS
    assert sparse.estimates["ey_regimen[always]"].inference != SPARSE_ARM_STATUS
    balanced = _ltmle_fit(_longitudinal(None))
    assert min(fit.effective_n for fit in balanced.fits.values()) > ARM_SUPPORT_FLOOR
    assert SPARSE_ARM_STATUS not in {e.inference for e in balanced.estimates.values()}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(estimator_module, "_SPARSE_HISTORY_ENGINES", frozenset())
        skipped = _ltmle_fit(_longitudinal(0.8))
    assert skipped.estimates["ey_regimen[never]"].inference != SPARSE_ARM_STATUS


def test_the_scope_sentence_names_the_continuous_treatment_exemption() -> None:
    """The non-discrete treatment is exempt (plan 2.1): no arm, so no row count for the label or
    the factor. The reference names it, so the exemption is a stated scope and not a silent skip."""
    from pathlib import Path

    page = Path(__file__).resolve().parents[2] / "docs" / "technical-reference" / "inference.md"
    text = " ".join(page.read_text(encoding="utf-8").split())
    assert (
        "A continuous treatment has no arm and no row count, so a density-ratio estimand is "
        "outside the correction's scope and is neither corrected nor labelled." in text
    )
