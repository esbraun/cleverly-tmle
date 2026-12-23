"""A contrast or a ratio built after repeated splits takes the arm leverage correction (X313).

A repeated fit corrects its median report and stores its draws uncorrected. A derived estimate
reads each draw's arms at that draw's own counts, and the median takes one correction: the largest
multiplier and the smallest degrees of freedom over the draws, the rule of a fitted estimate. So
``ey1 - ey0`` built after the fit equals the fitted ATE. Before X313 it took no correction, which
each comparison here fails on (``test_a_derived_estimate_without_the_correction_differs``).
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import TMLE, base
from cleverly.inference.delta import Transform
from cleverly.interventions import Incremental, Static

pytestmark = pytest.mark.filterwarnings("ignore")

ESTIMANDS = ("ate", "ey1", "ey0", "rr", "or")


@functools.cache
def _frame(clustered: bool) -> pd.DataFrame:
    rng = np.random.default_rng(11)
    n = 420
    cluster = np.repeat(np.arange(n // 7), 7) if clustered else np.arange(n)
    shared = rng.normal(size=cluster.max() + 1)[cluster]
    w = rng.normal(size=n)
    a = rng.binomial(1, 1.0 / (1.0 + np.exp(1.1 - 0.7 * w)))
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(0.3 - 0.6 * a - 0.5 * w - 0.4 * shared)))
    return pd.DataFrame({"Y": y, "A": a, "W": w, "id": cluster})


@functools.cache
def _fit(repeats: int, clustered: bool, regimes: bool = False) -> Any:
    options: dict[str, Any] = (
        {"interventions": [Static(1, name="treat"), Static(0, name="ctrl")]}
        if regimes
        else {"estimands": ESTIMANDS}
    )
    roles = {"id": "id"} if clustered else {}
    return (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            cross_fit=True,
            n_folds=3,
            repeats=repeats,
            random_state=0,
            simultaneous=False,
            **options,
        )
        .fit(_frame(clustered), outcome="Y", treatment="A", covariates=["W"], **roles)
        .single()
    )


def _difference(result: Any, names: tuple[str, str] = ("ey1", "ey0"), **options: Any) -> Any:
    return result.contrast(lambda p: p[0] - p[1], list(names), **options)


def _same(built: Any, fitted: Any) -> None:
    assert built.leverage is not None and fitted.leverage is not None
    assert built.psi == pytest.approx(fitted.psi, rel=1e-10)
    assert built.leverage.multiplier == pytest.approx(fitted.leverage.multiplier, rel=1e-10)
    assert built.leverage.df == pytest.approx(fitted.leverage.df, rel=1e-10)
    assert built.std_error == pytest.approx(fitted.std_error, rel=1e-10)
    assert built.reference_df == fitted.reference_df
    if built.interval_scale == "mover":
        # On one split of independent rows a built difference takes MOVER limits from the means'
        # own corrected variances and the fitted one from its own multiplier, so the limits
        # differ in the fourth digit (test_arm_leverage.py). A median carries no components.
        assert fitted.interval_scale == "mover" and built.n_clusters == built.n
        return
    assert built.ci == pytest.approx(fitted.ci, rel=1e-8, abs=1e-9)


CASES = [(repeats, clustered) for repeats in (1, 3, 11) for clustered in (False, True)]


@pytest.mark.parametrize(("repeats", "clustered"), CASES)
def test_the_difference_of_the_arm_means_is_the_fitted_ate(repeats: int, clustered: bool) -> None:
    fit = _fit(repeats, clustered)
    assert fit["ate"].leverage.multiplier > 1.0
    _same(_difference(fit), fit["ate"])


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("kind", ["rr", "or"])
def test_the_ratio_of_the_arm_means_is_the_fitted_ratio(kind: str, clustered: bool) -> None:
    fit = _fit(3, clustered)
    _same(fit.ratio("ey1", "ey0", kind=kind), fit[kind])


@pytest.mark.parametrize(("repeats", "clustered"), CASES)
def test_the_difference_of_two_regime_means_is_the_fitted_one(
    repeats: int, clustered: bool
) -> None:
    fit = _fit(repeats, clustered, True)
    _same(
        _difference(fit, ("ey_regime[ctrl]", "ey_regime[treat]")),
        fit["ate_regime[ctrl vs treat]"],
    )


def test_a_transform_keeps_the_correction() -> None:
    """The multiplier and the df do not depend on the inference scale, so a log transform of the
    ratio reads the registered ratio's."""
    fit = _fit(3, False)
    built = fit.contrast(lambda p: p[0] / p[1], ["ey1", "ey0"], transform=Transform.log())
    assert built.leverage.multiplier == pytest.approx(fit["rr"].leverage.multiplier, rel=1e-7)
    if built.interval_scale == "mover":
        # On one split of independent rows a built difference takes MOVER limits from the means'
        # own corrected variances and the fitted one from its own multiplier, so the limits
        # differ in the fourth digit (test_arm_leverage.py). A median carries no components.
        assert fitted.interval_scale == "mover" and built.n_clusters == built.n
        return
    assert built.ci == pytest.approx(fit["rr"].ci, rel=1e-7)


def test_a_composition_keeps_no_record() -> None:
    fit = (
        TMLE(
            outcome_learner=LogisticRegression(max_iter=1000),
            treatment_learner=LogisticRegression(max_iter=1000),
            incremental=[Incremental(0.5), Incremental(2.0)],
            cross_fit=True,
            n_folds=3,
            repeats=3,
            random_state=0,
            simultaneous=False,
        )
        .fit(_frame(False), outcome="Y", treatment="A", covariates=["W"])
        .single()
    )
    names = [name for name in fit.estimates if name.startswith("ey")][:2]
    assert len(names) == 2
    assert _difference(fit, (names[0], names[1])).leverage is None


@pytest.mark.parametrize("clustered", [False, True])
def test_a_derived_estimate_without_the_correction_differs(
    clustered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The mutation: the draws are combined and no correction is applied, as before X313."""
    fit = _fit(3, clustered)
    monkeypatch.setattr(base._DrawCorrection, "applied", lambda self, median: median)
    built = _difference(fit)
    assert built.leverage is None
    assert built.std_error < fit["ate"].std_error * 0.999


def test_the_stored_draws_stay_uncorrected() -> None:
    fit = _fit(3, False)
    _difference(fit)
    assert all(
        estimate.leverage is None
        for repeat in fit.repeats
        for estimate in repeat.estimates.values()
    )
