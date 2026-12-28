"""A continuous MSM's arrays wait for the treatment mechanism (X142 9z Part D).

A by-row working model (a modifier design or a weight function) holds ``(n, K)`` arrays or
more once evaluated.  The memory guard's mechanism phase counts no array of the current
draw's working model, so the fit builds them only once the density has returned
(:meth:`cleverly.TMLE._msm_later`, resolved in :func:`fit_nuisances`), and every refusal of
:meth:`MSMSet.evaluate` still runs before any learner (:meth:`MSMSet.precheck`).  The
curve's density phase is margined as the point guard's is, and its node count adds no
worker in sample.
"""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly.estimators import TMLE, _nuisance
from cleverly.exceptions import CapabilityError, DataError
from cleverly.msm import MSM, MSMSet


def _frame(n: int = 400, binary: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(5)
    w = rng.normal(size=(n, 3))
    a = 0.5 * w[:, 0] + rng.normal(size=n)
    mean = 0.4 * a + 0.3 * w.sum(axis=1)
    y = (
        rng.binomial(1, 1.0 / (1.0 + np.exp(-mean))).astype(float)
        if binary
        else mean + rng.normal(size=n)
    )
    return pd.DataFrame({"W0": w[:, 0], "W1": w[:, 1], "W2": w[:, 2], "A": a, "Y": y})


class _Weight:
    """A known weight of the dose and ``W1``; ``bad`` makes it return a refused value."""

    def __init__(self, bad: str | None = None) -> None:
        self.bad = bad

    def __call__(self, dose: Any, frame: Any) -> Any:
        h = 1.0 + 0.1 * np.asarray(dose, dtype=float) ** 2 + 0.05 * np.abs(frame["W1"])
        h = np.asarray(h, dtype=float).copy()
        if self.bad == "negative":
            h[0] = -1.0
        elif self.bad == "non-finite":
            h[0] = np.nan
        elif self.bad == "shape":
            return h[:-1]
        return h


class _Design:
    """``(1, a, W1)``; ``bad`` makes it non-finite or its last column a copy of ``a``."""

    def __init__(self, bad: str | None = None) -> None:
        self.bad = bad

    def __call__(self, dose: Any, frame: Any) -> np.ndarray:
        n = len(frame)
        a = np.broadcast_to(np.asarray(dose, dtype=float), (n,))
        third = a if self.bad == "rank" else np.asarray(frame["W1"], dtype=float)
        design = np.column_stack([np.ones(n), a, third])
        if self.bad == "non-finite":
            design[0, 2] = np.inf
        return design


class _Spy(LinearRegression):
    """A learner that records each fit, so a test can tell whether any learner ran."""

    fits: ClassVar[list[str]] = []

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _Spy:
        _Spy.fits.append(type(self).__name__)
        return super().fit(X, y, sample_weight=sample_weight)


class _SpyClassifier(LogisticRegression):
    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> _SpyClassifier:
        _Spy.fits.append(type(self).__name__)
        return super().fit(X, y, sample_weight=sample_weight)


def _estimator(model: MSM, binary: bool = False, **options: Any) -> TMLE:
    return TMLE(
        msm=model,
        outcome_learner=_SpyClassifier(max_iter=500) if binary else _Spy(),
        treatment_learner=_SpyClassifier(max_iter=500),
        q_bounds=None if binary else (-30.0, 30.0),
        random_state=0,
        **options,
    )


def _fit(estimator: TMLE, frame: pd.DataFrame) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return estimator.fit(
            frame,
            outcome="Y",
            treatment="A",
            treatment_kind="continuous",
            covariates=["W0", "W1", "W2"],
        )


@pytest.mark.parametrize(
    "declared",
    [{"modifiers": ("W1",)}, {"weights": _Weight(), "weights_kind": "known"}, {}],
    ids=["modifier", "weight function", "row-constant"],
)
def test_the_arrays_are_built_after_the_density_returns(
    declared: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both prechecks (the rank rules of the draw, then the nuisance fit's own) run before the
    density is fitted, and ``evaluate`` after it returns: the
    witness that the eager order (the arrays beside the hazard table) is gone."""
    events: list[str] = []
    density = _nuisance.fit_conditional_density
    precheck = MSMSet.precheck.__func__  # type: ignore[attr-defined]
    evaluate = MSMSet.evaluate.__func__  # type: ignore[attr-defined]

    def fitted(*args: Any, **kwargs: Any) -> Any:
        events.append("density in")
        out = density(*args, **kwargs)
        events.append("density out")
        return out

    def checked(cls: Any, *args: Any, **kwargs: Any) -> Any:
        events.append("precheck")
        return precheck(cls, *args, **kwargs)

    def built(cls: Any, *args: Any, **kwargs: Any) -> Any:
        events.append("evaluate")
        return evaluate(cls, *args, **kwargs)

    monkeypatch.setattr(_nuisance, "fit_conditional_density", fitted)
    monkeypatch.setattr(MSMSet, "precheck", classmethod(checked))
    monkeypatch.setattr(MSMSet, "evaluate", classmethod(built))
    result = _fit(_estimator(MSM.linear(doses=(-1.0, 1.0), **declared)), _frame()).single()
    assert events == ["precheck", "precheck", "density in", "density out", "evaluate"]
    assert isinstance(result.nuisance.msm, MSMSet)


def test_planned_fits_builds_no_array(monkeypatch: pytest.MonkeyPatch) -> None:
    """``planned_fits`` (``TMLE._planned_fits`` behind it) runs the refusals only: no
    ``(n, K)`` array for a fit it never makes."""
    calls: list[str] = []
    evaluate = MSMSet.evaluate.__func__  # type: ignore[attr-defined]

    def built(cls: Any, *args: Any, **kwargs: Any) -> Any:
        calls.append("evaluate")
        return evaluate(cls, *args, **kwargs)

    monkeypatch.setattr(MSMSet, "evaluate", classmethod(built))
    model = MSM.linear(doses=(-1.0, 1.0), weights=_Weight(), weights_kind="known")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _estimator(model)._planned_fits(
            _frame(),
            outcome="Y",
            treatment="A",
            treatment_kind="continuous",
            covariates=["W0", "W1", "W2"],
        )
    assert calls == []


def _custom(bad: str | None) -> MSM:
    return MSM(
        design=_Design(bad),
        terms=("(intercept)", "a", "a:W1"),
        design_kind="known",
        doses=(-1.0, 1.0),
    )


@pytest.mark.parametrize(
    ("label", "model", "binary", "error", "match"),
    [
        (
            "negative weight",
            MSM.linear(doses=(-1.0, 1.0), weights=_Weight("negative"), weights_kind="known"),
            False,
            DataError,
            "finite and non-negative",
        ),
        (
            "non-finite weight",
            MSM.linear(doses=(-1.0, 1.0), weights=_Weight("non-finite"), weights_kind="known"),
            False,
            DataError,
            "finite and non-negative",
        ),
        (
            "weight of the wrong shape",
            MSM.linear(doses=(-1.0, 1.0), weights=_Weight("shape"), weights_kind="known"),
            False,
            DataError,
            "shape",
        ),
        ("non-finite design", _custom("non-finite"), False, DataError, "non-finite"),
        ("rank-deficient design", _custom("rank"), False, DataError, "."),
        (
            "logit link, outcome outside [0, 1]",
            MSM.linear(doses=(-1.0, 1.0), link="logit"),
            False,
            DataError,
            ".",
        ),
    ],
)
def test_every_refusal_comes_before_any_learner(
    label: str, model: MSM, binary: bool, error: type[Exception], match: str
) -> None:
    """``precheck`` makes ``evaluate``'s refusals, so deferring the arrays defers none."""
    del label
    _Spy.fits.clear()
    with pytest.raises(error, match=match):
        _fit(_estimator(model, binary=binary), _frame(binary=binary))
    assert _Spy.fits == []


def test_a_refused_declaration_and_a_missing_range_come_before_any_learner() -> None:
    """A weight declaration this version refuses, set past the declaration's own check, and
    a model with no dose range are refused before any learner."""
    _Spy.fits.clear()
    model = MSM.linear(doses=(-1.0, 1.0), weights=_Weight(), weights_kind="known")
    object.__setattr__(model, "weights_kind", "estimated")
    with pytest.raises(CapabilityError):
        _fit(_estimator(model), _frame())
    no_range = dataclasses.replace(MSM.linear(doses=(-1.0, 1.0)), doses=())
    with pytest.raises(DataError, match="dose range"):
        _fit(_estimator(no_range), _frame())
    assert _Spy.fits == []


@pytest.mark.parametrize("layout", ["modifier", "weight function"])
def test_the_deferred_fit_matches_an_eager_evaluation(
    monkeypatch: pytest.MonkeyPatch, layout: str
) -> None:
    """Building the arrays later changes no arithmetic: the same fit with the working model
    evaluated before the nuisances (the old order) reports the same numbers."""
    model = (
        MSM.linear(doses=(-1.0, 1.0), modifiers=("W1",))
        if layout == "modifier"
        else MSM.linear(doses=(-1.0, 1.0), weights=_Weight(), weights_kind="known")
    )
    deferred = _fit(_estimator(model), _frame()).single()

    def eager(self: TMLE, data: Any) -> Any:
        return self._msm(data)

    monkeypatch.setattr(TMLE, "_msm_later", eager)
    eager_result = _fit(_estimator(model), _frame()).single()
    for name, estimate in deferred.items():
        other = eager_result[name]
        assert estimate.psi == other.psi
        assert estimate.variance == other.variance
        np.testing.assert_array_equal(estimate.influence_curve, other.influence_curve)


def test_every_core_counts_the_workers_it_starts() -> None:
    """``n_jobs=-1`` runs a worker per core, so the node pass counts them as an explicit count
    of that many would: before, a negative count added no worker term."""
    from joblib import effective_n_jobs

    from cleverly.estimators.dose_response import node_memory

    cores = int(effective_n_jobs(-1))
    shape = {"n": 200_000, "n_nodes": 40, "rule_nodes": 20, "width": 50, "cells": 1, "n_folds": 5}
    assert node_memory(**shape, n_jobs=-1) == node_memory(**shape, n_jobs=cores)
    if cores > 1:
        assert node_memory(**shape, n_jobs=-1) > node_memory(**shape, n_jobs=1)


def test_the_curve_density_phase_carries_the_margin_and_the_learner_sentence() -> None:
    """The curve's refusal reads the margined density phase and says what it leaves out."""
    from cleverly.dose_response import DoseResponse
    from cleverly.estimators import DoseResponseTMLE
    from cleverly.estimators._memory import LEARNERS

    frame = _frame(300, binary=True)
    a = frame["A"].to_numpy()
    q = np.quantile(a, [0.05, 0.5, 0.95])
    estimator = DoseResponseTMLE(
        DoseResponse(
            doses=(float(q[1]),), bandwidths=(float(a.std()),), support=(float(q[0]), float(q[2]))
        ),
        outcome_learner=LogisticRegression(max_iter=500),
        treatment_learner=LogisticRegression(max_iter=500),
        random_state=0,
        max_memory_bytes=1,
    )
    with pytest.raises(DataError) as raised, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        estimator.fit(frame, outcome="Y", treatment="A", covariates=["W0", "W1", "W2"])
    assert LEARNERS in str(raised.value)


def test_an_in_sample_curve_counts_no_worker() -> None:
    """In sample one fit runs in the calling process, so ``n_jobs`` adds nothing."""
    from cleverly.estimators.dose_response import node_memory

    shape = {"n": 20_000, "n_nodes": 1_824, "rule_nodes": 1_216, "width": 12, "cells": 10}
    assert node_memory(**shape, n_jobs=2, n_folds=1) == node_memory(**shape, n_jobs=1, n_folds=1)
    assert node_memory(**shape, n_jobs=2, n_folds=10) > node_memory(**shape, n_jobs=1, n_folds=10)


def test_a_by_row_fit_whose_table_dominates_reads_under_its_prediction() -> None:
    """A modifier design beside a wide 150-bin hazard table: the fit's traced peak is under
    the guard's prediction.  With the arrays built before the mechanism (the old order) the
    same cell read 1.11 times the prediction, and with them built after it 0.86 (X142 9z D1;
    a measurement, recorded in the pull request, as a second fit would double this test)."""
    import tracemalloc

    n, width = 1_500, 10
    rng = np.random.default_rng(5)
    w = rng.normal(size=(n, width))
    a = 0.5 * w[:, 0] + rng.normal(size=n)
    frame = pd.DataFrame(w, columns=[f"W{j}" for j in range(width)])
    frame["A"] = a
    frame["Y"] = 0.4 * a + 0.3 * w[:, :3].sum(axis=1) + rng.normal(size=n)
    estimator = TMLE(
        msm=MSM.linear(doses=(-1.0, 1.0), modifiers=("W0",)),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=300),
        q_bounds=(-30.0, 30.0),
        random_state=0,
        density_bins=150,
        max_memory_bytes=1 << 50,
    )
    predicted: list[int] = []
    prediction = TMLE._point_memory_prediction

    def recorded(self: TMLE, *args: Any, **kwargs: Any) -> Any:
        out = prediction(self, *args, **kwargs)
        if out is not None:
            predicted.append(int(out.predicted))
        return out

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(TMLE, "_point_memory_prediction", recorded)
        tracemalloc.start()
        try:
            start, _ = tracemalloc.get_traced_memory()
            estimator.fit(
                frame,
                outcome="Y",
                treatment="A",
                treatment_kind="continuous",
                covariates=list(frame.columns[:width]),
            )
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
    assert predicted
    assert peak - start < predicted[-1], (peak - start) / predicted[-1]
