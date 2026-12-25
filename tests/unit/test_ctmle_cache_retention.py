"""The C-TMLE candidate cache keeps only what the search reads again (X153-F1).

A greedy step scores ``current + {name}`` for every covariate left; once the step is accepted,
every later set extends the accepted one, so the step's other trials are never looked up
again. The search drops their cached propensities, which held one ``(n, arms)`` array per
candidate set tried and ran a default greedy fit out of memory at 100,000 rows and 355
encoded covariate columns. Dropping them changes no output: the selection record, the estimate and every
work count are bitwise those of a search that keeps every entry.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Literal

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from cleverly.estimators import CTMLE
from cleverly.estimators import ctmle as ctmle_module
from cleverly.learners import GLM

COVARIATES = [f"W{j}" for j in range(1, 7)]


def _frame(n: int = 600, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, len(COVARIATES)))
    a = rng.binomial(1, expit(0.6 * w[:, 0] - 0.5 * w[:, 1] + 0.8 * w[:, 3]))
    y = rng.binomial(1, expit(0.3 * w[:, 0] + 0.4 * a + 0.5 * w[:, 2]))
    frame = pd.DataFrame(w, columns=COVARIATES)
    frame["A"] = a
    frame["Y"] = y
    return frame


Strategy = Literal["greedy", "ordered", "lasso", "discrete"]


def _fit(frame: pd.DataFrame, strategy: Strategy, *, patience: int | None = None) -> Any:
    extra: dict[str, Any] = {}
    if patience is not None:
        extra["patience"] = patience
    if strategy != "lasso":  # lasso fits its own L1 mechanisms and warns on a learner
        extra["treatment_learner"] = LogisticRegression(max_iter=1000)
    if strategy == "discrete":
        extra["candidates"] = (("W1",), ("W1", "W4"), ("W2", "W3"), tuple(COVARIATES))
    return (
        CTMLE(
            outcome_learner=GLM(family="binomial"),
            n_folds=2,
            random_state=5,
            estimands=("ate",),
            strategy=strategy,
            **extra,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )


class _KeepAll(dict[Any, Any]):
    """A cache that ignores ``pop``: the search as it was before the fix."""

    def pop(self, key: Any, *default: Any) -> Any:
        return self[key] if key in self else (default[0] if default else None)


@pytest.fixture
def selectors(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    held: list[Any] = []
    init = ctmle_module._Selector.__init__

    def registering_init(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        held.append(self)

    monkeypatch.setattr(ctmle_module._Selector, "__init__", registering_init)
    return held


@pytest.mark.parametrize("patience", [None, 2])
@pytest.mark.parametrize("strategy", ["greedy", "ordered", "discrete"])
def test_every_branch_ends_with_at_most_one_entry(
    selectors: list[Any], strategy: Strategy, patience: int | None
) -> None:
    fit = _fit(_frame(), strategy, patience=patience)
    selection = fit.extra["ctmle"]
    assert len(selectors) == 1 + selection.folds.n_folds
    for selector in selectors:
        # Each accepted set drops the entry of the set it extends (X140 on the analysis sample).
        assert len(selector._cache) <= 1


@pytest.mark.parametrize("strategy", ["greedy", "ordered"])
def test_dropping_entries_changes_no_output(
    monkeypatch: pytest.MonkeyPatch, selectors: list[Any], strategy: Strategy
) -> None:
    frame = _frame()
    dropped = _fit(frame, strategy)
    init = ctmle_module._Selector.__init__

    def keep_all(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        self._cache = _KeepAll()

    monkeypatch.setattr(ctmle_module._Selector, "__init__", keep_all)
    kept = _fit(frame, strategy)
    assert len(selectors[-1]._cache) > len(COVARIATES) + 1 or strategy == "ordered"
    assert dropped.estimate.psi == kept.estimate.psi
    a_record, b_record = dropped.extra["ctmle"], kept.extra["ctmle"]
    for field in dataclasses.fields(a_record):
        a, b = getattr(a_record, field.name), getattr(b_record, field.name)
        if field.name == "folds":
            np.testing.assert_array_equal(a.assignment, b.assignment)
        elif isinstance(a, np.ndarray):
            assert a.tobytes() == b.tobytes()
        else:
            assert a == b, field.name


@pytest.mark.parametrize("strategy", ["greedy", "ordered", "lasso", "discrete"])
def test_scoring_fold_candidates_lazily_changes_no_output(
    monkeypatch: pytest.MonkeyPatch, strategy: Strategy
) -> None:
    """``cross_validate`` reads each fold path one candidate at a time; building it whole first
    (as it did) gives the bitwise same record."""
    frame = _frame()
    lazy = _fit(frame, strategy)

    read = ctmle_module._Selector.iter_path

    def eager(self: Any, train: Any, tag: str) -> Any:
        return iter(list(read(self, train, tag)))

    monkeypatch.setattr(ctmle_module._Selector, "iter_path", eager)
    built = _fit(frame, strategy)
    assert lazy.estimate.psi == built.estimate.psi
    a_record, b_record = lazy.extra["ctmle"], built.extra["ctmle"]
    for field in dataclasses.fields(a_record):
        a, b = getattr(a_record, field.name), getattr(b_record, field.name)
        if field.name == "folds":
            np.testing.assert_array_equal(a.assignment, b.assignment)
        elif isinstance(a, np.ndarray):
            assert a.tobytes() == b.tobytes()
        else:
            assert a == b, field.name


def test_a_tied_step_accepts_the_first_covariate_in_pool_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With every risk equal, each step keeps its first trial, as ``min`` did: the path adds
    the covariates in pool order. Keeping the last of tied risks would reverse it."""
    fluctuate = ctmle_module._Selector._fluctuate

    def tied(self: Any, *args: Any, **kwargs: Any) -> Any:
        return dataclasses.replace(fluctuate(self, *args, **kwargs), risk=0.0)

    monkeypatch.setattr(ctmle_module._Selector, "_fluctuate", tied)
    path = _fit(_frame(), "greedy").extra["ctmle"].path
    assert path == tuple(tuple(COVARIATES[:k]) for k in range(len(COVARIATES) + 1))
