"""The C-TMLE analysis path keeps its candidates slim and rebuilds only the selected one (X153-F8).

A covariate-set search kept every analysis-path candidate's submodel and targeted fit until
selection: 356 candidates held 3.1 GB at 100,000 rows. Only the selected candidate's arrays
are read after selection, so each scored candidate keeps a recipe (its propensity, its
``epsilon`` and the recipe of the fit it fluctuated) and drops the arrays.
:meth:`_Selector.materialize` replays ``apply`` along the recipe, which is what ``target``
returned, so the rebuilt fit is the search's own, bitwise, and the record does not move.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from cleverly.estimators import ctmle as ctmle_module
from tests.unit.test_ctmle_cache_retention import COVARIATES, Strategy, _fit, _frame


def _same_fit(a: Any, b: Any) -> bool:
    if a.observed.tobytes() != b.observed.tobytes() or a.arms.keys() != b.arms.keys():
        return False
    return all(a.arms[arm].tobytes() == b.arms[arm].tobytes() for arm in a.arms)


@pytest.fixture
def analysis_path(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """Every analysis-path candidate as the search yielded it, arrays included."""
    held: list[Any] = []
    lazy = ctmle_module._Selector._lazy_path

    def tee(self: Any, rows: Any, train: Any, tag: str) -> Any:
        for candidate in lazy(self, rows, train, tag):
            if tag == "full":
                held.append((self, candidate))
            yield candidate

    monkeypatch.setattr(ctmle_module._Selector, "_lazy_path", tee)
    return held


@pytest.mark.parametrize("patience", [None, 2])
@pytest.mark.parametrize("strategy", ["greedy", "ordered", "discrete"])
def test_every_position_rebuilds_bitwise_and_the_path_is_slim(
    monkeypatch: pytest.MonkeyPatch,
    analysis_path: list[Any],
    strategy: Strategy,
    patience: int | None,
) -> None:
    built: list[Any] = []
    build = ctmle_module._Selector.build_path

    def spy(self: Any, train: Any, tag: str) -> Any:
        path = build(self, train, tag)
        if train is None:
            built.extend(path)
        return path

    monkeypatch.setattr(ctmle_module._Selector, "build_path", spy)
    materialized: list[Any] = []
    materialize = ctmle_module._Selector.materialize

    def seen(self: Any, candidate: Any) -> Any:
        materialized.append(candidate)
        return materialize(self, candidate)

    monkeypatch.setattr(ctmle_module._Selector, "materialize", seen)
    _fit(_frame(), strategy, patience=patience)
    assert analysis_path
    # The selection reads a slim candidate and rebuilds it once.
    assert len(materialized) == 1
    assert materialized[0].targeted is None and materialized[0].submodel is None
    for candidate in built:
        assert candidate.targeted is None and candidate.submodel is None
    if strategy != "discrete":
        # The default frame steps the fluctuation, so the chain has more than one link.
        assert max(candidate.n_steps for _, candidate in analysis_path) > 1
    for selector, candidate in analysis_path:
        rebuilt = materialize(selector, ctmle_module._slim(candidate))
        assert _same_fit(rebuilt.targeted, candidate.targeted)
        assert rebuilt.submodel is not None


@pytest.mark.parametrize("patience", [None, 2])
@pytest.mark.parametrize("strategy", ["greedy", "ordered", "discrete"])
def test_slimming_changes_no_output(
    monkeypatch: pytest.MonkeyPatch, strategy: Strategy, patience: int | None
) -> None:
    frame = _frame()
    slim = _fit(frame, strategy, patience=patience)
    monkeypatch.setattr(ctmle_module, "_slim", lambda candidate: candidate)
    kept = _fit(frame, strategy, patience=patience)
    assert slim.estimate.psi == kept.estimate.psi
    assert slim.estimate.variance == kept.estimate.variance
    assert slim.estimate.influence_curve.tobytes() == kept.estimate.influence_curve.tobytes()
    a_record, b_record = slim.extra["ctmle"], kept.extra["ctmle"]
    for field in dataclasses.fields(a_record):
        a, b = getattr(a_record, field.name), getattr(b_record, field.name)
        if field.name == "folds":
            np.testing.assert_array_equal(a.assignment, b.assignment)
        elif isinstance(a, np.ndarray):
            assert a.tobytes() == b.tobytes()
        else:
            assert a == b, field.name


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
@pytest.mark.parametrize("strategy", ["greedy", "ordered"])
def test_a_selection_fold_keeps_at_most_the_last_accepted_entry(
    selectors: list[Any], strategy: Strategy, patience: int | None
) -> None:
    """A fold path is scored and dropped, so its cache ends with at most the entry of the set
    the search stopped at; the analysis path keeps one entry per position."""
    selection = _fit(_frame(), strategy, patience=patience).extra["ctmle"]
    analysis, *folds = selectors
    assert len(folds) == selection.folds.n_folds
    assert len(analysis._cache) <= len(COVARIATES) + 1
    for fold in folds:
        assert len(fold._cache) <= 1
