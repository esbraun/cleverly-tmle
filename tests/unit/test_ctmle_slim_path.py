"""The C-TMLE analysis path holds one position's arrays: the selected one's (X153-F8, X140).

A covariate-set search kept every analysis-path candidate's submodel and targeted fit until
selection: 356 candidates held 3.1 GB at 100,000 rows. Then it kept every position's propensity
and a recipe to rebuild the rest. The selection folds need the path's length alone, so they run
first; the analysis path is read once, with the selected position known, and every other
position keeps its scalars.
"""

from __future__ import annotations

import dataclasses
from typing import Any

import numpy as np
import pytest

from cleverly.estimators import ctmle as ctmle_module
from tests.unit.test_ctmle_cache_retention import COVARIATES, Strategy, _fit, _frame

STRATEGIES = ["greedy", "ordered", "discrete", "lasso"]


@pytest.fixture
def paths(monkeypatch: pytest.MonkeyPatch) -> list[tuple[int, list[Any]]]:
    """The selected position and the analysis path each fit read."""
    held: list[tuple[int, list[Any]]] = []
    read = ctmle_module._Selector.analysis_path

    def spy(self: Any, length: int, selected: int) -> Any:
        path = read(self, length, selected)
        held.append((selected, path))
        return path

    monkeypatch.setattr(ctmle_module._Selector, "analysis_path", spy)
    return held


@pytest.mark.parametrize("patience", [None, 2])
@pytest.mark.parametrize("strategy", STRATEGIES)
def test_only_the_selected_position_keeps_arrays(
    paths: list[tuple[int, list[Any]]], strategy: Strategy, patience: int | None
) -> None:
    selection = _fit(_frame(), strategy, patience=patience).extra["ctmle"]
    ((selected, path),) = paths
    assert selected == selection.selected and len(path) == len(selection.path) > 1
    for index, candidate in enumerate(path):
        arrays = (candidate.propensity, candidate.submodel, candidate.targeted)
        if index == selected:
            assert all(each is not None for each in arrays)
        else:
            assert all(each is None for each in arrays)


def test_dropping_the_arrays_of_a_patient_ordered_path_changes_no_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``test_ctmle_search_memory.py::test_a_search_keeps_its_recorded_numbers`` pins the other
    searches; it records no ordered search with a patience."""
    frame = _frame()
    slim = _fit(frame, "ordered", patience=2)
    monkeypatch.setattr(ctmle_module, "_scalars", lambda candidate: candidate)
    monkeypatch.setattr(
        ctmle_module,
        "_indexed_path_iter",
        lambda count, initial, fluctuate, rebuild, whole=ctmle_module._indexed_path_iter: whole(
            count, initial, fluctuate
        ),
    )
    kept = _fit(frame, "ordered", patience=2)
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


def test_an_analysis_path_shorter_than_the_scored_one_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    read = ctmle_module._Selector.iter_path

    def short(self: Any, train: Any, tag: str) -> Any:
        path = read(self, train, tag)
        return iter([next(path)]) if tag == "full" else path

    monkeypatch.setattr(ctmle_module._Selector, "iter_path", short)
    with pytest.raises(
        RuntimeError,
        match=f"produced 1 candidates but the selection folds scored {len(COVARIATES) + 1}",
    ):
        _fit(_frame(), "greedy")
