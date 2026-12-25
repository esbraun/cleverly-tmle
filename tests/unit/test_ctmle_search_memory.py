"""A point C-TMLE search holds a fixed number of row vectors, whatever its path's length (X140).

The selection folds are scored first, so the analysis path keeps the arrays of the selected
position alone; an indexed pass keeps those of its best candidate alone; and the pooled penalty
is accumulated fold by fold instead of read off a ``(positions, n, targets)`` curve. None of
this may move a result: every case of ``_ctmle_search_pins`` keeps the numbers it had before.
"""

from __future__ import annotations

import dataclasses
import gc
import itertools
import json
import tracemalloc
import types
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from cleverly.estimators import CTMLE
from cleverly.estimators import ctmle as ctmle_module
from cleverly.estimators.ctmle import (
    _indexed_path_iter,
    _penalty_of,
    _PooledPenalty,
    _Selector,
)
from cleverly.learners import GLM
from tests.unit import _ctmle_search_pins as pins
from tests.unit._source_mutation import mutate


@pytest.fixture(scope="module")
def golden() -> dict[str, Any]:
    return json.loads(pins.GOLDEN.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", list(pins.CASES))
def test_a_search_keeps_its_recorded_numbers(name: str, golden: dict[str, Any]) -> None:
    """Counts and selections are equal; numbers agree past any linear-algebra rounding."""
    found, expected = pins.record(pins.fit(name)), golden[name]
    assert found.keys() == expected.keys()
    for field in pins.EXACT_FIELDS:
        assert found.get(field) == expected.get(field), field
    assert found["estimates"].keys() == expected["estimates"].keys()
    for key, values in expected["estimates"].items():
        np.testing.assert_allclose(found["estimates"][key], values, rtol=1e-9, atol=1e-12)
    for field in (*pins.FLOAT_FIELDS, "draws"):
        if field in expected:
            np.testing.assert_allclose(found[field], expected[field], rtol=1e-9, atol=1e-12)


# ------------------------------------------------------------------ the pooled penalty


def _fold_curves(targets: int | None) -> list[np.ndarray]:
    """Unequal folds, each with its own nonzero mean, so the between-fold part is large."""
    rng = np.random.default_rng(3)
    shape = (lambda rows: (rows,)) if targets is None else (lambda rows: (rows, targets))
    return [
        rng.normal(loc=mean, scale=0.5, size=shape(rows))
        for rows, mean in ((40, 1.0), (75, -2.0), (13, 0.5))
    ]


def _pooled(curves: list[np.ndarray]) -> float:
    pooled = _PooledPenalty()
    for curve in curves:
        pooled.add(curve)
    return pooled.value()


@pytest.mark.parametrize("targets", [None, 1, 2])
def test_the_merged_penalty_is_the_penalty_of_the_whole_curve(targets: int | None) -> None:
    curves = _fold_curves(targets)
    assert _pooled(curves) == pytest.approx(_penalty_of(np.concatenate(curves)), rel=1e-13)


def test_the_merged_penalty_needs_its_between_fold_part(monkeypatch: pytest.MonkeyPatch) -> None:
    """The witness against a merge that adds the folds' own squares alone."""
    curves = _fold_curves(2)
    whole = _penalty_of(np.concatenate(curves))
    edit = ("            + gap**2 * (self.count * rows / total)\n", "")
    mutate(monkeypatch, ctmle_module, _PooledPenalty, "add", [edit])
    assert abs(_pooled(curves) - whole) > 0.5


def test_a_merged_penalty_of_fewer_than_two_rows_is_zero() -> None:
    assert _pooled([]) == 0.0
    assert _pooled([np.array([3.0])]) == _penalty_of(np.array([3.0])) == 0.0
    assert _pooled([np.array([3.0]), np.empty(0), np.array([5.0])]) == pytest.approx(
        _penalty_of(np.array([3.0, 5.0])), rel=1e-13
    )


# ------------------------------------------------------------------ the kept candidate


@dataclasses.dataclass(frozen=True)
class _Try:
    """A scripted candidate: what the indexed rule reads and drops."""

    index: int
    start: Any
    risk: float
    targeted: Any
    submodel: Any = "built"


def _scripted(risks: dict[Any, list[float]], *, slim: bool) -> tuple[list[_Try], list[int]]:
    """The indexed rule on a risk table, and the positions it rebuilt."""
    rebuilt: list[int] = []

    def fluctuate(index: int, initial: Any, n_steps: int) -> Any:
        return _Try(index, initial, risks[initial][index], targeted=f"from {index}")

    def rebuild(candidate: Any, initial: Any) -> Any:
        assert candidate.targeted is None and candidate.submodel is None
        assert candidate.start == initial, "rebuilt from another pass's starting fit"
        rebuilt.append(candidate.index)
        return dataclasses.replace(candidate, targeted=f"from {candidate.index}", submodel="built")

    count = len(risks["q"])
    path = list(_indexed_path_iter(count, "q", fluctuate, rebuild if slim else None))  # type: ignore[arg-type]
    return path, rebuilt  # type: ignore[return-value]


NAN = float("nan")
INF = float("inf")


@pytest.mark.parametrize(
    ("risks", "expected"),
    [
        # A jump to 2, a jump to 4, then the end.
        ({"q": [5.0, 6.0, 3.0, 4.0, 9.0], "from 2": [0, 0, 0, 2.0, 1.0]}, [0, 1, 3]),
        # A tie takes the first; the next pass does not improve and settles the rest.
        ({"q": [5.0, 3.0, 3.0, 8.0], "from 1": [0, 0, 7.0, 6.0]}, [0, 2]),
        # A first candidate that is not finite loses to a finite one.
        ({"q": [NAN, 4.0, INF], "from 1": [0, 0, 3.0]}, [0]),
        # None is finite, so the first is accepted each time.
        ({"q": [NAN, INF, NAN], "from 0": [0, NAN, -INF], "from 1": [0, 0, NAN]}, []),
    ],
)
def test_a_pass_keeps_its_best_candidate_and_rebuilds_the_rest(
    risks: dict[Any, list[float]], expected: list[int]
) -> None:
    kept, none = _scripted(risks, slim=False)
    slim, rebuilt = _scripted(risks, slim=True)
    assert none == [] and rebuilt == expected
    assert repr(slim) == repr(kept)
    assert [each.index for each in slim] == list(range(len(risks["q"])))


@pytest.mark.parametrize(
    ("losses", "best"),
    [([NAN, 2.0, 1.0, 1.0], 3), ([NAN, INF, NAN, NAN], 1), ([2.0, 3.0, INF, 2.0], 1)],
)
def test_the_final_step_keeps_the_first_smallest_loss(losses: list[float], best: int) -> None:
    """Position 0 is selected, so the options are positions 1 to 4."""
    selector = types.SimpleNamespace(
        _indexed=([None] * 5, [()] * 5, [""] * 5),
        all_rows=None,
        _fluctuate=lambda covariates, propensity, initial, rows, n_steps, label: next(options),
    )
    made = [types.SimpleNamespace(loss=loss, position=k + 1) for k, loss in enumerate(losses)]
    options = iter(made)
    path = [types.SimpleNamespace(targeted="q", n_steps=1)] * 5
    found = _Selector.final_step(selector, path, 0)  # type: ignore[arg-type]
    assert found is not None
    assert found[0] == best and found[1] is made[best - 1]
    assert next(options, None) is None


# ------------------------------------------------------------------ what a search holds


def _peak(positions: int, strategy: str) -> float:
    """The traced peak of one selection and path, in vectors of n floats."""
    n = 20_000
    rng = np.random.default_rng(8)
    w = rng.normal(size=(n, 8))
    frame = pd.DataFrame(w, columns=[f"W{j}" for j in range(8)])
    frame["A"] = rng.binomial(1, expit(0.5 * w[:, 0] - 0.4 * w[:, 1]))
    frame["Y"] = rng.binomial(1, expit(0.4 * w[:, 0] + 0.3 * frame["A"]))
    settings: dict[str, Any] = {"strategy": strategy, "treatment_learner": GLM(family="binomial")}
    if strategy == "discrete":
        pairs = itertools.combinations([f"W{j}" for j in range(8)], 2)
        settings["candidates"] = list(pairs)[:positions]
    else:
        del settings["treatment_learner"]
        settings["lambdas"] = tuple(np.geomspace(0.1, 0.002, positions))
    estimator = CTMLE(
        outcome_learner=GLM(family="binomial"),
        cross_fit=False,
        selection_folds=2,
        random_state=0,
        estimands=("ate",),
        simultaneous=False,
        **settings,
    )
    peaks: list[int] = []
    select = CTMLE._nuisances

    def traced(self: Any, *args: Any, **kwargs: Any) -> Any:
        gc.collect()
        tracemalloc.start()
        try:
            return select(self, *args, **kwargs)
        finally:
            peaks.append(tracemalloc.get_traced_memory()[1])
            tracemalloc.stop()

    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        patch.setattr(CTMLE, "_nuisances", traced)
        estimator.fit(frame, outcome="Y", treatment="A")
    return max(peaks) / (8.0 * n)


def test_a_longer_covariate_set_path_holds_no_more_rows() -> None:
    """A kept propensity per position would add at least 2 vectors for each of the 14."""
    assert _peak(28, "discrete") - _peak(14, "discrete") < 2.0


def test_a_longer_penalty_path_adds_its_propensities_alone() -> None:
    """The branch reads its (penalties, n, 2) propensities in every pass, so 2 vectors a
    penalty stay. A try's own submodel and targeted fit would add more than 6."""
    added = (_peak(40, "lasso") - _peak(20, "lasso")) / 20.0
    assert added < 3.0


def test_a_lasso_result_keeps_one_propensity_not_the_whole_path() -> None:
    """The path predicts every penalty into one array, and a view of it would keep it alive."""
    values = pins.fit("lasso").nuisance.propensity.values
    owner = values
    while isinstance(owner.base, np.ndarray):
        owner = owner.base
    assert owner.size == values.size


@pytest.mark.parametrize("target", ["rr", "or"])
@pytest.mark.parametrize("patience", [None, 2])
def test_a_ratio_of_means_out_of_range_in_a_fold_is_refused_without_the_penalty(
    target: str, patience: int | None
) -> None:
    """``penalty=False`` does not read the fold's influence curve, but it still refuses a fold
    whose linear fluctuation leaves a mean below zero."""
    rng = np.random.default_rng(8)
    u, v = rng.normal(size=(300, 2)).T
    a = rng.binomial(1, expit(0.8 * u))
    y = rng.binomial(1, expit(-3.5 + 0.8 * u + a))
    frame = pd.DataFrame({"u": u, "v": v, "A": a, "Y": y})
    estimator = CTMLE(
        strategy="greedy",
        penalty=False,
        fluctuation="linear",
        selection_estimand=target,
        estimands=("ate", target),
        outcome_learner=GLM(family="binomial"),
        treatment_learner=GLM(family="binomial"),
        cross_fit=False,
        selection_folds=4,
        random_state=0,
        simultaneous=False,
        patience=patience,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="counterfactual means strictly"):
            estimator.fit(frame, outcome="Y", treatment="A")
