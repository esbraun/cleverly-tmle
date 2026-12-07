"""A fit's provenance names the arrays it read and the libraries its learners come from.

``data_fingerprint`` digests the arrays that define a point fit's data, and a ``SplitPlan``
binds to it, so it leaves weights, clusters and the other declared design arrays out.
``design_fingerprint`` digests every array the data container holds, so two fits with equal
data and design fingerprints read the same arrays (X148-F3). ``package_versions`` names the
library of every learner the fit used (X148-F4).
"""

from __future__ import annotations

import dataclasses
import sys
import types
import warnings
from collections.abc import Callable, Iterator
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from cleverly.data import CausalData
from cleverly.datasets import make_linear_ate
from cleverly.estimators import TMLE
from cleverly.learners import SuperLearner
from cleverly.provenance import data_fingerprint, design_fingerprint, learner_versions


def _point_data() -> CausalData:
    frame = make_linear_ate(n=120, seed=3)[0]
    rng = np.random.default_rng(0)
    covariates = frame[["W1", "W2", "W3"]].to_numpy()
    return CausalData.from_arrays(
        outcome=frame["Y"].to_numpy(),
        treatment=frame["A"].to_numpy(),
        covariates=covariates,
        weights=rng.uniform(0.5, 2.0, size=len(frame)),
        id=np.repeat(np.arange(len(frame) // 3), 3),
        strata=(covariates[:, 0] > 0).astype(int),
    )


def _longitudinal_data() -> Any:
    from tests.unit.summary_fixtures.longitudinal import means

    return means().data


def _mediation_data() -> Any:
    from tests.unit.summary_fixtures.mediation import study

    return study().data


def _survival_data() -> Any:
    from cleverly.survival.data import ContinuousSurvivalData

    rng = np.random.default_rng(0)
    return ContinuousSurvivalData(
        time=rng.exponential(size=40),
        event=rng.integers(0, 2, size=40),
        treatment=rng.integers(0, 2, size=40).astype(float),
        baseline=rng.normal(size=(40, 2)),
        names=("W1", "W2"),
        causes=None,
    )


CONTAINERS: dict[str, Callable[[], Any]] = {
    "point": _point_data,
    "longitudinal": _longitudinal_data,
    "mediation": _mediation_data,
    "continuous_survival": _survival_data,
}


def _array_fields(value: Any, path: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    """The path to every non-empty array field, walking nested records."""
    if isinstance(value, np.ndarray):
        if value.size:
            yield path
        return
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for field in dataclasses.fields(value):
            yield from _array_fields(getattr(value, field.name), (*path, field.name))
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from _array_fields(item, (*path, index))


def _moved(array: np.ndarray) -> np.ndarray:
    out = array.copy()
    flat = out.reshape(-1)
    if out.dtype == bool:
        flat[0] = not flat[0]
    elif out.dtype.kind in "iu":
        flat[0] = flat[0] + 1
    elif out.dtype.kind == "f":
        flat[0] = flat[0] + 0.5 if np.isfinite(flat[0]) else 0.5
    else:
        flat[0] = "moved"
    return out


def _replaced(value: Any, path: tuple[Any, ...]) -> Any:
    head, *rest = path
    if isinstance(value, (tuple, list)):
        items = list(value)
        items[head] = _moved(items[head]) if not rest else _replaced(items[head], tuple(rest))
        return type(value)(items)
    inner = getattr(value, head)
    new = _moved(inner) if not rest else _replaced(inner, tuple(rest))
    copy = object.__new__(type(value))
    copy.__dict__.update(value.__dict__)
    object.__setattr__(copy, head, new)
    return copy


@pytest.mark.parametrize("family", sorted(CONTAINERS))
def test_every_array_field_moves_the_design_digest(family: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = CONTAINERS[family]()
    digest = design_fingerprint(data)
    paths = list(_array_fields(data))
    assert paths
    for path in paths:
        assert design_fingerprint(_replaced(data, path)) != digest, path
    assert design_fingerprint(_replaced(data, paths[0])) != digest
    assert design_fingerprint(data) == digest


def test_weights_and_clusters_move_only_the_design_digest() -> None:
    data = _point_data()
    assert data.cluster is not None
    for name in ("weights", "cluster", "strata"):
        moved = _replaced(data, (name,))
        assert data_fingerprint(moved) == data_fingerprint(data), name
        assert design_fingerprint(moved) != design_fingerprint(data), name


@pytest.fixture
def library() -> Iterator[type]:
    """A learner class from an installed library with a version."""
    module = types.ModuleType("x148_learner_lib")
    module.__version__ = "9.8.7"  # type: ignore[attr-defined]
    learner = type("Learner", (LinearRegression,), {"__module__": "x148_learner_lib.models"})
    sys.modules["x148_learner_lib"] = module
    try:
        yield learner
    finally:
        del sys.modules["x148_learner_lib"]


def test_learner_versions_walk_stacks_and_pipelines(library: type) -> None:
    pipeline = Pipeline([("scale", StandardScaler()), ("fit", library())])
    stack = SuperLearner([LinearRegression(), pipeline])
    versions = learner_versions({"outcome": stack})
    assert versions["x148_learner_lib"] == "9.8.7"
    assert "sklearn" in versions
    assert "cleverly" not in versions


def test_a_fit_records_its_learners_library(library: type) -> None:
    frame = make_linear_ate(n=200, seed=1)[0]
    result = (
        TMLE(
            outcome_learner=library(),
            treatment_learner=LogisticRegression(max_iter=1000),
            estimands=("ate",),
            cross_fit=False,
            simultaneous=False,
            random_state=0,
        )
        .fit(frame, outcome="Y", treatment="A")
        .single()
    )
    assert result.provenance.package_versions["x148_learner_lib"] == "9.8.7"
    assert result.provenance.design_fingerprint is not None


def _fitted_families() -> dict[str, Callable[[], Any]]:
    from tests.unit.summary_fixtures import (
        longitudinal,
        longitudinal_records,
        survival_continuous,
    )
    from tests.unit.test_assessment_cache_keys import FAMILIES

    return {
        **FAMILIES,
        "longitudinal_rule": longitudinal.rule,
        "continuous_survival": survival_continuous.single_cause,
        "blip": longitudinal_records.blip_projection,
        "structural": longitudinal_records.snmm,
    }


@pytest.mark.parametrize("family", sorted(_fitted_families()))
def test_every_family_records_a_design_digest(family: str) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = _fitted_families()[family]()
    assert result.provenance.design_fingerprint is not None
    assert "sklearn" in result.provenance.package_versions


def _long_panel() -> Any:
    import pandas as pd

    rng = np.random.default_rng(4)
    units = [f"u{index:03d}" for index in range(60)]
    rows = []
    for unit in units:
        outcome = float(rng.normal())
        baseline = float(rng.normal())
        for time in (1, 2):
            rows.append(
                {
                    "id": unit,
                    "t": time,
                    "W": baseline,
                    "L": float(rng.normal()),
                    "A": int(rng.integers(0, 2)),
                    "Y": outcome,
                }
            )
    return pd.DataFrame(rows)


def test_a_long_panel_digests_the_same_on_every_build() -> None:
    """Unit ids are an object array, whose bytes are pointers; the digest reads their text."""
    from cleverly.longitudinal import LongitudinalData

    frame = _long_panel()

    def build() -> Any:
        return LongitudinalData.from_long_panel(
            frame.copy(),
            unit="id",
            time="t",
            treatment="A",
            baseline=["W"],
            time_varying=["L"],
            outcome="Y",
        )

    first, second = build(), build()
    assert design_fingerprint(first) == design_fingerprint(second)
    renamed = frame.assign(id=frame["id"].str.replace("u", "v"))
    other = LongitudinalData.from_long_panel(
        renamed, unit="id", time="t", treatment="A", baseline=["W"], time_varying=["L"], outcome="Y"
    )
    assert design_fingerprint(other) != design_fingerprint(first)


def test_a_learner_that_refuses_to_describe_itself_does_not_fail_the_record() -> None:
    class Refusing:
        @property
        def get_params(self) -> Any:
            raise RuntimeError("no parameters here")

    holder = types.SimpleNamespace(outcome=Refusing(), other=LinearRegression())
    versions = learner_versions(holder)
    assert "sklearn" in versions
