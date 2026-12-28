"""A study owns its data: no edit of the caller's frame or arrays reaches it (X346).

An in-place edit such as ``df.loc[mask, "Y"] = 0`` used to move the next estimate of a study
built from ``df``, with no warning, because the container held views of the frame's memory.
Each container now copies what it reads and refuses writes to what it holds. The sweep in
``test_capability_row_sweep.py`` checks the refusal on every kind of fit.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import polars as pl
import pyarrow as pa
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression

from cleverly import ATE, CausalStudy, PointTreatment
from cleverly.data import CausalData
from cleverly.data.mediation_data import MediationData
from cleverly.data.replicates import ReplicateDesign
from cleverly.estimators.two_phase import CaseControlRecord
from cleverly.longitudinal import LTMLE, LongitudinalData
from cleverly.survival import ContinuousSurvivalTMLE
from cleverly.survival._longitudinal_data import ContinuousLongitudinalData
from cleverly.survival.data import ContinuousSurvivalData
from cleverly.utils.frames import as_frame, own_frame
from tests.unit._container_arrays_support import arrays_of

N = 120


def _columns(seed: int = 0) -> dict[str, np.ndarray]:
    """Float columns that can fill every role of every container."""
    rng = np.random.default_rng(seed)

    def coin(p: float = 0.5) -> np.ndarray:
        return (rng.random(N) < p).astype(float)

    # Units that leave after node 1 hold nothing later.
    retained = coin(0.9)
    late = np.where(retained == 1.0, 1.0, np.nan)
    return {
        "Y": rng.normal(size=N),
        "A": coin(),
        "Z": coin(),
        "V": coin(),
        "M": rng.normal(size=N),
        "W1": rng.normal(size=N),
        "W2": rng.normal(size=N),
        "dose": rng.normal(size=N),
        "observed": np.ones(N),
        "wt": rng.uniform(0.5, 2.0, N),
        "id": np.repeat(np.arange(N / 4), 4),
        "g1": np.full(N, 0.4),
        "g0": np.full(N, 0.6),
        "A1": coin(),
        "A2": coin(),
        "L2": rng.normal(size=N),
        "Y1": rng.normal(size=N),
        "C1": retained,
        "C2": retained.copy(),
        "A2late": coin() * late,
        "L2late": rng.normal(size=N) * late,
        "Ylate": rng.normal(size=N) * late,
        "r1": np.full(N, 0.9),
        "time": rng.choice([0.5, 1.0, 2.0], size=N),
        "event": np.r_[1.0, coin()[1:]],
        "code": rng.choice([0.0, 1.0, 2.0], size=N),
        # Long layouts: two rows per unit.
        "unit": np.repeat(np.arange(N / 2), 2),
        "node": np.tile([1.0, 2.0], N // 2),
        "base": np.repeat(rng.normal(size=N // 2), 2),
        "Yunit": np.repeat(rng.normal(size=N // 2), 2),
        "start": np.tile([0.0, 1.0], N // 2),
        "stop": np.tile([1.0, 2.0], N // 2),
        "last": np.tile([0.0, 1.0], N // 2),
    }


def _pandas_edit(frame: pd.DataFrame, _: dict[str, np.ndarray]) -> None:
    for name in frame.columns:
        frame.loc[frame.index[::2], name] = 7


def _nullable_edit(frame: pd.DataFrame, _: dict[str, np.ndarray]) -> None:
    # On pandas 3 ``.loc`` replaces a nullable column, and this writes to the stored one.
    for name in frame.columns:
        frame[name].array[::2] = 7


def _array_edit(_: Any, columns: dict[str, np.ndarray]) -> None:
    for values in columns.values():
        values[:] = 7.0


#: Each frame layout, and an in-place edit that reaches the memory a view would share.
LAYOUTS: dict[str, tuple[Callable[[dict[str, np.ndarray]], Any], Callable[[Any, Any], None]]] = {
    "pandas": (lambda columns: pd.DataFrame(columns), _pandas_edit),
    "pandas-one-block": (
        lambda columns: pd.DataFrame(np.column_stack(list(columns.values())), columns=[*columns]),
        _pandas_edit,
    ),
    "pandas-nullable": (lambda columns: pd.DataFrame(columns).astype("Float64"), _nullable_edit),
    "pandas-arrow": (
        lambda columns: pa.table(columns).to_pandas(types_mapper=pd.ArrowDtype),
        _array_edit,
    ),
    "polars": (lambda columns: pl.DataFrame(columns), _array_edit),
    "arrow": (lambda columns: pa.table(columns), _array_edit),
}

CONTAINERS: dict[str, Callable[[Any], Any]] = {
    "point": lambda frame: CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W1", "V"],
        delta="observed",
        treatment_delta="observed",
        weights="wt",
        id="id",
        strata=["V"],
    ),
    "point-plain": lambda frame: CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W1", "W2"], intermediate="Z"
    ),
    "point-dose": lambda frame: CausalData.from_frame(
        frame, outcome="Y", treatment="dose", covariates=["W1"], treatment_kind="continuous"
    ),
    "point-vector": lambda frame: CausalData.from_frame(
        frame,
        outcome="Y",
        treatment=["A", "dose"],
        covariates=["W1"],
        continuous_treatment=["dose"],
    ),
    "point-known": lambda frame: CausalData.from_frame(
        frame,
        outcome="Y",
        treatment="A",
        covariates=["W1"],
        treatment_probabilities={1.0: "g1", 0.0: "g0"},
    ),
    "mediation": lambda frame: MediationData.from_design(
        frame, outcome="Y", treatment="A", covariates=["W1"], mediators=["M"], confounder="Z"
    ),
    "longitudinal": lambda frame: LongitudinalData.from_frame(
        frame,
        outcome="Ylate",
        treatment=["A1", "A2late"],
        baseline=["W1"],
        time_varying=[[], ["L2late"]],
        censoring=["C1", "C2"],
        censoring_probabilities={"C1": "r1"},
        id="id",
        weights="wt",
        mechanism_law="target",
    ),
    "longitudinal-binary": lambda frame: LongitudinalData.from_frame(
        frame,
        outcome="Y",
        treatment=["A1", "A2"],
        baseline=["W1"],
        time_varying=[[], ["L2"]],
    ),
    "longitudinal-dose": lambda frame: LongitudinalData.from_frame(
        frame,
        outcome="Y",
        treatment=["dose", "L2"],
        baseline=["W1"],
        continuous_treatment=["dose", "L2"],
    ),
    "long-panel": lambda frame: LongitudinalData.from_long_panel(
        frame, unit="unit", time="node", treatment="A", baseline=["base"], outcome="Yunit"
    ),
    "time-to-event": lambda frame: LongitudinalData.from_time_to_event(
        frame, time="time", event="event", treatment="A", baseline=["W1"], grid=[0.5, 1.0]
    ),
    "time-to-event-causes": lambda frame: LongitudinalData.from_time_to_event(
        frame,
        time="time",
        event="code",
        treatment="A",
        baseline=["W1"],
        grid=[0.5, 1.0],
        causes={1: "relapse", 2: "death"},
    ),
    "exact-times": lambda frame: ContinuousSurvivalData.from_frame(
        frame, time="time", event="event", treatment="A", baseline=["W1"]
    ),
    "exact-times-engine": lambda frame: ContinuousSurvivalTMLE._container(
        frame, time="time", event="event", treatment="A", baseline=["W1"]
    ),
    "exact-times-longitudinal": lambda frame: ContinuousLongitudinalData.from_frame(
        frame,
        id="unit",
        start="start",
        stop="stop",
        event="last",
        treatment="A",
        baseline=["base"],
        time_varying=["W1"],
    ),
}


def _snapshot(container: Any) -> dict[str, np.ndarray]:
    return {path: np.array(array) for path, array in arrays_of(container).items()}


def _assert_unchanged(container: Any, before: dict[str, np.ndarray]) -> None:
    after = arrays_of(container)
    assert after.keys() == before.keys()
    moved = [
        path
        for path, array in after.items()
        if not (
            np.array_equal(array, before[path])
            if array.dtype == object
            else np.array_equal(array, before[path], equal_nan=array.dtype.kind == "f")
        )
    ]
    assert moved == []


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.DataWarning")
@pytest.mark.parametrize("name", list(CONTAINERS))
@pytest.mark.parametrize("layout", list(LAYOUTS))
def test_an_edit_of_the_frame_does_not_reach_a_container(layout: str, name: str) -> None:
    make, edit = LAYOUTS[layout]
    columns = _columns()
    frame = make(columns)
    container = CONTAINERS[name](frame)
    before = _snapshot(container)
    assert before
    edit(frame, columns)
    _assert_unchanged(container, before)


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.DataWarning")
@pytest.mark.parametrize("name", list(CONTAINERS))
def test_a_container_refuses_writes_to_every_array(name: str) -> None:
    container = CONTAINERS[name](pd.DataFrame(_columns()))
    for path, array in arrays_of(container).items():
        with pytest.raises(ValueError, match="read-only"):
            array[...] = 0
            pytest.fail(f"{path} took a write")


def test_the_design_records_refuse_writes() -> None:
    """The replicate design and the case-control record are read by the variance."""
    data = _columns()
    data.update({f"rep{r}": np.where(data["id"] % 3 == r, 0.0, 1.5) for r in range(3)})
    replicated = CausalData.from_frame(
        pd.DataFrame(data),
        outcome="Y",
        treatment="A",
        covariates=["W1"],
        weights="wt",
        replicates=ReplicateDesign(columns=("rep0", "rep1", "rep2"), type="JK1", combined=False),
    )
    arrays = arrays_of(replicated.replicates)
    assert {".multipliers", ".groups", ".rscales"} <= arrays.keys()
    record = CaseControlRecord(None, np.zeros(4), np.full(4, 0.1))  # type: ignore[arg-type]
    arrays.update(arrays_of(record))
    assert [path for path, array in arrays.items() if array.flags.writeable] == []


def _from_arrays(c: dict[str, np.ndarray]) -> Any:
    return CausalData.from_arrays(
        c["Y"],
        c["A"],
        c["W1"],
        weights=c["wt"],
        id=c["id"],
        intermediate=c["Z"],
        delta=c["observed"],
        strata=c["V"],
        treatment_probabilities={1.0: c["g1"], 0.0: c["g0"]},
        mechanism_law="target",
    )


def _build(name: str) -> Any:
    return CONTAINERS[name](pd.DataFrame(_columns(1)))


def _undeclared() -> Any:
    return dataclasses.replace(_build("longitudinal"), known_mechanisms=None, weights=np.ones(N))


#: Each way to hand arrays to a container. ``WW``, ``AA``, ``GG`` and the event arrays are
#: matrices, so a read that keeps the caller's block shows.
FROM_ARRAYS: dict[str, Callable[[dict[str, np.ndarray]], Any]] = {
    "from_arrays": _from_arrays,
    "from_arrays-matrix": lambda c: CausalData.from_arrays(c["Y"], c["A"], c["WW"]),
    "from_arrays-dose": lambda c: CausalData.from_arrays(
        c["Y"], c["dose"], c["W1"], treatment_kind="continuous"
    ),
    "with_outcome": lambda c: _build("point-plain").with_outcome(c["Y"]),
    "with_treatment": lambda c: _build("point-plain").with_treatment(c["A"]),
    "with_treatment-vector": lambda c: _build("point-vector").with_treatment(c["AD"]),
    "with_weights": lambda c: _build("point-plain").with_weights(c["wt"], estimated=False),
    "with_covariates": lambda c: _build("point-plain").with_covariates(c["WW"]),
    "with_extra_covariate": lambda c: _build("point-plain").with_extra_covariate(c["M"], "extra"),
    "with_known_mechanism": lambda c: _build("point-plain").with_known_mechanism(c["GG"]),
    "panel-with_outcome": lambda c: _build("longitudinal").with_outcome(c["Y"]),
    "panel-with_treatment": lambda c: _build("longitudinal-dose").with_treatment(c["WW"]),
    "panel-with_extra_covariate": lambda c: _build("longitudinal").with_extra_covariate(
        c["M"], "extra"
    ),
    "panel-with_node_covariates": lambda c: _build("longitudinal").with_node_covariates(
        c["WW"], ["extra1", "extra2"]
    ),
    "panel-with_events": lambda c: _build("time-to-event").with_events(c["events"], c["kept"]),
    "panel-with_events-causes": lambda c: _build("time-to-event-causes").with_events(
        c["events"], c["kept"], c["causes"]
    ),
    "panel-known-mapping": lambda c: _undeclared().with_known_mechanisms(
        treatment_probabilities={"A1": {1: c["g1"], 0: c["g0"]}},
        censoring_probabilities={"C1": c["r1"]},
    ),
    "panel-known-matrix": lambda c: _undeclared().with_known_mechanisms(
        treatment_probabilities=c["GGG"], censoring_probabilities=c["RR"]
    ),
}


@pytest.mark.filterwarnings("ignore::cleverly.exceptions.DataWarning")
@pytest.mark.parametrize("name", list(FROM_ARRAYS))
def test_an_edit_of_an_array_does_not_reach_a_container(name: str) -> None:
    columns = _columns()
    columns["WW"] = np.asfortranarray(np.column_stack([columns["W1"], columns["W2"]]))
    columns["GG"] = np.column_stack([columns["g0"], columns["g1"]])
    columns["GGG"] = np.stack([columns["GG"], columns["GG"]], axis=1)
    columns["RR"] = np.column_stack([columns["r1"], columns["r1"]])
    columns["AD"] = np.column_stack([columns["A"], columns["dose"]])
    present = ~np.isnan(_build("time-to-event").treatment)
    present &= ~np.isnan(_build("time-to-event-causes").treatment)
    columns["events"] = np.zeros(present.shape, dtype=bool)
    columns["causes"] = np.zeros((*present.shape, 2), dtype=bool)
    # Everyone still present at the last node stays; the others leave at their last node.
    columns["kept"] = np.column_stack([present[:, 1:], np.ones((N, 1), dtype=bool)]) & present
    container = FROM_ARRAYS[name](columns)
    before = _snapshot(container)
    for values in columns.values():
        # The array passed in keeps its own flags: a caller can still write to it.
        assert values.flags.writeable
        values[...] = 1 - values if values.dtype != bool else ~values
    _assert_unchanged(container, before)


# ------------------------------------------------------------------- what a user sees

LEARNERS: dict[str, Any] = {
    "outcome_learner": LinearRegression(),
    "treatment_learner": LogisticRegression(),
}


def _study(frame: Any) -> CausalStudy:
    return CausalStudy(
        frame, design=PointTreatment(outcome="Y", treatment="A", adjustment=("W1", "W2"))
    )


def _ate(study: CausalStudy) -> Any:
    return study.identify(ATE()).estimate(**LEARNERS, cross_fit=False, random_state=0)


def test_a_second_estimate_and_a_refit_do_not_follow_an_edit_of_the_frame() -> None:
    frame = pd.DataFrame(_columns())[["Y", "A", "W1", "W2"]]
    study = _study(frame)
    first = _ate(study)
    psi = first.estimates["ate"].psi
    frame.loc[frame["A"] == 1, "Y"] = 0.0
    # The edit is one that matters: a study built from the edited frame answers otherwise.
    assert abs(_ate(_study(frame)).estimates["ate"].psi - psi) > 1e-3
    assert _ate(study).estimates["ate"].psi == psi
    assert first.estimator.refit(first.data).estimates["ate"].psi == psi


def test_a_longitudinal_estimate_does_not_follow_an_edit_of_the_frame() -> None:
    frame = pd.DataFrame(_columns())
    data = CONTAINERS["longitudinal-binary"](frame)
    engine = LTMLE(
        regimens={"always": [1, 1], "never": [0, 0]},
        reference="never",
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(),
        n_folds=1,
        random_state=0,
    )
    first = engine.fit(data)
    values = {name: estimate.psi for name, estimate in first.estimates.items()}
    frame.loc[frame["A1"] == 1, "Y"] = 50.0
    assert {name: e.psi for name, e in engine.fit(data).estimates.items()} == values
    assert {name: e.psi for name, e in first.estimator.fit(first.data).estimates.items()} == values


@pytest.mark.parametrize("layout", ["pandas", "pandas-arrow", "polars", "arrow"])
def test_the_columns_kept_for_a_score_are_copied(layout: str) -> None:
    make, edit = LAYOUTS[layout]
    columns = {name: _columns()[name] for name in ("Y", "A", "W1", "W2", "M")}
    score = columns["M"].copy()
    frame = make(columns)
    study = _study(frame)
    edit(frame, columns)
    np.testing.assert_array_equal(np.asarray(study._source["M"].to_numpy(), dtype=float), score)


def test_the_copy_of_an_arrow_slice_holds_only_its_rows() -> None:
    table = pa.table({"x": np.arange(100_000.0)}).slice(10, 100)
    copy = own_frame(as_frame(table))
    assert copy.equals(table)
    assert copy.get_total_buffer_size() < 10_000


def test_the_copy_of_an_arrow_backed_column_holds_only_its_values() -> None:
    """The frame's ``attrs`` are not copied with it: they need not be picklable."""
    wide = pd.DataFrame({"x": pd.array(np.arange(100_000.0), dtype="float64[pyarrow]")})
    frame = wide.iloc[10:110]
    frame.attrs["note"] = lambda: None
    copy = own_frame(as_frame(frame))
    pd.testing.assert_frame_equal(copy, frame)
    assert copy["x"].array.__arrow_array__().get_total_buffer_size() < 10_000


def test_a_polars_object_column_beside_the_roles_is_kept() -> None:
    """Polars cannot serialize an object column, so the copy leaves that one as it is."""
    label = object()
    frame = pl.DataFrame({name: _columns()[name] for name in ("Y", "A", "W1", "W2")}).with_columns(
        pl.Series("label", [label] * N, dtype=pl.Object)
    )
    assert _study(frame)._source["label"][0] is label


class _Centres(LogisticRegression):
    """A learner that centres its input in place, which scikit-learn does not forbid."""

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> _Centres:
        X -= 1.0
        return super().fit(X, y, **kwargs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X -= 1.0
        return super().predict_proba(X)


def test_a_learner_that_writes_to_its_input_leaves_the_covariates() -> None:
    """A treatment learner, because its design is the covariates and nothing else."""
    study = _study(pd.DataFrame(_columns()))
    before = np.array(study.data.covariates)
    study.identify(ATE()).estimate(
        outcome_learner=LinearRegression(),
        treatment_learner=_Centres(),
        cross_fit=False,
        random_state=0,
    )
    np.testing.assert_array_equal(study.data.covariates, before)
