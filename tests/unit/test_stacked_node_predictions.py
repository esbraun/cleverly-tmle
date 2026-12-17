"""The stacked node predictions of a dose-response curve or a continuous MSM (X142 9z part A).

Every quadrature dose's design is predicted in calls of at most ``_STACKED_BYTES`` (and
``_STACKED_ROWS`` rows), each chunk filled in place from one gather of the fold's covariates.
Each chunk holds the bytes the stacked path before 9z built.  A prediction is compared at
relative 1e-12 (absolute 1e-14), not byte for byte: OpenBLAS rounds the same bytes differently
in the last digit at different memory addresses, so no grouping of rows into calls can promise
the bits.  An in-sample design that is not a node column (a continuous MSM's) is still
predicted whole, F-ordered as the data's covariates are.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

import cleverly.estimators._nuisance as nuisance_module
from cleverly.data.causal_data import RowDesign
from cleverly.dose_response import DoseResponse
from cleverly.estimators import DoseResponseTMLE
from cleverly.estimators._nuisance import _NODE_MATRIX, _design_rows, _stacked_predictions


def _designs(n: int, p: int, nodes: int, *, level: str | None = None) -> dict[str, Any]:
    rng = np.random.default_rng(3)
    # F-ordered, as CausalData stores its covariates.
    covariates = np.asfortranarray(rng.normal(size=(n, p)))
    observed = rng.normal(size=(n, 1))
    level_value: float | np.ndarray | None = None
    if level == "array":
        level_value = rng.integers(0, 2, size=n).astype(float)
    elif level == "scalar":
        level_value = 1.0
    designs: dict[str, Any] = {"observed": RowDesign(observed, covariates, level_value)}
    for k, dose in enumerate(np.linspace(-1.0, 1.0, nodes)):
        block = np.broadcast_to(np.array([[dose]]), (n, 1))
        designs[f"node{k}"] = RowDesign(block, covariates, level_value)
    return designs


def _per_design(
    predict: Callable[[Any, np.ndarray], np.ndarray], model: Any, designs: dict[str, Any], rows: Any
) -> dict[str, np.ndarray]:
    """Each design's rows built C-ordered, as the stacked path before 9z built them
    (``np.vstack`` of the designs' rows), and predicted alone."""
    return {
        name: predict(model, np.ascontiguousarray(_design_rows(design, rows)))
        for name, design in designs.items()
    }


def _frozen_stacked(
    predict: Callable[[Any, np.ndarray], np.ndarray],
    model: Any,
    designs: Any,
    rows: Any,
    n: int,
    node_column: Any,
) -> dict[str, np.ndarray]:
    """The path before 9z, frozen.  The curve (node columns): whole designs ``np.vstack``-ed,
    200,000 rows a call.  The continuous MSM (no node columns): each design alone, as it was
    predicted before its nodes were stacked."""
    if not node_column:
        return {name: predict(model, _design_rows(d, rows)) for name, d in designs.items()}
    names = list(designs)
    size = n if rows is None else rows.size
    per_chunk = max(1, 200_000 // max(size, 1))
    out: dict[str, np.ndarray] = {}
    matrix = np.empty((size, len(node_column)), dtype=float) if node_column else None
    for start in range(0, len(names), per_chunk):
        chunk = names[start : start + per_chunk]
        values = predict(model, np.vstack([_design_rows(designs[name], rows) for name in chunk]))
        for k, name in enumerate(chunk):
            column = node_column.get(name)
            if column is None:
                out[name] = values[k * size : (k + 1) * size]
            else:
                assert matrix is not None
                matrix[:, column] = values[k * size : (k + 1) * size]
    if matrix is not None:
        out[_NODE_MATRIX] = matrix
    return out


def _close(got: np.ndarray, expected: np.ndarray) -> None:
    """Equal to the last digits a numerical library may round differently, and no further."""
    np.testing.assert_allclose(got, expected, rtol=1e-12, atol=1e-14)


def _fitted(
    kind: str, designs: dict[str, Any]
) -> tuple[Any, Callable[[Any, np.ndarray], np.ndarray]]:
    x = designs["observed"].rows(None)
    rng = np.random.default_rng(5)
    if kind == "logistic":
        y = (rng.random(x.shape[0]) < 1.0 / (1.0 + np.exp(-x[:, 0] - x[:, 1]))).astype(float)
        return LogisticRegression(max_iter=300).fit(x, y), lambda m, z: m.predict_proba(z)[:, 1]
    y = x[:, 0] + 0.5 * x[:, 1] + rng.normal(size=x.shape[0])
    return LinearRegression().fit(x, y), lambda m, z: m.predict(z)


@pytest.mark.parametrize("kind", ["logistic", "linear"])
@pytest.mark.parametrize("level", [None, "array", "scalar"])
@pytest.mark.parametrize("held_out", [False, True])
def test_stacked_predictions_equal_the_per_design_path_to_the_last_digits(
    monkeypatch: pytest.MonkeyPatch, kind: str, level: str | None, held_out: bool
) -> None:
    """A chunk boundary inside a design, across designs and at the end leaves every value."""
    designs = _designs(600, 4, 9, level=level)
    model, predict = _fitted(kind, designs)
    rows = np.sort(np.random.default_rng(1).choice(600, 250, replace=False)) if held_out else None
    # 2,000 bytes a chunk: a few dozen rows, so every chunk boundary case is reached.
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", 2_000)
    stacked = _stacked_predictions(predict, model, designs, rows, 600, {})
    expected = _per_design(predict, model, designs, rows)
    assert stacked.keys() == expected.keys()
    for name in expected:
        _close(stacked[name], expected[name])


def test_node_designs_come_back_as_the_columns_of_one_matrix() -> None:
    designs = _designs(300, 3, 5)
    model, predict = _fitted("linear", designs)
    rows = np.arange(0, 300, 3)
    columns = {f"node{k}": k for k in range(5)}
    stacked = _stacked_predictions(predict, model, designs, rows, 300, columns)
    expected = _per_design(predict, model, designs, rows)
    assert set(stacked) == {"observed", _NODE_MATRIX}
    for name, k in columns.items():
        _close(stacked[_NODE_MATRIX][:, k], expected[name])


@pytest.mark.parametrize("level", [None, "array", "scalar"])
def test_fill_rows_writes_the_bytes_rows_gives(level: str | None) -> None:
    """At an index and at a slice (an in-sample fit), with a broadcast block and a level."""
    designs = _designs(200, 3, 2, level=level)
    for design in designs.values():
        index = np.array([5, 0, 199, 17, 17])
        out = np.empty((index.size, design.shape[1]), dtype=design.dtype)
        design.fill_rows(out, design.covariates[index], index)
        assert out.tobytes() == design.rows(index).tobytes()
        out = np.empty((30, design.shape[1]), dtype=design.dtype)
        design.fill_rows(out, design.covariates[40:70], slice(40, 70))
        assert out.tobytes() == np.ascontiguousarray(design.rows(None)[40:70]).tobytes()


def test_no_call_exceeds_the_cap_and_a_design_larger_than_it_is_split(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """One design of 400 rows against a 100-row cap goes in four calls, none above it."""
    designs = _designs(400, 4, 3)
    model, predict = _fitted("linear", designs)
    width = designs["observed"].shape[1]
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", 100 * width * 8)
    sizes: list[int] = []

    def spy(m: Any, z: np.ndarray) -> np.ndarray:
        sizes.append(z.shape[0])
        return predict(m, z)

    stacked = _stacked_predictions(spy, model, designs, None, 400, {})
    assert max(sizes) == 100 and sum(sizes) == 4 * 400 and len(sizes) == 16
    expected = _per_design(predict, model, designs, None)
    for name in expected:
        _close(stacked[name], expected[name])


def test_the_row_cap_binds_a_narrow_design(monkeypatch: pytest.MonkeyPatch) -> None:
    designs = _designs(500, 2, 4)
    model, predict = _fitted("linear", designs)
    monkeypatch.setattr(nuisance_module, "_STACKED_ROWS", 300)
    sizes: list[int] = []

    def spy(m: Any, z: np.ndarray) -> np.ndarray:
        sizes.append(z.shape[0])
        return predict(m, z)

    _stacked_predictions(spy, model, designs, None, 500, {})
    assert max(sizes) == 300


def _curve_fit(monkeypatch: pytest.MonkeyPatch) -> dict[str, int]:
    """Count the covariate gathers of a cross-fitted curve fit's outcome stage."""
    counts = {"gathered": 0, "design": 0}
    gathered = nuisance_module._gathered
    gather = RowDesign._gather

    def spy_gathered(*args: Any, **kwargs: Any) -> Any:
        counts["gathered"] += 1
        return gathered(*args, **kwargs)

    def spy_gather(self: RowDesign, index: Any) -> Any:
        counts["design"] += 1
        return gather(self, index)

    monkeypatch.setattr(nuisance_module, "_gathered", spy_gathered)
    monkeypatch.setattr(RowDesign, "_gather", spy_gather)
    rng = np.random.default_rng(2)
    n = 400
    w = rng.normal(size=(n, 2))
    a = np.clip(1.5 + 0.5 * w[:, 0] + rng.normal(size=n), 0.0, 3.0)
    frame = pd.DataFrame(w, columns=["W0", "W1"])
    frame["A"] = a
    frame["Y"] = 0.2 * a + w[:, 1] + rng.normal(size=n)
    curve = DoseResponse(doses=(1.0, 2.0), bandwidths=(0.6,), support=(0.3, 2.7))
    DoseResponseTMLE(
        curve,
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=300),
        q_bounds=(-6.0, 7.0),
        fluctuation="linear",
        density_bins=6,
        n_folds=5,
        random_state=0,
    ).fit(frame, outcome="Y", treatment="A", covariates=["W0", "W1"])
    return counts


def test_a_fold_gathers_its_covariates_once_for_every_node(monkeypatch: pytest.MonkeyPatch) -> None:
    """The witness that the shared gather is in force: one per fold, none per node design.

    The only per-design gathers left are each fold's training rows of the observed design.
    """
    counts = _curve_fit(monkeypatch)
    assert counts["gathered"] == 5
    assert counts["design"] == 5


def test_a_continuous_msm_predicts_its_quadrature_doses_stacked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The MSM's node designs take the stacked path, as the curve's do; before 9z each was
    predicted in a learner call of its own."""
    from cleverly.estimators import TMLE
    from cleverly.msm import MSM

    seen: list[int] = []
    stacked = nuisance_module._stacked_predictions

    def spy(predict: Any, model: Any, designs: Any, *args: Any, **kwargs: Any) -> Any:
        seen.append(len(designs))
        return stacked(predict, model, designs, *args, **kwargs)

    monkeypatch.setattr(nuisance_module, "_stacked_predictions", spy)
    rng = np.random.default_rng(11)
    n = 300
    w = rng.normal(size=n)
    a = 0.4 * w + rng.normal(size=n)
    frame = pd.DataFrame({"Y": 1.0 + 2.0 * a + 0.3 * w + rng.normal(size=n), "A": a, "W": w})
    TMLE(
        msm=MSM.linear(doses=(-1.0, 1.0)),
        q_bounds=(-12.0, 14.0),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=1000),
        density_bins=6,
        n_folds=3,
        simultaneous=False,
        random_state=3,
    ).fit(frame, outcome="Y", treatment="A", covariates=("W",), treatment_kind="continuous")
    assert len(seen) == 3 and min(seen) > 10


def _dose_frame(n: int, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    w = rng.normal(size=(n, 3))
    a = np.clip(1.5 + 0.5 * w[:, 0] + rng.normal(size=n), 0.0, 3.0)
    frame = pd.DataFrame(w, columns=["W0", "W1", "W2"])
    frame["A"] = a
    frame["Y"] = 0.2 * a + w[:, 1] - 0.3 * w[:, 2] + rng.normal(size=n)
    return frame


def _learner(kind: str) -> Any:
    from cleverly.learners import SuperLearner

    if kind == "linear":
        return LinearRegression()
    return SuperLearner([LinearRegression(), ("ridge", Ridge(alpha=2.0))])


@pytest.mark.parametrize("learner", ["linear", "super"])
@pytest.mark.parametrize("cross_fit", [True, False])
@pytest.mark.parametrize("route", ["curve", "msm"])
def test_estimates_equal_the_frozen_stacked_path(
    monkeypatch: pytest.MonkeyPatch, learner: str, cross_fit: bool, route: str
) -> None:
    """A whole fit, estimates and standard errors, against the path before 9z (frozen above),
    for the curve and the continuous MSM, cross-fitted and in sample."""
    from cleverly.estimators import TMLE
    from cleverly.msm import MSM

    frame = _dose_frame(500, 7)

    def fit() -> Any:
        if route == "curve":
            return DoseResponseTMLE(
                DoseResponse(doses=(1.0, 2.0), bandwidths=(0.6,), support=(0.3, 2.7)),
                outcome_learner=_learner(learner),
                treatment_learner=LogisticRegression(max_iter=300),
                q_bounds=(-8.0, 9.0),
                fluctuation="linear",
                density_bins=6,
                cross_fit=cross_fit,
                n_folds=4,
                random_state=0,
            ).fit(frame, outcome="Y", treatment="A", covariates=["W0", "W1", "W2"])
        return TMLE(
            msm=MSM.linear(doses=(0.5, 2.5)),
            q_bounds=(-8.0, 9.0),
            outcome_learner=_learner(learner),
            treatment_learner=LogisticRegression(max_iter=300),
            density_bins=6,
            cross_fit=cross_fit,
            n_folds=4,
            simultaneous=False,
            random_state=0,
        ).fit(
            frame,
            outcome="Y",
            treatment="A",
            covariates=("W0", "W1", "W2"),
            treatment_kind="continuous",
        )

    now = fit().to_frame()
    monkeypatch.setattr(nuisance_module, "_stacked_predictions", _frozen_stacked)
    before = fit().to_frame()
    pd.testing.assert_frame_equal(now, before, check_exact=False, rtol=1e-12, atol=1e-14)


def test_an_in_sample_msm_predicts_each_design_whole(monkeypatch: pytest.MonkeyPatch) -> None:
    """In sample the MSM's designs keep the per-design path: the data's covariates are F-ordered
    and a stacked C-ordered chunk could move the last digit."""
    from cleverly.estimators import TMLE
    from cleverly.msm import MSM

    calls: list[int] = []
    stacked = nuisance_module._stacked_predictions

    def spy(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        return stacked(*args, **kwargs)

    monkeypatch.setattr(nuisance_module, "_stacked_predictions", spy)
    TMLE(
        msm=MSM.linear(doses=(0.5, 2.5)),
        q_bounds=(-8.0, 9.0),
        outcome_learner=LinearRegression(),
        treatment_learner=LogisticRegression(max_iter=300),
        density_bins=6,
        cross_fit=False,
        simultaneous=False,
        random_state=0,
    ).fit(
        _dose_frame(300, 3),
        outcome="Y",
        treatment="A",
        covariates=("W0", "W1", "W2"),
        treatment_kind="continuous",
    )
    assert calls == []


def test_node_memory_outcome_stage_golden() -> None:
    """The outcome stage at R0 (X158's 17-bin curve: 1,824 nodes, 356 columns, 10 folds), term
    by term: the 64 MiB chunk with two prediction columns, the fold's gathered covariates and
    the fold fit's training copy.  Dropping the gathered covariates, or counting the chunk at
    200,000 rows, moves the value."""
    from cleverly.estimators.dose_response import _MEMORY_MARGIN, node_memory

    n, nodes, width = 100_000, 1_824, 356
    got = node_memory(
        n=n, n_nodes=nodes, rule_nodes=1_216, width=width, cells=10, n_jobs=1, n_folds=10
    )
    chunk_rows = (64 << 20) // (8 * width) + 1
    outcome = 8 * chunk_rows * (width + 2) + 8 * 10_000 * width + 2 * n * 8 * (width + 1)
    assert got == int(nodes * n * 8 + _MEMORY_MARGIN * outcome)
    dropped = 8 * chunk_rows * (width + 2) + 2 * n * 8 * (width + 1)
    by_rows = 8 * 200_000 * (width + 2) + 8 * 10_000 * width + 2 * n * 8 * (width + 1)
    for wrong in (dropped, by_rows):
        assert got != int(nodes * n * 8 + _MEMORY_MARGIN * wrong)


@pytest.mark.parametrize("cross_fit", [True, False])
def test_node_memory_covers_a_fit_where_the_byte_cap_binds(
    monkeypatch: pytest.MonkeyPatch, cross_fit: bool
) -> None:
    """A traced cell with a 64 KiB chunk (the byte cap binds, not the row cap), cross-fitted
    and in sample: the peak from the outcome fit to the band's end stays under the count."""
    import tracemalloc

    import cleverly.estimators.dose_response as module

    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", 64 << 10)
    monkeypatch.setattr(module, "_STACKED_BYTES", 64 << 10)
    monkeypatch.setattr(module, "TILE_BYTES", 256 * 1024)
    seen: dict[str, int] = {}
    fitting = nuisance_module.cross_fit_companion
    banding = module.simultaneous_bands
    count = module.node_memory

    def companion(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("node_designs"):
            seen["base"] = tracemalloc.get_traced_memory()[0]
            tracemalloc.reset_peak()
        return fitting(*args, **kwargs)

    def band(*args: Any, **kwargs: Any) -> Any:
        out = banding(*args, **kwargs)
        seen["peak"] = tracemalloc.get_traced_memory()[1] - seen["base"]
        return out

    def counted(**kwargs: Any) -> int:
        seen["predicted"] = count(**kwargs)
        return seen["predicted"]

    monkeypatch.setattr(nuisance_module, "cross_fit_companion", companion)
    monkeypatch.setattr(module, "simultaneous_bands", band)
    monkeypatch.setattr(module, "node_memory", counted)
    tracemalloc.start()
    try:
        DoseResponseTMLE(
            DoseResponse(
                doses=tuple(np.linspace(0.6, 2.4, 6)), bandwidths=(0.5,), support=(0.3, 2.7)
            ),
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=300),
            q_bounds=(-8.0, 9.0),
            fluctuation="linear",
            density_bins=10,
            cross_fit=cross_fit,
            random_state=0,
        ).fit(_dose_frame(3_000, 5), outcome="Y", treatment="A", covariates=["W0", "W1", "W2"])
    finally:
        tracemalloc.stop()
    assert seen["peak"] <= seen["predicted"] <= 1.5 * seen["peak"]
