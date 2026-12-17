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
from typing import Any, ClassVar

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
    """Designs of 400 rows against a 100-row cap go in full calls, none above it."""
    designs = _designs(400, 4, 3)
    model, predict = _fitted("linear", designs)
    width = designs["observed"].shape[1]
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", 100 * width * 8)
    sizes: list[int] = []

    def spy(m: Any, z: np.ndarray) -> np.ndarray:
        sizes.append(z.shape[0])
        return predict(m, z)

    stacked = _stacked_predictions(spy, model, designs, None, 400, {})
    assert max(sizes) == 100 and sum(sizes) == len(designs) * 400
    assert len(sizes) == -(-len(designs) * 400 // 100)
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
    # The row cap, not the byte cap, sets the chunk: full to within one block of rows.
    assert 300 * 7 / 8 < max(sizes) <= 300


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


# --- X142 9z part E: the row-block layout -------------------------------------------------


def _mixed_designs(n: int) -> dict[str, Any]:
    """Designs of one width (6) in every layout the row-block path tells apart."""
    rng = np.random.default_rng(8)
    first = np.asfortranarray(rng.normal(size=(n, 4)))
    second = np.asfortranarray(rng.normal(size=(n, 4)))
    observed = rng.normal(size=(n, 1))
    array_level = rng.integers(0, 2, size=n).astype(float)
    designs: dict[str, Any] = {"observed": RowDesign(observed, first, array_level)}
    for k, dose in enumerate(np.linspace(-1.0, 1.0, 7)):
        block = np.broadcast_to(np.array([[dose]]), (n, 1))
        # Levels that change from node to node: a stale level column would show.
        designs[f"node{k}"] = RowDesign(block, first, float(k % 3))
        # The same treatment over other covariates of the same width.
        designs[f"other{k}"] = RowDesign(block, second, float(k % 2))
    for k, dose in enumerate((-0.5, 0.5)):
        # Two treatment columns and no level: covariates one column later, same width.
        pair = np.broadcast_to(np.array([[dose, 2 * dose]]), (n, 2))
        designs[f"pair{k}"] = RowDesign(pair, first, None)
    # A matrix design whose columns are none of the covariates.
    designs["matrix"] = rng.normal(size=(n, 6))
    return designs


def _fitted_on(designs: dict[str, Any]) -> tuple[Any, Callable[[Any, np.ndarray], np.ndarray]]:
    x = np.vstack([_design_rows(d, None) for d in designs.values()])
    y = x @ np.linspace(0.5, 1.5, x.shape[1]) + np.random.default_rng(3).normal(size=x.shape[0])
    return LinearRegression().fit(x, y), lambda m, z: m.predict(z)


@pytest.mark.parametrize("held_out", [False, True])
@pytest.mark.parametrize("chunk_bytes", [2_000, 9_000, 1 << 20])
def test_the_row_block_layout_equals_the_per_design_path(
    monkeypatch: pytest.MonkeyPatch, held_out: bool, chunk_bytes: int
) -> None:
    """Levels that change, two covariate sources, two layouts of one width and a matrix
    design share the chunk; a slot keeps no column that belongs to another design."""
    n = 503
    designs = _mixed_designs(n)
    model, predict = _fitted_on(designs)
    rows = np.sort(np.random.default_rng(4).choice(n, 211, replace=False)) if held_out else None
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", chunk_bytes)
    # The byte check after each call would repair a slot filled from the wrong layout, so the
    # values alone cannot show one: every check must pass, as no learner here writes.
    checks: list[bool] = []
    intact = nuisance_module._slots_intact

    def spy(*args: Any) -> bool:
        checks.append(intact(*args))
        return checks[-1]

    monkeypatch.setattr(nuisance_module, "_slots_intact", spy)
    stacked = _stacked_predictions(predict, model, designs, rows, n, {})
    expected = _per_design(predict, model, designs, rows)
    assert stacked.keys() == expected.keys()
    for name in expected:
        _close(stacked[name], expected[name])
    assert checks and all(checks)


def test_an_in_sample_curve_reads_node_columns_by_row_block(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``rows=None`` with node columns: the base is the F-ordered covariates themselves."""
    designs = _designs(307, 3, 13, level="array")
    model, predict = _fitted("logistic", designs)
    columns = {f"node{k}": k for k in range(13)}
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", 3_000)
    stacked = _stacked_predictions(predict, model, designs, None, 307, columns)
    expected = _per_design(predict, model, designs, None)
    for name, k in columns.items():
        _close(stacked[_NODE_MATRIX][:, k], expected[name])
    _close(stacked["observed"], expected["observed"])


def test_each_slot_copies_a_block_s_covariates_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """After a slot holds a block's covariates, the next designs write only their edges: one
    ``fill_rows`` per block and slot, not one per design."""
    nodes = 40
    designs = _designs(1_000, 5, nodes)
    model, predict = _fitted("linear", designs)
    rows = np.arange(0, 1_000, 2)
    width = designs["observed"].shape[1]
    chunk_rows = 120
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", chunk_rows * width * 8)
    counts = {"rows": 0, "edges": 0}
    fill_rows, fill_edges = RowDesign.fill_rows, RowDesign.fill_edges

    def spy_rows(self: RowDesign, *args: Any) -> None:
        counts["rows"] += 1
        fill_rows(self, *args)

    def spy_edges(self: RowDesign, *args: Any) -> int:
        counts["edges"] += 1
        return fill_edges(self, *args)

    monkeypatch.setattr(RowDesign, "fill_rows", spy_rows)
    monkeypatch.setattr(RowDesign, "fill_edges", spy_edges)
    _stacked_predictions(predict, model, designs, rows, 1_000, {})
    size, count = rows.size, nodes + 1
    blocks = -(-8 * size // chunk_rows)
    slots = chunk_rows // -(-size // blocks)
    # ``fill_rows`` calls ``fill_edges`` itself, once per call.
    assert counts["rows"] == blocks * slots
    assert counts["edges"] == blocks * count


class _Recording(LinearRegression):
    """Records how its input arrives: read-only, and the chunk itself rather than a copy."""

    seen: ClassVar[list[tuple[bool, int]]] = []

    def predict(self, X: Any) -> Any:  # type: ignore[override]
        type(self).seen.append((bool(X.flags.writeable), id(np.asarray(X).base)))
        return super().predict(X)


def test_the_learner_reads_the_chunk_read_only_without_a_copy() -> None:
    from cleverly import SuperLearner
    from cleverly.learners._fitting import predict_mean

    designs = _designs(400, 3, 9)
    x = designs["observed"].rows(None)
    y = x[:, 0] + np.random.default_rng(0).normal(size=x.shape[0])
    for model in (
        _Recording().fit(x, y),
        SuperLearner(library=[_Recording(), Ridge()], task="regression", n_folds=2).fit(x, y),
    ):
        _Recording.seen = []
        _stacked_predictions(
            lambda m, z: predict_mean(m, z, "regression"), model, designs, None, 400, {"node0": 0}
        )
        assert _Recording.seen
        # Read-only, and every call's array a view of one buffer: the library copied nothing.
        assert not any(writeable for writeable, _ in _Recording.seen)
        assert len({base for _, base in _Recording.seen}) == 1


class _Scaling(LinearRegression):
    """Scales its input in place, row by row, before predicting, as a learner may: twice, then
    back by half, exactly, so its prediction is the plain one while its input is left doubled."""

    def predict(self, X: Any) -> Any:  # type: ignore[override]
        X *= 2.0
        return super().predict(X / 2.0)


class _PointerWriter(LinearRegression):
    """Writes into its input through a pointer, past the read-only flag."""

    def predict(self, X: Any) -> Any:  # type: ignore[override]
        import ctypes

        raw = np.ctypeslib.as_array(
            ctypes.cast(X.ctypes.data, ctypes.POINTER(ctypes.c_double)), shape=(X.size,)
        )
        out = super().predict(np.array(X))
        raw[:] = 0.0
        return out


@pytest.mark.parametrize("learner", [_Scaling, _PointerWriter])
def test_a_learner_that_writes_to_its_input_gets_today_s_predictions(
    monkeypatch: pytest.MonkeyPatch, learner: type
) -> None:
    """A write that raises is retried on a writable chunk; one past the flag is found by the
    byte check; either way every later call fills its slots whole, as before part E."""
    designs = _designs(500, 3, 11)
    x = designs["observed"].rows(None)
    y = x[:, 0] + np.random.default_rng(0).normal(size=x.shape[0])
    model = learner().fit(x, y)
    rows = np.arange(0, 500, 2)
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", 60 * x.shape[1] * 8)
    stacked = _stacked_predictions(lambda m, z: m.predict(z), model, designs, rows, 500, {})
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", 1 << 30)
    for name, design in designs.items():
        # Alone, on a writable copy, each design gets what its rows give this learner.
        alone = model.predict(np.ascontiguousarray(_design_rows(design, rows)))
        _close(stacked[name], alone)


def test_a_learner_that_always_raises_raises_its_own_error() -> None:
    class _Broken(LinearRegression):
        def predict(self, X: Any) -> Any:  # type: ignore[override]
            raise ValueError("the learner's own failure")

    designs = _designs(100, 2, 3)
    x = designs["observed"].rows(None)
    model = _Broken().fit(x, x[:, 0])
    with pytest.raises(ValueError, match="the learner's own failure"):
        _stacked_predictions(lambda m, z: m.predict(z), model, designs, None, 100, {"node0": 0})


def test_a_worker_s_designs_share_one_covariate_array() -> None:
    """A fold's designs reach a process worker in one pickle, whose memo keeps one covariate
    array for all of them: the slots can only be reused there if it does."""
    import pickle

    cloudpickle = pytest.importorskip("cloudpickle")

    designs = _designs(50, 3, 4, level="scalar")
    for dumps in (pickle.dumps, cloudpickle.dumps):
        loaded = pickle.loads(dumps(designs))
        assert len({id(design.covariates) for design in loaded.values()}) == 1


class _LastSlotWriter(LinearRegression):
    """Writes one sampled row of the last slot through a pointer, past the read-only flag."""

    rows_per_slot = 0

    def predict(self, X: Any) -> Any:  # type: ignore[override]
        import ctypes

        out = super().predict(np.array(X))
        h = type(self).rows_per_slot
        last = (X.shape[0] // h - 1) * h
        raw = np.ctypeslib.as_array(
            ctypes.cast(X.ctypes.data, ctypes.POINTER(ctypes.c_double)), shape=(X.size,)
        )
        # Row ``last`` (a multiple of the 64-row sample step from its slot's start), every
        # covariate column.
        raw[last * X.shape[1] + 1 : (last + 1) * X.shape[1]] += 1.0
        return out


def test_the_byte_check_reads_every_slot(monkeypatch: pytest.MonkeyPatch) -> None:
    """A write to one row of the last slot, not the first, is still found."""
    designs = _designs(1_200, 3, 30)
    x = designs["observed"].rows(None)
    y = x[:, 0] + np.random.default_rng(0).normal(size=x.shape[0])
    model = _LastSlotWriter().fit(x, y)
    width = x.shape[1]
    chunk_rows = 1_000
    monkeypatch.setattr(nuisance_module, "_STACKED_BYTES", chunk_rows * width * 8)
    size = 1_200
    blocks = -(-8 * size // chunk_rows)
    _LastSlotWriter.rows_per_slot = -(-size // blocks)
    assert chunk_rows // _LastSlotWriter.rows_per_slot < 31  # several batches per block
    stacked = _stacked_predictions(lambda m, z: m.predict(z), model, designs, None, size, {})
    for name, design in designs.items():
        alone = LinearRegression.predict(model, np.ascontiguousarray(_design_rows(design, None)))
        _close(stacked[name], alone)


def test_memory_error_is_raised_and_not_retried() -> None:
    class _OutOfMemory(LinearRegression):
        calls = 0

        def predict(self, X: Any) -> Any:  # type: ignore[override]
            type(self).calls += 1
            raise MemoryError("no room")

    designs = _designs(100, 2, 3)
    x = designs["observed"].rows(None)
    model = _OutOfMemory().fit(x, x[:, 0])
    with pytest.raises(MemoryError):
        _stacked_predictions(lambda m, z: m.predict(z), model, designs, None, 100, {"node0": 0})
    assert _OutOfMemory.calls == 1


def test_a_failed_retry_keeps_the_first_error() -> None:
    class _Broken(LinearRegression):
        def predict(self, X: Any) -> Any:  # type: ignore[override]
            if not X.flags.writeable:
                raise ValueError("read-only failure")
            raise RuntimeError("writable failure")

    designs = _designs(100, 2, 3)
    x = designs["observed"].rows(None)
    model = _Broken().fit(x, x[:, 0])
    with pytest.raises(RuntimeError, match="writable failure") as raised:
        _stacked_predictions(lambda m, z: m.predict(z), model, designs, None, 100, {"node0": 0})
    assert isinstance(raised.value.__cause__, ValueError)
