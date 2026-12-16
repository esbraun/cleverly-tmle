"""The covariate frame a user's callable reads is a view of the covariates, not a copy (9y).

On pandas the frame shares ``data.covariates`` through a read-only array, and every call of a
:func:`~cleverly.interventions.base.lazy_frame` source returns its own shallow frame, so a
callable's edits reach neither the data nor the frame the next call reads.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly.data import CausalData
from cleverly.interventions import Rule, Support
from cleverly.interventions.base import _covariate_frame, lazy_frame

PANDAS_3 = int(pd.__version__.split(".")[0]) >= 3


def _data(order: str) -> CausalData:
    rng = np.random.default_rng(3)
    n = 60
    if order == "arrays":
        # Numpy input has no backend of its own; its frames are pandas when pandas is installed.
        w = rng.normal(size=(n, 3))
        return CausalData.from_arrays(
            outcome=rng.normal(size=n),
            treatment=rng.integers(0, 2, size=n),
            covariates=w,
            covariate_names=["W0", "W1", "W2"],
        )
    frame = pd.DataFrame(
        {
            "W0": rng.normal(size=n),
            "W1": rng.integers(0, 5, size=n),
            "W2": rng.normal(size=n),
            "A": rng.integers(0, 2, size=n),
            "Y": rng.normal(size=n),
        }
    )
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["W0", "W1", "W2"])
    if order == "C":
        # Fancy indexing gives C-order covariates, whose view has strided columns.
        data = data.subset(np.arange(n)[::-1][:50])
        assert data.covariates.flags.c_contiguous
    return data


def _copied(data: CausalData) -> Any:
    return data.frame_like(
        {name: data.covariates[:, j] for j, name in enumerate(data.covariate_names)}
    )


@pytest.fixture(params=["F", "C", "arrays"])
def data(request: pytest.FixtureRequest) -> CausalData:
    return _data(request.param)


def test_the_view_equals_the_copied_frame(data: CausalData) -> None:
    view = _covariate_frame(data)
    copied = _copied(data)
    pd.testing.assert_frame_equal(view, copied, check_exact=True)
    assert view.to_numpy().tobytes() == copied.to_numpy().tobytes()
    assert list(view.dtypes) == list(copied.dtypes)
    assert np.shares_memory(view.to_numpy(), data.covariates)


def test_a_write_to_the_direct_view_raises_and_leaves_the_data(data: CausalData) -> None:
    before = data.covariates.tobytes()
    view = _covariate_frame(data)
    with pytest.raises(ValueError, match="read-only"):
        view.iloc[0, 0] = 1.0
    assert data.covariates.tobytes() == before
    assert data.covariates.flags.writeable


def test_a_write_through_a_source_reaches_neither_the_data_nor_the_next_call(
    data: CausalData,
) -> None:
    before = data.covariates.tobytes()
    source = lazy_frame(lambda: _covariate_frame(data))
    first = source()
    if PANDAS_3:
        first.loc[0, "W0"] = 99.0
        assert first.loc[0, "W0"] == 99.0
    else:
        with pytest.raises(ValueError, match="read-only"):
            first.loc[first.index[0], "W0"] = 99.0
    assert data.covariates.tobytes() == before
    second = source()
    assert second is not first
    assert second["W0"].to_numpy().tobytes() == data.covariates[:, 0].tobytes()


def test_a_replaced_column_does_not_reach_the_next_call(data: CausalData) -> None:
    source = lazy_frame(lambda: _covariate_frame(data))
    first = source()
    first["W0"] = 0.0
    first.drop(columns=["W2"], inplace=True)
    second = source()
    assert list(second.columns) == list(data.covariate_names)
    assert second["W0"].to_numpy().tobytes() == data.covariates[:, 0].tobytes()
    assert np.shares_memory(second.to_numpy(), data.covariates)


def test_callables_read_by_label_and_by_position(data: CausalData) -> None:
    n = data.n
    # By label (a Series aligned on the frame's index, which must be a RangeIndex 0..n-1)
    # and by position.
    support = Support(
        lambda h: h["W0"] - pd.Series(1.0, index=pd.RangeIndex(len(h))),
        lambda h: h.iloc[:, 0] + 1.0,
    )
    lower, upper = support.bounds(lazy_frame(lambda: _covariate_frame(data)), n)
    assert lower.tobytes() == (data.covariates[:, 0] - 1.0).tobytes()
    assert upper.tobytes() == (data.covariates[:, 0] + 1.0).tobytes()


def test_a_rule_reads_the_view_and_may_write_to_its_frame() -> None:
    data = _data("F")
    before = data.covariates.tobytes()
    seen: list[bool] = []

    def rule(h: Any) -> Any:
        seen.append(np.shares_memory(h.to_numpy(), data.covariates))
        if PANDAS_3:
            h.loc[0, "W0"] = 5.0
        else:
            with pytest.raises(ValueError, match="read-only"):
                h.loc[0, "W0"] = 5.0
        return (h["W2"] > 0).astype(int)

    Rule(rule, name="positive W2", rule_kind="known").density(data)
    assert seen == [True]
    assert data.covariates.tobytes() == before


def test_polars_shares_the_columns() -> None:
    pl = pytest.importorskip("polars")
    rng = np.random.default_rng(4)
    frame = pl.DataFrame(
        {"W0": rng.normal(size=30), "A": rng.integers(0, 2, size=30), "Y": rng.normal(size=30)}
    )
    data = CausalData.from_frame(frame, outcome="Y", treatment="A", covariates=["W0"])
    built = lazy_frame(lambda: _covariate_frame(data))()
    assert isinstance(built, pl.DataFrame)
    assert built["W0"].to_numpy().tobytes() == data.covariates[:, 0].tobytes()


def test_each_msm_design_call_reads_its_own_view() -> None:
    from types import SimpleNamespace

    from cleverly.msm import _arm_design

    data = _data("F")
    frames: list[Any] = []

    def design(label: Any, h: Any) -> Any:
        frames.append(h)
        assert np.shares_memory(h.to_numpy(), data.covariates)
        h["W0"] = 0.0
        return np.column_stack([np.ones(len(h)), np.full(len(h), float(label))])

    model = SimpleNamespace(design=design, terms=("(intercept)", "a"))
    source = lazy_frame(lambda: _covariate_frame(data))
    for label in (0.0, 1.0):
        _arm_design(model, label, source, data.n)  # type: ignore[arg-type]
    assert frames[0] is not frames[1]
    assert np.shares_memory(source().to_numpy(), data.covariates)
    assert source()["W0"].to_numpy().tobytes() == data.covariates[:, 0].tobytes()


def test_the_declared_support_reads_the_view_through_the_fit_path() -> None:
    # A witness through a converted production site: the declared support's bounds are read
    # by ``declared_support_bounds``, which builds its frame with ``_covariate_frame``.
    from cleverly.interventions.policy import declared_support_bounds

    rng = np.random.default_rng(8)
    n = 40
    frame = pd.DataFrame(
        {"W0": rng.normal(size=n), "A": rng.normal(size=n), "Y": rng.normal(size=n)}
    )
    data = CausalData.from_frame(
        frame, outcome="Y", treatment="A", covariates=["W0"], treatment_kind="continuous"
    )
    shared: list[bool] = []

    def lower(h: Any) -> Any:
        shared.append(np.shares_memory(h.to_numpy(), data.covariates))
        return h["W0"] - 10.0

    data = data.with_dose_declarations(treatment_support=Support(lower, 10.0))
    bounds = declared_support_bounds(data)
    assert bounds is not None
    assert shared == [True]
