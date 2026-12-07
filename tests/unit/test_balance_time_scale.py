"""Balance over time at scale computes the same bits as before (X143 part 2, X181-F4).

The X143 rewrite of the per-stratum cells, the band layers and the null form reads no
full-length masks and holds no layer matrices, and must leave every value unchanged. The oracle
is a frozen copy of the three modules from before the rewrite (``tests/unit/_balance_frozen``):
each test computes a result both ways and compares the bits. Witness panels carry the cases a
blockwise reduction can get wrong (partial and whole-group NaN, infinities, constant groups, a
singleton group, a stratum with no reference rows, a three-level node, data weights, a partial
finite pattern), and the chunk and block sizes are shrunk so that every chunked path runs.
Mutation controls show that the comparison sees a reordered sum or a re-associated product.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Iterator, Sequence
from dataclasses import astuple, fields, replace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

import tests.unit._balance_frozen._balance_bands as frozen_bb
import tests.unit._balance_frozen._balance_time_bands as frozen_tb
import tests.unit._balance_frozen.balance_time as frozen_bt
from cleverly.longitudinal.data import LongitudinalData
from cleverly.longitudinal.sequential import Mechanism
from cleverly.sensitivity import _balance_bands as bb
from cleverly.sensitivity import _balance_time_bands as tb
from cleverly.sensitivity import balance_time as bt

BOUNDS = (0.01, 1.0)
N = 900


# ----------------------------------------------------------------------------- comparison


def _bits(value: Any) -> Any:
    """``value`` with every float replaced by its bytes, so equality is bitwise and NaN-safe."""
    if isinstance(value, float | np.floating):
        return np.float64(value).tobytes()
    if isinstance(value, np.ndarray):
        return (value.dtype.str, value.shape, np.ascontiguousarray(value).tobytes())
    if isinstance(value, dict):
        return {key: _bits(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return type(value)(_bits(item) for item in value)
    return value


def _same(left: Any, right: Any) -> bool:
    return bool(_bits(left) == _bits(right))


def _empty(lay: Any, treatment: np.ndarray, contrast: Any) -> bool:
    return not all(np.any((treatment == arm) & (lay.base > 0)) for arm in contrast.spread)


def _check_form(form: Any, lay: Any, treatment: np.ndarray, cluster: Any = None) -> int:
    """``form`` is the frozen null form of ``lay``; a contrast the frozen copy raised on is NaN.

    The frozen null form divided by an empty arm's total (a layer with no weighted row in a
    group the contrast reads) and raised; the rewrite leaves those rows NaN. The other
    contrasts are compared with the frozen form of a layout without the empty ones. Returns
    how many contrasts were empty.
    """
    columns = lay.matrix.shape[1]
    kept = [c for c in lay.contrasts if not _empty(lay, treatment, c)]
    parts = [slice(k * columns, (k + 1) * columns) for k, c in enumerate(lay.contrasts)]
    full = [
        part for part, c in zip(parts, lay.contrasts, strict=True) if not _empty(lay, treatment, c)
    ]
    for part, contrast in zip(parts, lay.contrasts, strict=True):
        if _empty(lay, treatment, contrast):
            assert np.isnan(form.centre[part]).all() and np.isnan(form.se[part]).all()
            assert not form.not_psd[part].any()
    if kept:
        expected = frozen_bb.null_form(replace(lay, contrasts=tuple(kept)), treatment, cluster)
        got = [
            np.concatenate([getattr(form, name)[p] for p in full])
            for name in ("centre", "se", "not_psd")
        ]
        assert _same(got, list(astuple(expected)))
    return len(lay.contrasts) - len(kept)


def _rows_bits(rows: Sequence[Any]) -> list[Any]:
    return [_bits(astuple(row)) for row in rows]


def _bands_bits(bands: Any) -> Any:
    return _bits(
        (
            bands.se,
            bands.low,
            bands.high,
            bands.p,
            bands.finding,
            bands.family,
            bands.reference,
            bands.draws,
            bands.seed,
            bands.e_min,
            bands.notes,
        )
    )


def _layouts_bits(lay: Any) -> Any:
    contrasts = tuple(astuple(contrast) for contrast in lay.contrasts)
    return _bits((lay.score, lay.clipped, lay.base, lay.matrix, contrasts))


# ----------------------------------------------------------------------------- panels


def _panel(seed: int = 5, n: int = N) -> dict[str, Any]:
    """A three-node panel with declared laws: a three-level middle node and data weights."""
    rng = np.random.default_rng(seed)
    baseline = rng.normal(size=(n, 4))
    w = baseline[:, 0]
    p1 = expit(0.6 * w)
    a1 = (rng.random(n) < p1).astype(float)
    l1 = rng.normal(size=(n, 3)) + 0.3 * w[:, None]
    logits = np.column_stack([np.zeros(n), 0.5 * l1[:, 0], -0.4 * w + 0.2 * a1])
    p2 = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    a2 = (rng.random(n)[:, None] > np.cumsum(p2, axis=1)).sum(axis=1).astype(float)
    l2 = rng.normal(size=(n, 2)) + 0.2 * a2[:, None]
    p3 = expit(0.4 * l2[:, 0] - 0.3 * a1)
    a3 = (rng.random(n) < p3).astype(float)
    frame = pd.DataFrame(
        {
            **{f"W{j}": baseline[:, j] for j in range(4)},
            "A1": a1,
            **{f"L1_{j}": l1[:, j] for j in range(3)},
            "A2": a2,
            **{f"L2_{j}": l2[:, j] for j in range(2)},
            "A3": a3,
            "Y": rng.normal(size=n),
        }
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        data = LongitudinalData.from_frame(
            frame,
            outcome="Y",
            treatment=["A1", "A2", "A3"],
            baseline=[f"W{j}" for j in range(4)],
            time_varying=[[f"L1_{j}" for j in range(3)], [f"L2_{j}" for j in range(2)], []],
        )
    mechanism = Mechanism(
        treatment=({}, {}, {}),
        censoring=({}, {}, {}),
        treatment_observed=(np.column_stack([1 - p1, p1]), p2, np.column_stack([1 - p3, p3])),
        censoring_observed=(),
    )
    exposures, _ = bt.longitudinal_exposures(data, mechanism, BOUNDS, feedback=True)
    return {
        "exposures": list(exposures),
        "base": rng.uniform(0.5, 2.0, size=n),
        "n": n,
        "data": data,
        "mechanism": mechanism,
    }


def _witnessed(
    exposure: Any, rng: np.random.Generator, order: str, *, group_nan: bool = True
) -> Any:
    """``exposure`` with witness values written into its covariate columns.

    ``order`` is ``"F"`` or ``"C"`` for columns that are views of one ``(n, C)`` matrix of that
    order, ``"T"`` for rows of one ``(C, n)`` matrix (the copy-a-run paths of
    :func:`exposure_matrix`), or ``"own"`` for separate arrays (its one-column runs).
    """
    names = [(name, node) for name, node, _ in exposure.covariates]
    owner = np.array(np.column_stack([c for _, _, c in exposure.covariates]), order="F")
    group = exposure.group
    count = owner.shape[1]
    if count > 0:  # partial NaN in one group: a layer with a partial finite pattern
        owner[(group == 1) & (rng.random(owner.shape[0]) < 0.3), 0] = np.nan
    if count > 1 and group_nan:  # every row of one group NaN: the row is not produced
        owner[group == 1, 1] = np.nan
    if count > 2:  # infinities in one group
        owner[np.flatnonzero(group == 0)[:3], 2] = np.inf
        owner[np.flatnonzero(group == 0)[3:4], 2] = -np.inf
    if count > 3:  # constant within each group, different between them
        owner[:, 3] = np.where(group >= 0, group, 0).astype(float)
    if count > 5:  # constant on one stratum's rows only, so that stratum leaves it out
        read = np.flatnonzero(exposure.rows & (group >= 0))
        codes, sizes = np.unique(exposure.strata[read], return_counts=True)
        owner[read[exposure.strata[read] == codes[np.argmax(sizes)]], 4] = 7.0
    if count > 4:  # a missing value on the last read row: the finite flags read every row
        owner[np.flatnonzero(group >= 0)[-1], count - 1] = np.nan
    if order == "C":
        owner = np.ascontiguousarray(owner)
    if order == "T":  # the data's baseline block: each column a row of a (C, n) matrix
        rows_owner = np.ascontiguousarray(owner.T)
        columns = [rows_owner[j] for j in range(count)]
    else:
        columns = [owner[:, j] if order != "own" else owner[:, j].copy() for j in range(count)]
    law = exposure.law
    if law is not None:  # a zero score on some reference rows: the null form's guarded branch
        law = law.copy()
        zero = np.flatnonzero(group == exposure.reference)[:25]
        law[zero] = 0.0
        law[zero, exposure.reference] = 1.0
    return replace(
        exposure,
        covariates=[
            (name, node, column) for (name, node), column in zip(names, columns, strict=True)
        ],
        law=law,
    )


def _odd_strata(exposure: Any, *, empty_reference: bool = False) -> Any:
    """A singleton group in one stratum, and with ``empty_reference`` no reference row in another."""
    group = exposure.group.copy()
    read = np.flatnonzero(exposure.rows & (group >= 0))
    strata = np.unique(exposure.strata[read])
    assert strata.size >= 2
    other = next(code for code in exposure.labels if code != exposure.reference)
    first = read[exposure.strata[read] == strata[0]]
    group[first] = exposure.reference
    group[first[0]] = other
    if empty_reference:
        group[read[exposure.strata[read] == strata[1]]] = other
    return replace(exposure, group=group)


def _witness_exposures(
    panel: dict[str, Any],
    order: str,
    *,
    empty_reference: bool = False,
    group_nan: bool = True,
    odd: bool = True,
) -> list[Any]:
    rng = np.random.default_rng(17)
    out = []
    for exposure in panel["exposures"]:
        changed = _witnessed(exposure, rng, order, group_nan=group_nan)
        if odd and exposure.exposure == "A3":
            changed = _odd_strata(changed, empty_reference=empty_reference)
        out.append(changed)
    return out


@pytest.fixture(scope="module")
def panel() -> dict[str, Any]:
    return _panel()


@pytest.fixture(scope="module", params=["F", "C", "T", "own"])
def witness(request: pytest.FixtureRequest, panel: dict[str, Any]) -> dict[str, Any]:
    order = str(request.param)
    return {**panel, "exposures": _witness_exposures(panel, order), "order": order}


def _rows(module: Any, exposures: Sequence[Any], base: np.ndarray) -> list[Any]:
    rows: list[Any] = []
    for exposure in exposures:
        rows.extend(module._cells(exposure, base)[0])
    return rows


@pytest.fixture
def small_chunks(monkeypatch: pytest.MonkeyPatch, panel: dict[str, Any]) -> Iterator[None]:
    """Chunks and blocks small enough that every chunked path splits, in both copies.

    The null form's column blocks must match between the copies, because a one-column block is
    summed pairwise and a wider one row by row; the row chunks and gathers are the rewrite's own.
    """
    monkeypatch.setattr(bb, "_NULL_CHUNK", 200)
    monkeypatch.setattr(bt, "_GATHER_ELEMENTS", 3 * 97)
    monkeypatch.setattr(bt, "_FILL_ROWS", 128)
    yield


@pytest.fixture(params=[1, 3, 64])
def block_width(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> int:
    """Null-form blocks of one column, of three, and of every column, in both copies."""
    width = int(request.param)
    # A block holds _BLOCK // n columns; n is at most N on these panels.
    monkeypatch.setattr(bb, "_BLOCK", width * N)
    monkeypatch.setattr(frozen_bb, "_BLOCK", width * N)
    return width


# ----------------------------------------------------------------------------- the cells


def test_the_cells_are_the_frozen_cells(witness: dict[str, Any], small_chunks: None) -> None:
    base = witness["base"]
    for exposure in witness["exposures"]:
        new_rows, new_lost = bt._cells(exposure, base)
        old_rows, old_lost = frozen_bt._cells(exposure, base)
        assert new_rows, exposure.exposure
        assert _rows_bits(new_rows) == _rows_bits(old_rows)
        assert astuple(new_lost) == astuple(old_lost)


@pytest.mark.parametrize("feedback", [True, False])
def test_the_exposures_are_the_frozen_exposures(panel: dict[str, Any], feedback: bool) -> None:
    """Built from a three-node panel, so a stratum is a history of two treatments, one of them
    three-level: the mixed-radix stratum codes and every other field are the frozen ones."""
    args = (panel["data"], panel["mechanism"], BOUNDS)
    new, new_bound = bt.longitudinal_exposures(*args, feedback=feedback)
    old, old_bound = frozen_bt.longitudinal_exposures(*args, feedback=feedback)
    assert _same(new_bound, old_bound)
    assert len(new) == len(old)
    assert any(np.unique(exposure.strata[exposure.rows]).size > 3 for exposure in new)
    for e_new, e_old in zip(new, old, strict=True):
        assert [f.name for f in fields(e_new)] == [f.name for f in fields(e_old)]
        for field in fields(e_new):
            assert _same(getattr(e_new, field.name), getattr(e_old, field.name)), field.name


def test_the_witnesses_reach_their_paths(witness: dict[str, Any]) -> None:
    """The witness panel holds what it claims: dropped strata, missing rows, partial layers."""
    base = witness["base"]
    rows = _rows(bt, witness["exposures"], base)
    # A covariate NaN on every row of one group is not compared for that group.
    assert any(not math.isfinite(row.smd_unweighted) for row in rows)
    assert {row.levels for row in rows} >= {"1 vs 0", "2 vs 0"}
    sources, _, _ = tb._sources(witness["exposures"], rows, base, None, {})
    partial = [
        layer
        for source in sources
        for stratum in source.strata
        for layer in stratum.layers
        if not layer.local.all()
    ]
    assert partial
    # A covariate constant on one stratum's rows only, varying elsewhere: left out there.
    assert any(not layer.eligible.all() for layer in _layers(sources))


def test_the_matrix_holds_the_columns(witness: dict[str, Any], small_chunks: None) -> None:
    for exposure in witness["exposures"]:
        matrix = bt.exposure_matrix(exposure)
        assert matrix.flags.c_contiguous
        expected = np.column_stack([np.asarray(c, dtype=float) for _, _, c in exposure.covariates])
        assert _same(matrix, expected)


# ----------------------------------------------------------------------------- the layers


def _layers(sources: Sequence[Any]) -> list[Any]:
    return [layer for s in sources for stratum in s.strata for layer in stratum.layers]


def test_the_layers_are_the_frozen_layers(witness: dict[str, Any], small_chunks: None) -> None:
    base = witness["base"]
    exposures = witness["exposures"]
    rows = _rows(bt, exposures, base)
    cluster = np.arange(witness["n"]) // 3
    for codes in (None, cluster):
        new, new_every, new_total = tb._sources(exposures, rows, base, codes, {1: "left out"})
        old, old_every, old_total = frozen_tb._sources(exposures, rows, base, codes, {1: "x"})
        assert new_total == old_total
        assert [count for _, count in new_every] == [count for _, count in old_every]
        assert [(s.diagnostic, s.exposure) for s in new] == [
            (s.diagnostic, s.exposure) for s in old
        ]
        for source_new, source_old in zip(new, old, strict=True):
            assert source_new.origin is not None
            matrix = bt.exposure_matrix(source_new.origin)
            for s_new, s_old in zip(source_new.strata, source_old.strata, strict=True):
                assert _same(s_new.law, s_old.law)
                for l_new, l_old in zip(s_new.layers, s_old.layers, strict=True):
                    for name in ("local", "treatment", "cluster", "keys", "eligible"):
                        assert _same(getattr(l_new, name), getattr(l_old, name)), name
                    expected = _layouts_bits(l_old.lay)
                    for lay in (l_new.layout(), l_new.layout(matrix)):
                        assert lay.matrix.flags.c_contiguous
                        assert _layouts_bits(lay) == expected


@pytest.mark.parametrize("clustered", [False, True])
def test_the_null_form_is_the_frozen_null_form(
    witness: dict[str, Any], small_chunks: None, block_width: int, clustered: bool
) -> None:
    base = witness["base"]
    exposures = witness["exposures"]
    rows = _rows(bt, exposures, base)
    codes = np.arange(witness["n"]) // 3 if clustered else None
    new, _, _ = tb._sources(exposures, rows, base, codes, {})
    old, _, _ = frozen_tb._sources(exposures, rows, base, codes, {})
    checked = 0
    for l_new, l_old in zip(_layers(new), _layers(old), strict=True):
        cluster = None if l_new.cluster is None else np.asarray(l_new.cluster, dtype=float)
        form = bb.null_form(l_new.layout(), l_new.treatment, cluster)
        checked += len(l_old.lay.contrasts) - _check_form(form, l_old.lay, l_old.treatment, cluster)
    assert checked > 0


@pytest.mark.parametrize("empty_reference", [False, True])
def test_an_arm_with_no_row_has_no_null_form(
    panel: dict[str, Any], small_chunks: None, empty_reference: bool
) -> None:
    """A layer with no row in one group: its null form is NaN, where it used to raise.

    Two ways to get one: a covariate missing on every row of a group in a stratum (its layer
    holds the other group alone), and a stratum with no reference row (the cells drop it, but
    the band layers come from the law, which can expect rows the data does not hold). The
    normal reference divided by the empty arm's total and raised ``ZeroDivisionError``.
    """
    exposures = _witness_exposures(panel, "F", empty_reference=empty_reference)
    base = panel["base"]
    assert (sum(bt._cells(e, base)[1].strata for e in exposures) > 0) == empty_reference
    assert _cells_match(exposures, base)
    rows = _rows(bt, exposures, base)
    cluster = np.arange(panel["n"]) // 3
    kwargs: dict[str, Any] = {"base": base, "cluster": cluster, "draws": None, "omitted": {}}
    with pytest.raises(ZeroDivisionError):
        frozen_tb.time_bands(exposures, rows, seed_of=lambda: 1, **kwargs)
    bands = tb.time_bands(exposures, rows, seed_of=lambda: 1, **kwargs)
    assert bands.se
    new, _, _ = tb._sources(exposures, rows, base, cluster, {})
    old, _, _ = frozen_tb._sources(exposures, rows, base, cluster, {})
    empty = 0
    for l_new, l_old in zip(_layers(new), _layers(old), strict=True):
        codes = np.asarray(l_new.cluster, dtype=float)
        form = bb.null_form(l_new.layout(), l_new.treatment, codes)
        empty += _check_form(form, l_old.lay, l_old.treatment, codes)
    assert empty > 0


# ----------------------------------------------------------------------------- whole calls


def _both_bands(exposures: Sequence[Any], base: np.ndarray, **kwargs: Any) -> tuple[Any, Any]:
    rows = _rows(bt, exposures, base)
    new = tb.time_bands(exposures, rows, base=base, seed_of=lambda: 3, **kwargs)
    old = frozen_tb.time_bands(exposures, rows, base=base, seed_of=lambda: 3, **kwargs)
    return new, old


def _fewest_draws(exposures: Sequence[Any], base: np.ndarray, omitted: dict[int, str]) -> int:
    """The fewest redraws the call accepts, ``40 m``: the redraw path, at test cost."""
    rows = _rows(frozen_bt, exposures, base)
    family = tb.time_bands(
        exposures, rows, base=base, cluster=None, draws=0, seed_of=lambda: 1, omitted=omitted
    ).family
    assert family > 0
    return 40 * family


def test_the_redrawn_bands_are_the_frozen_bands(
    witness: dict[str, Any], small_chunks: None
) -> None:
    exposures, base = witness["exposures"], witness["base"]
    omitted = {0: "left out"}
    draws = _fewest_draws(exposures, base, omitted)
    new, old = _both_bands(exposures, base, cluster=None, draws=draws, omitted=omitted)
    assert new.reference == "randomization" and new.low
    assert _bands_bits(new) == _bands_bits(old)


def _normal_witness(panel: dict[str, Any], witness: dict[str, Any]) -> list[Any]:
    """The witnesses without a layer that lacks a group, where the frozen copy raised.

    :func:`test_an_arm_with_no_row_has_no_null_form` holds that case.
    """
    return _witness_exposures(panel, witness["order"], group_nan=False, odd=False)


@pytest.mark.parametrize("form", ["descriptive", "gated"])
def test_the_clustered_bands_are_the_frozen_bands(
    panel: dict[str, Any],
    witness: dict[str, Any],
    small_chunks: None,
    block_width: int,
    form: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tb, "_NORMAL_FORM", form)
    monkeypatch.setattr(frozen_tb, "_NORMAL_FORM", form)
    cluster = np.arange(witness["n"]) // 3
    new, old = _both_bands(
        _normal_witness(panel, witness), witness["base"], cluster=cluster, draws=None, omitted={}
    )
    assert new.se
    assert _bands_bits(new) == _bands_bits(old)


def test_the_large_normal_bands_are_the_frozen_bands(
    panel: dict[str, Any],
    witness: dict[str, Any],
    small_chunks: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for module in (tb, frozen_tb):
        monkeypatch.setattr(module, "_WORK_CAP", 10)
        monkeypatch.setattr(module, "_NORMAL_FORM", "gated")
    new, old = _both_bands(
        _normal_witness(panel, witness), witness["base"], cluster=None, draws=None, omitted={}
    )
    assert new.reference == "normal_large" and new.low
    assert _bands_bits(new) == _bands_bits(old)


@pytest.fixture(scope="module")
def fitted() -> Any:
    from sklearn.linear_model import LinearRegression, LogisticRegression

    from cleverly import CausalStudy, LongitudinalTreatment, RegimeMean
    from cleverly.datasets import make_longitudinal

    frame, _ = make_longitudinal(n=600, seed=1)
    study = CausalStudy(
        frame,
        design=LongitudinalTreatment(
            outcome="Y",
            treatment=["A1", "A2"],
            baseline=["W1", "W2"],
            time_varying=[[], ["L2"]],
            censoring=["C1", "C2"],
        ),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return study.identify(RegimeMean({"always": 1, "never": 0})).estimate(
            outcome_learner=LinearRegression(),
            treatment_learner=LogisticRegression(max_iter=1000),
            censoring_learner=LogisticRegression(max_iter=1000),
            n_folds=2,
            random_state=0,
        )


def test_a_fitted_table_is_the_frozen_table(fitted: Any, small_chunks: None) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        new = bt._longitudinal(fitted, 0.1)
        old = frozen_bt._longitudinal(fitted, 0.1)
    assert new.reference == "randomization"
    assert _rows_bits(new.rows) == _rows_bits(old.rows)
    for name in ("band_note", "draws", "seed", "family_size", "min_expected_count", "dropped"):
        assert _same(getattr(new, name), getattr(old, name)), name


# ----------------------------------------------------------------------------- mutations


def _c_order_block_moments(values: np.ndarray, weights: np.ndarray) -> Any:
    """:func:`_block_moments` summed over a C-ordered block: row by row, not pairwise."""
    values = np.ascontiguousarray(values)
    total = float(weights.sum())
    mean = np.sum(weights[:, None] * values, axis=0) / total
    spread = total - float(np.sum(weights**2)) / total
    variance = np.sum(weights[:, None] * (values - mean) ** 2, axis=0) / spread
    return mean, variance


def _restarted_sum(running: np.ndarray | None, chunk: np.ndarray) -> np.ndarray:
    """:func:`_continue_sum` that sums each chunk on its own and adds the totals."""
    total = np.add.reduce(chunk, axis=0)
    return total if running is None else running + total


def _reassociated(_original: Callable[..., np.ndarray]) -> Callable[..., np.ndarray]:
    """:func:`_influence_rows` with the group term's factor associated the other way."""

    def mutant(
        lay: Any,
        moments: Any,
        contrast: Any,
        arm: int,
        terms: Any,
        rows: slice,
        x: np.ndarray,
        value: np.ndarray,
        scratch: np.ndarray,
    ) -> np.ndarray:
        n = lay.n
        omega = bb._arm_weight(lay, arm, contrast.focal, rows)
        value[...] = 0.0
        if terms.group:
            np.subtract(x, terms.group_mean, out=scratch)
            scratch *= (n * (omega / moments.group_total))[:, None]  # was (n * omega) / total
            value += scratch
        if terms.rest:
            np.subtract(x, terms.rest_mean, out=scratch)
            scratch *= (n * omega / moments.rest_total)[:, None]
            value -= scratch
        value /= terms.spread
        if terms.spread_arm:
            w = lay.base[rows]
            factor = 1.0 - 2.0 * w / terms.total + terms.square / terms.total**2
            np.subtract(x, terms.arm_mean, out=scratch)
            np.square(scratch, out=scratch)
            scratch -= terms.arm_variance * factor[:, None]
            np.multiply((n * w / terms.effective)[:, None], scratch, out=scratch)
            scratch /= terms.divisor
            np.multiply(terms.smd, scratch, out=scratch)
            scratch /= terms.spread
            value -= scratch
        return value

    return mutant


def _cells_match(exposures: Sequence[Any], base: np.ndarray) -> bool:
    return all(
        _rows_bits(bt._cells(e, base)[0]) == _rows_bits(frozen_bt._cells(e, base)[0])
        for e in exposures
    )


def _null_forms_match(exposures: Sequence[Any], base: np.ndarray) -> bool:
    rows = _rows(frozen_bt, exposures, base)
    new, _, _ = tb._sources(exposures, rows, base, None, {})
    old, _, _ = frozen_tb._sources(exposures, rows, base, None, {})
    for l_new, l_old in zip(_layers(new), _layers(old), strict=True):
        form = bb.null_form(l_new.layout(), l_new.treatment)
        try:
            _check_form(form, l_old.lay, l_old.treatment)
        except AssertionError:
            return False
    return True


def test_a_row_ordered_block_sum_is_seen(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _cells_match(panel["exposures"], panel["base"])
    monkeypatch.setattr(bt, "_block_moments", _c_order_block_moments)
    assert not _cells_match(panel["exposures"], panel["base"])


@pytest.mark.parametrize(
    "mutation",
    [
        ("_continue_sum", lambda original: _restarted_sum),
        ("_influence_rows", _reassociated),
    ],
    ids=["restarted-sum", "reassociated-influence"],
)
def test_a_changed_null_form_order_is_seen(
    panel: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    mutation: tuple[str, Callable[[Any], Any]],
) -> None:
    monkeypatch.setattr(bb, "_NULL_CHUNK", 200)
    for module in (bb, frozen_bb):
        monkeypatch.setattr(module, "_BLOCK", 3 * N)
    assert _null_forms_match(panel["exposures"], panel["base"])
    name, make = mutation
    monkeypatch.setattr(bb, name, make(getattr(bb, name)))
    assert not _null_forms_match(panel["exposures"], panel["base"])


# ----------------------------------------------------------------------------- guards


def test_a_continued_sum_is_the_whole_sum() -> None:
    rng = np.random.default_rng(0)
    values = rng.lognormal(sigma=3.0, size=(1001, 5))
    running = None
    for start in range(0, 1001, 64):
        running = bb._continue_sum(running, values[start : start + 64])
    assert _same(running, np.sum(values, axis=0))
    with pytest.raises(ValueError, match="at least two columns"):
        bb._continue_sum(None, values[:, :1])


def test_finite_data_reads_no_per_covariate_moments(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Covariates finite on every row are reduced a block at a time, never one by one."""
    calls: list[int] = []
    original = bt._moments

    def counted(values: np.ndarray, weights: np.ndarray) -> tuple[float, float]:
        calls.append(values.size)
        return original(values, weights)

    monkeypatch.setattr(bt, "_moments", counted)
    rows = _rows(bt, panel["exposures"], panel["base"])
    assert rows and not calls


def test_layers_hold_no_matrix_and_gather_it_once(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A layer keeps its rows and columns; the redraws gather each layout once."""
    names = {field.name for field in fields(tb._Layer)}
    assert not names & {"lay", "matrix", "layout_matrix"}
    gathered: list[int] = []
    original = tb._Layer.layout

    def counted(self: Any, matrix: Any = None) -> Any:
        assert matrix is not None  # the exposure's matrix, built once per exposure
        gathered.append(id(self))
        return original(self, matrix)

    monkeypatch.setattr(tb._Layer, "layout", counted)
    built: list[int] = []
    original_matrix = bt.exposure_matrix

    def counted_matrix(exposure: Any) -> np.ndarray:
        built.append(id(exposure))
        return original_matrix(exposure)

    monkeypatch.setattr(bt, "exposure_matrix", counted_matrix)
    exposures, base = panel["exposures"], panel["base"]
    rows = _rows(frozen_bt, exposures, base)
    draws = _fewest_draws(exposures, base, {})
    gathered.clear()
    built.clear()
    bands = tb.time_bands(
        exposures, rows, base=base, cluster=None, draws=draws, seed_of=lambda: 1, omitted={}
    )
    assert bands.low
    assert len(gathered) == len(set(gathered)) > 0
    # The records read the columns in place; the layouts copy each exposure's matrix once.
    assert 0 < len(built) == len(set(built))


@pytest.mark.parametrize("order", ["F", "C", "T", "own"])
def test_runs_of_a_matrix_are_copied_as_one_view(
    panel: dict[str, Any], order: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Columns that are views of one matrix form a single run; separate arrays one run each."""
    exposure = max(panel["exposures"], key=lambda e: len(e.covariates))
    changed = _witnessed(exposure, np.random.default_rng(0), order)
    owners = {id(bt._column_of(np.asarray(c))[0]) for _, _, c in changed.covariates}
    if order == "own":
        assert owners == {id(None)}
    else:
        assert len(owners) == 1 and id(None) not in owners
    # A view at a row offset is not a column of the matrix; a view through a column slice is
    # the column it reads.
    matrix = np.arange(60.0).reshape(10, 6).copy()
    assert bt._column_of(matrix[1:, 0])[0] is None
    owner, view, index = bt._column_of(matrix[:, ::2][:, 1])
    assert owner is matrix and index == 2 and np.shares_memory(view, matrix)
    # A view of the owner's diagonal has the owner's length but not its strides: no column.
    diagonal = np.ravel(matrix[:6, :6].copy())[::7]
    assert diagonal.base is not None and diagonal.base.shape == (6, 6)
    assert bt._column_of(diagonal)[0] is None
    # A square owner read one column down and the next row across is two runs, not one.
    square = np.arange(36.0).reshape(6, 6).copy()
    mixed = replace(
        panel["exposures"][0],
        rows=np.ones(6, dtype=bool),
        covariates=[("a", 0, square[:, 0]), ("b", 0, square[1, :])],
    )
    expected = np.column_stack([square[:, 0], square[1, :]])
    assert _same(bt.exposure_matrix(mixed), expected)
    assert _same(
        np.ascontiguousarray(bt.ExposureColumns(mixed).fortran(np.arange(6), [0, 1])), expected
    )
    owner, view, index = bt._column_of(matrix.T.copy()[4])
    assert owner is not None and index == 4 and _same(view[:, index], matrix[:, 4])


@pytest.mark.parametrize("order", ["F", "C", "T", "own"])
def test_a_gather_holds_the_columns(panel: dict[str, Any], order: str) -> None:
    """Gathers of any rows and positions are the column stack's, F-ordered, read in place."""
    rng = np.random.default_rng(4)
    for exposure in _witness_exposures(panel, order):
        columns = bt.ExposureColumns(exposure)
        stacked = np.column_stack([np.asarray(c, dtype=float) for _, _, c in exposure.covariates])
        assert _same(columns.complete, np.isfinite(stacked).all(axis=0))
        assert _same(bt.exposure_matrix(exposure), stacked)
        rows = np.sort(rng.choice(panel["n"], size=700, replace=False))
        for positions in (
            list(range(columns.count)),
            sorted(rng.choice(columns.count, size=max(1, columns.count // 2), replace=False)),
        ):
            gathered = columns.fortran(rows, positions)
            assert gathered.flags.f_contiguous
            assert _same(np.ascontiguousarray(gathered), stacked[rows][:, positions])


def test_an_f_ordered_partial_layout_is_seen(
    panel: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A partial-pattern layout gathered without the C copy fails the layers' order guard.

    The centring and every GEMV read the layout's memory order, so the oracle asserts that
    every layout is C-ordered; this control is the production gather without the copy.
    """
    exposures = _witness_exposures(panel, "T")
    base = panel["base"]
    rows = _rows(frozen_bt, exposures, base)

    def without_the_copy(self: Any, matrix: np.ndarray) -> Any:
        gathered = np.take(matrix, self.chosen, axis=0)
        if len(self.positions) != matrix.shape[1]:
            gathered = gathered[:, self.positions]  # the C copy left out
        return bb.layout(self.score, self.clipped, self.base, gathered, self.contrasts, owned=True)

    monkeypatch.setattr(tb._Layer, "layout", without_the_copy)
    sources, _, _ = tb._sources(exposures, rows, base, None, {})
    orders = []
    for source in sources:
        assert source.origin is not None
        matrix = bt.exposure_matrix(source.origin)
        for layer in _layers([source]):
            if 2 <= layer.columns < len(layer.covariates):
                orders.append(layer.layout(matrix).matrix.flags.c_contiguous)
    assert orders and not all(orders)


def test_zero_data_weights_read_as_before(panel: dict[str, Any]) -> None:
    """A column finite only on zero-weight rows of one group and on no reference row.

    The pair has no finite reference row, so the column's moments are never needed; the
    per-column pass never divided by the zero weight total, and the blocks must not either.
    """
    base = panel["base"].copy()
    exposure = max(panel["exposures"], key=lambda e: len(e.covariates))
    read = np.flatnonzero(exposure.rows & (exposure.group >= 0))
    stratum = np.unique(exposure.strata[read])[0]
    inside = read[exposure.strata[read] == stratum]
    group = inside[exposure.group[inside] != exposure.reference]
    column = np.full(base.size, np.nan)
    column[group[:3]] = 1.0 + np.arange(3)
    base[group[:3]] = 0.0
    changed = replace(
        exposure, covariates=[*exposure.covariates, ("Z", exposure.covariates[0][1], column)]
    )
    new_rows, _ = bt._cells(changed, base)
    assert new_rows and _rows_bits(new_rows) == _rows_bits(frozen_bt._cells(changed, base)[0])
    # A group whose data weights are all zero: both copies raise on the first pair they read.
    zero = base.copy()
    zero[group] = 0.0
    for module in (frozen_bt, bt):
        with warnings.catch_warnings(), pytest.raises(ZeroDivisionError):
            warnings.simplefilter("ignore", RuntimeWarning)
            module._cells(exposure, zero)


@pytest.mark.parametrize("clustered", [False, True])
@pytest.mark.parametrize("width", [1, 3, 40])
def test_point_style_null_forms_are_the_frozen_ones(
    monkeypatch: pytest.MonkeyPatch, clustered: bool, width: int
) -> None:
    """The point report's contrasts through the shared null form: a multi-arm rest, a spread of
    three arms, a treated and a control focal arm, zero scores, and either memory order."""
    monkeypatch.setattr(bb, "_NULL_CHUNK", 200)
    rng = np.random.default_rng(3)
    for n, k, zero_score, order in [(257, 3, False, "C"), (700, 3, True, "F"), (700, 2, True, "C")]:
        for module in (bb, frozen_bb):
            monkeypatch.setattr(module, "_BLOCK", width * n)
        raw = rng.dirichlet(np.ones(k), size=n)
        if zero_score:
            raw[: n // 5, k - 1] = 0.0
            raw[: n // 5] /= raw[: n // 5].sum(axis=1, keepdims=True)
        clipped = np.clip(raw, 0.02, 1.0)
        base = rng.uniform(0.3, 2.0, n)
        x = rng.lognormal(sigma=1.5, size=(n, 40))
        if order == "F":
            x = np.asfortranarray(x)
        treatment = (rng.random(n)[:, None] > np.cumsum(raw, axis=1)).sum(axis=1)
        every = tuple(range(k))
        contrasts = (
            bb.Contrast(1, (0,), None, (1, 0)),
            bb.Contrast(0, every[1:], None, every),
            bb.Contrast(1, (0,), 1, (1,)),
            bb.Contrast(1, (0,), 0, (0,)),
        )
        cluster = (np.arange(n) // 4).astype(float) if clustered else None
        new = bb.null_form(
            bb.layout(raw, clipped, base, x, contrasts), treatment.astype(np.int64), cluster
        )
        frozen_contrasts = tuple(frozen_bb.Contrast(*astuple(c)) for c in contrasts)
        old = frozen_bb.null_form(
            frozen_bb.layout(raw, clipped, base, x, frozen_contrasts),
            treatment.astype(np.int64),
            cluster,
        )
        assert _same(astuple(new), astuple(old))


def test_stratum_codes_are_the_unique_rows_codes() -> None:
    """The mixed-radix key gives the codes of ``np.unique(axis=0)``, wide values included."""
    rng = np.random.default_rng(0)
    for scale, columns in [(1, 1), (1, 5), (1000, 3), (10**6, 4), (2**40, 3)]:
        matrix = rng.integers(-3, 4, size=(500, columns)) * scale
        rows = rng.random(500) < 0.8
        expected = np.full(500, -1, dtype=np.int64)
        expected[rows] = np.unique(matrix[rows], axis=0, return_inverse=True)[1].reshape(-1)
        assert _same(bt._stratum_codes(matrix, rows), expected)
    # One column's span alone past int64: the key would wrap, so np.unique decides.
    big = np.iinfo(np.int64)
    for matrix in (
        np.array([[-(2**62)], [2**62], [0]]),
        np.array([[big.min, 0], [big.max, 1], [0, 0], [0, 1]]),
    ):
        rows = np.ones(matrix.shape[0], dtype=bool)
        expected = np.unique(matrix, axis=0, return_inverse=True)[1].reshape(-1)
        assert _same(bt._stratum_codes(matrix, rows), expected)


def test_constant_columns_are_the_zero_range_columns(panel: dict[str, Any]) -> None:
    """The sampled check never decides "constant" alone: one differing row anywhere counts."""
    n = panel["n"]
    values = np.ones((n, 5))
    values[:, 1] = np.arange(n)
    values[n - 2, 2] = 2.0  # differs on one row the sample skips
    values[:, 3] = -0.0
    values[::2, 3] = 0.0  # zero and minus zero: one value
    exposure = replace(
        panel["exposures"][0],
        covariates=[("c", 0, values[:, j]) for j in range(5)],
    )
    columns = bt.ExposureColumns(exposure)
    rows = np.arange(n)
    for elements in (7, 2**18):
        flags = tb._constant_columns(columns, rows, [0, 1, 2, 3, 4], elements)
        assert flags.tolist() == (np.ptp(values, axis=0) == 0.0).tolist()
        assert flags.tolist() == [True, False, False, True, True]
    # Rows read through a spread-out subset: constant there, varying on the rows outside it.
    subset = np.arange(1, n, 3)
    values[:, 0] = np.arange(n)
    values[subset, 0] = 4.0
    exposure = replace(exposure, covariates=[("c", 0, values[:, j]) for j in range(5)])
    columns = bt.ExposureColumns(exposure)
    for elements in (7, 2**18):
        flags = tb._constant_columns(columns, subset, [0, 1, 4], elements)
        assert flags.tolist() == (np.ptp(values[subset][:, [0, 1, 4]], axis=0) == 0.0).tolist()
        assert flags.tolist() == [True, False, True]
