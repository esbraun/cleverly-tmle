"""The covariates are built and digested without whole copies (X136 Part B1).

``fingerprint_array`` digests an array's C-order bytes without copying the array, and
``CausalData.from_frame`` writes its covariates once, in the Fortran layout they have always
had, so ``check_covariates`` keeps them instead of copying them. Both changes are exact: every
digest, every covariate byte and the layout equal main's. The golden digests below were
computed on main ``00cf6a15`` with the old whole-copy implementation.
"""

from __future__ import annotations

import hashlib
import tracemalloc
import warnings
from typing import Any

import numpy as np
import pandas as pd
import pytest

from cleverly import provenance
from cleverly.data import CausalData, causal_data
from cleverly.data.validate import check_covariates
from cleverly.provenance import data_fingerprint, fingerprint_array


def _reference(*arrays: Any) -> str:
    """The digest as main computed it: a whole C-contiguous copy, then its bytes."""
    hasher = hashlib.blake2b(digest_size=8)
    for array in arrays:
        if array is None:
            hasher.update(b"<none>")
            continue
        values = np.ascontiguousarray(array)
        hasher.update(str(values.shape).encode())
        hasher.update(str(values.dtype).encode())
        hasher.update(values.tobytes())
    return hasher.hexdigest()


def _cases() -> dict[str, Any]:
    rng = np.random.default_rng(136)
    a = rng.normal(size=(1000, 7))
    return {
        "c": a,
        "fortran": np.asfortranarray(a),
        "strided": a[::3, 1::2],
        "one_d_strided": a[::2, 3],
        "zero_d": np.float64(1.5),
        "empty_rows": np.empty((0, 4), order="F"),
        "empty_columns": np.empty((5, 0), order="F"),
        "bool": np.asfortranarray(a > 0),
        "int": np.asfortranarray((a * 10).astype(np.int64)),
        "big_endian": np.asfortranarray(a.astype(">f8")),
        "datetime": np.asfortranarray(
            np.arange("2020-01-01", "2020-03-01", dtype="M8[D]").reshape(-1, 2)
        ),
        "timedelta": np.arange(12, dtype="m8[s]").reshape(3, 4).T,
        "strings": np.array(["a", "bb", "ccc"]),
        "three_d": np.asfortranarray(rng.normal(size=(20, 3, 4))),
    }


@pytest.mark.parametrize("block_bytes", [provenance._DIGEST_BLOCK_BYTES, 40, 1])
@pytest.mark.parametrize("name", sorted(_cases()))
def test_the_digest_is_mains_for_every_layout_and_kind(
    name: str, block_bytes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A small block makes a block boundary fall inside the array, and a one-byte block
    # makes every block one row.
    monkeypatch.setattr(provenance, "_DIGEST_BLOCK_BYTES", block_bytes)
    value = _cases()[name]
    assert fingerprint_array(value) == _reference(value)


def test_several_arrays_and_none_digest_as_one_stream() -> None:
    cases = _cases()
    arrays = (cases["fortran"], None, cases["strided"], cases["datetime"])
    assert fingerprint_array(*arrays) == _reference(*arrays)


def test_golden_digests_from_main() -> None:
    # Hard-coded, so a byte-order or layout slip fails here even if the reference above
    # slipped with it.
    rng = np.random.default_rng(136)
    a = rng.normal(size=(1000, 7))
    golden = {
        "7920cf8306ffb86a": np.asfortranarray(a),
        "6933b5857eababa5": a[::3, 1::2],
        "a91058613d7d2a71": np.asfortranarray(a.astype(">f8")),
        "11896c02a69570bd": np.arange("2020-01-01", "2020-03-01", dtype="M8[D]")[::3],
        "8768e0602e20b46c": np.arange("2020-01-01", "2020-03-01", dtype="M8[D]").reshape(-1, 2),
        "d52c1fab1974ec44": np.asfortranarray(rng.normal(size=(3000, 500))),
        "640eca8d42392feb": np.float64(1.5),
    }
    for digest, value in golden.items():
        assert fingerprint_array(value) == digest


def test_the_fortran_order_bytes_digest_differently() -> None:
    # The mutation the stream must not make: a Fortran array's own memory order is not its
    # C-order bytes, so digesting it in place would change every covariate fingerprint.
    value = _cases()["fortran"]
    hasher = hashlib.blake2b(digest_size=8)
    hasher.update(str(value.shape).encode())
    hasher.update(str(value.dtype).encode())
    hasher.update(value.tobytes(order="F"))
    assert hasher.hexdigest() != fingerprint_array(value)


def test_the_digest_copies_at_most_one_block() -> None:
    value = np.asfortranarray(np.random.default_rng(0).normal(size=(20_000, 300)))
    tracemalloc.start()
    try:
        fingerprint_array(value)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Main copied the array twice (96 MB here).
    assert peak < provenance._DIGEST_BLOCK_BYTES + 1_000_000


def _frame(*, degenerate: bool) -> pd.DataFrame:
    rng = np.random.default_rng(1)
    n = 500
    frame = pd.DataFrame(
        {
            "Y": rng.integers(0, 2, n),
            "A": rng.integers(0, 2, n),
            "x1": rng.normal(size=n),
            "x3": rng.normal(size=n),
            "b": rng.integers(0, 2, n).astype(bool),
            "c": rng.choice(["u", "v", "w"], n),
        }
    )
    if degenerate:
        frame["x2"] = -0.0
        frame["k"] = "z"
        frame["dup"] = frame["x1"]
        frame["x4"] = np.where(np.arange(n) % 2 == 0, -0.0, 2 * frame["x3"])
    return frame


def _covariate_columns(degenerate: bool) -> list[str]:
    base = ["x1", "x3", "b", "c"]
    return [*base, "x2", "k", "dup", "x4"] if degenerate else base


def _build(degenerate: bool) -> CausalData:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return CausalData.from_frame(
            _frame(degenerate=degenerate),
            outcome="Y",
            treatment="A",
            covariates=_covariate_columns(degenerate),
        )


@pytest.mark.parametrize("degenerate", [False, True])
def test_the_covariates_are_mains(degenerate: bool) -> None:
    data = _build(degenerate)
    frame = _frame(degenerate=degenerate)
    columns = ["x1", "x3", "x4"] if degenerate else ["x1", "x3"]
    expected = np.column_stack(
        [
            *(frame[name] for name in columns),
            frame["b"].astype(float),
            (frame["c"] == "v").astype(float),
            (frame["c"] == "w").astype(float),
        ]
    )
    assert list(data.covariate_names) == [*columns, "b", "c__v", "c__w"]
    assert data.covariates.flags.f_contiguous
    # Bytes, so the kept column's signed zeros count.
    assert data.covariates.tobytes() == expected.tobytes()
    assert tuple(data.dropped_covariates) == (("x2", "k", "dup") if degenerate else ())
    assert dict(data.duplicate_covariates) == ({"dup": "x1"} if degenerate else {})
    assert [encoding.column for encoding in data.encodings] == ["b", "c"]
    # Main's digests of these data.
    assert data_fingerprint(data) == ("8e0d737bd75cbd3f" if degenerate else "c83110edc79a3aa1")


@pytest.mark.parametrize("degenerate", [False, True])
def test_every_cell_of_the_design_is_written(
    degenerate: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The buffer starts uninitialised, and usually zero, which hides an unwritten zero cell
    # (a constant column, an indicator's zeros). A NaN-filled buffer shows one.
    expected = _build(degenerate).covariates.tobytes()

    def poisoned(rows: int, columns: int, order: Any) -> np.ndarray:
        return np.full((rows, columns), np.nan, order=order)

    monkeypatch.setattr(causal_data, "_allocate_design", poisoned)
    assert _build(degenerate).covariates.tobytes() == expected


def test_the_other_callers_keep_c_order() -> None:
    import narwhals.stable.v1 as nw

    frame = nw.from_native(_frame(degenerate=True), eager_only=True)
    names = ["x1", "b", "c", "k"]
    matrix, out_names, _ = causal_data._encode_covariates(frame, names)
    fortran, _, _ = causal_data._encode_covariates(frame, names, order="F")
    assert matrix.flags.c_contiguous and not matrix.flags.f_contiguous
    assert fortran.flags.f_contiguous
    np.testing.assert_array_equal(matrix, fortran)
    assert out_names == ["x1", "b", "c__v", "c__w", "k"]


def test_only_from_frame_asks_for_fortran_order() -> None:
    # Mediation's mediators and a two-phase design reach learners whole, and C against F
    # order changes BLAS rounding, so they keep main's C order: only ``from_frame``, whose
    # covariates have always been Fortran-ordered, passes ``order``.
    import ast
    from pathlib import Path

    import cleverly

    root = Path(cleverly.__file__).parent
    calls = []
    for path in sorted(root.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for call in ast.walk(node):
                    if (
                        isinstance(call, ast.Call)
                        and getattr(call.func, "id", getattr(call.func, "attr", None))
                        == "_encode_covariates"
                    ):
                        orders = [k for k in call.keywords if k.arg == "order"]
                        calls.append((path.name, node.name, bool(orders)))
    assert sorted({call for call in calls if call[2]}) == [("causal_data.py", "from_frame", True)]
    assert len({call for call in calls if not call[2]}) >= 2


def test_a_non_finite_covariate_is_refused_with_mains_message() -> None:
    matrix = np.random.default_rng(2).normal(size=(50, 4))
    matrix[3, 2] = np.nan
    matrix[7, 0] = -np.inf
    # A column whose only bad value is +inf: only the column maximum sees it.
    matrix[11, 3] = np.inf
    from cleverly.exceptions import DataError

    with pytest.raises(DataError, match=r"covariates \['w0', 'w2', 'w3'\] contain missing"):
        check_covariates(matrix, ["w0", "w1", "w2", "w3"])


def test_an_owned_fortran_matrix_is_kept_and_a_callers_is_copied() -> None:
    matrix = np.asfortranarray(np.random.default_rng(3).normal(size=(50, 4)))
    names = ["w0", "w1", "w2", "w3"]
    assert check_covariates(matrix, names, owned=True)[0] is matrix
    assert not np.shares_memory(check_covariates(matrix, names)[0], matrix)
    with_constant = matrix.copy(order="F")
    with_constant[:, 1] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        kept, retained, _, _ = check_covariates(with_constant, names, owned=True)
    assert retained == ["w0", "w2", "w3"]
    assert not np.shares_memory(kept, with_constant)


def test_construction_holds_one_design() -> None:
    rng = np.random.default_rng(4)
    n, p = 20_000, 300
    frame = pd.DataFrame(rng.normal(size=(n, p)), columns=[f"w{j}" for j in range(p)])
    frame["Y"] = rng.integers(0, 2, n)
    frame["A"] = rng.integers(0, 2, n)
    design = n * p * 8
    tracemalloc.start()
    try:
        CausalData.from_frame(
            frame, outcome="Y", treatment="A", covariates=[f"w{j}" for j in range(p)]
        )
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Main held about two (the stacked blocks and the retained copy).
    assert peak < 1.3 * design
