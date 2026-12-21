"""``classify_key`` stores its classifications of the registered rows (a result-neutral cache).

A repeated fit of one configuration reads the stored classification. It must equal a fresh one,
carry the caller's own key and learners, and never be read when the rows it came from were
replaced.
"""

from __future__ import annotations

from dataclasses import replace

import pytest

from cleverly import _support, _support_rows


def _fresh(key: _support.SupportKey, learners: dict) -> _support.Classification:
    return _support._classify(key, learners, (), None)


@pytest.fixture(autouse=True)
def _empty_cache() -> None:
    _support._CLASSIFIED.clear()


def _keys() -> tuple[_support.SupportKey, _support.SupportKey]:
    row = _support.registered_rows()[0]
    unmatched = replace(row.key, dependence="no such dependence")
    return row.key, unmatched


def test_a_stored_classification_equals_a_fresh_one() -> None:
    for key in _keys():
        first = _support.classify_key(key, {})
        second = _support.classify_key(key, {})
        assert first == second == _fresh(key, {})
    assert len(_support._CLASSIFIED) == 2


def test_a_hit_carries_the_callers_key_and_learners(monkeypatch: pytest.MonkeyPatch) -> None:
    _, key = _keys()
    _support.classify_key(key, {})
    calls: list[object] = []
    monkeypatch.setattr(_support, "_classify", lambda *args: calls.append(args))
    twin = replace(key)
    learners: dict = {}
    hit = _support.classify_key(twin, learners)
    assert not calls, "a repeated key was classified again"
    assert hit.key is twin
    assert hit.learners is learners


def test_an_equal_but_differently_typed_option_misses() -> None:
    # ``True == 1`` and they hash alike; each is stored under its own entry.
    _, key = _keys()
    as_bool = replace(key, options=(*key.options, ("zz_witness", True)))
    as_int = replace(key, options=(*key.options, ("zz_witness", 1)))
    _support.classify_key(as_bool, {})
    _support.classify_key(as_int, {})
    assert len(_support._CLASSIFIED) == 2


def test_replaced_rows_are_never_read_from_the_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    key, _ = _keys()
    assert _support.classify_key(key, {}).row is not None
    monkeypatch.setattr(_support, "registered_rows", lambda: ())
    assert _support.classify_key(key, {}).row is None


def test_a_replaced_row_table_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    key, _ = _keys()
    assert _support.classify_key(key, {}).row is not None
    kept = tuple(row for row in _support_rows.POINT_ROWS if row.key != key)
    monkeypatch.setattr(_support_rows, "POINT_ROWS", kept)
    monkeypatch.setattr(
        _support_rows,
        "LONGITUDINAL_ROWS",
        tuple(row for row in _support_rows.LONGITUDINAL_ROWS if row.key != key),
    )
    assert _support.classify_key(key, {}).row is None


def test_explicit_rows_bypass_the_cache() -> None:
    key, _ = _keys()
    assert _support.classify_key(key, {}, rows=()).row is None
    assert not _support._CLASSIFIED


def test_a_replaced_matching_function_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    key, _ = _keys()
    assert _support.classify_key(key, {}).row is not None
    monkeypatch.setattr(_support.SupportRow, "matches", lambda self, key, learners: False)
    assert _support.classify_key(key, {}).row is None


def test_a_replaced_option_comparison_misses(monkeypatch: pytest.MonkeyPatch) -> None:
    key, _ = _keys()
    first = _support.classify_key(key, {})
    monkeypatch.setattr(_support, "option_covered", lambda *args, **kwargs: False)
    assert _support.classify_key(key, {}) == _support._classify(key, {}, (), None)
    assert len(_support._CLASSIFIED) == 1 and first.row is not None
