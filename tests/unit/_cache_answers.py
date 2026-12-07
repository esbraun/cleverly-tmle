"""Check that an assessment answer came from the cache, and compare copies of it.

A cached answer is handed out as a copy on every call (X178-F7), so a second call returns an
object equal to the first, not the same object. Equality alone cannot tell a cache hit from a
seeded recompute, so :func:`from_cache` also watches the lookup. Reports hold arrays, whose
``==`` is elementwise, so :func:`same_answer` compares pickled bytes.
"""

from __future__ import annotations

import pickle
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from unittest import mock

import cleverly._assessment_cache as assessment_cache

__all__ = ["cache_lookups", "from_cache", "same_answer"]


def same_answer(first: Any, second: Any) -> bool:
    """Whether two answers hold the same content.

    Parameters
    ----------
    first : Any
        One answer.
    second : Any
        The other answer.

    Returns
    -------
    bool
        Whether their pickled bytes are equal.
    """
    return pickle.dumps(first) == pickle.dumps(second)


@contextmanager
def cache_lookups(result: Any) -> Iterator[list[tuple[str, bool]]]:
    """Record each cache lookup made while the block runs.

    Parameters
    ----------
    result : Any
        The result whose cache the hits are read against.

    Yields
    ------
    list of tuple of (str, bool)
        One ``(operation, hit)`` pair per lookup, where ``hit`` says whether ``result``'s
        cache already held the key.
    """
    seen: list[tuple[str, bool]] = []
    real = assessment_cache._cache_key

    def key(operation: str, *args: Any, **kwargs: Any) -> str:
        made = real(operation, *args, **kwargs)
        seen.append((operation, made in result.assessment_cache))
        return made

    with mock.patch.object(assessment_cache, "_cache_key", key):
        yield seen


def from_cache(result: Any, call: Callable[[], Any]) -> Any:
    """Run ``call`` and check that it was answered from ``result``'s cache.

    Parameters
    ----------
    result : Any
        The result whose cache should answer.
    call : Callable[[], Any]
        The request.

    Returns
    -------
    Any
        The answer ``call`` returned.
    """
    before = len(result.assessment_cache)
    with cache_lookups(result) as seen:
        value = call()
    assert seen and seen[0][1], f"not a cache hit: {seen}"
    assert len(result.assessment_cache) == before
    return value
