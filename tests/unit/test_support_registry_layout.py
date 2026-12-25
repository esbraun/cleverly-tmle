"""Where the support rows live: one module per estimator family, joined by ``_support_rows``.

A row edited in the wrong module still counts, and a builder or a table that nothing reads is
silent, so a label could move without a failing test. These checks hold the layout: every builder
of a family is listed once, each table entry names a row that its own family builds, and the join
refuses a repeated key, an unknown table and an entry of no row.
"""

from __future__ import annotations

import inspect
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest

from cleverly import _support_rows as registry
from cleverly._support_families import _drtmle, _ltmle, _sdr, _tmle

FAMILIES = registry._FAMILIES
ROWS = (*registry.POINT_ROWS, *registry.LONGITUDINAL_ROWS)


def built(module: ModuleType) -> list[str]:
    """The ids of the rows that the builders defined in one family module return."""
    builders = [
        value
        for name, value in vars(module).items()
        if inspect.isfunction(value)
        and value.__module__ == module.__name__
        and name.endswith("_rows")
        and not inspect.signature(value).parameters
    ]
    return [row.id for builder in builders for row in builder()]


def strangers(module: ModuleType, table: Mapping[Any, Any]) -> set[str]:
    """The row ids of a table that the module does not build."""
    return {key if isinstance(key, str) else key[0] for key in table} - set(built(module))


def family(**tables: Any) -> ModuleType:
    """A stand-in for a family module that defines ``tables``."""
    return cast(ModuleType, SimpleNamespace(__name__="family", **tables))


def test_the_registry_holds_every_row_a_family_builds_once() -> None:
    """A builder that the ordered list leaves out would drop its rows without an error."""
    found = Counter(row for module in FAMILIES for row in built(module))
    assert found == Counter(row.id for row in ROWS)
    assert set(found.values()) == {1}


@pytest.mark.parametrize("module", FAMILIES, ids=lambda module: module.__name__.rpartition(".")[2])
def test_each_table_entry_names_a_row_of_its_own_family(module: ModuleType) -> None:
    assert built(module)
    for name in registry.FAMILY_TABLES:
        assert strangers(module, getattr(module, name, {})) == set(), name


def test_control_an_entry_in_another_family_is_reported() -> None:
    assert strangers(_sdr, _ltmle.CLUSTER_LIMITS) == set(_ltmle.CLUSTER_LIMITS)


def test_every_family_module_is_joined() -> None:
    """A new module must join the list, unless it is shared code."""
    folder = Path(_tmle.__file__).parent
    names = {path.stem for path in folder.glob("*.py")}
    shared = {"__init__", "_build", "_exempt", "_limits", "_theory"}
    assert names - shared == {module.__name__.rpartition(".")[2] for module in FAMILIES}


def test_the_join_refuses_a_key_two_families_define(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_drtmle.CLUSTER_COUNTS, "T12", 40)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=r"define CLUSTER_COUNTS for \['T12'\]"):
        registry._joined("CLUSTER_COUNTS")


def test_the_join_refuses_an_unknown_table() -> None:
    with pytest.raises(RuntimeError, match="CLUSTER_COUNT is not a table"):
        registry._joined("CLUSTER_COUNT")


def test_a_misspelt_table_is_refused() -> None:
    with pytest.raises(RuntimeError, match="defines MEASURED_LIMTS, which no table joins"):
        registry._check_families([family(MEASURED_LIMTS={"T12": ()})], ROWS)


def test_an_entry_of_no_row_is_refused() -> None:
    with pytest.raises(RuntimeError, match=r"SHORTFALLS names no row: \['T99'\]"):
        registry._check_families([family(SHORTFALLS={("T99", "wald"): "red"})], ROWS)


def test_control_the_shipped_families_pass() -> None:
    registry._check_families(FAMILIES, ROWS)
