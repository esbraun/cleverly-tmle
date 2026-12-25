"""Where the support rows live: one module per estimator family, joined by ``_support_rows``.

A row edited in the wrong module still counts, and a builder or a table that nothing reads is
silent, so a label could move without a failing test. These checks hold the layout: every builder
of a family is listed once, each table entry names a row that its own family builds, and the join
refuses a repeated key, an unknown table and an entry that no row reads.
"""

from __future__ import annotations

import inspect
import re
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
        for value in vars(module).values()
        if inspect.isfunction(value)
        and value.__module__ == module.__name__
        and "SupportRow" in str(inspect.signature(value).return_annotation)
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


def test_every_family_module_and_table_is_joined() -> None:
    """A new module must join the list, unless it is shared code, and each table must be read."""
    folder = Path(_tmle.__file__).parent
    names = {path.stem for path in folder.glob("*.py")}
    shared = {"__init__", "_build", "_exempt", "_limits", "_theory"}
    assert names - shared == {module.__name__.rpartition(".")[2] for module in FAMILIES}
    source = Path(registry.__file__).read_text(encoding="utf-8")
    assert set(re.findall(r'_joined\("(\w+)"\)', source)) == registry.FAMILY_TABLES


def misplaced(rows: Mapping[str, list[str]]) -> set[str]:
    """The id stems, such as ``G24``, whose rows are built in two modules, and foreign letters."""
    letters = {"_tmle": "T", "_drtmle": "D", "_ctmle": "C", "_adaptive_iptw": "AI", "_riesz": "RZ"}
    letters |= {"_projection": "T", "_sampling": "T"}
    homes: dict[str, set[str]] = {}
    found = set()
    for module, ids in rows.items():
        for row in ids:
            stem = row.split(".")[0]
            homes.setdefault(stem, set()).add(module)
            if not re.match(rf"{letters.get(module, 'G')}[-.\d]", row):
                found.add(row)
    return found | {stem for stem, modules in homes.items() if len(modules) > 1}


def test_each_row_is_built_in_one_family_of_its_letter() -> None:
    rows = {module.__name__.rpartition(".")[2]: built(module) for module in FAMILIES}
    assert misplaced(rows) == set()
    rows["_ltmle"] = [*rows["_ltmle"], "D99", "G24.new"]
    assert misplaced(rows) == {"D99", "G24"}


def test_each_shortfall_names_a_kind_its_row_licenses() -> None:
    kinds = {row.id: row.kinds for row in ROWS}
    assert [key for key in registry.SHORTFALLS if key[1] not in kinds[key[0]]] == []


def test_the_join_refuses_a_key_two_families_define(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(_drtmle.CLUSTER_COUNTS, "T12", 40)  # type: ignore[arg-type]
    with pytest.raises(RuntimeError, match=r"define CLUSTER_COUNTS for \['T12'\]"):
        registry._joined("CLUSTER_COUNTS")


def test_the_join_refuses_an_unknown_table() -> None:
    with pytest.raises(RuntimeError, match="CLUSTER_COUNT is not a table"):
        registry._joined("CLUSTER_COUNT")


@pytest.mark.parametrize("name", ["MEASURED_LIMTS", "Shortfalls", "_SHORTFALLS"])
def test_a_table_that_no_join_reads_is_refused(name: str) -> None:
    with pytest.raises(RuntimeError, match=f"defines {name}, which no table joins"):
        registry._check_families([family(**{name: {"T12": ()}})])


def test_a_family_table_in_a_shared_module_is_refused() -> None:
    with pytest.raises(RuntimeError, match=r"defines \['TARGETS'\], which no table joins"):
        registry._check_families([], [family(TARGETS={"G01": ()})])


@pytest.mark.parametrize(
    ("name", "key"),
    [
        ("SHORTFALLS", ("T99", "wald")),
        ("TARGETS", "T12"),
        ("STUDIED_PLANS", "T12"),
        ("STUDIED_DESIGNS", "G11"),
    ],
)
def test_an_entry_that_no_row_reads_is_refused(name: str, key: Any) -> None:
    with pytest.raises(RuntimeError, match=f"{name} is not read for"):
        registry._check_families([family(**{name: {key: "entry"}})])


def test_control_the_shipped_families_pass() -> None:
    registry._check_families(FAMILIES)
