r"""The ``few_cluster_reference`` family of ``few-cluster-point-estimands`` (X54 (l), S-l1).

A shard of the study takes whole draw keys (plan 5.7, rev 6.1), so it holds every draw of each
of its cells and runs the registered summary here on complete rows:
:func:`summarize_shard` stamps the lost fits, summarizes with the shared verdicts and the
registered two-clause rule ``few_cluster_rule(shown_only=True, truth_varies=True)``, writes the
failure accounting and applies it, as the regeneration driver does
(``tests/canonical/regenerate.py``). Every bootstrap draws from ``stream_seed(STUDY, family,
cell)``, a function of the cell alone, so a cell's row is the same whichever shard computes it.

The spread reads errors against each draw's truth (``truth_varies``): the learned-rule value is
a per-draw target, and at a fixed truth the two readings are equal (plan 5.7).
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Final

import pandas as pd

from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_point_estimands as study
from tests.studies.evidence import property_failures, property_verdicts
from tests.studies.evidence.failures import FAILURE_COLUMNS
from tests.studies.evidence.property_verdicts import (
    FEW_CLUSTER_COLUMNS,
    apply_shared_verdicts,
    few_cluster_reference_verdicts,
    finish,
)

STUDY = study.STUDY
FAMILY: Final[str] = study.FAMILY
#: The property cells' failure bound (plan 5.0).
FAILURE_BOUND: Final[float] = 0.01
#: The registered rule, shown-only, with the spread of errors (plan 5.7).
PROPERTY_RULES = (property_verdicts.few_cluster_rule(shown_only=True, truth_varies=True),)


@functools.cache
def _groups() -> tuple[tuple[str, ...], ...]:
    return tuple(
        tuple(name for name, _ in study.arm_cells(row))
        for row in study.declared_cells().itertuples()
    )


class _Groups(dict):  # type: ignore[type-arg]
    """``PROPERTY_GROUPS``, built on first use: about 22,000 estimate cells."""

    def __missing__(self, key: str) -> tuple[tuple[str, ...], ...]:
        if key != FAMILY:
            raise KeyError(key)
        self[key] = _groups()
        return self[key]


#: The arms of one estimate cell, which pair each control with its positive.
PROPERTY_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = _Groups()


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared summary, the registered few-cluster rule and the floor readings."""
    summary, rates = apply_shared_verdicts(
        rows,
        STUDY,
        extra_columns=(*FEW_CLUSTER_COLUMNS, *floor.READING_COLUMNS),
        rate_labels=(),
    )
    few_cluster_reference_verdicts(
        summary, rows, STUDY, PROPERTY_GROUPS[FAMILY], shown_only=True, truth_varies=True
    )
    floor.floor_readings(summary, rows, STUDY, truth_varies=True)
    return finish(summary, rates)


def cells_of_fit(fit: str, option: str, name: str, clusters: int, estimand: str = "") -> list[str]:
    """Every arm cell of one fit, or of one of its estimates, from the declared cells
    (review 6 m3)."""
    table = study.declared_cells()
    chosen = table.loc[
        (table["fit"] == fit)
        & (table["option"] == option)
        & (table["law"] == name)
        & (table["clusters"] == clusters)
    ]
    if estimand:
        chosen = chosen.loc[chosen["estimand"] == estimand]
    return [cell for row in chosen.itertuples() for cell, _ in study.arm_cells(row)]


def records_of(lost: pd.DataFrame, stream: str = "property") -> pd.DataFrame | None:
    """The property failure records of a shard's lost fits, one per fit and draw, each costing
    every arm cell of the fit one replicate; ``None`` when nothing was lost."""
    if lost.empty:
        return None
    out = []
    for index, row in enumerate(
        lost.sort_values(["fit", "option", "law", "clusters", "replicate", "estimand"]).itertuples()
    ):
        estimand = getattr(row, "estimand", "")
        estimand = "" if not isinstance(estimand, str) else estimand
        cells = cells_of_fit(
            str(row.fit), str(row.option), str(row.law), int(row.clusters), estimand
        )
        error = str(row.error)
        out.append(
            {
                "implementation": "cleverly",
                "group_id": index,
                "scenarios": ";".join(f"{FAMILY}/{cell}" for cell in cells),
                "replicates": int(row.replicate),
                "attempt": 1,
                "class": error.split(":", 1)[0],
                "stage": "property",
                "call": f"{row.fit}/{row.option}",
                "message": error,
                "seed": study.draw_seed(
                    str(row.law), str(row.option), int(row.clusters), int(row.replicate), stream
                ),
            }
        )
    return pd.DataFrame(out, columns=list(FAILURE_COLUMNS))


def summarize_shard(
    rows: pd.DataFrame, lost: pd.DataFrame, stream: str = "property"
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    """The summary, failure accounting and records of one shard's complete rows.

    The rows are sorted by ``(property, cell, replicate)`` first, so a key run whole and in
    parts gives the same summary (re-review m3).
    """
    import sys

    rows = rows.sort_values(["property", "cell", "replicate"], ignore_index=True)
    records = records_of(lost, stream)
    stamped = property_failures.stamp(rows, records)
    exhausted = property_failures.exhausted(stamped, records)
    if exhausted:
        # ``set_aside`` sets aside a whole family, which here is every cell of the shard; a
        # key whose cell keeps fewer than two draws is a harness defect to fix, not a reading
        # (design review m3).
        raise ValueError(
            f"cells with fewer than two surviving draws: {sorted(cell for _, cell in exhausted)}"
        )
    kept, kept_records, aside, aside_accounting = property_failures.set_aside(
        stamped, records, {family for family, _ in exhausted}, bound=float(FAILURE_BOUND)
    )
    property_failures.reconcile(kept, kept_records)
    summary = summarize_properties(kept)
    accounting = property_failures.property_accounting(
        kept, kept_records, summary, record=STUDY, module=sys.modules[__name__]
    )
    if not aside.empty:
        summary = pd.concat([summary, aside], ignore_index=True)
        accounting = pd.concat([accounting, aside_accounting], ignore_index=True)
    summary = property_failures.correct_properties(
        summary, accounting, module=sys.modules[__name__]
    )
    return summary, accounting, records


__all__: Sequence[str] = (
    "FAILURE_BOUND",
    "FAMILY",
    "PROPERTY_GROUPS",
    "PROPERTY_RULES",
    "STUDY",
    "cells_of_fit",
    "records_of",
    "summarize_properties",
    "summarize_shard",
)


# ------------------------------------------------------------------------------------ floors

#: The control arm of an estimate cell (the positive is ``floor.REFERENCE_ARM``).
CONTROL_ARM: Final[str] = "iid_t_control"


def floor_cells(
    summary: pd.DataFrame,
) -> dict[tuple[str, str], dict[tuple[str, str, str, int], tuple[dict, dict]]]:
    """Per key ``(family, kind)``, its estimate cells as :func:`~tests.studies.few_cluster_floor.kind_floor`
    reads them: ``(configuration, law, estimand, count)`` to the positive and control summary
    rows, the configuration being ``fit-option`` (one estimand can come from several options)."""
    rows = summary.loc[summary["property"] == FAMILY].set_index("cell")
    out: dict[tuple[str, str], dict[tuple[str, str, str, int], tuple[dict, dict]]] = {}
    for cell in study.declared_cells().itertuples():
        fit, option, name, clusters = (
            str(cell.fit),
            str(cell.option),
            str(cell.law),
            int(cell.clusters),
        )
        estimand = str(cell.estimand)
        positive = study.cell_name(fit, option, estimand, name, clusters, floor.REFERENCE_ARM)
        control = study.cell_name(fit, option, estimand, name, clusters, CONTROL_ARM)
        pair = (
            {"cell": positive, **rows.loc[positive].to_dict()},
            {"cell": control, **rows.loc[control].to_dict()},
        )
        key = (study.family_of(fit), str(cell.kind))
        out.setdefault(key, {})[(f"{fit}-{option}", name, estimand, clusters)] = pair
    return out


def routes(
    summary: pd.DataFrame, lost: frozenset[str] = frozenset()
) -> dict[tuple[str, str], floor.Route]:
    """Every key's floor, route and red owners (plan 5.0, 5.4; test 15).

    A transfer key (a family's ``ate``, its ``arm_mean``) reads
    :func:`~tests.studies.few_cluster_floor.transfer_floor` against its shipped floor; every
    other key reads :func:`~tests.studies.few_cluster_floor.kind_floor` from the family's
    contrast floor. Clause 1 gates on the declared licensing (``clause_one_licensing`` of the
    committed ``pilot-clause-one.csv`` and the joining step cells, design review M4): a key
    with no licensed estimate gates it nowhere."""
    from tests.studies import few_cluster_point_estimands_pilot as pilot

    licensing = pilot.clause_one_licensing(
        pd.read_csv(STUDY.artifacts / pilot.CLAUSE_ONE, keep_default_na=False, na_values=[""])
    )
    out: dict[tuple[str, str], floor.Route] = {}
    for (family, kind), cells in sorted(floor_cells(summary).items()):
        settings = {
            "family": family,
            "kind": kind,
            "contrast_floor": pilot.contrast_floor(family, kind),
            "ladder": study.LADDERS[family],
            "owner": study.RED_OWNER,
            "prefix": FAMILY,
            "clause_one_laws": {kind: licensing.get((family, kind), ())},
            "lost": frozenset(name.rsplit("/", 1)[-1] for name in lost),
        }
        shipped = pilot.shipped_floor(family, kind)
        if shipped is not None:
            out[(family, kind)] = floor.transfer_floor(cells, shipped=shipped, **settings)
        else:
            out[(family, kind)] = floor.kind_floor(
                cells, anchor=pilot.contrast_floor(family, kind), **settings
            )
    return out


def floor_table(routes_: dict[tuple[str, str], floor.Route]) -> pd.DataFrame:
    """``point-floors.csv``: each key's package family, floor, route and shipped floor."""
    from tests.studies import few_cluster_point_estimands_pilot as pilot

    return pd.DataFrame(
        [
            {
                "family": family,
                "package_family": study.PACKAGE_FAMILIES[family],
                "kind": kind,
                "floor": route.floor,
                "route": route.route,
                "shipped": pilot.shipped_floor(family, kind),
                "reds": len(route.owners),
                "unowned": sum(owner is None for owner in route.owners.values()),
            }
            for (family, kind), route in sorted(routes_.items())
        ]
    )
