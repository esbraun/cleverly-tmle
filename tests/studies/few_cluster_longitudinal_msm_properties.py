r"""The ``few_cluster_reference`` family of ``few-cluster-longitudinal-msm`` (X54 (l), S-l3).

S-l2's summary (:mod:`~tests.studies.few_cluster_longitudinal_designs_properties`) on S-l3's
cells, record and seed streams.

A shard takes whole draw keys (plan 5.7), so it holds every draw of each of its cells and runs
the registered summary here on complete rows, as S-l1's
:mod:`~tests.studies.few_cluster_point_estimands_properties` does: :func:`summarize_shard` stamps
the lost fits, summarizes with the shared verdicts and the registered rule
``few_cluster_rule(shown_only=True)``, writes the failure accounting and applies it. Every
truth is fixed per cell, so the spread reads the estimates (``truth_varies`` is off).

This is the pilot's summary. The property run reads the sequential looks of plan 5.8, with
clauses 1 and 2 on the moments' delta-method bound (step 6, the sequential driver).
"""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, Final

import pandas as pd

from tests.studies import few_cluster_floor as floor
from tests.studies import few_cluster_longitudinal_designs as designs
from tests.studies import few_cluster_longitudinal_msm as study
from tests.studies.evidence import property_failures, property_verdicts
from tests.studies.evidence.failures import FAILURE_COLUMNS
from tests.studies.evidence.property_verdicts import (
    FEW_CLUSTER_COLUMNS,
    apply_shared_verdicts,
    few_cluster_reference_verdicts,
    finish,
)

STUDY = study.STUDY
FAMILY: Final[str] = designs.FAMILY
#: The property cells' failure bound (plan 5.0).
FAILURE_BOUND: Final[float] = 0.01
#: The registered rule, shown-only (plan 5.0).
PROPERTY_RULES = (property_verdicts.few_cluster_rule(shown_only=True),)


def _arm_names(fit: str, name: str, estimand: str, sizes: str, clusters: int) -> tuple[str, ...]:
    return tuple(
        designs.cell_name(fit, name, estimand, sizes, clusters, arm) for arm, _ in designs.ARMS
    )


@functools.cache
def _groups() -> tuple[tuple[str, ...], ...]:
    return tuple(
        _arm_names(fit, name, estimand.name, sizes, clusters)
        for fit, name, sizes, clusters, estimand in designs.declared_cells(study.S_L3)
    )


class _Groups(dict):  # type: ignore[type-arg]
    """``PROPERTY_GROUPS``, built on first use."""

    def __missing__(self, key: str) -> tuple[tuple[str, ...], ...]:
        if key != FAMILY:
            raise KeyError(key)
        self[key] = _groups()
        return self[key]


#: The arms of one estimate cell, which pair each control with its positive.
PROPERTY_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = _Groups()


def _groups_of(rows: pd.DataFrame) -> tuple[tuple[str, ...], ...]:
    """The groups of the cells in ``rows`` (a shard's keys), in declared order."""
    present = set(rows["cell"].unique())
    return tuple(group for group in PROPERTY_GROUPS[FAMILY] if group[0] in present)


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The shared summary, the registered few-cluster rule and the floor readings."""
    summary, rates = apply_shared_verdicts(
        rows,
        STUDY,
        extra_columns=(*FEW_CLUSTER_COLUMNS, *floor.READING_COLUMNS),
        rate_labels=(),
    )
    few_cluster_reference_verdicts(summary, rows, STUDY, _groups_of(rows), shown_only=True)
    floor.floor_readings(summary, rows, STUDY)
    return finish(summary, rates)


def cells_of_fit(fit: str, name: str, sizes: str, clusters: int, estimand: str = "") -> list[str]:
    """Every arm cell of one fit, or of one of its estimates."""
    chosen = [e.name for e in study.estimands(name) if not estimand or e.name == estimand]
    return [cell for e in chosen for cell in _arm_names(fit, name, e, sizes, clusters)]


def records_of(lost: pd.DataFrame, stream: str = "property") -> pd.DataFrame | None:
    """The property failure records of a shard's lost fits, one per fit (or estimate) and draw,
    each costing its arm cells one replicate; ``None`` when nothing was lost."""
    if lost.empty:
        return None
    out: list[dict[str, Any]] = []
    ordered = lost.sort_values(["fit", "design", "sizes", "clusters", "replicate", "estimand"])
    for index, row in enumerate(ordered.itertuples()):
        estimand = row.estimand if isinstance(row.estimand, str) else ""
        cells = cells_of_fit(
            str(row.fit), str(row.design), str(row.sizes), int(row.clusters), estimand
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
                "call": str(row.fit),
                "message": error,
                "seed": designs.draw_seed(
                    str(row.design),
                    str(row.sizes),
                    int(row.clusters),
                    int(row.replicate),
                    stream,
                    study.SEED,
                ),
            }
        )
    return pd.DataFrame(out, columns=list(FAILURE_COLUMNS))


def _without(
    rows: pd.DataFrame, records: pd.DataFrame | None, cells: set[str]
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """``rows`` and ``records`` without ``cells`` (a record naming only those cells goes)."""
    kept = rows.loc[~rows["cell"].isin(cells)].reset_index(drop=True)
    if records is None:
        return kept, None
    names = {f"{FAMILY}/{cell}" for cell in cells}
    scenarios = records["scenarios"].map(
        lambda joined: ";".join(c for c in str(joined).split(";") if c not in names)
    )
    trimmed = records.assign(scenarios=scenarios)
    trimmed = trimmed.loc[trimmed["scenarios"] != ""].reset_index(drop=True)
    return kept, (trimmed if not trimmed.empty else None)


def summarize_shard(
    rows: pd.DataFrame, lost: pd.DataFrame, stream: str = "property", *, summarize: bool = True
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None, pd.DataFrame]:
    """The summary, failure accounting and records of one key's complete rows (sorted first,
    so a key run whole and in parts gives the same summary), and the unreadable cells.

    A cell that keeps fewer than two draws (a regimen no unit follows at a few clusters, plan
    5.2 "What the pilot must show") cannot be summarized; it is unreadable, red in every role,
    and listed in the fourth frame with its requested and lost draws instead of stopping the
    shard. Every other cell of the key is summarized as usual.

    ``summarize=False`` checks the rows against the lost records and stops there, with empty
    first and second frames."""
    import sys

    records = records_of(lost, stream)
    if rows.empty:  # every fit of the key was lost: every cell is unreadable
        named = [] if records is None else records["scenarios"].str.split(";").explode()
        cells = sorted({str(c).split("/", 1)[1] for c in named})
        requested = int(lost["replicate"].nunique()) if len(lost) else 0
        unreadable = pd.DataFrame(
            [{"property": FAMILY, "cell": c, "requested": requested, "kept": 0} for c in cells],
            columns=["property", "cell", "requested", "kept"],
        )
        return pd.DataFrame(), pd.DataFrame(), records, unreadable
    rows = rows.sort_values(["property", "cell", "replicate"], ignore_index=True)
    stamped = property_failures.stamp(rows, records)
    exhausted = property_failures.exhausted(stamped, records)
    unreadable = pd.DataFrame(columns=["property", "cell", "requested", "kept"])
    if exhausted:
        cells = {cell for _, cell in exhausted}
        counts = rows.loc[rows["cell"].isin(cells)].groupby("cell")["replicate"].nunique()
        requested = int(rows["requested_replicates"].max()) if len(rows) else 0
        unreadable = pd.DataFrame(
            [
                {
                    "property": FAMILY,
                    "cell": cell,
                    "requested": requested,
                    "kept": int(counts.get(cell, 0)),
                }
                for cell in sorted(cells)
            ]
        )
        rows, records = _without(rows, records, cells)
        stamped = property_failures.stamp(rows, records)
    kept, kept_records, aside, aside_accounting = property_failures.set_aside(
        stamped, records, set(), bound=float(FAILURE_BOUND)
    )
    property_failures.reconcile(kept, kept_records)
    if not summarize:
        return pd.DataFrame(), pd.DataFrame(), records, unreadable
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
    return summary, accounting, records, unreadable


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
