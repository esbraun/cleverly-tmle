"""Property rows of ``blip-projection-ladder``: L-2000's five diagnostic calibration rows.

The loop, the row writer and the verdicts are ``blip-projection``'s
(:class:`~tests.studies.blip_projection_properties.Plan`) on this record's streams.  A
diagnostic ``interval_calibration`` row publishes its SE-ratio and coverage intervals and states
no verdict, which is what the ladder reports.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import pandas as pd

from tests.parallel import STUDY_JOBS
from tests.studies import blip_projection_ladder as ladder
from tests.studies.blip_projection_properties import Plan
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.properties import PropertyCell

STUDY = ladder.STUDY
FAILURE_BOUND = ladder.FAILURE_BOUND
PROPERTY_CELLS = ladder.PROPERTY_CELLS
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS
PLAN = Plan(STUDY, ladder.READERS)

_Key = tuple[str, int, int, str]


def fit_drawn(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    return PLAN.fit_drawn(key, frame)


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every property replication; ``budget`` caps each cell for a pre-run check."""
    return PLAN.fit(PLAN.payloads(budget), n_jobs)


def shard_payloads(shard: tuple[int, int], budget: int | None = None) -> list[_Key]:
    return PLAN.shard_payloads(shard, budget)


def generate_shard_rows(
    shard: tuple[int, int], *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> pd.DataFrame:
    return PLAN.fit(PLAN.shard_payloads(shard, budget), n_jobs)


def shard_checkpoints(
    shard: tuple[int, int] | None, budget: int | None = None
) -> list[tuple[str, str, int]]:
    return PLAN.shard_checkpoints(shard, budget)


def smoke_keys(draws: int, start: int = 0) -> list[_Key]:
    return PLAN.payloads(draws, start)


def fit_keys(keys: Sequence[_Key]) -> list[list[dict[str, Any]]]:
    return [PLAN.fit_drawn(key, PLAN.draw(key)) for key in keys]


def declared_cells() -> tuple[PropertyCell, ...]:
    return PLAN.declared_cells()


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    return PLAN.summarize(rows, STUDY)


__all__ = [
    "FAILURE_BOUND",
    "PROPERTY_CELLS",
    "PROPERTY_WITNESS",
    "declared_cells",
    "generate_property_rows",
    "generate_shard_rows",
    "shard_checkpoints",
    "shard_payloads",
    "summarize_properties",
]
