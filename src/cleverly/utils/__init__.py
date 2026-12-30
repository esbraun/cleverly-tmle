"""Internal helpers shared across estimators."""

from __future__ import annotations

from .bounds import (
    OutcomeFloor,
    OutcomeScaler,
    bound,
    expit,
    logit,
    resolve_g_bounds,
    resolve_hazard_floors,
    resolve_outcome_floor,
)
from .frames import (
    as_frame,
    column_array,
    emit_frame,
    frame_from_dict,
    matrix_from_columns,
    resolve_backend,
)
from .parallel import map_parallel, resolve_n_jobs

__all__ = [
    "OutcomeFloor",
    "OutcomeScaler",
    "as_frame",
    "bound",
    "column_array",
    "emit_frame",
    "expit",
    "frame_from_dict",
    "logit",
    "map_parallel",
    "matrix_from_columns",
    "resolve_backend",
    "resolve_g_bounds",
    "resolve_hazard_floors",
    "resolve_n_jobs",
    "resolve_outcome_floor",
]
