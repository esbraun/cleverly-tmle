"""Translate a rejected DR-TMLE transaction at the public fit boundary."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar

import numpy as np

from ..exceptions import CleverlyError
from ..fluctuation._treatment_fit import TreatmentFailure

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class TargetingFailureRecord:
    """One attempted draw, with the rejected proposal and last safe diagnostics."""

    code: ClassVar[str] = "drtmle_targeting_unsafe"
    component: str
    equation: str
    stage: str
    reason: str
    draw: int | None
    seed: int | None
    detail: dict[str, object]

    @property
    def message(self) -> str:
        return (
            f"DR-TMLE inference is withheld because the {self.component} update failed "
            "a targeting safety check."
        )


class TargetingSafetyError(CleverlyError):
    """A production or training failure. No estimate exists for this attempt."""

    record: TargetingFailureRecord


def _diagnostic(value: object) -> object:
    # Audit records already use scalar summaries. Never pass a working array
    # through to a worker or a persisted failed attempt.
    if isinstance(value, np.ndarray):
        return {"shape": value.shape}
    if isinstance(value, dict):
        return {key: _diagnostic(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return tuple(_diagnostic(item) for item in value)
    return value


@contextmanager
def targeting_attempt(draw: int | None = None, seed: int | None = None) -> Iterator[None]:
    """Attach the repeat identity before a failed draw could enter aggregation."""
    try:
        yield
    except TreatmentFailure as failure:
        detail = {key: _diagnostic(value) for key, value in failure.detail.items()}
        # Entry failures precede construction of the equation (9) transaction.
        equation = str(detail.get("equation", "(9)"))
        component = str(detail.get("component", "treatment" if equation == "(9)" else "outcome"))
        record = TargetingFailureRecord(
            component=component,
            equation=equation,
            stage=str(detail["stage"]),
            reason=str(detail["reason"]),
            draw=draw,
            seed=seed,
            detail=detail,
        )
        error = TargetingSafetyError(record.message)
        error.record = record
        raise error from failure
