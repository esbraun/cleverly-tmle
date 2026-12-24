"""Translate a rejected targeting transaction at the public fit boundary."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..exceptions import CleverlyError
from ..fluctuation._treatment_fit import TreatmentFailure

if TYPE_CHECKING:
    from collections.abc import Iterator


@dataclass(frozen=True)
class TargetingFailureRecord:
    """One attempted draw, with the rejected proposal and last safe diagnostics."""

    component: str
    equation: str
    stage: str
    reason: str
    draw: int | None
    seed: int | None
    detail: dict[str, object]
    method: str = "DR-TMLE"

    @property
    def code(self) -> str:
        return "drtmle_targeting_unsafe" if self.method == "DR-TMLE" else "targeting_unsafe"

    @property
    def message(self) -> str:
        component = {
            "composite": "composite mechanism",
            "joint_product": "joint product",
        }.get(self.component, self.component.replace("_", " "))
        if self.method == "AdaptiveIPTW":
            return (
                "AdaptiveIPTW withheld affected results because a mechanism update failed "
                "a targeting safety check."
            )
        if self.method != "DR-TMLE":
            stage = self.stage.replace("_", " ")
            return (
                f"{self.method} withheld affected results because the {component} update "
                f"failed a targeting safety check during {stage}."
            )
        return (
            f"DR-TMLE inference is withheld because the {component} update failed "
            "a targeting safety check."
        )


class TargetingSafetyError(CleverlyError):
    """A production or training failure. No estimate exists for this attempt."""

    record: TargetingFailureRecord

    @classmethod
    def from_record(cls, record: TargetingFailureRecord) -> TargetingSafetyError:
        """Attach the complete record to the worker-safe refusal."""
        error = cls(record.message)
        error.record = record
        return error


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


def targeting_record(
    failure: TreatmentFailure,
    draw: int | None = None,
    seed: int | None = None,
    *,
    method: str = "DR-TMLE",
) -> TargetingFailureRecord:
    """Use the same diagnosis for a rejected key and an aborted fit."""
    detail = {key: _diagnostic(value) for key, value in failure.detail.items()}
    method = str(detail.get("method", method))
    if method == "DR-TMLE":
        # Entry failures precede construction of the equation (9) transaction.
        equation = str(detail.get("equation", "(9)"))
        default = "treatment" if equation == "(9)" else "outcome"
    else:
        default = "mechanism" if method == "AdaptiveIPTW" else "outcome"
        equation = str(detail.get("equation", detail.get("component", default)))
    return TargetingFailureRecord(
        component=str(detail.get("component", default)),
        equation=equation,
        stage=str(detail["stage"]),
        reason=str(detail["reason"]),
        draw=draw,
        seed=seed,
        detail=detail,
        method=method,
    )


@contextmanager
def targeting_attempt(
    draw: int | None = None, seed: int | None = None, *, method: str = "DR-TMLE"
) -> Iterator[None]:
    """Attach the repeat identity before a failed draw could enter aggregation."""
    try:
        yield
    except TreatmentFailure as failure:
        record = targeting_record(failure, draw, seed, method=method)
        raise TargetingSafetyError.from_record(record) from failure
    except TargetingSafetyError as error:
        # A nested fit can reject all its keys before it knows the draw identity.
        record = error.record
        if record.draw in (None, draw) and record.seed in (None, seed):
            error.record = replace(
                record,
                draw=draw if record.draw is None else record.draw,
                seed=seed if record.seed is None else record.seed,
            )
        raise
