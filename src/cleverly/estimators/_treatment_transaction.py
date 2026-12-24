"""Commit boundaries for complete-data DR-TMLE targeting.

The loop owns its working companions. A checkpoint stores the tuple bindings
of both mutable carriers and the immutable production records. Every solve and
refit returns new arrays. A rejected transaction unwinds the loop, exposing
only the preceding checkpoint and the rejected proposal as diagnostics.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from ..fluctuation._treatment_fit import TreatmentFailure
from ._treatment_policy import population_mask, training_mask

if TYPE_CHECKING:
    from .._typing import BoolArray, FloatArray
    from ..data import CausalData
    from ..fluctuation.iterative import Fluctuation, InitialFit
    from ..fluctuation.mechanism import MechanismFluctuation
    from ..learners.crossfit import Folds
    from ._treatment_dispatch import TreatmentDispatch
    from ._treatment_policy import EntryAudit, TreatmentPolicy
    from .reduced import ReducedSet
    from .targeting import _Companion


def _finite(fit: InitialFit, rows: BoolArray) -> bool:
    return all(np.isfinite(x[rows]).all() for x in (fit.observed, *fit.arms.values()))


@dataclass
class Transaction:
    """Local to a single draw. A missing policy preserves the legacy route."""

    policy: TreatmentPolicy | None
    data: CausalData
    folds: Folds
    dispatch: TreatmentDispatch | None = None
    entry: tuple[EntryAudit, ...] = ()
    evaluation_failure: dict[str, object] | None = None
    step: str = "entry"
    equation: str = "(9)"
    last_safe: dict[str, object] = field(default_factory=dict)
    _committed: int = 0
    _vintage: dict[str, str] = field(default_factory=dict)

    def begin(self, step: str, equation: str) -> None:
        self.step, self.equation = step, equation

    def refitted(self, families: tuple[str, ...]) -> None:
        self._vintage.update(dict.fromkeys(families, self.step))

    @property
    def audit(self) -> tuple[dict[str, object], ...]:
        return () if self.dispatch is None else tuple(self.dispatch.audit)

    def discard(self, detail: dict[str, object] | None) -> None:
        if detail is not None and self.evaluation_failure is None:
            self.evaluation_failure = {
                "step": self.step,
                "equation": self.equation,
                "component": "treatment" if self.equation == "(9)" else "outcome",
                "population": "evaluation",
                **detail,
            }

    def rollback(self, failure: TreatmentFailure) -> None:
        detail = failure.detail
        detail.setdefault("component", "treatment" if self.equation == "(9)" else "outcome")
        detail.setdefault("equation", self.equation)
        detail.setdefault("step", self.step)
        detail.update(
            policy=self.policy,
            entry_audit=self.entry,
            last_safe=self.last_safe,
            committed=self.audit[: self._committed],
            rejected=self.audit[self._committed :],
            evaluation_failure=self.evaluation_failure,
        )

    def commit(
        self,
        outcome: InitialFit,
        treatment: FloatArray,
        reduced: ReducedSet,
        slabs: _Companion | None,
        companion: _Companion | None,
        **state: object,
    ) -> None:
        if self.policy is None:
            return
        self.last_safe = dict(
            step=self.step,
            outcome=outcome,
            treatment=treatment,
            reduced=reduced,
            vintage=self._vintage.copy(),
            slabs=None if slabs is None else replace(slabs),
            companion=None if companion is None else replace(companion),
            **state,
        )
        if self.dispatch is not None:
            self._committed = len(self.dispatch.audit)

    def decision(self, fit: Fluctuation | MechanismFluctuation) -> None:
        if self.policy is None:
            return
        if not fit.converged or fit.failure is not None:
            raise TreatmentFailure(
                fit.failure or "inner solve did not converge",
                "solve",
                converged=fit.converged,
                score=fit.score,
                scale=fit.score_scale,
                proposal=fit.epsilon,
            )
        if not np.isfinite(fit.epsilon).all():
            raise TreatmentFailure("nonfinite targeting coefficient", "solve")
        self.scores(fit)

    def scores(self, fit: Fluctuation | MechanismFluctuation) -> None:
        if self.policy is None:
            return
        if not np.isfinite(fit.score).all() or (
            fit.score_scale is not None and not np.isfinite(fit.score_scale).all()
        ):
            raise TreatmentFailure("nonfinite targeting score or scale", "score", score=fit.score)

    def outcome(
        self, fit: Fluctuation, slabs: _Companion | None, companion: _Companion | None
    ) -> Fluctuation:
        if self.policy is None:
            return fit
        self.decision(fit)
        if (
            fit.loglik is None
            or not np.isfinite(fit.loglik)
            or not _finite(fit.targeted, population_mask(self.data))
        ):
            raise TreatmentFailure("nonfinite outcome objective or prediction", "outcome")
        n = 0 if slabs is None else slabs.n_folds
        for k in range(n):
            if k >= len(fit.carried) or not _finite(
                fit.carried[k], training_mask(self.data, self.folds, k)
            ):
                raise TreatmentFailure(
                    "missing or nonfinite training outcome", "carry", population="training", fold=k
                )
        if companion is not None and self.evaluation_failure is None:
            rows = population_mask(companion.data)
            for k in range(companion.n_folds):
                if n + k >= len(fit.carried) or not _finite(fit.carried[n + k], rows):
                    self.discard(
                        {
                            "reason": "missing or nonfinite evaluation outcome",
                            "stage": "carry",
                            "fold": k,
                        }
                    )
                    break
        if self.evaluation_failure is not None:
            return replace(fit, carried=fit.carried[:n])
        return fit

    def mechanism(self, fit: MechanismFluctuation) -> None:
        if self.dispatch is None:
            return
        self.discard(self.dispatch.evaluation_failure)
        self.decision(fit)
        if fit.loglik is None or not math.isfinite(fit.loglik):
            raise TreatmentFailure("missing or nonfinite treatment objective", "objective")


def endpoint_likelihood(
    response: FloatArray, g: FloatArray, weights: FloatArray, arms: tuple[float, ...]
) -> float:
    """Reconstruct the likelihood once per indicator from stored probabilities."""
    rows = weights > 0
    a, w = response[rows], weights[rows]
    margins = (
        ((a, g[rows]),)
        if g.ndim == 1
        else tuple((a == arm, g[rows, j]) for j, arm in enumerate(arms))
    )
    return math.fsum(math.fsum(w * np.where(y == 1, np.log(p), np.log1p(-p))) for y, p in margins)
