"""Commit boundaries for coupled DR-TMLE targeting.

The loop owns its working companions. A checkpoint stores the tuple bindings
of both mutable carriers and the immutable production records. Every solve and
refit returns new arrays. A rejected transaction unwinds the loop, exposing
only summary diagnostics of the preceding checkpoint and rejected proposal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np

from ..fluctuation._treatment_fit import TreatmentFailure
from ..fluctuation.iterative import Fluctuation
from ..fluctuation.mechanism import MechanismFluctuation
from ._treatment_policy import population_mask, training_mask

if TYPE_CHECKING:
    from .._typing import BoolArray, FloatArray
    from ..data import CausalData
    from ..fluctuation.iterative import InitialFit
    from ..learners.crossfit import Folds
    from ._missing_dispatch import MissingDispatch
    from ._treatment_dispatch import TreatmentDispatch
    from ._treatment_policy import EntryAudit, TreatmentPolicy
    from .reduced import MissingOutcomeReducedSet, ReducedSet
    from .targeting import ObservationMechanismFluctuation, _Companion


def _finite(fit: InitialFit, rows: BoolArray) -> bool:
    return all(np.isfinite(x[rows]).all() for x in (fit.observed, *fit.arms.values()))


@dataclass
class Transaction:
    """Local to one draw. Only complete Q-guard treatment requires a policy."""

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

    missing: MissingDispatch | None = None
    route: str = "complete_q"
    group: str | None = None
    declared_rule: bool = False
    refinements: list[tuple[str, str, float, float]] = field(default_factory=list)

    @property
    def component(self) -> str:
        if self.equation == "(9)":
            return "composite" if self.route == "composite" else "treatment"
        if self.equation in ("observation", "treatment"):
            return self.equation
        return "outcome"

    def begin(self, step: str, equation: str) -> None:
        self.step, self.equation = step, equation

    def refitted(self, families: tuple[str, ...]) -> None:
        self._vintage.update(dict.fromkeys(families, self.step))

    @property
    def audit(self) -> tuple[dict[str, object], ...]:
        if self.missing is not None:
            return tuple(self.missing.audit)
        return () if self.dispatch is None else tuple(self.dispatch.audit)

    def discard(self, detail: dict[str, object] | None) -> None:
        if detail is not None and self.evaluation_failure is None:
            equation = {"Q": "(8)", "g": "(9)", "qr": "(9)", "gr1": "(10)", "gr2": "(10)"}.get(
                str(detail.get("family")), self.equation
            )
            self.evaluation_failure = {
                "step": self.step,
                "route": self.route,
                "equation": equation,
                "component": "treatment" if equation == "(9)" else "outcome",
                "population": "evaluation",
                **detail,
            }

    def _summary(self) -> dict[str, object]:
        """Keep rows, model objects and the mutable carriers out of error payloads."""
        safe = self.last_safe
        result = {
            key: safe[key]
            for key in ("step", "vintage", "joint", "closing_step", "ill_conditioned")
            if key in safe
        }
        trace = safe.get("trace")
        if isinstance(trace, tuple):
            result["rounds"] = len(trace)
            result["last_trace"] = trace[-1] if trace else None
        from .targeting import ObservationMechanismFluctuation

        for key in ("fluctuation", "extra", "mechanism", "observation_fit"):
            fit = safe.get(key)
            if isinstance(
                fit, (Fluctuation, MechanismFluctuation, ObservationMechanismFluctuation)
            ):
                result[key] = {
                    "score": tuple(map(float, fit.score)),
                    "scale": None
                    if fit.score_scale is None
                    else tuple(map(float, fit.score_scale)),
                    "objective": fit.loglik,
                    "iterations": getattr(fit, "n_iter", None),
                }
        return result

    def rollback(self, failure: TreatmentFailure) -> None:
        detail = failure.detail
        detail.setdefault("component", self.component)
        detail.setdefault("route", self.route)
        detail.setdefault("group", self.group)
        detail.setdefault("arm", detail.get("indicator"))
        detail.setdefault("equation", self.equation)
        detail.setdefault("step", self.step)
        detail.update(
            policy=self.policy,
            entry_audit=self.entry,
            last_safe=self._summary(),
            committed=self.audit[: self._committed],
            rejected=self.audit[self._committed :],
            evaluation_failure=self.evaluation_failure,
        )

    def commit(
        self,
        outcome: InitialFit,
        treatment: FloatArray,
        reduced: ReducedSet | MissingOutcomeReducedSet,
        slabs: _Companion | None,
        companion: _Companion | None,
        observation: FloatArray | None = None,
        **state: object,
    ) -> None:
        if self.missing is not None:
            self.missing.check(self, "commit", treatment, observation)
            state["observation"] = observation
        # Keep the outer counters and prior trace when a closing step replaces
        # the current records. Do not retain a chain of previous array states.
        for key in ("trace", "rule_trace", "ill_conditioned"):
            if key in self.last_safe:
                state.setdefault(key, self.last_safe[key])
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
        self._committed = len(self.audit)

    def decision(
        self, fit: Fluctuation | MechanismFluctuation | ObservationMechanismFluctuation
    ) -> None:
        self._validate(fit, fit.converged)

    def _validate(
        self,
        fit: Fluctuation | MechanismFluctuation | ObservationMechanismFluctuation,
        accepted: bool,
    ) -> None:
        if not accepted or fit.failure is not None:
            raise TreatmentFailure(
                fit.failure or "inner solve did not converge",
                "solve",
                converged=fit.converged,
                iterations=getattr(fit, "n_iter", None),
                objective=fit.loglik,
                score=tuple(map(float, fit.score)),
                scale=None if fit.score_scale is None else tuple(map(float, fit.score_scale)),
                proposal=tuple(map(float, fit.epsilon)),
            )
        if not np.isfinite(fit.epsilon).all():
            raise TreatmentFailure("nonfinite targeting coefficient", "solve")
        self.scores(fit)
        if fit.score_initial is not None and not np.isfinite(fit.score_initial).all():
            raise TreatmentFailure("nonfinite initial score", "score")
        if (
            isinstance(fit, Fluctuation)
            and self.declared_rule
            and (fit.rule_ratio is None or fit.thresholds is None)
        ):
            raise TreatmentFailure("missing outcome stopping rule", "score")

    def scores(
        self, fit: Fluctuation | MechanismFluctuation | ObservationMechanismFluctuation
    ) -> None:
        if isinstance(fit, Fluctuation) and (
            (fit.rule_ratio is not None and not np.isfinite(fit.rule_ratio))
            or (fit.thresholds is not None and not np.isfinite(fit.thresholds).all())
        ):
            raise TreatmentFailure("nonfinite outcome stopping rule", "score")
        if not np.isfinite(fit.score).all() or (
            fit.score_scale is not None and not np.isfinite(fit.score_scale).all()
        ):
            raise TreatmentFailure(
                "nonfinite targeting score or scale", "score", score=tuple(map(float, fit.score))
            )

    def outcome(
        self,
        fit: Fluctuation,
        slabs: _Companion | None,
        companion: _Companion | None,
        *,
        priced: bool = True,
    ) -> Fluctuation:
        self.decision(fit)
        if priced and (fit.loglik is None or not np.isfinite(fit.loglik)):
            raise TreatmentFailure("missing or nonfinite outcome objective", "objective")
        if not _finite(fit.targeted, population_mask(self.data)):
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

    def mechanism(
        self, fit: MechanismFluctuation | ObservationMechanismFluctuation, *, assembled: bool = True
    ) -> None:
        if self.dispatch is not None:
            self.discard(self.dispatch.evaluation_failure)
            # Only the complete Q dispatch certifies a restricted segment.
            # Its full fixed-design residual can still be nonzero.
            if not isinstance(fit, MechanismFluctuation):
                raise TreatmentFailure("missing treatment segment", "solve")
            self._validate(fit, fit.segment_valid is True)
        else:
            self.decision(fit)
        if fit.loglik is None or not math.isfinite(fit.loglik):
            raise TreatmentFailure("missing or nonfinite mechanism objective", "objective")
        if self.missing is not None and assembled:
            self.missing.endpoint(self, fit)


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
