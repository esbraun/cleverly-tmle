"""Dispatch complete-data equation (9) and gate each population against its own entry."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..fluctuation._treatment_fit import TreatmentFailure, apply_treatment, solve_treatment
from ..fluctuation._treatment_path import TreatmentPath
from ..fluctuation._treatment_step import check_probability
from ..fluctuation.reduced import reduced_mechanism_covariate
from ..fluctuation.submodel import stratify_columns
from ._treatment_policy import population_mask, training_mask
from .composite import complement_form
from .reduced import ReducedSet

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .._typing import BoolArray, FloatArray, IntArray
    from ..data import CausalData
    from ..fluctuation.mechanism import MechanismFluctuation
    from ._nuisance import NuisanceEstimates, Propensity
    from .targeting import StratumBlocks, _Companion


@dataclass(frozen=True)
class _Population:
    rows: BoolArray
    weights: FloatArray
    strata: IntArray | None
    path: TreatmentPath


class TreatmentDispatch:
    """Use one production solve and keep the optional evaluation dependency separate."""

    def __init__(
        self,
        data: CausalData,
        nuisance: NuisanceEstimates,
        blocks: StratumBlocks | None,
        weights: FloatArray,
    ) -> None:
        reduced = nuisance.reduced
        if not isinstance(reduced, ReducedSet) or reduced.treatment_policy is None:
            raise ValueError("treatment dispatch requires a resolved treatment policy")
        self.policy = reduced.treatment_policy
        self.arms = nuisance.arms
        self.blocks = blocks
        self.weights = weights
        self.audit: list[dict[str, object]] = []
        self.evaluation_failure: dict[str, object] | None = None
        self._locations: dict[tuple[str, int | None], _Population] = {}
        with self._record("entry", "production", None) as record:
            self._freeze(record, data, nuisance.propensity, weights > 0, weights)
        if nuisance.inner is not None:
            for k, p in enumerate(nuisance.inner.propensity):
                with self._record("entry", "training", k) as record:
                    self._freeze(
                        record, data, p, training_mask(data, nuisance.folds, k), data.weights
                    )
        companion = nuisance.companion
        if companion is not None:
            evaluation = companion.data
            with self._optional():
                for k, p in enumerate(companion.propensity):
                    with self._record("entry", "evaluation", k) as record:
                        self._freeze(
                            record, evaluation, p, population_mask(evaluation), evaluation.weights
                        )

    @contextmanager
    def _optional(self) -> Iterator[None]:
        """Discard the entire batch on one evaluation failure, including earlier folds."""
        start = len(self.audit)
        try:
            yield
        except TreatmentFailure as exc:
            self.evaluation_failure = {**exc.detail, "rejected": tuple(self.audit[start:])}
            del self.audit[start:]

    @contextmanager
    def _record(self, step: str, population: str, fold: int | None) -> Iterator[dict[str, object]]:
        record: dict[str, object] = {
            "step": step,
            "population": population,
            "fold": fold,
            "component": "treatment",
            "equation": "(9)",
        }
        self.audit.append(record)
        try:
            yield record
        except TreatmentFailure as exc:
            record.update(exc.detail)
            exc.detail.update(record)
            raise
        except (ValueError, ArithmeticError, IndexError) as exc:
            failure = TreatmentFailure(
                str(exc), step if step in ("entry", "final") else "design", **record
            )
            record.update(failure.detail)
            raise failure from exc

    def _freeze(
        self,
        record: dict[str, object],
        data: CausalData,
        p: Propensity,
        rows: BoolArray,
        weights: FloatArray,
    ) -> None:
        population, fold = str(record["population"]), record["fold"]
        assert fold is None or isinstance(fold, int)
        entry = p.arm(self.arms[1]) if complement_form(p) else p.values
        codes = None
        if self.blocks is not None:
            codes = self.blocks._codes(population == "evaluation")[rows]
        w = np.asarray(weights, dtype=float)[rows]
        path = TreatmentPath(
            entry[rows],
            w,
            self.arms,
            self.policy.reference_bounds,
            strata=codes,
            n_strata=None if self.blocks is None else len(self.blocks.probabilities),
            treatment=np.asarray(data.treatment, dtype=float)[rows],
        )
        location = _Population(rows, w, codes, path)
        self._locations[population, fold] = location
        self._check(record, location, entry[rows])

    def _check(self, record: dict[str, object], location: _Population, p: FloatArray) -> None:
        try:
            check_probability(p)
        except ValueError as exc:
            raise TreatmentFailure(str(exc), "endpoint") from exc
        bounds = self.policy.treatment_bounds
        if bounds is not None and np.any((p < bounds[0]) | (p > bounds[1])):
            raise TreatmentFailure("treatment endpoint outside resolved bounds", "endpoint")
        w = location.weights if p.ndim == 1 else location.weights[:, None]
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            for margin in (p, 1.0 - p):
                if not np.isfinite(w * (1.0 / margin)).all():
                    raise TreatmentFailure("nonfinite weighted treatment inverse", "endpoint")
        record["groups"] = location.path.check(p)

    def _carry(
        self,
        population: str,
        carrier: _Companion,
        step: str,
        epsilon: FloatArray | None,
    ) -> tuple[FloatArray, ...]:
        result: list[FloatArray] = []
        for k in range(carrier.n_folds):
            with self._record(step, population, k) as record:
                location = self._locations[population, k]
                rows = location.rows
                p = carrier.mechanism[k][rows]
                if epsilon is not None:
                    # Slice before building a denominator or a block. Excluded slab
                    # predictions have no role in either the tilt or its diagnostics.
                    reduced = carrier.reduced[k]
                    local = replace(
                        reduced, qr=reduced.qr[rows], gr1=reduced.gr1[rows], gr2=reduced.gr2[rows]
                    )
                    h = reduced_mechanism_covariate(local, p, bounds=self.policy.working_bounds)
                    if self.blocks is not None and location.strata is not None:
                        h = stratify_columns(h, location.strata, self.blocks.probabilities)
                    p = apply_treatment(
                        p, h, epsilon, self.arms, bounds=self.policy.treatment_bounds
                    )
                    full = carrier.mechanism[k].copy()
                    full[rows] = p
                    result.append(full)
                self._check(record, location, p)
        return tuple(result)

    def solve(
        self,
        response: FloatArray,
        targeted_g: FloatArray,
        reduced: ReducedSet,
        tol: float,
        slabs: _Companion | None,
        companion: _Companion | None,
        step: str,
    ) -> MechanismFluctuation:
        """Return checked proposals in slab then evaluation order without mutating either."""
        from .targeting import _blocked_columns

        with self._record(step, "production", None) as record:
            h = reduced_mechanism_covariate(reduced, targeted_g, bounds=self.policy.working_bounds)
            fit, diagnostics = solve_treatment(
                response,
                targeted_g,
                _blocked_columns(self.blocks, h),
                self.weights,
                self.arms,
                bounds=self.policy.treatment_bounds,
                tol=tol,
                strata=None if self.blocks is None else self.blocks.strata,
                n_strata=1 if self.blocks is None else len(self.blocks.probabilities),
            )
            record.update(
                blocks=diagnostics, score=tuple(map(float, fit.score)), objective=fit.loglik
            )
            # Let the transaction translate a failed decision before applying
            # its coefficients to any other population.
            if (
                not fit.converged
                or fit.failure is not None
                or fit.loglik is None
                or not np.isfinite(fit.loglik)
            ):
                return fit
            location = self._locations["production", None]
            self._check(record, location, fit.propensity[location.rows])
        carried = () if slabs is None else self._carry("training", slabs, step, fit.epsilon)
        if companion is not None and self.evaluation_failure is None:
            with self._optional():
                carried += self._carry("evaluation", companion, step, fit.epsilon)
        return replace(fit, carried=carried)

    def finish(
        self,
        targeted_g: FloatArray,
        slabs: _Companion | None,
        companion: _Companion | None,
    ) -> None:
        """Recheck stored endpoints, including training slabs frozen before closing."""
        with self._record("final", "production", None) as record:
            location = self._locations["production", None]
            self._check(record, location, targeted_g[location.rows])
        if slabs is not None:
            self._carry("training", slabs, "final", None)
        if companion is not None and self.evaluation_failure is None:
            with self._optional():
                self._carry("evaluation", companion, "final", None)
