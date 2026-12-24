"""Dispatch complete-data equation (9) and gate each population against its own entry."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from ..fluctuation._treatment_fit import TreatmentFailure, apply_treatment, solve_treatment
from ..fluctuation._treatment_path import TreatmentPath
from ..fluctuation._treatment_segment import TreatmentBox, freeze_box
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
    box: TreatmentBox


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
        # Block labels and probabilities are tuples, but fitting codes
        # are arrays used again in every production design and solve.
        self.blocks = None if blocks is None else replace(blocks, strata=blocks.strata.copy())
        self.weights = weights.copy()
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
        box = freeze_box(entry[rows], self.policy.treatment_bounds, entry.ndim == 1)
        location = _Population(rows, w, codes, path, box)
        self._locations[population, fold] = location
        self._check(record, location, entry[rows])

    def _check(self, record: dict[str, object], location: _Population, p: FloatArray) -> None:
        try:
            location.box.check(p)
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
        # Membership, checked above, implies the group ratio bound. Keep
        # exact comparisons for verification without a second statistical gate.
        groups = location.path.realized_groups(p)
        record["groups"] = groups
        for group in groups:
            if group["failure"] == "nonfinite_path_statistic":
                raise TreatmentFailure(
                    "nonfinite_path_statistic",
                    "path",
                    group=group["group"],
                    arm=group["arm"],
                    stratum=group["stratum"],
                )

    def restated(self, stage: str, score: FloatArray, scale: FloatArray) -> None:
        """Keep the actual moving-design residual apart from the segment decision."""
        self._production_record[stage] = {
            "score": tuple(map(float, score)),
            "scale": tuple(map(float, scale)),
        }

    def _carry(
        self,
        population: str,
        carrier: _Companion,
        step: str,
        fit: MechanismFluctuation | None,
    ) -> tuple[FloatArray, ...]:
        result: list[FloatArray] = []
        for k in range(carrier.n_folds):
            with self._record(step, population, k) as record:
                location = self._locations[population, k]
                rows = location.rows
                p = carrier.mechanism[k][rows]
                if fit is not None:
                    location.box.check(p)
                    assert fit.segment_fractions is not None
                    # Slice before building a denominator or a block. Excluded slab
                    # predictions have no role in either the tilt or its diagnostics.
                    reduced = carrier.reduced[k]
                    local = replace(
                        reduced, qr=reduced.qr[rows], gr1=reduced.gr1[rows], gr2=reduced.gr2[rows]
                    )
                    h = reduced_mechanism_covariate(local, p, bounds=self.policy.working_bounds)
                    if self.blocks is not None and location.strata is not None:
                        h = stratify_columns(h, location.strata, self.blocks.probabilities)
                    diagnostics: list[dict[str, object]] = []
                    record["blocks"] = diagnostics
                    former = np.full_like(p, np.nan)
                    p = apply_treatment(
                        p,
                        h,
                        fit.epsilon,
                        self.arms,
                        bounds=self.policy.treatment_bounds,
                        box=location.box,
                        fractions=fit.segment_fractions,
                        strata=location.strata,
                        n_strata=1 if self.blocks is None else len(self.blocks.probabilities),
                        diagnostics=diagnostics,
                        former=former,
                    )
                    record["former_groups"] = location.path.former_groups(former)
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
            location = self._locations["production", None]
            location.box.check(targeted_g[location.rows])
            former = np.full_like(targeted_g, np.nan)
            h = reduced_mechanism_covariate(reduced, targeted_g, bounds=self.policy.working_bounds)
            fit, diagnostics = solve_treatment(
                response,
                targeted_g,
                _blocked_columns(self.blocks, h),
                self.weights,
                self.arms,
                bounds=self.policy.treatment_bounds,
                box=location.box,
                former=former,
                tol=tol,
                strata=None if self.blocks is None else self.blocks.strata,
                n_strata=1 if self.blocks is None else len(self.blocks.probabilities),
            )
            self._production_record = record
            record.update(
                blocks=diagnostics,
                score=tuple(map(float, fit.score)),
                objective=fit.loglik,
                segment_valid=fit.segment_valid,
                fixed_converged=fit.converged,
                epsilon=tuple(map(float, fit.epsilon)),
                former_groups=location.path.former_groups(former[location.rows]),
            )
            # Let the transaction translate a failed decision before applying
            # its coefficients to any other population.
            if (
                fit.segment_valid is not True
                or fit.failure is not None
                or fit.loglik is None
                or not np.isfinite(fit.loglik)
            ):
                return fit
            fractions = fit.segment_fractions
            n_strata = 1 if self.blocks is None else len(self.blocks.probabilities)
            indicators = 1 if targeted_g.ndim == 1 else len(self.arms)
            if (
                fractions is None
                or fractions.shape != (indicators * n_strata,)
                or not np.isfinite(fractions).all()
                or np.any((fractions < 0) | (fractions > 1))
            ):
                raise TreatmentFailure("invalid production segment fractions", "solve")
            record["fractions"] = tuple(map(float, fractions))
            self._check(record, location, fit.propensity[location.rows])
        carried = () if slabs is None else self._carry("training", slabs, step, fit)
        if companion is not None and self.evaluation_failure is None:
            with self._optional():
                carried += self._carry("evaluation", companion, step, fit)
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
