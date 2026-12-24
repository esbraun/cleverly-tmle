"""Required prediction checks for guarded DR reductions without a free treatment rule."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..fluctuation._treatment_fit import TreatmentFailure
from ._nuisance import KnownPropensity
from ._treatment_policy import population_mask, training_mask

if TYPE_CHECKING:
    from .._typing import BoolArray, FloatArray
    from ..data import CausalData
    from ..fluctuation.iterative import InitialFit
    from ._nuisance import NuisanceEstimates, Propensity
    from .reduced import MissingOutcomeReducedSet, ReducedSet


@dataclass(frozen=True)
class PredictionBatch:
    """A population whose predictions are used together, excluding inert slab storage."""

    data: CausalData
    rows: BoolArray
    route: str
    stage: str
    population: str = "production"
    fold: int | None = None

    def check(
        self,
        family: str,
        values: FloatArray,
        *,
        arm: float | None = None,
        probability: bool = False,
        interior: bool = False,
        raw: FloatArray | None = None,
    ) -> None:
        divisor = raw is not None
        x = np.asarray(values, dtype=float)[self.rows]
        bad = ~np.isfinite(x)
        reason = f"nonfinite {family} prediction"
        if probability or divisor:
            bad |= (x < 0) | (x > 1)
            reason = f"invalid {family} probability"
        if interior:
            bad |= (x == 0) | (x == 1)
            reason = "invalid declared treatment probability"
        if divisor:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                inverse = 1.0 / x
                weights = self.data.weights[self.rows].reshape((-1,) + (1,) * (x.ndim - 1))
                bad |= ~np.isfinite(inverse) | ~np.isfinite(inverse * weights)
            reason = f"invalid {family} divisor or weighted inverse"
        if not bad.any():
            return
        index = tuple(np.argwhere(bad)[0])
        row = int(np.flatnonzero(self.rows)[index[0]])
        if arm is None and len(index) > 1:
            arm = self.data.arm_codes[index[1]]
        component, equation = "outcome", "(8)"
        if family in ("gr1", "gr2", "gamma_a", "gamma_m", "gamma_product", "r_a", "r_m"):
            equation = "(10)"
        elif family in ("g", "qr", "composite"):
            component = "composite" if self.route == "composite" else "treatment"
            equation = "(9)"
        elif family in ("missingness", "treatment_observation"):
            component = equation = "observation"
        elif family == "e":
            component, equation = "shared mechanism", "five regressions"
        elif family == "joint_product":
            component = equation = family
        raise TreatmentFailure(
            reason,
            self.stage,
            route=self.route,
            component=component,
            equation=equation,
            family=family,
            population=self.population,
            fold=self.fold,
            row=row,
            stratum=None if self.data.strata is None else int(self.data.strata[row]),
            arm=arm,
            raw=float(x[index] if raw is None else raw[(row, *index[1:])]),
            effective=None if raw is None else float(x[index]),
            failures=int(bad.sum()),
        )

    def primary(
        self, propensity: Propensity, outcome: InitialFit, bounds: tuple[float, float] | None
    ) -> FloatArray:
        self.check("Q", outcome.observed, probability=self.stage == "entry")
        for arm, column in outcome.arms.items():
            self.check("Q", column, arm=arm, probability=self.stage == "entry")
        # Complete Q-guard entry has already prepared and audited its own working law.
        if bounds is None:
            return propensity.values
        family = "composite" if self.data.composite_view else "g"
        self.check(
            family,
            propensity.values,
            probability=True,
            interior=isinstance(propensity, KnownPropensity),
        )
        effective = propensity.bounded(bounds)
        self.check(family, effective, raw=propensity.values)
        return effective

    def reductions(
        self,
        reduced: ReducedSet | MissingOutcomeReducedSet,
        guard: tuple[str, ...],
        bounds: tuple[float, float],
        nuisance_bound: float,
    ) -> None:
        from .reduced import MissingOutcomeReducedSet

        if isinstance(reduced, MissingOutcomeReducedSet):
            for name in ("gamma_a", "gamma_m", "r_a", "r_m", "e"):
                self.check(name, getattr(reduced, name), probability=name.startswith("gamma"))
            a = reduced.bounded_gamma_a(bounds)
            m = reduced.bounded_gamma_m(nuisance_bound)
            self.check("gamma_m", m, raw=reduced.gamma_m)
            self.check("gamma_product", a * m, raw=reduced.gamma_a * reduced.gamma_m)
            return
        if "Q" in guard:
            self.check("qr", reduced.qr)
        if "g" in guard:
            self.check("gr1", reduced.gr1, probability=True)
            self.check("gr1", reduced.bounded_gr1(bounds), raw=reduced.gr1)
            if reduced.reduction == "univariate":
                self.check("gr2", reduced.gr2)


def check_primaries(
    data: CausalData,
    nuisance: NuisanceEstimates,
    bounds: tuple[float, float] | None,
    lower: float,
    *,
    route: str,
    stage: str,
) -> dict[str, object] | None:
    """Check the actual indices and divisors before constructing a reduced target."""
    batch = PredictionBatch(data, population_mask(data), route, stage)
    g = batch.primary(nuisance.propensity, nuisance.outcome, bounds)
    if nuisance.treatment_observation is not None:
        batch.check("treatment_observation", nuisance.treatment_observation, probability=True)
    if nuisance.missingness is not None:
        batch.check("missingness", nuisance.missingness, probability=True)
        m = nuisance.bounded_missingness(lower)
        assert m is not None
        if route == "randomized_missing":
            batch.check("missingness", m, raw=nuisance.missingness)
            batch.check(
                "joint_product", g * m, raw=nuisance.propensity.values * nuisance.missingness
            )
    inner = nuisance.inner
    if inner is not None:
        for k in range(nuisance.folds.n_folds):
            rows = training_mask(data, nuisance.folds, k)
            batch = PredictionBatch(data, rows, route, stage, "training", k)
            batch.primary(inner.propensity[k], inner.outcome[k], bounds)
    companion = nuisance.companion
    if companion is not None:
        rows = population_mask(companion.data)
        for k in range(companion.n_folds):
            batch = PredictionBatch(companion.data, rows, route, stage, "evaluation", k)
            try:
                batch.primary(companion.propensity[k], companion.outcome[k], bounds)
            except TreatmentFailure as exc:
                return exc.detail
    return None


def check_reductions(
    data: CausalData,
    nuisance: NuisanceEstimates,
    production: ReducedSet | MissingOutcomeReducedSet,
    evaluated: tuple[ReducedSet | MissingOutcomeReducedSet, ...],
    slabs: tuple[ReducedSet, ...],
    *,
    route: str,
    guard: tuple[str, ...],
    bounds: tuple[float, float],
    nuisance_bound: float,
    stage: str,
) -> dict[str, object] | None:
    """Validate production and training returns before adopting any companion."""
    from .reduced import ReducedSet

    PredictionBatch(data, population_mask(data), route, stage).reductions(
        production, guard, bounds, nuisance_bound
    )
    if nuisance.inner is not None:
        for k in range(nuisance.folds.n_folds):
            if k >= len(slabs):
                raise TreatmentFailure(
                    "missing training reductions",
                    stage,
                    route=route,
                    population="training",
                    fold=k,
                    component="outcome",
                    equation="(10)",
                )
            rows = training_mask(data, nuisance.folds, k)
            PredictionBatch(data, rows, route, stage, "training", k).reductions(
                slabs[k], guard, bounds, nuisance_bound
            )
    if isinstance(production, ReducedSet) and production.evaluation_failure is not None:
        return production.evaluation_failure
    companion = nuisance.companion
    if companion is not None:
        rows = population_mask(companion.data)
        for k in range(companion.n_folds):
            if k >= len(evaluated):
                return {
                    "reason": "missing evaluation reductions",
                    "stage": stage,
                    "route": route,
                    "population": "evaluation",
                    "fold": k,
                    "component": "outcome",
                    "equation": "(10)",
                }
            try:
                batch = PredictionBatch(companion.data, rows, route, stage, "evaluation", k)
                batch.reductions(evaluated[k], guard, bounds, nuisance_bound)
            except TreatmentFailure as exc:
                return exc.detail
    return None


def missing_entry_audit(
    nuisance: NuisanceEstimates,
    bounds: tuple[float, float],
    nuisance_bound: float,
    weights: FloatArray,
    *,
    factors: bool = False,
) -> tuple[dict[str, object], ...]:
    """Keep the raw reduction indices distinct from their effective divisors."""
    active = weights > 0
    w = weights[active]
    audit = list(nuisance.composite_factors)

    def record(
        component: str,
        arm: float | None,
        raw: FloatArray,
        effective: FloatArray,
        limits: tuple[float, float],
    ) -> None:
        x, y = raw[active], effective[active]
        changed = x != y
        audit.append(
            {
                "component": component,
                "arm": arm,
                "population": "production",
                "raw_range": (float(x.min()), float(x.max())) if x.size else None,
                "effective_range": (float(y.min()), float(y.max())) if y.size else None,
                "changed": int(changed.sum()),
                "changed_mass": math.fsum(w[changed]),
                "limits": limits,
                "lower_contacts": int((y == limits[0]).sum()),
                "upper_contacts": int((y == limits[1]).sum()),
            }
        )

    raw_g = nuisance.propensity.values
    g = nuisance.bounded_propensity(bounds)
    raw_m = nuisance.missingness
    m = nuisance.bounded_missingness(nuisance_bound)
    composite = not factors and m is None
    for j, arm in enumerate(nuisance.arms):
        lo, hi = bounds
        if not composite and len(nuisance.arms) == 2 and j == 0:
            lo, hi = 1.0 - hi, 1.0 - lo
        record("composite" if composite else "treatment", arm, raw_g[:, j], g[:, j], (lo, hi))
        if m is not None and raw_m is not None:
            record("observation", arm, raw_m[:, j], m[:, j], (nuisance_bound, 1.0))
            if not factors:
                record(
                    "joint_product",
                    arm,
                    raw_g[:, j] * raw_m[:, j],
                    g[:, j] * m[:, j],
                    (lo * nuisance_bound, hi),
                )
    recorded = nuisance.treatment_observation
    if recorded is not None:
        columns = recorded.reshape(len(weights), -1)
        for j, x in enumerate(columns.T):
            arm_code = None if columns.shape[1] == 1 else nuisance.arms[j]
            record(
                "treatment_observation",
                arm_code,
                x,
                np.clip(x, nuisance_bound, 1.0),
                (nuisance_bound, 1.0),
            )
    return tuple(audit)
