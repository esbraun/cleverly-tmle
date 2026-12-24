"""Resolve the complete-data DR-TMLE treatment rule and prepare its initial offsets."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from .._typing import BoolArray, FloatArray, GBounds
from ..data.known_mechanism import moved_known_values_refusal
from ..exceptions import CapabilityError, Refusal
from ..fluctuation._treatment_fit import TreatmentFailure
from ..utils.bounds import resolve_g_bounds

if TYPE_CHECKING:
    from ..data import CausalData
    from ..learners.crossfit import Folds
    from ._nuisance import NuisanceEstimates, Propensity
    from .base import TMLEConfig

_Bounds = tuple[float, float]
_Population = Literal["production", "training", "evaluation"]


@dataclass(frozen=True)
class TreatmentPolicy:
    """A draw's treatment and gr1 rules. The reference is undefined below effective n=3."""

    route: str
    guard: tuple[str, ...]
    setting: GBounds
    rule: Literal["free", "constrained"]
    treatment_bounds: _Bounds | None
    reduced_bounds: _Bounds
    reference_bounds: _Bounds | None
    n: float
    numerical_guard: float = 1e-12
    # rule describes the requested entry constraint. Both settings use the
    # same fixed-entry envelope and certified proposal from version 2.
    version: int = 2
    update: Literal["projected_logit_segment"] = "projected_logit_segment"

    @property
    def automatic(self) -> bool:
        return self.setting == "auto"

    @property
    def working_bounds(self) -> _Bounds:
        """Pair for legacy readers of already validated working probabilities."""
        return self.treatment_bounds or (0.0, 1.0)


def resolve_treatment_policy(
    data: CausalData,
    config: TMLEConfig,
    *,
    setting: GBounds,
    route: str,
    guard: tuple[str, ...],
) -> TreatmentPolicy | None:
    """Use the request for provenance and the fit's resolved pair for the regressions."""
    if route != "complete" or data.treatment_kind != "discrete" or "Q" not in guard:
        return None
    n = data.effective_n
    pair = (float(config.g_bounds[0]), float(config.g_bounds[1]))
    # A numeric sequence may be mutable. Preserve scalar requests separately.
    if not isinstance(setting, (str, int, float)):
        setting = pair
    automatic = setting == "auto"
    return TreatmentPolicy(
        route=route,
        guard=tuple(guard),
        setting=setting,
        rule="free" if automatic else "constrained",
        treatment_bounds=None if automatic else pair,
        reduced_bounds=pair,
        reference_bounds=resolve_g_bounds("auto", n) if n >= 3 else None,
        n=n,
    )


@dataclass(frozen=True)
class EntryAudit:
    """One arm on required rows only. Projection marks both arms of a clipped pair."""

    population: _Population
    fold: int | None
    arm: float
    count: int
    mass: float
    before: _Bounds | None
    after: _Bounds | None
    projected: int
    projected_mass: float
    reconstructed: int
    reconstructed_mass: float
    changed: int
    changed_mass: float
    lower_contacts: int
    upper_contacts: int
    reference_lower_contacts: int | None
    reference_upper_contacts: int | None


@dataclass(frozen=True)
class TreatmentEntry:
    """Working inputs and the outcome of preparing the optional evaluation dependency."""

    nuisance: NuisanceEstimates
    audit: tuple[EntryAudit, ...]
    evaluation_failure: TreatmentFailure | None


def population_mask(data: CausalData) -> BoolArray:
    """Positive fitting or prediction mass, on the population's own scale."""
    return np.asarray(data.weights, dtype=float) > 0


def training_mask(data: CausalData, folds: Folds, fold: int) -> BoolArray:
    """Only the complement of this outer fold enters its training carry."""
    return population_mask(data) & (np.asarray(folds.assignment) != fold)


def _range(x: FloatArray) -> _Bounds | None:
    return (float(x.min()), float(x.max())) if x.size else None


def _prepare(
    propensity: Propensity,
    policy: TreatmentPolicy,
    data: CausalData,
    mask: BoolArray,
    population: _Population,
    fold: int | None,
    audit: list[EntryAudit],
    production: Propensity | None = None,
) -> Propensity:
    from ._nuisance import KnownPropensity

    raw = np.asarray(propensity.values, dtype=float)[mask]
    w = np.asarray(data.weights, dtype=float)[mask]
    arms = propensity.arms
    binary = propensity.n_arms == 2 and propensity.simplex
    upper = propensity.column_for(1.0) if binary else None
    lower = propensity.column_for(0.0) if binary else None

    def reject(reason: str, invalid: BoolArray, working: FloatArray | None = None) -> None:
        i, j = np.argwhere(invalid)[0]
        raise TreatmentFailure(
            reason,
            "entry",
            population=population,
            fold=fold,
            row=int(np.flatnonzero(mask)[i]),
            indicator=arms[upper if upper is not None else j],
            arm=arms[j],
            raw=float(raw[i, j]),
            working=None if working is None else float(working[i, j]),
            policy=policy,
            failures=int(invalid.sum()),
        )

    bad = ~np.isfinite(raw) | (raw < 0) | (raw > 1)
    if bad.any():
        reject("raw treatment probability outside [0, 1] or nonfinite", bad)

    if isinstance(propensity, KnownPropensity):
        endpoints = (raw == 0) | (raw == 1)
        if endpoints.any():
            reject("declared treatment probability must be strictly interior", endpoints)

    working = raw.copy()
    reconstructed = np.zeros_like(raw, dtype=bool)
    if upper is not None and lower is not None:
        reconstructed[:, lower] = raw[:, lower] != 1.0 - raw[:, upper]
        if policy.treatment_bounds is not None:
            working[:, upper] = np.clip(raw[:, upper], *policy.treatment_bounds)
        working[:, lower] = 1.0 - working[:, upper]
    elif policy.treatment_bounds is not None:
        working = np.clip(raw, *policy.treatment_bounds)

    for p in (working, 1.0 - working):
        bad = (p <= policy.numerical_guard) | (p >= 1.0 - policy.numerical_guard)
        if bad.any():
            reject("treatment probability in numerical exclusion zone", bad, working)
        with np.errstate(over="ignore", invalid="ignore"):
            inverse = 1.0 / p
            bad = ~np.isfinite(inverse) | ~np.isfinite(w[:, None] * inverse)
        if bad.any():
            reject("nonfinite treatment inverse or weighted inverse", bad, working)

    try:
        mass = math.fsum(w)
    except OverflowError as exc:
        raise TreatmentFailure(
            "nonfinite treatment entry mass",
            "entry",
            population=population,
            fold=fold,
            policy=policy,
        ) from exc
    for j, arm in enumerate(arms):
        carrier = upper if upper is not None else j
        projected = raw[:, carrier] != working[:, carrier]
        changed = raw[:, j] != working[:, j]
        rebuilt = reconstructed[:, j]
        p = working[:, j]
        lo, hi = policy.working_bounds
        if j == lower:
            lo, hi = 1.0 - hi, 1.0 - lo
        ref = policy.reference_bounds
        audit.append(
            EntryAudit(
                population=population,
                fold=fold,
                arm=arm,
                count=len(w),
                mass=mass,
                before=_range(raw[:, j]),
                after=_range(p),
                projected=int(projected.sum()),
                projected_mass=math.fsum(w[projected]),
                reconstructed=int(rebuilt.sum()),
                reconstructed_mass=math.fsum(w[rebuilt]),
                changed=int(changed.sum()),
                changed_mass=math.fsum(w[changed]),
                lower_contacts=int((p == lo).sum()),
                upper_contacts=int((p == hi).sum()),
                reference_lower_contacts=None if ref is None else int((p <= ref[0]).sum()),
                reference_upper_contacts=None if ref is None else int((p >= ref[1]).sum()),
            )
        )

    # Keep excluded slab rows equal to production. Inactive population rows are
    # inert padding for full-size designs and never enter an audit or a score.
    if production is None:
        values = np.full(propensity.values.shape, 1.0 / len(arms))
    else:
        values = np.array(production.values, copy=True)
    values[mask] = working
    return replace(propensity, values=values)


def evaluation_bound_refusal(data: CausalData, pair: _Bounds | None) -> Refusal | None:
    """Check the companion's own declared law before any projection or learned tilt."""
    from ._nuisance import KnownPropensity

    known = data.known_treatment
    if pair is None or known is None:
        return None
    declared = KnownPropensity(np.asarray(known.values, dtype=float), data.arm_codes)
    count = int(np.count_nonzero(declared.truncate(pair).units))
    if not count:
        return None
    refusal = moved_known_values_refusal(count, pair, known.values)
    return replace(refusal, condition="On the evaluation rows, " + refusal.condition)


def treatment_entry(
    data: CausalData, nuisance: NuisanceEstimates, policy: TreatmentPolicy
) -> TreatmentEntry:
    """Prepare once from raw inputs for first reduction or replay, never from a tilt."""
    audit: list[EntryAudit] = []
    primary = _prepare(
        nuisance.propensity, policy, data, population_mask(data), "production", None, audit
    )
    inner = nuisance.inner
    if inner is not None:
        slabs = tuple(
            _prepare(
                p,
                policy,
                data,
                training_mask(data, nuisance.folds, k),
                "training",
                k,
                audit,
                primary,
            )
            for k, p in enumerate(inner.propensity)
        )
        inner = replace(inner, propensity=slabs)
    failure = None
    companion = nuisance.companion
    if companion is not None:
        evaluation = companion.data
        if data.known_treatment is not None:
            refusal = evaluation_bound_refusal(evaluation, policy.treatment_bounds)
            if refusal is not None:
                raise CapabilityError.from_refusal(refusal)
        active = population_mask(evaluation)
        try:
            predictions = tuple(
                _prepare(p, policy, evaluation, active, "evaluation", k, audit)
                for k, p in enumerate(companion.propensity)
            )
        except TreatmentFailure as exc:
            failure = exc
            companion = None
        else:
            companion = replace(companion, propensity=predictions)
    return TreatmentEntry(
        replace(nuisance, propensity=primary, inner=inner, companion=companion),
        tuple(audit),
        failure,
    )
