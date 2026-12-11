"""Validate and freeze baseline policies for complete simulated-confounding refits.

The surface changes A and Y only. Known policies and MSM integration arrays keep their
evaluated baseline values. Continuous MSMs rebuild their observed-dose arrays from the
declared functions. Validate the declaration against every stored draw before copying
it into a replay estimator. No targeting or nuisance calculation is replaced here.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from .._declarations import FunctionKind
from .._refusal import Refusal, RefusalReason
from .._typing import FloatArray
from ..data import CausalData
from ..exceptions import CapabilityError, DataError
from ..interventions import RegimeSet, Static
from ..interventions.base import Intervention, _as_array, as_interventions, check_regime_density
from ..msm import LINKS, MSM, MSMSet, _DataBoundArmFunction, _design_kind
from ..provenance import fingerprint_array
from ..study import MSMProjection, RegimeContrast, RegimeMean
from ..targets.base import parameter_name
from ..utils.frames import as_frame, matrix_from_columns
from ._simulated_confounding_common import (
    check_alias,
    check_only_declared_axis,
    check_registered_target,
    check_replay_declaration,
    declares_replay,
    fixed_axis,
    fixed_key_axis,
    point_study_or_refuse,
)

if TYPE_CHECKING:
    from ..estimators.tmle import TMLE

_FIXED_TARGET_TYPES: dict[str, type] = {
    "ey_regime": RegimeMean,
    "ate_regime": RegimeContrast,
    "msm": MSMProjection,
}


def fixed_replay_refusal(estimator: Any, target: str) -> Refusal | None:
    """Describe a fixed-policy boundary without evaluating user callbacks."""
    if fixed_axis(target) is None:
        return None
    method = getattr(estimator, "_assessment_method", "")
    # X50 holds the DR-TMLE regimes and MSMs and X51 the C-TMLE ones.  AdaptiveIPTW fits no
    # MSM, so its MSM branch is the estimator's own redirection, and its regimes take the
    # shared checks below.  Any other class passes when it declares the replay, as the arm
    # axis requires.
    condition = (
        f"simulated_confounding has no fixed-regime or MSM replay for {type(estimator).__name__}."
    )
    alternative = "Fit the regimes or the MSM with the ordinary TMLE and replay that fit."
    if method == "drtmle":
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP, condition, alternative=alternative, roadmap="X50"
        )
    if method == "collaborative_tmle":
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP, condition, alternative=alternative, roadmap="X51"
        )
    if method == "adaptive_iptw" and target == "msm":
        from ..estimators.iptw import target_refusal

        return target_refusal("an MSM")
    if not declares_replay(estimator):
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP, condition, alternative=alternative, roadmap="X82"
        )
    if target == "msm":
        model = estimator.msm
        if type(model) is not MSM or model.link not in LINKS:
            return Refusal(
                RefusalReason.IMPLEMENTATION_GAP,
                "simulated_confounding replays an MSM declared by the MSM class under a "
                f"registered link, one of {sorted(LINKS)}.",
                alternative="Declare the model with MSM(...) and a link from cleverly.msm.LINKS.",
                roadmap="X82",
            )
    elif not all(_regime_item(item) for item in estimator.interventions):
        return Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "simulated_confounding replays a regime that implements the Intervention "
            "protocol: Static, Rule, Stochastic, or a class with a density method.",
            alternative="Declare each regime of the fit as an Intervention.",
            roadmap="X82",
        )
    return None


def _regime_item(item: Any) -> bool:
    """Whether a regime implements :class:`Intervention`, so the replay can freeze it.

    The density declaration is not read here. ``RegimeSet.evaluate`` checks it before any
    density runs, at the fit and again at the replay, so an undeclared or estimated regime
    hears the declaration refusal that the fit gives.  The frozen replay copies the density
    values per row and carries the declaration of its source.
    """
    return isinstance(item, Intervention)


@dataclass(frozen=True)
class _BaselineRows:
    names: tuple[str, ...]
    fingerprint: str
    levels: tuple[Any, ...]

    @classmethod
    def from_data(cls, data: CausalData) -> _BaselineRows:
        return cls(data.covariate_names, fingerprint_array(data.covariates), data.treatment_levels)

    def check_data(self, data: CausalData) -> None:
        if (
            data.covariate_names != self.names
            or data.treatment_levels != self.levels
            or fingerprint_array(data.covariates) != self.fingerprint
        ):
            raise CapabilityError(
                "fixed-policy replay requires the original baseline rows and arms",
                reason=RefusalReason.INVALID_DECLARATION,
            )

    def check_frame(self, frame: Any) -> None:
        values = matrix_from_columns(as_frame(frame), self.names)
        if fingerprint_array(values) != self.fingerprint:
            raise CapabilityError(
                "fixed-policy replay requires the original baseline rows",
                reason=RefusalReason.INVALID_DECLARATION,
            )


@dataclass(frozen=True)
class _FrozenRegime:
    name: str
    values: FloatArray
    baseline: _BaselineRows
    #: The declaration of the source regime, carried and never forged as ``"known"``, so
    #: the refit checks it as the fit checked the source.
    density_kind: FunctionKind | None = None

    def density(self, data: CausalData) -> FloatArray:
        self.baseline.check_data(data)
        return self.values.copy()


@dataclass(frozen=True)
class _FrozenArmFunction(_DataBoundArmFunction):
    values: Any
    baseline: _BaselineRows

    def check_data(self, data: CausalData) -> None:
        self.baseline.check_data(data)

    def __call__(self, arm: Any, frame: Any) -> Any:
        self.baseline.check_frame(frame)
        try:
            index = self.baseline.levels.index(arm)
        except ValueError as cause:
            raise CapabilityError(
                "fixed MSM replay requires the original treatment arms",
                reason=RefusalReason.INVALID_DECLARATION,
            ) from cause
        return self.values[:, index].copy()


@dataclass(frozen=True)
class _FrozenDoseFunction(_DataBoundArmFunction):
    """Evaluate the declared design or weight of a continuous MSM on the original rows.

    A replay cell builds its own quadrature from its own doses, as a fresh fit does: the
    estimand is the integral over the declared dose range whatever rule computes it, and a
    cell that moves the observed doses moves the density's bin edges the rule breaks at.  So
    the function is evaluated at every dose it is handed, a quadrature node or the observed
    doses, and the guard is that the baseline rows are the fit's.
    """

    baseline: _BaselineRows
    function: Any
    weights: bool = False

    def check_data(self, data: CausalData) -> None:
        self.baseline.check_data(data)
        if not data.is_continuous_treatment:
            raise CapabilityError(
                "continuous MSM replay requires continuous treatment",
                reason=RefusalReason.INVALID_DECLARATION,
            )

    def __call__(self, dose: Any, frame: Any) -> Any:
        self.baseline.check_frame(frame)
        if self.function is not None:
            values = np.asarray(_as_array(self.function(dose, frame)), dtype=float)
        elif np.asarray(dose).ndim == 0:
            values = np.ones(matrix_from_columns(as_frame(frame), self.baseline.names).shape[0])
        else:
            values = np.ones(len(dose))
        if not np.all(np.isfinite(values)) or (self.weights and np.any(values < 0)):
            raise DataError(
                "continuous MSM replay needs finite design and nonnegative finite weights"
            )
        # MSMSet applies the current observed-dose support mask in place. Do not let
        # that mutate a callback-owned array or a later cell's raw weights.
        return values.copy()


def _same_items(left: Any, right: Any) -> bool:
    """Compare policy declarations without invoking arbitrary callback equality."""
    left_items, right_items = tuple(left), tuple(right)
    return len(left_items) == len(right_items) and all(
        a is b for a, b in zip(left_items, right_items, strict=True)
    )


def _checked_regimes(state: Any, data: CausalData) -> RegimeSet:
    if type(state) is not RegimeSet:
        raise DataError("the fit lost its cached regime densities")
    checked = replace(state)
    check_regime_density(
        checked.values,
        label="cached regime densities",
        shape=(data.n, data.n_arms, len(checked.names)),
    )
    return checked


def _freeze_regimes(result: Any, key: Any, typed: Any, functional: Any) -> tuple[Any, str]:
    data, estimator = result.data, result.estimator
    declarations = as_interventions(functional.interventions)
    if (
        not declarations
        or not _same_items(typed.regimens, functional.interventions)
        or len(estimator.interventions) != len(declarations)
        or any(
            not (a is b or (type(a) is Static and type(b) is Static and a == b))
            for a, b in zip(estimator.interventions, declarations, strict=True)
        )
        or not all(_regime_item(item) for item in declarations)
        or typed.reference != functional.reference
        or typed.horizons is not None
    ):
        raise DataError("regime declarations disagree")
    # ``RegimeSet.evaluate`` checks the source declarations before any density runs, so a regime
    # modified to carry no declaration refuses at replay as it would at the fit. A frozen regime
    # holds fixed arrays and carries the ``density_kind`` of its source, and the refit checks it
    # again.
    expected = _checked_regimes(
        RegimeSet.evaluate(declarations, data, reference=functional.reference), data
    )
    for nuisance in result.nuisances:
        state = _checked_regimes(nuisance.regimes, data)
        if (
            state.names != expected.names
            or state.reference != expected.reference
            or not np.array_equal(state.values, expected.values)
            or nuisance.msm is not None
        ):
            raise DataError("declared regime densities disagree with a stored cross-fitting draw")
    reference = expected.names[int(expected.reference)]
    if (
        result.config.reference_arm != expected.reference
        or key.value not in expected.names
        or key.reference != (reference if key.estimand == "ate_regime" else None)
        or (key.estimand == "ate_regime" and key.value == reference)
    ):
        raise DataError("regime labels or reference disagree")
    alias = parameter_name(key.estimand, arm=key.value, versus=key.reference)
    replay: TMLE = copy.copy(estimator)
    baseline = _BaselineRows.from_data(data)
    replay.interventions = tuple(
        _FrozenRegime(
            name,
            expected.values[:, :, index].copy(),
            baseline,
            density_kind=declarations[index].density_kind,
        )
        for index, name in enumerate(expected.names)
    )
    return replay, alias


def _freeze_msm(result: Any, key: Any, typed: Any, functional: Any) -> tuple[Any, str]:
    data, estimator = result.data, result.estimator
    model = functional.msm
    if (
        type(model) is not MSM
        or typed.model is not model
        or estimator.msm is not model
        or model.link not in LINKS
        or bool(model.doses) != data.is_continuous_treatment
        or typed.regimens is not None
        or typed.horizons is not None
        or functional.reference is not None
        or key.value is not None
        or key.reference is not None
        or key.term not in model.terms
    ):
        raise DataError("MSM declarations disagree")
    # ``MSMSet.evaluate`` checks the source model before it runs the user's design or
    # weight, so a model modified to carry no declaration refuses at replay as it would at
    # the fit.
    expected = MSMSet.evaluate(model, data, density_bins=estimator.density_bins)
    for nuisance in result.nuisances:
        state = nuisance.msm
        if type(state) is not MSMSet:
            raise DataError("the fit lost its cached MSM design")
        # Re-run the array validation and rank guard without evaluating user functions.
        checked = replace(state)
        if (
            checked.terms != expected.terms
            or checked.arms != expected.arms
            or checked.link != expected.link
            or checked.dose_values != expected.dose_values
            or checked.n_coarse != expected.n_coarse
            or (checked.fine_weights is None) != (expected.fine_weights is None)
            or (
                checked.fine_weights is not None
                and expected.fine_weights is not None
                and not np.array_equal(checked.fine_weights, expected.fine_weights)
            )
            or any(
                not np.array_equal(getattr(checked, field), getattr(expected, field))
                for field in (
                    "design",
                    "weights",
                    "clever_weights",
                    "observed_design",
                    "observed_weights",
                )
            )
            or nuisance.regimes is not None
        ):
            raise DataError("declared MSM arrays disagree with a stored cross-fitting draw")
    replay: TMLE = copy.copy(estimator)
    baseline = _BaselineRows.from_data(data)
    # The frozen arrays are a fixed function of the row, so a uniform weight replays as a
    # known one.  A callable weight keeps its own declaration.  The ``replace`` calls below
    # are a backstop to the check in ``MSMSet.evaluate`` above: they pass the source
    # declarations, never a literal "known" for a callable, so ``replace`` still refuses an
    # undeclared model if that check is removed (mutation M3).
    weights_kind = "known" if model.weights is None else model.weights_kind
    # The design carries its declaration the same way, never a literal "known".  The frozen
    # arrays replace the exact type by which ``_design_kind`` reads an ``MSM.linear`` design
    # as known, so the rule is applied to the source model here.
    design_kind = _design_kind(model)
    if expected.continuous:
        replay.msm = replace(
            model,
            design=_FrozenDoseFunction(baseline, model.design),
            weights=_FrozenDoseFunction(baseline, model.weights, weights=True),
            weights_kind=weights_kind,
            design_kind=design_kind,
        )
    else:
        replay.msm = replace(
            model,
            design=_FrozenArmFunction(expected.design.copy(), baseline),
            weights=_FrozenArmFunction(expected.weights.copy(), baseline),
            weights_kind=weights_kind,
            design_kind=design_kind,
        )
    return replay, parameter_name("msm", arm=key.term)


def validate_fixed_replay(result: Any, estimand: str, key: Any) -> Any:
    """Return a copied estimator with validated fixed baseline-policy arrays."""
    identified = result.identified_effect
    functional, typed = identified.functional, identified.estimand
    axis = fixed_key_axis(key)
    error = "simulated_confounding found inconsistent fixed-policy parameter metadata"
    if axis is None or type(typed) is not _FIXED_TARGET_TYPES[key.estimand]:
        raise CapabilityError(error, reason=RefusalReason.INVALID_DECLARATION)
    # Preserve the declaration-specific refusal before the central provenance matcher.
    # Both are metadata-only checks: no policy callback, latent draw, or refit runs here.
    if axis == "regime" and (
        not _same_items(getattr(typed, "regimens", ()), functional.interventions)
        or getattr(typed, "reference", None) != functional.reference
    ):
        raise CapabilityError(
            f"{error}: regime declarations disagree", reason=RefusalReason.INVALID_DECLARATION
        )
    if axis == "msm" and getattr(typed, "model", None) is not functional.msm:
        raise CapabilityError(
            f"{error}: MSM declarations disagree", reason=RefusalReason.INVALID_DECLARATION
        )
    registered = check_registered_target(result, key, axis, error)
    check_replay_declaration(result, key, error)
    check_only_declared_axis(
        result,
        key,
        axis,
        Refusal(
            RefusalReason.IMPLEMENTATION_GAP,
            "simulated_confounding cannot replay this fixed-policy composition; "
            "only a point-treatment fixed regime or MSM without longitudinal, "
            "intermediate, shift, incremental, or other counterfactual axes is supported.",
            alternative=(
                "Fit the fixed regime or the MSM alone, with no other counterfactual "
                "keyword, intermediate= or horizons=, and call simulated_confounding on it."
            ),
            roadmap="X66",
        ),
    )
    study = point_study_or_refuse(result, error)
    if (
        functional.outcome != study.design.outcome
        or functional.treatment != study.design.treatment
        or functional.adjustment != tuple(study.design.adjustment)
    ):
        raise CapabilityError(error, reason=RefusalReason.INVALID_DECLARATION)
    try:
        replay, alias = (
            _freeze_msm(result, key, typed, functional)
            if axis == "msm"
            else _freeze_regimes(result, key, typed, functional)
        )
    except DataError as cause:
        raise CapabilityError(
            f"{error}: {cause.refusal.condition}",
            reason=cause.refusal.reason,
            alternative=cause.refusal.alternative,
            roadmap=cause.refusal.roadmap,
        ) from cause
    check_alias(result, estimand, key, alias, error)
    estimate = result.estimates[estimand]
    if estimate.scale != registered.scale or estimate.inference_value != estimate.psi:
        raise CapabilityError(error, reason=RefusalReason.INVALID_DECLARATION)
    return replay
