r"""The reference of the placebo of a learned-rule fit at a level of the intermediate.

The placebo permutes the treatment :math:`A` among the units and keeps :math:`(W, Z, Y)`. On
that law :math:`A` is independent of :math:`(W, Z, Y)`, so for every arm :math:`a`
:math:`E(Y \mid A = a, Z = z, W) = E(Y \mid Z = z, W) =: Q_z(W)`, and the value of every rule at
level :math:`z`, learned or known, is

.. math::

    \theta_z = E_W Q_z(W),

inside baseline stratum :math:`s` it is :math:`E[Q_z(W) \mid S = s]`, and with weights it is the
weighted-population value. It equals the outcome mean only when :math:`Z` carries no
information on :math:`Y` given :math:`W`. :math:`\theta_z` is the treatment-specific mean of
:math:`Y` with :math:`Z` as the treatment and :math:`W` as the adjustment set, so its efficient
influence function is that of the arm mean on the derived design :math:`(W, Z, Y)`, and the
reference is the shipped TMLE of ``ey`` on that design, under the fit's own learners, folds,
seed, report, bounds, weights, clusters and strata (:func:`level_reference`). It does not
involve :math:`A`, so it is fitted once per call and is constant across permutations.

A placebo draw and the reference are asymptotically linear on the same rows with the same
first-order term under the placebo law, up to the term that averages to zero over
permutations, so the draws' mean differs from the reference by the Monte Carlo term and
second-order remainders. That is a design argument, not a calibration result: the reading
names no reference law for its ``t`` and stays descriptive.
"""

from __future__ import annotations

import copy
from typing import Any

import numpy as np

from .._refusal import Refusal
from ..data import CausalData
from ..data.causal_data import arm_share
from ..estimators._strata import absent_arm_error
from ..exceptions import CapabilityError, DataError
from ..learners.crossfit import _FitSplits
from ..targets.base import parameter_name, stratum_alias

__all__ = [
    "is_level_placebo",
    "level_reference",
    "level_reference_data",
    "level_reference_estimator",
    "level_reference_options",
    "level_reference_refusal",
]


def is_level_placebo(result: Any, estimand: str) -> bool:
    """Whether the placebo of ``estimand`` reads against the estimated level reference.

    Parameters
    ----------
    result : TMLEResult
        A fitted result.
    estimand : str
        The name the placebo reads.

    Returns
    -------
    bool
        ``True`` for a learned-rule level (the rule's value, a known-regime value beside it or
        a stratum alias) of a fit that holds an intermediate at a level.
    """
    from ..estimators.direct_effect import declares_intermediate
    from .refute import _is_learned_rule_level

    return bool(_is_learned_rule_level(result, estimand) and declares_intermediate(result))


def level_reference_options(result: Any) -> dict[str, Any]:
    """The refit options of the reference: the fit's seed, folds and repeat seeds.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit at a level of the intermediate.

    Returns
    -------
    dict
        ``random_state``, ``frozen_folds`` and ``frozen_seeds`` for
        :meth:`~cleverly.estimators.tmle.TMLE.refit` and its preview.
    """
    repeats = tuple(result._repeats)
    seeds = [repeat.seed for repeat in repeats]
    return {
        "random_state": result.estimator.random_state,
        "frozen_folds": _FitSplits(repeat.nuisance.folds for repeat in repeats),
        "frozen_seeds": None if any(seed is None for seed in seeds) else [int(s) for s in seeds],
    }


def level_reference_estimator(result: Any) -> Any:
    """The TMLE of the arm mean of the intermediate that :func:`level_reference` refits.

    A copy of ``result.estimator`` with no learned rule, no known regime and no natural
    course, the target ``ey``, the fit's intermediate learner as the treatment learner (the
    mechanism of ``Z`` given ``W``), and no intermediate learner. Every other setting is the
    fit's: the outcome learner (which now reads ``(Z, W)``), the folds, the report
    (``cv_evaluation``), the targeting scheme and the bounds. No band is built, because no
    reading uses it and it is drawn after the estimates from its own seed.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit at a level of the intermediate.

    Returns
    -------
    TMLE
        The derived estimator.
    """
    derived = copy.copy(result.estimator)
    derived.learned_rule = None
    derived.interventions = ()
    derived.natural_course = None
    derived.estimands = ("ey",)
    derived.reference = None
    derived.treatment_learner = result.estimator.intermediate_learner
    derived.intermediate_learner = None
    derived.simultaneous = False
    derived._exempt_fold_floor = True  # the fit's own splits
    return derived


def level_reference_data(result: Any) -> CausalData:
    """The derived design ``(W, Z, Y)`` with the intermediate as the treatment.

    Built from scratch, so it carries the intermediate's name and its 0/1 codes and nothing
    of the treatment: no levels, no known mechanism, no treatment-covariate restriction and no
    intermediate. The covariates, the outcome and its family, the weights and their kind,
    the clusters and the strata are the fit's. The strata pass as the fit's level rows, so
    the same rows in the same order give the fit's codes and labels.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit at a level of the intermediate.

    Returns
    -------
    CausalData
        The derived design.

    Raises
    ------
    DataError
        When the build refuses the derived arrays. The fit's own data passed every check the
        build makes, so this is defensive.
    """
    data = result.data
    strata = None
    if data.has_strata:
        strata = np.array(
            [data.strata_levels[int(code)] for code in np.asarray(data.strata)], dtype=object
        )
    derived = CausalData.from_arrays(
        data.outcome,
        np.asarray(data.intermediate, dtype=float),
        data.covariates,
        covariate_names=list(data.covariate_names),
        weights=data.weights,
        weights_type=data.weight_spec.kind,
        weights_estimated=data.weight_spec.estimated,
        id=data.cluster,
        family=data.family,
        outcome_name=data.outcome_name,
        treatment_name=data.intermediate_name or "Z",
        strata=strata,
        strata_names=data.strata_names if data.has_strata else None,
    )
    if data.has_strata and not np.array_equal(np.asarray(derived.strata), np.asarray(data.strata)):
        raise AssertionError("the derived design re-encoded the fit's baseline strata")
    return derived


def _condition(estimand: str, z: float, inner: str) -> str:
    return (
        f"the placebo of {estimand!r} reads its refits against the value of every rule at "
        f"Z = {z:g} under the placebo law, E_W E(Y | Z = z, W), which a TMLE with the "
        f"intermediate as the treatment estimates, and that fit refuses: {inner}"
    )


def _wrapped(result: Any, estimand: str, inner: Refusal) -> Refusal:
    """R3: the inner refusal of the reference, stated for the placebo of ``estimand``."""
    stability = (
        f"The stability tests run on this fit: refute(result, estimand={estimand!r}, "
        "tests=('random_common_cause', 'subset'))."
    )
    alternative = f"{inner.alternative} {stability}" if inner.alternative else stability
    return Refusal(
        inner.reason,
        _condition(estimand, float(result.intermediate_value), inner.condition),
        alternative=alternative,
        roadmap=inner.roadmap,
    )


def _absent_level(result: Any, derived: CausalData) -> DataError | None:
    """The stratum with no positive weight at a level of ``Z``, as the stratum targeting reads it.

    The stratified ``ey`` fit targets every arm of its treatment in every stratum, so on the
    derived design every stratum needs both levels of ``Z``.
    """
    data = result.data
    if not data.has_strata:
        return None
    levels = (0.0, 1.0)
    intermediate = np.asarray(data.intermediate, dtype=float)
    for code in range(data.n_strata):
        mask = np.asarray(data.strata) == code
        fractions = np.array(
            [arm_share(intermediate, data.weights, level, mask=mask) for level in levels]
        )
        if np.any(fractions <= 0.0):
            return absent_arm_error(derived, levels, fractions, code, "ey")
    return None


def level_reference_refusal(
    result: Any, estimand: str, *, data_check: bool = True
) -> Refusal | None:
    """R3: why the reference of the placebo at a level cannot be built or fitted, or ``None``.

    Three sources, read in order, none of which fits a model. The data check: on a stratified
    fit, a stratum with no positive weight at one level of ``Z``, which the derived fit's
    stratum targeting would refuse after its nuisance fits. The build of the derived design
    (:func:`level_reference_data`), which checks only what the fit's own data passed, so it is
    defensive. The derived estimator's refit preflight
    (:meth:`~cleverly.estimators.tmle.TMLE._refit_configuration_refusal`); no configuration that
    the level fit admits is known to fail it, so it is defensive too. The reason, the roadmap
    item and the remedy are the inner refusal's.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit at a level of the intermediate.
    estimand : str
        The level the placebo reads.
    data_check : bool, default=True
        Whether to read the data check. The ``refute`` capability row reads configuration only,
        as for every data refusal, so the request rule passes ``False``; the call reads it
        before any permutation.

    Returns
    -------
    Refusal or None
        The refusal, or ``None`` when the reference can be fitted.
    """
    try:
        derived = level_reference_data(result)
    except (DataError, CapabilityError) as error:
        return _wrapped(result, estimand, error.refusal)
    if data_check:
        absent = _absent_level(result, derived)
        if absent is not None:
            return _wrapped(result, estimand, absent.refusal)
    preflight = level_reference_estimator(result)._refit_configuration_refusal(derived)
    if preflight is not None:
        return _wrapped(result, estimand, preflight)
    return None


def _stratum_code(result: Any, estimand: str) -> int | None:
    from .refute import _learned_rule_stratum

    return _learned_rule_stratum(result, estimand)


def level_reference(result: Any, estimand: str) -> float:
    """The estimated value of every rule at the fit's level under the placebo law.

    The TMLE of ``ey`` at the fit's level code on :func:`level_reference_data`, refitted
    with :func:`level_reference_estimator` under the fit's seed, with the folds and the seed of
    every stored split, so its fold noise is the fit's. A stratum alias of the fit reads the
    stratum alias of its own stratum code. With several splits it is the mean of the split
    estimates, as the learned-rule fit combines them. Every read is by code.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit at a level of the intermediate.
    estimand : str
        The level the placebo reads: the learned-rule value, a known-regime value beside it, or
        a stratum alias of either.

    Returns
    -------
    float
        The reference.
    """
    derived = level_reference_data(result)
    estimator = level_reference_estimator(result)
    refitted = estimator.refit(derived, **level_reference_options(result))
    alias = parameter_name("ey", arm=derived.arm_label(float(result.intermediate_value)))
    code = _stratum_code(result, estimand)
    if code is not None:
        alias = stratum_alias(alias, derived.stratum_label(code))
    if alias not in refitted.estimates:
        raise AssertionError(f"the reference fit reports no {alias!r}")
    split_values = [repeat.psi[alias] for repeat in refitted._repeats if alias in repeat.psi]
    if len(split_values) == len(refitted._repeats) and split_values:
        return float(np.mean(split_values))
    return float(refitted.estimates[alias].psi)
