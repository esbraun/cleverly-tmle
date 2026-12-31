r"""A modified treatment policy fitted on each fold's training rows (X75 part (e)).

A :class:`FittedPolicy` is a fitting step, ``fit(frame) -> policy``, in place of a policy.  The
fit calls it once per outer fold on that fold's training rows and evaluates fold :math:`v`'s
held-out rows under fold :math:`v`'s returned policy.  A cluster-jackknife refit
(``cluster_variance="jackknife"``) keeps each fold's policy and does not call it again.  The
parameter is the fold average

.. math::

    \psi_n = \frac{1}{V} \sum_{v=1}^{V} \Phi(P_0, d_{n,v}),

the average over folds of the means under each fold's fitted policy :math:`d_{n,v}`, as for a
data-tuned cap with ``target="fold_average"`` (:mod:`cleverly.interventions.tuning`).  Hubbard,
Kherad-Pajouh and van der Laan (2016), Section 2 and Theorem 1, let the parameter-generating
step depend arbitrarily on the training rows, the outcome included, and give the fold-average
variance :math:`(1/V) \sum_v \sigma_v^2` under two conditions:

1. each fold's estimator is asymptotically linear for its fixed policy given the training
   rows, the conditions of the policy class's own fit (for a modified treatment policy, the
   bounded density ratio of Díaz et al. (2023) Theorem 3);
2. each fold's curve converges in :math:`L_2(P_0)` to a limit, which may depend on the split.

Condition 2 asks the fitted policy to settle as :math:`n` grows.  A choice among finitely many
policies settles when the best value is unique; at a tie it flips from draw to draw and the
condition fails.  No check can see this.

``fit`` reads the training rows only.  The returned policy must not close over the held-out
rows.  No code can inspect a closure, so this is the declaration a :class:`FittedPolicy`
makes, as ``policy_kind`` is for a :class:`~cleverly.interventions.ModifiedPolicy`.  The
population target would need the pathwise derivative of ``fit``, which a callable does not
declare, so it is refused.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, cast

from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from .tuning import TARGET_MEANING, TARGETS, is_tuner

__all__ = [
    "FITTED_ONE_FOLD",
    "FittedPolicy",
    "fit_policy",
    "fitted_target_refusal",
    "population_fitted_refusal",
]


@dataclass(frozen=True)
class FittedPolicy:
    """A policy fitted on each outer fold's training rows, with the fold-average target.

    Parameters
    ----------
    name : str
        The report label.
    fit : callable
        ``fit(frame) -> policy``.  At a point treatment ``frame`` holds the training rows'
        covariates, treatment and outcome, in the backend of the data (the encoded columns of
        :meth:`~cleverly.data.CausalData.to_frame`).  At a longitudinal node it holds the
        training rows at risk at the node: the node's policy frame, the node's dose under the
        treatment's column name, and the outcome columns.  It returns a fixed known policy:
        :class:`~cleverly.interventions.Shift` or :class:`~cleverly.interventions.Scale` with
        a numeric cap, :class:`~cleverly.interventions.Piecewise`,
        :class:`~cleverly.interventions.ModifiedPolicy` with ``policy_kind="known"``,
        :class:`~cleverly.interventions.JointPolicy`, or
        :class:`~cleverly.interventions.RiskRatioTilt`.
    target : {"fold_average"} or None
        The parameter, a declaration as for a data-tuned cap.  ``"fold_average"`` is the
        average over folds of the means under each fold's fitted policy.  ``None`` is refused
        when an estimator takes the policy, and ``"population"`` at construction.

    Raises
    ------
    DataError
        If ``name`` is not a non-empty string, ``fit`` is not callable, or ``target`` is not
        a declared target.
    CapabilityError
        If ``target="population"``: a callable declares no pathwise derivative of its
        fitting rule.

    Examples
    --------
    A shift whose size is chosen on each fold's training rows:

    >>> from cleverly.interventions import FittedPolicy, Shift
    >>> def fit(frame):
    ...     return Shift(0.5 if frame["Y"].mean() > 0 else 1.0, cap=None)
    >>> FittedPolicy("chosen shift", fit=fit, target="fold_average").target
    'fold_average'
    """

    name: str
    fit: Callable[[Any], object]
    target: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise DataError(f"FittedPolicy needs a non-empty name; got {self.name!r}")
        if not callable(self.fit):
            raise DataError(
                f"policy {self.name!r}: fit must be a callable fit(frame) -> policy; got "
                f"{type(self.fit).__name__}"
            )
        target = self.target
        if target is not None and not (isinstance(target, str) and target in TARGETS):
            raise DataError(
                f"target must be 'fold_average' or None; got {target!r}. {TARGET_MEANING}"
            )
        if target == "population":
            raise CapabilityError.from_refusal(population_fitted_refusal(self.name))


def population_fitted_refusal(name: str) -> Refusal:
    """R75-1: the population target of a fitted policy.

    Parameters
    ----------
    name : str
        The policy's report label.

    Returns
    -------
    Refusal
        An :attr:`~cleverly.exceptions.RefusalReason.INFERENCE_GAP` record with no roadmap.
    """
    return Refusal(
        RefusalReason.INFERENCE_GAP,
        f"policy {name!r} is fitted by a callable, which declares no pathwise derivative of "
        "its fitting rule. The population target needs that derivative in the influence "
        "curve, and only the declared tuners have one here (a dose quantile, or "
        "LinearQuantileRegression with its estimating equation).",
        alternative=(
            "Declare target='fold_average', which estimates the average over folds of the "
            "means under each fold's fitted policy, or tune the cap with DoseQuantile or "
            "LinearQuantileRegression."
        ),
    )


def fitted_target_refusal(name: str) -> CapabilityError:
    """The R-e1 refusal of a fitted policy that declares no target.

    Parameters
    ----------
    name : str
        The policy's report label.

    Returns
    -------
    CapabilityError
        An :attr:`~cleverly.exceptions.RefusalReason.INVALID_DECLARATION` error.
    """
    return CapabilityError(
        f"policy {name!r}: a fitted policy reads the sample, so which parameter it estimates "
        "is a declaration. Declare target='fold_average', the average over folds of the means "
        "under each fold's policy, fitted on that fold's training rows",
        reason=RefusalReason.INVALID_DECLARATION,
    )


#: R-e4 for a fitted policy: the fold-average target on one fold.
FITTED_ONE_FOLD = (
    "a FittedPolicy fits each fold's policy on that fold's training rows and estimates its "
    "mean on the held-out rows, so it needs a cross-fitted fit with n_folds of at least 5"
)

#: R75-6: the fixed known policies a fit may return.
_RETURNED = (
    "Shift or Scale with a numeric cap, Piecewise, ModifiedPolicy(policy_kind='known'), "
    "JointPolicy or RiskRatioTilt"
)


def _fixed(policy: object) -> bool:
    """Whether a policy is a shipped known policy with no data-dependent part."""
    from .policy import (
        JointPolicy,
        ModifiedPolicy,
        Piecewise,
        RiskRatioTilt,
        Scale,
        Shift,
        joint_branches,
    )

    if isinstance(policy, (Shift, Scale)):
        return not is_tuner(policy.cap) and policy.target is None
    if isinstance(policy, Piecewise):
        return all(_fixed(mapping) for _, _, mapping in policy.pieces)
    if isinstance(policy, RiskRatioTilt):
        return True
    if isinstance(policy, ModifiedPolicy):
        return policy.policy_kind == "known"
    if isinstance(policy, JointPolicy):
        return policy.policy_kind == "known" and all(
            _fixed(component)
            for _, components in joint_branches(policy)
            for component in components.values()
        )
    return False


def fit_policy(fitted: FittedPolicy, frame: Any, fold: int) -> object:
    """Call a fitted policy's ``fit`` on one fold's training rows, and check what it returns.

    Parameters
    ----------
    fitted : FittedPolicy
        The declared fitted policy.
    frame : dataframe
        The fold's training rows.
    fold : int
        The fold, counted from one.

    Returns
    -------
    object
        The returned policy, named ``"<name> [fold <fold>]"``.

    Raises
    ------
    CapabilityError
        R75-6, if the returned policy is not a fixed known policy.
    """
    from ..learners._keeping import inside_learner
    from .policy import refuse_policy_declarations

    # The policy's own fits are part of the intervention, not nuisances: they keep nothing.
    with inside_learner():
        returned = fitted.fit(frame)
    if not _fixed(returned):
        raise CapabilityError(
            f"policy {fitted.name!r}: the fit of fold {fold} returned {returned!r}, which is "
            "not a known policy. A fitted policy's fit returns the policy each fold "
            f"evaluates, so it must return a fixed policy: {_RETURNED}",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    refuse_policy_declarations([returned])
    return replace(cast(Any, returned), name=f"{fitted.name} [fold {fold}]")
