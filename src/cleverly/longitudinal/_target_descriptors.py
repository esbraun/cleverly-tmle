"""What each plan of a longitudinal fit assigns through each visit, for the support check.

A support row declares the targets its studies measured
(:class:`~cleverly._support.MeasuredTarget`), and each target names its regimens by a
*descriptor*: what the plan does, read from the resolved plan and the data, never from its
label or from how it was declared. This module computes the descriptors of a fit. Only the
support label reads them, so :func:`~cleverly.interventions.policy.is_identity_policy` keeps
its own definition for its other readers.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Final

import numpy as np

from .._support import Descriptor, Target
from ..interventions.policy import (
    FittedPolicy,
    JointPolicy,
    ModifiedPolicy,
    RiskRatioTilt,
    is_identity_policy,
)

if TYPE_CHECKING:
    from .._typing import BoolArray
    from ..inference.influence import ParameterEstimate
    from .data import LongitudinalData
    from .estimator import LongitudinalConfig
    from .regimen import Plan
    from .separable import SeparablePlan

__all__ = [
    "UNRECOGNIZED",
    "fit_descriptors",
    "plan_descriptors",
    "reported_targets",
    "separable_descriptor",
]

#: The descriptor of a node no study target names, such as a mixed one. No declared target
#: can hold it (:class:`~cleverly._support.MeasuredTarget`), so it matches nothing.
UNRECOGNIZED: Final[str] = "unrecognized"


def _is_natural_declaration(policy: object) -> bool:
    """Whether a policy is the natural course by its declaration, all-identity pieces included."""
    if is_identity_policy(policy):
        return True
    if not isinstance(policy, ModifiedPolicy) or not policy.pieces:
        return False
    branches = policy.pieces.values() if isinstance(policy.pieces, Mapping) else (policy.pieces,)
    return all(piece.is_identity for branch in branches for piece in branch)


def _keeps_the_observed(plan: Plan, data: LongitudinalData, time: int, rows: BoolArray) -> bool:
    """Whether a modified policy assigns every row of ``rows`` its observed treatment."""
    targets = plan.carry_targets(time)
    if targets is not None:
        observed = data.node_values(time)[rows]
        return all(
            np.array_equal(np.asarray(branch, dtype=float).reshape(data.n, -1)[rows], observed)
            for branch in targets
        )
    maps = plan.mtp_assignments[time - 1] if plan.mtp_assignments else None
    if maps is None:
        return False
    codes = np.nan_to_num(data.node_codes(time), nan=0.0).astype(np.int64)
    index = np.arange(data.n)
    return all(np.array_equal(level[index, codes][rows], codes[rows]) for _, level in maps)


def _reads_a_risk_ratio_tilt(policy: object) -> bool:
    """Whether a policy is, or holds, a risk-ratio tilt that moves the treatment."""
    if isinstance(policy, JointPolicy):
        return any(_reads_a_risk_ratio_tilt(part) for part in policy.components.values())
    return isinstance(policy, RiskRatioTilt) and not is_identity_policy(policy)


def _tilt_descriptor(factors: Any) -> str:
    """The descriptor of an odds tilt, whose factors matter only up to a common multiple."""
    ratios = np.asarray(factors, dtype=float) / float(factors[0])
    if np.allclose(ratios, 1.0, rtol=1e-9, atol=0.0):
        return "natural"
    # Nine digits absorb the rounding of the division, so 0.3 against 0.1 reads as 3.
    return "x" + ",".join(f"{ratio:.9g}" for ratio in ratios[1:])


def _node_descriptor(
    plan: Plan, data: LongitudinalData, time: int, *, simulated_rules: bool
) -> str:
    """What decision node ``time`` of ``plan`` does to the rows still in the study there.

    A fixed dose reads ``"dose="`` and its value, which :func:`_combined` drops.
    """
    declared = getattr(plan.regimen, "plan", ())
    node = declared[time - 1] if len(declared) >= time else None
    if isinstance(node, FittedPolicy):
        # A fitted policy has the fold-average target only.
        return "fitted_fold_average"
    tunings = [tuning for tuning in plan.tuning if tuning.time == time]
    if tunings:
        if tunings[0].component is not None:
            return UNRECOGNIZED
        return "tuned_fold_average" if plan.fold_average else "tuned"
    # The others hold a filler code, which no regression and no weight reads.
    rows = data.uncensored_through(time - 1) & data.event_free_through(time - 1)
    if plan.is_tilt_node(time):
        return _tilt_descriptor(plan.tilt_factors(time))
    if plan.is_mtp_node(time):
        if _is_natural_declaration(node) or _keeps_the_observed(plan, data, time, rows):
            return "natural"
        if isinstance(node, RiskRatioTilt):
            return f"rr{node.delta:.9g}"
        return UNRECOGNIZED if _reads_a_risk_ratio_tilt(node) else "mtp"
    if plan.is_policy_node(time):
        return "stochastic"
    kind = data.node_kind(time)
    if kind == "mixed":
        return UNRECOGNIZED
    # A simulated history can take the branch that no observed row takes.
    rule = simulated_rules and callable(node)
    if kind == "continuous":
        doses = np.unique(plan.values[rows, time - 1])
        if doses.size == 0:
            return UNRECOGNIZED
        return "dose_rule" if rule or doses.size > 1 else f"dose={float(doses[0])!r}"
    if rule:
        return "rule"
    codes = np.unique(plan.values[rows, time - 1])
    if codes.size == 0:
        return UNRECOGNIZED
    return str(int(codes[0])) if codes.size == 1 else "rule"


def _combined(nodes: tuple[str, ...]) -> Descriptor:
    """One descriptor of a plan's nodes through a visit."""
    named = tuple("dose" if node.startswith("dose=") else node for node in nodes)
    if len(set(nodes)) == 1:
        return named[0]
    if "rule" in nodes and all(node == "rule" or node.isdigit() for node in nodes):
        return "rule"
    return named


def plan_descriptors(
    plan: Plan, data: LongitudinalData, *, simulated_rules: bool = False
) -> tuple[Descriptor, ...]:
    """What ``plan`` assigns through each visit.

    The target at visit ``t`` depends on the decisions through ``t`` only, so entry ``t - 1``
    reads decision nodes ``1`` to ``min(t, data.n_decisions)``. A held node stores the observed
    decision and is never read. At node ``k`` only the rows uncensored and event-free through
    ``k - 1`` are read.

    Parameters
    ----------
    plan : Plan
        The resolved plan, with its one-hot densities already collapsed to codes.
    data : LongitudinalData
        The panel the plan was resolved against.
    simulated_rules : bool, default False
        Whether the fit evaluates its rules on simulated histories, as the parametric g-formula
        does. A rule is then a rule whatever it assigns to the observed rows.

    Returns
    -------
    tuple of str or tuple of str
        One descriptor per visit. A node that assigns one code to every row reads as that dense
        code (``"0"``, ``"1"``) however it was declared, and one that assigns several as
        ``"rule"``. A drawn node reads as ``"natural"``, ``"stochastic"``, ``"mtp"`` or an odds
        tilt's factors divided by the first level's (``"x2"``), and a risk-ratio tilt as its
        delta (``"rr0.25"``). A policy with a tuned cap reads as ``"tuned"`` or
        ``"tuned_fold_average"``, by its target, and a fitted one as ``"fitted_fold_average"``.
        A continuous node reads as ``"dose"`` or ``"dose_rule"``, and a learned regimen as
        ``"learned"`` at every visit. Equal nodes collapse to one descriptor, codes and rules
        together read ``"rule"``, and any other mix, two different fixed doses included, is
        the tuple of its nodes.

    See Also
    --------
    cleverly._support.MeasuredTarget : The declaration these are compared with.
    """
    if getattr(plan.regimen, "learned", False) is True:
        return ("learned",) * data.n_times
    nodes = tuple(
        _node_descriptor(plan, data, time, simulated_rules=simulated_rules)
        for time in range(1, data.n_decisions + 1)
    )
    return tuple(_combined(nodes[:time]) for time in range(1, data.n_times + 1))


def separable_descriptor(plan: SeparablePlan) -> str:
    """The descriptor of a separable arm: the level per cause by position, and the first cause.

    Parameters
    ----------
    plan : SeparablePlan
        The resolved arm.

    Returns
    -------
    str
        For example ``"separable(1,0;first=1)"``.
    """
    # ``levels`` holds the first cause's level first; the descriptor follows the cause order.
    by_cause = plan.levels if plan.first == 0 else plan.levels[::-1]
    levels = ",".join(str(int(level)) for level in by_cause)
    return f"separable({levels};first={int(plan.first)})"


def fit_descriptors(
    plans: Iterable[Plan],
    separable: Iterable[SeparablePlan],
    data: LongitudinalData,
    *,
    simulated_rules: bool = False,
) -> dict[str, tuple[Descriptor, ...]]:
    """The descriptors of every regimen of a fit, by its label.

    Parameters
    ----------
    plans : iterable of Plan
        The resolved plans of one draw. Every draw of a repeated fit shares the assignment.
    separable : iterable of SeparablePlan
        The resolved separable arms, or none.
    data : LongitudinalData
        The analysis panel.
    simulated_rules : bool, default False
        As :func:`plan_descriptors` takes it.

    Returns
    -------
    dict of str to tuple
        One descriptor per visit for each label.
    """
    found = {
        plan.label: plan_descriptors(plan, data, simulated_rules=simulated_rules) for plan in plans
    }
    for arm in separable:
        found[arm.label] = (separable_descriptor(arm),) * data.n_times
    return found


def _regimen_roles(
    labels: Iterable[str], reference: str | None
) -> dict[tuple[str, str], tuple[str, ...]]:
    """Index the declared sides by scale and the text recorded in the parameter index."""
    roles: dict[tuple[str, str], tuple[str, ...]] = {}
    for label in labels:
        roles["level", label] = (label,)
        if reference is not None and label != reference:
            roles["difference", f"{label} vs {reference}"] = (label, reference)
    return roles


def reported_targets(
    estimates: Mapping[str, ParameterEstimate],
    index: Mapping[str, tuple[str, str | None, int]] | None,
    plans: Iterable[Plan],
    config: LongitudinalConfig,
    data: LongitudinalData,
) -> dict[str, Target]:
    """What each indexed estimate of a fit estimates, in the terms a support row declares.

    The names are read through the parameter index that composed them and never parsed.

    Parameters
    ----------
    estimates : mapping of str to ParameterEstimate
        The report.
    index : mapping of str to tuple, or None
        ``name -> (regimen, cause, visit)``, with ``"<regimen> vs <reference>"`` for a
        contrast. ``None`` on a working-model fit, whose parameters no row declares.
    plans : iterable of Plan
        The resolved plans of one draw.
    config : LongitudinalConfig
        The fit's record, read for the estimator, the reference and the separable arms.
    data : LongitudinalData
        The analysis panel.

    Returns
    -------
    dict of str to Target
        The target of each estimate in ``index``. A name outside it has none.
    """
    if not index:
        return {}
    found = fit_descriptors(
        plans,
        config.separable,
        data,
        simulated_rules=config.estimator == "parametric_gformula",
    )
    roles = _regimen_roles(found, config.reference)
    causes = data.cause_labels
    targets: dict[str, Target] = {}
    for name, (label, cause, visit) in index.items():
        if name not in estimates:
            continue
        at = int(visit) - 1
        position = 0 if cause is None else causes.index(cause)
        sides = roles[estimates[name].scale, label]
        regimens = tuple(found[side][at] for side in sides)
        targets[name] = Target(
            "level" if len(regimens) == 1 else "difference", regimens, int(visit), position
        )
    return targets
