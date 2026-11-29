r"""The learned-rule pieces of the omitted-variable bound (X11 parts (n) and (n2)).

With every fold rule of every split held fixed, each report of a learned-rule fit is a linear
functional of the outcome regression, so the bound of
:mod:`cleverly.sensitivity.omitted_variable` applies with the representer of that functional.
This module builds the pieces that differ from a known regime's bound.

* :func:`combined_rule_regimes`: the stochastic regime
  :math:`g^\star(a \mid w) = \sum_v \omega_v 1\{a = d_v(w)\}` of one split, with the fold
  weights :math:`\omega_v` of the split's report (``1/V`` fold-evaluated, :math:`W_v/W`
  stacked), over every arm.
* :func:`split_mean_regimes`: the regime :math:`\bar g^\star = R^{-1}\sum_r g^\star_r` of the
  mean over ``R`` splits, the representer :math:`\bar g^\star / g` of the reported mean.
* :func:`vertex_moments`: the largest second moment over regimes at each row, for the upper
  side of the bound of the value of the optimal rule, in each setting of
  ``docs/technical-reference/validation-methods.md`` ("The bound of the value of the optimal
  rule"), with the regime at which it is attained.

The natural course beside a learned rule sits outside the regime set, so a contrast with it
is named by :data:`NATURAL_COURSE_CODE` in place of a regime code.  Its functional is
:math:`E\sum_a g^\star(a \mid W)\bar Q(a, W) - E[\bar Q(A, W)]`, with representer
:math:`g^\star / g - 1`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from .._typing import FloatArray
from ..interventions.base import RegimeSet
from ..interventions.learned import fold_rules

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators._nuisance import NuisanceEstimates

__all__ = [
    "NATURAL_COURSE_CODE",
    "combined_rule_regimes",
    "fold_weights",
    "split_mean_regimes",
    "vertex_moments",
]

#: The code a bound parameter uses for the natural course beside a learned rule.  The natural
#: course is not a column of the regime set, and every regime code is at least 0.
NATURAL_COURSE_CODE = -1.0


def fold_weights(result: Any, split: int) -> tuple[float, ...]:
    """The fold weights of split ``split`` of a learned-rule fit, in its report.

    Parameters
    ----------
    result : TMLEResult
        A learned-rule fit.
    split : int
        The index of the split, as in ``result.repeats``.

    Returns
    -------
    tuple of float
        :attr:`~cleverly.interventions.learned.LearnedRuleSplit.fold_weights`, or ``1/V`` for
        each fold of a fit that carries no learned-rule record.
    """
    record = getattr(result, "extra", {}).get("learned_rule")
    splits = getattr(record, "splits", None)
    if splits:
        return tuple(splits[split].fold_weights)
    n_folds = int(result.repeats[split].nuisance.folds.n_folds)
    return tuple(1.0 / n_folds for _ in range(n_folds))


def combined_rule_regimes(nuisance: NuisanceEstimates, weights: Sequence[float]) -> RegimeSet:
    r"""The stochastic regime that averages the fold rules of one learned-rule split.

    With the rules :math:`d_1, \dots, d_V` held fixed, the split's value is
    :math:`\theta(\bar Q) = \sum_v \omega_v E[\bar Q(d_v(W), W)]`, the regime functional of
    :math:`g^\star(a \mid w) = \sum_v \omega_v 1\{a = d_v(w)\}`, with the weights of the
    report: ``1/V`` under the fold-evaluated report and the fold's share :math:`W_v / W` of
    the weight mass under the stacked report.  Its Riesz representer is :math:`g^\star / g`.
    The density reads every fold's rule at every row and every arm code
    (:func:`~cleverly.interventions.learned.fold_rules`), which also checks that each row's
    entry at its own fold is its realized rule.  It is not the realized one-hot rule, whose
    representer :math:`1\{A = d_{v(i)}(W_i)\} / g` belongs to no functional of
    :math:`\bar Q` alone.

    Parameters
    ----------
    nuisance : NuisanceEstimates
        The nuisances of the split, whose regime set the fit built.
    weights : sequence of float
        :math:`\omega_v` for each fold, in the order of ``nuisance.folds``.

    Returns
    -------
    RegimeSet
        The regime set with column 0 replaced by :math:`g^\star`.  Known regimes declared
        beside the rule keep their own columns.
    """
    regimes = nuisance.regimes
    rules = fold_rules(nuisance)
    assert regimes is not None and rules is not None
    omega = np.asarray(weights, dtype=float)
    if omega.shape != (rules.shape[1],):
        raise RuntimeError(
            f"the split has {rules.shape[1]} fold rules and {omega.size} fold weights. "
            "This is a defect in cleverly; report it."
        )
    values = np.array(regimes.values, dtype=float)
    for arm in range(values.shape[1]):
        values[:, arm, 0] = (rules == arm).astype(float) @ omega
    return RegimeSet(regimes.names, values, regimes.reference)


def split_mean_regimes(
    nuisances: Sequence[NuisanceEstimates], weights: Sequence[Sequence[float]]
) -> RegimeSet:
    r"""The regime :math:`\bar g^\star = R^{-1}\sum_r g^\star_r` of the mean over splits.

    The mean of ``R`` split values is :math:`R^{-1}\sum_r \theta_r(\bar Q)`, linear in
    :math:`\bar Q`, so its representer is :math:`\bar g^\star / g`, which under the
    fold-evaluated report is :math:`(RV)^{-1}\sum_{r,v} 1\{a = d_{rv}\} / g`.

    Parameters
    ----------
    nuisances : sequence of NuisanceEstimates
        The nuisances of every split.
    weights : sequence of sequence of float
        Each split's fold weights.

    Returns
    -------
    RegimeSet
        The first split's regime set with column 0 replaced by :math:`\bar g^\star`.  The
        known regimes' columns are functions of ``W`` alone, so every split holds the same.
    """
    combined = [
        combined_rule_regimes(nuisance, omega)
        for nuisance, omega in zip(nuisances, weights, strict=True)
    ]
    values = np.array(combined[0].values, dtype=float)
    values[:, :, 0] = np.mean([np.asarray(item.values)[:, :, 0] for item in combined], axis=0)
    first = combined[0]
    return RegimeSet(first.names, values, first.reference)


def vertex_moments(
    inverse: FloatArray, comparator: FloatArray | None, natural: bool
) -> tuple[FloatArray, FloatArray]:
    r"""The largest second moment over regimes at each row, and the regime attaining it.

    ``inverse[i, a]`` is the setting's second moment per unit density at arm ``a``: the
    counterfactual block :math:`1/g(a \mid W)` of a value, and :math:`1/(g(a)q(z \mid a, W))`
    at level ``z`` of an intermediate.  The second moment of a regime :math:`\pi` at a row is
    :math:`\sum_a (\pi(a) - K(a))^2 c_a`, which is convex in :math:`\pi`, so its supremum
    over the simplex is attained at a vertex:

    * a value (``comparator`` ``None``, ``natural`` ``False``): :math:`\max_a c_a`;
    * a contrast with a known regime :math:`K`:
      :math:`\sum_a K(a)^2 c_a + \max_b (1 - 2K(b)) c_b`;
    * a contrast with the natural course: :math:`\max_a c_a - 1`, read over deterministic
      rules, which is where the long-optimal rule lies.

    Ties go to the lowest arm code, and the value does not depend on the choice.

    Parameters
    ----------
    inverse : ndarray
        ``(n, K)`` per-arm second moments :math:`c_a`.
    comparator : ndarray or None
        ``(n, K)`` density :math:`K(a \mid W)` of a known comparator, or ``None``.
    natural : bool
        Whether the comparator is the natural course.

    Returns
    -------
    tuple of ndarray
        ``(n,)`` the row's largest second moment, and ``(n, K)`` the one-hot vertex regime.
    """
    c = np.asarray(inverse, dtype=float)
    if comparator is None:
        score = c
        base = np.full(c.shape[0], -1.0 if natural else 0.0)
    else:
        k = np.asarray(comparator, dtype=float)
        score = (1.0 - 2.0 * k) * c
        base = np.sum(k**2 * c, axis=1)
    vertex = np.argmax(score, axis=1)
    rows = np.arange(c.shape[0])
    density = np.zeros_like(c)
    density[rows, vertex] = 1.0
    return base + score[rows, vertex], density
