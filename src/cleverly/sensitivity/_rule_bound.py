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
* :func:`fold_norm_scale`: the scale :math:`\bar\nu = \sum_v \omega_v \hat\nu_v` of the
  limits of a cross-fitted learned-rule bound, with its curve.
* :func:`majorant_weights`: the arm weights :math:`\kappa_a` and the offset :math:`k_0` of the
  doubly robust majorant :math:`M_K \ge \nu^2_{\sup}`, which the upper limit of the optimal
  value reads under an estimated mechanism.

The natural course beside a learned rule sits outside the regime set, so a contrast with it
is named by :data:`NATURAL_COURSE_CODE` in place of a regime code.  Its functional is
:math:`E\sum_a g^\star(a \mid W)\bar Q(a, W) - E[\bar Q(A, W)]`, with representer
:math:`g^\star / g - 1`.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .._typing import FloatArray
from ..interventions.base import RegimeSet
from ..interventions.learned import fold_rules

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators._nuisance import NuisanceEstimates

__all__ = [
    "FOLD_DISAGREEMENT_MIN",
    "FOLD_T_MIN",
    "NATURAL_COURSE_CODE",
    "c6nu_failure",
    "combined_rule_regimes",
    "disagreement_counts",
    "fold_norm_precision",
    "fold_norm_scale",
    "fold_weights",
    "majorant_weights",
    "split_mean_regimes",
    "vertex_moments",
]

#: The code a bound parameter uses for the natural course beside a learned rule.  The natural
#: course is not a column of the regime set, and every regime code is at least 0.
NATURAL_COURSE_CODE = -1.0

#: The smallest effective number of units of fold ``v``'s validation rows that carry the fold
#: norm, for the fold norm to be read (condition C6nu, a necessary floor).
#:
#: A contrast's fold norm :math:`\nu_v^2` is carried by the rows where :math:`m(O, \alpha_v)
#: \ne 0`: for a known comparator the rows where :math:`d_v` and the comparator differ, for the
#: natural course the rows whose received arm differs from the rule (the score is not zero on
#: the others, but its mean is driven by these), and for a value every row of the parameter's
#: population.  The delta method on :math:`\sqrt{\hat\nu_v^2}` keeps a bounded standard error
#: as that share shrinks; what fails is the normal approximation of a mean carried by few
#: units.  So C6nu first reads the Kish effective count :math:`(\sum W)^2 / \sum W^2` of those
#: units, rows or, on a clustered fit, cluster totals of the rows' weights.  Below 10 no
#: normal limit of the fold mean is credible whatever the propensities.  Above it the
#: operative check is :data:`FOLD_T_MIN`, because heterogeneous propensities make the scores
#: heavy-tailed and 10 units give a t-ratio near 3 only at :math:`g = 1/2`.
FOLD_DISAGREEMENT_MIN = 10.0

#: The smallest t-ratio :math:`\hat\nu_v^2 / \widehat{\rm se}_v` of each fold's doubly robust
#: norm for the fold-norm scale to be read (condition C6nu), and the depth below 0 in standard
#: errors past which a negative fold estimate is read as a mechanism fit, not sampling noise.
#:
#: Both limits of the bound move outward as :math:`\bar\nu` grows, so each needs an upper
#: limit for :math:`\nu_v`.  The delta-method upper limit :math:`\hat\nu_v + z\,\widehat{\rm
#: se}_v / (2\hat\nu_v)` is the tangent line of the concave square root, so it is at least
#: :math:`\sqrt{\hat\nu_v^2 + z\,\widehat{\rm se}_v}` and covers whenever the normal limit for
#: :math:`\nu_v^2` covers; a small :math:`\hat\nu_v` widens the limit and does not invalidate
#: it.  The cutoff therefore guards the normal approximation of a heavy-tailed fold mean and
#: keeps the :math:`1/(2\hat\nu_v)` width finite.  At 2 the normal approximation puts about 2%
#: of its mass below 0.  A stricter 3 would refuse the value limits of most fits of a few
#: hundred rows over five folds: on the package's fixtures the smallest fold t-ratio of a fit
#: runs from about 1 to 8, and lies between 2.3 and 2.8 on the 203-row value fits.
FOLD_T_MIN = 2.0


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


def _cluster_codes(clusters: Any, n: int) -> NDArray[np.intp]:
    """Integer codes of each row's cluster, or of each row alone when ``clusters`` is ``None``."""
    if clusters is None:
        return np.arange(n, dtype=np.intp)
    codes = np.unique(np.asarray(clusters), return_inverse=True)[1]
    return np.asarray(codes, dtype=np.intp).reshape(-1)


def disagreement_counts(
    informative: Sequence[FloatArray],
    tests: Sequence[Any],
    weights: FloatArray,
    clusters: Any = None,
) -> FloatArray:
    r"""The Kish effective count of the units of each fold's validation rows that carry its norm.

    Parameters
    ----------
    informative : sequence of ndarray
        ``(n,)`` booleans, one per fold: the rows where :math:`m(O, \alpha_v) \ne 0`.  For a
        known comparator these are the rows where the fold rule's density differs from the
        comparator's; for the natural course, the rows whose received arm differs from the
        rule; for a value, every row of the parameter's population.
    tests : sequence of array_like
        The validation rows of each fold, in the order of ``informative``.
    weights : ndarray
        ``(n,)`` observation weights.
    clusters : array_like or None, default=None
        ``(n,)`` cluster labels of a clustered fit.  The count then reads each cluster's total
        weight over its informative rows, the unit of the cluster-robust variance.

    Returns
    -------
    ndarray
        ``(V,)`` counts :math:`(\sum W)^2 / \sum W^2` over each fold's informative units, with
        :math:`W` a row's weight or a cluster's total, 0 for a fold with none.
    """
    w = np.asarray(weights, dtype=float)
    codes = _cluster_codes(clusters, w.size)
    counts = np.zeros(len(informative))
    for index, (mask, test) in enumerate(zip(informative, tests, strict=True)):
        rows = np.asarray(test)
        chosen = rows[np.asarray(mask, dtype=bool)[rows]]
        if chosen.size:
            totals = np.bincount(codes[chosen], weights=w[chosen])
            totals = totals[totals != 0.0]
            counts[index] = float(totals.sum() ** 2 / np.sum(totals**2))
    return counts


def fold_norm_precision(
    scores: Sequence[FloatArray],
    tests: Sequence[Any],
    weights: FloatArray,
    clusters: Any = None,
) -> tuple[FloatArray, FloatArray]:
    r"""Each fold's doubly robust norm :math:`\hat\nu_v^2` and its standard error.

    Parameters
    ----------
    scores : sequence of ndarray
        ``(n,)`` Lemma 3 scores :math:`\varphi_v`, one per fold.
    tests : sequence of array_like
        The validation rows of each fold, in the order of ``scores``.
    weights : ndarray
        ``(n,)`` observation weights.
    clusters : array_like or None, default=None
        ``(n,)`` cluster labels of a clustered fit, whose cluster sums the standard error reads.

    Returns
    -------
    tuple of ndarray
        ``(V,)`` weighted means :math:`\hat\nu_v^2` over each fold's validation rows, and
        their standard errors :math:`\sqrt{G_v/(G_v - 1) \sum_c (\sum_{i \in c} w_i(\varphi_v -
        \hat\nu_v^2))^2} / \sum_i w_i`, with each row its own cluster when ``clusters`` is
        ``None`` and :math:`G_v` the fold's number of units with a nonzero weight, the
        small-sample factor of ``influence_variance``.  A fold
        of one unit has an infinite error.
    """
    w = np.asarray(weights, dtype=float)
    codes = _cluster_codes(clusters, w.size)
    means = np.zeros(len(scores))
    errors = np.zeros(len(scores))
    for index, (phi, test) in enumerate(zip(scores, tests, strict=True)):
        rows = np.asarray(test)
        mass = float(w[rows].sum())
        values = np.asarray(phi, dtype=float)[rows]
        means[index] = float(np.dot(w[rows], values) / mass)
        sums = np.bincount(codes[rows], weights=w[rows] * (values - means[index]))
        units = np.unique(codes[rows][w[rows] != 0.0]).size
        # The G / (G - 1) factor of influence_variance, with G the fold's rows or clusters.
        if units < 2:
            errors[index] = np.inf
            continue
        errors[index] = float(np.sqrt(units / (units - 1.0) * np.sum(sums**2)) / mass)
    return means, errors


def c6nu_failure(counts: FloatArray, means: FloatArray, errors: FloatArray) -> str | None:
    r"""Which part of condition C6nu the folds fail, as a refusal key, or ``None``.

    Parameters
    ----------
    counts : ndarray
        ``(V,)`` effective counts from :func:`disagreement_counts`.
    means : ndarray
        ``(V,)`` fold estimates :math:`\hat\nu_v^2` from :func:`fold_norm_precision`.
    errors : ndarray
        ``(V,)`` their standard errors.

    Returns
    -------
    str or None
        ``"fold_norm"`` when a count is below :data:`FOLD_DISAGREEMENT_MIN`,
        ``"fold_norm_mechanism"`` when an estimate lies more than :data:`FOLD_T_MIN` standard
        errors below 0, ``"fold_norm_precision"`` when one lies within that many of 0 or
        below it, and ``None`` when every fold passes.
    """
    if np.any(np.asarray(counts) < FOLD_DISAGREEMENT_MIN):
        return "fold_norm"
    means, errors = np.asarray(means, dtype=float), np.asarray(errors, dtype=float)
    if np.any(means < -FOLD_T_MIN * errors):
        return "fold_norm_mechanism"
    if np.any(means <= FOLD_T_MIN * errors):
        return "fold_norm_precision"
    return None


def fold_norm_scale(
    scores: Sequence[FloatArray],
    tests: Sequence[Any],
    weights: FloatArray,
    omega: Sequence[float],
    stacked: bool,
) -> tuple[float, FloatArray, FloatArray]:
    r"""The fold-norm scale :math:`\bar\nu = \sum_v \omega_v \hat\nu_v` and its curve.

    Fold ``v``'s rule :math:`d_v` and its mechanism :math:`\hat g_v` were both fitted on the
    other folds, so the weighted mean of the Lemma 3 score
    :math:`\varphi_v = 2 m(O, \alpha_v) - \alpha_v^2` over fold ``v``'s rows is a cross-fitted
    estimate of :math:`\lVert\alpha_v\rVert^2` with no empirical-process term.  By Minkowski
    :math:`\nu \le \bar\nu`, with equality when the fold representers are collinear, so the
    limits that read :math:`\bar\nu` cover the bound at the fit's own :math:`\nu`.

    The curve is the delta method on the stack of fold means,

    .. math::

        c_i = \omega_{v(i)} \frac{n w_i}{W_{v(i)}}
              \frac{\varphi_{v(i)}(O_i) - \hat\nu^2_{v(i)}}{2 \hat\nu_{v(i)}},

    on the scale of a full-sample mean.  Under the stacked report the weights
    :math:`\omega_v = W_v / W` are means of the row weights too, which adds
    :math:`n w_i (\hat\nu_{v(i)} - \bar\nu) / W`.

    Parameters
    ----------
    scores : sequence of ndarray
        ``(n,)`` :math:`\varphi_v` at every row, one per fold; only fold ``v``'s rows are read.
    tests : sequence of array_like
        The validation rows of each fold, in the order of ``scores``.
    weights : ndarray
        ``(n,)`` observation weights.
    omega : sequence of float
        :math:`\omega_v`, the report's fold weights.
    stacked : bool
        Whether the fold weights are the stacked report's :math:`W_v / W`.

    Returns
    -------
    tuple
        :math:`\bar\nu`, its ``(n,)`` curve, and the ``(V,)`` fold estimates
        :math:`\hat\nu^2_v`.  A fold estimate at or below 0 gives :math:`\bar\nu = 0` and a
        zero curve, which the caller refuses.
    """
    w = np.asarray(weights, dtype=float)
    n = w.size
    total = float(w.sum())
    nu2 = np.empty(len(scores))
    curve = np.zeros(n)
    rows = [np.asarray(test) for test in tests]
    for index, (phi, test) in enumerate(zip(scores, rows, strict=True)):
        mass = float(w[test].sum())
        nu2[index] = float(np.dot(w[test], np.asarray(phi, dtype=float)[test]) / mass)
    if np.any(nu2 <= 0.0):
        return 0.0, curve, nu2
    nu = np.sqrt(nu2)
    weight = np.asarray(omega, dtype=float)
    nu_bar = float(weight @ nu)
    for index, (phi, test) in enumerate(zip(scores, rows, strict=True)):
        mass = float(w[test].sum())
        centred = np.asarray(phi, dtype=float)[test] - nu2[index]
        curve[test] = weight[index] * n * w[test] / mass * centred / (2.0 * nu[index])
        if stacked:
            curve[test] += n * w[test] * (nu[index] - nu_bar) / total
    return nu_bar, curve, nu2


def majorant_weights(
    n_rows: int, n_arms: int, comparator: FloatArray | None, natural: bool
) -> tuple[FloatArray, FloatArray]:
    r"""The arm weights :math:`\kappa_a` and the offset :math:`k_0` of the majorant :math:`M_K`.

    With :math:`x_b = 1 - 2K(b)` and :math:`c_b \ge 1`,
    :math:`\max_b x_b c_b \le \sum_b x_b^+ c_b - (\sum_b x_b^+ - \max_b x_b^+)`, so the row's
    largest second moment over regimes, :math:`\sum_a K(a)^2 c_a + \max_b x_b c_b`, is at
    most :math:`\sum_a \kappa_a c_a - k_0` with :math:`\kappa_a = K(a)^2 + x_a^+` and
    :math:`k_0 = \sum_b x_b^+ - \max_b x_b^+`.  A value has :math:`K = 0`, so
    :math:`\kappa = 1` and :math:`k_0 = K_{\rm arms} - 1`, and the contrast with the natural
    course subtracts one more.  The majorant is linear in the :math:`c_a`, so its doubly robust
    estimate is a finite sum of known-regime Lemma 3 scores, with a curve.

    Parameters
    ----------
    n_rows : int
        ``n``.
    n_arms : int
        ``K``, the arms.
    comparator : ndarray or None
        ``(n, K)`` density of a known comparator, or ``None``.
    natural : bool
        Whether the comparator is the natural course.

    Returns
    -------
    tuple of ndarray
        ``(n, K)`` :math:`\kappa`, and ``(n,)`` :math:`k_0`, with the natural course's 1 added.
    """
    k = np.zeros((n_rows, n_arms)) if comparator is None else np.asarray(comparator, dtype=float)
    positive = np.maximum(1.0 - 2.0 * k, 0.0)
    kappa = k**2 + positive
    offset = positive.sum(axis=1) - positive.max(axis=1) + (1.0 if natural else 0.0)
    return kappa, offset
