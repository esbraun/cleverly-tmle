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
* :func:`uniform_gains`: the treatment gain of the benchmark of the value of the optimal
  rule, :math:`\lambda^\star - 1` with :math:`\lambda^\star` the largest ratio of the long
  and short second moments over the regimes of the remaining covariates, by Dinkelbach's
  method.

The natural course beside a learned rule sits outside the regime set, so a contrast with it
is named by :data:`NATURAL_COURSE_CODE` in place of a regime code.  Its functional is
:math:`E\sum_a g^\star(a \mid W)\bar Q(a, W) - E[\bar Q(A, W)]`, with representer
:math:`g^\star / g - 1`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from numpy.typing import NDArray

from .._refusal import Refusal, RefusalReason
from .._typing import FloatArray
from ..exceptions import CapabilityError
from ..interventions.base import RegimeSet
from ..interventions.learned import fold_rules

if TYPE_CHECKING:  # pragma: no cover - typing only
    from ..estimators._nuisance import NuisanceEstimates

__all__ = [
    "FOLD_DISAGREEMENT_MIN",
    "FOLD_T_MIN",
    "NATURAL_COURSE_CODE",
    "UNIFORM_FLOOR",
    "ZERO_SHORT_PROBABILITY_REFUSAL",
    "UniformGains",
    "c6nu_failure",
    "combined_rule_regimes",
    "disagreement_counts",
    "fold_norm_precision",
    "fold_norm_scale",
    "fold_weights",
    "majorant_weights",
    "split_mean_regimes",
    "uniform_gains",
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
    n_folds = int(result._repeats[split].nuisance.folds.n_folds)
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


#: The floor :math:`\epsilon` of the predicate :math:`F(\lambda) > \epsilon` that
#: :func:`uniform_gains` bisects on, per unit of :math:`P_n\sum_a r_a`.  It absorbs the
#: rounding of :math:`F` near its root, which is exactly 0 on :math:`[\lambda^\star, \infty)`
#: for a contrast.
UNIFORM_FLOOR = 1e-12

#: How many halvings :func:`uniform_gains` runs at most.  The bracket shrinks to a relative
#: width of :math:`10^{-13}` long before.
_BISECTION_STEPS = 200

#: Why the uniform benchmark refuses a short mechanism that gives an arm probability 0.
ZERO_SHORT_PROBABILITY_REFUSAL = Refusal(
    RefusalReason.INVALID_DECLARATION,
    "benchmark of the optimal rule's value or contrast has no defined treatment gain here: "
    "without the named covariates the short mechanism gives some arm probability 0 at some "
    "rows, so the short second moment of a value or contrast whose regime offers that arm "
    "there is infinite, and the short contrast of a rule with the natural course is "
    "undefined.",
    alternative=(
        "Fit with g_bounds whose lower bound is above 0, so that the short mechanism keeps "
        "every arm possible, or benchmark other covariates."
    ),
)


@dataclass(frozen=True)
class UniformGains:
    r"""The uniform treatment gain of the value of the optimal rule, and where it is attained.

    Parameters
    ----------
    lambda_star : float
        :math:`\lambda^\star = \sup_\pi \nu^2_{L,\pi} / \nu^2_{s,\pi}`, so the gain is
        :math:`\lambda^\star - 1`.
    regime : FloatArray
        ``(n, K)`` the maximizing regime :math:`\pi^\star`, a density over the arms at each
        row. For a value it is one-hot at a vertex or interior where every coefficient is
        negative; for a contrast it can lie on any face of the simplex, and for the natural
        course it is a deterministic rule.
    nu2_long : float
        :math:`\nu^2_{L,\pi^\star}`.
    nu2_short : float
        :math:`\nu^2_{s,\pi^\star}`.
    """

    lambda_star: float
    regime: FloatArray
    nu2_long: float
    nu2_short: float


def _value_maximum(c: FloatArray) -> tuple[FloatArray, FloatArray]:
    r""":math:`\max_{\pi \in \Delta} \sum_a \pi(a)^2 c_a` at each row, and the maximizer.

    The quadratic is convex along every direction with a positive coefficient.  If
    :math:`\max_a c_a \ge 0` the maximum is :math:`\max_a c_a`, at its vertex.  If every
    :math:`c_a < 0` it is concave and its maximizer is interior, :math:`\pi_a \propto 1/c_a`,
    with value :math:`1 / \sum_a (1/c_a)`.
    """
    rows = np.arange(c.shape[0])
    top = np.argmax(c, axis=1)
    value = c[rows, top].copy()
    regime = np.zeros_like(c)
    regime[rows, top] = 1.0
    negative = value < 0.0
    if np.any(negative):
        inverse = 1.0 / c[negative]
        total = inverse.sum(axis=1)
        value[negative] = 1.0 / total
        regime[negative] = inverse / total[:, None]
    return value, regime


def _faces(n_arms: int) -> list[NDArray[np.bool_]]:
    """Every face of the simplex over ``n_arms`` arms with two or more arms, as masks."""
    return [
        np.array([(bits >> arm) & 1 == 1 for arm in range(n_arms)])
        for bits in range(1, 2**n_arms)
        if bin(bits).count("1") >= 2
    ]


def _contrast_maximum(c: FloatArray, comparator: FloatArray) -> tuple[FloatArray, FloatArray]:
    r""":math:`\max_{\pi \in \Delta} \sum_a c_a (\pi(a) - K(a))^2` at each row, and the maximizer.

    The quadratic is indefinite in general, so every face of the simplex is searched.  On the
    face of the arms :math:`S` the stationary point under :math:`\sum_S \pi(a) = 1` is
    :math:`\pi(a) = K(a) + \mu / (2 c_a)` with
    :math:`\mu / 2 = (1 - \sum_S K(a)) / \sum_S (1 / c_a)`, kept where it is feasible.  On a
    face that holds an arm with :math:`c_a = 0` that arm's stationarity forces :math:`\mu = 0`,
    so the other arms of the face sit at :math:`K` and the zero arms take the rest of the mass,
    with value :math:`\sum_{a \notin S} c_a K(a)^2`.  A face whose sum :math:`\sum_S 1/c_a` is
    0 has no isolated stationary point, and its value along the affine set of them recurs on a
    lower face, so it is skipped.  The vertices and :math:`\pi = K`, whose value is 0, are
    candidates too, so the maximum is at least 0.
    """
    k = np.asarray(comparator, dtype=float)
    n, n_arms = c.shape
    value = np.zeros(n)
    regime = k.copy()
    base = np.sum(c * k**2, axis=1)
    for arm in range(n_arms):
        candidate = base + c[:, arm] * (1.0 - 2.0 * k[:, arm])
        better = candidate > value
        value[better] = candidate[better]
        regime[better] = 0.0
        regime[better, arm] = 1.0
    for face in _faces(n_arms):
        inside = c[:, face]
        zero = inside == 0.0
        slack = np.any(zero, axis=1)
        if np.any(slack):
            candidate = np.sum((c * k**2)[:, ~face], axis=1)
            better = slack & (candidate > value)
            if np.any(better):
                point = np.where(zero, 0.0, k[:, face])
                first = np.argmax(zero, axis=1)
                rows = np.arange(n)
                point[rows, first] += 1.0 - point.sum(axis=1)
                value[better] = candidate[better]
                regime[better] = 0.0
                chosen = np.flatnonzero(better)
                regime[np.ix_(chosen, np.flatnonzero(face))] = point[better]
        usable = np.all(inside != 0.0, axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            inverse = np.where(usable[:, None], 1.0 / np.where(usable[:, None], inside, 1.0), 0.0)
            total = inverse.sum(axis=1)
            usable &= total != 0.0
            half = np.where(
                usable, (1.0 - k[:, face].sum(axis=1)) / np.where(usable, total, 1.0), 0.0
            )
        point = k[:, face] + half[:, None] * inverse
        usable &= np.all(point >= 0.0, axis=1)
        candidate = half**2 * total + np.sum((c * k**2)[:, ~face], axis=1)
        better = usable & (candidate > value)
        value[better] = candidate[better]
        regime[better] = 0.0
        rows = np.flatnonzero(better)
        regime[np.ix_(rows, np.flatnonzero(face))] = point[better]
    return value, regime


def _natural_maximum(c: FloatArray) -> tuple[FloatArray, FloatArray]:
    r""":math:`\max_a c_a` at each row, over the deterministic rules only, and the rule."""
    rows = np.arange(c.shape[0])
    top = np.argmax(c, axis=1)
    regime = np.zeros_like(c)
    regime[rows, top] = 1.0
    return c[rows, top], regime


def _value_bracket(long: FloatArray, short: FloatArray) -> float:
    r"""The value's bracket :math:`\hat\lambda_{\rm hi} = \max_{i,a} \hat r_a / \hat h^s_a`.

    At it every :math:`c_a \le 0`.  Off the parameter's rows both are 0, and those entries are
    skipped.
    """
    rows = short > 0.0
    if not np.any(rows):
        return 0.0
    return float(np.max(long[rows] / short[rows]))


def _natural_bracket(
    long: FloatArray, short: FloatArray, offset: FloatArray, weights: FloatArray
) -> float:
    r"""The upper bracket of the natural-course contrast, :math:`(\bar\lambda m - T)/(m - T)`.

    :math:`\bar\lambda = \max(\hat\lambda_{\rm hi}, 1)`, :math:`m = P_n \min_a \hat h^s_a`, which
    is :math:`P_n[1 / \max_a \hat g_s(a)]` off strata, and :math:`T = P_n t` the natural course's
    term, 1 off strata.  Every deterministic rule ``d`` has
    :math:`P_n \hat r_d \le \bar\lambda x` with :math:`x = P_n \hat h^s_d \ge m`, and
    :math:`(\bar\lambda x - T)/(x - T)` is nonincreasing in :math:`x` because
    :math:`\bar\lambda \ge 1`.  The value's :math:`\hat\lambda_{\rm hi}` is no bracket here,
    because the constant :math:`(\lambda - 1)T` keeps :math:`F` positive at it on most laws.
    """
    top = max(_value_bracket(long, short), 1.0)
    floor = float(np.average(np.min(short, axis=1), weights=weights))
    total = float(np.average(offset, weights=weights))
    return (top * floor - total) / (floor - total)


def _bisect(objective: Any, high: float, floor: float) -> tuple[float, float]:
    r"""Bisect :math:`[0, \text{high}]` on the predicate :math:`F(\lambda) > \text{floor}`.

    :math:`F` is continuous and nonincreasing, and for a contrast it is 0 on
    :math:`[\lambda^\star, \infty)`, so no sign change brackets the root and a root finder that
    needs one would fail.  Returns ``(low, high)``: :math:`F(\text{low}) > \text{floor}` unless
    ``low`` is 0, and :math:`F(\text{high}) \le \text{floor}`, with
    :math:`\lambda^\star = \text{high}`.
    """
    low = 0.0
    if objective(0.0) <= floor:
        # A guard: F(0) is the largest long moment over regimes, positive on every fit.
        return 0.0, 0.0
    for _ in range(_BISECTION_STEPS):
        if high - low <= 1e-13 * max(high, 1.0):
            break
        middle = 0.5 * (low + high)
        if objective(middle) > floor:
            low = middle
        else:
            high = middle
    return low, high


def uniform_gains(
    long: FloatArray,
    short: FloatArray,
    weights: FloatArray,
    *,
    comparator: FloatArray | None = None,
    natural: FloatArray | None = None,
) -> UniformGains:
    r"""The treatment gain of the benchmark of the value of the optimal rule, uniform over regimes.

    With :math:`\hat r_a` the long per-arm second moment regressed on the remaining
    covariates and :math:`\hat h^s_a` the short model's, a regime :math:`\pi` of the remaining
    covariates has :math:`\nu^2_{L,\pi} = P_n\sum_a (\pi(a) - K(a))^2 \hat r_a` and
    :math:`\nu^2_{s,\pi} = P_n\sum_a (\pi(a) - K(a))^2 \hat h^s_a`, with :math:`K = 0` for a
    value.  :math:`\lambda^\star = \sup_\pi \nu^2_{L,\pi} / \nu^2_{s,\pi}` solves Dinkelbach's
    :math:`F(\lambda) = P_n[\max_\pi \sum_a (\pi(a) - K(a))^2 c_a(\lambda)] = 0` with
    :math:`c_a = \hat r_a - \lambda \hat h^s_a`.  :math:`F` is continuous and nonincreasing, and
    :math:`\lambda^\star = \inf\{\lambda \ge 0 : F(\lambda) \le 0\}`, found by bisection on
    :math:`F(\lambda) > \epsilon` with :math:`\epsilon` :data:`UNIFORM_FLOOR` times
    :math:`P_n\sum_a \hat r_a`, over :math:`[0, \hat\lambda_{\rm hi}]` with
    :math:`\hat\lambda_{\rm hi} = \max_{i,a} \hat r_a / \hat h^s_a`, at which every
    :math:`c_a \le 0`.

    The contrast with the natural course is uniform over the deterministic rules of the
    remaining covariates only: over stochastic regimes :math:`\pi = g_s` has a short
    representer of 0, so the ratio is unbounded.  Its ratio is
    :math:`(P_n \hat r_d - T) / (P_n \hat h^s_d - T)` with :math:`T = P_n t`, so
    :math:`F(\lambda) = P_n[\max_a c_a] + (\lambda - 1) T`, bisected over its own bracket
    (:func:`_natural_bracket`).

    Parameters
    ----------
    long : FloatArray
        ``(n, K)`` :math:`\hat r_a`.
    short : FloatArray
        ``(n, K)`` :math:`\hat h^s_a`.
    weights : FloatArray
        ``(n,)`` the observation weights of :math:`P_n`.
    comparator : FloatArray or None
        ``(n, K)`` the density :math:`K` of a known comparator, or ``None``.
    natural : FloatArray or None
        ``(n,)`` the weight :math:`t` of the natural course's :math:`-1` at each row (ones off
        strata, the stratum's rows over its squared share in a stratum), or ``None`` when the
        comparator is not the natural course.

    Returns
    -------
    UniformGains
        :math:`\lambda^\star`, the regime :math:`\pi^\star` at the last :math:`\lambda` with
        :math:`F(\lambda) > \epsilon`, and the two second moments at it, whose ratio is
        :math:`\lambda^\star` to the bisection's width.

    Raises
    ------
    CapabilityError
        When some :math:`\hat h^s_a` is not finite, which a short mechanism with some arm
        probability 0 gives, on every target, and for the natural course when
        :math:`m \le T` (:data:`ZERO_SHORT_PROBABILITY_REFUSAL`).  With every
        :math:`\hat h^s_a` finite, :math:`m > T` holds, so that check is a guard.
    """
    r = np.asarray(long, dtype=float)
    h = np.asarray(short, dtype=float)
    w = np.asarray(weights, dtype=float)
    k = None if comparator is None else np.asarray(comparator, dtype=float)
    floor = UNIFORM_FLOOR * float(np.average(r.sum(axis=1), weights=w))
    if not np.all(np.isfinite(h)):
        raise CapabilityError.from_refusal(ZERO_SHORT_PROBABILITY_REFUSAL)
    if natural is not None:
        t = np.asarray(natural, dtype=float)
        total = float(np.average(t, weights=w))
        if float(np.average(h.min(axis=1), weights=w)) <= total:
            # A guard: each finite h_a is at least t, with equality only at an infinite other.
            raise CapabilityError.from_refusal(ZERO_SHORT_PROBABILITY_REFUSAL)

        def inner(lam: float) -> tuple[FloatArray, FloatArray]:
            return _natural_maximum(r - lam * h)

        def objective(lam: float) -> float:
            return float(np.average(inner(lam)[0], weights=w)) + (lam - 1.0) * total

        high = _natural_bracket(r, h, t, w)
    else:

        def inner(lam: float) -> tuple[FloatArray, FloatArray]:
            c = r - lam * h
            return _value_maximum(c) if k is None else _contrast_maximum(c, k)

        def objective(lam: float) -> float:
            return float(np.average(inner(lam)[0], weights=w))

        high = _value_bracket(r, h)
    low, lambda_star = _bisect(objective, high, floor)
    regime = inner(low)[1]
    gap = regime if k is None else regime - k
    nu2_long = float(np.average(np.sum(gap**2 * r, axis=1), weights=w))
    nu2_short = float(np.average(np.sum(gap**2 * h, axis=1), weights=w))
    if natural is not None:
        nu2_long -= total
        nu2_short -= total
    return UniformGains(lambda_star, regime, nu2_long, nu2_short)
