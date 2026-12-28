"""The quasibinomial learner every study with a fractional target fits.

A fractional outcome is one that lies in ``[0, 1]`` without being a class label: a
longitudinal pseudo-outcome carried back from a later node, or a proportion drawn from a
beta law.  Scikit-learn's logistic classifier refuses such a target, so the studies carry
the score solver instead of silently comparing a different regression family.

The class moved here from :mod:`tests.studies.canonical_ltmle`, unchanged, because the
bounded point-treatment laws in :mod:`tests.studies.bounded_cv_laws` need the same learner
and the longitudinal study is not where a point-treatment study should reach for it.  The
move is result-neutral: the bytes of :class:`QuasiBinomialGLM` are identical, so every
study that already fitted it fits the same numbers.  ``tests/canonical/provenance-revisions.md``
records that judgement for each study whose manifest predates the move.

A fit whose coefficients do not converge in ``max_iter`` steps used to raise.  It now returns
its last iterate with :class:`QuasiBinomialSeparationWarning` when the deviance has converged
by R's ``glm.control`` rule, as R's ``glm`` returns its fit with a warning.  That is the
quasi-complete separation case: a covariate cell with no event, whose coefficient diverges
while the fitted values and the deviance settle.  Every fit that converged before takes the
same iterates and stops at the same step, because only the branch that raised changed.  A fit
whose deviance has not settled still raises.

A fit whose binary target is completely separated also keeps its last iterate, with the same
warning.  There the maximum-likelihood estimate does not exist: the coefficients grow without
bound, the fitted values tend to 0 and 1 on the separated rows, and the deviance tends to zero
geometrically, so its relative change never meets R's rule.  The learner detects the case
directly and scale-free, by Albert and Anderson's (1984) characterization: the target is binary
on the rows of positive weight and some linear predictor puts every such row strictly on the
side of its class.  A small linear program decides that (:func:`completely_separated`), so the
test does not depend on how far IRLS has run.  The solver works to its own feasibility
tolerance: a design whose margin is near ``1e-9`` reads as not separated and keeps the deviance
rule.  A fractional target never meets it, and neither
does a quasi-complete separation, where some row must lie on the hyperplane; that case keeps the
deviance rule above.  The last iterate approximates the limiting predictions, and a fit that
converged before takes the same iterates and stops at the same step.

A third case is a fractional target that is binary to within
:data:`NUMERICAL_BINARY_TOLERANCE`: a pseudo-outcome carried back from a separated later fit,
with values such as ``1e-289`` and ``1 - 5e-8``. Its deviance tends to zero as under complete
separation, and the relative rule is not met in ``max_iter`` steps, so the learner raised on
about 1% of the cross-fitted draws of ``boundary-node-ltmle``'s pilot. The farthest such value
from 0 or 1 in that pilot was ``2.5e-6``, and the tolerance is ``1e-4``. With
``numerical_separation=True``, when the target rounded to 0 and 1 is completely separated
(:func:`numerically_separated`), the fit keeps its last iterate with the same warning. The
branch is reached only where the learner raised or already kept the last iterate, so no fit
that converged, and no last iterate it kept, changes. It is opt-in, and only
``boundary-node-ltmle`` and the two few-cluster floor studies (``few-cluster-floor-tmle``'s
in-sample LTMLE and ``few-cluster-floor-cross-fitted-ltmle``, whose first pilot stopped on a
cross-fitted node regression at 4 clusters) opt in: the long-horizon studies refit this learner inside a
bootstrap, which drops a replicate that raises, so turning it on for every study could move a
committed bootstrap interval.

The same flag covers a target separated once rounded with a value farther from 0 or 1 than the
tolerance, such as ``1 - 4.2e-4``, which stopped the first declared run of
``boundary-node-ltmle``. Its maximum is finite but distant, so IRLS approaches it slowly. Where
the learner would raise, it continues from its last iterate for up to
:data:`EXTENDED_ITERATIONS` times ``max_iter`` further steps, then applies the same rules. A fit
that still fails raises :class:`QuasiBinomialConvergenceError`, which a study harness records as
a lost replicate. Without the flag the learner raises a plain ``RuntimeError`` as before.

A fourth case, opt-in through ``step_halving=True``, is undamped IRLS cycling: from the
intercept-only start, Newton's steps alternate between two iterates whose deviances alternate
(about 108 and 115) while the maximum exists (deviance 101.0, reached from a zero start in nine
steps). It stopped draw 73 of ``deep-ltmle-stack``'s pilot, a binary last-node target with 15
events in 347 rows on a degree-2 basis. Where the learner would raise, it restarts from the same
start with R's ``glm.fit`` step halving (a step that raises the deviance is halved, up to
:data:`HALVINGS` times) for up to :data:`EXTENDED_ITERATIONS` times ``max_iter`` steps. The
branch is reached only where the learner raised, so no other fit changes; it is opt-in for the
same reason as ``numerical_separation``, and only ``deep-ltmle-stack`` opts in.

No committed failure record carries the text the learner raised, so no committed run reached
the branch that raised in a fit whose error would stop it. No registered study puts this
learner inside a ``SuperLearner`` library. The long-horizon studies
(:mod:`tests.studies.long_horizon_common`) do refit it inside a bootstrap with
``n_bootstrap=199``, where a replicate that raises is dropped rather than failing the run, so
the first two changes are not shown to leave those bootstrap rows unchanged.
"""

from __future__ import annotations

import math
import warnings
from typing import Any

import numpy as np
from scipy.optimize import linprog
from scipy.special import expit, xlogy
from sklearn.base import BaseEstimator

#: R's ``glm.control(epsilon=)``: the relative deviance change at which ``glm`` stops.
DEVIANCE_EPSILON = 1e-8


#: How far from 0 or 1 a fractional target may lie and still be read as binary by
#: :func:`numerically_separated`.
NUMERICAL_BINARY_TOLERANCE = 1e-4


def numerically_separated(design: np.ndarray, target: np.ndarray, weights: np.ndarray) -> bool:
    """Whether a target within :data:`NUMERICAL_BINARY_TOLERANCE` of binary is separated.

    A pseudo-outcome carried back from a completely separated later fit holds values such as
    ``1e-289`` and ``1 - 5e-8`` where the limit holds 0 and 1. Its deviance then tends to zero
    as in complete separation, and :func:`completely_separated` misses it only because the
    values are not exactly 0 and 1. This reads the target rounded to 0 and 1 when every
    positive-weight value lies within the tolerance of one of them.

    Parameters
    ----------
    design : ndarray
        The ``(n, p)`` design, intercept column included.
    target : ndarray
        The ``(n,)`` target.
    weights : ndarray
        The ``(n,)`` row weights. Rows of zero weight do not count.

    Returns
    -------
    bool
        Whether the rounded positive-weight rows are completely separated.
    """
    observed = target[weights > 0]
    if np.max(np.minimum(np.abs(observed), np.abs(1.0 - observed))) > NUMERICAL_BINARY_TOLERANCE:
        return False
    return completely_separated(design, np.round(target), weights)


#: How many times ``max_iter`` a fit separated once rounded may continue before it raises.
EXTENDED_ITERATIONS = 10


class QuasiBinomialConvergenceError(RuntimeError, np.linalg.LinAlgError):
    """IRLS did not converge, raised by a learner with ``numerical_separation=True``.

    A :class:`numpy.linalg.LinAlgError` as well as a ``RuntimeError``, so a study harness
    records it as a lost replicate (:func:`cleverly.validation._failures.recordable`) rather
    than stopping the run, while a caller that catches ``RuntimeError`` still does.
    """


def _irls(
    design: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    coefficient: np.ndarray,
    steps: int,
    tol: float,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """Up to ``steps`` IRLS steps from ``coefficient``: converged, the previous and last iterate."""
    previous = coefficient
    for _ in range(steps):
        previous = coefficient
        fitted = expit(design @ coefficient)
        variance = np.clip(fitted * (1.0 - fitted), 1e-10, None)
        working = design @ coefficient + (target - fitted) / variance
        root_weight = np.sqrt(weights * variance)
        updated = np.linalg.lstsq(design * root_weight[:, None], working * root_weight, rcond=None)[
            0
        ]
        if np.max(np.abs(updated - coefficient)) <= tol:
            return True, coefficient, updated
        coefficient = updated
    return False, previous, coefficient


#: How many times a step may be halved when it raises the deviance, as R's ``glm.fit``.
HALVINGS = 30


def _irls_halved(
    design: np.ndarray,
    target: np.ndarray,
    weights: np.ndarray,
    coefficient: np.ndarray,
    steps: int,
    tol: float,
) -> tuple[bool, np.ndarray, np.ndarray]:
    """IRLS with R's step halving: a step that raises the deviance is halved toward the current
    iterate until it does not, up to :data:`HALVINGS` times.  Converged when a full step moves
    every coefficient by at most ``tol``."""
    previous = coefficient
    current = deviance(target, expit(design @ coefficient), weights)
    for _ in range(steps):
        previous = coefficient
        fitted = expit(design @ coefficient)
        variance = np.clip(fitted * (1.0 - fitted), 1e-10, None)
        working = design @ coefficient + (target - fitted) / variance
        root_weight = np.sqrt(weights * variance)
        updated = np.linalg.lstsq(design * root_weight[:, None], working * root_weight, rcond=None)[
            0
        ]
        if np.max(np.abs(updated - coefficient)) <= tol:
            return True, coefficient, updated
        value = deviance(target, expit(design @ updated), weights)
        halved = 0
        while not (np.isfinite(value) and value <= current) and halved < HALVINGS:
            updated = 0.5 * (updated + coefficient)
            value = deviance(target, expit(design @ updated), weights)
            halved += 1
        coefficient, current = updated, value
    return False, previous, coefficient


class QuasiBinomialSeparationWarning(RuntimeWarning):
    """The coefficients diverged under separation, so the last iterate is kept."""


def deviance(target: np.ndarray, fitted: np.ndarray, weights: np.ndarray) -> float:
    """The weighted binomial deviance of a fractional target, with ``0 log 0 = 0``."""
    terms = xlogy(target, target) - xlogy(target, fitted)
    terms += xlogy(1.0 - target, 1.0 - target) - xlogy(1.0 - target, 1.0 - fitted)
    return float(2.0 * np.sum(weights * terms))


def completely_separated(design: np.ndarray, target: np.ndarray, weights: np.ndarray) -> bool:
    """Whether a hyperplane puts every positive-weight row strictly on the side of its class.

    That is complete separation of a binary target (Albert and Anderson, 1984), the case in
    which the maximum-likelihood estimate does not exist.  A strict separator can be scaled to a
    margin of one, so the test is the feasibility of ``s_i x_i' b >= 1`` for every row with
    positive weight, where ``s_i`` is ``+1`` for ``y_i = 1`` and ``-1`` for ``y_i = 0`` and
    ``x_i`` includes the intercept column.  It reads the design and the target, not an iterate.
    HiGHS decides feasibility to its own tolerance, so a separating margin near ``1e-9`` reads
    as infeasible.
    A target with a fractional value on such a row is never separated.

    Parameters
    ----------
    design : ndarray
        The ``(n, p)`` design, intercept column included.
    target : ndarray
        The ``(n,)`` target.
    weights : ndarray
        The ``(n,)`` row weights. Rows of zero weight do not count.

    Returns
    -------
    bool
        Whether the positive-weight rows are completely separated.
    """
    informative = weights > 0
    observed = target[informative]
    if not np.all((observed == 0.0) | (observed == 1.0)):
        return False
    signs = np.where(observed == 1.0, 1.0, -1.0)
    rows = design[informative] * signs[:, None]
    solution = linprog(
        np.zeros(design.shape[1]),
        A_ub=-rows,
        b_ub=-np.ones(rows.shape[0]),
        bounds=[(None, None)] * design.shape[1],
        method="highs",
    )
    return bool(solution.status == 0)


class QuasiBinomialGLM(BaseEstimator):
    """Small scikit-compatible unpenalized quasibinomial IRLS learner.

    R ``ltmle`` uses ``glm(..., family=quasibinomial())`` for both the binary final
    outcome and fractional earlier pseudo-outcomes.  Scikit-learn's logistic classifier
    refuses fractional targets, so the canonical study carries the corresponding score
    solver rather than silently comparing different regression families.

    Under complete separation of a binary target the maximum-likelihood estimate does not
    exist, and the predictions tend to 0 and 1 on the separated rows.  The fit then keeps the
    last iterate, which approximates those limits, with
    :class:`QuasiBinomialSeparationWarning` (:func:`completely_separated`).
    """

    #: Unpenalized, and started from the weighted mean, so a row of integer weight ``c``
    #: fits as ``c`` copies of the row (:mod:`cleverly.longitudinal.frequency`).
    frequency_exact = True
    #: A fixed-dimension model that selects nothing, as :func:`cleverly._support.learner_family`
    #: reads it, so a few-cluster fit with this learner carries no ``adaptive_nuisance``.
    cleverly_learner_family = "parametric"

    def cleverly_design_columns(self, columns: int) -> int:
        """Every column of the design."""
        return columns

    def __init__(
        self,
        *,
        max_iter: int = 100,
        tol: float = 1e-10,
        numerical_separation: bool = False,
        step_halving: bool = False,
    ) -> None:
        self.max_iter = max_iter
        self.tol = tol
        self.numerical_separation = numerical_separation
        self.step_halving = step_halving

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> QuasiBinomialGLM:
        matrix = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float).reshape(-1)
        weights = (
            np.ones_like(target)
            if sample_weight is None
            else np.asarray(sample_weight, dtype=float).reshape(-1)
        )
        design = np.column_stack([np.ones(len(matrix)), matrix])
        mean = float(np.average(target, weights=weights))
        coefficient = np.zeros(design.shape[1], dtype=float)
        coefficient[0] = math.log(np.clip(mean, 1e-8, 1.0 - 1e-8) / np.clip(1.0 - mean, 1e-8, 1.0))
        start = coefficient
        converged, previous, coefficient = _irls(
            design, target, weights, coefficient, self.max_iter, self.tol
        )
        if not converged:
            last = expit(design @ coefficient)
            before = deviance(target, expit(design @ previous), weights)
            after = deviance(target, last, weights)
            separated = after <= before and (
                completely_separated(design, target, weights)
                or (self.numerical_separation and numerically_separated(design, target, weights))
            )
            if (
                not separated
                and self.numerical_separation
                and abs(after - before) / (abs(after) + 0.1) >= DEVIANCE_EPSILON
                and completely_separated(design, np.round(target), weights)
            ):
                # A target separated once rounded, with a value off 0 or 1 by more than the
                # tolerance, has a finite but distant maximum that IRLS approaches slowly.
                # Only a fit that would raise reaches here; it continues from its iterate.
                steps = EXTENDED_ITERATIONS * self.max_iter
                converged, previous, coefficient = _irls(
                    design, target, weights, coefficient, steps, self.tol
                )
                if not converged:
                    before = deviance(target, expit(design @ previous), weights)
                    after = deviance(target, expit(design @ coefficient), weights)
            if (
                not converged
                and not separated
                and self.step_halving
                and abs(after - before) / (abs(after) + 0.1) >= DEVIANCE_EPSILON
            ):
                # Undamped IRLS can cycle between two iterates whose deviances alternate while
                # the maximum exists.  Only a fit that would raise reaches here; it restarts
                # from the same start with R's step halving.
                converged, previous, coefficient = _irls_halved(
                    design, target, weights, start, EXTENDED_ITERATIONS * self.max_iter, self.tol
                )
                if not converged:
                    before = deviance(target, expit(design @ previous), weights)
                    after = deviance(target, expit(design @ coefficient), weights)
        if not converged:
            if separated:
                warnings.warn(
                    f"quasibinomial IRLS coefficients did not converge in {self.max_iter} "
                    "steps: complete separation, last iterate kept",
                    QuasiBinomialSeparationWarning,
                    stacklevel=2,
                )
            elif abs(after - before) / (abs(after) + 0.1) >= DEVIANCE_EPSILON:
                if self.numerical_separation:
                    raise QuasiBinomialConvergenceError("quasibinomial IRLS did not converge")
                raise RuntimeError("quasibinomial IRLS did not converge")
            else:
                warnings.warn(
                    f"quasibinomial IRLS coefficients did not converge in {self.max_iter} "
                    "steps, but the deviance did: quasi-complete separation, last iterate kept",
                    QuasiBinomialSeparationWarning,
                    stacklevel=2,
                )
        self.coef_ = coefficient[1:][None, :]
        self.intercept_ = coefficient[:1]
        self.classes_ = np.array([0.0, 1.0])
        return self

    def predict(self, X: Any) -> np.ndarray:
        matrix = np.asarray(X, dtype=float)
        return expit(self.intercept_[0] + matrix @ self.coef_[0])

    def predict_proba(self, X: Any) -> np.ndarray:
        probability = self.predict(X)
        return np.column_stack([1.0 - probability, probability])
