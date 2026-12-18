r"""A pooled logistic hazard learner that fits the binned density without its table.

The binned density (:mod:`cleverly.learners.density`) fits one classifier on a long
``(unit, bin)`` table: unit :math:`i` contributes one record per bin
:math:`b \le m_i = \min(b_i, K - 1)`, with target :math:`1\{b = b_i\}`. The table holds about
:math:`n K / 2` records of :math:`p + K` columns, which at a wide design and a large sample is
far more memory than the data (X142 C6).

:class:`PooledHazardLogistic` fits the same model scikit-learn's ``LogisticRegression`` fits on
that table, without building it. Every record of unit :math:`i` shares the covariates
:math:`x_i`, so the linear predictor is :math:`\eta_{ib} = x_i^\top \beta + \alpha_b`, with
:math:`\alpha = M \theta` for the intercept and bin-block coefficients :math:`\theta`, and every
sum over records is a sum over units of a sum over that unit's bins. A Newton fit then needs
the covariates and ``(block, K)`` arrays only: the gradient :math:`X^\top r_{i\cdot}` and
:math:`\sum_i r_{i:}`, and the Hessian blocks :math:`X^\top \operatorname{diag}(v_{i\cdot}) X`,
:math:`X^\top V` and :math:`\operatorname{diag}(\sum_i v_{i:})`.

The density calls :meth:`PooledHazardLogistic.fit_hazards` and
:meth:`~PooledHazardLogistic.predict_hazards` (:func:`is_table_free`, :func:`fit_hazard_learner`).
Plain :meth:`~PooledHazardLogistic.fit` is an ordinary logistic regression on whatever columns
it receives, fitted by the same solver, so a Super Learner, a pipeline or any other role that
hands it a table gets the table model, and its memory.
"""

from __future__ import annotations

import warnings
from typing import Any, Final

import numpy as np
import scipy.linalg
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin

from .._typing import FloatArray, IntArray, Learner
from .._warnings import warn as _warn
from ..exceptions import ConvergenceWarning

__all__ = [
    "PooledHazardLogistic",
    "covariate_copies",
    "fit_hazard_learner",
    "is_table_free",
    "table_free_bytes",
]

#: Most entries of one ``(units, K)`` or ``(units, p)`` block of the fit (2 MB of float64).
BLOCK_ENTRIES: Final = 1 << 18

#: Bytes a fit allocates whatever its size (the solver's and the clone's small objects).
_FIXED_BYTES: Final = 1 << 19

#: The Armijo constant and the most step halvings of the line search.
_ARMIJO: Final = 1e-4
_HALVINGS: Final = 40


def _block_units(width: int) -> int:
    return max(1, BLOCK_ENTRIES // max(int(width), 1))


def table_free_bytes(n: int, n_covariates: int, n_hazards: int, *, gathers: int = 1) -> int:
    """The bytes a :class:`PooledHazardLogistic` hazard fit holds beyond its caller's arrays.

    The fit's covariate gather (``n p``, the training rows the density selects), eight per-unit
    vectors (bins, weights, units, groups, the linear predictor, its step and their trial sum,
    and scratch), the arrays of one block (ten ``(block, K)`` and two ``(block, p)``, each
    at most :data:`BLOCK_ENTRIES` entries), the Newton system, ``(p + K + 2)^2`` doubles
    held four times (the Hessian, its blocks, its factor and the solver's copy), and 512 KiB
    of fixed allocations. Measured peaks (``tracemalloc``, 300 to 200,000 units, 1 to 200
    covariates, 3 to 200 hazards) came to 0.68 to 0.89 of the count above 3 MiB.

    Parameters
    ----------
    n : int
        Units the hazards are fitted on.
    n_covariates : int
        Covariate columns ``p``.
    n_hazards : int
        Hazards ``K``.
    gathers : int
        Copies of the covariates the fit makes: one, and one more for each wrapper that
        selects rows or columns (:func:`covariate_copies`).

    Returns
    -------
    int
        Bytes.
    """
    p, k = int(n_covariates), int(n_hazards)
    rows = min(int(n), _block_units(max(k, p)))
    system = (p + k + 2) ** 2
    copies = int(n) * (p * max(int(gathers), 1) + 8)
    return _FIXED_BYTES + 8 * (copies + rows * (10 * k + 2 * p) + 4 * system)


def covariate_copies(learner: Any) -> int:
    """The copies of the covariates a table-free fit of ``learner`` makes.

    One gather of the training rows, and one more for each training share (its kept units)
    and each screen (its kept columns) around the learner.

    Parameters
    ----------
    learner : Learner
        The treatment learner.

    Returns
    -------
    int
        The copies.
    """
    from ._training_share import _TrainingShare
    from .screeners import ScreenedLearner

    copies = 1
    while isinstance(learner, (_TrainingShare, ScreenedLearner)):
        copies += 1
        learner = learner.learner
    return copies


class PooledHazardLogistic(ClassifierMixin, BaseEstimator):
    r"""Pooled logistic hazards of a binned density, fitted without the long table.

    The model and the penalty are scikit-learn's ``LogisticRegression`` on the binned
    density's pooled hazard table: the objective is
    :math:`\sum_{\text{records}} s_i \,\ell(y_{ib}, \eta_{ib}) + \lVert w \rVert^2 / (2C)`,
    with the intercept unpenalized. The density fits it through :meth:`fit_hazards`, which
    reads the units' covariates and bins and never builds the table: its memory is about
    ``n p`` doubles where the table's is ``n K (p + K) / 2``. Given it as a binned density's
    treatment learner, the fit is the one ``LogisticRegression`` gives on the table.

    Use it for a binned density at a wide design or many bins on a large sample, where the
    table does not fit in memory. It is opt-in: no default library holds it. Inside a
    :class:`~cleverly.learners.SuperLearner` or a scikit-learn pipeline it receives the table
    through :meth:`fit`, which fits the same model on it and saves no memory.

    Parameters
    ----------
    C : float, default=1.0
        Inverse penalty strength, as ``LogisticRegression``'s ``C``. ``numpy.inf`` fits no
        penalty. Without one, the bin index and the bin indicators are collinear: the fit then
        reads the bin effects through the indicators alone (the index coefficient is zero),
        which gives the same hazards.
    tol : float, default=1e-10
        Stopping tolerance, as scikit-learn's ``newton-cholesky``: on the objective divided by
        the total record weight, the largest gradient entry and then half the Newton decrement
        must be at most ``tol``.
    max_iter : int, default=100
        Most Newton steps. The fit warns (:class:`~cleverly.exceptions.ConvergenceWarning`)
        when it stops there.
    bin_design : {None, "index"}, default=None
        ``"index"`` reads the bin through its index alone, without the indicators: the
        hazard's log-odds are then linear in the bin. ``None`` keeps the drop-first
        indicators, a free baseline hazard per bin.

    Attributes
    ----------
    coef_ : ndarray
        ``(1, columns)`` coefficients over the table's columns: the covariates, then the bin
        block (after :meth:`fit_hazards`), or the columns :meth:`fit` received.
    intercept_ : ndarray
        ``(1,)`` intercept.
    classes_ : ndarray
        The class labels.
    n_iter_ : ndarray
        ``(1,)`` Newton steps taken.
    hazard_effects_ : ndarray
        ``(K,)`` the bin effects :math:`\alpha_b`, after :meth:`fit_hazards`.
    hazards_fitted_ : bool
        Whether :meth:`fit_hazards` fitted it, so :meth:`predict_hazards` applies.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.learners import PooledHazardLogistic
    >>> rng = np.random.default_rng(0)
    >>> x = rng.normal(size=(200, 2))
    >>> bins = rng.integers(0, 5, size=200)
    >>> model = PooledHazardLogistic().fit_hazards(x, bins, 4)
    >>> model.predict_hazards(x[:3]).shape
    (3, 4)
    """

    cleverly_learner_family = "donsker"

    def __init__(
        self,
        C: float = 1.0,
        tol: float = 1e-10,
        max_iter: int = 100,
        bin_design: str | None = None,
    ) -> None:
        self.C = C
        self.tol = tol
        self.max_iter = max_iter
        self.bin_design = bin_design

    # ------------------------------------------------------------------ the two fits

    def fit(
        self, X: FloatArray, y: FloatArray, sample_weight: FloatArray | None = None
    ) -> PooledHazardLogistic:
        """Fit an ordinary logistic regression on ``X``, with an unpenalized intercept.

        Parameters
        ----------
        X : array-like of shape (n, p)
            Features, such as a pooled hazard table.
        y : array-like of shape (n,)
            Class labels. Three or more classes fit scikit-learn's multinomial
            ``LogisticRegression`` with the same ``C``, ``tol`` and ``max_iter`` (its
            ``newton-cholesky`` solver): the categorical cells and declared atoms of a dose,
            which the same treatment learner fits, hold no long table.
        sample_weight : array-like of shape (n,) or None
            Observation weights.

        Returns
        -------
        PooledHazardLogistic
            This learner, fitted.
        """
        x = np.asarray(X, dtype=float)
        target = np.asarray(y).reshape(-1)
        classes = np.unique(target)
        self.hazards_fitted_ = False
        self.multinomial_ = None
        if classes.size > 2:
            from ._sklearn_logistic import logistic_regression

            model = logistic_regression(
                C=float(self.C), solver="newton-cholesky", tol=self.tol, max_iter=self.max_iter
            ).fit(x, target, sample_weight=sample_weight)
            self.multinomial_ = model
            self.coef_ = model.coef_
            self.intercept_ = model.intercept_
            self.classes_ = model.classes_
            self.n_iter_ = np.asarray(model.n_iter_)
            self.n_features_in_ = x.shape[1]
            return self
        if classes.size != 2:
            raise ValueError(
                f"PooledHazardLogistic needs samples of two classes; the target holds "
                f"{classes.size}"
            )
        # A one-bin hazard model is a logistic regression: every row is one record at risk
        # in bin 0, with its event when it carries the second class.
        events = target == classes[1]
        bins = np.where(events, 0, 1).astype(np.int64)
        beta, theta, steps = self._solve(
            x, bins, 1, sample_weight, np.ones((1, 1)), np.zeros(1, dtype=bool)
        )
        self.coef_ = beta.reshape(1, -1)
        self.intercept_ = theta[:1].copy()
        self.classes_ = classes
        self.n_iter_ = np.array([steps])
        self.n_features_in_ = x.shape[1]
        return self

    def fit_hazards(
        self,
        covariates: FloatArray,
        bins: IntArray,
        n_hazards: int,
        sample_weight: FloatArray | None = None,
        units: IntArray | None = None,
        groups: IntArray | None = None,
    ) -> PooledHazardLogistic:
        """Fit the pooled hazards of the units' bins, as the table fit would, without the table.

        Parameters
        ----------
        covariates : array-like of shape (n, p)
            Each unit's covariates.
        bins : array-like of shape (n,)
            Each unit's bin, ``0`` to ``n_hazards``; a unit in bin ``n_hazards`` (the last
            bin) is at risk in every hazard and has no event.
        n_hazards : int
            Hazards ``K``, one fewer than the bins.
        sample_weight : array-like of shape (n,) or None
            Each unit's weight, given to each of its records.
        units : array-like of shape (n,) or None
            Each unit's row in the caller's data, read by wrappers that thin units.
        groups : array-like of shape (n,) or None
            Each unit's cluster, read by wrappers that thin clusters.

        Returns
        -------
        PooledHazardLogistic
            This learner, fitted.
        """
        del units, groups
        self.multinomial_ = None
        x = np.asarray(covariates, dtype=float)
        b = np.asarray(bins, dtype=np.int64).reshape(-1)
        k = int(n_hazards)
        if k < 1:
            raise ValueError(f"n_hazards must be at least 1; got {k}")
        if b.size != x.shape[0]:
            raise ValueError(f"{b.size} bins for {x.shape[0]} units")
        if b.size and (b.min() < 0 or b.max() > k):
            raise ValueError(f"bins must lie in 0..{k}")
        index_only = self.bin_design == "index"
        if self.bin_design not in (None, "index"):
            raise ValueError(f"bin_design must be None or 'index'; got {self.bin_design!r}")
        levels = np.arange(k, dtype=float)
        if index_only:
            M = np.column_stack([np.ones(k), levels])
        else:
            M = np.column_stack([np.ones(k), levels, np.eye(k)[:, 1:]])
        penalized = np.r_[False, np.ones(M.shape[1] - 1, dtype=bool)]
        # Without a penalty a rank-deficient bin block (the index beside the indicators) has
        # no unique coefficients; the indicators alone carry the same bin effects.
        dropped = bool(np.isinf(float(self.C)) and np.linalg.matrix_rank(M) < M.shape[1])
        solve_M = np.delete(M, 1, axis=1) if dropped else M
        solve_pen = np.delete(penalized, 1) if dropped else penalized
        top = k
        if dropped:
            top = self._warn_empty_bins(b, k, sample_weight)
            if not index_only and top < k:
                # Bins no training unit reaches have no estimate and, without the index, no
                # extrapolation: they take the effect of the last bin a unit reached, and their
                # indicator columns (zero on every record) leave the solve.
                solve_M[top:] = solve_M[top - 1]
                solve_M = solve_M[:, :top]
                solve_pen = solve_pen[:top]
        beta, theta, steps = self._solve(x, b, k, sample_weight, solve_M, solve_pen)
        if dropped:
            if top < k:
                theta = np.r_[theta, np.full(k - top, theta[top - 1] if top > 1 else 0.0)]
            theta = np.insert(theta, 1, 0.0)
        self.coef_ = np.concatenate([beta, theta[1:]]).reshape(1, -1)
        self.intercept_ = theta[:1].copy()
        self.hazard_effects_ = M @ theta
        self.classes_ = np.array([0.0, 1.0])
        self.n_iter_ = np.array([steps])
        self.n_hazards_ = k
        self.n_covariates_ = x.shape[1]
        self.n_features_in_ = x.shape[1] + M.shape[1] - 1
        self.hazards_fitted_ = True
        return self

    # ------------------------------------------------------------------ prediction

    def predict_hazards(self, covariates: FloatArray) -> FloatArray:
        """The ``(n, K)`` hazards at each unit's covariates, one column per bin.

        Parameters
        ----------
        covariates : array-like of shape (n, p)
            Covariates, as :meth:`fit_hazards` read them.

        Returns
        -------
        ndarray
            ``(n, K)`` hazards.
        """
        if not getattr(self, "hazards_fitted_", False):
            raise ValueError("predict_hazards needs a learner fitted by fit_hazards")
        x = np.asarray(covariates, dtype=float)
        if x.ndim != 2 or x.shape[1] != self.n_covariates_:
            raise ValueError(
                f"covariates have shape {x.shape}; the hazards were fitted on "
                f"{self.n_covariates_} columns"
            )
        beta = self.coef_[0, : self.n_covariates_]
        out = np.empty((x.shape[0], self.n_hazards_), dtype=float)
        step = _block_units(max(self.n_hazards_, x.shape[1]))
        for start in range(0, x.shape[0], step):
            stop = min(start + step, x.shape[0])
            out[start:stop] = expit((x[start:stop] @ beta)[:, None] + self.hazard_effects_)
        return out

    def decision_function(self, X: FloatArray) -> FloatArray:
        """The linear predictor on the columns the coefficients cover.

        Parameters
        ----------
        X : array-like of shape (n, columns)
            Features: the table's columns after :meth:`fit_hazards`.

        Returns
        -------
        ndarray
            ``(n,)`` log-odds of the second class.
        """
        x = np.asarray(X, dtype=float)
        multinomial: Any = getattr(self, "multinomial_", None)
        if multinomial is not None:
            return np.asarray(multinomial.decision_function(x), dtype=float)
        return np.asarray(x @ self.coef_[0] + self.intercept_[0], dtype=float)

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """Class probabilities, ``(n, 2)``.

        Parameters
        ----------
        X : array-like of shape (n, columns)
            Features: the table's columns after :meth:`fit_hazards`.

        Returns
        -------
        ndarray
            ``(n, 2)`` probabilities of the two classes.
        """
        multinomial: Any = getattr(self, "multinomial_", None)
        if multinomial is not None:
            return np.asarray(multinomial.predict_proba(np.asarray(X, dtype=float)))
        positive = expit(self.decision_function(X))
        return np.column_stack([1.0 - positive, positive])

    def predict(self, X: FloatArray) -> np.ndarray:
        """The more probable class label.

        Parameters
        ----------
        X : array-like of shape (n, columns)
            Features.

        Returns
        -------
        ndarray
            ``(n,)`` labels.
        """
        multinomial: Any = getattr(self, "multinomial_", None)
        if multinomial is not None:
            return np.asarray(multinomial.predict(np.asarray(X, dtype=float)))
        return np.asarray(self.classes_)[(self.decision_function(X) > 0.0).astype(int)]

    # ------------------------------------------------------------------ the solver

    def _warn_empty_bins(self, bins: IntArray, k: int, sample_weight: Any) -> int:
        """Warn of a bin whose effect has no finite estimate without a penalty.

        Returns the first bin no unit of positive weight reaches (``k`` when every bin is
        reached).
        """
        s = np.ones(bins.size) if sample_weight is None else np.asarray(sample_weight, float)
        reach = np.minimum(bins, k - 1)
        at_risk = np.bincount(reach, weights=s, minlength=k)[::-1].cumsum()[::-1]
        events = np.bincount(bins[bins < k], weights=s[bins < k], minlength=k)[:k]
        reached = np.flatnonzero(at_risk > 0)
        top = int(reached[-1]) + 1 if reached.size else 0
        if 0 < top < k:
            _warn(
                f"no training unit reaches bin(s) {top} to {k - 1}, so with C=inf their hazards "
                f"have no estimate: the fit gives them the hazard of bin {top - 1}. Pass a "
                "finite C, whose bin-index term extrapolates them.",
                ConvergenceWarning,
                stacklevel=3,
            )
        empty = np.flatnonzero((at_risk > 0) & ((events == 0) | (events == at_risk)))
        if empty.size:
            _warn(
                f"bin(s) {', '.join(str(int(b)) for b in empty[:10])} hold no event, or only "
                "events, among the units at risk there, so with C=inf their hazards have no "
                "finite estimate: the fit drives them toward 0 or 1. Pass a finite C.",
                ConvergenceWarning,
                stacklevel=3,
            )
        return top

    def _solve(
        self,
        x: FloatArray,
        bins: IntArray,
        k: int,
        sample_weight: Any,
        M: FloatArray,
        penalized: np.ndarray,
    ) -> tuple[FloatArray, FloatArray, int]:
        """Newton's method on the pooled objective: ``(beta, theta, steps)``."""
        n, p = x.shape
        s = np.ones(n) if sample_weight is None else np.asarray(sample_weight, dtype=float)
        s = s.reshape(-1)
        if s.size != n:
            raise ValueError(f"{s.size} weights for {n} units")
        C = float(self.C)
        if not C > 0.0:
            raise ValueError(f"C must be positive; got {C}")
        lam = 0.0 if np.isinf(C) else 1.0 / C
        tol, max_iter = float(self.tol), int(self.max_iter)
        reach = np.minimum(bins, k - 1)
        sw_sum = float(np.sum(s * (reach + 1)))
        if not sw_sum > 0.0:
            raise ValueError("the hazard fit has no positive weight")
        levels = np.arange(k)
        step = _block_units(max(k, p))
        blocks = [(a, min(a + step, n)) for a in range(0, n, step)]
        pen = np.r_[np.full(p, lam), np.where(penalized, lam, 0.0)]

        # Start at the pooled empirical hazard of each bin.
        at_risk = np.bincount(reach, weights=s, minlength=k)[::-1].cumsum()[::-1]
        events = np.bincount(bins[bins < k], weights=s[bins < k], minlength=k)[:k]
        pooled = np.clip(events.sum() / max(at_risk.sum(), 1e-300), 1e-6, 1 - 1e-6)
        rate = np.where(at_risk > 0, events / np.where(at_risk > 0, at_risk, 1.0), pooled)
        rate = np.clip(rate, 1e-6, 1 - 1e-6)
        theta = np.linalg.lstsq(M, np.log(rate / (1 - rate)), rcond=None)[0]
        beta = np.zeros(p)
        xb = np.zeros(n)

        def objective(xb_at: FloatArray, beta_at: FloatArray, theta_at: FloatArray) -> float:
            alpha = M @ theta_at
            total = 0.0
            for a, z in blocks:
                eta = xb_at[a:z, None] + alpha
                live = levels <= reach[a:z, None]
                loss = np.logaddexp(0.0, eta) - (levels == bins[a:z, None]) * eta
                total += float(np.sum(s[a:z, None] * np.where(live, loss, 0.0)))
            w = np.r_[beta_at, theta_at]
            return total + 0.5 * float(np.sum(pen * w * w))

        warned = False
        steps = 0
        current = objective(xb, beta, theta)
        for steps in range(1, max_iter + 1):
            alpha = M @ theta
            g_beta = np.zeros(p)
            g_alpha = np.zeros(k)
            h_bb = np.zeros((p, p))
            h_ba = np.zeros((p, k))
            h_aa = np.zeros(k)
            for a, z in blocks:
                eta = xb[a:z, None] + alpha
                live = levels <= reach[a:z, None]
                h = expit(eta)
                weight = np.where(live, s[a:z, None], 0.0)
                residual = weight * (h - (levels == bins[a:z, None]))
                curvature = weight * h * (1.0 - h)
                xs = x[a:z]
                g_beta += xs.T @ residual.sum(axis=1)
                g_alpha += residual.sum(axis=0)
                h_bb += (xs * curvature.sum(axis=1)[:, None]).T @ xs
                h_ba += xs.T @ curvature
                h_aa += curvature.sum(axis=0)
            w = np.r_[beta, theta]
            gradient = np.r_[g_beta, M.T @ g_alpha] + pen * w
            cross = h_ba @ M
            hessian = np.block([[h_bb, cross], [cross.T, M.T @ (h_aa[:, None] * M)]])
            hessian[np.diag_indices_from(hessian)] += pen
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("error", scipy.linalg.LinAlgWarning)
                    direction = -scipy.linalg.solve(hessian, gradient, assume_a="pos")
            except (np.linalg.LinAlgError, scipy.linalg.LinAlgError, scipy.linalg.LinAlgWarning):
                if not warned:
                    _warn(
                        "the logistic Hessian is singular or ill-conditioned (collinear "
                        "columns, such as a bin index beside its indicators without a penalty, "
                        "or columns on very different scales); the fit takes least-squares "
                        "Newton steps, which reach the same probabilities with the minimum-norm "
                        "coefficients on collinear columns. Standardize the covariates if they "
                        "are on very different scales.",
                        ConvergenceWarning,
                        stacklevel=3,
                    )
                    warned = True
                direction = -np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            scaled = gradient / sw_sum
            # The stopping rule of scikit-learn's newton-cholesky on the objective over sw_sum.
            converged = bool(
                np.max(np.abs(scaled), initial=0.0) <= tol
                and -0.5 * float(scaled @ direction) <= tol
            )
            d_beta, d_theta = direction[:p], direction[p:]
            xd = x @ d_beta
            slope = float(gradient @ direction)
            t = 1.0
            accepted = False
            for _ in range(_HALVINGS):
                trial = objective(xb + t * xd, beta + t * d_beta, theta + t * d_theta)
                if trial <= current + _ARMIJO * t * slope + 64 * np.finfo(float).eps * abs(current):
                    accepted = True
                    break
                t *= 0.5
            if accepted:
                beta = beta + t * d_beta
                theta = theta + t * d_theta
                xb = xb + t * xd
                current = trial
            if not accepted and not converged:
                _warn(
                    f"PooledHazardLogistic's line search found no decrease after {_HALVINGS} "
                    f"step halvings at Newton step {steps}, before its tolerance {tol:g}; the "
                    "fit stops at the last accepted coefficients. Standardize the covariates, "
                    "or pass a finite C.",
                    ConvergenceWarning,
                    stacklevel=3,
                )
            if converged or not accepted:
                return beta, theta, steps
        _warn(
            f"PooledHazardLogistic stopped at max_iter={max_iter} Newton steps before its "
            f"tolerance {tol:g}; pass a larger max_iter.",
            ConvergenceWarning,
            stacklevel=3,
        )
        return beta, theta, steps


# ---------------------------------------------------------------------- the density seam


def is_table_free(learner: Any) -> bool:
    """Whether a binned density fits ``learner`` through :meth:`~PooledHazardLogistic.fit_hazards`.

    A type test through the wrappers the library nests around a treatment learner, a training
    share (:class:`~cleverly.learners._training_share._TrainingShare`) and a screen
    (:class:`~cleverly.learners.screeners.ScreenedLearner`), in either order. Never
    ``hasattr``: the screen forwards attributes, and a forwarded ``fit_hazards`` would fit
    without the screen.

    Parameters
    ----------
    learner : Learner
        The treatment learner.

    Returns
    -------
    bool
        Whether it is a :class:`PooledHazardLogistic`, bare or wrapped.
    """
    from ._training_share import _TrainingShare
    from .screeners import ScreenedLearner

    while isinstance(learner, (_TrainingShare, ScreenedLearner)):
        learner = learner.learner
    return isinstance(learner, PooledHazardLogistic)


class _ScreenedHazards:
    """A table-free hazard fit behind a screen's support, fitted on the screened covariates.

    Parameters
    ----------
    support : ndarray of bool
        The covariates the screen kept, over the density's covariate columns.
    model : Learner
        The fitted inner learner.
    """

    hazards_fitted_ = True

    def __init__(self, support: np.ndarray, model: Learner) -> None:
        self.support_ = support
        self.model_ = model
        self.classes_ = getattr(model, "classes_", np.array([0.0, 1.0]))

    def predict_hazards(self, covariates: FloatArray) -> FloatArray:
        """The inner model's hazards at the kept covariates.

        Parameters
        ----------
        covariates : array-like of shape (n, p)
            Every covariate column.

        Returns
        -------
        ndarray
            ``(n, K)`` hazards.
        """
        return np.asarray(self.model_.predict_hazards(np.asarray(covariates)[:, self.support_]))

    def predict_proba(self, X: FloatArray) -> FloatArray:
        """The inner model's probabilities on the table, its covariates screened.

        Parameters
        ----------
        X : array-like of shape (n, columns)
            The table: every covariate, then the bin block.

        Returns
        -------
        ndarray
            ``(n, 2)`` probabilities.
        """
        x = np.asarray(X)
        keep = np.r_[self.support_, np.ones(x.shape[1] - self.support_.size, dtype=bool)]
        return np.asarray(self.model_.predict_proba(x[:, keep]))


def _fit_hazards(
    learner: Learner,
    covariates: FloatArray,
    bins: IntArray,
    n_hazards: int,
    sample_weight: FloatArray | None,
    units: IntArray | None,
    groups: IntArray | None,
) -> Learner:
    from ._fitting import clone_learner
    from ._training_share import _TrainingShare
    from .screeners import ScreenedLearner

    if isinstance(learner, ScreenedLearner):
        # The support of the training units, as learner_for_rows reads it; covariate columns
        # past the screen's (an earlier dose component) are always kept.
        screened = np.asarray(learner.screen.support(units), dtype=bool)
        support = np.ones(np.shape(covariates)[1], dtype=bool)
        support[: screened.size] = screened
        inner = _fit_hazards(
            learner.learner,
            np.asarray(covariates)[:, support],
            bins,
            n_hazards,
            sample_weight,
            units,
            groups,
        )
        return _ScreenedHazards(support, inner)
    model = clone_learner(learner)
    if not isinstance(model, (_TrainingShare, PooledHazardLogistic)):
        raise TypeError(f"{type(model).__name__} fits no hazards without a table")
    model.fit_hazards(
        covariates, bins, n_hazards, sample_weight=sample_weight, units=units, groups=groups
    )
    return model


def fit_hazard_learner(
    learner: Learner,
    covariates: FloatArray,
    bins: IntArray,
    n_hazards: int,
    sample_weight: FloatArray | None = None,
    *,
    units: IntArray | None = None,
    groups: IntArray | None = None,
) -> Learner:
    """Fit a clone of a table-free hazard learner (:func:`is_table_free`) on the units' bins.

    The table-free counterpart of :func:`~cleverly.learners.fit_learner`: it records the fit,
    limits threads and files the fitted learner the same way, and returns a fitted clone whose
    :meth:`~PooledHazardLogistic.predict_hazards` gives the ``(n, K)`` hazards.

    Parameters
    ----------
    learner : Learner
        The treatment learner, bare or wrapped.
    covariates : ndarray
        ``(n, p)`` the training units' covariates.
    bins : ndarray
        ``(n,)`` each unit's bin.
    n_hazards : int
        Hazards ``K``.
    sample_weight : ndarray or None
        ``(n,)`` unit weights.
    units : ndarray or None
        ``(n,)`` each unit's row in the caller's data.
    groups : ndarray or None
        ``(n,)`` each unit's cluster.

    Returns
    -------
    Learner
        The fitted clone.
    """
    from ..utils.random import note_learner_fit
    from ._keeping import file_fit, inside_learner
    from ._threads import thread_limit

    note_learner_fit()
    with thread_limit(), inside_learner():
        model = _fit_hazards(learner, covariates, bins, n_hazards, sample_weight, units, groups)
    file_fit(model)
    return model
