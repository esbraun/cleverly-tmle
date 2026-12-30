r"""A parametric generalized linear model whose score the package can stack.

A Super Learner or a gradient-boosted model has no estimating equation the package can
differentiate, so an estimator that fits one reports no stacked interval. :class:`GLM` is the
declared parametric model: an unpenalized maximum-likelihood fit with a canonical link, whose
design, coefficients, score and information are all public. The sequential g-computation and
IPW estimators of :mod:`cleverly.longitudinal` read them to build the stacked
estimating-equation curve of a fit.

The families follow R's ``glm``:

- ``binomial`` takes a 0/1 label or a fraction in [0, 1], with
  :math:`\mu = \operatorname{expit}(x^\top\beta)`. A fractional target is the quasi-binomial
  fit of R's ``glm(family = quasibinomial())``, whose score :math:`x(y - \mu)` is the binomial
  one.
- ``multinomial`` takes three or more integer labels, with baseline-category logits and the first
  label as the reference.
- ``gaussian`` takes any real target, with :math:`\mu = x^\top\beta` fitted by least squares.

``family="auto"`` reads the target: integer labels give ``binomial`` (two labels) or
``multinomial`` (more), a float target in [0, 1] gives ``binomial``, and any other float target
gives ``gaussian``.

The design is an intercept, then the columns of ``x``, then (with ``interactions`` above one)
every product of two to ``interactions`` distinct columns, in
:func:`itertools.combinations` order. The design reads nothing from the data, so it adds no
estimated step. A column that is a linear combination of earlier columns on the weighted fit rows
is aliased, as R's ``glm`` aliases it: its coefficient is fixed at zero and it leaves the score.
On the followers of a static regimen, for example, an earlier treatment column is constant and
is aliased with the intercept.

A fit, a prediction and the sums of the estimating equation read the design in row blocks, so
none of them holds the ``(n, P)`` design. The two methods that return one row per observation,
:meth:`GLM.score_contributions` and :meth:`GLM.mean_jacobian`, still build it.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from itertools import combinations
from math import comb
from typing import Literal

import numpy as np
from scipy.special import expit as scipy_expit
from sklearn.base import BaseEstimator

from .._typing import BoolArray, FloatArray
from ..exceptions import DataError

__all__ = ["GLM", "GLMFamily"]

#: The families a :class:`GLM` fits.
GLMFamily = Literal["auto", "binomial", "multinomial", "gaussian"]

#: Relative tolerance under which a design column counts as aliased with earlier columns. It is
#: the tolerance of R's ``glm.fit``, ``min(1e-07, control$epsilon / 1000)`` with the default
#: ``epsilon = 1e-8``.
_ALIAS_TOLERANCE = 1e-11
#: How far, relative to the column's size, a row may leave an aliased column's span.
_SPAN_TOLERANCE = 1e-8

#: A linear predictor beyond this magnitude puts a fitted probability within about 1e-13 of 0
#: or 1, where the logistic MLE is at or near separation.
_SEPARATION_ETA = 30.0

#: The most rows of a design block, where the design is narrow enough for that many.
_BLOCK_ROWS = 4096
#: The most elements of a design block of at least as many rows as columns (64 MiB).
_BLOCK_ELEMENTS = 2**23


def _block_rows(n_columns: int) -> int:
    """The rows of one design block, from the design's width alone.

    A block has at least as many rows as columns, so that its QR reduces it. Where the columns
    set the rows, it is no larger than the ``P x P`` information. The size never reads the
    machine or a memory budget, so a fit does not depend on them.
    """
    return max(n_columns, min(_BLOCK_ROWS, _BLOCK_ELEMENTS // n_columns))


def _as_matrix(x: FloatArray) -> FloatArray:
    """``x`` as an ``(n, d)`` float matrix, without a copy where it is one."""
    matrix = np.asarray(x, dtype=float)
    return matrix.reshape(-1, 1) if matrix.ndim == 1 else matrix


def _as_weights(sample_weight: FloatArray | None, n: int) -> FloatArray:
    if sample_weight is None:
        return np.ones(n)
    weights = np.asarray(sample_weight, dtype=float).reshape(-1)
    _check_rows(weights, n, "sample_weight")
    return weights


def _check_rows(values: np.ndarray, n: int, name: str) -> None:
    """Refuse an array of another length, whose extra rows a block sum would leave out."""
    if values.shape[0] != n:
        raise ValueError(f"GLM: {name} has {values.shape[0]} rows, and the design has {n}")


def _expit(eta: FloatArray) -> FloatArray:
    """The logistic function, without overflow at a large negative logit."""
    return np.asarray(scipy_expit(eta), dtype=float)


def _softmax(eta: FloatArray) -> FloatArray:
    """Row softmax of ``(n, K)`` logits, stabilized by the row maximum."""
    shifted = eta - eta.max(axis=1, keepdims=True)
    expd = np.exp(shifted)
    return np.asarray(expd / expd.sum(axis=1, keepdims=True), dtype=float)


class GLM(BaseEstimator):
    """An unpenalized generalized linear model with a canonical link.

    Parameters
    ----------
    family : {"auto", "binomial", "multinomial", "gaussian"}
        The model family. ``"auto"`` chooses from the target, as the module docstring states.
    interactions : int
        The highest order of the products of distinct columns in the design. ``1`` is main
        terms, as R's default ``glm`` formula ``y ~ .``.
    max_iter : int
        The most Newton steps of a binomial or multinomial fit.
    tol : float
        The convergence tolerance on the largest Newton step, relative to one plus the
        largest coefficient.

    Attributes
    ----------
    family_ : str
        The fitted family.
    classes_ : numpy.ndarray
        The labels of a ``binomial`` fit on labels or of a ``multinomial`` fit, in sorted order.
        Absent on a fit of a float target.
    active_ : numpy.ndarray
        The boolean mask of design columns that are not aliased.
    alias_ : numpy.ndarray
        ``(p_active, p_aliased)``: each aliased column as a combination of the active columns
        on the fit rows. :meth:`outside_span` reads it.
    coef_ : numpy.ndarray
        The coefficients of the active columns. ``(p,)`` for ``binomial`` and ``gaussian``, and
        ``(K - 1, p)`` for ``multinomial``, one row per non-reference label.
    n_iter_ : int
        The Newton steps the fit took. Zero for ``gaussian``.

    Examples
    --------
    >>> import numpy as np
    >>> from cleverly.learners import GLM
    >>> x = np.array([[0.0], [0.0], [1.0], [1.0]])
    >>> model = GLM().fit(x, np.array([0.2, 0.4, 0.6, 0.8]))
    >>> model.family_
    'binomial'
    >>> np.round(model.predict(np.array([[0.0], [1.0]])), 6)
    array([0.3, 0.7])
    """

    #: An unpenalized maximum-likelihood fit started from zero: a row of integer weight
    #: ``c`` fits as ``c`` copies of the row (:mod:`cleverly.longitudinal.frequency`).
    frequency_exact = True

    def __init__(
        self,
        family: GLMFamily = "auto",
        interactions: int = 1,
        max_iter: int = 100,
        tol: float = 1e-10,
    ) -> None:
        self.family = family
        self.interactions = interactions
        self.max_iter = max_iter
        self.tol = tol

    # -- design -------------------------------------------------------------------------

    def full_design(self, x: FloatArray) -> FloatArray:
        """The design before aliasing: an intercept, the columns, and their products.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.

        Returns
        -------
        numpy.ndarray
            The ``(n, P)`` design.
        """
        matrix = _as_matrix(x)
        n, d = matrix.shape
        # Column order: on nearly collinear columns Newton's products accumulate more rounding
        # error over a row-ordered block, and more fits then fail to converge.
        out = np.empty((n, self._n_columns(d)), order="F")
        out[:, 0] = 1.0
        out[:, 1 : d + 1] = matrix
        column = d + 1
        for order in range(2, int(self.interactions) + 1):
            for chosen in combinations(range(d), order):
                np.prod(matrix[:, list(chosen)], axis=1, out=out[:, column])
                column += 1
        return out

    def _n_columns(self, n_covariates: int) -> int:
        """The columns of :meth:`full_design` on ``n_covariates`` covariates."""
        return 1 + sum(comb(n_covariates, order) for order in range(1, int(self.interactions) + 1))

    def _blocks(self, x: FloatArray, *, full: bool = False) -> Iterator[tuple[slice, FloatArray]]:
        """The active design (or the full one) in row blocks, each with its rows.

        An ``x`` of no rows gives one empty block, so that a sum or a stack keeps its shape.
        """
        matrix = _as_matrix(x)
        n = matrix.shape[0]
        step = _block_rows(self._n_columns(matrix.shape[1]))
        for start in range(0, max(n, 1), step):
            rows = slice(start, min(start + step, n))
            design = self.full_design(matrix[rows])
            if not full and not np.all(self.active_):
                design = design[:, self.active_]
            yield rows, design

    def design(self, x: FloatArray) -> FloatArray:
        """The design of the active columns, the one the score and the information read.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.

        Returns
        -------
        numpy.ndarray
            The ``(n, p)`` active design.
        """
        return self.full_design(x)[:, self.active_]

    # -- fit ----------------------------------------------------------------------------

    def fit(self, x: FloatArray, y: FloatArray, sample_weight: FloatArray | None = None) -> GLM:
        """Fit the model by maximum likelihood.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.
        y : numpy.ndarray
            The target.
        sample_weight : numpy.ndarray or None
            Nonnegative observation weights. ``None`` weights every row one.

        Returns
        -------
        GLM
            The fitted model.

        Raises
        ------
        DataError
            When a covariate holds NaN or infinity, when the fit
            has no row with positive weight, when a binomial target leaves
            [0, 1], or when the Newton iteration does not converge or reaches separation.
        """
        if int(self.interactions) < 1:
            raise ValueError(f"interactions must be at least 1; got {self.interactions}")
        target = np.asarray(y)
        matrix = _as_matrix(x)
        _check_rows(target, matrix.shape[0], "the target")
        weights = _as_weights(sample_weight, matrix.shape[0])
        if not np.any(weights > 0):
            raise DataError("GLM: no row has positive weight, so the model has no fit rows")
        _refuse_non_finite(matrix, "GLM")
        family = self._resolve_family(target)
        self.family_ = family
        gaussian = family == "gaussian"
        n_columns = self._n_columns(matrix.shape[1])
        response = target.astype(float) if gaussian else None
        factor = _weighted_r(
            (
                (
                    design if response is None else np.column_stack([design, response[rows]]),
                    weights[rows],
                )
                for rows, design in self._blocks(matrix, full=True)
            ),
            n_columns + int(gaussian),
        )
        columns = factor[:, :n_columns]
        self.active_ = _gram_schmidt_keep(columns)
        self.alias_ = _least_squares(
            columns[:, self.active_],
            columns[:, ~self.active_],
            n_rows=int(np.count_nonzero(weights > 0)),
        )
        if gaussian:
            self.coef_ = _least_squares(
                columns[:, self.active_], factor[:, n_columns], n_rows=target.shape[0]
            )
            self.n_iter_ = 0
            return self
        if family == "binomial":
            values = self._binomial_target(target)
            self.coef_, self.n_iter_ = self._newton_binomial(matrix, values, weights)
            return self
        self.classes_ = np.unique(target)
        self.coef_, self.n_iter_ = self._newton_multinomial(matrix, target, weights)
        return self

    def _resolve_family(self, target: np.ndarray) -> str:
        if self.family != "auto":
            if self.family not in ("binomial", "multinomial", "gaussian"):
                raise ValueError(
                    "family must be 'auto', 'binomial', 'multinomial' or 'gaussian'; "
                    f"got {self.family!r}"
                )
            return str(self.family)
        if np.issubdtype(target.dtype, np.integer) or target.dtype == bool:
            return "binomial" if np.unique(target).size <= 2 else "multinomial"
        values = target.astype(float)
        if np.all((values >= 0.0) & (values <= 1.0)):
            return "binomial"
        return "gaussian"

    def _binomial_target(self, target: np.ndarray) -> FloatArray:
        if np.issubdtype(target.dtype, np.integer) or target.dtype == bool:
            labels = np.unique(target)
            self.classes_ = labels
            if labels.size == 1:
                raise DataError(
                    f"GLM: every fit row holds the label {labels[0]!r}, so a binomial model "
                    "has no finite maximum-likelihood estimate"
                )
            if labels.size > 2:
                raise ValueError(
                    f"GLM: family='binomial' takes two labels, and this target holds "
                    f"{labels.size}. Pass family='multinomial' or 'auto'"
                )
            return np.asarray(target == labels[-1], dtype=float)
        values = target.astype(float)
        if np.any((values < 0.0) | (values > 1.0)):
            raise DataError("GLM: a binomial target must lie in [0, 1]")
        return np.asarray(values, dtype=float)

    def _fit_blocks(self, x: FloatArray) -> Callable[[], Iterable[tuple[slice, FloatArray]]]:
        """The active design's blocks, once per Newton step.

        A design of one block is built once and kept, which holds no more than the block.
        """
        if x.shape[0] <= _block_rows(self._n_columns(x.shape[1])):
            held = list(self._blocks(x))
            return lambda: held
        return lambda: self._blocks(x)

    def _newton_binomial(
        self, x: FloatArray, y: FloatArray, weights: FloatArray
    ) -> tuple[FloatArray, int]:
        blocks = self._fit_blocks(x)
        p = int(np.count_nonzero(self.active_))

        def score_and_information(coef: FloatArray) -> tuple[FloatArray, FloatArray]:
            score, information = np.zeros(p), np.zeros((p, p))
            for rows, design in blocks():
                mu = _expit(design @ coef)
                score += design.T @ (weights[rows] * (y[rows] - mu))
                information += _gram(design, weights[rows] * mu * (1.0 - mu))
            return score, information

        coef, steps = self._newton(np.zeros(p), score_and_information, "binomial")
        for rows, design in blocks():
            self._check_separation(design @ coef, weights[rows])
        return coef, steps

    def _newton_multinomial(
        self, x: FloatArray, target: np.ndarray, weights: FloatArray
    ) -> tuple[FloatArray, int]:
        blocks = self._fit_blocks(x)
        shape = (self.classes_.size - 1, int(np.count_nonzero(self.active_)))
        size = shape[0] * shape[1]

        def score_and_information(flat: FloatArray) -> tuple[FloatArray, FloatArray]:
            score, information = np.zeros(shape), np.zeros((size, size))
            for rows, design in blocks():
                probabilities = _softmax(self._multinomial_logits(design, flat.reshape(shape)))
                residual = self._multinomial_residual(target[rows], probabilities, weights[rows])
                score += residual.T @ design
                information += _multinomial_information(design, probabilities, weights[rows])
            return score.reshape(-1), information

        flat, steps = self._newton(np.zeros(size), score_and_information, "multinomial")
        coef = flat.reshape(shape)
        for rows, design in blocks():
            self._check_separation(self._multinomial_logits(design, coef), weights[rows])
        return coef, steps

    def _newton(
        self,
        start: FloatArray,
        score_and_information: Callable[[FloatArray], tuple[FloatArray, FloatArray]],
        family: str,
    ) -> tuple[FloatArray, int]:
        """Newton's method on a concave log-likelihood, stopped by the size of its step.

        A step-size rule, not a score rule, is what detects separation: there the score
        decays towards zero while the coefficients keep growing by a step of order one, so
        the iteration runs out of steps and raises. A finite maximum makes the steps shrink
        quadratically, so the last step leaves the score at rounding error.
        """
        coef = start
        for step in range(1, int(self.max_iter) + 1):
            score, information = score_and_information(coef)
            move = _solve(information, score)
            coef = coef + move
            if np.max(np.abs(move)) <= self.tol * (1.0 + np.max(np.abs(coef))):
                return coef, step
        raise DataError(
            f"GLM: the {family} fit did not converge in {self.max_iter} Newton steps. The "
            "usual cause is separation: a design cell whose rows all hold one label, where no "
            "maximum-likelihood estimate exists. Pool sparse covariate levels or lower "
            "interactions="
        )

    @staticmethod
    def _multinomial_logits(design: FloatArray, coef: FloatArray) -> FloatArray:
        return np.column_stack([np.zeros(design.shape[0]), design @ coef.T])

    def _multinomial_residual(
        self, target: np.ndarray, probabilities: FloatArray, weights: FloatArray
    ) -> FloatArray:
        """``(n, K - 1)`` weighted residuals of the labels after the reference."""
        indicator = (target.reshape(-1, 1) == self.classes_.reshape(1, -1)).astype(float)
        return np.asarray((indicator - probabilities)[:, 1:] * weights[:, None], dtype=float)

    @staticmethod
    def _check_separation(eta: FloatArray, weights: FloatArray) -> None:
        if np.any(np.abs(eta[weights > 0]) > _SEPARATION_ETA):
            raise DataError(
                "GLM: a fitted probability is within 1e-13 of 0 or 1, so the logistic fit is "
                "at separation and its maximum-likelihood estimate is not finite. Pool sparse "
                "covariate levels or lower interactions="
            )

    # -- prediction ---------------------------------------------------------------------

    def linear_predictor(self, x: FloatArray) -> FloatArray:
        """The linear predictor: ``(n,)``, or ``(n, K)`` logits for ``multinomial``.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.

        Returns
        -------
        numpy.ndarray
            The linear predictor.
        """
        if self.family_ == "multinomial":
            logits = self.design_dot(x, self.coef_.T)
            return np.column_stack([np.zeros(logits.shape[0]), logits])
        return self.design_dot(x, self.coef_)

    def predict(self, x: FloatArray) -> FloatArray:
        """The fitted mean: the probability of the last label for ``binomial``.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.

        Returns
        -------
        numpy.ndarray
            The ``(n,)`` mean. A ``multinomial`` fit returns the most probable label.
        """
        eta = self.linear_predictor(x)
        if self.family_ == "gaussian":
            return eta
        if self.family_ == "binomial":
            return _expit(eta)
        return np.asarray(self.classes_[np.argmax(eta, axis=1)])

    def predict_proba(self, x: FloatArray) -> FloatArray:
        """The label probabilities, one column per label of :attr:`classes_`.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.

        Returns
        -------
        numpy.ndarray
            The ``(n, K)`` probabilities.
        """
        eta = self.linear_predictor(x)
        if self.family_ == "multinomial":
            return _softmax(eta)
        if self.family_ != "binomial":
            raise AttributeError("a gaussian GLM has no predict_proba")
        if getattr(self, "classes_", np.array([0, 1])).size == 1:
            return np.ones((eta.shape[0], 1))
        positive = _expit(eta)
        return np.column_stack([1.0 - positive, positive])

    # -- estimating equation ------------------------------------------------------------

    def outside_span(self, x: FloatArray) -> BoolArray:
        """Whether each row leaves the span the fit rows give the aliased columns.

        An aliased column has no coefficient of its own. On the fit rows it is a combination of
        the active columns, so a prediction there is determined. A row where the column departs
        from that combination is predicted as if the column had no effect, which the data
        cannot support.

        Parameters
        ----------
        x : FloatArray
            The design rows to check, before the intercept and products.

        Returns
        -------
        BoolArray
            ``True`` on each row that leaves the span.
        """
        outside = np.zeros(_as_matrix(x).shape[0], dtype=bool)
        if np.all(self.active_):
            return outside
        for rows, full in self._blocks(x, full=True):
            aliased = full[:, ~self.active_]
            residual = aliased - full[:, self.active_] @ self.alias_
            scale = np.maximum(1.0, np.abs(aliased))
            outside[rows] = np.any(np.abs(residual) > _SPAN_TOLERANCE * scale, axis=1)
        return outside

    def design_dot(self, x: FloatArray, coefficients: FloatArray) -> FloatArray:
        """The active design times ``coefficients``, without holding the design.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.
        coefficients : numpy.ndarray
            ``(p,)``, or ``(p, k)`` for ``k`` products, over the active columns.

        Returns
        -------
        numpy.ndarray
            The ``(n,)`` or ``(n, k)`` product.
        """
        right = np.asarray(coefficients, dtype=float)
        out = np.empty((_as_matrix(x).shape[0], *right.shape[1:]))
        for rows, design in self._blocks(x):
            out[rows] = design @ right
        return out

    def design_tdot(self, x: FloatArray, values: FloatArray) -> FloatArray:
        """The transposed active design times ``values``, without holding the design.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.
        values : numpy.ndarray
            ``(n,)``, or ``(n, k)`` for ``k`` products, over the rows.

        Returns
        -------
        numpy.ndarray
            The ``(p,)`` or ``(p, k)`` product.
        """
        right = np.asarray(values, dtype=float)
        _check_rows(right, _as_matrix(x).shape[0], "values")
        out = np.zeros((int(np.count_nonzero(self.active_)), *right.shape[1:]))
        for rows, design in self._blocks(x):
            out += design.T @ right[rows]
        return out

    @property
    def n_parameters(self) -> int:
        """The count of free coefficients."""
        return int(np.asarray(self.coef_).size)

    def mean_jacobian(self, x: FloatArray) -> FloatArray:
        r"""The derivative of the fitted mean in the coefficients.

        For ``binomial`` and ``gaussian`` it is :math:`\mu'(\eta)\, x`, an ``(n, p)`` array.
        For ``multinomial`` it is the ``(n, K, (K - 1) p)`` derivative of each label's
        probability, in the order of ``coef_.reshape(-1)``.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.

        Returns
        -------
        numpy.ndarray
            The Jacobian.
        """
        design = self.design(x)
        if self.family_ == "gaussian":
            return design
        if self.family_ == "binomial":
            mu = _expit(design @ self.coef_)
            return design * (mu * (1.0 - mu))[:, None]
        probabilities = _softmax(self._multinomial_logits(design, self.coef_))
        n, n_classes = probabilities.shape
        p = design.shape[1]
        out = np.zeros((n, n_classes, (n_classes - 1) * p))
        for label in range(n_classes):
            for other in range(1, n_classes):
                delta = 1.0 if label == other else 0.0
                factor = probabilities[:, label] * (delta - probabilities[:, other])
                out[:, label, (other - 1) * p : other * p] = factor[:, None] * design
        return out

    def score_contributions(
        self, x: FloatArray, y: FloatArray, sample_weight: FloatArray | None = None
    ) -> FloatArray:
        """Each row's weighted score at the fitted coefficients, ``(n, n_parameters)``.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.
        y : numpy.ndarray
            The target, coded as at the fit.
        sample_weight : numpy.ndarray or None
            The weights; a row the fit did not read takes weight zero.

        Returns
        -------
        numpy.ndarray
            The score rows. Their sum is zero on the fit rows, to the fit's tolerance.
        """
        residual = self.score_residual(x, y, sample_weight)
        design = self.design(x)
        if self.family_ == "multinomial":
            return np.asarray(
                (residual[:, :, None] * design[:, None, :]).reshape(design.shape[0], -1),
                dtype=float,
            )
        return np.asarray(design * residual[:, None], dtype=float)

    def score_residual(
        self, x: FloatArray, y: FloatArray, sample_weight: FloatArray | None = None
    ) -> FloatArray:
        """Each row's factor of its score: the weight times the target less its fitted mean.

        A row of :meth:`score_contributions` is this factor times the row's active design, so
        :meth:`design_tdot` of it is the summed score.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates.
        y : numpy.ndarray
            The target, coded as at the fit.
        sample_weight : numpy.ndarray or None
            The weights; a row the fit did not read takes weight zero.

        Returns
        -------
        numpy.ndarray
            ``(n,)`` for ``binomial`` and ``gaussian``. ``(n, K - 1)`` for ``multinomial``, one
            column per row of :attr:`coef_`.
        """
        target = np.asarray(y)
        weights = _as_weights(sample_weight, target.shape[0])
        if self.family_ == "multinomial":
            return self._multinomial_residual(target, self.predict_proba(x), weights)
        if self.family_ == "binomial" and hasattr(self, "classes_") and self.classes_.size == 2:
            values = np.asarray(target == self.classes_[-1], dtype=float)
        else:
            values = target.astype(float)
        return np.asarray(weights * (values - self.predict(x)), dtype=float)

    def information(self, x: FloatArray, sample_weight: FloatArray | None = None) -> FloatArray:
        """The negative derivative of the summed score, ``(n_parameters, n_parameters)``.

        Parameters
        ----------
        x : numpy.ndarray
            The ``(n, d)`` covariates of the fit rows.
        sample_weight : numpy.ndarray or None
            The weights; zero on rows the fit did not read.

        Returns
        -------
        numpy.ndarray
            The information matrix (not divided by n).
        """
        weights = _as_weights(sample_weight, _as_matrix(x).shape[0])
        total = np.zeros((self.n_parameters, self.n_parameters))
        for rows, design in self._blocks(x):
            if self.family_ == "gaussian":
                total += _gram(design, weights[rows])
            elif self.family_ == "binomial":
                mu = _expit(design @ self.coef_)
                total += _gram(design, weights[rows] * mu * (1.0 - mu))
            else:
                probabilities = _softmax(self._multinomial_logits(design, self.coef_))
                total += _multinomial_information(design, probabilities, weights[rows])
        return total


def _gram(design: FloatArray, factor: FloatArray) -> FloatArray:
    """``design.T @ diag(factor) @ design``.

    The one symmetric product of ``sqrt(factor) * design`` is about 15% faster per fit, but on
    nearly collinear columns more binomial fits then fail to converge.
    """
    return np.asarray((design * factor[:, None]).T @ design, dtype=float)


def _multinomial_information(
    design: FloatArray, probabilities: FloatArray, weights: FloatArray
) -> FloatArray:
    """The baseline-category information, blocks ordered as ``coef_.reshape(-1)``."""
    n_classes = probabilities.shape[1]
    p = design.shape[1]
    info = np.zeros(((n_classes - 1) * p, (n_classes - 1) * p))
    for row in range(1, n_classes):
        for col in range(1, n_classes):
            delta = 1.0 if row == col else 0.0
            factor = weights * probabilities[:, row] * (delta - probabilities[:, col])
            block = (design * factor[:, None]).T @ design
            info[(row - 1) * p : row * p, (col - 1) * p : col * p] = block
    return info


def _solve(info: FloatArray, score: FloatArray) -> FloatArray:
    try:
        return np.asarray(np.linalg.solve(info, score), dtype=float)
    except np.linalg.LinAlgError as error:
        raise DataError(
            "GLM: the information matrix is singular, so the Newton step is undefined. The "
            "usual cause is separation or a design cell with no row"
        ) from error


def _least_squares(design: FloatArray, target: FloatArray, *, n_rows: int) -> FloatArray:
    """Least squares on the ``R`` factor of a design of ``n_rows`` rows.

    ``R`` has the singular values of the design and far fewer rows. NumPy's default rank rule
    cuts at ``eps`` times the larger dimension, so the dimension is the design's, not ``R``'s.
    """
    cut = float(np.finfo(float).eps) * max(n_rows, design.shape[1])
    solution, *_ = np.linalg.lstsq(design, target, rcond=cut)
    return np.asarray(solution, dtype=float)


def _refuse_non_finite(x: FloatArray, owner: str) -> None:
    """Refuse a covariate holding NaN or infinity.

    A non-finite column would otherwise read as aliased (its norm is not a number) and drop out
    of the fit without a word.
    """
    matrix = x.reshape(-1, 1) if x.ndim == 1 else x
    bad = np.zeros(matrix.shape[1], dtype=bool)
    step = _block_rows(max(matrix.shape[1], 1))
    for start in range(0, matrix.shape[0], step):
        bad |= ~np.isfinite(matrix[start : start + step]).all(axis=0)
    if bad.any():
        columns = np.flatnonzero(bad).tolist()
        raise DataError(
            f"{owner}: covariate column(s) {columns} hold NaN or infinite values. "
            "Impute or drop them before the fit; the model does not treat missing values."
        )


def _active_columns(design: FloatArray, weights: FloatArray) -> BoolArray:
    """Keep each column unless it is a combination of the kept earlier columns.

    The weighted Gram-Schmidt order of R's pivoting QR with ``glm.fit``'s tolerance: a column whose
    residual norm, after projection on the kept columns over the rows with positive weight, is
    below the tolerance times its own norm is aliased.
    """
    rows = weights > 0
    root = np.sqrt(weights[rows])
    return _gram_schmidt_keep(design[rows] * root[:, None])


def _active_columns_blocked(
    blocks: Iterable[tuple[FloatArray, FloatArray]], n_columns: int
) -> BoolArray:
    """:func:`_active_columns` of a design held as row blocks, without stacking them.

    ``blocks`` yields ``(design rows, weights)``.  Rows of weight at most zero are dropped
    before the square root, as :func:`_active_columns` drops them.  The ``R`` factor of the
    weighted design comes from a tall-skinny Householder QR (each block's ``R`` stacked under
    the running one and re-factored), and the Gram-Schmidt loop of :func:`_active_columns`
    runs on its columns.  ``R^T R`` is the weighted Gram matrix, so the loop reads the same
    inner products; the decisions agree except within rounding of the ``1e-11`` relative
    residual.  Memory is one block and ``O(n_columns^2)``.
    """
    return _gram_schmidt_keep(_weighted_r(blocks, n_columns))


def _weighted_r(blocks: Iterable[tuple[FloatArray, FloatArray]], n_columns: int) -> FloatArray:
    """The ``R`` factor of ``sqrt(weights) * design`` over the rows of positive weight."""
    running = np.zeros((0, n_columns))
    for design, weights in blocks:
        rows = weights > 0
        if not rows.any():
            continue
        matrix = design[rows] * np.sqrt(weights[rows])[:, None]
        if running.shape[0]:
            matrix = np.vstack([running, matrix])
        running = np.linalg.qr(matrix, mode="r")
        del matrix
    return running


def _gram_schmidt_keep(matrix: FloatArray) -> BoolArray:
    """The kept columns of the weighted Gram-Schmidt loop of :func:`_active_columns`."""
    keep = np.zeros(matrix.shape[1], dtype=bool)
    basis: list[FloatArray] = []
    for column in range(matrix.shape[1]):
        vector = matrix[:, column].copy()
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            continue
        for unit in basis:
            vector -= (unit @ vector) * unit
        residual = float(np.linalg.norm(vector))
        if residual > _ALIAS_TOLERANCE * norm:
            basis.append(vector / residual)
            keep[column] = True
    return keep
