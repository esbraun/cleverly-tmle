"""Unpenalized logistic GLMs on a declared, fixed feature map.

The two learners here fit the nuisance models whose coefficients a stacked estimating
equation can carry. Each fit is the maximum-likelihood solution of a logistic model on a
feature map fixed before the fit, so the fitted coefficients solve one known score
equation. The per-arm outcome-adaptive C-TMLE reads those coefficients from each model's
``diagnostics_``.

The feature maps are a fixed vocabulary, not a callable: a callable can depend on the data
(knots at sample quantiles), and then the score equation no longer has a fixed form.

Both learners solve Newton steps on internally equilibrated columns: each column is scaled to
unit root mean square, and the coefficients are mapped back. The convergence and conditioning
tests are therefore invariant to the scale of a column. For a polynomial mechanism, a
numerical failure triggers one retry on powers of the centered, scaled logit. A fit that
still does not converge, or whose equilibrated information matrix has a reciprocal
condition number below
:data:`MIN_RECIPROCAL_CONDITION`, raises :class:`~cleverly.exceptions.DataError`. Separation
and deficient rank are checked on positive-weight knots before a polynomial solve.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np
from numpy.polynomial import Polynomial
from scipy.special import expit, logit
from sklearn.base import BaseEstimator

from .._typing import FloatArray
from ..exceptions import DataError

__all__ = [
    "MIN_RECIPROCAL_CONDITION",
    "OutcomeFeatures",
    "ParametricFitDiagnostics",
    "ParametricMechanism",
    "ParametricOutcome",
    "logistic_newton",
    "parametric_outcomes",
]

MIN_RECIPROCAL_CONDITION = 1e-12
"""The smallest reciprocal condition number of the equilibrated information matrix."""

OutcomeFeatures = Literal["main_terms", "arm_interactions", "arm_interactions_no_intercept"]
"""The outcome feature maps.

``D`` is the outcome design ``[I, W]`` with ``arm_columns`` treatment columns ``I`` first.

* ``"main_terms"``: ``[1, I, W]``.
* ``"arm_interactions"``: ``[1, I, W, I x W]``.
* ``"arm_interactions_no_intercept"``: ``[I, W, I x W]``. Its reference arm has no
  intercept, so on most laws that arm's outcome model is wrong.
"""

_OUTCOME_FEATURES: tuple[str, ...] = (
    "main_terms",
    "arm_interactions",
    "arm_interactions_no_intercept",
)
_MAX_ITERATIONS = 100
_STEP_TOLERANCE = 1e-12
_MAX_HALVINGS = 50


_Retry = tuple[float, float, tuple[float, ...]]


@dataclass(frozen=True)
class ParametricFitDiagnostics:
    """What one parametric fit reports.

    Parameters
    ----------
    learner : str
        The learner class name.
    coef : tuple of float
        The fitted coefficients on the original feature scale, intercept first.
    converged : bool
        Whether Newton's method met its step tolerance. A fit that did not converge raises,
        so a stored entry always reads ``True``.
    score_norm : float
        The largest absolute weighted mean score on the original features.
    iterations : int
        The Newton steps taken.
    reciprocal_condition : float
        The reciprocal condition number in the coordinates used by Newton's method.
    retry : tuple or None, optional
        For a recovered polynomial, the weighted mean and standard deviation of the
        training logits and the tuple of coefficients in those coordinates. Otherwise
        ``None``. Iterations and conditioning describe the successful solve.
    """

    learner: str
    coef: tuple[float, ...]
    converged: bool
    score_norm: float
    iterations: int
    reciprocal_condition: float
    retry: _Retry | None = None


def _deviance(
    z: FloatArray, y: FloatArray, w: FloatArray, beta: FloatArray, offset: FloatArray | float = 0.0
) -> float:
    """The weighted binomial deviance of a logistic fit, finite at fitted values of 0 or 1."""
    eta = z @ beta + offset
    # log(1 + exp(eta)) - y eta, the negative log likelihood of a quasi-binomial row.
    return float(np.sum(w * (np.logaddexp(0.0, eta) - y * eta)))


def logistic_newton(
    z: FloatArray,
    y: FloatArray,
    w: FloatArray,
    *,
    label: str,
    offset: FloatArray | None = None,
) -> tuple[FloatArray, ParametricFitDiagnostics]:
    """The weighted maximum-likelihood logistic fit of ``y`` on ``z``.

    ``y`` may be fractional in ``[0, 1]``: the score ``z (y - expit(z' beta))`` is the
    quasi-binomial one. Newton's method runs on columns scaled to unit root mean square, with
    step halving when a step raises the deviance. With ``offset`` the linear predictor is
    ``offset + z' beta``, a fixed known term the fit does not estimate: the EP learner's
    debiasing regression (:mod:`cleverly.estimators.ep`) carries the initial fit's logit there.

    Parameters
    ----------
    z : ndarray
        ``(n, p)``, the feature matrix, with its intercept column if any.
    y : ndarray
        ``(n,)``, the target in ``[0, 1]``.
    w : ndarray
        ``(n,)``, nonnegative row weights.
    label : str
        The learner name the diagnostics and any error report.
    offset : ndarray or None
        ``(n,)``, a known term of the linear predictor; ``None`` fits without one.

    Returns
    -------
    tuple
        The coefficients on the original scale, and the fit's diagnostics.

    Raises
    ------
    DataError
        If Newton's method does not converge, or the equilibrated information matrix is
        numerically singular.
    """
    z = np.asarray(z, dtype=float)
    y = np.asarray(y, dtype=float).reshape(-1)
    w = np.asarray(w, dtype=float).reshape(-1)
    total = float(np.sum(w))
    if total <= 0.0:
        raise DataError(f"{label} has no row with positive weight to fit")
    if np.any((y < 0.0) | (y > 1.0)) or not np.all(np.isfinite(y)):
        raise DataError(f"{label} needs a target in [0, 1]")
    known: FloatArray | float = 0.0
    if offset is not None:
        known = np.asarray(offset, dtype=float).reshape(-1)
        if known.shape != y.shape or not np.all(np.isfinite(known)):
            raise DataError(f"{label} needs one finite offset per row")
    scale = np.sqrt(np.sum(w[:, None] * z**2, axis=0) / total)
    scale = np.where(scale > 0.0, scale, 1.0)
    zs = z / scale
    beta = np.zeros(zs.shape[1])
    deviance = _deviance(zs, y, w, beta, known)
    converged = False
    iterations = 0
    rcond = 0.0
    for iterations in range(1, _MAX_ITERATIONS + 1):  # noqa: B007 - read after the loop
        mean = expit(zs @ beta + known)
        score = zs.T @ (w * (y - mean)) / total
        information = (zs * (w * mean * (1.0 - mean))[:, None]).T @ zs / total
        rcond = _reciprocal_condition(information)
        if rcond < MIN_RECIPROCAL_CONDITION:
            break
        step = np.linalg.solve(information, score)
        candidate = beta + step
        candidate_deviance = _deviance(zs, y, w, candidate, known)
        halvings = 0
        while candidate_deviance > deviance + 1e-12 * max(1.0, abs(deviance)):
            halvings += 1
            if halvings > _MAX_HALVINGS:
                break
            step = step / 2.0
            candidate = beta + step
            candidate_deviance = _deviance(zs, y, w, candidate, known)
        beta, deviance = candidate, candidate_deviance
        if np.max(np.abs(step)) < _STEP_TOLERANCE * max(1.0, float(np.max(np.abs(beta)))):
            converged = True
            break
    mean = expit(zs @ beta + known)
    score = zs.T @ (w * (y - mean)) / total
    information = (zs * (w * mean * (1.0 - mean))[:, None]).T @ zs / total
    rcond = _reciprocal_condition(information)
    if rcond < MIN_RECIPROCAL_CONDITION:
        raise DataError(
            f"{label}: the information matrix is numerically singular (reciprocal condition "
            f"{rcond:.3g} below {MIN_RECIPROCAL_CONDITION:g}). The usual cause is separation: "
            "a feature combination predicts the target exactly, so the maximum-likelihood "
            "fit does not exist. A collinear feature map has the same effect."
        )
    if not converged:
        raise DataError(
            f"{label}: Newton's method did not converge in {_MAX_ITERATIONS} steps. The usual "
            "cause is separation: a feature combination predicts the target exactly, so the "
            "maximum-likelihood fit does not exist."
        )
    coef = beta / scale
    raw_score = z.T @ (w * (y - expit(z @ coef + known))) / total
    diagnostics = ParametricFitDiagnostics(
        learner=label,
        coef=tuple(float(value) for value in coef),
        converged=True,
        score_norm=float(np.max(np.abs(raw_score))),
        iterations=iterations,
        reciprocal_condition=rcond,
    )
    return coef, diagnostics


def _reciprocal_condition(matrix: FloatArray) -> float:
    """``min / max`` eigenvalue of a symmetric positive semidefinite matrix, 0 if degenerate."""
    if not np.all(np.isfinite(matrix)):
        return 0.0
    values = np.linalg.eigvalsh(matrix)
    top = float(values[-1])
    if top <= 0.0:
        return 0.0
    return max(float(values[0]), 0.0) / top


def _fit_target(y: Any) -> FloatArray:
    return np.asarray(y, dtype=float).reshape(-1)


def _fit_weights(sample_weight: Any, n: int) -> FloatArray:
    if sample_weight is None:
        return np.ones(n)
    weights = np.asarray(sample_weight, dtype=float).reshape(-1)
    if weights.shape != (n,) or np.any(weights < 0.0) or not np.all(np.isfinite(weights)):
        raise DataError("sample_weight must hold one finite, nonnegative weight per row")
    return weights


_LABEL = "ParametricMechanism"
_UNRESOLVED = (
    f"{_LABEL}: the centered polynomial fit is numerically unresolved. "
    "Check the spread and weights."
)


def _admit(v: FloatArray, y: FloatArray, degree: int) -> None:
    """Count the roots required by weak separation on the positive-weight knots."""
    order = np.argsort(v)
    knots, starts = np.unique(v[order], return_index=True)
    labels = y[order]
    ones = np.minimum.reduceat(labels, starts) == 1
    zeros = np.maximum.reduceat(labels, starts) == 0
    pure = np.flatnonzero(ones | zeros)
    # Each mixed knot forces a root. Add one between consecutive pure knots
    # whenever the forced roots would give the wrong sign change.
    mixed = np.diff(pure) - 1
    flips = np.diff(ones[pure])
    roots = knots.size - pure.size + np.count_nonzero((mixed % 2) != flips)
    if pure.size and roots <= degree:
        raise DataError(
            f"{_LABEL}: complete or quasi-complete separation on positive-weight rows."
            " No finite maximum exists."
        )
    if knots.size <= degree:
        raise DataError(
            f"{_LABEL}: singular polynomial design."
            " Too few distinct positive-weight logits for this degree."
        )


def _powers(v: FloatArray, m: float, s: float, degree: int) -> FloatArray:
    u = (v - m) / s
    return np.column_stack([u**j for j in range(degree + 1)])


def _centered_basis(phi: FloatArray, retry: _Retry) -> FloatArray:
    m, s, b = retry
    return _powers(phi[:, 1], m, s, len(b) - 1)


def _centered_derivative(basis: FloatArray, derivative: FloatArray, s: float) -> FloatArray:
    slopes = np.arange(1, basis.shape[1]) * basis[:, :-1] / s
    return np.column_stack((np.zeros(len(basis)), slopes * derivative[:, 1, None]))


def _check_resolution(v: FloatArray, u: FloatArray, s: float, b: FloatArray) -> None:
    rho = np.finfo(float).eps * np.max(abs(v) + 1 + np.exp(v))
    slope = np.zeros_like(u)
    for j in range(1, len(b)):
        slope += j * b[j] * u ** (j - 1)
    noise = rho * np.max(abs(slope)) / s
    if not np.isfinite(noise):
        raise FloatingPointError
    if s <= 16 * rho or noise > 1e-8:
        raise DataError(
            f"{_LABEL}: the fitted polynomial is unresolved at the rounding scale"
            " of the input predictions."
        )


def _retry_polynomial(
    z: FloatArray, y: FloatArray, w: FloatArray
) -> tuple[FloatArray, ParametricFitDiagnostics]:
    v = z[:, 1]
    t = w / w.max()
    m = float(np.average(v, weights=t))
    s = float(np.sqrt(np.average((v - m) ** 2, weights=t)))
    if np.any(t <= 0) or not 0 < s < np.inf:
        raise FloatingPointError
    basis = _powers(v, m, s, z.shape[1] - 1)
    try:
        b, info = logistic_newton(basis, y, t, label=_LABEL)
    except DataError as exc:
        raise DataError(_UNRESOLVED) from exc
    eta = basis @ b
    rms = np.sqrt(np.average(basis**2, axis=0, weights=t))
    if not np.all(np.isfinite(eta)) or not np.all(np.isfinite(rms) & (rms > 0)):
        raise FloatingPointError
    p = expit(eta)
    scaled = basis / rms
    h = scaled.T @ ((t * p * (1 - p))[:, None] * scaled) / t.sum()
    residual = t * (y - p)
    if not _reciprocal_condition(h) >= MIN_RECIPROCAL_CONDITION:
        raise FloatingPointError
    correction = scaled @ np.linalg.solve(h, scaled.T @ residual / t.sum())
    if not np.max(abs(correction)) <= 1e-8:
        raise FloatingPointError
    _check_resolution(v, basis[:, 1], s, b)
    expanded = Polynomial(b)(Polynomial([-m / s, 1 / s])).coef
    coef = np.asarray(np.pad(expanded, (0, len(b) - len(expanded))), dtype=float)
    score = z.T @ residual / t.sum()
    if not np.all(np.isfinite(coef)) or not np.all(np.isfinite(score)):
        raise FloatingPointError
    return coef, replace(
        info,
        coef=tuple(map(float, coef)),
        score_norm=float(np.max(abs(score))),
        retry=(m, s, tuple(map(float, b))),
    )


def _fit_polynomial(
    z: FloatArray, y: FloatArray, w: FloatArray
) -> tuple[FloatArray, ParametricFitDiagnostics]:
    if len(y) != len(z):
        raise DataError(f"{_LABEL}: expected one target per row.")
    with np.errstate(all="ignore"):
        total = w.sum()
        if total <= 0:
            raise DataError(f"{_LABEL} has no row with positive weight to fit")
        if np.any((y < 0) | (y > 1)) or not np.all(np.isfinite(y)):
            raise DataError(f"{_LABEL} needs a target in [0, 1]")
        if not np.all(np.isfinite(z)) or not np.isfinite(total):
            raise DataError(f"{_LABEL}: nonfinite polynomial design or total weight.")
        positive = w > 0
        _admit(z[positive, 1], y[positive], z.shape[1] - 1)
        # All data checks above precede the no-offset solve. Only its two
        # numerical exits remain possible here.
        try:
            return logistic_newton(z, y, w, label=_LABEL)
        except (DataError, np.linalg.LinAlgError):
            pass
    with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
        try:
            return _retry_polynomial(z[positive], y[positive], w[positive])
        except (ArithmeticError, np.linalg.LinAlgError) as exc:
            raise DataError(_UNRESOLVED) from exc


class _ParametricLogistic(BaseEstimator):
    """The shared fit and prediction of the two parametric learners."""

    coef_: FloatArray
    classes_: FloatArray
    diagnostics_: ParametricFitDiagnostics

    def design_matrix(self, x: Any) -> FloatArray:  # pragma: no cover - overridden
        """The feature matrix of ``x``, intercept first."""
        raise NotImplementedError

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> _ParametricLogistic:
        """Fit the logistic model by Newton's method.

        The exact ParametricMechanism class checks separation and rank at distinct
        clipped logits with positive weight. After numerical failure it retries once
        in weighted standard coordinates, checking the full next Newton correction
        and sensitivity to rounding of the training predictions.

        Parameters
        ----------
        x : array-like
            ``(n, d)``, the design.
        y : array-like
            ``(n,)``, a binary target or a target in ``[0, 1]``.
        sample_weight : array-like, optional
            ``(n,)``, nonnegative row weights.

        Returns
        -------
        _ParametricLogistic
            The fitted learner.

        Raises
        ------
        DataError
            If the design is singular, the sample separates, the fit does not converge
            or the retry cannot resolve the fitted logits.
        """
        if type(self) is ParametricMechanism:
            with np.errstate(all="ignore"):
                z = self.design_matrix(x)
        else:
            z = self.design_matrix(x)
        target = _fit_target(y)
        weights = _fit_weights(sample_weight, z.shape[0])
        if type(self) is ParametricMechanism:
            coef, diagnostics = _fit_polynomial(z, target, weights)
        else:
            coef, diagnostics = logistic_newton(z, target, weights, label=type(self).__name__)
        self.coef_ = coef
        self.classes_ = np.array([0, 1])
        self.converged_ = diagnostics.converged
        self.score_norm_ = diagnostics.score_norm
        self.diagnostics_ = diagnostics
        return self

    def predict(self, x: Any) -> FloatArray:
        """The fitted mean ``expit(features(x)' coef)``.

        Parameters
        ----------
        x : array-like
            ``(n, d)``, the design.

        Returns
        -------
        ndarray
            ``(n,)``, the fitted mean.
        """
        if type(self) is ParametricMechanism and self.diagnostics_.retry is not None:
            retry = self.diagnostics_.retry
            with np.errstate(all="ignore"):
                raw = self.design_matrix(x)
                basis = _centered_basis(raw, retry)
                eta = basis @ np.asarray(retry[2])
            if not np.all(np.isfinite(raw)) or not np.all(np.isfinite(eta)):
                raise DataError(_UNRESOLVED)
            return np.asarray(expit(eta), dtype=float)
        return np.asarray(expit(self.design_matrix(x) @ self.coef_), dtype=float)

    def predict_proba(self, x: Any) -> FloatArray:
        """``[1 - mean, mean]`` for the classes ``[0, 1]``.

        Parameters
        ----------
        x : array-like
            ``(n, d)``, the design.

        Returns
        -------
        ndarray
            ``(n, 2)``, the class probabilities.
        """
        mean = self.predict(x)
        return np.column_stack([1.0 - mean, mean])


class ParametricOutcome(_ParametricLogistic):
    """An unpenalized logistic GLM of the outcome on a declared feature map.

    The target is binary, or an outcome already scaled to ``[0, 1]`` (a quasi-binomial fit).
    ``predict`` returns the fitted mean, and ``predict_proba`` returns it as the class 1
    column.

    Parameters
    ----------
    features : {"main_terms", "arm_interactions", "arm_interactions_no_intercept"}
        The feature map of :data:`OutcomeFeatures`.
    arm_columns : int
        The number of treatment columns that lead the outcome design: 1 for a binary
        treatment, ``K - 1`` for ``K`` arms. A fit refuses a value that differs from the
        width of the treatment block of its data, with
        :class:`~cleverly.exceptions.MethodConfigurationError`, wherever the learner sits:
        bare, in a library, or inside a wrapper.

    Attributes
    ----------
    coef_ : ndarray
        The fitted coefficients, in the column order of :meth:`design_matrix`.
    diagnostics_ : ParametricFitDiagnostics
        The fit's coefficients, convergence and conditioning.
    """

    def __init__(self, features: OutcomeFeatures = "arm_interactions", arm_columns: int = 1):
        self.features = features
        self.arm_columns = arm_columns

    def design_matrix(self, x: Any) -> FloatArray:
        """The outcome feature matrix of the design ``x``, intercept first.

        Parameters
        ----------
        x : array-like
            ``(n, d)``, the outcome design ``[I, W]`` with :attr:`arm_columns` leading
            treatment columns.

        Returns
        -------
        ndarray
            The feature matrix of :data:`OutcomeFeatures`.

        Raises
        ------
        ValueError
            If the feature map is not in the vocabulary, or the design has no covariate
            column.
        """
        if self.features not in _OUTCOME_FEATURES:
            raise ValueError(
                f"features must be one of {', '.join(map(repr, _OUTCOME_FEATURES))}; "
                f"got {self.features!r}"
            )
        k = int(self.arm_columns)
        matrix = np.asarray(x, dtype=float)
        if matrix.ndim != 2 or k < 1 or matrix.shape[1] <= k:
            raise ValueError(
                f"the outcome design needs {k} treatment column(s) followed by at least one "
                f"covariate; got shape {matrix.shape}"
            )
        arms = matrix[:, :k]
        covariates = matrix[:, k:]
        ones = np.ones((matrix.shape[0], 1))
        if self.features == "main_terms":
            return np.column_stack([ones, arms, covariates])
        products = (arms[:, :, None] * covariates[:, None, :]).reshape(matrix.shape[0], -1)
        if self.features == "arm_interactions":
            return np.column_stack([ones, arms, covariates, products])
        return np.column_stack([arms, covariates, products])


class ParametricMechanism(_ParametricLogistic):
    """An unpenalized logistic regression of an indicator on a polynomial in ``logit q``.

    After a retry, use ``predict`` or ``predict_proba``. They evaluate the polynomial in
    the coordinates saved in ``diagnostics_.retry``. Multiplying the raw design by
    ``coef_`` can lose precision through cancellation.

    The design is one column ``q``, the outcome model's prediction at one arm. The basis is
    ``phi(q) = (1, l, l^2, ..., l^degree)`` with ``l = logit(clip(q, clip, 1 - clip))``.

    Parameters
    ----------
    degree : int
        The polynomial degree in ``logit q``.
    clip : float
        The basis clip of ``q`` before the logit.

    Attributes
    ----------
    coef_ : ndarray
        The fitted coefficients, in the column order of :meth:`design_matrix`.
    diagnostics_ : ParametricFitDiagnostics
        The fit's coefficients, convergence and conditioning.
    """

    def __init__(self, degree: int = 3, clip: float = 1e-6):
        self.degree = degree
        self.clip = clip

    def _column(self, x: Any) -> FloatArray:
        matrix = np.asarray(x, dtype=float)
        if matrix.ndim == 1:
            return matrix
        if matrix.ndim != 2 or matrix.shape[1] != 1:
            raise ValueError(
                "ParametricMechanism reads one column, the outcome prediction at one arm; "
                f"got shape {matrix.shape}"
            )
        return matrix[:, 0]

    def _check(self) -> None:
        if int(self.degree) != self.degree or self.degree < 1:
            raise ValueError(f"degree must be a positive integer; got {self.degree!r}")
        if not 0.0 < self.clip < 0.5:
            raise ValueError(f"clip must lie in (0, 0.5); got {self.clip!r}")

    def design_matrix(self, x: Any) -> FloatArray:
        """The basis ``phi(q)``.

        Parameters
        ----------
        x : array-like
            ``(n,)`` or ``(n, 1)``, the prediction ``q``.

        Returns
        -------
        ndarray
            ``(n, degree + 1)``, the basis.
        """
        self._check()
        q = self._column(x)
        level = logit(np.clip(q, self.clip, 1.0 - self.clip))
        return np.column_stack([level**power for power in range(int(self.degree) + 1)])

    def derivative(self, x: Any) -> FloatArray:
        """``d phi / d logit(q)``, zero on a row where the basis clip binds.

        Parameters
        ----------
        x : array-like
            ``(n,)`` or ``(n, 1)``, the prediction ``q``.

        Returns
        -------
        ndarray
            ``(n, degree + 1)``, the derivative of each basis column.
        """
        self._check()
        q = self._column(x)
        level = logit(np.clip(q, self.clip, 1.0 - self.clip))
        inside = ((q > self.clip) & (q < 1.0 - self.clip)).astype(float)
        columns = [np.zeros_like(level)] + [
            power * level ** (power - 1) for power in range(1, int(self.degree) + 1)
        ]
        return np.column_stack(columns) * inside[:, None]


def parametric_outcomes(learner: Any) -> tuple[ParametricOutcome, ...]:
    """Every :class:`ParametricOutcome` that ``learner`` holds, at any depth.

    The walk reads the learner itself, the members of a sequence or a mapping (a
    :class:`~cleverly.learners.SuperLearner` library, a pipeline's steps), and the
    constructor parameters of an estimator (``get_params(deep=False)``), so a wrapper such as
    a pipeline or a calibration estimator is searched too. A wrapper without ``get_params`` is
    not searched.

    Parameters
    ----------
    learner : Any
        A learner specification, or ``None``.

    Returns
    -------
    tuple of ParametricOutcome
        Each instance once, in the order the walk meets it.
    """
    found: list[ParametricOutcome] = []
    seen: set[int] = set()
    pending: list[Any] = [learner]
    while pending:
        item = pending.pop()
        if item is None or isinstance(item, (str, bytes, int, float, type)) or id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, ParametricOutcome):
            found.append(item)
            continue
        if isinstance(item, dict):
            pending.extend(reversed(list(item.values())))
        elif isinstance(item, (list, tuple)):
            pending.extend(reversed(item))
        elif hasattr(item, "get_params"):
            try:
                params = item.get_params(deep=False)
            except Exception:
                # A learner whose parameters cannot be read holds no learner to check.
                continue
            if isinstance(params, dict):
                pending.extend(reversed(list(params.values())))
    return tuple(found)
