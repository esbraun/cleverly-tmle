r"""Data-tuned caps of a modified treatment policy (X40 part (e)).

A :class:`~cleverly.interventions.Shift` or :class:`~cleverly.interventions.Scale` can take
its cap from the treatment law instead of a declared number.  The cap is then a *tuner*:
:class:`DoseQuantile` (a quantile of the natural dose among the units at risk) or
:class:`SupportBoundary` (a learned conditional quantile of the dose).  The map depends on
the sample, so the analyst declares which parameter the fit estimates:

.. list-table::
   :header-rows: 1

   * - ``target``
     - parameter
     - tuners
   * - ``"population"``
     - :math:`\Psi(P) = \Phi(P, \theta(P))`, the mean under the map at the population tuner
     - :class:`DoseQuantile`, and :class:`SupportBoundary` with
       :class:`LinearQuantileRegression`
   * - ``"fold_average"``
     - :math:`(1/V) \sum_v \Phi(P_0, \theta_{n,v})`, the average over folds of the means under
       each fold's map, fitted on that fold's training rows (Hubbard, Kherad-Pajouh and van
       der Laan 2016, Section 2)
     - every tuner

The population target has the influence curve
:math:`D_\Psi = D_\Phi(\theta_0) + \sum_t \partial_t\Phi(\theta_0)' \mathrm{IF}_t` (the chain
rule).  This module holds the tuners, their fits, their influence functions
:math:`\mathrm{IF}_t`, and the kernel estimator of :math:`\partial_t\Phi`.

* A dose quantile has :math:`\mathrm{IF} = -(1\{A \le \theta\} - q) 1\{r\} / (\pi f(\theta))`,
  with :math:`\pi` the at-risk share and :math:`f` the at-risk density, read by a normal
  kernel at Silverman's bandwidth.
* A linear quantile regression :math:`\beta(P) = \arg\min_\beta E[\rho_q(A - \beta'\tilde H)
  \mid r]` has :math:`\mathrm{IF} = J^{-1} \tilde H (q - 1\{A \le \beta'\tilde H\}) 1\{r\} / \pi`,
  :math:`J = E[f(\beta'\tilde H \mid H) \tilde H \tilde H' \mid r]`.  :math:`\beta(P)` is the
  pseudo-true value, so the curve holds under misspecification (Angrist, Chernozhukov and
  Fernández-Val 2006, Theorem 3 and its linear representation, read in the December 2004
  working paper).  :math:`J` is Powell's box-kernel estimator
  :math:`(2 n h)^{-1} \sum_i 1\{|A_i - \hat\beta'\tilde H_i| \le h\} \tilde H_i \tilde H_i'` with
  :math:`h = C n^{-1/3}` and :math:`C` Silverman's scale of the at-risk residuals, the
  estimator that source proves consistent under misspecification.

The derivative of the mean under a capped map with boundary :math:`c_t(h)` and last moved
dose :math:`e_t(h)` (:math:`c - \delta` for a shift, :math:`c / f` for a scale) is

.. math::

    \partial\Phi / \partial\theta_t = E\bigl[W_{1:t-1}\, g_t(e_t \mid H_t)\, |e_t'|\,
        \{m_t(c_t, H_t) - m_t(e_t, H_t)\}\, \partial c_t / \partial\theta_t\bigr],

which :func:`cap_derivative` estimates by a normal kernel average in :math:`A_t - e_t(H_t)`,
so it needs no density value and runs on both ratio routes.

The kernel average reads the outcome regression :math:`m_t` at the boundary and at the last
moved dose. The variance of the population target is valid when :math:`m_t` is consistent
near the boundary at each tuned node. It is not doubly robust in that term. If the
regression is inconsistent there, the derivative is biased and the interval can be too
narrow or too wide. A correctly specified regression, or a flexible learner, meets the
condition. A tuned cap at a node with declared atoms is refused, because the quantile of a
law with an atom is not differentiable at the edge of the atom's jump.

``bandwidth="undersmoothed"`` is the declared fallback for the kernel estimates: half of
Silverman's bandwidth for :math:`f` and :math:`\partial\Phi`, and :math:`(C/2) n^{-1/3}` for
:math:`J`.  Both bandwidths keep :math:`h \to 0` and :math:`n h \to \infty` (and
:math:`n h^2 \to \infty` for :math:`J`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import partial
from typing import Any, Literal, cast

import numpy as np

from .._typing import BoolArray, FloatArray, IntArray
from ..exceptions import CapabilityError, DataError, Refusal, RefusalReason
from ..learners._keeping import file_fit, inside_learner, kept_as

__all__ = [
    "TARGETS",
    "DoseQuantile",
    "FittedTuner",
    "LinearQuantileRegression",
    "StratumTuners",
    "SupportBoundary",
    "TuningRecord",
    "atom_cap_derivative",
    "atom_moves",
    "atom_rows",
    "cap_derivative",
    "fit_tuner",
    "is_tuner",
    "kernel_bandwidth",
    "tuner_influence",
    "tuning_record",
    "warn_tuning_edges",
]

#: The declared targets of a tuned map.
TARGETS = ("population", "fold_average")
#: The declared bandwidth rules.
BANDWIDTHS = ("silverman", "undersmoothed")
Bandwidth = Literal["silverman", "undersmoothed"]
Target = Literal["population", "fold_average"]


def _check_level(q: object, what: str) -> float:
    level = float(q)  # type: ignore[arg-type]
    if not 0.0 < level < 1.0:
        raise DataError(f"{what} needs a level q in (0, 1); got {q!r}")
    return level


def _check_bandwidth(bandwidth: object) -> None:
    if bandwidth not in BANDWIDTHS:
        raise DataError(f"bandwidth must be 'silverman' or 'undersmoothed'; got {bandwidth!r}")


def _check_features(features: object, what: str) -> tuple[str, ...]:
    if isinstance(features, str):
        features = (features,)
    items: tuple[object, ...] = tuple(cast(Iterable[object], features))
    names = tuple(name for name in items if isinstance(name, str) and name)
    if len(names) != len(items):
        raise DataError(f"{what} names its features as column names; got {features!r}")
    if len(set(names)) != len(names):
        raise DataError(f"{what} names a feature twice: {list(names)}")
    return names


@dataclass(frozen=True)
class DoseQuantile:
    """The cap at a quantile of the natural dose among the units at risk.

    ``Shift(1.0, cap=DoseQuantile(0.5), target="population")`` moves every dose up by one,
    except a dose whose move would pass the at-risk median.  The quantile is a
    finite-dimensional tuner, so both declared targets apply.

    Parameters
    ----------
    q : float
        The level, in ``(0, 1)``.
    bandwidth : {"silverman", "undersmoothed"}
        The kernel bandwidth of the at-risk density and of the derivative of the mean:
        Silverman's rule, or half of it.
    """

    q: float
    bandwidth: Bandwidth = "silverman"

    def __post_init__(self) -> None:
        object.__setattr__(self, "q", _check_level(self.q, "DoseQuantile"))
        _check_bandwidth(self.bandwidth)


@dataclass(frozen=True)
class LinearQuantileRegression:
    """A declared linear quantile regression: the boundary ``beta' (1, features)``.

    The finite-dimensional boundary learner of :class:`SupportBoundary`.  It fits the
    level-``q`` check loss of the dose on an intercept and the named columns of the policy
    frame, on the units at risk.  :math:`\\beta` solves an estimating equation, so the
    population target has an influence curve, whether or not the regression is correctly
    specified (the pseudo-true :math:`\\beta`).

    Parameters
    ----------
    features : tuple of str
        Columns of the policy frame.  An intercept is added.
    """

    features: tuple[str, ...]

    def __post_init__(self) -> None:
        names = _check_features(self.features, "LinearQuantileRegression")
        if not names:
            raise DataError("LinearQuantileRegression needs at least one feature")
        object.__setattr__(self, "features", names)


@dataclass(frozen=True)
class SupportBoundary:
    """The cap at a learned conditional quantile of the dose: ``c(h)``.

    The learner is :class:`LinearQuantileRegression` or an unfitted scikit-learn regressor
    that estimates the level-``q`` conditional quantile, for example
    ``GradientBoostingRegressor(loss="quantile", alpha=q)``.  The fit clones it and fits it
    on the units at risk.  Only :class:`LinearQuantileRegression` has a finite-dimensional
    parameter, so a different learner supports ``target="fold_average"`` only.

    Parameters
    ----------
    learner : LinearQuantileRegression or estimator
        The boundary learner.
    q : float
        The quantile level, in ``(0, 1)``.
    features : tuple of str
        The policy-frame columns a learner other than :class:`LinearQuantileRegression`
        reads.  Empty for :class:`LinearQuantileRegression`, which names its own.
    bandwidth : {"silverman", "undersmoothed"}
        The bandwidth rule of the derivative and of :math:`J`.

    Attributes
    ----------
    feature_names : tuple of str
    finite_dimensional : bool
    """

    learner: Any
    q: float
    features: tuple[str, ...] = ()
    bandwidth: Bandwidth = "silverman"

    def __post_init__(self) -> None:
        object.__setattr__(self, "q", _check_level(self.q, "SupportBoundary"))
        _check_bandwidth(self.bandwidth)
        features = _check_features(self.features, "SupportBoundary")
        object.__setattr__(self, "features", features)
        if isinstance(self.learner, LinearQuantileRegression):
            if features and features != self.learner.features:
                raise DataError(
                    "SupportBoundary with LinearQuantileRegression reads the regression's own "
                    "features; leave features= empty"
                )
            return
        if not (hasattr(self.learner, "fit") and hasattr(self.learner, "predict")):
            raise DataError(
                "SupportBoundary's learner is LinearQuantileRegression or an estimator with "
                f"fit and predict; got {type(self.learner).__name__}"
            )
        if not features:
            raise DataError(
                "SupportBoundary with a learner other than LinearQuantileRegression names the "
                "policy-frame columns it reads with features="
            )

    @property
    def feature_names(self) -> tuple[str, ...]:
        """The policy-frame columns the boundary reads."""
        if isinstance(self.learner, LinearQuantileRegression):
            return self.learner.features
        return self.features

    @property
    def finite_dimensional(self) -> bool:
        """Whether the boundary is indexed by a finite vector that solves an estimating equation."""
        return isinstance(self.learner, LinearQuantileRegression)


def is_tuner(value: object) -> bool:
    """Whether a cap is a tuner and not a declared number.

    Parameters
    ----------
    value : object
        A ``cap``.

    Returns
    -------
    bool
        ``True`` for :class:`DoseQuantile` and :class:`SupportBoundary`.
    """
    return isinstance(value, (DoseQuantile, SupportBoundary))


def tuner_reads(tuner: DoseQuantile | SupportBoundary) -> tuple[str, ...]:
    """The policy-frame columns a tuner reads beside the dose.

    Parameters
    ----------
    tuner : DoseQuantile or SupportBoundary
        The tuner.

    Returns
    -------
    tuple of str
        Empty for a dose quantile.
    """
    return () if isinstance(tuner, DoseQuantile) else tuner.feature_names


# ------------------------------------------------------------------ fits


def _normalised(weights: FloatArray | None, n: int) -> FloatArray:
    if weights is None:
        return np.ones(n)
    w = np.asarray(weights, dtype=float).reshape(-1)
    total = float(np.sum(w))
    return w * (n / total) if total > 0.0 else np.ones(n)


def weighted_quantile(values: FloatArray, weights: FloatArray, q: float) -> float:
    """The smallest value whose weighted distribution function reaches ``q``.

    Parameters
    ----------
    values : ndarray
        The sample.
    weights : ndarray
        Nonnegative weights.
    q : float
        The level.

    Returns
    -------
    float
        The inverse of the weighted empirical distribution function at ``q``.
    """
    order = np.argsort(values, kind="stable")
    sorted_values = np.asarray(values, dtype=float)[order]
    cumulative = np.cumsum(np.asarray(weights, dtype=float)[order])
    total = cumulative[-1]
    index = int(np.searchsorted(cumulative, q * total - 1e-12 * total, side="left"))
    return float(sorted_values[min(index, sorted_values.size - 1)])


def _scale(values: FloatArray, weights: FloatArray) -> float:
    """Silverman's scale ``0.9 min(sd, IQR / 1.34)`` of a weighted sample."""
    total = float(np.sum(weights))
    mean = float(np.sum(weights * values) / total)
    sd = float(np.sqrt(np.sum(weights * (values - mean) ** 2) / total))
    iqr = weighted_quantile(values, weights, 0.75) - weighted_quantile(values, weights, 0.25)
    spread = min(sd, iqr / 1.34) if iqr > 0.0 else sd
    return 0.9 * spread


def kernel_bandwidth(
    values: FloatArray, weights: FloatArray, *, rule: Bandwidth, power: float = 0.2
) -> float:
    """Silverman's bandwidth ``0.9 min(sd, IQR / 1.34) n^-power``, halved when undersmoothed.

    Parameters
    ----------
    values : ndarray
        The at-risk sample the kernel averages over.
    weights : ndarray
        Its observation weights.
    rule : {"silverman", "undersmoothed"}
        The declared rule.
    power : float
        The exponent: ``0.2`` for a density and a derivative, ``1/3`` for Powell's ``J``.

    Returns
    -------
    float
        The bandwidth.
    """
    h = _scale(values, weights) * values.size ** (-power)
    if rule == "undersmoothed":
        h = 0.5 * h
    if not np.isfinite(h) or h <= 0.0:
        raise DataError(
            "the tuned cap's kernel bandwidth is zero: the at-risk doses do not vary, so the "
            "density at the cap has no estimate"
        )
    return float(h)


def _normal(z: FloatArray) -> FloatArray:
    return np.asarray(np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi), dtype=float)


@dataclass(frozen=True)
class FittedTuner:
    """A tuner fitted on some rows: :math:`\\theta`, or a fitted boundary learner.

    Parameters
    ----------
    tuner : DoseQuantile or SupportBoundary
        The declared tuner.
    theta : ndarray
        ``(p,)`` the fitted parameter: the quantile, or the intercept and slopes of a linear
        quantile regression.  Empty for a learner of growing dimension.
    model : object or None
        The fitted learner of a :class:`SupportBoundary` that is not finite-dimensional.
    n_fitted : int
        The rows the tuner was fitted on.
    """

    tuner: DoseQuantile | SupportBoundary
    theta: FloatArray
    model: Any = None
    n_fitted: int = 0

    def design(self, frame: Any, n: int) -> FloatArray:
        """``(n, p)`` :math:`\\tilde H`: the intercept and features, or ones for a quantile.

        Parameters
        ----------
        frame : object
            The policy frame.
        n : int
            The rows.

        Returns
        -------
        ndarray
            The design of the boundary, which is also :math:`\\partial c / \\partial\\theta`.
        """
        if isinstance(self.tuner, DoseQuantile):
            return np.ones((n, 1))
        columns = [np.ones(n)] + [
            np.asarray(frame[name], dtype=float).reshape(-1) for name in self.tuner.feature_names
        ]
        return np.column_stack(columns)

    def boundary(self, frame: Any, n: int) -> FloatArray:
        """``(n,)`` the cap :math:`c(h)` on every row of ``frame``.

        Parameters
        ----------
        frame : object
            The policy frame.
        n : int
            The rows.

        Returns
        -------
        ndarray
            The boundary.
        """
        if isinstance(self.tuner, DoseQuantile):
            return np.full(n, float(self.theta[0]))
        if self.tuner.finite_dimensional:
            return np.asarray(self.design(frame, n) @ self.theta, dtype=float)
        features = self.design(frame, n)[:, 1:]
        return np.asarray(self.model.predict(features), dtype=float).reshape(-1)


@dataclass(frozen=True)
class StratumTuners:
    """A tuner fitted within each baseline stratum: the cap of a row is its stratum's.

    A stratum parameter is the marginal parameter of the law given :math:`S = s`, so a
    tuned cap under ``strata=`` reads the stratum's own tuner,
    :math:`\\theta_s = \\theta(P(\\cdot \\mid S = s))` (X75 plan 2.2).  The stratum of a
    row is read from the encoded adjustment columns the strata generate, which every policy
    frame holds.

    Parameters
    ----------
    tuner : DoseQuantile or SupportBoundary
        The declared tuner.
    fits : tuple of FittedTuner
        Per stratum code, the tuner fitted on that stratum's rows.
    columns : tuple of str
        The policy-frame columns that determine the stratum.
    keys : tuple of tuple of float
        Per stratum code, the values of ``columns`` on its rows.
    """

    tuner: DoseQuantile | SupportBoundary
    fits: tuple[FittedTuner, ...]
    columns: tuple[str, ...]
    keys: tuple[tuple[float, ...], ...]

    def codes(self, frame: Any, n: int) -> IntArray:
        """``(n,)`` the stratum code of every row of ``frame``.

        Parameters
        ----------
        frame : object
            The policy frame.
        n : int
            The rows.

        Returns
        -------
        ndarray
            The codes.

        Raises
        ------
        DataError
            For a row whose stratum columns match no stratum the fit saw.
        """
        values = np.column_stack(
            [np.asarray(frame[name], dtype=float).reshape(-1) for name in self.columns]
        )
        out = np.full(n, -1, dtype=np.int64)
        for code, key in enumerate(self.keys):
            out[np.all(values == np.asarray(key, dtype=float), axis=1)] = code
        if np.any(out < 0):
            raise DataError(
                "a stratified tuned cap reads a row whose stratum columns "
                f"{list(self.columns)} match no stratum of the fit"
            )
        return out

    def boundary(self, frame: Any, n: int) -> FloatArray:
        """``(n,)`` the cap of every row: its stratum's boundary.

        Parameters
        ----------
        frame : object
            The policy frame.
        n : int
            The rows.

        Returns
        -------
        ndarray
            The boundary.
        """
        codes = self.codes(frame, n)
        out = np.empty(n)
        for code, fitted in enumerate(self.fits):
            rows = codes == code
            if rows.any():
                out[rows] = fitted.boundary(frame, n)[rows]
        return out


def tuner_fit_inputs(
    tuner: DoseQuantile | SupportBoundary,
    frame: Callable[[], Any],
    rows: BoolArray,
    n: int,
) -> tuple[BoolArray, FloatArray | None]:
    """The rows a tuner is fitted on and a boundary's design, with the refusals they raise.

    :func:`fit_tuner` and the planned-fit preview both call this, so the preview raises
    what the fit raises before it reaches a learner.

    Parameters
    ----------
    tuner : DoseQuantile or SupportBoundary
        The declared tuner.
    frame : callable
        Returns the policy frame of every row.  Called only for a boundary.
    rows : ndarray
        ``(n,)`` the rows the tuner is fitted on.
    n : int
        The number of rows.

    Returns
    -------
    keep : ndarray
        ``(n,)`` the rows, as booleans.
    design : ndarray or None
        A boundary's design of every row, or ``None`` for a dose quantile.

    Raises
    ------
    DataError
        When no row is at risk.
    """
    keep = np.asarray(rows, dtype=bool)
    if not keep.any():
        raise DataError("a tuned cap has no rows at risk to fit its tuner on")
    if isinstance(tuner, DoseQuantile):
        return keep, None
    return keep, FittedTuner(tuner, np.zeros(0)).design(frame(), n)


def fit_tuner(
    tuner: DoseQuantile | SupportBoundary,
    doses: FloatArray,
    frame: Callable[[], Any],
    rows: BoolArray,
    weights: FloatArray | None = None,
) -> FittedTuner:
    """Fit a tuner on the given rows: the at-risk rows, or one fold's training rows of them.

    Parameters
    ----------
    tuner : DoseQuantile or SupportBoundary
        The declared tuner.
    doses : ndarray
        ``(n,)`` observed doses.
    frame : callable
        Returns the policy frame of every row.  Called only by a boundary.
    rows : ndarray
        ``(n,)`` the rows the tuner is fitted on.
    weights : ndarray or None
        ``(n,)`` observation weights.

    Returns
    -------
    FittedTuner
        The fit.
    """
    a = np.asarray(doses, dtype=float).reshape(-1)
    n = a.size
    keep, design = tuner_fit_inputs(tuner, frame, rows, n)
    w = _normalised(weights, n)
    if isinstance(tuner, DoseQuantile):
        theta = np.array([weighted_quantile(a[keep], w[keep], tuner.q)])
        return FittedTuner(tuner, theta, n_fitted=int(keep.sum()))
    assert design is not None
    if tuner.finite_dimensional:
        theta = _linear_quantile(design[keep], a[keep], w[keep], tuner.q)
        return FittedTuner(tuner, theta, n_fitted=int(keep.sum()))
    from sklearn.base import clone

    model = clone(tuner.learner)
    try:
        # The boundary learner's own fits (a Super Learner's candidates) are its own.
        with inside_learner():
            model.fit(design[keep, 1:], a[keep], sample_weight=w[keep])
    except TypeError:
        if weights is not None and not np.allclose(w, 1.0):
            raise CapabilityError(
                f"the boundary learner {type(tuner.learner).__name__} takes no sample_weight, "
                "and the fit carries observation weights",
                reason=RefusalReason.INVALID_DECLARATION,
            ) from None
        with inside_learner():
            model.fit(design[keep, 1:], a[keep])
    # Filed once, even when the fit retried without weights.
    with kept_as(nuisance="tuner", role="tuner"):
        file_fit(model)
    return FittedTuner(tuner, np.zeros(0), model=model, n_fitted=int(keep.sum()))


def _linear_quantile(
    design: FloatArray, target: FloatArray, weights: FloatArray, q: float
) -> FloatArray:
    """The weighted level-``q`` check-loss minimizer, by the HiGHS linear program."""
    from scipy.optimize import linprog
    from scipy.sparse import eye, hstack

    n, p = design.shape
    # min sum_i w_i (q u_i + (1 - q) v_i) subject to X beta + u - v = y, u, v >= 0.
    cost = np.concatenate([np.zeros(2 * p), q * weights, (1.0 - q) * weights])
    identity = eye(n, format="csr")
    equality = hstack([design, -design, identity, -identity], format="csr")
    solved = linprog(cost, A_eq=equality, b_eq=target, bounds=(0.0, None), method="highs")
    if not solved.success:
        raise DataError(f"the linear quantile regression of the tuned cap failed: {solved.message}")
    return np.asarray(solved.x[:p] - solved.x[p : 2 * p], dtype=float)


def atom_rows(doses: FloatArray, atoms: Sequence[float]) -> BoolArray:
    """``(n,)`` whether each dose sits on a declared atom.

    Parameters
    ----------
    doses : ndarray
        ``(n,)`` observed doses.
    atoms : sequence of float
        The declared atoms of the dose.

    Returns
    -------
    ndarray
        Exact matches, as the declared-atom checks read them.
    """
    a = np.asarray(doses, dtype=float).reshape(-1)
    if not len(atoms):
        return np.zeros(a.size, dtype=bool)
    return np.asarray(np.isin(a, np.asarray(tuple(atoms), dtype=float)), dtype=bool)


#: The relative tolerance at which an at-risk atom row lies on the fitted boundary (R75-3).
#: HiGHS residuals of the check-loss program are about ``1e-9``.
ON_BOUNDARY = 1e-7


def _refuse_index_atom(
    fitted: FittedTuner, design: FloatArray, residual: FloatArray, on_atom: BoolArray
) -> None:
    """R75-3: refuse a linear boundary that passes through an atom on more rows than it has
    coefficients."""
    a = residual + design @ fitted.theta
    touching = on_atom & (np.abs(residual) <= ON_BOUNDARY * np.maximum(1.0, np.abs(a)))
    p = int(fitted.theta.size)
    if int(touching.sum()) <= p:
        return
    value = float(a[touching][0])
    raise DataError(
        f"the linear quantile regression of a tuned cap passes through the atom {value:g} on "
        f"{int(touching.sum())} at-risk rows, more than its {p} coefficients. The boundary "
        "then sits on the atom for a set of histories of positive probability, where the "
        "quantile is not differentiable in the coefficients. Tune with DoseQuantile, declare "
        "target='fold_average', or add a continuous feature to the boundary"
    )


def tuner_influence(
    fitted: FittedTuner,
    doses: FloatArray,
    frame: Callable[[], Any],
    at_risk: BoolArray,
    weights: FloatArray | None = None,
    atoms: Sequence[float] = (),
) -> FloatArray:
    """``(n, p)`` the influence function of a finite-dimensional tuner at every row.

    At a dose with declared atoms a dose quantile has three cases (X75 plan 2.1).  On an
    atom (A2, the level inside the atom's jump) the quantile is locally constant and its
    influence is zero.  At a continuity point (A1) the density is the continuous part's
    sub-density :math:`f_c`: the kernel sum over the at-risk rows off the atoms, divided by
    the weight of every at-risk row, with Silverman's scale of the doses off the atoms.  A
    boundary keeps Powell's :math:`J`, which counts an atom row whose index lies within the
    bandwidth, and refuses an index that sits on an atom (R75-3).

    Parameters
    ----------
    fitted : FittedTuner
        The tuner fitted on the at-risk rows.
    doses : ndarray
        ``(n,)`` observed doses.
    frame : callable
        Returns the policy frame.
    at_risk : ndarray
        ``(n,)`` the rows the tuner reads.
    weights : ndarray or None
        ``(n,)`` observation weights.
    atoms : sequence of float
        The declared atoms of the dose.

    Returns
    -------
    ndarray
        Zero off the at-risk rows.  Its weighted mean is :math:`\\hat\\theta - \\theta` to
        first order.

    Raises
    ------
    DataError
        R75-3, for a boundary that sits on an atom.
    """
    tuner = fitted.tuner
    if isinstance(tuner, SupportBoundary) and not tuner.finite_dimensional:
        raise CapabilityError(
            "a boundary of growing dimension has no influence function here.",
            reason=RefusalReason.INFERENCE_GAP,
            alternative="Declare target='fold_average', or tune the boundary with DoseQuantile "
            "or LinearQuantileRegression.",
        )
    a = np.asarray(doses, dtype=float).reshape(-1)
    n = a.size
    risk = np.asarray(at_risk, dtype=bool)
    w = _normalised(weights, n)
    share = float(np.sum(w[risk]) / np.sum(w))
    on_atom = atom_rows(a, atoms)
    if isinstance(tuner, DoseQuantile):
        theta = float(fitted.theta[0])
        if np.any(on_atom & (a == theta)):
            # A2: the level sits inside the atom's jump, where the quantile does not move.
            return np.zeros((n, 1))
        continuous = risk & ~on_atom
        h = kernel_bandwidth(a[continuous], w[continuous], rule=tuner.bandwidth)
        density = float(
            np.sum(w[continuous] * _normal((theta - a[continuous]) / h)) / (h * np.sum(w[risk]))
        )
        below = (a <= theta).astype(float)
        out = np.where(risk, -(below - tuner.q) / (share * density), 0.0)
        return out.reshape(-1, 1)
    design = fitted.design(frame(), n)
    residual = a - design @ fitted.theta
    if len(atoms):
        _refuse_index_atom(fitted, design[risk], residual[risk], on_atom[risk])
    jacobian = powell_jacobian(design[risk], residual[risk], w[risk], rule=tuner.bandwidth)
    score = design * (tuner.q - (residual <= 0.0).astype(float))[:, None]
    out = np.linalg.solve(jacobian, score.T).T / share
    return np.where(risk[:, None], out, 0.0)


def powell_jacobian(
    design: FloatArray, residual: FloatArray, weights: FloatArray, *, rule: Bandwidth
) -> FloatArray:
    """Powell's box-kernel estimate of the Jacobian of the quantile estimating equation.

    The estimate is
    :math:`\\hat J = (2 n h)^{-1} \\sum 1\\{|e_i| \\le h\\} \\tilde H_i \\tilde H_i'`.
    The bandwidth is :math:`h = C n^{-1/3}`, :math:`C` Silverman's scale of the residuals,
    halved when undersmoothed.

    Parameters
    ----------
    design : ndarray
        ``(n, p)`` the at-risk :math:`\\tilde H`.
    residual : ndarray
        ``(n,)`` :math:`A - \\hat\\beta'\\tilde H`.
    weights : ndarray
        ``(n,)`` observation weights.
    rule : {"silverman", "undersmoothed"}
        The declared rule.

    Returns
    -------
    ndarray
        ``(p, p)``.
    """
    h = kernel_bandwidth(residual, weights, rule=rule, power=1.0 / 3.0)
    inside = (np.abs(residual) <= h).astype(float) * weights
    jacobian = (design * inside[:, None]).T @ design / (2.0 * h * float(np.sum(weights)))
    if np.linalg.matrix_rank(jacobian) < jacobian.shape[0]:
        raise DataError(
            "the linear quantile regression's J is singular at its bandwidth: too few at-risk "
            "rows sit near the boundary to identify every coefficient"
        )
    return np.asarray(jacobian, dtype=float)


def cap_derivative(
    *,
    weights: FloatArray,
    prefix: FloatArray,
    dose: FloatArray,
    edge: FloatArray,
    high: FloatArray,
    low: FloatArray,
    gradient: FloatArray,
    slope: float,
    at_risk: BoolArray,
    rule: Bandwidth,
    atoms: Sequence[float] = (),
) -> FloatArray:
    """The kernel estimate of :math:`\\partial\\Phi / \\partial\\theta_t`, its continuous term.

    The estimate is :math:`P_n[w\\, W_{1:t-1} |e'| K_h(A_t - e_t)
    \\{m_t(c_t) - m_t(e_t)\\} \\partial c_t/\\partial\\theta_t]`.
    It uses a normal kernel at Silverman's bandwidth of the at-risk :math:`A_t - e_t(H_t)`.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` observation weights, normalised to mean one.
    prefix : ndarray
        ``(n,)`` :math:`W_{1:t-1}`, the cumulative ratio through the node before; zero off
        the rows that reach the node.
    dose : ndarray
        ``(n,)`` :math:`A_t`.
    edge : ndarray
        ``(n,)`` :math:`e_t(H_t)`, the last dose the cap lets move.
    high : ndarray
        ``(n,)`` :math:`m_t(c_t(H_t), H_t)`.
    low : ndarray
        ``(n,)`` :math:`m_t(e_t(H_t), H_t)`.
    gradient : ndarray
        ``(n, p)`` :math:`\\partial c_t / \\partial\\theta_t`.
    slope : float
        :math:`|e_t'|`: one for a shift and ``1 / factor`` for a scale.
    at_risk : ndarray
        ``(n,)`` the rows at risk at the node.
    rule : {"silverman", "undersmoothed"}
        The declared bandwidth rule.
    atoms : sequence of float
        The declared atoms of the dose.  Their rows carry no density, so they leave the
        kernel average, which keeps its normalisation by every row; the mass an atom moves
        is :func:`atom_cap_derivative`'s term.

    Returns
    -------
    ndarray
        ``(p,)``.
    """
    risk = np.asarray(at_risk, dtype=bool)
    w = np.asarray(weights, dtype=float)
    continuous = risk & ~atom_rows(dose, atoms)
    gap = np.asarray(dose, dtype=float) - np.asarray(edge, dtype=float)
    h = kernel_bandwidth(gap[continuous], w[continuous], rule=rule)
    kernel = np.where(continuous, _normal(gap / h) / h, 0.0)
    term = np.where(risk, w * prefix * slope * kernel * (high - low), 0.0)
    return np.asarray(term @ gradient / w.size, dtype=float)


def atom_moves(policy: Any, atoms: Sequence[float]) -> tuple[tuple[float, float], ...]:
    """The declared atoms a tuned map can move onto another declared atom.

    The map moves the atom :math:`a_k` to its image :math:`a_k + \\delta` (or
    :math:`a_k f`) exactly when that image stays below the cap, so the cap crosses the
    image :math:`b_k` where the atom's mass starts to move.  An atom whose image is not a
    declared atom never moves at an identified law (R-b3), and has no term.

    Parameters
    ----------
    policy : Shift or Scale
        The tuned map.
    atoms : sequence of float
        The declared atoms of its dose.

    Returns
    -------
    tuple of tuple of float
        ``(a_k, b_k)`` pairs, with :math:`b_k` the image, itself a declared atom.
    """
    declared = {float(atom) for atom in atoms}
    out = []
    for atom in sorted(declared):
        if hasattr(policy, "delta"):
            image = atom + float(policy.delta)
        else:
            image = atom * float(policy.factor)
        if image != atom and image in declared:
            out.append((atom, image))
    return tuple(out)


def atom_cap_derivative(
    *,
    weights: FloatArray,
    prefix: FloatArray,
    dose: FloatArray,
    boundary: FloatArray,
    atom: float,
    image: float,
    moved: FloatArray,
    held: FloatArray,
    gradient: FloatArray,
    at_risk: BoolArray,
    rule: Bandwidth,
) -> FloatArray:
    """The atom term of :math:`\\partial\\Phi / \\partial\\theta_t` (X75 plan 2.1, term 2).

    Raising the cap across :math:`b_k` moves the atom's mass from :math:`a_k` to its image
    :math:`b_k`, so the term is the surface integral
    :math:`E[W_{1:t-1} 1\\{A_t = a_k\\} \\{m_t(b_k) - m_t(a_k)\\} \\partial c_t/\\partial
    \\theta_t \\mid c_t = b_k] f_{c_t}(b_k)`.  It is estimated by
    :math:`P_n[w W_{1:t-1} 1\\{A_t = a_k\\} \\{m_t(b_k) - m_t(a_k)\\} K_h(c_t - b_k)/h\\,
    \\partial c_t/\\partial\\theta_t]`, a normal kernel at Silverman's bandwidth of the
    at-risk boundary.  A constant boundary (a dose quantile) has no density at
    :math:`b_k`: its atom part of :math:`\\Phi` steps only at :math:`\\theta = b_k`, so the
    term is identically zero away from it (condition A4) and is not estimated.

    Parameters
    ----------
    weights : ndarray
        ``(n,)`` observation weights, normalised to mean one.
    prefix : ndarray
        ``(n,)`` :math:`W_{1:t-1}`.
    dose : ndarray
        ``(n,)`` :math:`A_t`.
    boundary : ndarray
        ``(n,)`` :math:`c_t(H_t)`.
    atom : float
        :math:`a_k`.
    image : float
        :math:`b_k`, the declared atom the map moves :math:`a_k` onto.
    moved : ndarray
        ``(n,)`` :math:`m_t(b_k, H_t)`.
    held : ndarray
        ``(n,)`` :math:`m_t(a_k, H_t)`.
    gradient : ndarray
        ``(n, p)`` :math:`\\partial c_t / \\partial\\theta_t`.
    at_risk : ndarray
        ``(n,)`` the rows at risk at the node.
    rule : {"silverman", "undersmoothed"}
        The declared bandwidth rule.

    Returns
    -------
    ndarray
        ``(p,)``; zeros for a constant boundary.
    """
    risk = np.asarray(at_risk, dtype=bool)
    w = np.asarray(weights, dtype=float)
    c = np.asarray(boundary, dtype=float)
    p = np.asarray(gradient).shape[1]
    if np.ptp(c[risk]) == 0.0:
        return np.zeros(p)
    h = kernel_bandwidth(c[risk], w[risk], rule=rule)
    on_atom = risk & (np.asarray(dose, dtype=float) == atom)
    kernel = _normal((c - image) / h) / h
    term = np.where(on_atom, w * prefix * kernel * (moved - held), 0.0)
    return np.asarray(term @ gradient / w.size, dtype=float)


#: A distance below this many standard errors is near an edge (X75 plan 2.1, Diagnostics).
EDGE_DISTANCE = 2.0


@dataclass(frozen=True)
class TuningRecord:
    """The tuned-cap record of one tuned map, read on the rows its tuner was fitted on.

    Parameters
    ----------
    policy : str
        The reported name of the policy or regimen.
    component : str or None
        The tuned dose component of a joint policy, ``None`` for a dose.
    node : int or None
        The node of a longitudinal regimen, counted from one, ``None`` for a point fit.
    fold : int or None
        The outer fold of a fold-average map, counted from one, ``None`` for the map fitted
        on every row.
    tuner : {"dose_quantile", "boundary"}
        The kind of tuner.
    level : float
        The declared level ``q``.
    n_at_risk : int
        The rows the tuner read, ``n_r``.
    case : {"continuous", "atom", "boundary"}
        For a dose quantile, ``"atom"`` when the fitted quantile sits on a declared atom
        (case A2, influence zero) and ``"continuous"`` otherwise; ``"boundary"`` for a
        boundary.
    theta : float or None
        The fitted quantile :math:`\\theta_n`, ``None`` for a boundary.
    nearest_atom : float or None
        The declared atom nearest :math:`\\theta_n`, ``None`` without atoms or for a
        boundary.
    below : float or None
        :math:`F_n(a_k-)` at that atom, the weighted share of at-risk doses below it.
    at : float or None
        :math:`F_n(a_k)`.
    edge_distance : float or None
        :math:`\\min(|q - F_n(a_k-)|, |q - F_n(a_k)|)` in units of
        :math:`\\sqrt{q(1-q)/n_r}`.  Below 2 is near condition A3.
    image_distance : float or None
        :math:`\\min_k |\\theta_n - b_k|` over the images of the atoms the map can move,
        in units of the tuner standard error
        :math:`\\sqrt{q(1-q)/n_r}/\\hat f_c(\\theta_n)`.  Below 2 is near condition A4.
        ``None`` when no atom can move, or for a boundary.
    atom_share : tuple of tuple of float
        For a boundary, ``(a_k, share)``: the weighted share of at-risk rows whose
        boundary lies within one Powell bandwidth of each declared atom.
    image_share : tuple of tuple of float
        For a boundary, ``(b_k, share)`` for the image of each atom the map can move.
    conditions : tuple of str
        The conditions near which the map sits: ``"A3"``, ``"A4"``, or none.
    stratum : str or None
        The baseline stratum whose rows the tuner read, ``None`` without strata.
    """

    policy: str
    component: str | None
    node: int | None
    fold: int | None
    tuner: Literal["dose_quantile", "boundary"]
    level: float
    n_at_risk: int
    case: Literal["continuous", "atom", "boundary"]
    theta: float | None = None
    nearest_atom: float | None = None
    below: float | None = None
    at: float | None = None
    edge_distance: float | None = None
    image_distance: float | None = None
    atom_share: tuple[tuple[float, float], ...] = ()
    image_share: tuple[tuple[float, float], ...] = ()
    conditions: tuple[str, ...] = ()
    stratum: str | None = None

    @property
    def where(self) -> str:
        """The map, named for the reader."""
        text = repr(self.policy)
        if self.node is not None:
            text += f" at node {self.node}"
        if self.component is not None:
            text += f", component {self.component!r}"
        if self.stratum is not None:
            text += f", stratum {self.stratum}"
        if self.fold is not None:
            text += f", fold {self.fold}"
        return text


def tuning_record(
    fitted: FittedTuner,
    doses: FloatArray,
    frame: Callable[[], Any],
    at_risk: BoolArray,
    weights: FloatArray | None = None,
    atoms: Sequence[float] = (),
    moves: Sequence[tuple[float, float]] = (),
    *,
    policy: str,
    component: str | None = None,
    node: int | None = None,
    fold: int | None = None,
    stratum: str | None = None,
) -> TuningRecord:
    """The diagnostic record of one fitted tuner (X75 plan 2.1, Diagnostics).

    Parameters
    ----------
    fitted : FittedTuner
        The tuner fitted on ``at_risk``.
    doses : ndarray
        ``(n,)`` observed doses.
    frame : callable
        Returns the policy frame.
    at_risk : ndarray
        ``(n,)`` the rows the tuner read.
    weights : ndarray or None
        ``(n,)`` observation weights.
    atoms : sequence of float
        The declared atoms of the dose.
    moves : sequence of tuple of float
        The ``(a_k, b_k)`` pairs of :func:`atom_moves`.
    policy : str
        The reported name of the policy or regimen.
    component : str or None
        The tuned component of a joint policy.
    node : int or None
        The node of a regimen.
    fold : int or None
        The outer fold of a fold-average map.
    stratum : str or None
        The baseline stratum whose rows the tuner read.

    Returns
    -------
    TuningRecord
        The record.
    """
    a = np.asarray(doses, dtype=float).reshape(-1)
    n = a.size
    risk = np.asarray(at_risk, dtype=bool)
    w = _normalised(weights, n)
    total = float(np.sum(w[risk]))
    n_r = int(risk.sum())
    tuner = fitted.tuner
    q = float(tuner.q)
    se_level = float(np.sqrt(q * (1.0 - q) / max(n_r, 1)))
    declared = sorted({float(atom) for atom in atoms})
    make = partial(TuningRecord, policy, component, node, fold, stratum=stratum)
    if isinstance(tuner, DoseQuantile):
        theta = float(fitted.theta[0])
        on_atom = atom_rows(a, declared)
        case: Literal["continuous", "atom"] = (
            "atom" if bool(np.any(risk & on_atom & (a == theta))) else "continuous"
        )
        if not declared:
            return make(tuner="dose_quantile", level=q, n_at_risk=n_r, case=case, theta=theta)
        nearest = min(declared, key=lambda atom: (abs(atom - theta), atom))
        below = float(np.sum(w[risk & (a < nearest)]) / total)
        at = float(np.sum(w[risk & (a <= nearest)]) / total)
        edge = min(abs(q - below), abs(q - at)) / se_level
        image = None
        if moves:
            gap = min(abs(theta - b) for _, b in moves)
            if gap == 0.0:
                image = 0.0
            else:
                continuous = risk & ~on_atom
                h = kernel_bandwidth(a[continuous], w[continuous], rule=tuner.bandwidth)
                density = float(
                    np.sum(w[continuous] * _normal((theta - a[continuous]) / h)) / (h * total)
                )
                image = gap * density / se_level
        conditions = tuple(
            code
            for code, distance in (("A3", edge), ("A4", image))
            if distance is not None and distance < EDGE_DISTANCE
        )
        return make(
            tuner="dose_quantile",
            level=q,
            n_at_risk=n_r,
            case=case,
            theta=theta,
            nearest_atom=nearest,
            below=below,
            at=at,
            edge_distance=edge,
            image_distance=image,
            conditions=conditions,
        )
    atom_share: tuple[tuple[float, float], ...] = ()
    image_share: tuple[tuple[float, float], ...] = ()
    if declared:
        c = fitted.boundary(frame(), n)
        h = kernel_bandwidth(a[risk] - c[risk], w[risk], rule=tuner.bandwidth, power=1.0 / 3.0)

        def share(value: float) -> float:
            return float(np.sum(w[risk & (np.abs(c - value) <= h)]) / total)

        atom_share = tuple((atom, share(atom)) for atom in declared)
        image_share = tuple((b, share(b)) for _, b in moves)
    return make(
        tuner="boundary",
        level=q,
        n_at_risk=n_r,
        case="boundary",
        atom_share=atom_share,
        image_share=image_share,
    )


def warn_tuning_edges(records: Iterable[TuningRecord]) -> None:
    """Raise :class:`~cleverly.exceptions.TuningEdgeWarning` for each map near A3 or A4.

    Parameters
    ----------
    records : iterable of TuningRecord
        The fit's records.
    """
    from .._warnings import warn
    from ..exceptions import TuningEdgeWarning

    for record in records:
        if "A3" in record.conditions:
            warn(
                f"the tuned cap of {record.where} sits {record.edge_distance:.2g} standard "
                f"errors of its level q={record.level:g} from an edge of the jump of the atom "
                f"{record.nearest_atom:g} (condition A3: no level at a jump's edge). There the "
                "quantile is not differentiable and the interval may undercover. The estimate "
                "is unchanged; result.diagnostics.tuning() reports the distances",
                TuningEdgeWarning,
                stacklevel=3,
            )
        if "A4" in record.conditions:
            warn(
                f"the tuned cap of {record.where} sits {record.image_distance:.2g} tuner "
                "standard errors from the image of an atom it can move (condition A4: the cap "
                "off every image). There a small change of the cap moves the atom's mass, a "
                "jump the derivative term omits, and the interval may undercover. The "
                "estimate is unchanged; result.diagnostics.tuning() reports the distances",
                TuningEdgeWarning,
                stacklevel=3,
            )


def check_target(policy_name: str, target: object, tuned: bool) -> None:
    """Refuse an unknown ``target``, a target on an untuned map, or a tuned map with none.

    Parameters
    ----------
    policy_name : str
        The policy's report label.
    target : object
        The declared ``target``.
    tuned : bool
        Whether the cap is a tuner.

    Raises
    ------
    DataError
        If ``target`` is not ``"population"``, ``"fold_average"`` or ``None``, or a map with
        a declared cap declares one.
    CapabilityError
        If a tuned map declares no target (R-e1).
    """
    if target is not None and not (isinstance(target, str) and target in TARGETS):
        raise DataError(
            f"target must be 'population', 'fold_average' or None; got {target!r}. {TARGET_MEANING}"
        )
    if target is not None and not tuned:
        raise DataError(
            f"policy {policy_name!r} declares target={target!r}, but its cap is a declared "
            "number; a target declares the parameter of a data-tuned map only"
        )
    if tuned and target is None:
        raise CapabilityError(
            f"policy {policy_name!r}: {TARGET_UNDECLARED}", reason=RefusalReason.INVALID_DECLARATION
        )


#: The sentence the refusal of an unknown ``target`` appends.
TARGET_MEANING = "It declares which parameter a data-tuned map estimates."
#: R-e1: a tuned map with no declared target.
TARGET_UNDECLARED = (
    "a data-tuned map reads the sample, so which parameter it estimates is a declaration. "
    "Declare target='population', the mean under the map at the population value of the "
    "tuner (a dose quantile, or LinearQuantileRegression), or target='fold_average', the "
    "average over folds of the means under each fold's own map, fitted on that fold's "
    "training rows"
)


def population_refusal(policy_name: str, tuner: SupportBoundary) -> Refusal:
    """R-e2: the population target with a boundary of growing dimension.

    Parameters
    ----------
    policy_name : str
        The policy's report label.
    tuner : SupportBoundary
        The tuner.

    Returns
    -------
    Refusal
        An :attr:`~cleverly._refusal.RefusalReason.INFERENCE_GAP` record: the population
        target needs a curve that no result this package uses gives.
    """
    learner = type(tuner.learner).__name__
    return Refusal(
        RefusalReason.INFERENCE_GAP,
        f"policy {policy_name!r} tunes its map with SupportBoundary, whose learner "
        f"{learner!r} has no declared finite-dimensional parameter. The population target "
        "needs the influence function of the tuned boundary, and only a boundary indexed by a "
        "finite vector that solves an estimating equation has one here (a dose quantile, or "
        "LinearQuantileRegression with its estimating equation). A learner of growing "
        "dimension has no such curve in any result this package uses.",
        alternative=(
            "Declare target='fold_average', which estimates the average over folds of the "
            "means under each fold's own map, or tune the boundary with DoseQuantile or "
            "LinearQuantileRegression."
        ),
    )


def outcome_refusal(policy_name: str) -> Refusal:
    """R-e3: a tuner that reads the outcome.

    Parameters
    ----------
    policy_name : str
        The policy's report label.

    Returns
    -------
    Refusal
        An :attr:`~cleverly._refusal.RefusalReason.IMPLEMENTATION_GAP` record that names
        the learned-policy item X11.
    """
    return Refusal(
        RefusalReason.IMPLEMENTATION_GAP,
        f"policy {policy_name!r} tunes its map with the outcome. A map chosen to optimize the "
        "outcome is a learned policy, whose value needs a limiting-policy condition and its "
        "own contract (docs/roadmap.md X11).",
        alternative=(
            "A data-tuned map in this release reads the treatment law only: a dose quantile "
            "or a learned support boundary. A choice that reads the outcome can be passed as "
            "FittedPolicy(name, fit=..., target='fold_average'), fitted on each fold's "
            "training rows."
        ),
        roadmap="X11",
    )


#: R-e4: the fold-average target with one fold.
FOLD_AVERAGE_ONE_FOLD = (
    "target='fold_average' builds each fold's map on that fold's training rows and estimates "
    "its mean on the held-out rows, so it needs n_folds of at least 2. For an in-sample fit, "
    "tune the map with a finite-dimensional tuner and declare target='population'"
)


def refuse_outcome_tuners(
    tuners: Sequence[tuple[str, DoseQuantile | SupportBoundary]], outcomes: Sequence[str]
) -> None:
    """Refuse a tuner whose features name an outcome column (R-e3).

    Parameters
    ----------
    tuners : sequence of tuple
        ``(policy name, tuner)`` pairs.
    outcomes : sequence of str
        The outcome columns of the fit.

    Raises
    ------
    CapabilityError
        If a tuner reads an outcome column.
    """
    named = set(outcomes)
    for name, tuner in tuners:
        if named.intersection(tuner_reads(tuner)):
            raise CapabilityError.from_refusal(outcome_refusal(name))
