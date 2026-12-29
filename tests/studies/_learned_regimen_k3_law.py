r"""The law, the learners, the fit and the harness of ``learned-regimen-ltmle-three-node``.

The study measures ``LTMLE(regimens=LearnedRegimen())`` at three decision nodes (X11 (b2)(1)): a
binary treatment at each, censoring after each, an end-of-study binary outcome. Each training
fold ``v`` learns the rule sequence :math:`d_{nv} = (d_{nv,1}, d_{nv,2}, d_{nv,3})` by backward
plug-in Q-learning stratified by the arm prefix, and the fit reports the stacked value
``ey_regimen[learned regimen]``, whose target is
:math:`\tilde\psi_{0n} = \sum_v (n_v / n) \Psi_{d_{nv}}(P_0)`.

**The law** (:data:`LAW`). ``W1 ~ U(-1, 1)`` and ``W2 ~ Bernoulli(0.5)``; ``L2`` and ``L3`` are
binary, so under a fixed rule sequence the value is an integral in ``W1`` alone over the eight
cells of ``(W2, L2, L3)``:

.. math::

    \operatorname{logit} g_1 &= 1.4 W_1 - 0.3 W_2, \qquad
    \operatorname{logit} P(C_1 = 1) = 2.5 + 0.3 W_1, \\
    L_2 &\sim \operatorname{Bernoulli}(\operatorname{expit}(0.4 W_1 + 0.3 W_2 - 0.6 A_1)), \\
    \operatorname{logit} g_2 &= -0.2 + 0.5 L_2 + 0.4 A_1, \qquad
    \operatorname{logit} P(C_2 = 1) = 2.5 - 0.3 L_2, \\
    L_3 &\sim \operatorname{Bernoulli}(\operatorname{expit}(-0.2 + 0.5 W_1 + 0.6 L_2 + 0.3 A_1
        - 0.5 A_2)), \\
    \operatorname{logit} g_3 &= -0.1 + 0.4 L_3 + 0.4 A_2, \qquad
    \operatorname{logit} P(C_3 = 1) = 2.5 - 0.2 L_3,

and ``Y ~ Bernoulli(expit(eta))`` with ``eta`` linear in ``(W1, W2, L2, L3)`` in each arm stratum
(:data:`Y_MAIN`, :data:`Y_BLIP3`, :data:`Y_BLIP2`, :data:`Y_BLIP1`). The node-3 blip reads both
bits of its prefix. ``C_k = 1`` marks a row still observed after node ``k``.

**The learners.** Node 3: ``LogisticRegression(C=1e6)`` on ``(W1, W2, L2, L3)``, a correct model
of each stratum in the Q-learning. Nodes 1 and 2 (``declared``): least squares on the cubic basis
of the history with each binary column entering once (:func:`cubic_basis`). ``squared_w1``
squares ``W1`` before that basis. The limit of each cell (:func:`limit_learning`) replaces the
outcome by its exact mean and fits node 3 with :class:`MeanLogistic`, so its node-3 regression
is the law's own. The treatment and censoring learners are main-terms logistic,
correct at every node.

**The truth** (:func:`rule_value`). A rule sequence is a :class:`Rules` of score functions; each
node treats where its score is positive, with a tie to arm 0. In each ``W2`` level the
integrator finds every point of ``W1`` where some node's rule changes, on any prefix and cell, by
a 4,001-point scan and bisection to :data:`BREAK_TOLERANCE`, and integrates each piece by
24-point Gauss-Legendre, summing ``(L2, L3)`` exactly. The harness (:func:`harness`) refits each
fold's Q-learning with scikit-learn alone (:mod:`tests.studies._learned_regimen_k`), requires all
three rules to equal the fit's stored ones on every row (rule L4), and integrates each fold's
sequence.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from cleverly.longitudinal import LTMLE, LearnedRegimen
from tests.studies import _learned_regimen_k as longhand
from tests.studies import _learned_regimen_law as two_node
from tests.studies import _learned_rule_law as base

#: The one law of the study.
LAW = "three_node"

#: The reported parameter.
ESTIMAND = "ey_regimen[learned regimen]"

#: The outer folds: the ``LTMLE`` default.
N_FOLDS = 10

TREATMENT = ("A1", "A2", "A3")
CENSORING = ("C1", "C2", "C3")
#: The history each node's regressions read, as the library builds it.
HISTORY = (("W1", "W2"), ("W1", "W2", "L2"), ("W1", "W2", "L2", "L3"))

#: The panel columns of :func:`draw`, as ``LTMLE.fit`` reads them.
COLUMNS: dict[str, Any] = {
    "outcome": "Y",
    "treatment": TREATMENT,
    "baseline": ("W1", "W2"),
    "time_varying": ((), ("L2",), ("L3",)),
    "censoring": CENSORING,
}

W2_LEVELS = (0.0, 1.0)

#: ``logit g1 = G1[0] W1 + G1[1] W2``; ``logit P(C1 = 1) = C1[0] + C1[1] W1``.
G1 = (1.4, -0.3)
C1 = (2.5, 0.3)
#: ``logit P(L2 = 1) = L2_LOGIT . (W1, W2, A1)``.
L2_LOGIT = (0.4, 0.3, -0.6)
#: ``logit g2 = G2[0] + G2[1] L2 + G2[2] A1``; ``logit P(C2 = 1) = C2[0] + C2[1] L2``.
G2 = (-0.2, 0.5, 0.4)
C2 = (2.5, -0.3)
#: ``logit P(L3 = 1) = L3_LOGIT . (1, W1, L2, A1, A2)``.
L3_LOGIT = (-0.2, 0.5, 0.6, 0.3, -0.5)
#: ``logit g3 = G3[0] + G3[1] L3 + G3[2] A2``; ``logit P(C3 = 1) = C3[0] + C3[1] L3``.
G3 = (-0.1, 0.4, 0.4)
C3 = (2.5, -0.2)
#: The outcome logit: main terms ``(1, W1, W2, L2, L3)``; the node-3 blip
#: ``(1, L3, W1, a2, a1)``; the node-2 effect ``(1, L2, W1, a1)``; the node-1 effect ``(1, W1, W2)``.
Y_MAIN = (-0.3, -0.3, -0.2, 0.3, 0.3)
Y_BLIP3 = (-0.6, 1.2, 1.9, -1.5, 1.5)
Y_BLIP2 = (0.3, 1.2, -2.5, -0.9)
Y_BLIP1 = (-1.4, 2.2, 1.7)

#: The scan of ``W1`` that brackets each rule change, the bisection's tolerance and the
#: Gauss-Legendre nodes of each piece.
SCAN = np.linspace(-1.0, 1.0, 4001)
BREAK_TOLERANCE = 1e-13
LEGENDRE = 24
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(LEGENDRE)

#: The relative tolerance of the variance rebuilt from the stored node steps (rule L4).
EXACTNESS_TOLERANCE = two_node.EXACTNESS_TOLERANCE

HARNESS_COLUMNS = ("oracle_se", "rule_rows_checked", "solver_warnings")
SOLVER_WARNINGS = base.SOLVER_WARNINGS
CRITICAL = base.CRITICAL
HarnessMismatch = base.HarnessMismatch

PREFIXES = {node: tuple(itertools.product((0, 1), repeat=node - 1)) for node in (1, 2, 3)}


# --------------------------------------------------------------------------- the law


def _logit(coefficients: Iterable[float], *terms: Any) -> np.ndarray:
    total: Any = 0.0
    for coefficient, term in zip(coefficients, terms, strict=True):
        total = total + coefficient * np.asarray(term, dtype=float)
    return np.asarray(total, dtype=float)


def g1(w1: Any, w2: Any) -> np.ndarray:
    """``P(A1 = 1 | W)``."""
    return np.asarray(expit(_logit(G1, w1, w2)))


def c1(w1: Any) -> np.ndarray:
    """``P(C1 = 1 | W)``, the probability of staying observed after node 1."""
    return np.asarray(expit(_logit(C1, 1.0, w1)))


def l2_prob(a1: Any, w1: Any, w2: Any) -> np.ndarray:
    """``P(L2 = 1 | A1, W)``."""
    return np.asarray(expit(_logit(L2_LOGIT, w1, w2, a1)))


def g2(l2: Any, a1: Any) -> np.ndarray:
    """``P(A2 = 1 | L2, A1, W)``."""
    return np.asarray(expit(_logit(G2, 1.0, l2, a1)))


def c2(l2: Any) -> np.ndarray:
    """``P(C2 = 1 | ...)``."""
    return np.asarray(expit(_logit(C2, 1.0, l2)))


def l3_prob(a1: Any, a2: Any, w1: Any, l2: Any) -> np.ndarray:
    """``P(L3 = 1 | A2, L2, A1, W)``."""
    return np.asarray(expit(_logit(L3_LOGIT, 1.0, w1, l2, a1, a2)))


def g3(l3: Any, a2: Any) -> np.ndarray:
    """``P(A3 = 1 | L3, A2, ...)``."""
    return np.asarray(expit(_logit(G3, 1.0, l3, a2)))


def c3(l3: Any) -> np.ndarray:
    """``P(C3 = 1 | ...)``."""
    return np.asarray(expit(_logit(C3, 1.0, l3)))


def blip3(a1: Any, a2: Any, w1: Any, l3: Any) -> np.ndarray:
    """The node-3 blip on the logit scale."""
    return _logit(Y_BLIP3, 1.0, l3, w1, a2, a1)


def eta(a1: Any, a2: Any, a3: Any, w1: Any, w2: Any, l2: Any, l3: Any) -> np.ndarray:
    """The outcome logit."""
    a1, a2, a3 = (np.asarray(a, dtype=float) for a in (a1, a2, a3))
    return (
        _logit(Y_MAIN, 1.0, w1, w2, l2, l3)
        + a3 * blip3(a1, a2, w1, l3)
        + a2 * _logit(Y_BLIP2, 1.0, l2, w1, a1)
        + a1 * _logit(Y_BLIP1, 1.0, w1, w2)
    )


def qbar0(a1: Any, a2: Any, a3: Any, w1: Any, w2: Any, l2: Any, l3: Any) -> np.ndarray:
    """``P(Y = 1 | A, L, W)``."""
    return np.asarray(expit(eta(a1, a2, a3, w1, w2, l2, l3)))


def draw(n: int, seed: int) -> pd.DataFrame:
    """One panel of ``n`` rows, drawn in time order.

    A row censored after node ``k`` has no later covariate, treatment, censoring or outcome.
    """
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-1.0, 1.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    a1 = rng.binomial(1, g1(w1, w2)).astype(float)
    s1 = rng.binomial(1, c1(w1)).astype(float)
    l2 = rng.binomial(1, l2_prob(a1, w1, w2)).astype(float)
    a2 = rng.binomial(1, g2(l2, a1)).astype(float)
    s2 = rng.binomial(1, c2(l2)).astype(float)
    l3 = rng.binomial(1, l3_prob(a1, a2, w1, l2)).astype(float)
    a3 = rng.binomial(1, g3(l3, a2)).astype(float)
    s3 = rng.binomial(1, c3(l3)).astype(float)
    y = rng.binomial(1, qbar0(a1, a2, a3, w1, w2, l2, l3)).astype(float)
    frame = pd.DataFrame(
        {
            "W1": w1,
            "W2": w2,
            "A1": a1,
            "C1": s1,
            "L2": l2,
            "A2": a2,
            "C2": s2,
            "L3": l3,
            "A3": a3,
            "C3": s3,
            "Y": y,
        }
    )
    frame.loc[s1 == 0, ["L2", "A2", "C2", "L3", "A3", "C3", "Y"]] = np.nan
    frame.loc[(s1 == 1) & (s2 == 0), ["L3", "A3", "C3", "Y"]] = np.nan
    frame.loc[(s1 == 1) & (s2 == 1) & (s3 == 0), "Y"] = np.nan
    return frame


# ------------------------------------------------------------------------- the learners


def cubic_basis(x: np.ndarray) -> np.ndarray:
    """Every monomial of degree 1 to 3 in the columns of ``x``, each binary column at power 1.

    Column 0 is ``W1`` (or its square), continuous; the others are binary, so a square of one
    of them would repeat it.
    """
    x = np.asarray(x, dtype=float)
    columns = []
    binary = range(1, x.shape[1])
    for size in range(0, 4):
        for subset in itertools.combinations(binary, size):
            product = np.prod(x[:, list(subset)], axis=1) if subset else np.ones(len(x))
            for power in range(0, 4 - size):
                if size == 0 and power == 0:
                    continue
                columns.append(product * x[:, 0] ** power)
    return np.column_stack(columns)


def _square_first(x: np.ndarray) -> np.ndarray:
    x = np.array(x, dtype=float, copy=True)
    x[:, 0] = x[:, 0] ** 2
    return x


class OutcomeLogistic(LogisticRegression):
    """Main-terms logistic that predicts the observed share when a fit sees one class.

    With both classes it is ``LogisticRegression`` exactly. Only the ``fold_locality`` control
    meets a one-class fit: it learns each fold's rules on about 320 validation rows, where a
    node-3 stratum can hold 40 rows whose outcomes are all 1.
    """

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> OutcomeLogistic:
        labels = np.unique(np.asarray(y))
        if labels.size > 1:
            self.constant_ = None
            return super().fit(x, y, sample_weight=sample_weight)
        self.constant_ = float(labels[0]) if labels.size else 0.0
        self.classes_ = np.array([0.0, 1.0])
        self.n_features_in_ = np.asarray(x).shape[1]
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        if getattr(self, "constant_", None) is None:
            return super().predict_proba(x)
        p = np.full(np.asarray(x).shape[0], self.constant_)
        return np.column_stack([1.0 - p, p])


def outcome_learner() -> LogisticRegression:
    """The node-3 learner: main-terms logistic, fitted per stratum, a correct model."""
    return OutcomeLogistic(C=1e6, max_iter=1000)


def declared_pseudo() -> Pipeline:
    """The declared learner of nodes 1 and 2: least squares on :func:`cubic_basis`."""
    return Pipeline(
        [
            ("basis", FunctionTransformer(cubic_basis)),
            ("model", LinearRegression()),
        ]
    )


def squared_w1_pseudo() -> Pipeline:
    """A misspecified learner of nodes 1 and 2: ``W1`` squared, then :func:`cubic_basis`."""
    return Pipeline(
        [
            ("square", FunctionTransformer(_square_first)),
            ("basis", FunctionTransformer(cubic_basis)),
            ("model", LinearRegression()),
        ]
    )


def _drop_last(x: np.ndarray) -> np.ndarray:
    return np.asarray(x, dtype=float)[:, :-1]


def drop_last_pseudo() -> Pipeline:
    """A misspecified learner of nodes 1 and 2: the node's newest covariate dropped, then
    :func:`cubic_basis` (``W2`` at node 1, ``L2`` at node 2)."""
    return Pipeline(
        [
            ("drop", FunctionTransformer(_drop_last)),
            ("basis", FunctionTransformer(cubic_basis)),
            ("model", LinearRegression()),
        ]
    )


def nuisance_learner() -> LogisticRegression:
    """The treatment and censoring learner: main-terms logistic, correct at every node."""
    return LogisticRegression(C=1e6, max_iter=1000)


def linear_pseudo() -> LinearRegression:
    """A misspecified learner of nodes 1 and 2: least squares on the history's main terms."""
    return LinearRegression()


#: The exponent of the sieves' knot count: ``floor(m ** SIEVE_RATE)`` interior knots on ``m``
#: fitting rows.
SIEVE_RATE = 0.2
#: The inverse ridge penalty of :class:`SieveLogistic`, on standardized columns.
SIEVE_C = 1e3
#: The ridge penalty of :class:`SieveRegression`, on standardized columns.
SIEVE_ALPHA = 1e-3


class _Sieve(BaseEstimator):
    """A cubic regression-spline sieve in the continuous columns, read off the data.

    Each continuous column (any column with a value other than 0 or 1 in the fitting rows)
    enters as a cubic regression spline, in the truncated-power basis, with ``floor(m ** rate)``
    interior knots at the quantiles of the ``m`` fitting rows; each subclass's ``_design`` says
    how the binary columns enter. The basis grows with ``m``. For a target with two bounded
    derivatives in each continuous column the :math:`L_2` error is of order ``m ** (-2 / 5)``;
    on a target with a kink it is slower, and on one with a jump in a continuous column the sieve
    is an approximation. Which nuisance of :data:`LAW` is which is in the plan (rows/X11
    plan-b2.md, section 5b): the treatment and censoring classes contain the law's mechanisms,
    and the estimator's own outcome regressions, whose targets jump at the rule boundaries, are
    approximations. Prediction computes the standardization and the linear predictor by hand, as
    scikit-learn does: the harness's integrator calls it on single points thousands of times per
    fit.
    """

    def __init__(self, rate: float = SIEVE_RATE) -> None:
        self.rate = rate

    def _design(self, x: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _splines(self, x: np.ndarray) -> list[np.ndarray]:
        """The cubic spline of each continuous column in its truncated-power basis."""
        out = []
        for j in self.continuous_:
            column = x[:, j : j + 1]
            hinge = np.maximum(column - self.knots_[j][None, :], 0.0) ** 3
            out.append(np.hstack([column, column**2, column**3, hinge]))
        return out

    def _subsets(self, x: np.ndarray, largest: int) -> list[np.ndarray]:
        """Every product of 1 to ``largest`` distinct binary columns."""
        binary = [x[:, j] for j in self.binary_]
        return [
            np.prod(np.column_stack([binary[k] for k in subset]), axis=1)
            for size in range(1, largest + 1)
            for subset in itertools.combinations(range(len(binary)), size)
        ]

    def _fit_design(self, x: Any) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        self.n_features_in_ = x.shape[1]
        binary = [bool(np.isin(x[:, j], (0.0, 1.0)).all()) for j in range(x.shape[1])]
        self.continuous_ = [j for j, is_binary in enumerate(binary) if not is_binary]
        self.binary_ = [j for j, is_binary in enumerate(binary) if is_binary]
        self.interior_knots_ = max(1, int(np.floor(len(x) ** self.rate)))
        levels = np.linspace(0.0, 1.0, self.interior_knots_ + 2)[1:-1]
        self.knots_ = {j: np.quantile(x[:, j], levels) for j in self.continuous_}
        design = self._design(x)
        self.scaler_ = StandardScaler().fit(design)
        return self.scaler_.transform(design)

    def _linear(self, x: Any) -> np.ndarray:
        design = self._design(np.asarray(x, dtype=float))
        standardized = (design - self.scaler_.mean_) / self.scaler_.scale_
        return np.asarray(standardized @ self.coef_ + self.intercept_)


class SieveLogistic(ClassifierMixin, _Sieve):
    """The adaptive arm's node-3, treatment and censoring learner: an additive logistic sieve.

    The design is the spline of each continuous column, each binary column, and every product of
    two binary columns, fitted by a logistic regression with a light ridge (:data:`SIEVE_C`). The
    class contains every treatment, censoring and node-3 stratum logit of :data:`LAW`, but the
    learner is not told so: its knots and basis are read off the data. A fit that sees one class
    predicts the observed share, as :class:`OutcomeLogistic` does.
    """

    def __init__(self, rate: float = SIEVE_RATE, c: float = SIEVE_C) -> None:
        super().__init__(rate)
        self.c = c

    def _design(self, x: np.ndarray) -> np.ndarray:
        parts = [*self._splines(x), *(column[:, None] for column in self._subsets(x, 2))]
        return np.hstack(parts) if parts else np.zeros((len(x), 0))

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> SieveLogistic:
        design = self._fit_design(x)
        y = np.asarray(y)
        self.classes_ = np.array([0.0, 1.0])
        labels = np.unique(y)
        if labels.size < 2:
            self.constant_: float | None = float(labels[0]) if labels.size else 0.0
            return self
        self.constant_ = None
        model = LogisticRegression(C=self.c, max_iter=2000).fit(
            design, y, sample_weight=sample_weight
        )
        self.coef_, self.intercept_ = model.coef_[0], float(model.intercept_[0])
        return self

    def predict_proba(self, x: Any) -> np.ndarray:
        if self.constant_ is not None:
            p = np.full(np.asarray(x).shape[0], self.constant_)
        else:
            p = expit(self._linear(x))
        return np.column_stack([1.0 - p, p])

    def predict(self, x: Any) -> np.ndarray:
        return (self.predict_proba(x)[:, 1] > 0.5).astype(float)


class SieveRegression(RegressorMixin, _Sieve):
    """The adaptive arm's node-1 and node-2 learner: a tensor-product least-squares sieve.

    The design crosses the splines with every product of the binary columns, so each cell of the
    binary columns gets its own spline in the continuous ones; that class contains any smooth
    function of the history, which the nodes' pseudo-outcome regressions need (they are not
    additive). It is fitted by ridge regression with a negligible penalty (:data:`SIEVE_ALPHA`),
    which only keeps the solve stable.
    """

    def __init__(self, rate: float = SIEVE_RATE, alpha: float = SIEVE_ALPHA) -> None:
        super().__init__(rate)
        self.alpha = alpha

    def _design(self, x: np.ndarray) -> np.ndarray:
        splines = self._splines(x)
        cells = self._subsets(x, len(self.binary_))
        parts = [*splines, *(cell[:, None] for cell in cells)]
        parts += [spline * cell[:, None] for spline in splines for cell in cells]
        return np.hstack(parts) if parts else np.zeros((len(x), 0))

    def fit(self, x: Any, y: Any, sample_weight: Any = None) -> SieveRegression:
        model = Ridge(alpha=self.alpha).fit(
            self._fit_design(x), np.asarray(y, dtype=float), sample_weight=sample_weight
        )
        self.coef_, self.intercept_ = model.coef_, float(model.intercept_)
        return self

    def predict(self, x: Any) -> np.ndarray:
        return self._linear(x)


#: The learner of nodes 1 and 2 of each cell, by name. ``adaptive`` is :class:`SieveRegression`
#: there and :class:`SieveLogistic` for every other nuisance (:data:`ADAPTIVE`).
PSEUDO_LEARNERS: dict[str, Callable[[], Any]] = {
    "declared": declared_pseudo,
    "squared_w1": squared_w1_pseudo,
    "linear": linear_pseudo,
    "drop_last": drop_last_pseudo,
    "adaptive": SieveRegression,
}

#: The cells whose node-3 outcome, treatment and censoring learners are :class:`SieveLogistic`.
ADAPTIVE = frozenset({"adaptive"})


def outcome_factory(pseudo: str) -> Callable[[], Any]:
    """The node-3 learner of a cell: :class:`SieveLogistic` in :data:`ADAPTIVE`, else
    :func:`outcome_learner`."""
    return SieveLogistic if pseudo in ADAPTIVE else outcome_learner


def nuisance_factory(pseudo: str) -> Callable[[], Any]:
    """The treatment and censoring learner of a cell."""
    return SieveLogistic if pseudo in ADAPTIVE else nuisance_learner


# ------------------------------------------------------------------------------ the fit


def estimator(pseudo: str, fold_seed: int) -> LTMLE:
    """The declared estimator, with the fold seed of rule L2."""
    return LTMLE(
        LearnedRegimen(),
        n_folds=N_FOLDS,
        random_state=fold_seed,
        outcome_learner=outcome_factory(pseudo)(),
        pseudo_learner=PSEUDO_LEARNERS[pseudo](),
        treatment_learner=nuisance_factory(pseudo)(),
        censoring_learner=nuisance_factory(pseudo)(),
    )


def fit(frame: pd.DataFrame, pseudo: str, fold_seed: int, *, mutation: bool = False) -> Any:
    """Fit the declared estimator to one panel and return the result."""
    if mutation:
        with two_node.validation_rows():
            return estimator(pseudo, fold_seed).fit(frame, **COLUMNS)
    return estimator(pseudo, fold_seed).fit(frame, **COLUMNS)


untargeted_estimate = two_node.untargeted_estimate
curve_variance = two_node.curve_variance


# ------------------------------------------------------------------------ rule sequences

#: ``score(node, prefix, w1, w2, l2, l3)``: node ``node``'s arm-1 minus arm-0 value under the arm
#: prefix ``prefix``, at the ``W1`` points ``w1`` of one cell. The rule treats where it is
#: positive. Nodes 1 and 2 ignore the covariates they do not read.
Score = Callable[[int, tuple[int, ...], np.ndarray, float, float, float], np.ndarray]


@dataclass(frozen=True)
class Rules:
    """A rule sequence, as the score of each node under each prefix.

    Parameters
    ----------
    score : callable
        See :data:`Score`.
    label : str
        A name for messages.
    models : dict or None
        The Q-learning models a fitted sequence was read from (:func:`fitted_rules`).
    """

    score: Score
    label: str = "rules"
    models: Any = None

    def rule(
        self, node: int, prefix: tuple[int, ...], w1: np.ndarray, w2: float, l2: float, l3: float
    ) -> np.ndarray:
        """The arm codes of node ``node`` under ``prefix``."""
        return (np.asarray(self.score(node, prefix, w1, w2, l2, l3)) > 0.0).astype(int)


def _switches(rules: Rules, w2: float) -> list[Callable[[np.ndarray], np.ndarray]]:
    """Every rule of ``rules`` at level ``w2``, as a function of ``W1`` alone."""
    out = []
    for node in (1, 2, 3):
        for prefix in PREFIXES[node]:
            for l2 in (0.0, 1.0) if node > 1 else (0.0,):
                for l3 in (0.0, 1.0) if node > 2 else (0.0,):
                    out.append(
                        lambda w1, node=node, prefix=prefix, l2=l2, l3=l3: rules.rule(
                            node, prefix, w1, w2, l2, l3
                        )
                    )
    return out


def breakpoints(rules: Rules, w2: float) -> np.ndarray:
    """The points of ``W1`` in ``(-1, 1)`` where some rule of ``rules`` changes, at ``w2``.

    Each change is bracketed on :data:`SCAN` and narrowed by bisection to
    :data:`BREAK_TOLERANCE`. A rule that changes twice inside one scan step is missed; the
    design test's ``quad`` check bounds that error.
    """
    found: list[float] = []
    for switch in _switches(rules, w2):
        codes = switch(SCAN)
        change = np.flatnonzero(codes[1:] != codes[:-1])
        if not change.size:
            continue
        low, high = SCAN[change].copy(), SCAN[change + 1].copy()
        left = codes[change]
        while np.max(high - low) > BREAK_TOLERANCE:
            middle = (low + high) / 2.0
            same = switch(middle) == left
            low = np.where(same, middle, low)
            high = np.where(same, high, middle)
        found.extend(((low + high) / 2.0).tolist())
    return np.unique(np.asarray(found, dtype=float))


def _pieces(cuts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on each piece of ``[-1, 1]`` between ``cuts``."""
    edges = np.concatenate([[-1.0], cuts[(cuts > -1.0) & (cuts < 1.0)], [1.0]])
    low, high = edges[:-1, None], edges[1:, None]
    points = low + (high - low) * (_NODES[None, :] + 1.0) / 2.0
    weights = (high - low) * _WEIGHTS[None, :] / 2.0
    return points.ravel(), weights.ravel()


@dataclass(frozen=True)
class Value:
    """What :func:`rule_value` integrates for one rule sequence.

    Parameters
    ----------
    value : float
        ``Psi(d)``.
    variance : float
        ``Var D*(d)``, the efficient influence function's variance at ``d``.
    treated : tuple of float
        Each node's treated share among the mass that follows ``d`` up to the node.
    """

    value: float
    variance: float
    treated: tuple[float, float, float]


def _cell_terms(rules: Rules, w1: np.ndarray, w2: float) -> dict[str, np.ndarray]:
    """The moments at the ``W1`` points ``w1`` of one ``W2`` level, under ``rules``."""
    a1 = rules.rule(1, (), w1, w2, 0.0, 0.0)
    h1 = 1.0 / (np.where(a1 == 1, g1(w1, w2), 1.0 - g1(w1, w2)) * c1(w1))
    q1 = np.zeros_like(w1)
    q1_square = np.zeros_like(w1)
    terms = np.zeros_like(w1)
    treated = [a1.astype(float), np.zeros_like(w1), np.zeros_like(w1)]
    p2 = l2_prob(a1, w1, w2)
    for l2 in (0.0, 1.0):
        pl2 = p2 if l2 else 1.0 - p2
        a2 = np.zeros_like(a1)
        for code in (0, 1):
            a2 = np.where(a1 == code, rules.rule(2, (code,), w1, w2, l2, 0.0), a2)
        h2 = h1 / (np.where(a2 == 1, g2(l2, a1), 1.0 - g2(l2, a1)) * c2(l2))
        treated[1] = treated[1] + pl2 * a2
        p3 = l3_prob(a1, a2, w1, l2)
        v2 = np.zeros_like(w1)
        v2_square = np.zeros_like(w1)
        for l3 in (0.0, 1.0):
            pl3 = p3 if l3 else 1.0 - p3
            a3 = np.zeros_like(a1)
            for first, second in PREFIXES[3]:
                here = (a1 == first) & (a2 == second)
                a3 = np.where(here, rules.rule(3, (first, second), w1, w2, l2, l3), a3)
            h3 = h2 / (np.where(a3 == 1, g3(l3, a2), 1.0 - g3(l3, a2)) * c3(l3))
            treated[2] = treated[2] + pl2 * pl3 * a3
            q = qbar0(a1, a2, a3, w1, w2, l2, l3)
            v2 = v2 + pl3 * q
            v2_square = v2_square + pl3 * q**2
            terms = terms + pl2 * pl3 * h3 * q * (1.0 - q)
        terms = terms + pl2 * h2 * (v2_square - v2**2)
        q1 = q1 + pl2 * v2
        q1_square = q1_square + pl2 * v2**2
    terms = terms + h1 * (q1_square - q1**2)
    return {"q1": q1, "terms": terms, "t1": treated[0], "t2": treated[1], "t3": treated[2]}


def rule_value(rules: Rules) -> Value:
    """``Psi(d)``, ``Var D*(d)`` and the treated shares of a rule sequence.

    With ``H_k`` the inverse probability of following ``d`` and staying observed through node
    ``k``, the efficient influence function is
    ``sum_k H_k (Q_{k+1}(d) - Q_k(d)) + Q_1(d) - Psi``, whose terms are uncorrelated, so its
    variance is ``Var Q_1(d) + sum_k E_d[H_k Var(Q_{k+1}(d) | H_k)]`` under the law that follows
    ``d``, with ``Q_4 = Y``.
    """
    value = second = 0.0
    treated = np.zeros(3)
    for w2 in W2_LEVELS:
        w1, weight = _pieces(breakpoints(rules, w2))
        weight = weight * 0.25  # the density 1/2 of W1 and the probability 1/2 of W2
        cell = _cell_terms(rules, w1, w2)
        value += float(np.sum(weight * cell["q1"]))
        second += float(np.sum(weight * (cell["q1"] ** 2 + cell["terms"])))
        treated += [float(np.sum(weight * cell[key])) for key in ("t1", "t2", "t3")]
    return Value(
        value=value, variance=second - value**2, treated=(treated[0], treated[1], treated[2])
    )


def static_rules(arms: tuple[int, int, int]) -> Rules:
    """The static regimen ``arms``."""

    def score(node: int, prefix: tuple[int, ...], w1: np.ndarray, *_: float) -> np.ndarray:
        return np.full(np.shape(w1), 1.0 if arms[node - 1] else -1.0)

    return Rules(score, label=f"static {arms}")


# --------------------------------------------------------------------- the optimal rules


def _node3_values(prefix: tuple[int, ...], w1: np.ndarray, w2: float, l2: float, l3: float):
    a1, a2 = prefix
    return [qbar0(a1, a2, arm, w1, w2, l2, l3) for arm in (0, 1)]


def _optimal_v3(prefix: tuple[int, ...], w1: np.ndarray, w2: float, l2: float, l3: float):
    return np.maximum(*_node3_values(prefix, w1, w2, l2, l3))


def _optimal_q2(prefix: tuple[int, ...], arm: int, w1: np.ndarray, w2: float, l2: float):
    (a1,) = prefix
    p3 = l3_prob(a1, arm, w1, l2)
    return (1.0 - p3) * _optimal_v3((a1, arm), w1, w2, l2, 0.0) + p3 * _optimal_v3(
        (a1, arm), w1, w2, l2, 1.0
    )


def _optimal_q1(arm: int, w1: np.ndarray, w2: float) -> np.ndarray:
    p2 = l2_prob(arm, w1, w2)
    out = np.zeros_like(w1)
    for l2 in (0.0, 1.0):
        best = np.maximum(_optimal_q2((arm,), 0, w1, w2, l2), _optimal_q2((arm,), 1, w1, w2, l2))
        out = out + (p2 if l2 else 1.0 - p2) * best
    return out


def _optimal_score(
    node: int, prefix: tuple[int, ...], w1: np.ndarray, w2: float, l2: float, l3: float
) -> np.ndarray:
    w1 = np.asarray(w1, dtype=float)
    if node == 3:
        low, high = _node3_values(prefix, w1, w2, l2, l3)
        return np.asarray(high - low)
    if node == 2:
        return np.asarray(_optimal_q2(prefix, 1, w1, w2, l2) - _optimal_q2(prefix, 0, w1, w2, l2))
    return np.asarray(_optimal_q1(1, w1, w2) - _optimal_q1(0, w1, w2))


OPTIMAL = Rules(_optimal_score, label="optimal")


@cache
def optimal_value() -> Value:
    """The optimal rule sequence's value, curve variance and treated shares."""
    return rule_value(OPTIMAL)


@cache
def static_values() -> dict[tuple[int, int, int], float]:
    """The value of each static regimen."""
    return {
        arms: rule_value(static_rules(arms)).value for arms in itertools.product((0, 1), repeat=3)
    }


# ------------------------------------------------------------------ fitted rule sequences


def _features(node: int, w1: np.ndarray, w2: float, l2: float, l3: float) -> np.ndarray:
    columns = [w1, np.full_like(w1, w2), np.full_like(w1, l2), np.full_like(w1, l3)]
    return np.column_stack(columns[: len(HISTORY[node - 1])])


def fitted_rules(models: dict[tuple[int, tuple[int, ...], int], Any], label: str) -> Rules:
    """The rule sequence of a Q-learning's models (:class:`~tests.studies._learned_regimen_k.Longhand`).

    The score is the arm contrast the library reads: ``predict_proba`` at node 3, the clipped
    ``predict`` below it.
    """

    def score(
        node: int, prefix: tuple[int, ...], w1: np.ndarray, w2: float, l2: float, l3: float
    ) -> np.ndarray:
        w1 = np.atleast_1d(np.asarray(w1, dtype=float))
        x = _features(node, w1, w2, l2, l3)
        arms = []
        for arm in (0, 1):
            model = models[node, tuple(prefix), arm]
            if node == 3:
                arms.append(model.predict_proba(x)[:, 1])
            else:
                arms.append(np.clip(model.predict(x), 0.0, 1.0))
        return np.asarray(arms[1] - arms[0])

    return Rules(score, label=label, models=models)


def q_learning(frame: pd.DataFrame, train: np.ndarray, pseudo: str, **kw: Any) -> longhand.Longhand:
    """The longhand Q-learning of one fold on its rows ``train``."""
    return longhand.q_learning(
        frame,
        train,
        treatment=TREATMENT,
        censoring=CENSORING,
        history=HISTORY,
        outcome="Y",
        outcome_model=outcome_factory(pseudo),
        pseudo_model=PSEUDO_LEARNERS[pseudo],
        **kw,
    )


# -------------------------------------------------------------------------- the harness


@dataclass(frozen=True)
class Truth:
    """What the harness computes for one fit.

    Parameters
    ----------
    truth : float
        ``sum_v (n_v / n) Psi(d_v)``, the stacked value of the rule sequences the fit used.
    oracle_se : float
        ``sqrt(sum_v n_v Var D*(d_v)) / n``.
    fold_values : tuple of float
        ``Psi(d_v)`` for each fold.
    rows_checked : int
        The rows whose refit rules equal the fit's stored ones in every fold.
    """

    truth: float
    oracle_se: float
    fold_values: tuple[float, ...]
    rows_checked: int


def harness(result: Any, frame: pd.DataFrame, pseudo: str, *, mutation: bool = False) -> Truth:
    """Refit each fold's rule sequence, check it, and integrate its value.

    ``mutation=True`` refits each fold on its validation rows, as the ``fold_locality`` control
    learns them.

    Raises
    ------
    HarnessMismatch
        When a refit rule differs from the fit's stored fold rules on any row (rule L4), or the
        variance rebuilt from the node steps differs from the reported one by more than
        :data:`EXACTNESS_TOLERANCE`.
    """
    record = result.learned_regimen
    if record is None:
        raise HarnessMismatch("the fit stores no learned-regimen record")
    n = len(frame)
    stored = np.asarray(record.fold_rules, dtype=int)
    values, variances, sizes = [], [], []
    for fold, (train, test) in enumerate(result.folds):
        rows = np.zeros(n, dtype=bool)
        rows[np.asarray(test if mutation else train)] = True
        learned = q_learning(frame, rows, pseudo)
        differ = int(np.sum(np.any(learned.rules.astype(int) != stored[fold], axis=1)))
        if differ:
            raise HarnessMismatch(
                f"fold {fold}: the refit rules differ from the stored ones on {differ} rows"
            )
        integrated = rule_value(fitted_rules(learned.models, f"fold {fold}"))
        values.append(integrated.value)
        variances.append(integrated.variance)
        sizes.append(len(test))
    estimate = result.estimates[ESTIMAND]
    reported = float(estimate.curve_std_error) ** 2
    added = 0.0 if estimate.folds is None else max(0.0, estimate.folds.covariance)
    if abs(estimate.plugin_std_error**2 - reported - added) > EXACTNESS_TOLERANCE * reported:
        raise HarnessMismatch("the reported variance differs from the curve plus fold covariance")
    rebuilt = curve_variance(result)
    if abs(rebuilt - reported) > EXACTNESS_TOLERANCE * reported:
        raise HarnessMismatch(f"the rebuilt variance is {rebuilt!r}, the fit's {reported!r}")
    weights = np.asarray(sizes, dtype=float) / n
    return Truth(
        truth=float(np.dot(weights, values)),
        oracle_se=float(np.sqrt(np.dot(sizes, variances)) / n),
        fold_values=tuple(values),
        rows_checked=n,
    )


@dataclass(frozen=True)
class Measured:
    """One fit, its harness and its solver warnings.

    Parameters
    ----------
    result : LongitudinalResult
        The fit.
    truth : Truth
        Its harness.
    solver_warnings : int
        The solver warnings of the fit and its refits.
    """

    result: Any
    truth: Truth
    solver_warnings: int

    @property
    def estimate(self) -> Any:
        """The reported estimate."""
        return self.result.estimates[ESTIMAND]


def measured(
    frame: pd.DataFrame, pseudo: str, fold_seed: int, *, mutation: bool = False
) -> Measured:
    """Fit one panel, run its harness, and count the solver warnings.

    Rule L4 stops the run on a non-finite estimate or SE, on a harness mismatch, and on a fit
    that reports another parameter or does not key the regimen kind ``learned``.
    """
    with base.solver_warning_count() as count:
        result = fit(frame, pseudo, fold_seed, mutation=mutation)
        truth = harness(result, frame, pseudo, mutation=mutation)
    if tuple(result.estimates) != (ESTIMAND,):
        raise HarnessMismatch(f"the fit reports {tuple(result.estimates)}, not {ESTIMAND}")
    if "learned" not in result.config.support_key.family:
        raise HarnessMismatch(f"the key reads {sorted(result.config.support_key.family)}")
    estimate = result.estimates[ESTIMAND]
    if not (np.isfinite(estimate.psi) and np.isfinite(estimate.std_error)):
        raise RuntimeError(f"a non-finite estimate or SE (rule L4): {estimate}")
    return Measured(result=result, truth=truth, solver_warnings=count[0])


def harness_columns(fitted: Measured) -> dict[str, Any]:
    """The harness columns of one row."""
    return {
        "oracle_se": fitted.truth.oracle_se,
        "rule_rows_checked": fitted.truth.rows_checked,
        "solver_warnings": fitted.solver_warnings,
    }


#: The nuisance-error columns of an :data:`ADAPTIVE` row (:func:`weight_errors`).
WEIGHT_ERROR_COLUMNS = ("weight_log_rmse_1", "weight_log_rmse_2", "weight_log_rmse_3")


def true_follow_probability(frame: pd.DataFrame) -> dict[int, np.ndarray]:
    """Each row's true probability of its own observed arms and of staying observed, through
    each node: ``prod_{j <= k} g_j(A_j | history) c_j(history)``."""
    f = {column: frame[column].to_numpy(dtype=float) for column in frame}

    def own(prob: np.ndarray, arm: np.ndarray) -> np.ndarray:
        return np.where(arm == 1, prob, 1.0 - prob)

    first = own(g1(f["W1"], f["W2"]), f["A1"]) * c1(f["W1"])
    second = first * own(g2(f["L2"], f["A1"]), f["A2"]) * c2(f["L2"])
    third = second * own(g3(f["L3"], f["A2"]), f["A3"]) * c3(f["L3"])
    return {1: first, 2: second, 3: third}


def weight_errors(result: Any, frame: pd.DataFrame) -> dict[str, float]:
    """The fit's own treatment-and-censoring error at each node, as a nuisance error.

    Each step's clever covariate is, on a row that followed its fold's rules and stayed observed
    through node ``k``, the inverse of the fitted probability of doing so, and zero elsewhere.
    The column ``weight_log_rmse_k`` is the root mean square, over those rows, of the log of
    that fitted probability minus the log of the true one (:func:`true_follow_probability`):
    the error of the product of ``g`` and ``c`` that enters the estimator's second-order
    remainder.
    """
    (regimen_fit,) = result.fits.values()
    truth = true_follow_probability(frame)
    errors: dict[str, float] = {}
    for step in regimen_fit.steps:
        clever = np.asarray(step.clever, dtype=float)
        rows = clever > 0
        log_ratio = -np.log(clever[rows]) - np.log(truth[int(step.time)][rows])
        errors[f"weight_log_rmse_{int(step.time)}"] = float(np.sqrt(np.mean(log_ratio**2)))
    return errors


# ------------------------------------------------------------------------- the design

#: The fewest training rows of a fold that a last-node stratum may hold, uncensored through
#: node 3, in the sample-size criterion of :func:`sparse_stratum_probability`.
STRATUM_FLOOR = 150


def sparse_stratum_probability(n: int, replicates: int, seed: int) -> float:
    """The probability that some fold of a ten-fold split leaves a sparse last-node stratum.

    Each replicate draws the treatment and censoring of ``n`` rows (they do not read the
    outcome), splits the rows into :data:`N_FOLDS` folds at random, and asks whether some fold's
    training rows hold fewer than :data:`STRATUM_FLOOR` rows uncensored through node 3 in some
    stratum ``(a1, a2, a3)``.
    """
    rng = np.random.default_rng(seed)
    sparse = 0
    for _ in range(replicates):
        frame = draw(n, int(rng.integers(2**63 - 1)))
        observed = (frame["C3"] == 1).to_numpy()
        stratum = np.zeros(n, dtype=int)
        for name in TREATMENT:
            stratum = 2 * stratum + np.nan_to_num(frame[name].to_numpy()).astype(int)
        fold = rng.permutation(np.arange(n) % N_FOLDS)
        counts = np.zeros((N_FOLDS, 8))
        np.add.at(counts, (fold[observed], stratum[observed]), 1)
        training = counts.sum(axis=0)[None, :] - counts
        sparse += bool(np.min(training) < STRATUM_FLOOR)
    return sparse / replicates


#: The declared sample size: the smallest multiple of 400 at or above 2,000 at which
#: :func:`sparse_stratum_probability` is at most 0.01 (``test_learned_regimen_three_node_design``).
DECLARED_N = 3_200

#: The limit samples of the design: two exact-law samples for the Q-learning limit and its
#: cross-check, and the evaluation sample.
LIMIT_N = 400_000
EVALUATION_N = 100_000
LIMIT_SEEDS = (20271901, 20271902)
EVALUATION_SEED = 20271903


def apply_rule(
    rules: Rules,
    node: int,
    prefix: np.ndarray,
    w1: np.ndarray,
    w2: np.ndarray,
    l2: np.ndarray,
    l3: np.ndarray,
    *,
    score: bool = False,
) -> np.ndarray:
    """Node ``node``'s codes (or scores) of ``rules`` at rows of mixed cells and prefixes.

    ``prefix`` is the ``(n, node - 1)`` arm codes each row took before the node.
    """
    out = np.zeros(len(w1))
    keys = np.column_stack([w2, l2, l3, prefix]) if node > 1 else np.column_stack([w2, l2, l3])
    for key in np.unique(keys, axis=0):
        here = np.all(keys == key, axis=1)
        cell = tuple(int(code) for code in key[3:])
        value = (rules.score if score else rules.rule)(
            node, cell, w1[here], float(key[0]), float(key[1]), float(key[2])
        )
        out[here] = value
    return out


def draw_following(rules: Rules, n: int, seed: int) -> dict[str, np.ndarray]:
    """``n`` histories of the law that follows ``rules`` at every node and stays observed."""
    rng = np.random.default_rng(seed)
    w1 = rng.uniform(-1.0, 1.0, n)
    w2 = rng.binomial(1, 0.5, n).astype(float)
    zero = np.zeros(n)
    a1 = apply_rule(rules, 1, zero[:, None][:, :0], w1, w2, zero, zero)
    l2 = rng.binomial(1, l2_prob(a1, w1, w2)).astype(float)
    a2 = apply_rule(rules, 2, a1[:, None], w1, w2, l2, zero)
    l3 = rng.binomial(1, l3_prob(a1, a2, w1, l2)).astype(float)
    a3 = apply_rule(rules, 3, np.column_stack([a1, a2]), w1, w2, l2, l3)
    return {"W1": w1, "W2": w2, "L2": l2, "L3": l3, "A1": a1, "A2": a2, "A3": a3}


@cache
def limit_learning(pseudo: str, sample: int = 0, **later: Any) -> longhand.Longhand:
    """The Q-learning with the declared learners on one exact-law limit sample of every row.

    ``later`` (``node3`` or ``node2_3``) replaces the later rules by treat-all, for the check
    that each earlier limit rule reads the learned later ones.
    """
    frame = draw(LIMIT_N, LIMIT_SEEDS[sample])
    observed = (frame["C3"] == 1).to_numpy()
    codes = [np.nan_to_num(frame[name].to_numpy(dtype=float)) for name in TREATMENT]
    columns = [
        np.nan_to_num(frame[name].to_numpy(dtype=float)) for name in ("W1", "W2", "L2", "L3")
    ]
    frame["Y"] = np.where(observed, qbar0(*codes, *columns), np.nan)
    ones = np.ones(len(frame))
    later_rules = {3: ones} if later.get("node3") else {2: ones, 3: ones} if later else None
    return longhand.q_learning(
        frame,
        np.ones(len(frame), dtype=bool),
        treatment=TREATMENT,
        censoring=CENSORING,
        history=HISTORY,
        outcome="Y",
        outcome_model=MeanLogistic,
        pseudo_model=PSEUDO_LEARNERS[pseudo],
        later_rules=later_rules,
    )


class MeanLogistic:
    """The node-3 learner of the limit: main-terms logistic fitted to the outcome's exact mean.

    Each row enters twice, as an event weighted by ``P(Y = 1 | A, L, W)`` and as a non-event
    weighted by its complement. The model is correct in each stratum, so the law's coefficients
    solve the score equations on any sample, and the limit's node-3 regression is the law's own.
    """

    def fit(self, x: np.ndarray, mean: np.ndarray) -> MeanLogistic:
        doubled = np.vstack([x, x])
        labels = np.r_[np.ones(len(x)), np.zeros(len(x))]
        weights = np.r_[mean, 1.0 - mean]
        self.model = LogisticRegression(C=1e10, tol=1e-12, max_iter=10_000)
        self.model.fit(doubled, labels, sample_weight=weights)
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(x)


def limit_rules(pseudo: str, sample: int = 0, **later: Any) -> Rules:
    """The limit rule sequence of the declared learners (:func:`limit_learning`)."""
    return fitted_rules(limit_learning(pseudo, sample, **later).models, f"{pseudo} limit")


def _prefix(history: dict[str, np.ndarray], node: int) -> np.ndarray:
    if node == 1:
        return np.zeros((len(history["W1"]), 0))
    return np.column_stack([history[f"A{k}"] for k in range(1, node)])


def _disagreement(left: Rules, right: Rules, history: dict[str, np.ndarray], node: int) -> float:
    args = (history["W1"], history["W2"], history["L2"], history["L3"])
    prefix = _prefix(history, node)
    return float(
        np.mean(apply_rule(left, node, prefix, *args) != apply_rule(right, node, prefix, *args))
    )


@cache
def design_readings(pseudo: str) -> dict[str, Any]:
    """Every design reading of one cell's limit rules (plan section 5).

    ``treated``: each node's treated share at risk; ``near``: the mass within 0.1 logit (node 3)
    or 0.01 value (nodes 1 and 2) of a tie; ``agreement``: the share of the evaluation histories
    on which the two limit samples' rules agree, by node; ``value`` and ``bound``: the limit
    sequence's value and the SD of its curve; ``plug_in`` and ``bias_units``: the Q-learning
    plug-in and its bias in units of ``bound / sqrt(DECLARED_N)``; ``reads_later``: the share of
    the mass at risk whose node-2 (node-1) limit rule moves when the later rules treat all.
    """
    rules = limit_rules(pseudo)
    integrated = rule_value(rules)
    history = draw_following(rules, EVALUATION_N, EVALUATION_SEED)
    args = (history["W1"], history["W2"], history["L2"], history["L3"])
    near = []
    for node in (1, 2, 3):
        prefix = _prefix(history, node)
        if node == 3:
            low = apply_rule(_arm(rules, 0), 3, prefix, *args, score=True)
            high = apply_rule(_arm(rules, 1), 3, prefix, *args, score=True)
            gap = np.abs(_logit_of(high) - _logit_of(low))
            near.append(float(np.mean(gap < 0.1)))
        else:
            gap = np.abs(apply_rule(rules, node, prefix, *args, score=True))
            near.append(float(np.mean(gap < 0.01)))
    agreement = tuple(
        1.0 - _disagreement(rules, limit_rules(pseudo, 1), history, node) for node in (1, 2, 3)
    )
    learning = limit_learning(pseudo)
    baseline = draw(EVALUATION_N, EVALUATION_SEED)[["W1", "W2"]].to_numpy()
    arms = [np.clip(learning.models[1, (), arm].predict(baseline), 0.0, 1.0) for arm in (0, 1)]
    plug_in = float(np.mean(np.where(arms[1] > arms[0], arms[1], arms[0])))
    bound = float(np.sqrt(integrated.variance))
    return {
        "treated": integrated.treated,
        "near": tuple(near),
        "agreement": agreement,
        "value": integrated.value,
        "bound": bound,
        "plug_in": plug_in,
        "bias_units": (plug_in - integrated.value) / (bound / np.sqrt(DECLARED_N)),
        "reads_later": (
            _disagreement(rules, limit_rules(pseudo, node3=True), history, 2),
            _disagreement(rules, limit_rules(pseudo, node2_3=True), history, 1),
        ),
    }


def _arm(rules: Rules, arm: int) -> Rules:
    """Node 3's arm-``arm`` probability under ``rules``'s models, as a score (design only)."""
    models = rules.models
    if models is None:
        raise KeyError("only a fitted rule sequence carries its models")

    def score(node: int, prefix: tuple[int, ...], w1: np.ndarray, w2: float, l2: float, l3: float):
        x = _features(node, np.atleast_1d(w1), w2, l2, l3)
        return models[node, tuple(prefix), arm].predict_proba(x)[:, 1]

    return Rules(score)


def _logit_of(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1.0 - 1e-12)
    return np.log(p) - np.log1p(-p)


@cache
def optimal_readings() -> dict[str, Any]:
    """The law's readings at the optimal rules: the static gap and the prefix dependence.

    ``prefix_a1`` (``prefix_a2``): the share of the mass at node 3 whose optimal node-3 rule
    differs between the prefixes that differ only in ``a1`` (``a2``).
    """
    history = draw_following(OPTIMAL, EVALUATION_N, EVALUATION_SEED)
    args = (history["W1"], history["W2"], history["L2"], history["L3"])
    prefix = _prefix(history, 3)
    shares = {}
    for bit, name in ((0, "prefix_a1"), (1, "prefix_a2")):
        flipped = prefix.copy()
        flipped[:, bit] = 1 - flipped[:, bit]
        shares[name] = float(
            np.mean(apply_rule(OPTIMAL, 3, prefix, *args) != apply_rule(OPTIMAL, 3, flipped, *args))
        )
    value = optimal_value()
    return {
        "value": value.value,
        "bound": float(np.sqrt(value.variance)),
        "treated": value.treated,
        "static_gap": value.value - max(static_values().values()),
        **shares,
    }


def _cumulative(a1: Any, a2: Any, a3: Any, w1: Any, w2: Any, l2: Any, l3: Any) -> np.ndarray:
    """The probability of following ``(a1, a2, a3)`` and staying observed through node 3."""
    p1 = np.where(np.asarray(a1) == 1, g1(w1, w2), 1.0 - g1(w1, w2))
    p2 = np.where(np.asarray(a2) == 1, g2(l2, a1), 1.0 - g2(l2, a1))
    p3 = np.where(np.asarray(a3) == 1, g3(l3, a2), 1.0 - g3(l3, a2))
    return np.asarray(p1 * p2 * p3 * c1(w1) * c2(l2) * c3(l3))


@cache
def positivity_readings() -> dict[str, float]:
    """The cumulative positivity of the law (plan section 5).

    ``all_paths``: the least probability, over every arm triple, cell and a 2,001-point grid of
    ``W1``, of following the triple and staying observed through node 3, the product LTMLE's
    default bound of 0.01 applies to. ``declared`` and ``squared_w1``: the least such probability
    over the evaluation histories that follow each cell's limit rules, and ``squared_w1_below``
    the share of those histories below 0.03.
    """
    w1 = np.linspace(-1.0, 1.0, 2001)
    worst = 1.0
    for w2, l2, l3 in itertools.product((0.0, 1.0), repeat=3):
        for arms in itertools.product((0, 1), repeat=3):
            worst = min(worst, float(_cumulative(*arms, w1, w2, l2, l3).min()))
    out = {"all_paths": worst}
    for pseudo in ("declared", "squared_w1"):
        h = draw_following(limit_rules(pseudo), EVALUATION_N, EVALUATION_SEED)
        cumulative = _cumulative(h["A1"], h["A2"], h["A3"], h["W1"], h["W2"], h["L2"], h["L3"])
        out[pseudo] = float(cumulative.min())
        if pseudo == "squared_w1":
            out["squared_w1_below"] = float(np.mean(cumulative < 0.03))
    return out
