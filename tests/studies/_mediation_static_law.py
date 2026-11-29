r"""The laws, learners and fits of ``mediation-static`` (plan X5 5.2 and 5.3).

Law S is confounded: ``W = (W1, W2, W3)`` with ``W1, W2 ~ U(-1, 1)`` and ``W3 ~ Bern(0.5)``, a
binary treatment ``A``, a binary mediator-outcome confounder ``Z``, a binary mediator ``M1``, a
normal mediator ``M2`` and a binary outcome ``Y``:

======  ===============================================================================
``A``   ``logit = -0.2 + 0.8 W1 - 0.6 W2 + 0.4 W3``
``Z``   ``logit = -0.4 + 1.0 A + 0.6 W1 + 0.3 W3``
``M1``  ``logit = -0.3 + 0.9 A + 0.8 Z - 0.5 W2``
``M2``  ``N(0.5 A + 0.6 Z + 0.4 M1 + 0.3 W1, 1)``
``Y``   ``logit = -0.8 + 0.5 A + 0.6 Z + 0.5 M1 + 0.4 M2 + 0.3 A M2 + 0.4 W1 - 0.3 W2 + 0.2 W3``
======  ===============================================================================

The variants of :data:`LAWS` remove terms: ``Sv`` drops ``Z`` from ``M2``; ``S0`` drops every
``Z`` term, so ``Z`` is not observed and the static functional is the natural one;
``null_iie`` drops ``A`` from ``Z``, ``M1`` and ``M2``; ``null_ide`` drops ``A`` and ``A M2``
from ``Y`` and ``A`` from ``Z``.  ``S_cont`` is ``S`` with ``Y | . ~ Beta`` of mean ``b`` and
precision 4, a bounded continuous outcome with variance ``b (1 - b) / 5``.

Every nuisance has a closed form, so a perturbed oracle (:class:`Oracle`) returns the declared
wrong version at the rows it predicts, on every fold.  :func:`grid` is the law's quadrature: a
weighted frame whose weighted means are the law's expectations, on which an in-sample fit with
the declared limits of the nuisances is the estimator's large-n limit (plan appendix A.2).
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss
from scipy.special import expit, logit
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import SplineTransformer

from cleverly.data.mediation_data import MediationData
from cleverly.estimators import _mediation_targeting
from cleverly.estimators._mediation_nuisance import arm_design
from cleverly.estimators.mediation import MediationResult, MediationTMLE
from cleverly.exceptions import DataError
from cleverly.learners._fitting import fit_learner, predict_mean

#: The study's sample size, and its truncation bound ``5 / (sqrt(n) log n)``.
N = 2_000
BOUND = 5.0 / (np.sqrt(N) * np.log(N))
#: The folds of every cross-fitted fit.
N_FOLDS = 10
COVARIATES = ("W1", "W2", "W3")
MEDIATORS = ("M1", "M2")


@dataclass(frozen=True)
class Law:
    """One variant of law S: its coefficients and whether ``Z`` is observed.

    Parameters
    ----------
    name : str
        The variant's name.
    g : tuple of float
        Intercept, ``W1``, ``W2``, ``W3`` of ``logit P(A = 1 | W)``.
    q : tuple of float
        Intercept, ``A``, ``W1``, ``W3`` of ``logit P(Z = 1 | A, W)``.
    m1 : tuple of float
        Intercept, ``A``, ``Z``, ``W2`` of ``logit P(M1 = 1 | A, Z, W)``.
    m2 : tuple of float
        ``A``, ``Z``, ``M1``, ``W1`` of the mean of ``M2``.
    y : tuple of float
        Intercept, ``A``, ``Z``, ``M1``, ``M2``, ``A M2``, ``W1``, ``W2``, ``W3`` of
        ``logit b``.
    has_z : bool
        Whether ``Z`` is in the law and the data.
    continuous : bool
        Whether ``Y`` is Beta with mean ``b`` and precision 4 rather than Bernoulli.
    """

    name: str
    g: tuple[float, ...] = (-0.2, 0.8, -0.6, 0.4)
    q: tuple[float, ...] = (-0.4, 1.0, 0.6, 0.3)
    m1: tuple[float, ...] = (-0.3, 0.9, 0.8, -0.5)
    m2: tuple[float, ...] = (0.5, 0.6, 0.4, 0.3)
    y: tuple[float, ...] = (-0.8, 0.5, 0.6, 0.5, 0.4, 0.3, 0.4, -0.3, 0.2)
    has_z: bool = True
    continuous: bool = False

    # ------------------------------------------------------------------ the mechanisms

    def g1(self, w1: Any, w2: Any, w3: Any) -> Any:
        """``P(A = 1 | W)``."""
        c = self.g
        return expit(c[0] + c[1] * w1 + c[2] * w2 + c[3] * w3)

    def q1(self, a: Any, w1: Any, w3: Any) -> Any:
        """``P(Z = 1 | A = a, W)``; zero without ``Z``."""
        if not self.has_z:
            return np.zeros_like(np.asarray(w1, dtype=float) + a)
        c = self.q
        return expit(c[0] + c[1] * a + c[2] * w1 + c[3] * w3)

    def m1_one(self, a: Any, z: Any, w2: Any) -> Any:
        """``P(M1 = 1 | A = a, Z = z, W)``."""
        c = self.m1
        return expit(c[0] + c[1] * a + c[2] * z + c[3] * w2)

    def m2_mean(self, a: Any, z: Any, m1: Any, w1: Any) -> Any:
        """The mean of ``M2`` given ``A = a``, ``Z = z``, ``M1`` and ``W``."""
        c = self.m2
        return c[0] * a + c[1] * z + c[2] * m1 + c[3] * w1

    def b(self, a: Any, z: Any, m1: Any, m2: Any, w1: Any, w2: Any, w3: Any) -> Any:
        """``E[Y | A = a, Z = z, M, W]``."""
        c = self.y
        return expit(
            c[0]
            + c[1] * a
            + c[2] * z
            + c[3] * m1
            + c[4] * m2
            + c[5] * a * m2
            + c[6] * w1
            + c[7] * w2
            + c[8] * w3
        )

    def _m_density(self, a: Any, z: Any, m1: Any, m2: Any, w1: Any, w2: Any) -> Any:
        """``p(m | a, z, w)`` up to the normal constant, which cancels in every ratio."""
        p1 = self.m1_one(a, z, w2)
        mass = np.where(np.asarray(m1) == 1, p1, 1.0 - p1)
        return mass * np.exp(-0.5 * (m2 - self.m2_mean(a, z, m1, w1)) ** 2)

    def _m_given_a(self, a: Any, m1: Any, m2: Any, w1: Any, w2: Any, w3: Any) -> Any:
        if not self.has_z:
            return self._m_density(a, 0.0, m1, m2, w1, w2)
        q = self.q1(a, w1, w3)
        return q * self._m_density(a, 1.0, m1, m2, w1, w2) + (1.0 - q) * self._m_density(
            a, 0.0, m1, m2, w1, w2
        )

    def h1(self, m1: Any, m2: Any, w1: Any, w2: Any, w3: Any) -> Any:
        """``P(A = 1 | M, W)``."""
        g = self.g1(w1, w2, w3)
        one = g * self._m_given_a(1.0, m1, m2, w1, w2, w3)
        zero = (1.0 - g) * self._m_given_a(0.0, m1, m2, w1, w2, w3)
        return one / (one + zero)

    def r1(self, a: Any, m1: Any, m2: Any, w1: Any, w2: Any, w3: Any) -> Any:
        """``P(Z = 1 | A = a, M, W)``; zero without ``Z``."""
        if not self.has_z:
            return np.zeros_like(np.asarray(w1, dtype=float))
        top = self.q1(a, w1, w3) * self._m_density(a, 1.0, m1, m2, w1, w2)
        return top / self._m_given_a(a, m1, m2, w1, w2, w3)

    # ------------------------------------------------------------------ draws

    def draw(self, n: int, seed: int) -> pd.DataFrame:
        """``n`` rows of the law from ``seed``."""
        rng = np.random.default_rng(seed)
        w1 = rng.uniform(-1.0, 1.0, n)
        w2 = rng.uniform(-1.0, 1.0, n)
        w3 = rng.binomial(1, 0.5, n).astype(float)
        a = rng.binomial(1, self.g1(w1, w2, w3)).astype(float)
        z = rng.binomial(1, self.q1(a, w1, w3)).astype(float) if self.has_z else np.zeros(n)
        m1 = rng.binomial(1, self.m1_one(a, z, w2)).astype(float)
        m2 = self.m2_mean(a, z, m1, w1) + rng.normal(size=n)
        mean = self.b(a, z, m1, m2, w1, w2, w3)
        if self.continuous:
            y = rng.beta(4.0 * mean, 4.0 * (1.0 - mean))
        else:
            y = rng.binomial(1, mean).astype(float)
        frame = {"W1": w1, "W2": w2, "W3": w3, "A": a, "M1": m1, "M2": m2, "Y": y}
        if self.has_z:
            frame["Z"] = z
        return pd.DataFrame(frame)


def _variant(name: str, **changes: Any) -> Law:
    return dataclasses.replace(Law(name), **changes)


_BASE = Law("S")
#: Every law of plan 5.2, by name.
LAWS: dict[str, Law] = {
    "S": _BASE,
    "Sv": _variant("Sv", m2=(0.5, 0.0, 0.4, 0.3)),
    "S0": _variant(
        "S0",
        m1=(-0.3, 0.9, 0.0, -0.5),
        m2=(0.5, 0.0, 0.4, 0.3),
        y=(-0.8, 0.5, 0.0, 0.5, 0.4, 0.3, 0.4, -0.3, 0.2),
        has_z=False,
    ),
    "S_cont": _variant("S_cont", continuous=True),
    "null_iie": _variant(
        "null_iie", q=(-0.4, 0.0, 0.6, 0.3), m1=(-0.3, 0.0, 0.8, -0.5), m2=(0.0, 0.6, 0.4, 0.3)
    ),
    "null_ide": _variant(
        "null_ide",
        q=(-0.4, 0.0, 0.6, 0.3),
        y=(-0.8, 0.0, 0.6, 0.5, 0.4, 0.0, 0.4, -0.3, 0.2),
    ),
}

#: The blocks ``(a', a*)`` in the engine's order, and the effects as block differences.
BLOCKS = ((1, 1), (1, 0), (0, 0))
EFFECTS = {"direct": (1, 2), "indirect": (0, 1), "total": (0, 2)}


def effect_names(law: Law) -> tuple[str, str, str]:
    """The engine's names of the direct, indirect and total effect on ``law``."""
    return ("ide", "iie", "ite") if law.has_z else ("nde", "nie", "nte")


def block_names() -> tuple[str, str, str]:
    """The engine's names of the three blocks."""
    return tuple(f"ey_med[a={t},m={c}]" for t, c in BLOCKS)  # type: ignore[return-value]


#: The ratio rows of the calibration family: each effect as a ratio of two blocks.
RATIOS = {"ide_rr": (1, 2), "iie_rr": (0, 1), "ite_rr": (0, 2)}


# ---------------------------------------------------------------------- the quadrature


def grid(law: Law, kw: int = 16, km: int = 20) -> pd.DataFrame:
    """The law's quadrature as a weighted frame, column ``weight`` summing to one.

    Gauss-Legendre over ``W1`` and ``W2`` (``kw`` nodes each), exact sums over ``W3``, ``A``,
    ``Z`` and ``M1``, and ``km``-node Gauss-Hermite over ``M2`` given the rest.  Each cell is
    split into two outcome rows whose weighted mean is ``b`` and whose weighted variance is
    the law's: ``Y`` in ``{0, 1}`` for a binary outcome, and ``b + (1 - b) / sqrt(5)`` and
    ``b - b / sqrt(5)`` for the Beta outcome of precision 4.
    """
    xg, wg = leggauss(kw)
    wg = wg / 2.0
    xm, wm = hermegauss(km)
    wm = wm / wm.sum()
    w1, w2, w3 = (a.ravel() for a in np.meshgrid(xg, xg, [0.0, 1.0], indexing="ij"))
    pw = np.einsum("i,j,k->ijk", wg, wg, [0.5, 0.5]).ravel()
    zs = (0.0, 1.0) if law.has_z else (0.0,)
    parts = []
    for a in (0.0, 1.0):
        g = law.g1(w1, w2, w3)
        pa = g if a == 1.0 else 1.0 - g
        for z in zs:
            q = law.q1(a, w1, w3)
            pz = (q if z == 1.0 else 1.0 - q) if law.has_z else 1.0
            for m1 in (0.0, 1.0):
                p1 = law.m1_one(a, z, w2)
                pm = p1 if m1 == 1.0 else 1.0 - p1
                for node, weight in zip(xm, wm, strict=True):
                    m2 = law.m2_mean(a, z, m1, w1) + node
                    parts.append(
                        pd.DataFrame(
                            {
                                "W1": w1,
                                "W2": w2,
                                "W3": w3,
                                "A": a,
                                "Z": z,
                                "M1": m1,
                                "M2": m2,
                                "p": pw * pa * pz * pm * weight,
                            }
                        )
                    )
    cells = pd.concat(parts, ignore_index=True)
    mean = law.b(
        cells["A"], cells["Z"], cells["M1"], cells["M2"], cells["W1"], cells["W2"], cells["W3"]
    ).to_numpy()
    if law.continuous:
        high, low = mean + (1.0 - mean) / np.sqrt(5.0), mean - mean / np.sqrt(5.0)
    else:
        high, low = np.ones_like(mean), np.zeros_like(mean)
    rows = pd.concat(
        [
            cells.assign(Y=high, weight=cells["p"] * mean),
            cells.assign(Y=low, weight=cells["p"] * (1 - mean)),
        ],
        ignore_index=True,
    ).drop(columns="p")
    if not law.has_z:
        rows = rows.drop(columns="Z")
    return rows.loc[rows["weight"] > 0.0].reset_index(drop=True)


def truth(law: Law, kw: int = 16, km: int = 20) -> np.ndarray:
    r"""Each block :math:`\theta(a', a^*)`, by quadrature, independently of the engine.

    .. math::

        \theta(a', a^*) = E_W \sum_{z'} q(z' \mid a^*, W) \sum_{m} p(m \mid a^*, z', W)
            \sum_z q(z \mid a', W)\, b(a', z, m, W)
    """
    xg, wg = leggauss(kw)
    wg = wg / 2.0
    xm, wm = hermegauss(km)
    wm = wm / wm.sum()
    w1, w2, w3 = (a.ravel() for a in np.meshgrid(xg, xg, [0.0, 1.0], indexing="ij"))
    pw = np.einsum("i,j,k->ijk", wg, wg, [0.5, 0.5]).ravel()
    zs = (0.0, 1.0) if law.has_z else (0.0,)
    out = []
    for treated, control in BLOCKS:
        total = np.zeros_like(pw)
        for zc in zs:
            qc = law.q1(control, w1, w3)
            pzc = (qc if zc == 1.0 else 1.0 - qc) if law.has_z else 1.0
            for m1 in (0.0, 1.0):
                p1 = law.m1_one(control, zc, w2)
                pm = p1 if m1 == 1.0 else 1.0 - p1
                for node, weight in zip(xm, wm, strict=True):
                    m2 = law.m2_mean(control, zc, m1, w1) + node
                    inner = 0.0
                    for z in zs:
                        qt = law.q1(treated, w1, w3)
                        pz = (qt if z == 1.0 else 1.0 - qt) if law.has_z else 1.0
                        inner = inner + pz * law.b(treated, z, m1, m2, w1, w2, w3)
                    total = total + pzc * pm * weight * inner
        out.append(float(np.sum(pw * total)))
    return np.array(out)


def effects(blocks: np.ndarray) -> np.ndarray:
    """``(direct, indirect, total)`` from the three blocks."""
    return np.array([blocks[i] - blocks[j] for i, j in EFFECTS.values()])


def ratios(blocks: np.ndarray) -> np.ndarray:
    """The three effects as ratios of blocks, in the order of :data:`RATIOS`."""
    return np.array([blocks[i] / blocks[j] for i, j in RATIOS.values()])


# ---------------------------------------------------------------------- learners


class Oracle(ClassifierMixin, BaseEstimator):
    """A nuisance of the law, at its truth or a declared perturbation of its logit.

    The design columns are the engine's for ``role``: ``g`` reads ``W``; ``q`` reads
    ``(A, W)``; ``h`` reads ``(M1, M2, W)``; ``r`` reads ``(A, M1, M2, W)``; ``b`` reads
    ``(A, Z, M1, M2, W)``, without ``Z`` on a law that has none.  Fitting stores nothing:
    the oracle returns the same function on every fold.

    Parameters
    ----------
    law : str
        A key of :data:`LAWS`.
    role : {"g", "q", "h", "r", "b"}
        The nuisance.
    version : str
        ``""`` for the truth, or a key of :data:`PERTURBATIONS`.
    """

    def __init__(self, law: str = "S", role: str = "g", version: str = "") -> None:
        self.law = law
        self.role = role
        self.version = version

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Oracle:
        """Record the two classes; the oracle learns nothing."""
        del X, y, sample_weight
        self.classes_ = np.array([0, 1])
        return self

    def probability(self, X: Any) -> np.ndarray:
        """``P(1 | x)`` at each row of ``X``."""
        law = LAWS[self.law]
        x = np.asarray(X, dtype=float)
        w1, w2, w3 = x[:, -3], x[:, -2], x[:, -1]
        if self.role == "g":
            p = law.g1(w1, w2, w3)
        elif self.role == "q":
            p = law.q1(x[:, 0], w1, w3)
        elif self.role == "h":
            p = law.h1(x[:, 0], x[:, 1], w1, w2, w3)
        elif self.role == "r":
            p = law.r1(x[:, 0], x[:, 1], x[:, 2], w1, w2, w3)
        elif self.role == "b":
            z = x[:, 1] if law.has_z else np.zeros(len(x))
            p = law.b(x[:, 0], z, x[:, -5], x[:, -4], w1, w2, w3)
        else:
            raise ValueError(f"no nuisance role {self.role!r}")
        p = np.asarray(p, dtype=float)
        if self.version:
            p = expit(logit(p) + PERTURBATIONS[self.version](x))
        return p

    def predict_proba(self, X: Any) -> np.ndarray:
        """``[P(0 | x), P(1 | x)]``."""
        p = self.probability(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        """``P(1 | x)``, the conditional mean a regression task reads (a Beta outcome)."""
        return self.probability(X)


def _w(x: np.ndarray, index: int) -> np.ndarray:
    return x[:, index - 3]


#: The logit shift of each perturbed oracle at its role's design (plan 5.3).
PERTURBATIONS = {
    "g1": lambda x: -2.0 * _w(x, 0) * _w(x, 1),
    "q1": lambda x: -1.5 * (2.0 * x[:, 0] - 1.0),
    "q2": lambda x: 2.0 * (2.0 * x[:, 0] - 1.0),
    "q3": lambda x: -3.0 * (2.0 * x[:, 0] - 1.0) * _w(x, 0),
    "r1": lambda x: 1.5 * (2.0 * x[:, 1] - 1.0),
    "b1": lambda x: 2.0 * (x[:, 1] - 0.5) * _w(x, 0),
    "b4": lambda x: (x[:, -4] - 0.7) * _w(x, 0),
}


class Glm(ClassifierMixin, BaseEstimator):
    """An unpenalized logistic GLM on some design columns, with an optional product column.

    Parameters
    ----------
    drop : tuple of int
        The design columns left out, by position (negative from the end).
    product : tuple of int or None
        Two design columns whose product is added, or ``None``.
    """

    def __init__(self, drop: tuple[int, ...] = (), product: tuple[int, int] | None = None) -> None:
        self.drop = drop
        self.product = product

    def _design(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        dropped = {d % x.shape[1] for d in self.drop}
        kept = x[:, [j for j in range(x.shape[1]) if j not in dropped]]
        if self.product is None:
            return kept
        return np.column_stack([kept, x[:, self.product[0]] * x[:, self.product[1]]])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Glm:
        """Fit the GLM by Newton's method (IRLS) to machine precision.

        Exact rather than iterative to a tolerance, so two GLMs of the same terms on the same
        rows agree to rounding (``h1`` against ``g`` on ``S0``), and the grid fit is the
        declared learner's large-n limit.
        """
        x = np.column_stack([np.ones(len(X)), self._design(X)])
        target = np.asarray(y, dtype=float)
        weight = np.ones(len(target)) if sample_weight is None else np.asarray(sample_weight)
        beta = np.zeros(x.shape[1])
        for _ in range(100):
            mean = expit(x @ beta)
            gradient = x.T @ (weight * (target - mean))
            hessian = (x * (weight * mean * (1.0 - mean))[:, None]).T @ x
            step = np.linalg.lstsq(hessian, gradient, rcond=None)[0]
            beta = beta + step
            if np.max(np.abs(step)) < 1e-12 * (1.0 + np.max(np.abs(beta))):
                break
        self.coef_ = beta
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """The GLM's class probabilities."""
        p = expit(self.coef_[0] + self._design(X) @ self.coef_[1:])
        return np.column_stack([1.0 - p, p])

    def predict(self, X: Any) -> np.ndarray:
        """The fitted mean, which a regression task reads (a quasi-binomial Beta outcome)."""
        return self.predict_proba(X)[:, 1]


def _spline_features(x: np.ndarray, transformers: list[Any] | None) -> tuple[np.ndarray, list[Any]]:
    """Additive cubic B-spline bases of the continuous columns, binaries passed through."""
    fitted = [] if transformers is None else transformers
    blocks = []
    for j in range(x.shape[1]):
        column = x[:, [j]]
        if transformers is None:
            if np.unique(column).size <= 2:
                fitted.append(None)
            else:
                fitted.append(
                    SplineTransformer(
                        n_knots=5,
                        degree=3,
                        knots="quantile",
                        extrapolation="linear",
                        include_bias=False,
                    ).fit(column)
                )
        spline = fitted[j]
        blocks.append(column if spline is None else spline.transform(column))
    return np.column_stack(blocks), fitted


SPLINE_C = 1.0
"""The inverse ridge penalty of the ``h`` and ``r`` spline logistic regressions.

Fixed before any pilot.  The penalty ``||beta||^2 / (2 C)`` is on the summed (not mean)
log-loss, so its weight relative to the likelihood falls as ``1/n``: the learner keeps the
unpenalized fit's population limit, while the 2 x 28 basis coefficients stop overfitting the
folds.  That limit is the projection of the true ``h`` and ``r`` on the additive class, not
the truth: the class does not contain them (logit RMS error about 0.04, at most 1.16).  The
declared limits put the truth in place of that projection, and with the projection instead
no limit of a cell that keeps ``h`` and ``r`` moves by more than 0.025 efficient SD (``S``
``b3``), far inside the flag at 0.123; the pilot measures the actual bias.  The
near-unpenalized fit (``C = 10**4``) inflated the truth cell's influence-function SE by 15-20%
at ``n = 2000`` and two- to three-fold at ``n = 500``; ``C = 1`` matched a five-fold internal
cross-validation over ``C in logspace(-2, 2, 9)`` within Monte Carlo error at a seventh of its
cost.
"""


class TrueLogit(ClassifierMixin, BaseEstimator):
    """The correctly specified ``h`` or ``r`` of the gated arms: ``expit(a + b logit truth)``.

    A logistic regression whose one feature is the true logit of the nuisance (plan 5.1), with
    its two parameters fitted by maximum likelihood on the rows it is given, so on each fold.
    It is the oracle up to a fitted two-parameter recalibration, whose estimation error is
    ``O_p(n^-1/2)``.

    Parameters
    ----------
    law : str
        A key of :data:`LAWS`.
    role : {"h", "r"}
        The nuisance.
    """

    def __init__(self, law: str = "S", role: str = "h") -> None:
        self.law = law
        self.role = role

    def _feature(self, X: Any) -> np.ndarray:
        truth = Oracle(self.law, self.role).probability(X)
        return logit(np.clip(truth, 1e-12, 1.0 - 1e-12))

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> TrueLogit:
        """Fit ``(a, b)`` by Newton's method on the one true-logit feature."""
        self.glm_ = Glm().fit(self._feature(X)[:, None], y, sample_weight)
        self.classes_ = self.glm_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """The class probabilities."""
        return self.glm_.predict_proba(self._feature(X)[:, None])

    def predict(self, X: Any) -> np.ndarray:
        """``P(1 | x)``."""
        return self.glm_.predict(self._feature(X)[:, None])


class SplineLogistic(ClassifierMixin, BaseEstimator):
    """Additive cubic-spline logistic regression with every term interacted with one column.

    The ridge penalty is :data:`SPLINE_C`, fixed for every cell and sample size.

    Parameters
    ----------
    interact : int
        The binary design column (``M1``) every other term is interacted with.
    """

    def __init__(self, interact: int = 0) -> None:
        self.interact = interact

    def _design(self, X: Any) -> np.ndarray:
        x = np.asarray(X, dtype=float)
        others = np.delete(x, self.interact, axis=1)
        features, self.splines_ = _spline_features(others, getattr(self, "splines_", None))
        flag = x[:, [self.interact]]
        return np.column_stack([flag, features, flag * features])

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> SplineLogistic:
        """Fit the spline bases on ``X`` and the logistic regression on them."""
        if hasattr(self, "splines_"):
            del self.splines_
        self.model_ = LogisticRegression(C=SPLINE_C, max_iter=5_000)
        self.model_.fit(self._design(X), np.asarray(y).astype(int), sample_weight=sample_weight)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X: Any) -> np.ndarray:
        """The class probabilities."""
        return self.model_.predict_proba(self._design(X))

    def predict(self, X: Any) -> np.ndarray:
        """The class."""
        return self.model_.predict(self._design(X))


class ArmSplineRegression(RegressorMixin, BaseEstimator):
    """Spline least squares on ``W``, fitted separately at each level of the first column ``A``."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> ArmSplineRegression:
        """One additive cubic-spline least-squares fit per arm."""
        x = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        weight = np.ones(len(target)) if sample_weight is None else np.asarray(sample_weight)
        self.arms_ = {}
        for arm in np.unique(x[:, 0]):
            rows = x[:, 0] == arm
            features, splines = _spline_features(x[rows, 1:], None)
            model = LinearRegression().fit(features, target[rows], sample_weight=weight[rows])
            self.arms_[float(arm)] = (splines, model)
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Each row's prediction from its arm's fit."""
        x = np.asarray(X, dtype=float)
        out = np.empty(len(x))
        for arm, (splines, model) in self.arms_.items():
            rows = x[:, 0] == arm
            if rows.any():
                out[rows] = model.predict(_spline_features(x[rows, 1:], splines)[0])
        return out


class Intercept(RegressorMixin, BaseEstimator):
    """The weighted mean of the target: the intercept-only pseudo-regression ``p1``."""

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> Intercept:
        """Store the weighted mean."""
        del X
        self.mean_ = float(np.average(np.asarray(y, dtype=float), weights=sample_weight))
        return self

    def predict(self, X: Any) -> np.ndarray:
        """The mean at every row."""
        return np.full(len(np.asarray(X)), self.mean_)


class GroupMean(RegressorMixin, BaseEstimator):
    """The weighted mean of the target over the training rows with the same design row.

    On :func:`grid` the design rows of ``(A, W)`` are the quadrature's cells, so this is the
    exact conditional mean: the large-n limit of a correct pseudo-regression.
    """

    def fit(self, X: Any, y: Any, sample_weight: Any = None) -> GroupMean:
        """Store each design row's weighted mean."""
        x = np.asarray(X, dtype=float)
        target = np.asarray(y, dtype=float)
        weight = np.ones(len(target)) if sample_weight is None else np.asarray(sample_weight)
        keys, inverse = np.unique(x, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        total = np.bincount(inverse, weight, minlength=len(keys))
        self.keys_ = keys
        self.means_ = np.bincount(inverse, weight * target, minlength=len(keys)) / total
        return self

    def predict(self, X: Any) -> np.ndarray:
        """Each row's group mean; a design row unseen in training raises."""
        x = np.asarray(X, dtype=float)
        index = _row_index(self.keys_, x)
        return self.means_[index]


def _row_index(keys: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The row of ``keys`` equal to each row of ``x``."""
    stacked = np.unique(np.vstack([keys, x]), axis=0, return_inverse=True)[1].reshape(-1)
    lookup = np.full(stacked.max() + 1, -1)
    lookup[stacked[: len(keys)]] = np.arange(len(keys))
    index = lookup[stacked[len(keys) :]]
    if (index < 0).any():
        raise ValueError("a design row was not seen in training")
    return index


# ---------------------------------------------------------------------- cells

#: The tags of a cell: each wrong nuisance version and its role (plan 5.3's table).
VERSION_ROLES = {
    "g1": "g",
    "g2": "g",
    "q1": "q",
    "q2": "q",
    "q3": "q",
    "h1": "h",
    "h2": "h",
    "r1": "r",
    "b1": "b",
    "b2": "b",
    "b3": "b",
    "b4": "b",
    "p1": "p",
    "p2": "p",
}
#: The engine keyword of each nuisance role.
ROLE_KEYWORDS = {
    "g": "treatment_learner",
    "q": "intermediate_learner",
    "h": "mediated_treatment_learner",
    "r": "mediated_intermediate_learner",
    "b": "outcome_learner",
    "p": "pseudo_learner",
}
#: The declared wrong learners: a GLM that leaves terms out (plan 5.3), by version.
WRONG_GLMS = {
    "g2": Glm(drop=(0,)),
    "h1": Glm(drop=(0, 1)),
    "h2": Glm(drop=(0,)),
    "b2": Glm(drop=(-5, -4)),
    "b3": Glm(drop=(-4,)),
}


#: The ``submodel_witness`` cell: the study's learners with oracle ``h`` and ``r`` (plan 5.3).
WITNESS_CELL = "oracle_hr"


def tags(cell: str) -> tuple[str, ...]:
    """The versions of a cell name such as ``"g1+q1"``; ``"truth"`` and the witness have none."""
    return () if cell in ("truth", WITNESS_CELL) else tuple(cell.split("+"))


#: The two ``h``/``r`` arms of the calibration, rate and efficiency families (plan 5.1): the
#: gated arm's correctly specified true-logit regressions, and the spline arm's readings.
CORRECT_HR = "correct"
SPLINE_HR = "spline"


def learners(
    law: Law, cell: str, *, population: bool = False, hr: str = SPLINE_HR
) -> dict[str, Any]:
    """The engine keywords of ``cell`` on ``law``.

    Correct nuisances are the study's learners on a sample (correct GLMs for ``g``, ``q``
    and ``b``; additive cubic-spline logistic regressions with ``M1`` interactions for ``h``
    and ``r``, or with ``hr=CORRECT_HR`` the true-logit regressions :class:`TrueLogit`; per-arm
    spline least squares for ``u`` and ``v``), and the truth on the quadrature
    (``population=True``), with the exact conditional mean as the correct pseudo-regression.
    A wrong version is a perturbed oracle or a declared GLM on both.
    """
    if hr not in (CORRECT_HR, SPLINE_HR):
        raise ValueError(f"hr is {CORRECT_HR!r} or {SPLINE_HR!r}; got {hr!r}")
    name = law.name
    if population:
        out: dict[str, Any] = {
            ROLE_KEYWORDS[role]: Oracle(name, role) for role in ("g", "q", "h", "r", "b")
        }
        out["pseudo_learner"] = GroupMean()
    else:
        out = {
            "treatment_learner": Glm(),
            "intermediate_learner": Glm(),
            "mediated_treatment_learner": SplineLogistic(interact=0),
            "mediated_intermediate_learner": SplineLogistic(interact=1),
            "outcome_learner": Glm(product=(0, -4)),
            "pseudo_learner": ArmSplineRegression(),
        }
        if cell == WITNESS_CELL:
            out["mediated_treatment_learner"] = Oracle(name, "h")
            out["mediated_intermediate_learner"] = Oracle(name, "r")
        elif hr == CORRECT_HR:
            out["mediated_treatment_learner"] = TrueLogit(name, "h")
            out["mediated_intermediate_learner"] = TrueLogit(name, "r")
    for tag in tags(cell):
        role = VERSION_ROLES[tag]
        if tag in PERTURBATIONS:
            out[ROLE_KEYWORDS[role]] = Oracle(name, role, tag)
        elif tag in WRONG_GLMS:
            out[ROLE_KEYWORDS[role]] = WRONG_GLMS[tag]
        elif tag == "p1":
            out["pseudo_learner"] = Intercept()
        elif tag == "p2":
            out["pseudo_learner"] = LinearRegression()
    if not law.has_z:
        out.pop("intermediate_learner")
        out.pop("mediated_intermediate_learner")
    return out


def mediation_data(law: Law, frame: pd.DataFrame) -> MediationData:
    """The study's container of ``frame``; a ``weight`` column becomes the weights."""
    data = MediationData.from_design(
        frame.drop(columns="weight", errors="ignore"),
        outcome="Y",
        treatment="A",
        covariates=list(COVARIATES),
        mediators=list(MEDIATORS),
        confounder="Z" if law.has_z else None,
        family="gaussian" if law.continuous else "binomial",
    )
    if "weight" in frame:
        weights = frame["weight"].to_numpy(dtype=float)
        data = dataclasses.replace(data, weights=weights * len(weights) / weights.sum())
    return data


def engine(
    law: Law, cell: str, *, seed: int, population: bool = False, hr: str = SPLINE_HR
) -> MediationTMLE:
    """The declared estimator of ``cell``: cross-fitted on a sample, in sample on the grid."""
    return MediationTMLE(
        functional="interventional" if law.has_z else "natural",
        cross_fit=not population,
        n_folds=N_FOLDS,
        g_bounds=BOUND,
        q_bounds=(0.0, 1.0) if law.continuous else None,
        random_state=seed,
        **learners(law, cell, population=population, hr=hr),
    )


def fit(
    law: Law,
    frame: pd.DataFrame,
    cell: str,
    *,
    seed: int,
    population: bool = False,
    hr: str = SPLINE_HR,
) -> MediationResult:
    """Fit ``cell`` on ``frame``."""
    estimator = engine(law, cell, seed=seed, population=population, hr=hr)
    return estimator.fit(mediation_data(law, frame))


# ---------------------------------------------------------------------- the second arms


def plug_in(result: MediationResult, estimator: MediationTMLE) -> np.ndarray:
    """The untargeted plug-in of each block on the fit's own folds and initial models.

    The targeting step with every tilt held at zero: the pseudo-regressions are fitted to
    the untilted pseudo-outcome by the fold rule and their mean is the estimate.
    """
    data = result.data
    y = estimator._outcome(data)
    targeting = _mediation_targeting.target_static(
        data,
        y,
        result.nuisance,
        BLOCKS,
        bound=result.targeting.bound,
        alpha=estimator.submodel_alpha,
        tol=min(estimator.tol, 1e-12),
        targeted=False,
    )
    return np.asarray(targeting.psi)


def pooled_arm(result: MediationResult, estimator: MediationTMLE) -> MediationResult:
    """The fit re-targeted under the pooled multi-column submodel, on its own folds and models.

    The mutation arm M20 of ``submodel_witness``: one ``q`` and one ``b`` tilt over every
    block, with the clever covariates as columns and no weight.  It refuses as the fit does
    when a score is not solved.
    """
    data = result.data
    targeting = _mediation_targeting.target_static(
        data,
        estimator._outcome(data),
        result.nuisance,
        BLOCKS,
        bound=result.targeting.bound,
        alpha=estimator.submodel_alpha,
        tol=min(estimator.tol, 1e-12),
        submodel="pooled",
    )
    relative = max(
        max(solve.relative for solve in targeting.tilts.values()), *targeting.final.values()
    )
    if not relative <= estimator.tol:
        raise DataError(f"the pooled arm's tilts were not solved (relative score {relative:.3g})")
    return estimator._result(data, result.nuisance, targeting, result.nuisance.folds)


def lemma1_blocks(result: MediationResult, estimator: MediationTMLE) -> tuple[np.ndarray, float]:
    r"""The blocks with the supplement's Lemma-1 ``u``, on the fit's own folds and models.

    Fold ``j``'s ``u(z, a', W)`` is the pseudo-learner's regression of
    :math:`b_j(a', z, M, W)\, c_j(z)` on ``W`` over its training rows with ``A = a'`` and
    ``Z = z``, with :math:`c_j(z) = g_j(a') q_j(z \mid a') h_j(a^*) / \{g_j(a^*) r_j(z \mid a',
    M) h_j(a')\}` and ``g``, ``h`` and ``r`` truncated at the fit's bound in the denominator.
    Its difference over ``z`` replaces the plan's ``u`` in every tilt and influence curve
    (the M19 arm).  Returns the blocks and the largest relative tilt score.
    """
    data = result.data
    nuisance = result.nuisance
    bound = result.targeting.bound
    treatment = np.asarray(data.treatment, dtype=float)
    z_obs = np.asarray(data.confounder, dtype=float)
    weights = np.asarray(data.weights, dtype=float)
    covariates = np.asarray(data.covariates, dtype=float)
    learner = nuisance.learners.pseudo
    du = []
    for fold, view in enumerate(nuisance.views):
        train = nuisance.train_rows(fold)
        out = np.zeros((data.n, len(BLOCKS)))
        for k, (treated, control) in enumerate(BLOCKS):
            at = arm_design(data, np.full(data.n, float(treated)), covariates)
            levels = []
            for z in (0, 1):
                qz = view.q[:, treated] if z == 1 else 1.0 - view.q[:, treated]
                rz = view.r[:, treated] if z == 1 else 1.0 - view.r[:, treated]
                ratio = (
                    view.g[:, treated]
                    * qz
                    * view.h[:, control]
                    / (
                        np.maximum(view.g[:, control], bound)
                        * np.maximum(rz, bound)
                        * np.maximum(view.h[:, treated], bound)
                    )
                )
                target = view.b[:, treated, z] * ratio
                rows = train[(treatment[train] == treated) & (z_obs[train] == z)]
                model = fit_learner(
                    learner, at[rows], target[rows], weights[rows], warn_unweighted=False
                )
                levels.append(predict_mean(model, at, "regression"))
            out[:, k] = levels[1] - levels[0]
        du.append(out)
    oof = np.array(du[0], copy=True)
    for fold in range(1, nuisance.folds.n_folds):
        rows = nuisance.folds.assignment == fold
        oof[rows] = du[fold][rows]
    replaced = dataclasses.replace(nuisance, du=tuple(du), oof_du=oof)
    targeting = _mediation_targeting.target_static(
        data,
        estimator._outcome(data),
        replaced,
        BLOCKS,
        bound=bound,
        alpha=estimator.submodel_alpha,
        tol=min(estimator.tol, 1e-12),
    )
    relative = max(solve.relative for solve in targeting.tilts.values())
    relative = max(relative, *targeting.final.values())
    return np.asarray(targeting.psi), float(relative)
