r"""A semi-synthetic law learned from the fitted data, with a known truth (roadmap X130, part A).

:class:`LearnedLaw` freezes a law :math:`\tilde P` from a point fit's data and one
:class:`Generator`, a treatment learner ``e`` and an outcome model ``q``:

- **Covariates.** A smoothed empirical law by default. A draw picks a source row uniformly,
  keeps its discrete columns (at most 20 distinct values) and moves its continuous part to
  :math:`\bar x_c + (x_i - \bar x_c + h L z)/\sqrt{1 + h^2}` with ``c`` the row's cell (one
  combination of the discrete columns, small cells merged into one remainder cell for the
  centring), :math:`L L^\top = \Sigma` the pooled within-cell covariance and
  :math:`z \sim N(0, I)`. Each cell keeps its mean, and its covariance when the cell
  covariances are equal: the within-cell covariance becomes
  :math:`(S_c + h^2 \Sigma)/(1 + h^2)`. That derivation is the X130 plan's own. A value that
  holds an atom (at least 5% of the rows) is not jittered, and jittered values are reflected
  into the column's range. ``h`` is the smallest bandwidth on :math:`[0, 2 h_{Scott}]` at which
  the share of drawn units whose nearest drawn neighbour (same cell, Mahalanobis metric of
  :math:`\Sigma`) came from the same source row is at most ``epsilon = 0.10``. A plain
  bootstrap leaves about 63% of drawn units with an exact copy, which a cross-fitted
  memorizing learner exploits across folds.
- **Treatment.** ``e`` fitted on ``(W, A)`` and frozen, clipped to the fit's ``g`` bounds,
  with an overlap knob on the logit scale.
- **Outcome.** ``q`` fitted per arm. The noise of a continuous outcome is drawn from a local
  pool of out-of-fold residuals of the same generator, the ``k`` rows of the arm nearest in
  frozen mean, centred on the pool's mean, so :math:`E[\epsilon \mid A, W] = 0` exactly and the
  conditional variance follows the local spread.

The truth of an estimand is its value under :math:`\tilde P`: an exact finite sum under
``covariates="empirical"``, and otherwise a streamed population average with its i.i.d.
variance :math:`V_T`.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, Final, Literal

import numpy as np
from scipy.special import expit, logit
from scipy.stats import binom

from .._refusal import RefusalReason
from ..exceptions import CapabilityError

__all__ = [
    "FrozenLearnedLaw",
    "Generator",
    "LawTruth",
    "LearnedLaw",
    "RealismTest",
]

#: The sibling share the bandwidth is chosen to reach.
SIBLING_EPSILON: Final = 0.10

#: The truth's stopping constant: the population grows until ``V_T <= kappa s^2 / R``.
TRUTH_KAPPA: Final = 0.1

#: The truth's ceiling in population points. There is no default ceiling in seconds: one would
#: make the truth, and which readings keep a verdict, depend on the machine's speed.
TRUTH_MAX_POINTS: Final = 50_000_000
TRUTH_MAX_SECONDS: Final = math.inf

#: The population chunk, as a multiple of the fit's ``n``.
TRUTH_CHUNK: Final = 20

#: The share of rows on which one value counts as an atom of a continuous column.
ATOM_SHARE: Final = 0.05

#: The most distinct values of a discrete column.
DISCRETE_LEVELS: Final = 20

#: The clip of a binary outcome mean, which the truth reads too.
BINARY_CLIP: Final = 1e-6

CovariateMode = Literal["smoothed", "empirical"]


def _smooth_regressor() -> Any:
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    return make_pipeline(SplineTransformer(n_knots=5, degree=3), RidgeCV())


def _smooth_classifier() -> Any:
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import SplineTransformer

    return make_pipeline(
        SplineTransformer(n_knots=5, degree=3), LogisticRegressionCV(max_iter=2000)
    )


@dataclass(frozen=True)
class Generator:
    """One generator of a learned law: an outcome model and a treatment learner.

    Parameters
    ----------
    name : str
        Its name in the report.
    outcome : Learner, callable or None
        The per-arm outcome learner, or a callable ``m(a, W) -> array`` of the conditional mean
        at arm code ``a``. ``None`` takes the generator's default for the outcome family.
    treatment : Learner or None
        The treatment learner. ``None`` takes the generator's default.
    kind : {"smooth", "rough", "weak", "custom"}
        Which default fills a ``None`` slot.
    """

    name: str
    outcome: Any = None
    treatment: Any = None
    kind: Literal["smooth", "rough", "weak", "custom"] = "custom"

    @classmethod
    def smooth(cls) -> Generator:
        """An additive spline model per arm (5 knots, cubic) into ridge or logistic regression.

        Returns
        -------
        Generator
            The smooth generator.
        """
        return cls("smooth", kind="smooth")

    @classmethod
    def rough(cls) -> Generator:
        """Histogram gradient boosting per arm, library defaults with early stopping.

        Returns
        -------
        Generator
            The rough generator.
        """
        return cls("rough", kind="rough")

    @classmethod
    def weak(cls) -> Generator:
        """A main-term Gaussian or logistic model per arm, the realism baseline.

        Returns
        -------
        Generator
            The weak generator.
        """
        return cls("weak", kind="weak")

    def outcome_learner(self, binary: bool) -> Any:
        """The outcome learner, with the default filled in.

        Parameters
        ----------
        binary : bool
            Whether the outcome is binary.

        Returns
        -------
        Learner or callable
            The learner, or the callable the generator holds.
        """
        if self.outcome is not None:
            return self.outcome
        from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
        from sklearn.linear_model import LinearRegression, LogisticRegression

        if self.kind == "rough":
            return (
                HistGradientBoostingClassifier(early_stopping=True)
                if binary
                else HistGradientBoostingRegressor(early_stopping=True)
            )
        if self.kind == "weak":
            return LogisticRegression(max_iter=2000) if binary else LinearRegression()
        return _smooth_classifier() if binary else _smooth_regressor()

    def treatment_learner(self) -> Any:
        """The treatment learner, with the default filled in.

        Returns
        -------
        Learner
            The learner.
        """
        if self.treatment is not None:
            return self.treatment
        from sklearn.ensemble import HistGradientBoostingClassifier
        from sklearn.linear_model import LogisticRegression

        if self.kind == "rough":
            return HistGradientBoostingClassifier(early_stopping=True)
        if self.kind == "weak":
            return LogisticRegression(max_iter=2000)
        return _smooth_classifier()


@dataclass(frozen=True)
class LawTruth:
    """The truth of one estimand under a frozen learned law.

    Parameters
    ----------
    value : float
        The truth, on the estimand's own scale.
    variance : float
        ``V_T``, the Monte Carlo variance of the truth on the reading scale (the log scale for
        a risk or odds ratio). Zero under ``covariates="empirical"``.
    points : int
        The population points it averages; the fit's ``n`` for an exact sum.
    log_scale : bool
        Whether the readings take the log of the truth.
    ceiling : bool
        Whether the population stopped at its ceiling before reaching its target variance.
    """

    value: float
    variance: float
    points: int
    log_scale: bool = False
    ceiling: bool = False

    @property
    def reading_value(self) -> float:
        """The truth on the reading scale."""
        return math.log(self.value) if self.log_scale else self.value


@dataclass(frozen=True)
class RealismTest:
    """One classifier two-sample test of real against generated rows.

    Parameters
    ----------
    on : str
        What the classifier saw: ``"(W, A, Y)"``, ``"(W_real, A, Y)"`` or ``"W"``.
    generator : str
        The generator of the generated rows.
    accuracy : float
        The held-out accuracy.
    p_value : float
        The one-sided p-value against accuracy 1/2, from Binomial(``n_test``, 1/2).
    n_test : int
        The held-out rows.
    """

    on: str
    generator: str
    accuracy: float
    p_value: float
    n_test: int


# ---------------------------------------------------------------------- covariates


def _reflect(values: np.ndarray, low: np.ndarray, high: np.ndarray) -> np.ndarray:
    width = high - low
    safe = np.where(width > 0, width, 1.0)
    u = np.mod(values - low, 2.0 * safe)
    out = low + np.where(u <= safe, u, 2.0 * safe - u)
    return np.where(width > 0, out, low)


@dataclass(frozen=True, eq=False)
class _CovariateSampler:
    source: np.ndarray
    continuous: np.ndarray
    cell: np.ndarray
    centring: np.ndarray
    cell_means: np.ndarray
    chol: np.ndarray
    atoms: tuple[np.ndarray, ...]
    low: np.ndarray
    high: np.ndarray
    h: float = 0.0
    mode: CovariateMode = "smoothed"

    @property
    def n(self) -> int:
        return int(self.source.shape[0])

    def rows(self, rng: np.random.Generator, m: int) -> np.ndarray:
        return np.asarray(rng.integers(0, self.n, size=m))

    def at(self, rows: np.ndarray, z: np.ndarray | None, h: float | None = None) -> np.ndarray:
        """The covariates of drawn ``rows`` with jitter ``z`` (``None``: no jitter)."""
        drawn = np.array(self.source[rows], dtype=float, copy=True)
        width = self.h if h is None else h
        if self.mode == "empirical" or z is None or not self.continuous.any() or width == 0.0:
            return drawn
        columns = np.flatnonzero(self.continuous)
        x = drawn[:, columns]
        mu = self.cell_means[self.centring[rows]]
        moved = mu + (x - mu + width * z @ self.chol.T) / math.sqrt(1.0 + width * width)
        for position, atoms in enumerate(self.atoms):
            if atoms.size:
                keep = np.isin(x[:, position], atoms)
                moved[:, position] = np.where(keep, x[:, position], moved[:, position])
        drawn[:, columns] = _reflect(moved, self.low, self.high)
        return drawn

    def draw(self, rng: np.random.Generator, m: int) -> tuple[np.ndarray, np.ndarray]:
        rows = self.rows(rng, m)
        dimension = int(self.continuous.sum())
        z = rng.standard_normal((m, dimension)) if dimension else None
        return rows, self.at(rows, z)

    def sibling_share(self, h: float, seed: int = 0) -> float:
        """The share of drawn units whose nearest drawn neighbour shares their source row."""
        from scipy.spatial import cKDTree

        rng = np.random.default_rng(seed)
        rows = self.rows(rng, self.n)
        dimension = int(self.continuous.sum())
        if dimension == 0:
            return float("nan")
        z = rng.standard_normal((self.n, dimension))
        drawn = self.at(rows, z, h=h)[:, self.continuous]
        whitened = np.linalg.solve(self.chol, drawn.T).T
        siblings = 0
        counted = 0
        cells = self.cell[rows]
        for label in np.unique(cells):
            members = np.flatnonzero(cells == label)
            if members.size < 2:
                continue
            tree = cKDTree(whitened[members])
            _, index = tree.query(whitened[members], k=2)
            # The first neighbour is the point itself, or an exact copy at distance 0; a copy
            # counts as a sibling either way, which the second column resolves.
            neighbour = members[index[:, 1]]
            siblings += int(np.count_nonzero(rows[neighbour] == rows[members]))
            counted += members.size
        return siblings / counted if counted else float("nan")


def _covariate_sampler(
    covariates: np.ndarray, mode: CovariateMode, epsilon: float, bandwidth: float | None
) -> tuple[_CovariateSampler, dict[str, float]]:
    n, p = covariates.shape
    distinct = np.array([np.unique(covariates[:, j]).size for j in range(p)])
    continuous = distinct > DISCRETE_LEVELS
    discrete = np.flatnonzero(~continuous)
    if discrete.size:
        _, cell = np.unique(covariates[:, discrete], axis=0, return_inverse=True)
        cell = np.asarray(cell, dtype=np.int64).reshape(-1)
    else:
        cell = np.zeros(n, dtype=np.int64)
    dimension = int(continuous.sum())
    x = covariates[:, continuous]
    counts = np.bincount(cell)
    small = counts < 2 * (dimension + 1)
    centring = np.where(small[cell], -1, cell)
    labels, centring = np.unique(centring, return_inverse=True)
    centring = np.asarray(centring, dtype=np.int64).reshape(-1)
    means = np.zeros((labels.size, dimension))
    pooled = np.zeros((dimension, dimension))
    for index in range(labels.size):
        members = centring == index
        means[index] = x[members].mean(axis=0) if dimension else means[index]
        if dimension:
            centred = x[members] - means[index]
            pooled += centred.T @ centred
    info: dict[str, float] = {"continuous_columns": float(dimension)}
    if dimension:
        pooled /= max(n - labels.size, 1)
        ridge = 1e-10 * max(float(np.trace(pooled)) / dimension, 1e-300)
        chol = np.linalg.cholesky(pooled + ridge * np.eye(dimension))
        atoms = []
        for j in range(dimension):
            values, frequency = np.unique(x[:, j], return_counts=True)
            atoms.append(values[frequency >= ATOM_SHARE * n])
        low, high = x.min(axis=0), x.max(axis=0)
    else:
        chol = np.zeros((0, 0))
        atoms = []
        low = high = np.zeros(0)
    sampler = _CovariateSampler(
        source=covariates,
        continuous=continuous,
        cell=cell,
        centring=centring,
        cell_means=means,
        chol=chol,
        atoms=tuple(atoms),
        low=low,
        high=high,
        h=0.0,
        mode=mode,
    )
    if mode == "empirical" or dimension == 0:
        info.update({"h": 0.0, "h_scott": float("nan"), "sibling_share": float("nan")})
        return sampler, info
    scott = n ** (-1.0 / (dimension + 4))
    upper = 2.0 * scott
    if bandwidth is not None:
        h = float(bandwidth)
        capped = False
    elif sampler.sibling_share(upper) > epsilon:
        h, capped = upper, True
    else:
        low_h, high_h = 0.0, upper
        for _ in range(30):
            middle = 0.5 * (low_h + high_h)
            if sampler.sibling_share(middle) <= epsilon:
                high_h = middle
            else:
                low_h = middle
            if high_h - low_h <= 1e-3 * scott:
                break
        h, capped = high_h, False
    sampler = replace(sampler, h=h)
    info.update(
        {
            "h": h,
            "h_scott": scott,
            "h_over_scott": h / scott,
            "sibling_share": sampler.sibling_share(h),
            "jitter_share": h * h / (1.0 + h * h),
            "capped": float(capped),
        }
    )
    return sampler, info


# ---------------------------------------------------------------------- the law


def _seeded(learner: Any, seed: int) -> Any:
    """A clone of ``learner`` with every ``random_state`` parameter set from ``seed``.

    A generator's fits are then a function of the law's seed: gradient boosting with early
    stopping draws its validation split, and the law is frozen once per seed.
    """
    if not hasattr(learner, "get_params"):
        return learner
    from sklearn.base import clone

    seeded = clone(learner)
    names = [
        name for name in seeded.get_params(deep=True) if name.split("__")[-1] == "random_state"
    ]
    if names:
        seeded.set_params(**{name: int(seed) % (2**31 - 1) for name in names})
    return seeded


def _fit_learner(learner: Any, x: np.ndarray, y: np.ndarray, task: str) -> Any:
    from ..learners._fitting import fit_learner

    return fit_learner(learner, x, y, warn_unweighted=False)


def _predict(model: Any, x: np.ndarray, task: str) -> np.ndarray:
    from ..learners._fitting import predict_mean

    return predict_mean(model, x, task)  # type: ignore[arg-type]


def _is_classifier(learner: Any) -> bool:
    from sklearn.base import is_classifier

    return bool(is_classifier(learner))


# Cells of one dense block of pooled residuals in ``_Pool.clipped_mean``; caps its memory.
_CLIP_BLOCK_CELLS = 1 << 20


@dataclass(frozen=True, eq=False)
class _Pool:
    """The sorted frozen means and centred out-of-fold residuals of one arm."""

    means: np.ndarray
    residuals: np.ndarray
    index: np.ndarray
    k: int
    prefix: np.ndarray

    @classmethod
    def build(cls, means: np.ndarray, residuals: np.ndarray, rows: np.ndarray) -> _Pool:
        order = np.lexsort((rows, means))
        sorted_residuals = residuals[order]
        k = min(max(20, math.ceil(math.sqrt(means.size))), means.size)
        return cls(
            means=means[order],
            residuals=sorted_residuals,
            index=rows[order],
            k=k,
            prefix=np.concatenate(([0.0], np.cumsum(sorted_residuals))),
        )

    def starts(self, mu: np.ndarray) -> np.ndarray:
        """The first sorted position of each query's window of ``k`` nearest rows.

        A row is nearer when its frozen mean is closer; ties go to the smaller row index.
        """
        size = self.means.size
        low = np.zeros(mu.shape, dtype=np.int64)
        high = np.full(mu.shape, size - self.k, dtype=np.int64)
        while True:
            active = low < high
            if not active.any():
                return low
            middle = (low + high) // 2
            left = mu - self.means[middle]
            right = self.means[np.minimum(middle + self.k, size - 1)] - mu
            index_left = self.index[middle]
            index_right = self.index[np.minimum(middle + self.k, size - 1)]
            move = (left > right) | ((left == right) & (index_left > index_right))
            low = np.where(active & move, middle + 1, low)
            high = np.where(active & ~move, middle, high)

    def window_mean(self, starts: np.ndarray) -> np.ndarray:
        return (self.prefix[starts + self.k] - self.prefix[starts]) / self.k

    def draw(self, rng: np.random.Generator, mu: np.ndarray) -> np.ndarray:
        starts = self.starts(mu)
        picked = starts + rng.integers(0, self.k, size=mu.size)
        return self.residuals[picked] - self.window_mean(starts)

    def clipped_mean(
        self, mu_pool: np.ndarray, mean: np.ndarray, bounds: tuple[float, float]
    ) -> np.ndarray:
        """``E[clip(mean + r - rbar)]`` over each point's pool, the bounded conditional mean."""
        starts = self.starts(mu_pool)
        rbar = self.window_mean(starts)
        low, high = bounds
        shift = mean - rbar
        result = np.asarray(mean, dtype=float).copy()
        # A point whose whole pool lies inside the bounds needs no clip: its mean is ``mean``.
        may_clip = np.flatnonzero(
            (shift + self.residuals.min() < low) | (shift + self.residuals.max() > high)
        )
        offsets = np.arange(self.k)
        block = max(1, _CLIP_BLOCK_CELLS // self.k)
        for begin in range(0, may_clip.size, block):
            rows = may_clip[begin : begin + block]
            residuals = self.residuals[starts[rows, None] + offsets[None, :]]
            values = np.clip(shift[rows, None] + residuals, low, high)
            result[rows] = values.mean(axis=1)
        return result


@dataclass(frozen=True)
class LearnedLaw:
    """A semi-synthetic law learned from a point fit's data, with a known truth.

    Parameters
    ----------
    generators : tuple of Generator, default=(Generator.smooth(), Generator.rough())
        The generators. The learned plasmode reads each one.
    covariates : {"smoothed", "empirical"} or callable, default="smoothed"
        The covariate law: the smoothed empirical law, the plain bootstrap of the rows, or a
        callable ``(n, rng) -> covariate matrix`` with the fit's columns.
    overlap : float, default=1.0
        The overlap knob ``kappa > 0``: ``logit g`` becomes ``kappa logit g`` before the clip.
    effect : float, callable or None, default=None
        Replaces the contrast of a binary arm: ``m(1, w) = m(0, w) + f(w)``, on the logit scale
        for a binary outcome. ``None`` keeps the fitted contrast.
    residuals : array-like or None, default=None
        A user's own out-of-sample residual of each fitted row, for a callable outcome. A
        generator that fits a learner ignores it and notes so, because its pool is indexed by
        that learner's own fitted mean.
    epsilon : float, default=0.10
        The sibling share the bandwidth is chosen to reach.
    bandwidth : float or None, default=None
        A fixed bandwidth in place of the rule; for tests and studies.
    """

    generators: tuple[Generator, ...] = field(
        default_factory=lambda: (Generator.smooth(), Generator.rough())
    )
    covariates: Any = "smoothed"
    overlap: float = 1.0
    effect: Any = None
    residuals: Any = None
    epsilon: float = SIBLING_EPSILON
    bandwidth: float | None = None

    def __post_init__(self) -> None:
        if not self.generators:
            raise ValueError("a learned law needs at least one generator")
        names = [generator.name for generator in self.generators]
        if len(set(names)) != len(names):
            raise ValueError(f"generator names must differ; got {names}")
        if not (callable(self.covariates) or self.covariates in ("smoothed", "empirical")):
            raise ValueError("covariates must be 'smoothed', 'empirical' or a callable")
        if not self.overlap > 0:
            raise ValueError("overlap must be positive")

    def fit(
        self, result: Any, generator: Generator | str | None = None, *, seed: int = 0
    ) -> FrozenLearnedLaw:
        """Freeze the law of one generator on a fit.

        Parameters
        ----------
        result : TMLEResult
            A point fit with a binary or categorical arm.
        generator : Generator, str or None
            The generator, its name, or ``None`` for the first.
        seed : int
            Seed of the generator fits and the bandwidth rule.

        Returns
        -------
        FrozenLearnedLaw
            The frozen law.
        """
        if generator is None:
            chosen = self.generators[0]
        elif isinstance(generator, str):
            matches = [item for item in self.generators if item.name == generator]
            if not matches:
                raise KeyError(f"no generator named {generator!r}")
            chosen = matches[0]
        else:
            chosen = generator
        return FrozenLearnedLaw.build(self, result, chosen, seed=seed)


def learned_law_refusal(result: Any, law: LearnedLaw) -> CapabilityError | None:
    """The refusal of a learned law on ``result``, or ``None`` when Part A builds it.

    Parameters
    ----------
    result : TMLEResult
        The fit.
    law : LearnedLaw
        The requested law.

    Returns
    -------
    CapabilityError or None
        The error to raise.
    """
    from ._learner_refusals import learner_tools_refusal

    refusal = learner_tools_refusal(result, "learned_plasmode")
    if refusal is not None:
        return CapabilityError.from_refusal(refusal)
    data = result.data
    if data.is_weighted:
        return CapabilityError(
            "learned_plasmode has no generated law for a fit with weights: rows drawn from the "
            "unweighted empirical law that keep their weights describe a mixed law. A learned "
            "law does not change that",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Refute an unweighted fit, or use tests=('subset',).",
            roadmap="X82",
        )
    structure = None
    if data.is_continuous_treatment or not data.has_arms:
        structure = "a continuous treatment"
    elif data.has_missing_outcome or data.has_missing_treatment or data.has_intermediate:
        structure = "an observation process"
    elif data.cluster is not None:
        structure = "a clustered fit"
    if structure is not None:
        return CapabilityError(
            f"the learned law for {structure} is Part B of X130; until it ships, the "
            "declared-process plasmode (tests=('plasmode',)) runs on this fit",
            reason=RefusalReason.IMPLEMENTATION_GAP,
            alternative="Run tests=('plasmode',) with a declared outcome process.",
            roadmap="X130",
        )
    if law.residuals is not None:
        residuals = np.asarray(law.residuals, dtype=float).reshape(-1)
        if residuals.size != data.n or not np.all(np.isfinite(residuals)):
            return CapabilityError(
                f"residuals= must hold one finite out-of-sample residual per row of the fit "
                f"({data.n}); it holds {residuals.size}"
                + ("" if np.all(np.isfinite(residuals)) else ", not all finite"),
                reason=RefusalReason.INVALID_DECLARATION,
            )
    if callable(law.covariates) and data.strata is not None:
        return CapabilityError(
            "a stratum is recorded per row of the data, and a user's covariate sampler draws "
            "points with no source row to carry it from, so a drawn stratum would be "
            "independent of the drawn covariates; declare covariates='empirical' or "
            "'smoothed', where each point keeps its source row's stratum",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    known = data.known_treatment
    if known is not None and callable(law.covariates):
        return CapabilityError(
            "a known mechanism is recorded per row of the data, and a user's covariate sampler "
            "draws points with no source row to carry it from; declare covariates='empirical', "
            "where the known mechanism is carried per source row",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if known is not None and law.covariates == "smoothed":
        sampler, _ = _covariate_sampler(
            np.asarray(data.covariates, dtype=float), "empirical", law.epsilon, None
        )
        values = np.asarray(known.values, dtype=float)
        varies = False
        for label in np.unique(sampler.cell):
            members = sampler.cell == label
            if np.ptp(values[members], axis=0).max() > 1e-12:
                varies = True
                break
        if varies:
            return CapabilityError(
                "a known mechanism is recorded per row of the data, and a smoothed covariate is "
                "a new point where that row's probability is not the mechanism; declare "
                "covariates='empirical', where the known mechanism is carried per source row",
                reason=RefusalReason.INVALID_DECLARATION,
            )
    if known is not None and law.overlap != 1.0:
        return CapabilityError(
            "the overlap knob reshapes a learned treatment model, and this fit declares a known "
            "mechanism, which the learned law carries as declared; drop overlap= or refute a "
            "fit without the known mechanism",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    arms = np.unique(np.asarray(data.treatment, dtype=float))
    if law.effect is not None and arms.size > 2:
        return CapabilityError(
            "an effect function must be given for each non-reference arm, and the learned law "
            "of Part A takes one effect for a binary arm only",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    binary_outcome = data.family == "binomial"
    for generator in law.generators:
        slots = [("treatment", generator.treatment_learner())]
        outcome = generator.outcome_learner(binary_outcome)
        if binary_outcome and not _is_outcome_callable(outcome):
            slots.append(("outcome", outcome))
        for slot, learner in slots:
            if not hasattr(learner, "predict_proba"):
                return CapabilityError(
                    f"generator {generator.name!r}: its {slot} learner "
                    f"{type(learner).__name__} cannot predict probabilities for a binary node; "
                    "pass a classifier",
                    reason=RefusalReason.INVALID_DECLARATION,
                )
    return None


def _is_outcome_callable(outcome: Any) -> bool:
    """Whether a generator's outcome is a mean function rather than a learner."""
    return callable(outcome) and not hasattr(outcome, "fit")


def smoothed_target_refusal(target: Any, estimand: str) -> CapabilityError | None:
    """The refusal of a target that a smoothed or user-sampled covariate law cannot value.

    Parameters
    ----------
    target : PointTarget
        The fit's target of ``estimand``.
    estimand : str
        The alias.

    Returns
    -------
    CapabilityError or None
        The error, or ``None`` when the streamed truth values it.
    """
    if target.kind in SMOOTHED_REFUSED_KINDS:
        return CapabilityError(
            f"{estimand}: this target is defined row by row on the fitted data "
            f"({SMOOTHED_REFUSED_KINDS[target.kind]}), so it has no value at a smoothed "
            "covariate; declare covariates='empirical', where the target is the exact finite "
            "sum over the rows",
            reason=RefusalReason.INVALID_DECLARATION,
        )
    if target.kind == "msm" and target.projection is not None:
        link = target.projection.link
        if link != "identity":
            return CapabilityError(
                f"the smoothed learned law has no streamed truth for an MSM with link {link!r}: "
                "its projection is not a function of streamed sums; declare "
                "covariates='empirical'",
                reason=RefusalReason.IMPLEMENTATION_GAP,
                alternative="LearnedLaw(covariates='empirical').",
                roadmap="X130",
            )
    return None


#: The target kinds a smoothed law refuses, with the reason (pinned by test 17).
SMOOTHED_REFUSED_KINDS: Final = {
    "projection": (
        "a conditional contrast's projection reads the effect-modification basis evaluated on "
        "the fitted rows"
    ),
}


@dataclass(frozen=True, eq=False)
class FrozenLearnedLaw:
    """A learned law frozen on one fit and one generator.

    Build one with :meth:`LearnedLaw.fit`.

    Parameters
    ----------
    law : LearnedLaw
        The declaration it was built from.
    generator : Generator
        Its generator.
    result : TMLEResult
        The fit it was learned from.
    sampler : _CovariateSampler
        The covariate law.
    arm_codes : tuple of float
        The arm codes.
    treatment_model : Any
        The frozen treatment learner, or ``None`` for a known mechanism.
    outcome_models : dict of float to Any
        The frozen outcome model of each arm, or a callable.
    pools : dict of float to _Pool or None
        The residual pool of each arm; ``None`` for a binary outcome.
    bounds : tuple of float
        The clip of the treatment probabilities.
    outcome_bounds : tuple of float or None
        The declared outcome bounds a continuous outcome is clipped to.
    smoothing : dict of str to float
        The bandwidth report: ``h``, ``h_scott``, ``h_over_scott``, ``sibling_share``,
        ``jitter_share`` and ``capped``.
    variance_ratio : dict of float to float
        Per arm, generated over real ``Var(Y | A)`` on one draw of ``n``.
    notes : tuple of str
        Report sentences: the bandwidth cap, a callable outcome's in-sample residuals, a
        generator learner that matches an analysis learner.
    covariate_callable : callable or None, default=None
        The user's covariate sampler ``(n, rng) -> frame`` when ``LearnedLaw(covariates=...)``
        is a callable; ``None`` otherwise.
    """

    law: LearnedLaw
    generator: Generator
    result: Any
    sampler: _CovariateSampler
    arm_codes: tuple[float, ...]
    treatment_model: Any
    outcome_models: dict[float, Any]
    pools: dict[float, _Pool] | None
    bounds: tuple[float, float]
    outcome_bounds: tuple[float, float] | None
    smoothing: dict[str, float]
    variance_ratio: dict[float, float] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    covariate_callable: Callable[..., Any] | None = None

    # ------------------------------------------------------------------ build

    @classmethod
    def build(
        cls, law: LearnedLaw, result: Any, generator: Generator, *, seed: int = 0
    ) -> FrozenLearnedLaw:
        """Freeze ``law`` with ``generator`` on ``result``.

        Parameters
        ----------
        law : LearnedLaw
            The declaration.
        result : TMLEResult
            The fit.
        generator : Generator
            The generator.
        seed : int
            Seed of the cross-fit of the residuals and the bandwidth rule.

        Returns
        -------
        FrozenLearnedLaw
            The frozen law.
        """
        refusal = learned_law_refusal(result, law)
        if refusal is not None:
            raise refusal
        from ._point_generated import PLASMODE_G_BOUNDS

        data = result.data
        covariates = np.asarray(data.covariates, dtype=float)
        mode: CovariateMode = "empirical" if law.covariates == "empirical" else "smoothed"
        covariate_callable = law.covariates if callable(law.covariates) else None
        # A user's sampler replaces the smoothing, so no bandwidth is searched or reported.
        sampler, smoothing = _covariate_sampler(
            covariates, mode, law.epsilon, law.bandwidth if covariate_callable is None else 0.0
        )
        if covariate_callable is not None:
            smoothing = {"continuous_columns": smoothing["continuous_columns"]}
        codes = tuple(float(code) for code in data.arm_codes)
        binary_outcome = data.family == "binomial"
        recorded = getattr(getattr(result, "config", None), "g_bounds", None)
        bounds = PLASMODE_G_BOUNDS
        if isinstance(recorded, tuple) and len(recorded) == 2:
            bounds = (float(recorded[0]), float(recorded[1]))
        treatment = np.asarray(data.treatment, dtype=float)
        treatment_model = None
        if data.known_treatment is None:
            learner = _seeded(generator.treatment_learner(), seed)
            label = (treatment == codes[1]).astype(int) if len(codes) == 2 else treatment
            treatment_model = _fit_learner(learner, covariates, label, "classification")
        outcome = np.asarray(data.outcome, dtype=float)
        outcome_learner = _seeded(generator.outcome_learner(binary_outcome), seed + 1)
        task = (
            "classification" if binary_outcome and _is_classifier(outcome_learner) else "regression"
        )
        notes: list[str] = []
        models: dict[float, Any] = {}
        pools: dict[float, _Pool] | None = None if binary_outcome else {}
        rng = np.random.default_rng(seed)
        q_bounds = getattr(result.estimator, "q_bounds", None)
        outcome_bounds = (
            (float(q_bounds[0]), float(q_bounds[1]))
            if q_bounds is not None and not binary_outcome
            else None
        )
        user_residuals = None if law.residuals is None else np.asarray(law.residuals, dtype=float)
        if user_residuals is not None and not (
            callable(outcome_learner) and not hasattr(outcome_learner, "fit")
        ):
            notes.append(
                f"Generator {generator.name!r} fits a learner, so its residual pool holds that "
                "learner's own out-of-fold residuals; residuals= applies to a callable outcome "
                "only."
            )
        for code in codes:
            members = np.flatnonzero(treatment == code)
            if callable(outcome_learner) and not hasattr(outcome_learner, "fit"):
                models[code] = outcome_learner
                fitted_mean = np.asarray(outcome_learner(code, covariates[members]), dtype=float)
                if user_residuals is not None:
                    residuals = user_residuals[members]
                else:
                    residuals = outcome[members] - fitted_mean
            else:
                model = _fit_learner(outcome_learner, covariates[members], outcome[members], task)
                models[code] = model
                fitted_mean = _predict(model, covariates[members], task)
                # A pool is indexed by this model's own fitted mean, so it carries this model's
                # own out-of-fold residuals; ``residuals=`` belongs to a callable outcome only.
                residuals = _out_of_fold_residuals(
                    outcome_learner, covariates[members], outcome[members], task, rng
                )
            if pools is not None:
                pools[code] = _Pool.build(fitted_mean, residuals, members)
        if (
            callable(outcome_learner)
            and not hasattr(outcome_learner, "fit")
            and user_residuals is None
        ):
            notes.append(
                "The outcome is a callable, so its residual pool uses its residuals on the "
                "fit's rows; they are out of sample only if the callable was not fit on these "
                "rows, and if it was they shrink the noise."
            )
        if smoothing.get("capped"):
            notes.append(
                f"The sibling share at twice Scott's bandwidth is "
                f"{smoothing['sibling_share']:.3f}, above {law.epsilon:g}: the near-copies "
                "were not reduced to epsilon."
            )
        notes.extend(_same_learner_notes(result, generator, binary_outcome))
        frozen = cls(
            law=law,
            generator=generator,
            result=result,
            sampler=sampler,
            arm_codes=codes,
            treatment_model=treatment_model,
            outcome_models=models,
            pools=pools,
            bounds=bounds,
            outcome_bounds=outcome_bounds,
            smoothing=smoothing,
            notes=tuple(notes),
            covariate_callable=covariate_callable,
        )
        ratio = frozen._variance_ratio(seed)
        return replace(frozen, variance_ratio=ratio)

    # ------------------------------------------------------------------ the law at points

    @property
    def binary_outcome(self) -> bool:
        """Whether the outcome is binary."""
        return self.result.data.family == "binomial"

    def probabilities(self, covariates: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        """``(m, K)`` clipped, knobbed treatment probabilities at ``covariates``.

        Parameters
        ----------
        covariates : ndarray
            The points.
        rows : ndarray or None
            Their source rows, which a known mechanism reads.

        Returns
        -------
        ndarray
            One column per arm code.
        """
        known = self.result.data.known_treatment
        if known is not None:
            assert rows is not None
            return np.asarray(known.values, dtype=float)[rows]
        kappa = float(self.law.overlap)
        if len(self.arm_codes) == 2:
            from ..learners._fitting import predict_mean

            treated = predict_mean(self.treatment_model, covariates, "classification")
            treated = np.clip(treated, 1e-12, 1.0 - 1e-12)
            treated = np.clip(expit(kappa * logit(treated)), *self.bounds)
            return np.column_stack([1.0 - treated, treated])
        from ..learners._fitting import predict_probabilities

        fitted = predict_probabilities(self.treatment_model, covariates, self.arm_codes)
        logged = kappa * np.log(np.clip(fitted, 1e-12, 1.0))
        logged -= logged.max(axis=1, keepdims=True)
        tilted = np.exp(logged)
        tilted /= tilted.sum(axis=1, keepdims=True)
        floored = np.maximum(tilted, self.bounds[0])
        return np.asarray(floored / floored.sum(axis=1, keepdims=True), dtype=float)

    def pre_knob_mean(self, code: float, covariates: np.ndarray) -> np.ndarray:
        """The frozen outcome mean of arm ``code`` before the effect knob.

        Parameters
        ----------
        code : float
            The arm code.
        covariates : ndarray
            The points.

        Returns
        -------
        ndarray
            The mean at each point.
        """
        model = self.outcome_models[code]
        if callable(model) and not hasattr(model, "predict"):
            mean = np.asarray(model(code, covariates), dtype=float)
        else:
            task = (
                "classification" if self.binary_outcome and _is_classifier(model) else "regression"
            )
            mean = _predict(model, covariates, task)
        if self.binary_outcome:
            mean = np.clip(mean, BINARY_CLIP, 1.0 - BINARY_CLIP)
        return np.asarray(mean, dtype=float)

    def mean(self, code: float, covariates: np.ndarray) -> np.ndarray:
        """The outcome mean of arm ``code`` after the effect knob (clipped for a binary outcome).

        Parameters
        ----------
        code : float
            The arm code.
        covariates : ndarray
            The points.

        Returns
        -------
        ndarray
            The mean at each point.
        """
        effect = self.law.effect
        if effect is None or code == self.arm_codes[0]:
            return self.pre_knob_mean(code, covariates)
        if len(self.arm_codes) != 2:
            raise ValueError("the effect knob replaces the contrast of a binary arm")
        base = self.pre_knob_mean(self.arm_codes[0], covariates)
        shift = (
            np.asarray(effect(covariates), dtype=float)
            if callable(effect)
            else np.full(covariates.shape[0], float(effect))
        )
        if self.binary_outcome:
            return np.clip(expit(logit(base) + shift), BINARY_CLIP, 1.0 - BINARY_CLIP)
        return base + shift

    def conditional_mean(self, code: float, covariates: np.ndarray) -> np.ndarray:
        """The exact conditional mean of the drawn outcome at arm ``code``.

        A bounded outcome averages the clipped noise over the point's pool.

        Parameters
        ----------
        code : float
            The arm code.
        covariates : ndarray
            The points.

        Returns
        -------
        ndarray
            ``E[Y | A = code, W]`` under the law.
        """
        mean = self.mean(code, covariates)
        if self.outcome_bounds is None or self.pools is None:
            return mean
        pool_mean = self.pre_knob_mean(code, covariates)
        return self.pools[code].clipped_mean(pool_mean, mean, self.outcome_bounds)

    # ------------------------------------------------------------------ draws

    def _points(self, rng: np.random.Generator, m: int) -> tuple[np.ndarray, np.ndarray]:
        if self.covariate_callable is not None:
            drawn = np.asarray(self.covariate_callable(m, rng), dtype=float)
            if drawn.shape != (m, self.sampler.source.shape[1]):
                raise ValueError(
                    f"the covariate callable returned shape {drawn.shape}; expected "
                    f"{(m, self.sampler.source.shape[1])}"
                )
            return self.sampler.rows(rng, m), drawn
        return self.sampler.draw(rng, m)

    def _treatment(self, rng: np.random.Generator, probabilities: np.ndarray) -> np.ndarray:
        cumulative = np.cumsum(probabilities, axis=1)
        uniform = np.asarray(rng.random(probabilities.shape[0]), dtype=float)
        index = np.minimum(
            np.sum(uniform[:, None] >= cumulative, axis=1), probabilities.shape[1] - 1
        )
        return np.asarray(self.arm_codes, dtype=float)[index]

    def _outcome(
        self, rng: np.random.Generator, treatment: np.ndarray, covariates: np.ndarray
    ) -> np.ndarray:
        outcome = np.empty(treatment.size, dtype=float)
        for code in self.arm_codes:
            members = treatment == code
            if not members.any():
                continue
            mean = self.mean(code, covariates[members])
            if self.binary_outcome:
                outcome[members] = (rng.random(int(members.sum())) < mean).astype(float)
                continue
            assert self.pools is not None
            noise = self.pools[code].draw(rng, self.pre_knob_mean(code, covariates[members]))
            value = mean + noise
            if self.outcome_bounds is not None:
                value = np.clip(value, *self.outcome_bounds)
            outcome[members] = value
        return outcome

    def draw(self, n: int, seed: int) -> Any:
        """Draw ``n`` i.i.d. units as a :class:`~cleverly.CausalData` with the fit's columns.

        Parameters
        ----------
        n : int
            Units.
        seed : int
            Seed.

        Returns
        -------
        CausalData
            The drawn data, refittable with the fit's estimator.
        """
        return self._draw(n, seed)[1]

    def _draw(self, n: int, seed: int) -> tuple[np.ndarray, Any]:
        """The source rows of a draw and the drawn data."""
        data = self.result.data
        rng = np.random.default_rng(seed)
        for _ in range(1000):
            rows, covariates = self._points(rng, n)
            probabilities = self.probabilities(covariates, rows)
            treatment = self._treatment(rng, probabilities)
            if np.unique(treatment).size == len(self.arm_codes):
                break
        else:  # pragma: no cover - a 1000-fold failure needs an arm share near 0
            raise RuntimeError("the learned law left an arm empty 1000 times")
        outcome = self._outcome(rng, treatment, covariates)
        sample = replace(data.subset(rows), covariates=covariates)
        sample = sample.with_treatment(treatment)
        if data.known_treatment is not None:
            from ..data.known_mechanism import KnownMechanism

            sample = replace(
                sample,
                known_treatment=KnownMechanism(
                    np.asarray(data.known_treatment.values, dtype=float)[rows],
                    "array",
                    law=data.known_treatment.law,
                ),
            )
        return rows, sample.with_outcome(outcome, family=data.family)

    def frame(self, n: int, seed: int) -> Any:
        """Draw ``n`` units as a dataframe with the fit's column names and arm labels.

        Parameters
        ----------
        n : int
            Units.
        seed : int
            Seed.

        Returns
        -------
        dataframe
            The drawn rows.
        """
        drawn = self.draw(n, seed)
        frame = drawn.to_frame()
        labels = np.array([drawn.arm_label(code) for code in drawn.treatment], dtype=object)
        frame[drawn.treatment_name] = labels
        return frame

    def as_dgp(
        self, estimand: str, *, variance_target: float
    ) -> Callable[[int, int], tuple[Any, dict[str, float]]]:
        """A ``(n, seed) -> (frame, truth)`` callable that ``CoverageStudy`` accepts.

        ``CoverageStudy`` reads the truth as exact. Under smoothing it is a streamed
        population mean with variance ``LawTruth.variance``, so ``variance_target`` is
        required: set it well below the squared Monte Carlo SE of the study's bias (about
        ``0.01 s^2 / R`` for ``R`` replicates with SD ``s``) so its error does not show in the
        bias. The empirical law's truth is an exact finite sum and ignores it.

        Parameters
        ----------
        estimand : str
            The fit's reported alias whose truth the callable returns.
        variance_target : float
            The truth's target variance.

        Returns
        -------
        callable
            The generator.
        """
        truth = self.truth(estimand, variance_target=variance_target)

        def dgp(n: int, seed: int) -> tuple[Any, dict[str, float]]:
            return self.frame(n, seed), {estimand: truth.value}

        return dgp

    # ------------------------------------------------------------------ realism

    def _variance_ratio(self, seed: int) -> dict[float, float]:
        data = self.result.data
        drawn = self.draw(data.n, seed + 1)
        out: dict[float, float] = {}
        for code in self.arm_codes:
            real = np.asarray(data.outcome, dtype=float)[np.asarray(data.treatment) == code]
            generated = np.asarray(drawn.outcome, dtype=float)[np.asarray(drawn.treatment) == code]
            if real.size > 1 and generated.size > 1 and np.var(real) > 0:
                out[code] = float(np.var(generated, ddof=1) / np.var(real, ddof=1))
        return out

    def realism(self, seed: int = 0) -> tuple[RealismTest, ...]:
        """The three classifier two-sample tests of real against generated rows.

        Parameters
        ----------
        seed : int
            Seed of the draw and the split.

        Returns
        -------
        tuple of RealismTest
            On ``(W, A, Y)``, on ``(W_real, A~, Y~)``, and on ``W``.
        """
        data = self.result.data
        rng = np.random.default_rng(seed)
        n = data.n
        real_w = np.asarray(data.covariates, dtype=float)
        real = np.column_stack([real_w, data.treatment, data.outcome])
        rows, drawn = self._draw(n, int(rng.integers(0, 2**31 - 1)))
        generated = np.column_stack([drawn.covariates, drawn.treatment, drawn.outcome])
        # The real covariates with a generated treatment and outcome.
        probabilities = self.probabilities(real_w, np.arange(n))
        treatment = self._treatment(rng, probabilities)
        outcome = self._outcome(rng, treatment, real_w)
        held = np.column_stack([real_w, treatment, outcome])
        # A generated row shares its source row's side of the split: a bootstrap draw
        # repeats real covariates, and a classifier that memorises them would otherwise score
        # below one half on the paired rows of the test side.
        own = np.arange(n)
        tests = (
            ("(W, A, Y)", real, generated, rows),
            ("(W_real, A, Y)", real, held, own),
            ("W", real_w, np.asarray(drawn.covariates, dtype=float), rows),
        )
        return tuple(
            _two_sample(
                on, self.generator.name, left, right, sources, int(rng.integers(0, 2**31 - 1))
            )
            for on, left, right, sources in tests
        )

    # ------------------------------------------------------------------ truth

    def target(self, estimand: str, data: Any | None = None) -> Any:
        """The fit's point target of ``estimand``, built on ``data`` (the fitted rows by default).

        Parameters
        ----------
        estimand : str
            A reported alias.
        data : CausalData or None
            The rows the target's per-row arrays are evaluated on.

        Returns
        -------
        PointTarget
            The target.
        """
        from .refute import _validate_generated_eligibility

        view = self.result if data is None else _DataView(self.result, data)
        return _validate_generated_eligibility(view, estimand, None, "learned_plasmode")

    def truth(
        self,
        estimand: str,
        *,
        variance_target: float | None = None,
        max_points: int = TRUTH_MAX_POINTS,
        max_seconds: float = TRUTH_MAX_SECONDS,
        seed: int = 0,
    ) -> LawTruth:
        """The estimand's value under this law, with its Monte Carlo variance.

        Parameters
        ----------
        estimand : str
            A reported alias of the fit.
        variance_target : float or None
            Stop the population once ``V_T`` is at most this, on the reading scale. ``None``
            stops after ten chunks of ``20 n`` points.
        max_points : int
            The ceiling on population points.
        max_seconds : float
            The ceiling on seconds, unbounded by default. A finite value makes the truth
            depend on the machine's speed, so a seed no longer reproduces it.
        seed : int
            Seed of the population, independent of the replicate draws.

        Returns
        -------
        LawTruth
            The truth.
        """
        moved = row_order_refusal(self.result, estimand)
        if moved is not None:
            raise moved
        target = self.target(estimand)
        log_scale = bool(target.ratio)
        if self.sampler.mode == "empirical" and self.covariate_callable is None:
            return self._exact_truth(target, log_scale)
        refused = smoothed_target_refusal(target, estimand)
        if refused is not None:
            raise refused
        return self._streamed_truth(
            estimand, target, log_scale, variance_target, max_points, max_seconds, seed
        )

    def _exact_truth(self, target: Any, log_scale: bool) -> LawTruth:
        data = self.result.data
        covariates = np.asarray(data.covariates, dtype=float)
        rows = np.arange(data.n)
        probabilities = self.probabilities(covariates, rows)
        means = {code: self.conditional_mean(code, covariates) for code in target.codes}
        weights = _population_weights(target, probabilities, self.arm_codes, data.strata)
        mixture = (
            {code: probabilities[:, i] for i, code in enumerate(self.arm_codes)}
            if target.reads_mechanism
            else None
        )
        value = target.truth(means, weights, mixture)
        return LawTruth(value=float(value), variance=0.0, points=data.n, log_scale=log_scale)

    def _streamed_truth(
        self,
        estimand: str,
        target: Any,
        log_scale: bool,
        variance_target: float | None,
        max_points: int,
        max_seconds: float,
        seed: int,
    ) -> LawTruth:
        data = self.result.data
        rng = np.random.default_rng(np.random.SeedSequence([seed, 7130]))
        chunk = TRUTH_CHUNK * data.n
        started = time.monotonic()
        total: np.ndarray | None = None
        outer: np.ndarray | None = None
        points = 0
        chunks = 0
        phi = _phi(target, log_scale)
        while True:
            rows, covariates = self._points(rng, chunk)
            probabilities = self.probabilities(covariates, rows)
            population = replace(data.subset(rows), covariates=covariates).with_treatment(
                self._treatment(rng, probabilities)
            )
            local = self.target(estimand, population) if _per_row(target) else target
            u = _contributions(local, self, covariates, probabilities, population.strata)
            total = u.sum(axis=0) if total is None else total + u.sum(axis=0)
            outer = u.T @ u if outer is None else outer + u.T @ u
            points += chunk
            chunks += 1
            theta = total / points
            covariance = outer / points - np.outer(theta, theta)
            gradient = _gradient(phi, theta)
            variance = float(gradient @ covariance @ gradient) / points
            done = variance <= variance_target if variance_target is not None else chunks >= 10
            ceiling = points + chunk > max_points or time.monotonic() - started > max_seconds
            if done or ceiling:
                value = phi(theta)
                return LawTruth(
                    value=float(math.exp(value) if log_scale else value),
                    variance=max(variance, 0.0),
                    points=points,
                    log_scale=log_scale,
                    ceiling=bool(ceiling and not done),
                )


class _DataView:
    """``result`` with its ``data`` replaced, for the target builders on a population."""

    def __init__(self, result: Any, data: Any) -> None:
        self._result = result
        self.data = data

    def __getattr__(self, name: str) -> Any:
        return getattr(self._result, name)


def _per_row(target: Any) -> bool:
    """Whether the target holds arrays evaluated on rows, which a population rebuilds."""
    laws = (target.value_law, target.reference_law)
    return target.kind == "msm" or any(
        law is not None and (law.values is not None or law.transition is not None) for law in laws
    )


def _row_arrays(target: Any) -> list[np.ndarray]:
    """The target's arrays with one entry per row, in a fixed order."""
    arrays: list[Any] = []
    for law in (target.value_law, target.reference_law):
        if law is not None:
            arrays.extend([law.values, law.transition])
    if target.kind == "msm" and target.projection is not None:
        arrays.extend([target.projection.design, target.projection.weights])
    return [np.asarray(item, dtype=float) for item in arrays if item is not None]


def row_order_refusal(result: Any, estimand: str) -> CapabilityError | None:
    """The refusal of a target whose per-row arrays do not follow the rows they are built on.

    Every draw refits the target on new rows, and a streamed truth rebuilds it on new points.
    A target built as a function of the covariate frame moves with its rows; one that closes
    over arrays of the fit's own rows keeps them in place, so a refit's target would be a
    different estimand from the truth's. Building the target on the fitted rows in reverse
    order tells the two apart. No generator is fitted.

    Parameters
    ----------
    result : TMLEResult
        The fit.
    estimand : str
        The alias.

    Returns
    -------
    CapabilityError or None
        The error, or ``None`` when the target follows its rows.
    """
    from .refute import _validate_generated_eligibility

    target = _validate_generated_eligibility(result, estimand, None, "learned_plasmode")
    if not _per_row(target):
        return None
    data = result.data
    order = np.arange(data.n)[::-1]
    try:
        moved: list[np.ndarray] | None = _row_arrays(
            _validate_generated_eligibility(
                _DataView(result, data.subset(order)), estimand, None, "learned_plasmode"
            )
        )
    except Exception as error:  # a target that cannot be built on other rows
        moved = None
        reason = f"{type(error).__name__}: {error}"
    else:
        reason = "its per-row values stay in place when the rows are reordered"
    original = _row_arrays(target)
    if (
        moved is not None
        and len(moved) == len(original)
        and all(
            a.shape == b[order].shape and np.allclose(a, b[order], rtol=1e-9, atol=1e-12)
            for a, b in zip(moved, original, strict=True)
        )
    ):
        return None
    return CapabilityError(
        f"the learned law cannot value or refit {estimand!r} on drawn rows ({reason}). A "
        "target defined row by row on the fitted data, such as an intervention that closes "
        "over the fit's own arrays, would be a different estimand on every draw",
        reason=RefusalReason.INVALID_DECLARATION,
        alternative="Write the intervention as a function of the covariate frame.",
    )


def _population_weights(
    target: Any, probabilities: np.ndarray, codes: tuple[float, ...], strata: Any
) -> np.ndarray:
    code = target.population_code()
    weights = (
        np.ones(probabilities.shape[0])
        if code is None
        else np.asarray(probabilities[:, codes.index(code)], dtype=float)
    )
    if target.stratum is not None:
        weights = np.where(np.asarray(strata) == target.stratum, weights, 0.0)
    return weights


def _contributions(
    target: Any,
    law: FrozenLearnedLaw,
    covariates: np.ndarray,
    probabilities: np.ndarray,
    strata: Any,
) -> np.ndarray:
    """``(m, d)`` per-point contributions whose means ``theta`` give the truth ``phi(theta)``."""
    codes = law.arm_codes
    means = {code: law.conditional_mean(code, covariates) for code in target.codes}
    weights = _population_weights(target, probabilities, codes, strata)
    mixture = {code: probabilities[:, i] for i, code in enumerate(codes)}
    if target.intervention:
        value = target._under(target.value_law, means, mixture)
        if target.kind == "intervention":
            return np.column_stack([weights * value, weights])
        reference = target._under(target.reference_law, means, mixture)
        return np.column_stack([weights * value, weights * reference, weights])
    if target.kind == "msm":
        projection = target.projection
        phi = np.asarray(projection.design, dtype=float)
        h = np.asarray(projection.weights, dtype=float) * weights[:, None]
        table = np.column_stack([means[code] for code in target.arms])
        gram = np.einsum("ik,ikp,ikq->ipq", h, phi, phi).reshape(phi.shape[0], -1)
        moment = np.einsum("ik,ikp,ik->ip", h, phi, table)
        return np.column_stack([gram, moment])
    if target.natural:
        observed = target._natural(means, mixture)
        if target.kind == "natural":
            return np.column_stack([weights * observed, weights])
        return np.column_stack([weights * observed, weights * means[target.value_code], weights])
    value = means[target.value_code]
    if target.reference_code is None:
        return np.column_stack([weights * value, weights])
    return np.column_stack([weights * value, weights * means[target.reference_code], weights])


def _phi(target: Any, log_scale: bool) -> Callable[[np.ndarray], float]:
    """The truth as a function of the contribution means, on the reading scale."""
    kind = target.kind
    if kind == "msm":
        term = target.projection.term
        p = target.projection.design.shape[2]

        def msm(theta: np.ndarray) -> float:
            gram = theta[: p * p].reshape(p, p)
            return float(np.linalg.solve(gram, theta[p * p :])[term])

        return msm
    if target.intervention:
        if kind == "intervention":
            return lambda t: float(t[0] / t[1])
        return lambda t: float((t[0] - t[1]) / t[2])
    if target.natural:
        if kind == "natural":
            return lambda t: float(t[0] / t[1])
        if kind == "par":
            return lambda t: float((t[0] - t[1]) / t[2])
        return lambda t: float((t[0] - t[1]) / t[0])
    if target.reference_code is None:
        return lambda t: float(t[0] / t[1])
    if kind == "difference":
        return lambda t: float((t[0] - t[1]) / t[2])
    if kind == "rr":
        return lambda t: float(math.log(t[0] / t[1]))

    def odds(t: np.ndarray) -> float:
        value, reference = t[0] / t[2], t[1] / t[2]
        return float(math.log((value / (1.0 - value)) / (reference / (1.0 - reference))))

    return odds


def _gradient(phi: Callable[[np.ndarray], float], theta: np.ndarray) -> np.ndarray:
    gradient = np.zeros_like(theta)
    for j in range(theta.size):
        step = 1e-6 * max(1.0, abs(float(theta[j])))
        up, down = theta.copy(), theta.copy()
        up[j] += step
        down[j] -= step
        gradient[j] = (phi(up) - phi(down)) / (2.0 * step)
    return gradient


def _out_of_fold_residuals(
    learner: Any, x: np.ndarray, y: np.ndarray, task: str, rng: np.random.Generator
) -> np.ndarray:
    """``y - m^{(-k)}(x)`` from a 5-fold cross-fit of ``learner``."""
    folds = min(5, max(2, y.size // 2))
    assignment = rng.permutation(np.arange(y.size) % folds)
    residuals = np.empty(y.size, dtype=float)
    for fold in range(folds):
        held = assignment == fold
        model = _fit_learner(learner, x[~held], y[~held], task)
        residuals[held] = y[held] - _predict(model, x[held], task)
    return residuals


def _two_sample(
    on: str,
    generator: str,
    real: np.ndarray,
    generated: np.ndarray,
    sources: np.ndarray,
    seed: int,
    classifier: Any = None,
) -> RealismTest:
    """One classifier two-sample test on the design of Lopez-Paz and Oquab (2017, sec. 3).

    The split is by source row: real row ``i`` and every generated row drawn from row ``i``
    fall on the same side, and each side is trimmed at random to equal class counts, so the
    binomial null of one half holds on the test side. ``classifier`` replaces the gradient
    boosting classifier, for a test of the split design.
    """
    from sklearn.base import clone
    from sklearn.ensemble import HistGradientBoostingClassifier

    rng = np.random.default_rng(seed)
    n = real.shape[0]
    train_rows = np.zeros(n, dtype=bool)
    train_rows[rng.permutation(n)[: n // 2]] = True

    def side(train: bool) -> tuple[np.ndarray, np.ndarray]:
        left = real[train_rows == train]
        right = generated[train_rows[np.asarray(sources)] == train]
        size = min(left.shape[0], right.shape[0])
        left = left[rng.permutation(left.shape[0])[:size]]
        right = right[rng.permutation(right.shape[0])[:size]]
        return np.vstack([left, right]), np.concatenate([np.ones(size), np.zeros(size)])

    train_x, train_y = side(True)
    test_x, test_y = side(False)
    model = (
        HistGradientBoostingClassifier(random_state=seed % (2**32 - 1))
        if classifier is None
        else clone(classifier)
    ).fit(train_x, train_y)
    accuracy = float(np.mean(model.predict(test_x) == test_y))
    n_test = int(test_y.size)
    correct = round(accuracy * n_test)
    p_value = float(binom.sf(correct - 1, n_test, 0.5))
    return RealismTest(
        on=on, generator=generator, accuracy=accuracy, p_value=p_value, n_test=n_test
    )


def _same_learner_notes(result: Any, generator: Generator, binary: bool) -> list[str]:
    from ..learners._training_share import unwrap_share

    estimator = result.estimator
    notes: list[str] = []
    pairs = (
        ("outcome", generator.outcome_learner(binary), getattr(estimator, "outcome_learner", None)),
        ("treatment", generator.treatment_learner(), getattr(estimator, "treatment_learner", None)),
    )
    tasks = {"outcome": "classification" if binary else "regression", "treatment": "classification"}
    for role, mine, theirs in pairs:
        if callable(mine) and not hasattr(mine, "fit"):
            continue
        if theirs is None:
            # The analysis ran the default library: compare its members.
            from ..learners.library import default_library

            candidates = [entry for _, entry in default_library(tasks[role])]  # type: ignore[arg-type]
        else:
            candidates = [unwrap_share(theirs)]
        library = getattr(candidates[0], "library", None)
        if isinstance(library, Mapping):
            candidates.extend(library.values())
        elif isinstance(library, Sequence) and not isinstance(library, str):
            candidates.extend(item[1] if isinstance(item, tuple) else item for item in library)
        for candidate in candidates:
            if type(candidate) is type(mine) and _params(candidate) == _params(mine):
                notes.append(
                    f"The {generator.name} generator's {role} learner is the analysis's own "
                    f"({type(mine).__name__}), so the analysis is correctly specified on this "
                    "law and its reading flatters the pipeline."
                )
                break
    return notes


#: Parameters that change the draw of a learner but not the function class it fits.
_SEED_PARAMS: Final[frozenset[str]] = frozenset({"random_state", "n_jobs", "verbose"})


def _params(learner: Any) -> Any:
    try:
        items = learner.get_params(deep=False).items()
        return repr(sorted((key, value) for key, value in items if key not in _SEED_PARAMS))
    except Exception:  # pragma: no cover - a learner without parameters
        return None


#: The draws per generator the ideal pass rates were computed at.
IDEAL_RATE_DRAWS: Final = 400


def ideal_pass_rate(readings: Sequence[set[str]], stopped: Sequence[bool]) -> float:
    """The probability that an ideal pipeline passes every remaining reading of every generator.

    Computed with :func:`~cleverly.validation._readings.band_readings` on an ideal pipeline at
    ``R = 400`` (X130 plan 2.1, "Pass probability"; 8000 replications).

    Parameters
    ----------
    readings : sequence of set of str
        The readings each generator keeps.
    stopped : sequence of bool
        Whether each generator's truth reached its stopping ``V_T`` (rather than ``V_T = 0``).

    Returns
    -------
    float
        The product of the per-generator rates.
    """
    rate = 1.0
    for kept, at_stop in zip(readings, stopped, strict=True):
        if not kept:
            # A generator with no verdict reading cannot fail.
            continue
        if kept == {"bias", "se_ratio", "coverage"}:
            rate *= 0.904 if at_stop else 0.927
        elif kept == {"se_ratio", "coverage"}:
            rate *= 0.967
        elif kept == {"se_ratio"}:
            rate *= 0.968
        elif kept == {"bias"}:
            # A fit that reports no interval keeps the bias reading alone.
            rate *= 0.934 if at_stop else 0.956
        else:
            raise ValueError(f"no ideal pass rate is computed for the readings {sorted(kept)}")
    return rate
