"""Decision primitives shared by every method-evidence study.

Every function here answers a question of the form "is this quantity inside a margin I
declared before I looked", never "is this quantity exactly zero".  The distinction is the
governing rule of the evidence studies: a Monte Carlo study accumulates evidence by adding
replications, so an accept-decision has to become *easier* as replications grow.  A
significance test does the opposite -- it converges on rejecting any estimator whose
finite-sample remainder is not identically zero, which is every estimator -- and would turn
the study red for the one reason that is not a defect.

:func:`gate_is_margin_bounded` in the framework tests exercises that property directly.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.stats import norm, t

from cleverly.utils.quantiles import beta_quantile


@dataclass(frozen=True)
class Interval:
    """A confidence interval, with the containment questions asked of it."""

    low: float
    high: float

    @property
    def width(self) -> float:
        return self.high - self.low

    def contains(self, value: float) -> bool:
        return self.low <= value <= self.high

    def within(self, low: float, high: float) -> bool:
        """The interval lies inside ``[low, high]`` -- the equivalence verdict."""
        return self.low >= low and self.high <= high

    def outside(self, low: float, high: float) -> bool:
        """The interval lies entirely outside ``[low, high]`` -- the discrimination verdict."""
        return self.low > high or self.high < low

    def resolution(self, reference: float) -> float:
        """How far from ``reference`` this interval still reaches.

        The smallest equivalence margin the data could have supported: quoting it is what
        keeps a wide margin from reading as a tight calibration proof.
        """
        return max(abs(self.low - reference), abs(self.high - reference))


#: The quantiles of each ``(level, degrees-of-freedom array)`` already evaluated, oldest first.
#: A cell's degrees of freedom are the same in every perturbation that leaves them alone, and
#: the property differential summarizes each cell once per perturbation, so the same arrays
#: recur thousands of times, and one ``t.ppf`` call costs far more than the arithmetic it feeds.
_WALD_QUANTILES: dict[tuple[float, tuple[int, ...], bytes], np.ndarray] = {}

#: The bytes of keys and quantiles :data:`_WALD_QUANTILES` holds before it drops the oldest. A
#: cell of 4,000 rows costs about 64 KB, and the cache lives as long as the worker.
_WALD_QUANTILES_BYTES = 64 * 2**20

#: The bytes :data:`_WALD_QUANTILES` holds now.
_wald_quantiles_held = 0


def wald_quantiles(df: np.ndarray, *, alpha: float) -> np.ndarray:
    """The two-sided ``alpha`` quantile at each degrees of freedom, the normal's at ``inf``.

    An array met before gets a copy of the quantiles that the same call computed then on an
    equal array, so the result is the direct computation's, bit for bit
    (``tests/unit/test_evidence_property_helpers.py``).

    Parameters
    ----------
    df : array_like
        Degrees of freedom; ``inf`` reads as the normal reference.
    alpha : float
        The two-sided level.

    Returns
    -------
    ndarray
        ``t.ppf(1 - alpha / 2, df)``, or ``norm.ppf(1 - alpha / 2)`` where ``df`` is infinite,
        of the shape of ``df``.
    """
    level = 1.0 - alpha / 2.0
    values = np.asarray(df, dtype=float)
    key = (level, values.shape, values.tobytes())
    found = _WALD_QUANTILES.get(key)
    if found is None:
        with np.errstate(invalid="ignore"):
            found = np.where(
                np.isinf(values),
                norm.ppf(level),
                t.ppf(level, np.where(np.isinf(values), 1.0, values)),
            )
        global _wald_quantiles_held
        _WALD_QUANTILES[key] = found
        _wald_quantiles_held += len(key[2]) + found.nbytes
        while _wald_quantiles_held > _WALD_QUANTILES_BYTES and len(_WALD_QUANTILES) > 1:
            (_, _, dropped), quantiles = next(iter(_WALD_QUANTILES.items()))
            del _WALD_QUANTILES[next(iter(_WALD_QUANTILES))]
            _wald_quantiles_held -= len(dropped) + quantiles.nbytes
    return found.copy()


def student_interval(values: np.ndarray, *, confidence_level: float) -> Interval:
    """Two-sided Student interval for the mean of ``values``."""
    count = len(values)
    if count < 2:
        raise ValueError(f"a Student interval needs at least two values; got {count}")
    centre = float(np.mean(values))
    half_width = float(
        t.ppf(0.5 + confidence_level / 2.0, count - 1) * np.std(values, ddof=1) / math.sqrt(count)
    )
    return Interval(centre - half_width, centre + half_width)


def clopper_pearson(successes: int, trials: int, *, confidence_level: float) -> Interval:
    """The exact two-sided binomial interval, used for coverage.

    Exact rather than Wald because coverage sits near one, where the normal approximation
    is worst and where the whole question is whether the shortfall is real.
    """
    tail = (1.0 - confidence_level) / 2.0
    low = float(beta_quantile(tail, successes, trials - successes + 1)) if successes else 0.0
    high = (
        float(beta_quantile(1.0 - tail, successes + 1, trials - successes))
        if successes < trials
        else 1.0
    )
    return Interval(low, high)


def coverage_for_se_ratio(ratio: float, *, alpha: float) -> float:
    r"""Actual coverage of a Wald interval whose reported SE is ``ratio`` times the truth.

    :math:`2\Phi(z_{\alpha/2} r) - 1`.  This is what ties the SE-calibration band to the
    coverage floor: the two margins are one statement about interval validity written on two
    scales, and declaring them independently invites a pair that cannot both bind.
    """
    return float(2.0 * norm.cdf(norm.ppf(1.0 - alpha / 2.0) * ratio) - 1.0)


def se_ratio_for_coverage(coverage: float, *, alpha: float) -> float:
    """The inverse of :func:`coverage_for_se_ratio`."""
    return float(norm.ppf(0.5 + coverage / 2.0) / norm.ppf(1.0 - alpha / 2.0))


#: Elements one bootstrap block gathers at once, about 1 MB of floats: over every column in
#: ``bootstrap_draw_blocks``, and in each column in :func:`bootstrap`. A block
#: that stays in a core's own cache is drawn 1.5 to 2 times faster than one of 32 MB, and it does not
#: compete for memory bandwidth with the other workers of a CI runner. The block size moves no
#: number: ``rng.integers`` fills its output in C order, so blocks of any size read one stream.
BOOTSTRAP_BLOCK_ELEMENTS = 1 << 17

#: The results of :func:`once_per_input`, by the function, its settings and its input bytes.
_REMEMBERED: dict[tuple[Any, ...], Any] = {}


def once_per_input(
    name: str,
    arrays: Sequence[np.ndarray],
    settings: tuple[Hashable, ...],
    compute: Callable[[], Any],
) -> Any:
    """A seeded bootstrap result, computed once per process for the same input bytes.

    The verdict checks summarize one study several times: as committed, with one family's
    standard errors corrupted, and with a recomputed ``covered`` column. Most cells reach the
    bootstrap with the same values and the same seed each time, and the result is a function of
    those alone. A changed value, seed or setting changes the key, so a corrupted cell is
    always drawn again.

    Parameters
    ----------
    name : str
        The statistic.
    arrays : sequence of numpy.ndarray
        Every array the result reads.
    settings : tuple
        Every other input: the seed, the replicate count, the level.
    compute : Callable
        Computes the result, which must be immutable and small, since it is kept.

    Returns
    -------
    Any
        What ``compute()`` returns.

    Raises
    ------
    TypeError
        When an array holds Python objects, whose bytes are pointers and not values.
    """
    if any(array.dtype.hasobject for array in arrays):
        raise TypeError(f"{name}: an object array has no bytes to key a result by")
    read = tuple(
        (array.dtype.str, array.shape, hashlib.sha256(np.ascontiguousarray(array).data).digest())
        for array in arrays
    )
    key = (name, settings, read)
    if key not in _REMEMBERED:
        _REMEMBERED[key] = compute()
    return _REMEMBERED[key]


def bootstrap(
    arrays: Mapping[str, np.ndarray],
    statistics: Mapping[str, Callable[[dict[str, np.ndarray]], np.ndarray]],
    *,
    replicates: int,
    seed: int,
    batch_size: int | None = None,
) -> dict[str, np.ndarray]:
    """Deterministic paired percentile bootstrap over jointly resampled columns.

    One index draw per batch feeds every array, so statistics computed here compare the same
    replications -- the pairing that makes a cross-implementation comparison a comparison
    rather than two independent studies.  Deterministic given ``seed`` because the published
    artefacts have to be recomputable from the committed rows.  ``batch_size`` moves no
    number; the default keeps a batch within :data:`BOOTSTRAP_BLOCK_ELEMENTS`.
    """
    lengths = {len(array) for array in arrays.values()}
    if len(lengths) != 1:
        raise ValueError(f"bootstrap columns have different lengths: {sorted(lengths)}")
    count = lengths.pop()
    batch_size = batch_size or max(1, BOOTSTRAP_BLOCK_ELEMENTS // max(1, count))
    rng = np.random.default_rng(seed)
    out = {name: np.empty(replicates, dtype=float) for name in statistics}
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        indices = rng.integers(0, count, size=(stop - start, count))
        sampled = {name: array[indices] for name, array in arrays.items()}
        for name, statistic in statistics.items():
            out[name][start:stop] = statistic(sampled)
    return out


def bootstrap_each(
    candidates: Sequence[Mapping[str, np.ndarray]],
    statistic: Callable[[dict[str, np.ndarray]], np.ndarray],
    *,
    replicates: int,
    seed: int,
    batch_size: int | None = None,
) -> list[np.ndarray]:
    """:func:`bootstrap` of one statistic over several candidate columns of one length and seed.

    Each candidate's samples are those ``bootstrap(candidate, {name: statistic}, ...)`` returns:
    the index draws depend only on the seed and the length, so the candidates share them, and
    each batch's draw is made once rather than once a candidate.  A candidate's columns are
    resampled in turn, so the memory held is one batch of indices and one candidate's draw.  An
    array that several candidates pass as the same object is resampled once a batch.
    """
    lengths = {len(array) for candidate in candidates for array in candidate.values()}
    if len(lengths) > 1:
        raise ValueError(f"bootstrap columns have different lengths: {sorted(lengths)}")
    if not lengths:
        return []
    count = lengths.pop()
    batch_size = batch_size or max(1, BOOTSTRAP_BLOCK_ELEMENTS // max(1, count))
    rng = np.random.default_rng(seed)
    out = [np.empty(replicates, dtype=float) for _ in candidates]
    seen: set[int] = set()
    repeated: set[int] = set()
    for candidate in candidates:
        for array in candidate.values():
            (repeated if id(array) in seen else seen).add(id(array))
    for start in range(0, replicates, batch_size):
        stop = min(start + batch_size, replicates)
        indices = rng.integers(0, count, size=(stop - start, count))
        shared: dict[int, np.ndarray] = {}
        for samples, candidate in zip(out, candidates, strict=True):
            sampled = {}
            for name, array in candidate.items():
                if id(array) in repeated:
                    if id(array) not in shared:
                        shared[id(array)] = array[indices]
                    sampled[name] = shared[id(array)]
                else:
                    sampled[name] = array[indices]
            samples[start:stop] = statistic(sampled)
            del sampled
    return out


def percentile_interval(samples: np.ndarray, *, confidence_level: float) -> Interval:
    tail = (1.0 - confidence_level) / 2.0
    low, high = np.quantile(samples, [tail, 1.0 - tail])
    return Interval(float(low), float(high))


def upper_bound(samples: np.ndarray, *, confidence_level: float) -> float:
    """One-sided upper confidence bound -- the non-inferiority direction for a loss."""
    return float(np.quantile(samples, confidence_level))


def lower_bound(samples: np.ndarray, *, confidence_level: float) -> float:
    """One-sided lower confidence bound -- the non-inferiority direction for a benefit."""
    return float(np.quantile(samples, 1.0 - confidence_level))


@dataclass(frozen=True)
class BiasVerdict:
    """Standardized-bias equivalence, in the two-one-sided-tests sense."""

    bias: float
    interval: Interval
    margin: float
    scale: float

    @property
    def equivalent(self) -> bool:
        """The bias is negligible relative to the spread, within the declared margin."""
        return self.interval.within(-self.margin, self.margin)

    @property
    def discriminated(self) -> bool:
        """The bias is *established* to exceed the margin -- the negative-control verdict."""
        return self.interval.outside(-self.margin, self.margin)

    @property
    def standardized(self) -> float:
        return self.bias / self.scale if self.scale > 0.0 else math.nan


def standardized_bias_verdict(
    errors: np.ndarray,
    *,
    margin: float,
    confidence_level: float,
    scale: float | None = None,
) -> BiasVerdict:
    """Is the mean error inside ``margin`` standard deviations of zero?

    Standardizing by the sampling spread rather than by the Monte Carlo standard error is
    the whole point.  ``margin * empirical_sd`` is a property of the estimator at this
    sample size and does not move when replications are added, so more replications shrink
    the interval inside a fixed target.  ``|bias| <= k * bias_se`` shrinks the *target*
    instead, and fails once the Monte Carlo error drops below the estimator's real
    second-order remainder.
    """
    # A cell whose errors are all equal has no spread.  np.std of a constant array can return
    # a last-bit residue instead of zero, and the residue differs between an in-memory array and
    # its CSV round trip, so the standardized bias of such a cell is NaN by definition here.
    constant = scale is None and np.ptp(np.asarray(errors, dtype=float)) == 0.0
    spread = 0.0 if constant else (float(np.std(errors, ddof=1)) if scale is None else scale)
    return BiasVerdict(
        bias=float(np.mean(errors)),
        interval=student_interval(errors, confidence_level=confidence_level),
        margin=margin * spread,
        scale=spread,
    )


def binary_pairs(
    N: int, W: int, H: int, k: int, j: int, v: int
) -> dict[str, tuple[int, int] | None]:
    """Integer inputs to each marginal test for one feasible completion."""
    if any(type(x) is not int for x in (N, W, H, k, j, v)) or not (
        0 <= H <= N - W <= N and min(j, v) >= 0 and j + v <= k
    ):
        raise ValueError("Invalid binary counts")
    total, held, hits = N + k, W + v, H + j
    shown = total - held
    conditional = (hits, shown) if shown else None
    return {
        "delivered_floor": (hits, total),
        "shown_floor": conditional,
        "shown_upper": conditional,
        "worst_upper": (hits + held, total),
        "maximum_withheld": (held, total),
        "minimum_shown": (shown, total),
        "minimum_withheld": (held, total),
    }
