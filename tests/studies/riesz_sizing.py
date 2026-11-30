r"""The pilot readings and pass probabilities of the freeze-1 Riesz studies (R1 plan 5.1-5.5).

Every function reads committed pilot draws; none fits anything. The design tests call them.

**Calibration sizing** (plan 5.1). Per calibration row the pilot gives the SE ratio (mean
reported SE over the SD of the estimate), its bootstrap SD over :data:`BOOTSTRAP` resamples of
the pilot draws, and the coverage. The row's pass probability at ``R`` is predictive: the true
ratio is read as normal about the pilot ratio with the bootstrap SD, the ratio at ``R`` adds the
sampling SD ``c / sqrt(2 R)`` with the pilot's own spread constant ``c = SD sqrt(2 P)``, and
the SE-ratio leg passes when its 99% interval lies inside ``[0.93, 1.07]``
(:func:`tests.studies.mtp_study_tools.cell_pass`). The coverage leg passes when the exact 99%
interval of the coverage at ``R`` lies inside ``[0.92, 0.98]``, predictive over the pilot
coverage's Jeffreys posterior. The row's probability is the product of the two legs.

- When every row's bootstrap SD is at most :data:`POOLED_SD` (0.023), ``R`` is the smallest
  multiple of 400 whose family-wise product reaches 0.95. The rows are distinct estimators or
  estimands, not exchangeable arms, so each row is predicted from its own pilot rather than
  from a pooled mean with a between-arm spread (the plan's "arm-pooled predictive rule" reads
  the family product of these per-row predictions).
- Otherwise every row is sized at target (SE ratio 1, coverage 0.95, the family product at
  least 0.95), and a row whose plug-in pass probability (at its pilot ratio and coverage, no
  pilot uncertainty) is below 0.90 at that ``R`` is flagged for a pilot extension of 1,200
  draws.

**Raw-bias bounds.** The 99% interval of a raw bias at ``R`` draws is
``mean +- z sd / sqrt(R)``; the upper bound of ``|bias|`` is its larger absolute endpoint and
the lower bound is 0 when the interval holds 0, else its smaller absolute endpoint.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final

import numpy as np
from scipy.stats import beta, binom, norm

from tests.studies import mtp_study_tools as shared

#: Bootstrap resamples of a pilot SE ratio (plan 5.1).
BOOTSTRAP: Final = 1_000
#: The largest predictive SD at the pilot size at which the pooled rule sizes the family.
POOLED_SD: Final = 0.023
#: The step and ceiling of ``R``.
R_STEP: Final = 400
R_MAX: Final = 40_000
FAMILY_TARGET: Final = 0.95
EXTENSION_TARGET: Final = 0.90
#: The two-sided 99% normal critical value.
Z99: Final = float(norm.ppf(0.995))
COVERAGE_BAND: Final = (0.92, 0.98)
SE_BAND: Final = (0.93, 1.07)
NOMINAL: Final = 0.95
#: Predictive simulations of a paired gate.
SIMULATIONS: Final = 20_000


def se_ratio_bootstrap(
    estimates: np.ndarray, errors: np.ndarray, *, seed: int, truth: float | None = None
) -> tuple[float, float]:
    """The pilot SE ratio and its bootstrap SD over :data:`BOOTSTRAP` resamples of draws."""
    estimates = np.asarray(estimates, dtype=float)
    errors = np.asarray(errors, dtype=float)
    del truth
    ratio = float(np.mean(errors) / np.std(estimates, ddof=1))
    rng = np.random.default_rng(seed)
    draws = len(estimates)
    boot = np.empty(BOOTSTRAP)
    for b in range(BOOTSTRAP):
        pick = rng.integers(0, draws, size=draws)
        boot[b] = np.mean(errors[pick]) / np.std(estimates[pick], ddof=1)
    return ratio, float(np.std(boot, ddof=1))


@cache
def _coverage_pass_set(replicates: int) -> np.ndarray:
    """The success counts whose exact 99% interval lies inside :data:`COVERAGE_BAND`."""
    x = np.arange(replicates + 1)
    with np.errstate(all="ignore"):
        low = np.where(x > 0, beta.ppf(0.005, x, replicates - x + 1), 0.0)
        high = np.where(x < replicates, beta.ppf(0.995, x + 1, replicates - x), 1.0)
    return np.asarray((low >= COVERAGE_BAND[0]) & (high <= COVERAGE_BAND[1]))


def coverage_pass(p: float | np.ndarray, replicates: int) -> np.ndarray:
    """The probability that the coverage leg passes at ``R`` when the true coverage is ``p``."""
    inside = _coverage_pass_set(replicates)
    x = np.arange(replicates + 1)[inside]
    p = np.atleast_1d(np.asarray(p, dtype=float))
    return np.asarray([float(binom.pmf(x, replicates, q).sum()) for q in p])


def _posterior_nodes(covered: int, pilot: int, points: int = 40) -> np.ndarray:
    """Equal-mass nodes of the Jeffreys posterior of a coverage."""
    levels = (np.arange(points) + 0.5) / points
    return np.asarray(beta.ppf(levels, covered + 0.5, pilot - covered + 0.5))


@dataclass(frozen=True)
class CalibrationRow:
    """One calibration row of a pilot.

    Parameters
    ----------
    name : str
        The row's cell.
    pilot : int
        The pilot draws.
    ratio : float
        The pilot SE ratio.
    ratio_sd : float
        Its bootstrap SD.
    covered : int
        The pilot draws whose interval held the truth.
    """

    name: str
    pilot: int
    ratio: float
    ratio_sd: float
    covered: int

    @property
    def spread(self) -> float:
        """``c``: the pilot's spread constant of the SE-ratio estimate."""
        return float(self.ratio_sd * np.sqrt(2.0 * self.pilot))

    def predictive(self, replicates: int) -> float:
        """The row's predictive pass probability at ``R``."""
        se = float(
            np.sum(
                shared._GH_W
                * shared.cell_pass(
                    self.ratio + self.ratio_sd * shared._GH_X, replicates, self.spread
                )
            )
        )
        coverage = float(
            np.mean(coverage_pass(_posterior_nodes(self.covered, self.pilot), replicates))
        )
        return se * coverage

    def plug_in(self, replicates: int) -> float:
        """The row's pass probability at its pilot ratio and coverage, without pilot error."""
        se = float(shared.cell_pass(np.array([self.ratio]), replicates, self.spread)[0])
        return se * float(coverage_pass(self.covered / self.pilot, replicates)[0])

    def at_target(self, replicates: int) -> float:
        """The row's pass probability at SE ratio 1 and nominal coverage."""
        se = float(shared.cell_pass(np.array([1.0]), replicates, self.spread)[0])
        return se * float(coverage_pass(NOMINAL, replicates)[0])


def size_calibration(rows: Sequence[CalibrationRow]) -> dict[str, Any]:
    """The plan 5.1 rule: ``R``, the rule used, each row's probability and the extensions."""
    pooled = all(row.ratio_sd <= POOLED_SD for row in rows)
    chosen: int | None = None
    for replicates in range(R_STEP, R_MAX + 1, R_STEP):
        values = [
            row.predictive(replicates) if pooled else row.at_target(replicates) for row in rows
        ]
        if float(np.prod(values)) >= FAMILY_TARGET:
            chosen = replicates
            break
    at = R_MAX if chosen is None else chosen
    per_row = {row.name: (row.predictive(at) if pooled else row.at_target(at)) for row in rows}
    extend = [] if pooled else [row.name for row in rows if row.plug_in(at) < EXTENSION_TARGET]
    return {
        "rule": "pooled" if pooled else "at_target",
        "R": chosen,
        "per_row": per_row,
        "family": float(np.prod(list(per_row.values()))),
        "extend": extend,
    }


def raw_bias_bounds(
    mean: np.ndarray, sd: np.ndarray, replicates: int
) -> tuple[np.ndarray, np.ndarray]:
    """``(lower, upper)`` 99% bounds of ``|raw bias|`` at ``R`` draws."""
    half = Z99 * np.asarray(sd, dtype=float) / np.sqrt(replicates)
    low, high = np.asarray(mean) - half, np.asarray(mean) + half
    upper = np.maximum(np.abs(low), np.abs(high))
    lower = np.where((low <= 0.0) & (high >= 0.0), 0.0, np.minimum(np.abs(low), np.abs(high)))
    return lower, upper


def paired_separation(
    positive: Mapping[Any, np.ndarray],
    control: Mapping[Any, np.ndarray],
    limits: Mapping[Any, float],
    replicates: int,
    *,
    seed: int,
) -> dict[str, float]:
    """The predictive probabilities that the paired gate and the detection check pass at ``R``.

    ``positive`` and ``control`` map a cell key (estimand, n) to the per-draw raw errors of
    D-Qwrong and C-additive on the same pilot draws; ``limits`` maps it to ``|L_e|``. The
    simulation draws each pair of realized means at ``R`` from the pilot's joint mean and
    covariance, with the pilot's own uncertainty added, and reads every cell jointly.
    """
    keys = list(positive)
    rng = np.random.default_rng(seed)
    gate = np.ones(SIMULATIONS, dtype=bool)
    detect = np.ones(SIMULATIONS, dtype=bool)
    for key in keys:
        d, c = np.asarray(positive[key], float), np.asarray(control[key], float)
        pilot = len(d)
        stacked = np.vstack([d, c])
        mean = stacked.mean(axis=1)
        cov = np.cov(stacked)
        sims = rng.multivariate_normal(mean, cov * (1.0 / pilot + 1.0 / replicates), SIMULATIONS)
        sd = np.sqrt(np.diag(cov))
        _, upper_d = raw_bias_bounds(sims[:, 0], np.full(SIMULATIONS, sd[0]), replicates)
        lower_c, _ = raw_bias_bounds(sims[:, 1], np.full(SIMULATIONS, sd[1]), replicates)
        tau = 0.5 * np.minimum(lower_c, limits[key])
        gate &= upper_d < tau
        detect &= lower_c > 0.5 * limits[key]
    return {"gate": float(gate.mean()), "detection": float(detect.mean())}


def level_gate(errors: np.ndarray, replicates: int, threshold: float) -> float:
    """The predictive probability that ``mean + 2.576 sd / sqrt(R)`` falls below ``threshold``."""
    errors = np.asarray(errors, dtype=float)
    mean, sd, pilot = float(errors.mean()), float(errors.std(ddof=1)), len(errors)
    spread = sd * np.sqrt(1.0 / pilot + 1.0 / replicates)
    return float(norm.cdf((threshold - Z99 * sd / np.sqrt(replicates) - mean) / spread))


def clopper_pearson(successes: int, trials: int, level: float = 0.99) -> tuple[float, float]:
    """The exact two-sided interval of a proportion."""
    tail = (1.0 - level) / 2.0
    low = 0.0 if successes == 0 else float(beta.ppf(tail, successes, trials - successes + 1))
    high = (
        1.0
        if successes == trials
        else float(beta.ppf(1.0 - tail, successes + 1, trials - successes))
    )
    return low, high


def proportion_gate(
    successes: int,
    pilot: int,
    replicates: int,
    *,
    lower: float | None = None,
    upper: float | None = None,
) -> float:
    """The predictive probability that the exact 99% interval at ``R`` clears a bound.

    ``lower`` asks the interval's lower end to be at least it; ``upper`` asks its upper end
    to be at most it.
    """
    x = np.arange(replicates + 1)
    with np.errstate(all="ignore"):
        low = np.where(x > 0, beta.ppf(0.005, x, replicates - x + 1), 0.0)
        high = np.where(x < replicates, beta.ppf(0.995, x + 1, replicates - x), 1.0)
    passing = np.ones(replicates + 1, dtype=bool)
    if lower is not None:
        passing &= low >= lower
    if upper is not None:
        passing &= high <= upper
    nodes = _posterior_nodes(successes, pilot)
    return float(np.mean([binom.pmf(x[passing], replicates, p).sum() for p in nodes]))
