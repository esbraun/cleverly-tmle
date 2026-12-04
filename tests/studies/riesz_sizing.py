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

**Failure accounting** (design review B1). The rules of the families these studies compute
themselves, which a module declares in ``PROPERTY_RULES``: :func:`cv_calibration_rule`
(the control-variate leg, with the lost draws' ``L`` regenerated from their seeds),
:func:`coverage_floor_rule`, :func:`bias_only_rule` and :func:`raw_bias_options`, the
candidate fills a module's paired-separation and level clauses read.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any, Final

import numpy as np
from scipy.stats import beta, binom, norm

from cleverly.utils.quantiles import beta_quantile
from tests.studies import mtp_study_tools as shared
from tests.studies.evidence import property_failures as pf
from tests.studies.evidence.failures import filled, vertex
from tests.studies.evidence.inference import Interval
from tests.studies.evidence.seeds import stream_seed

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
        low = np.where(x > 0, beta_quantile(0.005, x, replicates - x + 1), 0.0)
        high = np.where(x < replicates, beta_quantile(0.995, x + 1, replicates - x), 1.0)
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
    return np.asarray(beta_quantile(levels, covered + 0.5, pilot - covered + 0.5))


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
    low = 0.0 if successes == 0 else float(beta_quantile(tail, successes, trials - successes + 1))
    high = (
        1.0
        if successes == trials
        else float(beta_quantile(1.0 - tail, successes + 1, trials - successes))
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
        low = np.where(x > 0, beta_quantile(0.005, x, replicates - x + 1), 0.0)
        high = np.where(x < replicates, beta_quantile(0.995, x + 1, replicates - x), 1.0)
    passing = np.ones(replicates + 1, dtype=bool)
    if lower is not None:
        passing &= low >= lower
    if upper is not None:
        passing &= high <= upper
    nodes = _posterior_nodes(successes, pilot)
    return float(np.mean([binom.pmf(x[passing], replicates, p).sum() for p in nodes]))


# ---------------------------------------------------------------------------- control variate
#
# R1 plan rev 8, 5.1 "Calibration statistic". Per draw the oracle linear term
# ``L = psi_0 + P_n phi_0`` comes from the drawn rows alone (no fit), with ``phi_0`` the exact
# efficient influence curve, and
#
#     SD_cv^2 = var_eff / n + Var(psi-hat - L) + 2 Cov(psi-hat - L, L),
#
# which on every sample equals ``Var(psi-hat) + (var_eff / n - Var(L))``: a control variate with
# coefficient 1, unbiased for ``Var(psi-hat)`` if and only if ``n Var(L) = var_eff``. That
# condition is checked directly (:func:`oracle_condition`). The reported SE enters only the
# numerator, so the statistic cannot hide an SE deficit.

#: The condition's tolerance on ``Var(phi_coded) / var_eff`` and on the mean in SEs (5.1).
CONDITION_TOLERANCE: Final = 0.005
CONDITION_MEAN_SES: Final = 4.0
#: The agreement check between the empirical and control-variate ratios, a coarse cross-check.
AGREEMENT_SDS: Final = 3.5


@dataclass(frozen=True)
class CalibrationDraws:
    """One calibration row's draws: estimate, reported SE and oracle term on its scale.

    Parameters
    ----------
    name : str
        The row's cell.
    estimate, std_error, oracle : ndarray
        Per draw, in a draw order shared by every row of the same ``group``.
    truth : float
        ``psi_0`` on the row's scale.
    var_eff : float
        The efficient variance on that scale.
    n : int
        The sample size.
    covered : ndarray
        Per draw, whether the interval held the truth.
    group : str
        Rows of one group share draws and are resampled together.
    """

    name: str
    estimate: np.ndarray
    std_error: np.ndarray
    oracle: np.ndarray
    truth: float
    var_eff: float
    n: int
    covered: np.ndarray
    group: str = ""

    @property
    def draws(self) -> int:
        """The pilot draws."""
        return len(self.estimate)


def cv_sd(estimate: np.ndarray, oracle: np.ndarray, var_eff: float, n: int) -> float:
    """``SD_cv``: the control-variate SD of the estimator over the draws."""
    residual = np.asarray(estimate, float) - np.asarray(oracle, float)
    oracle = np.asarray(oracle, float)
    variance = var_eff / n + residual.var(ddof=1) + 2.0 * np.cov(residual, oracle)[0, 1]
    return float(np.sqrt(max(variance, 0.0)))


def cv_ratio(
    estimate: np.ndarray, std_error: np.ndarray, oracle: np.ndarray, var_eff: float, n: int
) -> float:
    """``mean(SE) / SD_cv``, infinite when ``SD_cv`` is 0.

    A perturbed or degenerate set of draws can leave the control-variate variance at or below 0
    (:func:`cv_sd` floors it at 0); the ratio is then unbounded above, which no band admits.
    """
    sd = cv_sd(estimate, oracle, var_eff, n)
    return float(np.mean(std_error) / sd) if sd > 0.0 else float("inf")


def empirical_ratio(estimate: np.ndarray, std_error: np.ndarray) -> float:
    """``mean(SE) / SD-hat``: the shared rule's ratio, reported beside the control variate."""
    return float(np.mean(std_error) / np.std(estimate, ddof=1))


def standardized_bias(row: CalibrationDraws) -> float:
    """``mean(psi-hat - psi_0) / SD_cv``."""
    return float(
        np.mean(row.estimate - row.truth) / cv_sd(row.estimate, row.oracle, row.var_eff, row.n)
    )


def _row_ratios(row: CalibrationDraws, pick: np.ndarray) -> tuple[float, float]:
    e, s, o = row.estimate[pick], row.std_error[pick], row.oracle[pick]
    return cv_ratio(e, s, o, row.var_eff, row.n), empirical_ratio(e, s)


def bootstrap_ratios(
    rows: Sequence[CalibrationDraws], *, seed: int, replicates: int = BOOTSTRAP
) -> dict[str, np.ndarray]:
    """Bootstrap the control-variate and empirical ratios of every row, jointly by group.

    Rows of one ``group`` share draws, so each resample draws one index vector per group and
    applies it to every row of the group: the joint law of their ratios is kept.

    Returns
    -------
    dict
        ``"cv"`` and ``"empirical"``: arrays of shape ``(replicates, len(rows))``.
    """
    rng = np.random.default_rng(seed)
    groups = sorted({row.group for row in rows})
    sizes = {g: next(row.draws for row in rows if row.group == g) for g in groups}
    for row in rows:
        if row.draws != sizes[row.group]:
            raise ValueError(f"rows of group {row.group!r} differ in draws")
    cv = np.empty((replicates, len(rows)))
    emp = np.empty((replicates, len(rows)))
    for b in range(replicates):
        picks = {g: rng.integers(0, sizes[g], size=sizes[g]) for g in groups}
        for k, row in enumerate(rows):
            cv[b, k], emp[b, k] = _row_ratios(row, picks[row.group])
    return {"cv": cv, "empirical": emp}


def normal_coverage(ratio: np.ndarray | float, bias: float) -> np.ndarray:
    """The normal-theory coverage ``Phi(1.96 r - b) + Phi(1.96 r + b) - 1`` of a Wald interval."""
    r = np.asarray(ratio, dtype=float)
    z = norm.ppf(1.0 - 0.05 / 2.0)
    return np.asarray(norm.cdf(z * r - bias) + norm.cdf(z * r + bias) - 1.0)


def coverage_centre_consistent(row: CalibrationDraws, ratio: float, bias: float) -> bool:
    """Whether the pilot coverage lies in its exact 99% interval around the normal-theory centre."""
    centre = float(normal_coverage(ratio, bias))
    covered = int(np.sum(row.covered))
    low = binom.ppf(0.005, row.draws, centre)
    high = binom.ppf(0.995, row.draws, centre)
    return bool(low <= covered <= high)


def family_probability(
    rows: Sequence[CalibrationDraws],
    replicates: int,
    *,
    seed: int,
    leg: str = "cv",
    boot: Mapping[str, np.ndarray] | None = None,
    simulations: int = SIMULATIONS,
    coverage_from: str = "normal",
) -> dict[str, Any]:
    """The joint predictive probability that every row's calibration passes at ``R``.

    Simulated from the pilot's joint bootstrap (``leg`` ``"cv"`` or ``"empirical"``): a true
    ratio vector is the pilot ratios plus one centred bootstrap deviation, and the ratio read
    at ``R`` adds a second, independent deviation scaled by ``sqrt(P / R)``, so rows on shared
    draws keep their correlation in both. The SE leg passes when every row's 99% interval
    (half-width ``2.576 s sqrt(P / R)``, ``s`` its bootstrap SD) lies in the band. The coverage
    leg reads the normal-theory coverage at the true ratio and the pilot's standardized bias
    through the exact-interval band (:func:`coverage_pass`). With ``coverage_from="pilot"`` the
    coverage leg instead reads a true coverage drawn from the Jeffreys posterior of the pilot's
    own covered count (design review S2: the reading the normal-theory centre replaces).
    """
    if coverage_from not in {"normal", "pilot"}:
        raise ValueError(f"unknown coverage reading {coverage_from!r}")
    boot = bootstrap_ratios(rows, seed=seed) if boot is None else boot
    sample = np.asarray(boot[leg])
    pilot = np.array(
        [
            cv_ratio(r.estimate, r.std_error, r.oracle, r.var_eff, r.n)
            if leg == "cv"
            else empirical_ratio(r.estimate, r.std_error)
            for r in rows
        ]
    )
    biases = np.array([standardized_bias(r) for r in rows])
    centred = sample - sample.mean(axis=0)
    sd = sample.std(axis=0, ddof=1)
    draws = np.array([r.draws for r in rows], dtype=float)
    scale = np.sqrt(draws / replicates)
    rng = np.random.default_rng(seed + 1)
    first = centred[rng.integers(0, len(sample), simulations)]
    second = centred[rng.integers(0, len(sample), simulations)]
    true = pilot + first
    read = true + second * scale
    half = Z99 * sd * scale
    se_leg = np.all((read - half >= SE_BAND[0]) & (read + half <= SE_BAND[1]), axis=1)
    inside = _coverage_pass_set(replicates)
    support = np.arange(replicates + 1)[inside]
    low, high = support.min(), support.max()
    true_coverage = [
        normal_coverage(true[:, k], biases[k])
        if coverage_from == "normal"
        else beta.rvs(
            r.covered.sum() + 0.5,
            r.draws - r.covered.sum() + 0.5,
            size=simulations,
            random_state=rng,
        )
        for k, r in enumerate(rows)
    ]
    # binom.cdf differences over the passing range, vectorized over the simulated p.
    row_coverage = [
        binom.cdf(high, replicates, p) - binom.cdf(low - 1, replicates, p) for p in true_coverage
    ]
    coverage = np.prod(row_coverage, axis=0)
    per_row = {
        r.name: float(
            np.mean(
                ((read[:, k] - half[k] >= SE_BAND[0]) & (read[:, k] + half[k] <= SE_BAND[1]))
                * row_coverage[k]
            )
        )
        for k, r in enumerate(rows)
    }
    return {
        "family": float(np.mean(se_leg * coverage)),
        "per_row": per_row,
        "ratios": dict(zip((r.name for r in rows), pilot.tolist(), strict=True)),
        "sd": dict(zip((r.name for r in rows), sd.tolist(), strict=True)),
        "bias": dict(zip((r.name for r in rows), biases.tolist(), strict=True)),
    }


def size_family(
    rows: Sequence[CalibrationDraws], *, seed: int, leg: str = "cv", ceiling: int = R_MAX
) -> dict[str, Any]:
    """The smallest multiple of :data:`R_STEP` whose joint family probability reaches 0.95."""
    boot = bootstrap_ratios(rows, seed=seed)
    for replicates in range(R_STEP, ceiling + 1, R_STEP):
        reading = family_probability(rows, replicates, seed=seed, leg=leg, boot=boot)
        if reading["family"] >= FAMILY_TARGET:
            return {"R": replicates, **reading}
    return {"R": None, **family_probability(rows, ceiling, seed=seed, leg=leg, boot=boot)}


def agreement_z(rows: Sequence[CalibrationDraws], *, seed: int) -> dict[str, float]:
    """``(empirical - cv) / SD`` per row over the joint bootstrap: the coarse cross-check."""
    boot = bootstrap_ratios(rows, seed=seed)
    out = {}
    for k, row in enumerate(rows):
        diff = boot["empirical"][:, k] - boot["cv"][:, k]
        point = empirical_ratio(row.estimate, row.std_error) - cv_ratio(
            row.estimate, row.std_error, row.oracle, row.var_eff, row.n
        )
        out[row.name] = float(point / diff.std(ddof=1))
    return out


@dataclass(frozen=True)
class OracleMoments:
    """Pooled raw moments of a coded ``phi_0`` over rows: count, ``E phi``, ``E phi^2``, ``E phi^4``."""

    count: int
    m1: float
    m2: float
    m4: float

    @classmethod
    def of(cls, phi: np.ndarray) -> OracleMoments:
        """The moments of one array of rows."""
        phi = np.asarray(phi, dtype=float)
        return cls(len(phi), float(np.mean(phi)), float(np.mean(phi**2)), float(np.mean(phi**4)))

    @classmethod
    def pool(cls, parts: Sequence[OracleMoments]) -> OracleMoments:
        """The moments of the union of several sets of rows."""
        total = sum(p.count for p in parts)
        weights = np.array([p.count for p in parts], dtype=float) / total
        return cls(
            int(total),
            float(np.dot(weights, [p.m1 for p in parts])),
            float(np.dot(weights, [p.m2 for p in parts])),
            float(np.dot(weights, [p.m4 for p in parts])),
        )


def oracle_condition(moments: OracleMoments, var_eff: float) -> dict[str, Any]:
    """The control variate's condition ``n Var(L) = var_eff``, checked on pooled rows (5.1).

    ``|Var-hat(phi) / var_eff - 1| <= 0.005`` and ``|mean(phi)|`` within 4 SEs of 0. The SE of
    the variance is ``sqrt((E phi^4 - (E phi^2)^2) / N)``, read about a mean near 0.

    At the runs' sizes (6.4M to 16M pooled rows) the tolerance is 7.6 to 14 SEs, so a false
    fail has probability below 1e-13, and the design tests' mutations (``drop_residual``,
    ``flip_control``, ``0.96 var_eff``) miss it by about 40 SEs (design review N5).
    """
    variance = moments.m2 - moments.m1**2
    ratio = variance / var_eff
    ratio_se = float(np.sqrt(max(moments.m4 - moments.m2**2, 0.0) / moments.count)) / var_eff
    mean_se = float(np.sqrt(max(variance, 0.0) / moments.count))
    passed = abs(ratio - 1.0) <= CONDITION_TOLERANCE and abs(moments.m1) <= (
        CONDITION_MEAN_SES * mean_se
    )
    return {
        "ratio": float(ratio),
        "ratio_se": ratio_se,
        "mean": moments.m1,
        "mean_se": mean_se,
        "passed": bool(passed),
    }


# ---------------------------------------------------------------------------- run verdicts


#: The bootstrap level of the control-variate interval, the shared rule's (99%).
CV_LEVEL: Final = 0.99


def cv_interval(
    estimate: np.ndarray,
    std_error: np.ndarray,
    oracle: np.ndarray,
    var_eff: float,
    n: int,
    *,
    seed: int,
    replicates: int = BOOTSTRAP,
) -> tuple[float, float, float]:
    """The control-variate ratio and its 99% percentile bootstrap interval over draws."""
    estimate, std_error, oracle = (
        np.asarray(x, dtype=float) for x in (estimate, std_error, oracle)
    )
    point = cv_ratio(estimate, std_error, oracle, var_eff, n)
    rng = np.random.default_rng(seed)
    size = len(estimate)
    boot = np.empty(replicates)
    for b in range(replicates):
        pick = rng.integers(0, size, size=size)
        boot[b] = cv_ratio(estimate[pick], std_error[pick], oracle[pick], var_eff, n)
    tail = (1.0 - CV_LEVEL) / 2.0
    # A degenerate resample has an infinite ratio (:func:`cv_ratio`); interpolating between two
    # of them reads inf - inf, so such a bound is read as infinite. Finite draws are unchanged.
    with np.errstate(invalid="ignore"):
        low, high = (float(np.quantile(boot, q)) for q in (tail, 1.0 - tail))
    return point, (np.inf if np.isnan(low) else low), (np.inf if np.isnan(high) else high)


def cv_verdicts(
    summary: Any,
    rows: Any,
    *,
    var_eff: Mapping[str, float],
    seed_of: Any,
    coverage_band: tuple[float, float],
    se_band: tuple[float, float],
    condition_families: Sequence[str] = ("interval_calibration",),
) -> Any:
    """The control-variate calibration leg, written into ``summary`` in place (plan rev 8, 5.1).

    Every summary row whose cell has a ``var_eff`` gets ``cv_ratio`` (reported). Each
    ``interval_calibration`` row also gets its 99% bootstrap interval, its empirical verdict
    kept as ``empirical_passed``, and its verdict on the control-variate leg: a positive passes
    when the interval lies in ``se_band`` and the coverage interval in ``coverage_band``; the
    plug-in-only control (``__plugin_only_control``) passes when the upper end is below the band.

    Returns the condition rows (``oracle_condition``, one per cell of ``condition_families``):
    the pooled ``Var(phi_coded) / var_eff`` (``mean``) and the mean of ``phi_coded`` in SEs
    (``upper``) over the run's rows.
    """
    import pandas as pd

    for column in ("cv_ratio", "cv_ci_lower", "cv_ci_upper", "empirical_passed"):
        if column not in summary:
            summary[column] = np.nan
    summary["empirical_passed"] = summary["empirical_passed"].astype(object)
    groups = dict(iter(rows.groupby("cell")))
    conditions = []
    for index, entry in summary.iterrows():
        cell = entry["cell"]
        if cell not in var_eff or cell not in groups:
            continue
        group = groups[cell]
        n = int(group["n"].iloc[0])
        estimate = group["estimate"].to_numpy(float)
        std_error = group["std_error"].to_numpy(float)
        oracle = group["oracle"].to_numpy(float)
        if entry["property"] in condition_families:
            moments = OracleMoments(
                len(group) * n,
                float(np.mean(oracle - group["truth"].to_numpy(float))),
                float(group["oracle_m2"].mean()),
                float(group["oracle_m4"].mean()),
            )
            reading = oracle_condition(moments, var_eff[cell])
            conditions.append(
                {
                    "property": "oracle_condition",
                    "cell": cell,
                    "role": "positive",
                    "replicates": len(group),
                    "mean": reading["ratio"],
                    # A perturbed set can leave no spread (mean_se 0): the mean in SEs is then
                    # unbounded, and the condition already fails on its variance ratio.
                    "upper": (
                        reading["mean"] / reading["mean_se"]
                        if reading["mean_se"] > 0.0
                        else float("inf")
                    ),
                    "passed": reading["passed"],
                }
            )
        if entry["property"] != "interval_calibration":
            summary.loc[index, "cv_ratio"] = cv_ratio(estimate, std_error, oracle, var_eff[cell], n)
            continue
        point, low, high = cv_interval(
            estimate, std_error, oracle, var_eff[cell], n, seed=seed_of(cell)
        )
        summary.loc[index, ["cv_ratio", "cv_ci_lower", "cv_ci_upper"]] = (point, low, high)
        summary.at[index, "empirical_passed"] = bool(entry["passed"])
        if cell.endswith("__plugin_only_control"):
            passed = high < se_band[0]
        else:
            passed = (
                low >= se_band[0]
                and high <= se_band[1]
                and entry["coverage_ci_lower"] >= coverage_band[0]
                and entry["coverage_ci_upper"] <= coverage_band[1]
            )
        summary.loc[index, "passed"] = bool(passed)
    return pd.DataFrame(conditions)


def with_extra_rows(summary: Any, extras: Sequence[Any]) -> Any:
    """``summary`` with summary rows of the study's own families appended (no joint claim)."""
    import pandas as pd

    summary = summary.copy()
    for column in ("mean", "upper"):
        if column not in summary:
            summary[column] = np.nan
    summary["property_passed"] = summary["property_passed"].astype(object)
    frames = [frame for frame in extras if len(frame)]
    if not frames:
        return summary
    extra = pd.concat(frames, ignore_index=True)
    extra["property_passed"] = None
    return pd.concat([summary, extra.reindex(columns=summary.columns)], ignore_index=True)


def pooled_moments(phis: Iterable[np.ndarray]) -> OracleMoments:
    """The pooled raw moments of a coded ``phi_0`` over every draw's rows."""
    return OracleMoments.pool([OracleMoments.of(phi) for phi in phis])


# ---------------------------------------------------------------------- failure accounting

#: ``oracle_of(record, cell, replicate)``: a lost draw's oracle columns (``oracle`` = ``L``,
#: ``oracle_m2``, ``oracle_m4``), regenerated from its seed.
OracleOf = Callable[[Any, str, int], Mapping[str, float]]


def lost_replicates(group: Any) -> list[int]:
    """The replicate ids a cell's surviving rows do not hold, ascending."""
    requested = int(group["requested_replicates"].iloc[0])
    return sorted(set(range(requested)) - {int(r) for r in group["replicate"]})


def cv_candidates(
    estimate: np.ndarray,
    std_error: np.ndarray,
    oracle: np.ndarray,
    lost_oracle: np.ndarray,
) -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]:
    """The candidate fills of a control-variate cell that lost ``len(lost_oracle)`` draws.

    A lost draw's ``L`` is known (regenerated from its seed); its residual ``e - L`` and its
    SE are not. ``SD_cv^2 = var_eff / n + Var(d) + 2 Cov(d, L)`` is convex in the residual
    fills, so its largest value sits at a vertex of the survivors' residual range, and each
    candidate there takes the smallest SE (the ratio's low extreme). At a vertex with ``j``
    fills at the minimum, ``Var(d)`` does not depend on which lost draws take them and
    ``Cov(d, L)`` is largest when the minima go to the smallest ``L`` (the rearrangement
    inequality), so the lost draws are sorted by ``L`` first and the ``k + 1`` splits are the
    exact vertex maximum for every ``k`` (repeat review N-c). Its smallest value is
    near ``mean(d) - (L_lost - mean(L))``, clipped to that range, which takes the largest SE
    (the high extreme). Returns ``(label, estimate, std_error, oracle)`` per candidate,
    survivors first.
    """
    lost_oracle = np.sort(np.asarray(lost_oracle, dtype=float))
    k = len(lost_oracle)
    residual = estimate - oracle
    every = np.concatenate([oracle, lost_oracle])
    centre = np.clip(
        residual.mean() - (lost_oracle - oracle.mean()), residual.min(), residual.max()
    )
    options = [
        (
            "SE at max, residuals at the variance minimizer",
            np.concatenate([residual, centre]),
            filled(std_error, k, float(std_error.max())),
        )
    ]
    options += [
        (
            f"SE at min, residuals j={j} at min",
            vertex(residual, k, j),
            filled(std_error, k, float(std_error.min())),
        )
        for j in range(k + 1)
    ]
    size = len(estimate)
    return [
        (label, np.concatenate([estimate, lost_oracle + d[size:]]), se, every)
        for label, d, se in options
    ]


def cv_calibration_rule(*, var_eff: Mapping[str, float], oracle_of: OracleOf) -> pf.FamilyRule:
    """The ``interval_calibration`` rule of :func:`cv_verdicts` (plan rev 8, 5.1; review B1).

    A positive passes when its control-variate interval and its coverage interval lie in their
    bands; the plug-in-only control when its control-variate interval lies wholly below the
    SE band. The control-variate clauses' candidates are :func:`cv_candidates`, bootstrapped
    with the verdict's own seed; the coverage clause is the shared exact one.
    """

    def interval(row: Any) -> Interval:
        return Interval(float(row["cv_ci_lower"]), float(row["cv_ci_upper"]))

    def in_band(ctx: pf.Context, row: Any, iv: Interval) -> pf.Judged:
        low, high = ctx.margins.calibration_se_ratio
        return pf.Judged(min(iv.low - low, high - iv.high), bool(iv.within(low, high)))

    def below(ctx: pf.Context, row: Any, iv: Interval) -> pf.Judged:
        low = ctx.margins.calibration_se_ratio[0]
        return pf.Judged(low - iv.high, bool(iv.high < low))

    def control(ctx: pf.Context, row: Any) -> bool:
        return str(row["cell"]).endswith("__plugin_only_control")

    def positive(ctx: pf.Context, row: Any) -> bool:
        return str(row["role"]) == "positive"

    def clause(name: str, judge: pf.Judge, applies: pf.Applies) -> pf.Clause:
        def read(ctx: pf.Context, row: Any) -> pf.Judged:
            return judge(ctx, row, interval(row))

        def candidates(ctx: pf.Context, row: Any) -> list[tuple[str, pf.Judged]]:
            cell = str(row["cell"])
            group = ctx.cell(str(row["property"]), cell)
            lost = lost_replicates(group)
            lost_oracle = np.array(
                [oracle_of(ctx.record, cell, replicate)["oracle"] for replicate in lost],
                dtype=float,
            )
            n = int(group["n"].iloc[0])
            seed = stream_seed(ctx.record, "cv_calibration", cell)
            out = []
            for label, estimate, std_error, oracle in cv_candidates(
                group["estimate"].to_numpy(float),
                group["std_error"].to_numpy(float),
                group["oracle"].to_numpy(float),
                lost_oracle,
            ):
                _, low, high = cv_interval(estimate, std_error, oracle, var_eff[cell], n, seed=seed)
                out.append((label, judge(ctx, row, Interval(low, high))))
            return out

        return pf.Clause(name, "S5", applies, read, candidates)

    return pf.FamilyRule(
        families=frozenset({"interval_calibration"}),
        shared="cv_verdicts",
        clauses=(
            clause("control-variate ratio in calibration band", in_band, positive),
            pf.proportion_clause(
                "coverage in calibration band",
                statistic="S2",
                judge=pf.band_judge(lambda ctx: ctx.margins.calibration_coverage),
                applies=positive,
            ),
            clause("control-variate ratio below the band", below, control),
        ),
    )


def oracle_condition_rule(
    *, var_eff: Mapping[str, float], oracle_of: OracleOf, families: Sequence[str]
) -> pf.FamilyRule:
    """The ``oracle_condition`` rule of :func:`cv_verdicts` (repeat review N-b).

    A condition row reads the cell of ``families`` it names. The condition is a property of
    the law at each draw, and a lost draw's ``phi`` needs no fit, so the one candidate pools
    the survivors' moments with the lost draws' moments regenerated from their seeds: the
    complete run's reading, exactly.
    """

    def sources(row: Any, rows: Any) -> list[tuple[str, str]]:
        cell = str(row["cell"])
        present = rows.loc[rows["cell"] == cell, "property"]
        return [(str(family), cell) for family in present.unique() if family in families]

    def judged(ratio: float, mean_ses: float) -> pf.Judged:
        slack = min(CONDITION_TOLERANCE - abs(ratio - 1.0), CONDITION_MEAN_SES - abs(mean_ses))
        return pf.Judged(slack, bool(slack >= 0.0))

    def read(ctx: pf.Context, row: Any) -> pf.Judged:
        return judged(float(row["mean"]), float(row["upper"]))

    def candidates(ctx: pf.Context, row: Any) -> list[tuple[str, pf.Judged]]:
        ((family, cell),) = sources(row, ctx.rows)
        group = ctx.cell(family, cell)
        n = int(group["n"].iloc[0])
        lost = [oracle_of(ctx.record, cell, r) for r in lost_replicates(group)]
        truth = float(group["truth"].iloc[0])
        centred = np.concatenate(
            [group["oracle"].to_numpy(float) - truth, [c["oracle"] - truth for c in lost]]
        )
        m2 = np.concatenate([group["oracle_m2"].to_numpy(float), [c["oracle_m2"] for c in lost]])
        m4 = np.concatenate([group["oracle_m4"].to_numpy(float), [c["oracle_m4"] for c in lost]])
        reading = oracle_condition(
            OracleMoments(
                len(centred) * n, float(centred.mean()), float(m2.mean()), float(m4.mean())
            ),
            var_eff[cell],
        )
        return [
            (
                "lost draws regenerated",
                judged(reading["ratio"], reading["mean"] / reading["mean_se"]),
            )
        ]

    return pf.FamilyRule(
        families=frozenset({"oracle_condition"}),
        shared="cv_verdicts",
        clauses=(
            pf.Clause("oracle condition", "S1f", pf.every, read, candidates, imputation=pf.SUPPORT),
        ),
        sources=sources,
    )


def coverage_floor_rule() -> pf.FamilyRule:
    """The ``coverage_floor`` rule: the exact lower bound at least the study's floor."""
    return pf.FamilyRule(
        families=frozenset({"coverage_floor"}),
        shared="summarize_properties",
        clauses=(
            pf.proportion_clause(
                "coverage floor",
                statistic="S2",
                judge=pf.floor_judge(lambda ctx: ctx.margins.coverage_floor),
                applies=pf.every,
            ),
        ),
    )


def bias_only_rule(family: str) -> pf.FamilyRule:
    """A family whose verdict is the standardized-bias interval alone (its other shared
    clauses are not part of the verdict)."""
    return pf.FamilyRule(
        families=frozenset({family}),
        shared="summarize_properties",
        clauses=(
            pf.bias_clause("bias equivalent", kind="equivalent", applies=pf.roles("positive")),
        ),
    )


def raw_bias_options(values: np.ndarray, k: int) -> list[tuple[str, np.ndarray]]:
    """The candidate fills of a mean-and-SD bound that lost ``k`` draws: every vertex split of
    the survivors' range (the bound's endpoints are monotone in the mean and convex in the
    spread, so the extremes sit at the vertices), and the fills at the mean."""
    out = [(f"j={j} at min", vertex(values, k, j)) for j in range(k + 1)]
    out.append(("at the mean", filled(values, k, float(values.mean()))))
    return out


# ---------------------------------------------------------------------- ladder families

#: The bias-equivalence margin (standardized) and the root-n slope band (shared verdicts).
BIAS_MARGIN: Final = 0.25
SLOPE_BAND: Final = (-0.625, -0.375)


def ladder_family_probability(
    draws: Mapping[tuple[str, int], tuple[np.ndarray, np.ndarray]],
    ladder: Sequence[int],
    rate_laws: Sequence[str],
    replicates: int,
    *,
    seed: int,
    boot: int = BOOTSTRAP,
) -> dict[str, Any]:
    """The joint pass probability of a ladder's bias cells and root-n rate rows at ``R``.

    ``draws`` maps ``(law, n)`` to the pilot's per-draw errors and reported SEs of one gated
    cell. A bias cell passes when ``|mean| + z sd / sqrt(R)`` is at most ``0.25 sd`` (the shared
    standardized-bias rule at ``R``); a rate row (the spread's and the reported SE's log slope
    over ``ladder`` for each of ``rate_laws``) when its 99% interval lies in ``[-0.625,
    -0.375]``, with the half-width from the pilot's bootstrap SD of each rung's log statistic
    scaled to ``R``. Every cell's pilot statistics are bootstrapped over its draws; the
    predictive reading at ``R`` adds a centred bootstrap deviation for the pilot's own
    uncertainty and a second, independent one scaled by ``sqrt(P / R)`` for the run's sampling;
    the plug-in reading takes the pilot as the truth. Every row is read on the same simulation
    draw, so the family probability is joint.

    Returns ``predictive`` and ``plugin`` (each with ``family`` and ``per_row``), the pilot
    statistics (``pilot``: standardized bias, and each rate row's slope and half-width).
    """
    rng = np.random.default_rng(seed)
    pilot: dict[Any, Any] = {}
    deviation: dict[tuple[str, int], np.ndarray] = {}
    sizes: dict[tuple[str, int], int] = {}
    centre: dict[tuple[str, int], np.ndarray] = {}
    for key, (errors, std_errors) in draws.items():
        errors, std_errors = np.asarray(errors, float), np.asarray(std_errors, float)
        size = len(errors)
        pick = rng.integers(0, size, (boot, size))
        e, s = errors[pick], std_errors[pick]
        spread = e.std(axis=1, ddof=1)
        stats = np.stack([e.mean(axis=1) / spread, np.log(spread), np.log(s.mean(axis=1))], 1)
        sd = errors.std(ddof=1)
        centre[key] = np.array([errors.mean() / sd, np.log(sd), np.log(std_errors.mean())])
        deviation[key] = stats - stats.mean(axis=0)
        sizes[key] = size
        pilot[f"bias[{key[0]},{key[1]}]"] = float(centre[key][0])
    x = np.log(np.asarray(ladder, dtype=float))
    weights = (x - x.mean()) / np.sum((x - x.mean()) ** 2)
    half = {}
    for law in rate_laws:
        for column, name in ((1, "spread"), (2, "reported")):
            variance = sum(
                w**2 * deviation[(law, n)][:, column].var() * sizes[(law, n)] / replicates
                for w, n in zip(weights, ladder, strict=True)
            )
            half[(law, name)] = Z99 * float(np.sqrt(variance))
            pilot[f"slope[{law},{name}]"] = float(
                sum(w * centre[(law, n)][column] for w, n in zip(weights, ladder, strict=True))
            )
            pilot[f"half_width[{law},{name}]"] = half[(law, name)]
    second = rng.permutation(boot)
    bias_limit = BIAS_MARGIN - Z99 / np.sqrt(replicates)
    out: dict[str, Any] = {"pilot": pilot}
    for reading in ("predictive", "plugin"):
        at_r = {
            key: centre[key]
            + (deviation[key] if reading == "predictive" else 0.0)
            + deviation[key][second] * np.sqrt(sizes[key] / replicates)
            for key in draws
        }
        rows: dict[str, np.ndarray] = {
            f"bias[{key[0]},{key[1]}]": np.abs(values[:, 0]) <= bias_limit
            for key, values in at_r.items()
        }
        for law in rate_laws:
            for column, name in ((1, "spread"), (2, "reported")):
                slope = sum(
                    w * at_r[(law, n)][:, column] for w, n in zip(weights, ladder, strict=True)
                )
                h = half[(law, name)]
                rows[f"rate[{law},{name}]"] = (slope - h >= SLOPE_BAND[0]) & (
                    slope + h <= SLOPE_BAND[1]
                )
        joint = np.all(np.stack(list(rows.values())), axis=0)
        out[reading] = {
            "family": float(joint.mean()),
            "per_row": {name: float(passed.mean()) for name, passed in rows.items()},
            "draws": joint,
        }
    return out
