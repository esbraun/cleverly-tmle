r"""Does one two-fold split report intervals that cover at n = 500?  (X310, plan rev 8, section 5.2)

**Status: run and read, both rounds.**  ``TMLE``, ``LTMLE``, ``SDR``, ``IPSI`` and ``BlipProjection`` accept
one cross-fitted split of two folds.  Each nuisance then trains on 250 of 500 rows, and the
influence-curve standard error cannot see how far the estimate moves from split to split.  This
study fits two, five and ten folds on the same draws and reads what the smaller fold counts cost.

The laws, learners and fits are :mod:`tests.studies.two_fold_laws`; the driver is
:mod:`tests.studies.two_fold_run`; :mod:`tests.studies.two_fold_sizing` computes the chances the
declaration states, and ``tests/unit/test_two_fold_design.py`` recomputes them.

**Fits.**  Every draw is fitted at ten folds (one split), five folds (one split) and two folds
(five splits, averaged within the draw).  Each fit has its own named seed, so the arms share the
draw and not a partition.  Seeds have 31 bits, so a pair of draws in a large cell may share one by
chance.

**The measure.**  With :math:`z = (\hat\psi - \psi) / \widehat{SE}`,

.. math:: excess_K = \mathrm{Var}(z_K) / \mathrm{Var}(z_{10}) - 1 .

A Wald interval that is calibrated at ten folds covers about
:math:`2\Phi(1.96/\sqrt{1 + excess}) - 1` at :math:`K` folds: 0.945 at 0.04.

**Gates**, for K = 2 and for K = 5, each *pass*, *defect* or *undetermined*:

=============  =====================================================  =======================
gate           statistic                                              margin
=============  =====================================================  =======================
``excess``     the largest excess over the cell's estimands           :data:`EXCESS_MARGIN`
``blowup``     share of :math:`|z| > 5` at K less that at ten folds   :data:`BLOWUP_MARGIN`
``shift``      mean of :math:`\hat\psi_K - \hat\psi_{10}`, in SDs of  :data:`SHIFT_MARGIN`
               the ten-fold error, per estimand                       either way
=============  =====================================================  =======================

A gate passes when its upper bound is at most the margin and is a defect when its lower bound is
above it.  Bounds are draw-level bootstraps, except the blow-up share's, which is an exact
unconditional paired test (:func:`blowup_verdict`).  A cell is read at the two looks of
:data:`LOOKS`, at one-sided levels :data:`LEVELS`.  A verdict once given is kept.  A cell stops at the first look when
every gate has a verdict and, if ``excess`` or ``shift`` at two folds is a defect, the coverage
clause has one too.  No other look, stop or extension is allowed.

**Coverage clause** (:func:`coverage_clause`), read only beside such a defect: whether two-fold
coverage is within 0.01 of the ten-fold coverage and at least 0.93.

**Calibration** (:func:`calibration_reading`) of the shipped interval at each K is a separate
reading.  It never decides a K gate.

**Outcome.**  :func:`outcome` maps every state of an estimator's cells to exactly one line of the
plan's table.  The design test enumerates the states.

**Controls** (:data:`CONTROLS`) run on their own streams and are read once at
:data:`CONTROL_LEVEL`.  A control that does not return its declared verdict means the instrument
failed, and the study decides nothing until that is diagnosed: the driver writes no outcome.

**Round 2** (:data:`ROUND_TWO`).  The first round was drawn at commit ``feec0717``.  The library then
changed the standard error of ``TMLE`` (the arm leverage correction and the calibrated variance
propensity).  A paired refit of the first round's draws reproduced every estimate of ``TMLE`` and
moved the two-fold ``excess`` of ``tmle:cs`` from a pass to a defect, so the first round's outcome
does not describe the shipped interval.  Round 2 is declared after that refit was read.  It draws
``tmle:cs`` and ``tmle:ad``, and the controls on them, on seeds of its own, with every fit, gate,
margin, level and outcome line as above.  One size differs, and was set before any draw of the round:
the last look of ``tmle:ad`` is 40,000 draws (:data:`LAST_LOOK_TWO`), because the refit puts its
five-fold ``excess`` near 0.024 with a standard error of 0.008, and 20,000 draws would often leave a
value above that undetermined.  It is read alone, whatever the first round read, and
no reading pools the two.  The first round's outcomes stay published as they were declared.  Round 2
has no conditional stage and no reported cell: the repeated fit of ``TMLE`` keeps its first reading.

**Red cells.**  A defect is a finding that goes to the owner with its coverage numbers.  It is not a
red cell to repair by a rerun.  A failed control, a cell that measured the wrong thing, or a fit
that realized another fold count is a design bug: fix it and declare the study again on new seeds.

**Calibration expected.**  The sizing's right method has an SE ratio of 1, and some shipped
intervals do not at n = 500.  Pilot ratios below use the exact curve as a control variate.

- ``ltmle:cs`` (1.074 and 1.058) and ``sdr:cs`` (1.055 and 1.063) will probably read
  *over_conservative* at ten folds on at least one estimand, and ``tmle:ad`` (1.050) may at its
  first look.  At n = 2,000 the first two fall to 1.00 to 1.02.  This is a finite-sample excess of
  the saturated fit, and no defect was found.
- ``blip:cs`` covers 0.88 to 0.94 with an SE ratio near 1, and its A1 coefficients will probably
  read *n_defect*.  The coverage rises with n and does not depend on the fold count.
- Every other cell has a ten-fold ratio of 0.98 to 1.04 and should read *calibrated* there.  The
  sizing's ``pilot`` scenario reads some of them *over_conservative*, because it keeps the raw
  ratios of 300 draws, which chance moved up.
- At two folds ``ltmle:cs``, ``sdr:cs`` and ``ipsi:cs`` will read *k_effect* at the pilot's values.

The chance that every cell reads *calibrated* is at least 0.90 for the sizing's right method and
about 0 with these shortfalls.  They leave every K gate and every outcome line as they are.

**Routes of a calibration reading.**  Row X310 owns each of them.

- *k_effect*: a finding about the fold count, reported beside the K gates, which are its
  diagnosis.  In a cell whose K gates all pass it is diagnosed before the study registers.
- *over_conservative* in ``ltmle:cs``, ``sdr:cs`` or ``tmle:ad``, at a ratio of at most 1.12:
  diagnosed above.  It is published red.
- *n_defect* in ``blip:cs``, with an estimated SE ratio inside :data:`RATIO_BAND` and an estimated
  coverage of at least 0.86 at every fold count (the pilot's least is 0.873, with a standard error
  of 0.017): diagnosed above.  It is published red as an under-covering cell, not as a finite-sample red.
- *n_defect* elsewhere whose 99% SE-ratio interval contains 1, whose coverage interval reaches 0.95
  and whose diagnosis finds no defect: a finite-sample red, published red.
- Anything else is a defect suspect, and it is diagnosed before the study registers.

A cell whose worst reading is not *calibrated* withholds the n = 500 claim from its estimator's
rows, which keep their own registered sample size.

**Publication.**  The study publishes as :data:`PUBLICATION_POLICY`.  Every estimator has an outcome.  It is a decision study: it tests whether one split of a few folds is refused.  The
declaration foresaw a registered record, for support rows to cite.  No estimator reached the outcome
that extends a row, so no row cites the study and it has no
:class:`~tests.studies.evidence.registry.StudyRecord`.  A cell whose share of withheld or failed fits is above :data:`FAILURE_BOUND`, by
its 99% lower bound, licenses no row.  The record holds the per-fit rows of every stream, ``reading.json`` and this declaration's
gates, and it adds no gate.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from scipy import stats

from cleverly.utils.quantiles import beta_quantile
from tests.studies import two_fold_laws as laws

SLUG = "two-fold-single-split"

#: The named seed streams.  Every seed is ``SeedSequence([root, cell, draw, role, folds, split])``,
#: so no two streams, cells or fits share a key, and all keys have one length.
GATED_SEED, CONTROL_SEED, SMOKE_SEED = 2026122201, 2026122202, 2026122203
#: The roots of :data:`ROUND_TWO`.
GATED_SEED_2, CONTROL_SEED_2 = 2026122405, 2026122406
STREAMS: dict[str, int] = {
    "gated": GATED_SEED,
    "control": CONTROL_SEED,
    "smoke": SMOKE_SEED,
    "gated-2": GATED_SEED_2,
    "control-2": CONTROL_SEED_2,
}
#: The root of the reading's own generators: the bootstrap and the pseudo-splits.
READING_SEED = 2026122204

#: ``(folds, split)`` of every fit of a gated draw, and of a control draw.
FITS: tuple[tuple[int, int], ...] = ((10, 0), (5, 0), *((2, split) for split in range(5)))
CONTROL_FITS: tuple[tuple[int, int], ...] = ((10, 0), (10, 1))
#: The repeated fit of the conditional stage: two folds, eleven splits.
CONDITIONAL_REPEATS = 11

EXCESS_MARGIN = 0.04
BLOWUP_MARGIN = 0.005
BLOWUP_Z = 5.0
SHIFT_MARGIN = 0.1
#: The coverage clause: the largest loss against ten folds, and the least two-fold coverage.
COVERAGE_LOSS = 0.01
COVERAGE_LEAST = 0.93
RATIO_BAND = (0.93, 1.07)
COVERAGE_FLOOR = 0.92
#: A share of fits without a standard error above this turns a pass into undetermined.
WITHHELD_SHARE = 0.01

#: One-sided levels of the two looks (a Bonferroni split of 0.01), of a control and of the
#: fold-ordering check (0.01 split over the ten deciding cells).
LEVELS = (0.002, 0.008)
CONTROL_LEVEL = 0.01
ORDERING_LEVEL = 0.001
CALIBRATION_LEVEL = 0.99
RESAMPLES = 50_000

#: ``cell -> (first look, last look)`` in draws.
LOOKS: dict[str, tuple[int, int]] = {
    **{f"{estimator}:cs": (12_000, 48_000) for estimator in laws.ESTIMATORS},
    "tmle:ad": (5_000, 20_000),
    "ltmle:ad": (4_000, 16_000),
    "sdr:ad": (5_000, 20_000),
    "ipsi:ad": (4_000, 10_000),
    "blip:ad": (6_000, 24_000),
}
#: The cells of round 2, which read the standard error that ``TMLE`` has now.
ROUND_TWO: tuple[str, ...] = ("tmle:cs", "tmle:ad")
#: The last look of round 2 where it differs from :data:`LOOKS`.
LAST_LOOK_TWO = {"tmle:ad": 40_000}
#: The draws of each reported cell: the present-law stress cells and the known-mechanism cells.
REPORTED = {name: 12_000 for name in laws.CELLS if name not in LOOKS}

#: How the results register: a defect here is a finding about the fold count and is published.
PUBLICATION_POLICY = "reporting"
#: The largest share of fits that may fail: a failed fit counts as withheld.
FAILURE_BOUND = WITHHELD_SHARE


def looks_of(cell: str, number: int = 1) -> tuple[int, int]:
    """The first and the last look of ``cell`` in round ``number``."""
    first, last = LOOKS[cell]
    return first, last if number == 1 else LAST_LOOK_TWO.get(cell, last)


Verdict = Literal["pass", "defect", "undetermined"]
Clause = Literal["covers", "under_covers", "undetermined"]
Calibration = Literal["calibrated", "over_conservative", "k_effect", "n_defect"]
CALIBRATION_ORDER: tuple[Calibration, ...] = (
    "calibrated",
    "over_conservative",
    "k_effect",
    "n_defect",
)
GATES = ("excess", "blowup", "shift")


# ---------------------------------------------------------------------------------- seeds


def seed(stream: str, cell: str, draw: int, folds: int = 0, split: int = 0) -> int:
    """The seed of one draw's data (``folds=0``) or of one of its fits."""
    key = [STREAMS[stream], list(laws.CELLS).index(cell) + 1, draw, int(folds > 0) + 1]
    state = np.random.SeedSequence([*key, folds + 1, split + 1]).generate_state(1)[0]
    return int(state % (2**31 - 1))


# ---------------------------------------------------------------------------------- draws


@dataclass(frozen=True)
class Draws:
    """The fits of one cell: per fold count, arrays of shape ``(draws, splits, estimands)``.

    Parameters
    ----------
    truth : numpy.ndarray
        The truth of each estimand.
    psi, se, covered : dict of int to numpy.ndarray
        The estimate, its standard error (``nan`` when withheld or when the fit failed) and
        whether the shipped interval covers, by fold count.
    counts : numpy.ndarray or None, default None
        How often each row of the arrays occurs, for a sample drawn from a finite set of
        draws.  ``None`` means once.
    """

    truth: np.ndarray
    psi: Mapping[int, np.ndarray]
    se: Mapping[int, np.ndarray]
    covered: Mapping[int, np.ndarray]
    counts: np.ndarray | None = None

    @property
    def size(self) -> int:
        """The number of draws."""
        return int(len(self.psi[10]) if self.counts is None else self.counts.sum())

    @functools.cached_property
    def z(self) -> dict[int, np.ndarray]:
        """``(psi - truth) / se`` by fold count."""
        return {k: (self.psi[k] - self.truth) / self.se[k] for k in self.psi}

    def first(self, draws: int) -> Draws:
        """The first ``draws`` draws."""
        cut = [
            {k: v[:draws] for k, v in part.items()} for part in (self.psi, self.se, self.covered)
        ]
        return Draws(self.truth, cut[0], cut[1], cut[2])

    def without(self, folds: int) -> Draws:
        """The same draws with one fold count left out."""
        cut = [{k: v for k, v in part.items() if k != folds}
               for part in (self.psi, self.se, self.covered)]  # fmt: skip
        return Draws(self.truth, cut[0], cut[1], cut[2], self.counts)


def from_rows(rows: pd.DataFrame, estimands: Sequence[str]) -> Draws:
    """:class:`Draws` from one row per draw, fit and estimand, in draw order."""
    draw_ids = np.sort(rows["draw"].unique())
    position = rows["draw"].map({d: i for i, d in enumerate(draw_ids)}).to_numpy()
    column = rows["estimand"].map({e: j for j, e in enumerate(estimands)}).to_numpy()
    parts: list[dict[int, np.ndarray]] = [{}, {}, {}]
    truth = rows.groupby("estimand")["truth"].first().loc[list(estimands)].to_numpy()
    covered = ((rows["lo"] <= rows["truth"]) & (rows["truth"] <= rows["hi"])).to_numpy(float)
    covered = np.where(rows["se"].notna(), covered, np.nan)
    for folds in sorted(rows["folds"].unique(), reverse=True):
        take = (rows["folds"] == folds).to_numpy()
        shape = (len(draw_ids), int(rows.loc[take, "split"].max()) + 1, len(estimands))
        where = (position[take], rows.loc[take, "split"].to_numpy(), column[take])
        for part, values in zip(
            parts, (rows["psi"].to_numpy(), rows["se"].to_numpy(), covered), strict=True
        ):
            array = np.full(shape, np.nan)
            array[where] = values[take]
            part[int(folds)] = array
    return Draws(truth, parts[0], parts[1], parts[2])


# ------------------------------------------------------------------- resampled statistics

#: Draws resampled means of the columns of a feature matrix: ``(features, counts, B, rng)``.
Sampler = Callable[[np.ndarray, np.ndarray | None, int, np.random.Generator], np.ndarray]


def bootstrap(
    features: np.ndarray, counts: np.ndarray | None, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """``resamples`` draw-level bootstrap means of each column of ``features``."""
    rows = len(features)
    if counts is not None:
        size = int(counts.sum())
        return np.asarray(rng.multinomial(size, counts / size, resamples) @ features / size)
    out = np.empty((resamples, features.shape[1]))
    block = max(1, min(250, 12_000_000 // rows))
    for start in range(0, resamples, block):
        stop = min(start + block, resamples)
        picks = rng.integers(rows, size=(stop - start, rows), dtype=np.int32)
        weights = np.stack([np.bincount(pick, minlength=rows) for pick in picks])
        out[start:stop] = weights @ features / rows
    return out


def gaussian(
    features: np.ndarray, counts: np.ndarray | None, resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Means drawn from their normal limit: the sizing's fast stand-in for :func:`bootstrap`."""
    weights = np.ones(len(features)) if counts is None else counts
    size = weights.sum()
    mean = weights @ features / size
    centred = (features - mean) * np.sqrt(weights / size)[:, None]
    values, vectors = np.linalg.eigh(centred.T @ centred / size)
    root = vectors * np.sqrt(np.clip(values, 0.0, None))
    keep = values > values.max() * 1e-14
    return np.asarray(mean + rng.standard_normal((resamples, int(keep.sum()))) @ root[:, keep].T)


def _split_mean(values: np.ndarray, reported: np.ndarray) -> np.ndarray:
    """The mean over a draw's reporting splits, and 0 where none reports."""
    total = np.where(reported, values, 0.0).sum(axis=1)
    return np.asarray(total / np.maximum(reported.sum(axis=1), 1))


@dataclass(frozen=True)
class Paired:
    """What a fold count changes against ten folds, with resamples in the leading axis."""

    log_ratio: np.ndarray
    shift: np.ndarray
    loss: np.ndarray
    coverage: np.ndarray


def _paired(
    draws: Draws, folds: int, reference: int, sampler: Sampler, resamples: int, seeds: Any
) -> tuple[Paired, Paired]:
    """The estimates and their resamples, over draws where both fold counts report."""
    sides = []
    ok = np.ones(draws.truth.shape, dtype=bool)
    for k in (folds, reference):
        reported = np.isfinite(draws.z[k])
        ok = ok & reported.any(axis=1)
        error = draws.psi[k] - draws.truth
        sides.append(
            [
                _split_mean(v, reported)
                for v in (draws.z[k], draws.z[k] ** 2, draws.covered[k], error, error**2)
            ]
        )
    (m, q, c, e, _), (m0, q0, c0, e0, s0) = sides
    columns = (np.ones_like(m), m, q, m0, q0, c, c0, e - e0, e0, s0)
    features = np.concatenate([np.where(ok, column, 0.0) for column in columns], axis=1)
    width = len(draws.truth)

    def statistics(means: np.ndarray) -> Paired:
        parts = [means[..., i * width : (i + 1) * width] for i in range(len(columns))]
        share = parts[0]
        m, q, m0, q0, c, c0, gap, e0, s0 = (part / share for part in parts[1:])
        with np.errstate(divide="ignore", invalid="ignore"):
            return Paired(
                np.log((q - m**2) / (q0 - m0**2)),
                gap / np.sqrt(s0 - e0**2),
                c - c0,
                c,
            )

    weights = np.ones(len(features)) if draws.counts is None else draws.counts
    point = statistics(weights @ features / weights.sum())
    rng = np.random.default_rng(seeds)
    return point, statistics(sampler(features, draws.counts, resamples, rng))


# ---------------------------------------------------------------------------------- gates


def excess_verdict(point: np.ndarray, resampled: np.ndarray, level: float) -> Verdict:
    """The ``excess`` gate from the log variance ratios.

    The pass bound is the upper percentile of the resampled maximum.  The defect bound is per
    estimand, the estimate less ``z`` bootstrap standard errors on the log scale, with the level
    split over the estimands: the percentile bound runs above its level on that side.
    """
    margin = math.log1p(EXCESS_MARGIN)
    if float(np.quantile(resampled.max(axis=-1), 1.0 - level)) <= margin:
        return "pass"
    critical = stats.norm.isf(level / point.size)
    if bool((point - critical * resampled.std(axis=0, ddof=1) > margin).any()):
        return "defect"
    return "undetermined"


def shift_verdict(point: np.ndarray, resampled: np.ndarray, level: float) -> Verdict:
    """The ``shift`` gate: pass when every interval is inside the margins."""
    spread = resampled.std(axis=0, ddof=1)
    if bool((np.abs(point) + stats.norm.isf(level) * spread <= SHIFT_MARGIN).all()):
        return "pass"
    if bool((np.abs(point) - stats.norm.isf(level / point.size) * spread > SHIFT_MARGIN).any()):
        return "defect"
    return "undetermined"


def clause_bounds(loss: np.ndarray, coverage: np.ndarray, level: float) -> dict[str, list[float]]:
    """The bounds that :func:`clause_of` reads, one per estimand.

    ``loss`` holds resamples of ``cov(K) - cov(10)`` and ``coverage`` of ``cov(K)``.
    """
    share = 1.0 - level / loss.shape[1]
    return {
        "loss_low": np.quantile(loss, level, axis=0).tolist(),
        "loss_high": np.quantile(loss, share, axis=0).tolist(),
        "coverage_low": np.quantile(coverage, level, axis=0).tolist(),
        "coverage_high": np.quantile(coverage, share, axis=0).tolist(),
    }


def clause_of(bounds: Mapping[str, Sequence[float]]) -> Clause:
    """The coverage clause from its bounds.

    A miss of the absolute part counts only for an estimand whose paired part does not read
    *covers*, because ten folds may cover as little.
    """
    held = {name: np.asarray(values) for name, values in bounds.items()}
    paired = held["loss_low"] >= -COVERAGE_LOSS
    if bool(paired.all() and (held["coverage_low"] >= COVERAGE_LEAST).all()):
        return "covers"
    lost = held["loss_high"] < -COVERAGE_LOSS
    low = held["coverage_high"] < COVERAGE_LEAST
    return "under_covers" if bool((lost | (low & ~paired)).any()) else "undetermined"


def coverage_clause(loss: np.ndarray, coverage: np.ndarray, level: float) -> Clause:
    """The coverage clause from resamples of ``cov(K) - cov(10)`` and of ``cov(K)``."""
    return clause_of(clause_bounds(loss, coverage, level))


def _score(b: Any, c: Any, size: int) -> np.ndarray:
    """Tango's score statistic of ``p21 - p12 = BLOWUP_MARGIN`` at discordant counts ``b, c``."""
    delta = BLOWUP_MARGIN
    b, c = np.asarray(b, dtype=float), np.asarray(c, dtype=float)
    first = 2.0 * size
    second = -b - c + (2.0 * size - b + c) * delta
    third = -c * delta * (1.0 - delta)
    # ``p12`` maximizes the likelihood under the null.
    p12 = (np.sqrt(np.maximum(second**2 - 4.0 * first * third, 0.0)) - second) / (2.0 * first)
    variance = size * (2.0 * np.maximum(p12, 0.0) + delta * (1.0 - delta))
    return np.asarray((b - c - size * delta) / np.sqrt(variance))


@functools.lru_cache(maxsize=100_000)
def blowup_p_values(b: int, c: int, size: int) -> tuple[float, float]:
    """Exact ``(pass, defect)`` p-values of the paired blow-up difference at the margin.

    Parameters
    ----------
    b, c : int
        The draws where only the fewer-fold fit, and only the ten-fold fit, has ``|z| > 5``.
    size : int
        The number of paired draws.

    Returns
    -------
    tuple of float
        The largest chance, over the nuisance share ``p12``, of a score statistic at most as
        large (pass) or at least as large (defect) as the observed one.  The search covers a
        confidence set of ``p12`` and adds its error (Berger and Boos 1994).  It takes the largest
        of 41 points of the set.  A grid of 1,201 points moved it by at most 2.1e-5 at the declared
        sizes, which is below the added error of 4e-5.
    """
    error = min(LEVELS) / 50.0
    low = 0.0 if c == 0 else float(beta_quantile(error / 2, c, size - c + 1))
    high = float(beta_quantile(1.0 - error / 2, c + 1, size - c))
    observed = float(_score(b, c, size))
    grid = np.linspace(low, high, 41)
    below = above = 0.0
    top_c = int(stats.binom.isf(1e-12, size, high)) + 1
    top_b = int(stats.binom.isf(1e-12, size, high + BLOWUP_MARGIN)) + 1
    cs = np.arange(top_c + 1)
    table = _score(np.arange(top_b + 1)[None, :], cs[:, None], size)
    # The statistic rises in ``b``, so each tail is a cut of ``b`` at every ``c``.
    at_most = (table <= observed + 1e-9).sum(axis=1) - 1
    at_least = (table < observed - 1e-9).sum(axis=1)
    for p12 in grid:
        mass = stats.binom.pmf(cs, size, p12)
        share = (p12 + BLOWUP_MARGIN) / (1.0 - p12)
        below = max(below, float(mass @ stats.binom.cdf(at_most, size - cs, share)))
        above = max(above, float(mass @ stats.binom.sf(at_least - 1, size - cs, share)))
    return min(1.0, below + error), min(1.0, above + error)


def blowup_counts(draws: Draws, folds: int) -> tuple[int, int, int]:
    """``(b, c, size)`` over estimands: a draw blows up when any estimand has ``|z| > 5``.

    It reads split 0 of both fits, over the draws where both report every estimand.
    """
    one, ten = draws.z[folds][:, 0], draws.z[10][:, 0]
    ok = np.isfinite(one).all(axis=1) & np.isfinite(ten).all(axis=1)
    weights = ok.astype(int) if draws.counts is None else ok * draws.counts
    with np.errstate(invalid="ignore"):
        first, second = ((np.abs(v) > BLOWUP_Z).any(axis=1) for v in (one, ten))
    return (
        int(weights @ (first & ~second)),
        int(weights @ (second & ~first)),
        int(weights.sum()),
    )


def blowup_verdict(draws: Draws, folds: int, level: float) -> Verdict:
    """The ``blowup`` gate."""
    passes, fails = blowup_p_values(*blowup_counts(draws, folds))
    return "pass" if passes <= level else "defect" if fails <= level else "undetermined"


@dataclass(frozen=True)
class Look:
    """One look at one cell: each gate's verdict by ``(gate, folds)`` and the clause."""

    gates: Mapping[tuple[str, int], Verdict]
    clause: Clause | None
    numbers: Mapping[str, Any] = field(default_factory=dict)


def read_look(
    draws: Draws,
    level: float,
    seeds: Sequence[int],
    *,
    due: bool = False,
    sampler: Sampler = bootstrap,
    resamples: int = RESAMPLES,
) -> Look:
    """Read every K gate of one cell on ``draws`` at one-sided ``level``.

    ``due`` reads the coverage clause also when this look finds no two-fold ``excess`` or
    ``shift`` defect, because an earlier look did and its verdict stands.
    """
    gates: dict[tuple[str, int], Verdict] = {}
    clause: Clause | None = None
    numbers: dict[str, Any] = {"draws": draws.size, "level": level}
    for folds in (k for k in (2, 5) if k in draws.psi):
        point, sampled = _paired(draws, folds, 10, sampler, resamples, [*seeds, folds])
        gates["excess", folds] = excess_verdict(point.log_ratio, sampled.log_ratio, level)
        gates["blowup", folds] = blowup_verdict(draws, folds, level)
        gates["shift", folds] = shift_verdict(point.shift, sampled.shift, level)
        numbers[f"k{folds}"] = {
            "excess": np.expm1(point.log_ratio).tolist(),
            "excess_log_se": sampled.log_ratio.std(axis=0, ddof=1).tolist(),
            "excess_upper": float(
                np.expm1(np.quantile(sampled.log_ratio.max(axis=-1), 1.0 - level))
            ),
            "shift": point.shift.tolist(),
            "shift_se": sampled.shift.std(axis=0, ddof=1).tolist(),
            "coverage_difference": point.loss.tolist(),
            "coverage_difference_se": sampled.loss.std(axis=0, ddof=1).tolist(),
            "coverage": point.coverage.tolist(),
            "blowup": blowup_counts(draws, folds),
        }
        if folds == 2 and (due or "defect" in (gates["excess", 2], gates["shift", 2])):
            bounds = clause_bounds(sampled.loss, sampled.coverage, level)
            numbers["k2"]["clause_bounds"] = bounds
            clause = clause_of(bounds)
    return Look(gates, clause, numbers)


def clause_due(look: Look) -> bool:
    """Whether the look found a two-fold ``excess`` or ``shift`` defect."""
    return "defect" in (look.gates.get(("excess", 2)), look.gates.get(("shift", 2)))


def keep_first(first: Look, last: Look) -> Look:
    """The cell's state after both looks: a verdict of the first look stands.

    ``last`` is read with ``due=clause_due(first)``.  A last look without two-fold fits has no
    clause, so the first one stands.
    """
    gates = {
        key: first.gates.get(key, "undetermined")
        if first.gates.get(key, "undetermined") != "undetermined"
        else last.gates.get(key, "undetermined")
        for key in {**first.gates, **last.gates}
    }
    stands = first.clause in ("covers", "under_covers") or last.clause is None
    return Look(gates, first.clause if stands else last.clause, last.numbers)


def settled(look: Look, *, folds: Sequence[int] = (2, 5)) -> bool:
    """Whether a cell stops: every gate of ``folds`` has a verdict, and the clause if it is due."""
    if any(look.gates.get((gate, k), "undetermined") == "undetermined"
           for gate in GATES for k in folds):  # fmt: skip
        return False
    return 2 not in folds or not clause_due(look) or look.clause in ("covers", "under_covers")


# ------------------------------------------------------------ calibration and side checks


@dataclass(frozen=True)
class Interval99:
    """The SE ratio and coverage of one estimand at one fold count, with 99% intervals."""

    ratio: float
    ratio_low: float
    ratio_high: float
    coverage: float
    coverage_low: float
    coverage_high: float


def calibration(
    draws: Draws,
    folds: int,
    seeds: Sequence[int],
    *,
    sampler: Sampler = bootstrap,
    resamples: int = RESAMPLES,
) -> list[Interval99]:
    """Mean SE over the error's SD, and shipped coverage, per estimand over the reporting fits."""
    reported = np.isfinite(draws.se[folds]) & np.isfinite(draws.psi[folds])
    some = reported.any(axis=1)
    error = draws.psi[folds] - draws.truth
    parts = [
        np.where(some, _split_mean(v, reported), 0.0)
        for v in (draws.se[folds], error, error**2, draws.covered[folds])
    ]
    features = np.concatenate([some.astype(float), *parts], axis=1)
    width = len(draws.truth)

    def statistics(means: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        share, se, e, s, c = (means[..., i * width : (i + 1) * width] for i in range(5))
        return (se / share) / np.sqrt(s / share - (e / share) ** 2), c / share

    weights = np.ones(len(features)) if draws.counts is None else draws.counts
    ratio, coverage = statistics(weights @ features / weights.sum())
    rng = np.random.default_rng([*seeds, 100 + folds])
    ratios, coverages = statistics(sampler(features, draws.counts, resamples, rng))
    tail = (1.0 - CALIBRATION_LEVEL) / 2.0
    bounds = [np.quantile(v, [tail, 1.0 - tail], axis=0) for v in (ratios, coverages)]
    return [
        Interval99(*(float(v) for v in (ratio[j], *bounds[0][:, j], coverage[j], *bounds[1][:, j])))
        for j in range(width)
    ]


def calibration_reading(
    interval: Interval99, *, ten_folds: Calibration | None = None
) -> Calibration:
    """The first line that holds of the plan's calibration table.

    Parameters
    ----------
    interval : Interval99
        The estimand's intervals at one fold count.
    ten_folds : str or None, default None
        The same estimand's reading at ten folds, for a reading at two or five folds.  ``None``
        reads ten folds itself.
    """
    covers = interval.coverage_low >= COVERAGE_FLOOR
    low, high = interval.ratio_low, interval.ratio_high
    if covers and low >= RATIO_BAND[0] and high <= RATIO_BAND[1]:
        return "calibrated"
    if covers and high > RATIO_BAND[1]:
        return "over_conservative"
    if ten_folds in ("calibrated", "over_conservative"):
        return "k_effect"
    return "n_defect"


def worst(readings: Sequence[Calibration]) -> Calibration:
    """The worst of several calibration readings, in :data:`CALIBRATION_ORDER`."""
    return max(readings, key=CALIBRATION_ORDER.index)


def withheld(draws: Draws, folds: int) -> tuple[float, bool]:
    """The largest share of fits without a standard error, and whether it exceeds 1%.

    It exceeds when the one-sided 99% lower bound of some estimand's share, clustered by draw, is
    above :data:`WITHHELD_SHARE`.  A failed fit counts as withheld.
    """
    missing = (~np.isfinite(draws.se[folds])).mean(axis=1)
    weights = np.ones(len(missing)) if draws.counts is None else draws.counts
    size = weights.sum()
    share = weights @ missing / size
    spread = np.sqrt(weights @ (missing - share) ** 2 / size / size)
    return float(share.max()), bool((share - stats.norm.isf(0.01) * spread > WITHHELD_SHARE).any())


def fold_ordering(
    draws: Draws,
    seeds: Sequence[int],
    *,
    sampler: Sampler = bootstrap,
    resamples: int = RESAMPLES,
) -> dict[str, list[float]]:
    """The bounds that :func:`ordering_reversed` reads, one per estimand.

    One-sided at :data:`ORDERING_LEVEL`, split over both hypotheses and every estimand:
    ``five_over_two`` is the lower bound of the log variance ratio of ``z`` at five folds over two,
    and ``five_over_ten`` the upper bound at five folds over ten.
    """
    critical = stats.norm.isf(ORDERING_LEVEL / (2 * len(draws.truth)))
    out: dict[str, list[float]] = {}
    if 2 in draws.psi:
        point, sampled = _paired(draws, 5, 2, sampler, resamples, [*seeds, 52])
        spread = sampled.log_ratio.std(axis=0, ddof=1)
        out["five_over_two"] = (point.log_ratio - critical * spread).tolist()
    point, sampled = _paired(draws, 5, 10, sampler, resamples, [*seeds, 50])
    spread = sampled.log_ratio.std(axis=0, ddof=1)
    out["five_over_ten"] = (point.log_ratio + critical * spread).tolist()
    return out


def ordering_reversed(bounds: Mapping[str, Sequence[float]]) -> bool:
    """Whether more folds did worse, so that "at least K folds" is no licence.

    The five-fold variance of ``z`` exceeds the two-fold one, or the ten-fold variance exceeds the
    five-fold one by more than :data:`EXCESS_MARGIN`.
    """
    return any(bound > 0.0 for bound in bounds.get("five_over_two", ())) or any(
        bound < math.log1p(-EXCESS_MARGIN) for bound in bounds["five_over_ten"]
    )


def ordering_rejects(
    draws: Draws,
    seeds: Sequence[int],
    *,
    sampler: Sampler = bootstrap,
    resamples: int = RESAMPLES,
) -> bool:
    """:func:`ordering_reversed` of :func:`fold_ordering`."""
    return ordering_reversed(fold_ordering(draws, seeds, sampler=sampler, resamples=resamples))


# -------------------------------------------------------------------------------- outcome


@dataclass(frozen=True)
class CellState:
    """What one deciding cell returned.

    Parameters
    ----------
    gates : mapping
        The verdict of every ``(gate, folds)`` after the cell's last look.
    clause : str or None
        The coverage clause, or ``None`` when no two-fold ``excess`` or ``shift`` defect needed it.
    withheld : frozenset of int
        The fold counts whose share of fits without a standard error exceeds 1%.
    calibration : str
        The worst calibration reading of the cell.
    reversed_folds : bool
        Whether :func:`ordering_rejects`.
    """

    gates: Mapping[tuple[str, int], Verdict]
    clause: Clause | None = None
    withheld: frozenset[int] = frozenset()
    calibration: Calibration = "calibrated"
    reversed_folds: bool = False

    def verdicts(self, folds: int) -> dict[str, Verdict]:
        """The gates at ``folds``: a withheld share turns a pass into undetermined."""
        unread = bool(self.withheld & {folds, 10})
        found = {gate: self.gates.get((gate, folds), "undetermined") for gate in GATES}
        return {
            gate: "undetermined" if unread and verdict == "pass" else verdict
            for gate, verdict in found.items()
        }


Line = Literal[
    "design_bug", "k_defect", "not_shown_to_cover", "k_sensitivity", "undetermined", "no_k_defect"
]


@dataclass(frozen=True)
class Outcome:
    """The outcome of one estimator.

    Parameters
    ----------
    two_folds : str
        The first line of the plan's table that holds.
    five_folds : str
        The five-fold reading: whether a refusal's message may name five folds.
    calibration : str
        The worst calibration reading of its cells.
    extends : str or None
        On ``"no_k_defect"``, ``"at_least_2"`` or ``"measured_counts"``; ``None`` otherwise.
    claims_n500 : bool
        Whether an extended row claims n = 500 rather than its own registered sample size.
    """

    two_folds: Line
    five_folds: Verdict
    calibration: Calibration
    extends: Literal["at_least_2", "measured_counts"] | None
    claims_n500: bool


def _all(verdicts: Sequence[Verdict]) -> Verdict:
    if "defect" in verdicts:
        return "defect"
    return "undetermined" if "undetermined" in verdicts else "pass"


def outcome(cells: Sequence[CellState], *, design_bug: bool = False) -> Outcome:
    """The plan's outcome table: the first line that holds over an estimator's cells."""
    five = _all([v for cell in cells for v in cell.verdicts(5).values()])
    reading = worst([cell.calibration for cell in cells])
    two = [cell.verdicts(2) for cell in cells]
    lost = [cell for cell, v in zip(cells, two, strict=True)
            if "defect" in (v["excess"], v["shift"])]  # fmt: skip
    line: Line
    if design_bug:
        line = "design_bug"
    elif any(v["blowup"] == "defect" for v in two) or any(
        cell.clause == "under_covers" for cell in lost
    ):
        line = "k_defect"
    elif any(cell.clause != "covers" for cell in lost):
        line = "not_shown_to_cover"
    elif lost:
        line = "k_sensitivity"
    elif five != "pass" or any(v != "pass" for found in two for v in found.values()):
        line = "undetermined"
    else:
        line = "no_k_defect"
    extends: Literal["at_least_2", "measured_counts"] | None = None
    if line == "no_k_defect":
        reversal = any(cell.reversed_folds for cell in cells)
        extends = "measured_counts" if reversal else "at_least_2"
    return Outcome(
        line,
        five,
        reading,
        extends,
        extends is not None and reading == "calibrated",
    )


# ------------------------------------------------------------------------------- controls


@dataclass(frozen=True)
class Control:
    """One control: the cell it reads, the change it makes and the verdict it must return.

    Parameters
    ----------
    cell : str
        A member of :data:`~tests.studies.two_fold_laws.CELLS`.
    gate : str
        The gate it must move, or ``"all"`` for the three gates of an A/A pair.
    expected : str
        The declared verdict.
    draws : int
        The draws it reads, from the control stream of its cell.
    excess : float, default 0.0
        The variance the five pseudo-splits add, as a share of ``Var(z_10)``.
    inflated : float, default 0.0
        The share of pseudo-splits whose standard error is multiplied by 30.
    moved : float, default 0.0
        The share of pseudo-splits moved by eight standard errors.
    shift : float, default 0.0
        Standard errors added to every pseudo-split.
    """

    cell: str
    gate: str
    expected: Verdict
    draws: int
    excess: float = 0.0
    inflated: float = 0.0
    moved: float = 0.0
    shift: float = 0.0


_CONTROL_CELLS = ("tmle:cs", "ltmle:cs", "sdr:cs", "ipsi:cs", "blip:cs", "tmle:ad")


def _control_draws(cell: str) -> int:
    return 6_000 if cell == "tmle:ad" else 14_000


CONTROLS: dict[str, Control] = {
    **{f"aa {c}": Control(c, "all", "pass", _control_draws(c)) for c in _CONTROL_CELLS},
    **{
        f"excess {c}": Control(c, "excess", "defect", _control_draws(c), excess=0.08)
        for c in _CONTROL_CELLS
    },
    **{
        f"exploding SE {c}": Control(c, "excess", "defect", 14_000, excess=0.10, inflated=0.002)
        for c in ("ipsi:cs", "tmle:cs")
    },
    "real two folds sdr:present": Control("sdr:present", "excess", "defect", 14_000),
    "blow-up tmle:cs": Control("tmle:cs", "blowup", "defect", 14_000, moved=0.02),
    **{
        f"shift {c}": Control(c, "shift", "defect", 14_000, shift=0.15)
        for c in ("tmle:cs", "ltmle:cs")
    },
}


def controls_of(number: int) -> dict[str, Control]:
    """The controls of round ``number``: in round 2, those whose cell it draws."""
    return {k: c for k, c in CONTROLS.items() if number == 1 or c.cell in ROUND_TWO}


def deviation_pool(pilot: Draws) -> np.ndarray:
    """``(vectors, estimands)``: the pilot's two-fold split deviations, scaled to variance 1.

    A vector is one split's estimate less its draw's split mean, whole across estimands.
    """
    psi = pilot.psi[2][np.isfinite(pilot.psi[2]).all(axis=(1, 2))]
    splits = psi.shape[1]
    centred = (psi - psi.mean(axis=1, keepdims=True)) * math.sqrt(splits / (splits - 1))
    pool = centred.reshape(-1, psi.shape[2])
    return np.asarray(pool / np.sqrt((pool**2).mean(axis=0)))


def pseudo_splits(
    control: Control, pair: Draws, pool: np.ndarray, rng: np.random.Generator
) -> Draws:
    """A control's draws: five pseudo two-fold fits built from the second ten-fold fit.

    ``pair`` holds two ten-fold splits.  Split 0 stays the reference.  Split 1, with its own
    standard error, is what the control perturbs, so its noise against split 0 is that of two real
    fits.  An A/A control perturbs nothing and reads split 1 itself.
    """
    psi, se, covered = (part[10] for part in (pair.psi, pair.se, pair.covered))
    base, scale = psi[:, 1:2], se[:, 1:2]
    reference = tuple({10: part[:, :1]} for part in (psi, se, covered))
    if control.expected == "pass":
        made = (base, scale)
    else:
        shape = (len(psi), 5)
        spread = np.nanvar(pair.z[10][:, 0], axis=0)
        noise = pool[rng.integers(len(pool), size=shape)] * np.sqrt(control.excess * spread)
        moved = 8.0 * (rng.random(shape) < control.moved)
        new_psi = base + scale * (noise + moved[..., None] + control.shift)
        new_se = (
            np.broadcast_to(scale, new_psi.shape)
            * np.where(rng.random(shape) < control.inflated, 30.0, 1.0)[..., None]
        )
        made = (new_psi, new_se)
    inside = np.abs(made[0] - pair.truth) <= stats.norm.ppf(0.975) * made[1]
    for part, value in zip(reference, (*made, np.where(np.isfinite(made[1]), inside, np.nan)),
                           strict=True):  # fmt: skip
        part[2] = value
    return Draws(pair.truth, reference[0], reference[1], reference[2])


def control_verdicts(control: Control, look: Look) -> dict[str, Verdict]:
    """The gates that a control reads, from its look at :data:`CONTROL_LEVEL`."""
    names = GATES if control.gate == "all" else (control.gate,)
    return {gate: look.gates[gate, 2] for gate in names}


def read_control(
    control: Control,
    draws: Draws,
    seeds: Sequence[int],
    *,
    sampler: Sampler = bootstrap,
    resamples: int = RESAMPLES,
) -> dict[str, Verdict]:
    """:func:`control_verdicts` of the control's look."""
    look = read_look(draws, CONTROL_LEVEL, seeds, sampler=sampler, resamples=resamples)
    return control_verdicts(control, look)


# -------------------------------------------------------------------------- descriptives


def describe(draws: Draws, folds: int, oracle: np.ndarray | None = None) -> dict[str, Any]:
    """The reported-only numbers of one fold count.

    ``split_variance`` is the variance between a draw's splits over the mean squared SE (two folds
    only), ``bias`` the mean of the error less the exact curve's mean, and ``remainder_sd`` that
    difference's SD, both over the mean SE.
    """
    psi, se = draws.psi[folds], draws.se[folds]
    error = psi - draws.truth
    out: dict[str, Any] = {
        "mean_se": np.nanmean(se, axis=(0, 1)).tolist(),
        "median_se": np.nanmedian(se, axis=(0, 1)).tolist(),
        "error_sd": np.nanstd(error, axis=(0, 1), ddof=1).tolist(),
        "error_variance_over_mean_se2": (
            np.nanvar(error, axis=(0, 1)) / np.nanmean(se**2, axis=(0, 1))
        ).tolist(),
    }
    if psi.shape[1] > 1:
        between = np.nanvar(psi, axis=1, ddof=1)
        out["split_variance"] = (
            np.nanmean(between, axis=0) / np.nanmean(se**2, axis=(0, 1))
        ).tolist()
        out["split_variance_median"] = (
            np.nanmedian(between, axis=0) / np.nanmedian(se**2, axis=(0, 1))
        ).tolist()
    if oracle is not None:
        remainder = error - oracle[:, None, :]
        scale = np.nanmean(se, axis=(0, 1))
        out["bias"] = (np.nanmean(remainder, axis=(0, 1)) / scale).tolist()
        out["bias_se"] = (
            np.nanstd(np.nanmean(remainder, axis=1), axis=0, ddof=1) / math.sqrt(len(psi)) / scale
        ).tolist()
        out["remainder_sd"] = (np.nanstd(remainder, axis=(0, 1), ddof=1) / scale).tolist()
    return out
