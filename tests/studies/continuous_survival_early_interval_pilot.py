"""The pilot of the ``continuous-survival-early-interval`` study, on its own seed stream.

It draws no declared sample: draw ``r`` of cell ``c`` takes ``stream_seed(STUDY, "pilot", c, r)``,
a stream no declared cell reads.  Each draw is one fit of the cell's declared configuration
(:func:`tests.studies.continuous_survival_early_interval.engine`), and the driver writes one row
per fit and target (all 51: risks, differences, ratios and restricted means at the three times)
to ``continuous_survival_early_interval_pilot.parquet`` beside this module, in the long form of
the record's ``interval-rows.csv.gz``, or one row with the error class when the fit raised.

The committed rows give these readings of X6 plan-a2 rev 5, sections 4.2 and 4.4, which the
regeneration script checks against the declaration before a declared run
(``regenerate.pilot_refusals``).  Every reading uses each cell's first 1,000 draws:

* **the comparator's factor** (:func:`comparator_factor`): the mean :math:`t_\\nu / z` over the
  benefit family, every gated cell's risks and differences at all three times;
* **the harm control** (:func:`harm_control`): the gated later risk or difference whose shipped
  coverage is nearest 0.95, and the factor on the t's critical value that puts the pilot's
  coverage there at 0.995;
* **the powers at a count** (:func:`powers`), from :data:`PSEUDO_RUNS` pseudo-runs of the count
  resampled from the pilot on one seed (:func:`pseudo_runs`): each clause of the rule (the two
  benefit clauses and "the t beats the placebo", read on the debiased mean squared deviation) at
  its declared gain (:data:`DECLARED_GAIN`) with the pseudo-runs' spread, the three and the
  later-row harm clause jointly on the same pseudo-runs; the harm and functionals margins on
  :math:`E` at the pilot's effect (the functionals also at a true excess of 0, the plan's sizing
  reading); the harm-row clause on the same pseudo-runs at the pilot's coverages (the union
  bound at each row's 90% upper coverage is reported, not used: holding all 72 rows at their
  upper bounds at once, it falls to 0 at large counts, a change declared after the pilot showed
  it and before any primary fit); the coverage control
  and the harm control by exact binomial laws at the pilot's 90% bounds on their coverages.
  ``ships`` is the probability that a t with the declared gains ships; ``void`` one minus the
  product of the controls' powers; each clause's detectable gain at power 0.90 and its power at
  the pilot's own effect are reported;
* **the count** (:func:`primary_count`): the smallest multiple of 400 from 1,200 at which the
  shared primary rule holds on the 48 gated rows, the 24 first-quartile calibration rows pass
  together with 0.95 at SE ratio 1 and coverage 0.95 with each row's SE-ratio spread read from
  the pilot (:func:`share_floor_count`), ``ships`` reaches 0.90 and each control 0.975 (so the run
  is void with probability at most about 0.05); the functionals clause at a true excess of 0
  sizes the count too, unless it cannot reach 0.90 by the cap, and then ratios and restricted
  means keep the normal reference
  (:data:`~tests.studies.continuous_survival_early_interval.FUNCTIONAL_POWER_OK`);
* **the failure shares** (:func:`failure_refusals`): a gated cell whose pilot predicts, with
  posterior predictive probability above 0.10, more lost fits than the failure accounting allows
  is diagnosed before the declaration.

Run it as ``python -m tests.studies.continuous_survival_early_interval_pilot --jobs N [--cells c
...]``.  It writes the file after every block of :data:`BLOCK` draws, so ``--resume`` continues
each cell from its first draw the file does not hold, on the same streams.
"""

from __future__ import annotations

import argparse
import time
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import binom, norm

from cleverly.utils.parallel import map_parallel
from cleverly.utils.quantiles import beta_quantile
from tests.studies import continuous_survival_early_interval as study
from tests.studies import continuous_survival_early_interval_law as laws
from tests.studies import continuous_survival_early_interval_readings as readings
from tests.studies import repeated_sizing as sizing
from tests.studies.continuous_survival_variance_pilot import predicted_exceedance
from tests.studies.evidence.failures import allowance
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.seeds import stream_seed

OUTPUT = Path(__file__).with_name("continuous_survival_early_interval_pilot.parquet")
DRAWS = study.PILOT_REPLICATES
BLOCK = 100
#: The bootstrap draws of the pilot's effects, and the power each clause and control must reach.
PILOT_BOOTSTRAP = 2_000
POWER = 0.90
CONTROL_POWER = 0.975
#: The coverage the harm control's factor puts on its row, and the one-sided level of the
#: pilot's bound its power is read at.
HARM_CONTROL_COVERAGE = 0.995
BOUND_LEVEL = 0.90
#: See :data:`tests.studies.continuous_survival_variance_pilot.FAILURE_EXCEEDANCE`.
FAILURE_EXCEEDANCE = 0.10
Z995 = float(norm.ppf(0.995))


def pilot_seed(cell: str, replicate: int) -> int:
    """The seed of pilot draw ``replicate`` of ``cell``."""
    return stream_seed(study.STUDY, "pilot", cell, replicate)


def _one(cell: str, replicate: int) -> list[dict[str, Any]]:
    name, n = study.CELLS[cell]
    truth = laws.all_truths(name)
    frame = laws.LAWS[name].sample(n, pilot_seed(cell, replicate))
    head = {"scenario": cell, "replicate": replicate, "n": n}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            start = time.perf_counter()
            result = study.fit(frame, cell)
            seconds = time.perf_counter() - start
    except Exception as error:  # a raise is a pilot finding, recorded with its class
        return [{**head, "refusal": type(error).__name__}]
    initial = result.initial_estimates
    rows = []
    for estimand, value in truth.items():
        estimate = result[estimand]
        values = study.target_readings(estimate, float(value))
        rows.append(
            {
                **head,
                "estimand": estimand,
                "truth": float(value),
                "estimate": float(estimate.psi),
                "std_error": float(estimate.std_error),
                **values,
                "initial_estimate": float(initial.get(estimand, np.nan)),
                "refusal": "",
                "seconds": seconds,
            }
        )
    return rows


def run(
    n_jobs: int, cells: Sequence[str], *, draws: int = DRAWS, resume: bool = False
) -> pd.DataFrame:
    """Run each cell's draws up to ``draws``, writing the file after every block."""
    frame = pd.read_parquet(OUTPUT) if resume and OUTPUT.exists() else pd.DataFrame()
    for cell in cells:
        held = frame.loc[frame["scenario"] == cell] if not frame.empty else frame
        first = int(held["replicate"].max()) + 1 if not held.empty else 0
        if not held.empty and set(held["replicate"].astype(int)) != set(range(first)):
            raise SystemExit(f"{OUTPUT.name} does not hold draws 0 to {first - 1} of {cell}")
        for start in range(first, draws, BLOCK):
            keys = [(cell, r) for r in range(start, min(start + BLOCK, draws))]
            outcomes = map_parallel(_one, keys, n_jobs=n_jobs)
            block = pd.DataFrame([row for rows in outcomes for row in rows])
            frame = pd.concat([frame, block], ignore_index=True)
            frame.to_parquet(OUTPUT, index=False)
            print(f"{cell}: {min(start + BLOCK, draws)} of {draws} draws written", flush=True)
    return frame


# -------------------------------------------------------------------------- readings


def read() -> pd.DataFrame:
    """The committed pilot rows, or an empty frame before the pilot is committed."""
    return pd.read_parquet(OUTPUT) if OUTPUT.exists() else pd.DataFrame()


def long_rows(rows: pd.DataFrame) -> pd.DataFrame:
    """The kept fits' rows of each cell's first 1,000 draws, annotated as the record's are."""
    kept = rows.loc[
        rows["refusal"].fillna("").eq("") & (rows["replicate"] < study.PILOT_REPLICATES)
    ]
    columns = [
        "scenario",
        "replicate",
        "estimand",
        "truth",
        "estimate",
        "std_error",
        "initial_estimate",
    ]
    return readings.annotate(kept.loc[:, [*columns, *study.TARGET_FIELDS]].reset_index(drop=True))


def comparator_factor(long: pd.DataFrame) -> float:
    """The mean :math:`t_\\nu / z` over the benefit family."""
    family = long.loc[readings.benefit_family(long)]
    return float(np.mean(readings.t_quantile(family["curve_df"].to_numpy())) / study.Z)


def harm_control(long: pd.DataFrame) -> dict[str, Any]:
    """The harm control's row and factor, and the pilot's coverages it is read at.

    The row is the gated later risk or difference whose shipped pilot coverage is nearest 0.95
    (not the highest, whose shipped coverage may itself near 0.98 and make the control's power
    fall with the count); the factor is the 0.995 quantile of :math:`|z| / t_\\nu` there, so
    the t times it covers 0.995 of the pilot's fits.
    """
    family = long.loc[readings.benefit_family(long) & (long["time_index"] > 0)]
    hits = np.abs(family["statistic"].to_numpy()) <= study.Z
    coverage = (
        pd.Series(hits, index=family.index).groupby([family["scenario"], family["estimand"]]).mean()
    )
    cell, name = (coverage - readings.TARGET).abs().idxmin()
    row = family.loc[(family["scenario"] == cell) & (family["estimand"] == name)]
    ratio = np.abs(row["statistic"].to_numpy()) / readings.t_quantile(row["curve_df"].to_numpy())
    factor = float(np.quantile(ratio, HARM_CONTROL_COVERAGE, method="higher"))
    return {
        "row": (str(cell), str(name)),
        "factor": factor,
        "fits": len(row),
        "control_hits": int(np.sum(ratio <= factor)),
        "shipped_hits": int(np.sum(np.abs(row["statistic"].to_numpy()) <= study.Z)),
    }


def _lower(hits: int, fits: int) -> float:
    """The one-sided :data:`BOUND_LEVEL` Clopper-Pearson lower bound."""
    return float(beta_quantile(1.0 - BOUND_LEVEL, hits, fits - hits + 1)) if hits else 0.0


def _upper(hits: int, fits: int) -> float:
    """The one-sided :data:`BOUND_LEVEL` Clopper-Pearson upper bound."""
    return float(beta_quantile(BOUND_LEVEL, hits + 1, fits - hits)) if hits < fits else 1.0


def _fires(count: int, replicates: int) -> bool:
    return clopper_pearson(count, replicates, confidence_level=readings.LEVEL).low > 0.98


def harm_control_power(control: dict[str, Any], replicates: int) -> float:
    """A lower bound on the probability that the harm control fires its row at ``replicates``.

    The control fires when its coverage interval lies wholly above 0.98 while the shipped
    interval's does not; with the shipped interval inside the control's,
    :math:`P(\\text{fires}) \\ge P(\\text{control above}) - P(\\text{shipped above})`, each read
    at the pilot's one-sided 90% bound that makes it least favourable.
    """
    threshold = next(k for k in range(replicates + 1) if _fires(k, replicates))
    p_control = _lower(control["control_hits"], control["fits"])
    p_shipped = _upper(control["shipped_hits"], control["fits"])
    above = float(binom.sf(threshold - 1, replicates, p_control))
    shipped = float(binom.sf(threshold - 1, replicates, p_shipped))
    return max(above - shipped, 0.0)


def coverage_control_power(long: pd.DataFrame, replicates: int) -> float:
    """The probability that the t at 0.70 times the SE fails the coverage clause at both rows.

    Each row's coverage is read at the pilot's one-sided 90% upper bound (nearer passing), and
    the two rows' cells are independent.
    """
    z = np.abs(long["statistic"].to_numpy())
    q = readings.t_quantile(long["curve_df"].to_numpy())
    low, high = study.MARGINS.calibration_coverage
    power = 1.0
    for cell, name in readings.COVERAGE_CONTROL_ROWS:
        at = ((long["scenario"] == cell) & (long["estimand"] == name)).to_numpy()
        hits = int(np.sum(z[at] / readings.SHRUNKEN_SE_FACTOR <= q[at]))
        p = _upper(hits, int(at.sum()))
        passing = 0.0
        for k in range(replicates + 1):
            interval = clopper_pearson(k, replicates, confidence_level=readings.LEVEL)
            if interval.low >= low and interval.high <= high:
                passing += float(binom.pmf(k, replicates, p))
        power *= 1.0 - passing
    return power


#: The clauses of the rule that need a gain above 0, and the margin clauses read on :math:`E`.
RULE_CLAUSES = ("benefit_comparator", "benefit_shipped", "placebo_beaten")
EXCESS_CLAUSES = ("harm_later", "functionals_excess")
#: The gain each rule clause is sized to detect, in :math:`D` (the debiased mean squared
#: deviation, :func:`~tests.studies.continuous_survival_early_interval_readings.msd`), declared
#: before the pilot: the one-sided 90% lower bound of the same contrast on the fits that chose the
#: candidate (``continuous-survival-variance`` V1, V3 to V5, about 6,000 fits each; points
#: 2.9e-5, 3.0e-5 and 1.6e-4; their 99% bounds, 1.6e-5, 1.8e-5 and 1.0e-4, need more than the
#: cap).  The pilot gives the spread, not the gain: sizing at the pilot's own bound would
#: undersize whenever that bound exceeds the true gain.
DECLARED_GAIN = {
    "benefit_comparator": 2.3e-5,
    "placebo_beaten": 2.4e-5,
    "benefit_shipped": 1.3e-4,
}
#: Pseudo-runs per count, on one seed for every count and clause (common random numbers).
PSEUDO_RUNS = 2_000
#: The smallest count the ladder reads: a primary is at least 1,000 fits per cell.
LADDER_START = 1_200


def declared_values(long: pd.DataFrame) -> dict[str, Any]:
    """The pilot's comparator factor and harm control, as the readings take them."""
    control = harm_control(long)
    return {
        "comparator_factor": comparator_factor(long),
        "harm_row": control["row"],
        "harm_factor": control["factor"],
    }


def _columns(long: pd.DataFrame, family: pd.Series) -> pd.DataFrame:
    """The family's rows in the column order of
    :func:`~tests.studies.continuous_survival_early_interval_readings.family_draws`."""
    chosen = long.loc[family, ["scenario", "estimand", "time_index"]].drop_duplicates()
    return chosen.sort_values(["scenario", "estimand"], ignore_index=True)


def _masked(statistic: Any, mask: np.ndarray) -> Any:
    return lambda c: statistic({k: v[:, mask] for k, v in c.items()})


def _harm_row_fires(c: dict[str, np.ndarray]) -> np.ndarray:
    """1 where some row's t coverage interval lies wholly above 0.98 while the shipped one's does
    not, read with each row's Clopper-Pearson 99% lower bound at its count."""
    fits = c[readings.FITS]

    def low(variant: str) -> np.ndarray:
        hits = np.rint(c[variant] * fits)
        with np.errstate(invalid="ignore"):
            bound = beta_quantile((1.0 - readings.LEVEL) / 2.0, hits, fits - hits + 1.0)
        return np.where(hits > 0, bound, 0.0)

    fires = (low("t") > readings.HARM_COVERAGE) & ~(low("shipped") > readings.HARM_COVERAGE)
    return fires.any(axis=1).astype(float)


def pseudo_runs(long: pd.DataFrame, replicates: int) -> dict[str, np.ndarray]:
    """Draws of every clause statistic over :data:`PSEUDO_RUNS` pseudo-runs of ``replicates``
    fits per cell, resampled from the pilot.

    Every family draws on the same seed, so the cells' resampled fits are the same in each and
    the clauses are read jointly.  The first-quartile clause reads the benefit family's
    first-quartile columns; the rule's draws are centred on the pilot's point.
    """
    declared = declared_values(long)
    families = readings._families(long)
    benefit = _columns(long, families["benefit"])
    first = (benefit["time_index"] == 0).to_numpy()
    seed = readings._seed(300)
    statistics = {
        clause: readings.clause_statistic(clause)
        for clause in ("benefit_comparator", "placebo_beaten")
    }
    statistics["benefit_shipped"] = _masked(readings.clause_statistic("benefit_shipped"), first)
    point = readings.family_point(long, families["benefit"], statistics, declared)
    out = readings.family_draws(
        long,
        families["benefit"],
        statistics,
        replicates=PSEUDO_RUNS,
        seed=seed,
        sample_size=replicates,
        declared=declared,
    )
    # A pseudo-run of D centres on the pilot's plug-in, not its debiased point; the rule's
    # clauses are read about the point (the margin clauses keep E's level at the count).
    out = {clause: draws - draws.mean() + point[clause] for clause, draws in out.items()}
    out.update(
        readings.family_draws(
            long,
            families["benefit"],
            {"harm_rows": _harm_row_fires},
            replicates=PSEUDO_RUNS,
            seed=seed,
            sample_size=replicates,
            declared=declared,
        )
    )
    for clause, family in (("harm_later", "later"), ("functionals_excess", "functionals")):
        out.update(
            readings.family_draws(
                long,
                families[family],
                {clause: readings.clause_statistic(clause)},
                replicates=PSEUDO_RUNS,
                seed=seed,
                sample_size=replicates,
                declared=declared,
            )
        )
    return out


def run_powers(
    draws: dict[str, np.ndarray], gains: dict[str, float] | None = None
) -> dict[str, float]:
    """The powers at one count, from its pseudo-runs (:func:`pseudo_runs`).

    A rule clause is moved to its declared gain (``gains``, :data:`DECLARED_GAIN` by default) and
    passes a pseudo-run
    when the gain minus :math:`z_{0.995}` of the pseudo-runs' spread is above 0, as the run's
    interval reads it; the three pass jointly on the same pseudo-runs.  A margin clause passes
    when the draw plus :math:`z_{0.995}` spreads is at most the harm excess, at the pilot's own
    effect; the functionals clause also at a true excess of 0, which sizes it.
    """
    z = readings.Z995
    gains = DECLARED_GAIN if gains is None else gains
    passes = {}
    out = {}
    for clause in RULE_CLAUSES:
        x = draws[clause]
        spread = float(np.std(x, ddof=1))
        shifted = gains[clause] + (x - x.mean())
        passes[clause] = shifted - z * spread > 0.0
        out[clause] = float(passes[clause].mean())
        out[f"{clause}_at_pilot"] = float(np.mean(x - z * spread > 0.0))
        out[f"{clause}_detectable"] = float((z + norm.ppf(POWER)) * spread)
        out[f"{clause}_gain"] = float(gains[clause])
    for clause in EXCESS_CLAUSES:
        x = draws[clause]
        spread = float(np.std(x, ddof=1))
        passes[clause] = x + z * spread <= readings.HARM_EXCESS
        out[clause] = float(passes[clause].mean())
    x = draws["functionals_excess"]
    spread = float(np.std(x, ddof=1))
    out["functionals_at_zero"] = float(np.mean(x - x.mean() + z * spread <= readings.HARM_EXCESS))
    joint = np.logical_and.reduce([passes[c] for c in (*RULE_CLAUSES, "harm_later")])
    out["rule_joint"] = float(joint.mean())
    quiet = draws["harm_rows"] == 0.0
    out["harm_rows"] = float(quiet.mean())
    out["ships"] = float((joint & quiet).mean())
    return out


def harm_rows_pass(long: pd.DataFrame, replicates: int) -> float:
    """A lower bound on the chance that no gated risk or difference fires the harm-row clause.

    A row fires only if the t's coverage interval lies wholly above 0.98; at each row's pilot
    90% upper bound on the t's coverage, the union bound over rows gives the lower bound.
    Reported only: it holds all 72 rows at their upper bounds at once, so it falls to 0 at large
    counts on rows whose pilot coverage nears 0.98 (the pseudo-runs read the clause jointly).
    """
    family = long.loc[readings.benefit_family(long)]
    hits = np.abs(family["statistic"].to_numpy()) <= readings.t_quantile(
        family["curve_df"].to_numpy()
    )
    grouped = pd.Series(hits, index=family.index).groupby([family["scenario"], family["estimand"]])
    threshold = next(k for k in range(replicates + 1) if _fires(k, replicates))
    total = 0.0
    for _, group in grouped:
        p = _upper(int(group.sum()), len(group))
        total += float(binom.sf(threshold - 1, replicates, p))
    return max(1.0 - total, 0.0)


def powers(
    long: pd.DataFrame, replicates: int, gains: dict[str, float] | None = None
) -> dict[str, float]:
    """Every power reading at ``replicates`` fits per cell, with the ship and void readings.

    ``ships`` is the joint pass, on the same pseudo-runs, of the rule's clauses at their declared
    gains (``gains`` when given) and of the harm-row clause at the pilot's coverages; the union
    bound at each row's 90% upper coverage (``harm_rows_bound``) is reported; ``void`` is one
    minus the product of the controls' powers.
    """
    out = run_powers(pseudo_runs(long, replicates), gains)
    out["harm_rows_bound"] = harm_rows_pass(long, replicates)
    out["harm_control"] = harm_control_power(harm_control(long), replicates)
    out["coverage_control"] = coverage_control_power(long, replicates)
    out["void"] = 1.0 - out["harm_control"] * out["coverage_control"]
    return out


def primary_rule_count(long: pd.DataFrame) -> int:
    """The shared primary rule's count on the gated cells' twelve later rows each, or 0 when it
    exceeds what the sizing helper reads."""
    covered: dict[str, int] = {}
    groups = []
    hits_all = readings.covered(long)["t"]
    fits = []
    for cell in study.GATED_CELLS:
        names = list(study.ESTIMANDS[cell])
        at = (long["scenario"] == cell) & long["estimand"].isin(names)
        chosen = long.loc[at]
        hits = pd.Series(hits_all[at.to_numpy()], index=chosen.index)
        counts = hits.groupby(chosen["estimand"]).sum()
        covered.update({f"{cell}/{name}": int(counts[name]) for name in names})
        error = chosen.assign(error=chosen["estimate"] - chosen["truth"]).pivot(
            index="replicate", columns="estimand", values="error"
        )[names]
        fits.append(len(error))
        standardized = error / error.std(ddof=1)
        groups.append(
            sizing.PilotGroup(
                standardized.mean().to_numpy(), standardized.cov().to_numpy() / len(error)
            )
        )
    share = sizing.PRIMARY_CLAUSE_SHARE
    try:
        return sizing.primary_replicates(
            study.MARGINS,
            covered,
            min(fits),
            implementations=1,
            coverage_pass=share,
            bias_groups=groups,
            bias_pass=share,
        )
    except ValueError:
        return 0


def _coverage_half(replicates: int, coverage: float = 0.95) -> float:
    """The probability that a row's coverage interval lies inside (0.92, 0.98) at ``coverage``."""
    low, high = study.MARGINS.calibration_coverage
    total = 0.0
    for k in range(replicates + 1):
        interval = clopper_pearson(k, replicates, confidence_level=readings.LEVEL)
        if interval.low >= low and interval.high <= high:
            total += float(binom.pmf(k, replicates, coverage))
    return total


def ratio_spreads(long: pd.DataFrame) -> pd.Series:
    """Each gated first-quartile risk's and difference's SE-ratio bootstrap spread, and fits.

    The mean standard error varies between fits at sparse rows (its coefficient of variation near
    0.3), so the spread is read from the pilot rather than from the normal-estimate formula.
    """
    chosen = long.loc[readings._families(long)["first_quartile"]]
    out = {}
    for (cell, name), group in chosen.groupby(["scenario", "estimand"], sort=True):
        estimate = group["estimate"].to_numpy(dtype=float)
        se = group["std_error"].to_numpy(dtype=float)
        draws = readings.bootstrap(
            {"estimate": estimate, "se": se},
            {"ratio": lambda d: d["se"].mean(axis=1) / d["estimate"].std(axis=1, ddof=1)},
            replicates=PILOT_BOOTSTRAP,
            seed=readings._seed(400, len(out)),
            batch_size=250,
        )["ratio"]
        out[(cell, name)] = (float(np.std(draws, ddof=1)), len(group))
    return pd.Series(out)


def share_floor_count(long: pd.DataFrame) -> int:
    """The smallest multiple of 400 at which the 24 first-quartile rows pass together with 0.95.

    Each row at SE ratio 1 and coverage 0.95: the SE-ratio half passes when its 99% interval,
    of half-width :math:`z_{0.995}` times the row's pilot spread scaled to the count, lies in
    (0.93, 1.07); the coverage half is exact.
    """
    spreads = ratio_spreads(long)
    band = study.MARGINS.calibration_se_ratio[1] - 1.0
    replicates = sizing.BUDGET_STEP
    while replicates <= study.REPLICATE_CAP:
        coverage = _coverage_half(replicates)
        family = 1.0
        for spread, fits in spreads:
            sd = spread * np.sqrt(fits / replicates)
            room = band - Z995 * sd
            family *= (2.0 * norm.cdf(room / sd) - 1.0 if room > 0 else 0.0) * coverage
        if family >= sizing.FAMILY_WISE_PASS:
            return replicates
        replicates += sizing.BUDGET_STEP
    return 0


def primary_count(long: pd.DataFrame) -> tuple[int, bool, pd.DataFrame]:
    """The declared count, whether the functionals clause reaches power 0.90, and the ladder.

    Returns ``(count, functionals_ok, ladder)``: the first count of the ladder (multiples of 400
    from :data:`LADDER_START` to the cap) at which the shared primary rule and the share-floor
    family are met, the rule passes jointly with probability 0.90 by two Monte Carlo standard
    errors (``ships``) and each control
    fires with probability 0.975.  The functionals clause at a true excess of 0 sizes the count
    too unless it cannot reach 0.90 by the cap.  ``count`` is 0 when no count meets them, which
    stops the declaration; ``ladder.attrs["binding"]`` names what failed.  The rule's readings
    rise with the count; a control's power need not, so the first count that meets every
    reading is chosen, not a crossing.
    """
    floor = primary_rule_count(long)
    share = share_floor_count(long)
    records = []
    for replicates in range(LADDER_START, study.REPLICATE_CAP + 1, sizing.BUDGET_STEP):
        records.append({"replicates": replicates, **powers(long, replicates)})
    ladder = pd.DataFrame.from_records(records)
    checks = {
        "the shared primary rule": (floor > 0) & (ladder["replicates"] >= floor),
        "the share-floor family": (share > 0) & (ladder["replicates"] >= share),
        # The joint power is a Monte Carlo reading: it must clear 0.90 by two standard errors.
        "the rule's joint power 0.90": ladder["ships"]
        - 2.0 * np.sqrt(ladder["ships"].clip(0, 1) * (1 - ladder["ships"].clip(0, 1)) / PSEUDO_RUNS)
        >= POWER,
        "the controls' power 0.975": ladder[["harm_control", "coverage_control"]].min(axis=1)
        >= CONTROL_POWER,
    }
    meets = np.logical_and.reduce([np.asarray(v, dtype=bool) for v in checks.values()])
    if not meets.any():
        ladder.attrs["binding"] = (
            "; ".join(name for name, v in checks.items() if not np.asarray(v, dtype=bool).any())
            or "no count meets every reading at once"
        )
        return 0, False, ladder
    count = int(ladder.loc[meets, "replicates"].iloc[0])
    ladder.attrs["binding"] = ""
    reach = ladder.loc[meets & (ladder["functionals_at_zero"] >= POWER), "replicates"]
    if reach.empty:
        return count, False, ladder
    return int(reach.iloc[0]), True, ladder


# ------------------------------------------------------------------------- failures


def failure_refusals(rows: pd.DataFrame, replicates: int) -> list[str]:
    """One refusal per gated cell whose predicted failure bound exceeds 0.10."""
    record = study.STUDY
    # The allowance at the count being checked, not the record's own (pending, 0) count.
    record_bound = float(record.failure_bound.get(record.implementation, 0.0))
    out = []
    for cell in study.GATED_CELLS:
        chosen = rows.loc[rows["scenario"] == cell]
        draws = int(chosen["replicate"].nunique())
        if not draws:
            out.append(f"the pilot holds no draws of {cell}; run its pilot")
            continue
        failed = int(chosen.loc[chosen["refusal"].fillna("").ne(""), "replicate"].nunique())
        probability = predicted_exceedance(
            failed, draws, replicates, allowance(record_bound, replicates)
        )
        if probability > FAILURE_EXCEEDANCE:
            out.append(
                f"{cell} lost {failed} of {draws:,} pilot fits; the declared run loses more than "
                f"its failure bound allows with predictive probability {probability:.3f}"
            )
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--cells", nargs="*", default=list(study.CELLS))
    parser.add_argument("--resume", action="store_true")
    arguments = parser.parse_args()
    run(arguments.jobs, arguments.cells, draws=arguments.draws, resume=arguments.resume)
