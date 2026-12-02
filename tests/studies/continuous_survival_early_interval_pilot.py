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
* **the harm control** (:func:`harm_control`): the gated risk or difference with the highest
  shipped coverage, and the factor on the t's critical value that puts the pilot's coverage
  there at 0.995;
* **the powers at a count** (:func:`powers`): each benefit clause, the placebo control's
  "the t beats the placebo" part and the functionals clause read on :data:`PSEUDO_RUNS` pseudo-runs
  that draw the count's fits per cell from the pilot's fits (so the slight bias of
  :math:`E` near 0.95 at that size is in them), a clause passing on a pseudo-run when its
  difference lies more than :math:`z_{0.995}` of the pseudo-runs' spread beyond its bound; the
  coverage control and the harm control by exact binomial laws at the pilot's 90% bounds on
  their coverages;
* **the count** (:func:`primary_count`): the smallest multiple of 400 at which the shared
  primary rule holds on the 48 gated rows, the 24 first-quartile calibration rows pass together
  with 0.95 at SE ratio 1 and coverage 0.95, and each benefit clause and control reaches power
  0.90; the functionals clause sizes the count too, unless it cannot reach 0.90 by the cap, and
  then ratios and restricted means keep the normal reference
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
from scipy.stats import beta, binom, norm

from cleverly.utils.parallel import map_parallel
from tests.studies import continuous_survival_early_interval as study
from tests.studies import continuous_survival_early_interval_law as laws
from tests.studies import continuous_survival_early_interval_readings as readings
from tests.studies import repeated_sizing as sizing
from tests.studies.continuous_survival_variance_pilot import predicted_exceedance
from tests.studies.evidence.failures import allowed
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.seeds import stream_seed

OUTPUT = Path(__file__).with_name("continuous_survival_early_interval_pilot.parquet")
DRAWS = study.PILOT_REPLICATES
BLOCK = 100
#: The pseudo-runs of each power reading, and the power each clause and control must reach.
PSEUDO_RUNS = 400
POWER = 0.90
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
    columns = ["scenario", "replicate", "estimand", "truth", "estimate", "std_error"]
    return readings.annotate(kept.loc[:, [*columns, *study.TARGET_FIELDS]].reset_index(drop=True))


def comparator_factor(long: pd.DataFrame) -> float:
    """The mean :math:`t_\\nu / z` over the benefit family."""
    family = long.loc[readings.benefit_family(long)]
    return float(np.mean(readings.t_quantile(family["curve_df"].to_numpy())) / study.Z)


def harm_control(long: pd.DataFrame) -> dict[str, Any]:
    """The harm control's row and factor, and the pilot's coverages it is read at.

    The row is the gated risk or difference whose shipped interval covers most often; the factor
    is the 0.995 quantile of :math:`|z| / t_\\nu` there, so the t times it covers 0.995 of the
    pilot's fits.
    """
    family = long.loc[readings.benefit_family(long)]
    hits = np.abs(family["statistic"].to_numpy()) <= study.Z
    coverage = (
        pd.Series(hits, index=family.index).groupby([family["scenario"], family["estimand"]]).mean()
    )
    cell, name = coverage.idxmax()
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
    return float(beta.ppf(1.0 - BOUND_LEVEL, hits, fits - hits + 1)) if hits else 0.0


def _upper(hits: int, fits: int) -> float:
    """The one-sided :data:`BOUND_LEVEL` Clopper-Pearson upper bound."""
    return float(beta.ppf(BOUND_LEVEL, hits + 1, fits - hits)) if hits < fits else 1.0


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
    """The probability that the t at 0.85 times the SE fails the coverage clause at both rows.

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


#: ``reading -> (clause, side)`` for the pseudo-run powers: the clause's family, the variants it
#: compares, and whether it must lie above 0 or below :data:`readings.HARM_EXCESS`.
PSEUDO_RUN_POWERS = {
    "benefit_comparator": "benefit_comparator",
    "benefit_shipped": "benefit_shipped",
    "placebo_beaten": "placebo_beaten",
    "functionals_excess": "functionals_excess",
}


def pseudo_run_power(
    long: pd.DataFrame, clause: str, replicates: int, declared: dict[str, Any]
) -> float:
    """The share of pseudo-runs at ``replicates`` fits per cell on which ``clause`` passes.

    A benefit clause passes on a pseudo-run when its difference exceeds :math:`z_{0.995}` times
    the pseudo-runs' spread; the functionals clause is read at a true excess of 0, so it passes
    with probability :math:`\\Phi(0.005 / s - z_{0.995})`, :math:`s` the spread.
    """
    family, worse, better, side = readings.CLAUSES[clause]
    families = readings._families(long)
    statistic = {clause: readings.gap(worse, better)}
    draws = readings.family_draws(
        long,
        families[family],
        statistic,
        replicates=PSEUDO_RUNS,
        seed=readings._seed(200, list(readings.CLAUSES).index(clause), replicates),
        sample_size=replicates,
        declared=declared,
    )[clause]
    spread = float(np.std(draws, ddof=1))
    if side == "below":
        return float(norm.cdf(readings.HARM_EXCESS / spread - Z995))
    return float(np.mean(draws > Z995 * spread))


def powers(long: pd.DataFrame, replicates: int) -> dict[str, float]:
    """Every power reading at ``replicates`` fits per cell."""
    control = harm_control(long)
    declared = {
        "comparator_factor": comparator_factor(long),
        "harm_row": control["row"],
        "harm_factor": control["factor"],
    }
    out = {
        name: pseudo_run_power(long, clause, replicates, declared)
        for name, clause in PSEUDO_RUN_POWERS.items()
    }
    out["harm_control"] = harm_control_power(control, replicates)
    out["coverage_control"] = coverage_control_power(long, replicates)
    return out


def primary_rule_count(long: pd.DataFrame) -> int:
    """The shared primary rule's count on the gated cells' twelve later rows each."""
    covered: dict[str, int] = {}
    groups = []
    hits_all = readings.covered(long)["t"]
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
        standardized = error / error.std(ddof=1)
        groups.append(
            sizing.PilotGroup(
                standardized.mean().to_numpy(), standardized.cov().to_numpy() / len(error)
            )
        )
    share = sizing.PRIMARY_CLAUSE_SHARE
    return sizing.primary_replicates(
        study.MARGINS,
        covered,
        study.PILOT_REPLICATES,
        implementations=1,
        coverage_pass=share,
        bias_groups=groups,
        bias_pass=share,
    )


def at_target_count() -> int:
    """The smallest multiple of 400 at which the 24 first-quartile calibration rows pass together
    with 0.95, each at SE ratio 1 and coverage 0.95."""
    rows = 6 * len(study.GATED_CELLS)
    replicates = sizing.BUDGET_STEP
    while (
        float(sizing.calibration_pass(study.MARGINS, replicates, np.array([1.0]), 0.95)[0]) ** rows
        < sizing.FAMILY_WISE_PASS
    ):
        replicates += sizing.BUDGET_STEP
    return replicates


def primary_count(long: pd.DataFrame) -> tuple[int, bool, pd.DataFrame]:
    """The declared count, whether the functionals clause reaches power 0.90, and the ladder.

    Returns ``(count, functionals_ok, ladder)``; ``count`` is 0 when a benefit clause or a
    control cannot reach 0.90 by the cap, which stops the declaration.
    """
    floor = max(primary_rule_count(long), at_target_count())
    records = []
    count = 0
    functionals_ok = False
    for replicates in range(sizing.BUDGET_STEP, study.REPLICATE_CAP + 1, sizing.BUDGET_STEP):
        values = powers(long, replicates)
        records.append({"replicates": replicates, **values})
        required = {k: v for k, v in values.items() if k != "functionals_excess"}
        if not count and replicates >= floor and min(required.values()) >= POWER:
            count = replicates
        if count and values["functionals_excess"] >= POWER:
            functionals_ok = True
            break
    ladder = pd.DataFrame.from_records(records)
    if count and not functionals_ok:
        return count, False, ladder
    if count and functionals_ok:
        count = int(ladder["replicates"].iloc[-1])
    return count, functionals_ok, ladder


# ------------------------------------------------------------------------- failures


def failure_refusals(rows: pd.DataFrame, replicates: int) -> list[str]:
    """One refusal per gated cell whose predicted failure bound exceeds 0.10."""
    record = study.STUDY
    out = []
    for cell in study.GATED_CELLS:
        chosen = rows.loc[rows["scenario"] == cell]
        draws = int(chosen["replicate"].nunique())
        if not draws:
            out.append(f"the pilot holds no draws of {cell}; run its pilot")
            continue
        failed = int(chosen.loc[chosen["refusal"].fillna("").ne(""), "replicate"].nunique())
        probability = predicted_exceedance(
            failed, draws, replicates, allowed(record, record.implementation, cell)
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
