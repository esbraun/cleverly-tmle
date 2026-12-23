r"""The coverage cells of the ``dose-response-near-floor`` record (X290).

Each key is one fit of one arm of :data:`tests.studies.dose_response_near_floor.ARMS` on the
stream ``stream_seed(STUDY, "property_sample", arm, replicate)``, and it gives one row for each
pair the arm reads and one for each control derived from the same fit.

==========================  ==========  =========================================================
cells                       role        rule
==========================  ==========  =========================================================
eight gated pairs           positive    lower end of the exact 99% coverage interval at least
                                        0.940
``__wald_control``          control     the normal Wald interval at the two bandwidth-1 binary
                                        pairs: upper end below 0.945
``__quarter_width_control`` control     the shipped interval at a quarter of its width, at every
                                        gated pair: upper end below 0.945
seven descriptive pairs     diagnostic  no verdict
==========================  ==========  =========================================================

``REPLICATE_COLUMNS`` holds the truth, the estimate, the standard error and the hit.  Each row
also stores the pair's df and acceleration, whether it fell below the support floor and whether
its interval reached past the band (:data:`EXTRA_COLUMNS`), so every number of
``near-floor-intervals.csv`` is recomputed from ``property-replicates.parquet``
(:func:`interval_table`).  A control row repeats its fit's four values.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

from cleverly.inference import ParameterEstimate
from tests.parallel import STUDY_JOBS
from tests.studies import dose_response_near_floor as study
from tests.studies.evidence import property_verdicts
from tests.studies.evidence.inference import clopper_pearson
from tests.studies.evidence.properties import REPLICATE_COLUMNS, control_row, replicate_row
from tests.studies.evidence.property_verdicts import (
    DIAGNOSTIC_ROLE,
    apply_shared_verdicts,
    coverage_limit_rule,
    coverage_limit_verdicts,
    finish,
    reported_verdicts,
)
from tests.studies.evidence.replication import fit_properties
from tests.studies.evidence.seeds import stream_seed

STUDY = study.STUDY
FAMILY = study.GATED_FAMILY
CRITICAL = float(stats.norm.ppf(1.0 - STUDY.margins.alpha / 2.0))
EXTRA_COLUMNS = ("df", "acceleration", "below_floor", "past_band")
ROW_COLUMNS = (*REPLICATE_COLUMNS, *EXTRA_COLUMNS)
#: The least degrees of freedom the shipped interval reads.
DF_FLOOR = 5.0
#: The df quantiles the table reports.
DF_QUANTILES = {"df_q05": 0.05, "df_median": 0.50, "df_q95": 0.95}

#: The share of a cell's requested replications that the accounting lets a run lose.
FAILURE_BOUND = study.FAILURE_BOUND
#: The draw-level statistic the accounting reports for each lost replicate.
PROPERTY_WITNESS = property_verdicts.SAMPLE_WITNESS

#: ``(arm, replicate, requested)``.
_Key = tuple[str, int, int]


def _keys(budget: int | None) -> list[_Key]:
    return [
        (name, replicate, requested)
        for name, arm in study.ARMS.items()
        for requested in (arm.draws if budget is None else min(budget, arm.draws),)
        for replicate in range(requested)
    ]


def _draw(key: _Key) -> pd.DataFrame:
    name, replicate, _ = key
    return study.ARMS[name].sample(stream_seed(STUDY, "property_sample", name, replicate))


def _quarter(estimate: ParameterEstimate, truth: float) -> dict[str, int]:
    """The hit and the rejection of the shipped interval drawn at a quarter of its width."""
    low, high = (estimate.psi + 0.25 * (limit - estimate.psi) for limit in estimate.ci)
    return {"covered": int(low <= truth <= high), "rejected": int(not low <= 0.0 <= high)}


def _fit_key(key: _Key, frame: pd.DataFrame) -> list[dict[str, Any]]:
    name, replicate, requested = key
    arm = study.ARMS[name]
    result = arm.fit(frame)
    below = {cell.name for cell in result.pair_support if cell.below_floor}
    past = set(result.band_shortfalls)
    family = FAMILY if arm.gated else study.REPORTED_FAMILY
    rows = []
    for pair in arm.pairs:
        estimand, cell, truth = arm.estimand(pair), study.cell_name(name, pair), arm.truth(pair)
        estimate = result[estimand]
        shared = {
            "df": float(estimate.effective_df),
            "acceleration": float(estimate.acceleration),
            "below_floor": int(estimand in below),
            "past_band": int(estimand in past),
        }
        row = replicate_row(
            property_name=family,
            cell=cell,
            role="positive" if arm.gated else DIAGNOSTIC_ROLE,
            replicate=replicate,
            n=arm.n,
            requested=requested,
            truth=truth,
            estimate=estimate,
            alpha=STUDY.margins.alpha,
        )
        rows.append({**row, **shared})
        if f"{cell}__{study.WALD_CONTROL}" in study.CONTROL_CELLS:
            wald = control_row(
                property_name=family,
                cell=f"{cell}__{study.WALD_CONTROL}",
                replicate=replicate,
                n=arm.n,
                requested=requested,
                truth=truth,
                estimate=float(estimate.psi),
                standard_error=float(estimate.std_error),
                critical=CRITICAL,
            )
            rows.append({**wald, **shared})
        if arm.gated:
            quarter = {
                **row,
                "cell": f"{cell}__{study.QUARTER_CONTROL}",
                "role": "control",
                **_quarter(estimate, truth),
            }
            rows.append({**quarter, **shared})
    return rows


def _cells_of(key: _Key) -> list[str]:
    arm = study.ARMS[key[0]]
    if not arm.gated:
        return [f"{study.REPORTED_FAMILY}/{study.cell_name(key[0], pair)}" for pair in arm.pairs]
    own = tuple(study.cell_name(key[0], pair) for pair in arm.pairs)
    return [f"{FAMILY}/{cell}" for cell in study.PROPERTY_CELLS[FAMILY] if cell.startswith(own)]


def _cell_of(key: _Key) -> str:
    return _cells_of(key)[0]


def _replicate_of(key: _Key) -> int:
    return key[1]


def declared_truths() -> tuple[tuple[str, str, str, float], ...]:
    """Every ``(family, cell, estimand, truth)`` the replication file carries."""
    out = []
    for name, arm in study.ARMS.items():
        for pair in arm.pairs:
            cell = study.cell_name(name, pair)
            family = FAMILY if arm.gated else study.REPORTED_FAMILY
            out.extend(
                (family, declared, arm.estimand(pair), arm.truth(pair))
                for declared in study.PROPERTY_CELLS[family]
                if declared == cell or declared.startswith(f"{cell}__")
            )
    return tuple(out)


def generate_property_rows(*, n_jobs: int = STUDY_JOBS, budget: int | None = None) -> pd.DataFrame:
    """Fit every arm; ``budget`` caps each arm's draws for a smoke run."""
    outcomes = fit_properties(
        _keys(budget),
        _fit_key,
        cells_of=_cells_of,
        cell_of=_cell_of,
        replicate_of=_replicate_of,
        n_jobs=n_jobs,
        draw=_draw,
        seed_of=lambda key: stream_seed(STUDY, "property_sample", key[0], key[1]),
    )
    rows = pd.DataFrame([row for outcome in outcomes for row in outcome])
    return rows.loc[:, list(ROW_COLUMNS)].sort_values(
        ["property", "cell", "replicate"], ignore_index=True
    )


def generate_property_artifacts(
    *, n_jobs: int = STUDY_JOBS, budget: int | None = None
) -> tuple[pd.DataFrame, dict[str, pd.DataFrame]]:
    """The rows, and :data:`~tests.studies.dose_response_near_floor.INTERVALS` from them."""
    rows = generate_property_rows(n_jobs=n_jobs, budget=budget)
    return rows, {study.INTERVALS: interval_table(rows)}


# --------------------------------------------------------------------------- the interval table


def shipped_limits(rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    r"""The skew-widened t limits, from the stored estimate, SE, df and acceleration alone.

    :math:`[\hat\psi - s\max(t, t - aK),\ \hat\psi + s\max(t, t + aK)]` with
    :math:`K = 2z^2 + 1` and :math:`t` the Student quantile at :math:`\max(\nu, 5)`.  It is
    written here from the formula, so it checks the library's limits.
    """
    psi, se = rows["estimate"].to_numpy(dtype=float), rows["std_error"].to_numpy(dtype=float)
    df = np.maximum(rows["df"].to_numpy(dtype=float), DF_FLOOR)
    t = stats.t.ppf(1.0 - STUDY.margins.alpha / 2.0, df)
    shift = rows["acceleration"].to_numpy(dtype=float) * (2.0 * CRITICAL**2 + 1.0)
    return psi - se * np.maximum(t, t - shift), psi + se * np.maximum(t, t + shift)


def _share(prefix: str, hits: np.ndarray) -> dict[str, float]:
    """A share with its exact interval, or NaN when nothing was counted."""
    if hits.size == 0:
        return dict.fromkeys((prefix, f"{prefix}_ci_lower", f"{prefix}_ci_upper"), float("nan"))
    interval = clopper_pearson(
        int(hits.sum()), hits.size, confidence_level=STUDY.margins.confidence_level
    )
    return {
        prefix: float(hits.mean()),
        f"{prefix}_ci_lower": interval.low,
        f"{prefix}_ci_upper": interval.high,
    }


def interval_table(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per arm and pair, recomputed from the stored rows.

    ``coverage`` reads every fit and ``supported_coverage`` the fits whose pair stood at or
    above the support floor.  ``truth_above`` is the share of fits whose upper limit fell below
    the truth and ``truth_below`` the share whose lower limit lay above it, each with its exact
    99% interval.  ``wald_coverage`` is the normal interval of the same fits.  A descriptive
    arm has no gate and no reading.

    Parameters
    ----------
    rows : pandas.DataFrame
        The property rows, :data:`ROW_COLUMNS`.

    Returns
    -------
    pandas.DataFrame
        The table, in declaration order.

    Raises
    ------
    ValueError
        When a recomputed limit disagrees with the hit the fit recorded.
    """
    out = []
    for name, arm in study.ARMS.items():
        for pair in arm.pairs:
            cell = study.cell_name(name, pair)
            group = rows.loc[rows["cell"] == cell]
            if group.empty:
                continue
            truth = group["truth"].to_numpy(dtype=float)
            psi, se = group["estimate"].to_numpy(dtype=float), group["std_error"].to_numpy(float)
            low, high = shipped_limits(group)
            covered = (low <= truth) & (truth <= high)
            if not np.array_equal(covered, group["covered"].to_numpy(dtype=bool)):
                raise ValueError(f"{cell}: the stored df and acceleration do not give its hits")
            supported = group["below_floor"].to_numpy() == 0
            coverage = _share("coverage", covered)
            gate = coverage["coverage_ci_lower"] >= study.COVERAGE_FLOOR
            alarm = coverage["coverage_ci_upper"] < study.ALARM
            df = group["df"].to_numpy(dtype=float)
            out.append(
                {
                    "arm": name,
                    "bandwidth": pair[0],
                    "dose": pair[1],
                    "estimand": arm.estimand(pair),
                    "n": arm.n,
                    "replicates": len(group),
                    **coverage,
                    "gate": str(bool(gate)) if arm.gated else "",
                    "alarm": bool(alarm),
                    "reading": study.reading(gate, alarm) if arm.gated else "",
                    **_share("truth_above", high < truth),
                    **_share("truth_below", low > truth),
                    "supported_replicates": int(supported.sum()),
                    **_share("supported_coverage", covered[supported]),
                    **_share("wald_coverage", np.abs(psi - truth) <= CRITICAL * se),
                    **{key: float(np.quantile(df, q)) for key, q in DF_QUANTILES.items()},
                    "mean_acceleration": float(group["acceleration"].mean()),
                    **_share("past_band", group["past_band"].to_numpy(dtype=bool)),
                }
            )
    return pd.DataFrame(out)


# --------------------------------------------------------------------------------- the verdicts


def summarize_properties(rows: pd.DataFrame) -> pd.DataFrame:
    """The floor on the gated pairs, the ceiling on the controls, no verdict on the rest."""
    summary, rates = apply_shared_verdicts(rows, STUDY, rate_labels=())
    coverage_limit_verdicts(
        summary, family=FAMILY, floor=study.COVERAGE_FLOOR, ceiling=study.CONTROL_CEILING
    )
    reported_verdicts(summary, families=(study.REPORTED_FAMILY,))
    return finish(summary, rates)


#: The failure accounting's declared rules.
PROPERTY_RULES = (
    coverage_limit_rule(FAMILY, floor=study.COVERAGE_FLOOR, ceiling=study.CONTROL_CEILING),
)
