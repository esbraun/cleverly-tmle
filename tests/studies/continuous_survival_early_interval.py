r"""Registered evidence for the t reference of the continuous-time TMLE's intervals (X6 (a2)).

The subject is :class:`~cleverly.survival.ContinuousSurvivalTMLE` with its default
``variance="switched"`` and the t reference of every risk and risk difference: a Student t at
:math:`\max(\nu, 5)` degrees of freedom, :math:`\nu` the moment df of the estimate's own
influence curve, on the scale the estimate already uses (logit for a risk, identity for a
difference).  The standard error is unchanged.  Each fit records, for every target, the
standardized statistic on its inference scale and the curve's df, so every variant interval is
read on the same fits (X6 plan-a2 rev 5, section 4).

**Cells** (:data:`CELLS`), each the default libraries with 10 outer and 5 inner folds and
restricted horizons at all three target times, on laws of
:mod:`tests.studies.continuous_survival_early_interval_law` that the study which chose the
candidate never read:

* ``w1_rare_cause1``: cause 1 rarer (intercept 1.8 lower), :math:`n = 1{,}000`, target times that
  law's event-time quartiles (0.7, 1.77, 3.75); about 20 treated and 10.6 control cause-1 events
  by the first quartile;
* ``w2_weibull_admin``: both cause hazards Weibull with shape 0.7 and uniform administrative
  censoring on (0.4, 2.5), :math:`n = 1{,}000`, times (0.12, 0.36, 0.77); about 8 treated cause-2
  events by the first quartile;
* ``w3_base_4k``: the base law at :math:`n = 4{,}000`, where the t should move little;
* ``w4_rare_half_n``: cause 1 rarer (intercept 1.0 lower) at :math:`n = 500`, times (0.63, 1.57,
  3.25), the size floor, its sparsest cells again about 10.5 events by the first quartile (W1's
  law at 500 expects 5.3 control cause-1 events, and 0.5% of its fits would hold none, which the
  engine refuses);
* ``w5_heavier_weights`` (reported): treatment coefficients (2.2, -1.2, 1.75), nearer the bound
  than the variance study's V2.

**Gates.**  The twelve risks and differences at the median and upper quartile of each gated cell
take the primary rule of :data:`MARGINS` on the shipped (t) interval: a merge gate that the t
does not break the later rows on fresh laws.  W5's rows carry no verdict.  Every other target of
a fit (the six first-quartile risks and differences, and the 33 risk ratios and restricted means)
rides on each gated row (:data:`EARLY_COLUMNS`, :data:`FUNCTIONAL_COLUMNS`) and is read by
:mod:`tests.studies.continuous_survival_early_interval_readings`: the ship rule, its controls,
whether ratios and restricted means take the t, and the share floor.

**Size and seeds.**  The pilot (:mod:`tests.studies.continuous_survival_early_interval_pilot`,
1,000 draws per cell on its own stream) fixes the comparator's factor and sets
:data:`PRIMARY_REPLICATES`.  Until the pilot is committed the count is
:data:`PENDING_REPLICATES` and ``regenerate.py`` refuses a declared run.  :data:`SEED` and
:data:`RESAMPLING_SEED` are used by no other study; replicate ``r`` of a cell draws from
``replicate_seed(STUDY, cell, r)``.
"""

from __future__ import annotations

import time
import warnings
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.stats import t as student_t

from cleverly.survival import ContinuousSurvivalTMLE
from cleverly.survival import result as survival_result
from tests.parallel import STUDY_JOBS
from tests.studies import continuous_survival as registered
from tests.studies import continuous_survival_early_interval_law as laws
from tests.studies import continuous_survival_law as base
from tests.studies.evidence import failures as evidence_failures
from tests.studies.evidence import replication
from tests.studies.evidence.registry import ROOT, Margins, StudyRecord
from tests.studies.evidence.schema import REPLICATE_COLUMNS
from tests.studies.evidence.seeds import draw_replicate, replicate_seed

#: The placeholder count until the committed pilot sets it; ``regenerate.py`` refuses a declared
#: run while the record holds it.
PENDING_REPLICATES = 0
#: The count per cell, from the committed pilot (``pilot.primary_count``).
PRIMARY_REPLICATES = 6_000
#: The cap per cell.  A pilot whose rules ask for more stops the declaration: the run is not
#: truncated to the cap, and the reading goes back to the plan.
REPLICATE_CAP = 8_000
#: The comparator's factor :math:`k`: the pilot's mean :math:`t_\nu / z` over the benefit family
#: (every gated cell's risks and differences at all three times; ``pilot.comparator_factor``).
#: ``None`` until the pilot is committed.
COMPARATOR_FACTOR: float | None = 1.0432892480245357
#: The harm control's row: the gated later risk or difference whose shipped pilot coverage is
#: nearest 0.95 (``pilot.harm_control``).
HARM_ROW: tuple[str, str] | None = ("w2_weibull_admin", "cif_regimen[treated, cause1 @ t=0.77]")
#: The factor on the t's critical value that puts the pilot's coverage at 0.995 at
#: :data:`HARM_ROW`.
HARM_FACTOR: float | None = 1.4749330395209386
#: Whether the functionals clause has power 0.90 at the declared count when the true excess is 0
#: (``pilot.primary_count``); below that, ratios and restricted means keep the normal
#: reference whatever the run reads.
FUNCTIONAL_POWER_OK: bool | None = True
#: The pilot's draws per cell (plan-a2 4.4).
PILOT_REPLICATES = 1_000
PRIMARY_N = 1_000
#: The declared share of replicates one cell may lose to recordable fitting failures.
FAILURE_BOUND = 0.01
SEED = 2026612051
RESAMPLING_SEED = 2026612052
N_FOLDS = registered.N_FOLDS
LEARNER_FOLDS = registered.LEARNER_FOLDS

SUBJECT = "cleverly-continuous-survival-curve-t"

#: ``cell -> (law, n)``: every cell, each cross-fitted.
CELLS: dict[str, tuple[str, int]] = {
    "w1_rare_cause1": ("rare_cause1", PRIMARY_N),
    "w2_weibull_admin": ("weibull_admin", PRIMARY_N),
    "w3_base_4k": ("base", 4_000),
    "w4_rare_half_n": ("mid_rare_cause1", 500),
    "w5_heavier_weights": ("heavier_weights", PRIMARY_N),
}
#: The held-out heavy-weight cell: measured again, outside the candidate's scope (plan-a2 4.1).
REPORTED_CELLS: frozenset[str] = frozenset({"w5_heavier_weights"})
#: The cells every clause of the ship rule reads, and that size the count.
GATED_CELLS: tuple[str, ...] = tuple(cell for cell in CELLS if cell not in REPORTED_CELLS)


def gated(law: str) -> tuple[str, ...]:
    """The twelve risks and differences at law ``law``'s median and upper quartile."""
    early = set(laws.first_quartile(law))
    return tuple(key for key in laws.truth(law) if key not in early)


def functionals(law: str) -> tuple[str, ...]:
    """The 33 risk ratios, RMTLs and RMSTs of law ``law``, in a fixed order."""
    return tuple(laws.LAWS[law].functional_truth())


ESTIMANDS: dict[str, tuple[str, ...]] = {cell: gated(law) for cell, (law, _) in CELLS.items()}
MARGINS = Margins(standardized_bias=0.2)
Z = float(norm.ppf(1.0 - MARGINS.alpha / 2.0))
#: The candidate's df floor.
DF_FLOOR = 5.0

READINGS_FILE = "targeting-readings.csv"
#: Every target of every fit, with its standardized statistic and df: the rows every reading
#: is computed from.
INTERVAL_ROWS_FILE = "interval-rows.csv.gz"
VARIANTS_FILE = "variant-readings.csv"
SHIP_FILE = "ship-rule.csv"
FLOOR_FILE = "share-floor.csv"

#: The per-target readings every row carries: the IC standard error, the curve's df floored at
#: 5, and the standardized statistic :math:`(f(\hat\psi) - f(\psi_0)) / u` on the inference
#: scale :math:`f`, with :math:`u` the switched standard error carried onto it.  A variant whose
#: critical value is :math:`q` and standard error :math:`a` times the switched one covers iff
#: :math:`|z| \le a q`.
TARGET_FIELDS = ("ic_std_error", "curve_df", "statistic")
EARLY_FIELDS = ("estimate", "std_error", *TARGET_FIELDS)
EARLY_COLUMNS = tuple(f"early{index}_{field}" for index in range(6) for field in EARLY_FIELDS)
FUNCTIONAL_FIELDS = ("std_error", "ic_std_error", "curve_df", "statistic")
#: The largest gap, on the reported scale, between a shipped interval and the one rebuilt from
#: its statistic; a run whose rows exceed it does not read the variants (the representation is
#: exact to rounding, about 4e-16 on the pilot's fits).
INTERVAL_GAP = 1e-9
FUNCTIONAL_COUNT = 33
FUNCTIONAL_COLUMNS = tuple(
    f"functional{index}_{field}" for index in range(FUNCTIONAL_COUNT) for field in FUNCTIONAL_FIELDS
)

STUDY = StudyRecord(
    name="continuous-time survival early interval",
    slug="continuous-survival-early-interval",
    artifacts=ROOT / "tests" / "canonical" / "continuous_survival_early_interval",
    document="docs/technical-reference/method-evidence/continuous-survival-early-interval.md",
    anchor="continuous-time-survival-early-interval",
    scenarios=dict(ESTIMANDS),
    reported_scenarios=REPORTED_CELLS,
    # W5's failure share is published, red above the bound, and gates nothing: it is the
    # held-out heavy-weight law, outside the candidate's scope.
    reported_bounds_gate=False,
    scenario_n={cell: n for cell, (_, n) in CELLS.items() if n != PRIMARY_N},
    replicates=PRIMARY_REPLICATES,
    n=PRIMARY_N,
    seed=SEED,
    resampling_seed=RESAMPLING_SEED,
    margins=MARGINS,
    implementation=SUBJECT,
    reference=None,
    failure_bound={SUBJECT: FAILURE_BOUND},
    nuisance_count=3,
    extra_artifacts=(READINGS_FILE, INTERVAL_ROWS_FILE, VARIANTS_FILE, SHIP_FILE, FLOOR_FILE),
    modules=(
        "tests/studies/continuous_survival_early_interval.py",
        "tests/studies/continuous_survival_early_interval_law.py",
        "tests/studies/continuous_survival_early_interval_properties.py",
        "tests/studies/continuous_survival_early_interval_readings.py",
        "tests/studies/continuous_survival.py",
        "tests/studies/continuous_survival_law.py",
        "tests/studies/evidence/properties.py",
        "tests/studies/evidence/property_verdicts.py",
        "tests/studies/evidence/inference.py",
        "tests/studies/evidence/performance.py",
        "tests/studies/evidence/schema.py",
        "tests/studies/evidence/seeds.py",
        # Imported through the registered study's module; none of them is called by these fits.
        "tests/studies/stratified_incremental_msm_properties.py",
        "tests/studies/canonical_stratified_incremental_msm.py",
        "tests/studies/stratified_alternating_law.py",
        "tests/studies/stratified_law.py",
        "tests/studies/point_study_helpers.py",
        "tests/discrete_law.py",
    ),
    runner_module="tests.studies.continuous_survival_early_interval",
    properties_module="tests.studies.continuous_survival_early_interval_properties",
)

CONFIGURATION = {
    "construction": "Rytgaard and van der Laan (2024) one-step TMLE, both arms tilted; "
    "variance='switched'; risks and differences read a t at max(small_sample_df, 5)",
    "laws": {cell: law for cell, (law, _) in CELLS.items()},
    "times": {cell: list(laws.LAWS[law].times) for cell, (law, _) in CELLS.items()},
    "restricted_horizons": "the three target times",
    "n_folds": N_FOLDS,
    "learner_folds": LEARNER_FOLDS,
    "learners": "cox.default_library() for each hazard; logistic + lasso C in (1, 0.1, 0.03)",
    "sizes": {cell: n for cell, (_, n) in CELLS.items()},
    "interval": "t at max(small_sample_df, 5) for risks and differences; normal otherwise",
}


# -------------------------------------------------------------------------- the draws


def law_of(scenario: str) -> laws.Law:
    """The law a cell draws from."""
    return laws.LAWS[CELLS[scenario][0]]


def draw_from_seed(scenario: str, n: int, seed: int) -> tuple[pd.DataFrame, dict[str, float]]:
    name = CELLS[scenario][0]
    return laws.LAWS[name].sample(n, seed), dict(laws.all_truths(name))


def draw_scenario(scenario: str, n: int, replicate: int) -> tuple[pd.DataFrame, dict[str, float]]:
    return draw_replicate(STUDY, draw_from_seed, scenario, n, replicate)


# --------------------------------------------------------------------------- the fits


def engine(scenario: str) -> ContinuousSurvivalTMLE:
    """The default cross-fitted fit of a cell, with restricted horizons at its three times."""
    times = law_of(scenario).times
    return ContinuousSurvivalTMLE(
        times,
        restricted_horizons=times,
        arms=base.ARMS,
        reference=base.REFERENCE,
        causes=base.CAUSES,
        cross_fit=True,
        n_folds=N_FOLDS,
        learner_folds=LEARNER_FOLDS,
        simultaneous=False,
        random_state=0,
    )


def fit(frame: pd.DataFrame, scenario: str) -> Any:
    """The subject's fit of one replicate of a cell, with the candidate t reference on.

    The subject's interval is the t, so the flag is patched on for the fit, as it was when the
    declared run fitted at 646e7bc4; the t did not ship, so the library's default is off.
    """
    with patch.object(survival_result, "CURVE_T_RISKS", True):
        return registered.fit_with(frame, engine(scenario))


def critical_value(df: np.ndarray | float) -> np.ndarray:
    """The two-sided t quantile at level ``1 - alpha`` and ``df`` degrees of freedom."""
    return np.asarray(student_t.ppf(1.0 - MARGINS.alpha / 2.0, df), dtype=float)


def target_readings(estimate: Any, truth: float) -> dict[str, float]:
    """:data:`TARGET_FIELDS` of one estimate, with the gap between its shipped interval and the
    one rebuilt from the statistic.

    The inference scale is the one the estimate's interval uses: the range logit where the
    estimate takes it (a risk, an RMTL or an RMST inside its range), the log for a ratio, the
    identity otherwise.  The centre and the unit come from the normal-reference interval of the
    same estimate, so they read the shipped scale and standard error and no formula of the
    study's own.
    """
    normal = replace(estimate, curve_t_reference=False)
    scale = estimate._test_scale()
    if scale is not None:
        forward, inverse = scale.forward, scale.inverse
    elif estimate.scale == "ratio":
        forward, inverse = np.log, np.exp
    else:
        forward = inverse = lambda value: value
    low, high = (float(forward(value)) for value in normal.ci)
    centre, unit = (low + high) / 2.0, (high - low) / (2.0 * Z)
    raw = estimate.small_sample_df
    df = np.inf if raw is None else float(raw) if np.isnan(raw) else max(float(raw), DF_FLOOR)
    shipped_q = float(critical_value(df)) if estimate.curve_t_reference else Z
    rebuilt = (
        float(inverse(centre - shipped_q * unit)),
        float(inverse(centre + shipped_q * unit)),
    )
    gap = max(abs(a - b) for a, b in zip(rebuilt, estimate.ci, strict=True))
    # A NaN (a df or bound that is not a number) must stop the run, not vanish in a max.
    gap = gap if np.isfinite(gap) else np.inf
    record = estimate.switched
    return {
        "ic_std_error": float(np.sqrt(record.influence_variance))
        if record is not None
        else float(estimate.std_error),
        "curve_df": df,
        "statistic": float((centre - float(forward(truth))) / unit),
        "gap": gap,
    }


def result_rows(
    result: Any, truth: Mapping[str, float], scenario: str, replicate: int
) -> tuple[list[dict[str, Any]], float]:
    """One row per gated target, with its readings, and the largest interval gap of the fit."""
    rows = []
    gap = 0.0
    initial = result.initial_estimates
    for name in ESTIMANDS[scenario]:
        estimate = result[name]
        low, high = estimate.ci
        reference = float(truth[name])
        readings = target_readings(estimate, reference)
        gap = max(gap, readings.pop("gap"))
        rows.append(
            {
                "implementation": SUBJECT,
                "scenario": scenario,
                "replicate": replicate,
                "n": result.n,
                "estimand": name,
                "truth": reference,
                "estimate": float(estimate.psi),
                "inference_estimate": float(estimate.psi),
                "std_error": float(estimate.std_error),
                "ci_lower": float(low),
                "ci_upper": float(high),
                "inference_scale": "identity",
                "interval_scale": estimate.interval_scale,
                "covered": int(low <= reference <= high),
                "initial_estimate": float(initial[name]),
                **readings,
            }
        )
    return rows, gap


def riding_readings(
    result: Any, truth: Mapping[str, float], scenario: str
) -> tuple[dict[str, float], float]:
    """The first-quartile and functional targets of one fit, as wide columns, and their gap."""
    law = CELLS[scenario][0]
    out: dict[str, float] = {}
    gap = 0.0
    for index, name in enumerate(laws.first_quartile(law)):
        estimate = result[name]
        readings = target_readings(estimate, float(truth[name]))
        gap = max(gap, readings.pop("gap"))
        out[f"early{index}_estimate"] = float(estimate.psi)
        out[f"early{index}_std_error"] = float(estimate.std_error)
        for field, value in readings.items():
            out[f"early{index}_{field}"] = value
    for index, name in enumerate(functionals(law)):
        estimate = result[name]
        readings = target_readings(estimate, float(truth[name]))
        gap = max(gap, readings.pop("gap"))
        out[f"functional{index}_std_error"] = float(estimate.std_error)
        for field in ("ic_std_error", "curve_df", "statistic"):
            out[f"functional{index}_{field}"] = readings[field]
    return out, gap


#: The columns a primary row carries beside the published schema.
EXTRA_COLUMNS = (
    "interval_scale",
    *TARGET_FIELDS,
    "interval_gap",
    "seconds",
    "steps",
    "halvings",
    "converged",
    "bounded_share",
    "last_time_floor_share",
    "jump_bound_share",
    "jump_bound_at_risk_share",
    "frozen_share",
    "off_grid_share",
    *EARLY_COLUMNS,
    *FUNCTIONAL_COLUMNS,
)


def _draw(key: tuple[str, int, int]) -> tuple[pd.DataFrame, dict[str, float]]:
    scenario, replicate, n = key
    return draw_scenario(scenario, n, replicate)


def _replicate(
    key: tuple[str, int, int], drawn: tuple[pd.DataFrame, dict[str, float]]
) -> list[dict[str, Any]]:
    scenario, replicate, _ = key
    frame, truth = drawn
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        start = time.perf_counter()
        result = fit(frame, scenario)
        seconds = time.perf_counter() - start
    rows, gap = result_rows(result, truth, scenario, replicate)
    riding, riding_gap = riding_readings(result, truth, scenario)
    extra = {
        "seconds": seconds,
        "interval_gap": max(gap, riding_gap),
        **registered.readings(result),
        **riding,
    }
    return [{**row, **extra} for row in rows]


def shard_keys(
    replicates: int,
    shard: tuple[int, int] | None = None,
    scenarios: tuple[str, ...] | None = None,
) -> list[tuple[str, int]]:
    """The ``(cell, replicate)`` keys of a run, or of shard ``(index, total)`` of it.

    Shard ``i`` of ``k`` holds every replicate ``r`` with ``r % k == i - 1`` in every cell, so
    the shards are disjoint, cover the run and share each cell's cost.  A replicate's seed is a
    function of its key alone, so a shard draws and fits what the unsharded run does.
    """
    chosen = tuple(STUDY.scenarios) if scenarios is None else scenarios
    index, total = (1, 1) if shard is None else shard
    if not 1 <= index <= total:
        raise ValueError(f"shard {index}/{total} is not one of 1/{total} to {total}/{total}")
    return [
        (scenario, replicate)
        for scenario in chosen
        for replicate in range(replicates)
        if replicate % total == index - 1
    ]


def draw_and_fit(
    *,
    replicates: int,
    n: int,
    n_jobs: int = STUDY_JOBS,
    scenarios: tuple[str, ...] | None = None,
    shard: tuple[int, int] | None = None,
) -> replication.PhaseResult:
    """Every cell of ``scenarios`` (all by default), each at its declared size.

    ``shard`` fits only that shard's keys (:func:`shard_keys`), for a declared run split across
    machines (``regenerate.py --shard``).
    """
    sizes = STUDY.sizes(n)
    outcomes = replication.fit_primary(
        [
            (scenario, replicate, sizes[scenario])
            for scenario, replicate in shard_keys(replicates, shard, scenarios)
        ],
        _replicate,
        draw=_draw,
        rows_at=None,
        n_jobs=n_jobs,
        implementation=STUDY.implementation,
        seed_of=lambda key: replicate_seed(STUDY, key[0], key[1]),
    )
    rows = pd.DataFrame([row for result in outcomes.kept for row in result])
    return replication.result(outcomes, rows.loc[:, [*REPLICATE_COLUMNS, *EXTRA_COLUMNS]])


# --------------------------------------------------------------- reported artifacts


def account_failures(
    failures: pd.DataFrame | None, artifacts: Mapping[str, pd.DataFrame]
) -> pd.DataFrame:
    """No scientific gate reads the extra tables, so a lost fit counts only against the bound."""
    return evidence_failures.audits({}, missing={})


def extra_artifacts(rows: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """The targeting record, every target's rows, the variants, the ship rule and the floor."""
    from tests.studies import continuous_survival_early_interval_readings as readings

    long = readings.long_rows(rows)
    variants = readings.variant_readings(long)
    return {
        READINGS_FILE: registered.targeting_readings(rows),
        INTERVAL_ROWS_FILE: long,
        VARIANTS_FILE: variants,
        SHIP_FILE: readings.ship_rule(long, variants),
        FLOOR_FILE: readings.share_floor(variants),
    }
